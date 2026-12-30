# Sticky Experts on `Qwen/Qwen3-30B-A3B`

[`sticky_experts.ipynb`](sticky_experts.ipynb) demonstrates two-stage
**"Sticky Experts"** transfer learning on `Qwen/Qwen3-30B-A3B` (48 layers, 128
experts per layer, 8 active experts per token, 3.3B active / 30.5B total
parameters). The experiment shrinks the active GPU working set from all 128
experts per layer (`61.2 GB` in BF16) down to a hard budget of `M = 32` experts
per layer (`~17.5 GB` in BF16, 25% of expert VRAM) while training only `0.30%`
of the model's weights.

## Measured results (1× NVIDIA RTX PRO 6000 Blackwell)

All models use the same Qwen3 tokenizer and run on a strictly file-disjoint
held-out split of Go and Python source files from this repository
(`vxpu/pkg/router` and `vxpu/python/vxpu/kernels`).

| Model | GPU VRAM (BF16) | Active params / token | Trained params | Held-out Perplexity | KL Drift vs. Full |
|---|---:|---:|---:|---:|---:|
| `Qwen3-30B-A3B` Full (128 experts) | 61.2 GB | 3.3B | 0% | **5.46** | 0.000 |
| **Sticky `Qwen3-30B-A3B` @ `M = 32` (7 min)** | **17.5 GB** | **3.3B** | **0.30%** | **5.80** | **0.284** |
| `Qwen3-8B` (Dense) | 16.4 GB | 8.2B | — | 5.86 | — |
| `Qwen3-4B` (Dense) | 8.0 GB | 4.0B | — | 6.56 | — |
| Naive `Qwen3-30B-A3B` @ `M = 32` | 17.5 GB | 3.3B | 0% | 37.20 | — |

At roughly the same GPU memory footprint as dense `Qwen3-8B` (`17.5 GB` vs.
`16.4 GB`), `Sticky Qwen3-30B-A3B @ M = 32` achieves **lower held-out
perplexity (`5.80` vs. `5.86`) with 2.5× fewer active parameters per token**
(`3.3B` vs. `8.2B`), recovering almost the entire quality collapse of naive
hard truncation (`37.20` -> `5.80`).

## How the two-stage recipe works

1. **Stage 1 — Sticky Routers (`0.041%` of parameters):** Freezes 99.959% of
   weights and trains only the 48 router gate matrices (`layer.mlp.gate.weight`,
   12.6M parameters). A combined objective pairs KL distillation against the
   untouched 128-expert model with a windowed routing entropy penalty that
   concentrates token traffic onto a small set of shared experts.
2. **Stage 2 — Selective "Expert Fix-Up" (`~0.26%` of parameters):** Locks each
   layer to a hard `M = 32` mask (selected strictly from training-split counts)
   and attaches rank-16 LoRA adapters to only the top-16 hottest experts per
   layer (`gate_up_proj` and `down_proj`, 78.6M parameters). KL distillation
   against the full 128-expert model lets those 16 hot experts absorb the
   residual quality lost by dropping the other 96 experts.

Because each 32-expert bank specializes to its working domain, side-by-side
generation checks in the notebook include both in-domain Go/Python code
completions and out-of-domain English prose. Out-of-domain prompts illustrate
why serving multiple domains swaps in a different 32-expert bank from host RAM
rather than holding every expert in GPU VRAM at once.

## How this connects to `vxpu`

- **Planner-driven multi-GPU training:** `vxpu` separates logical PyTorch
  training code from physical accelerator placement. The same two-stage
  distillation loop can scale across remote GPUs managed by `vxpu-router`,
  stream base weights from `modelstore`, and publish compact sticky-router and
  selective-LoRA artifacts back to `modelstore` without moving multi-gigabyte
  checkpoints through a local workstation.
- **Tiered-memory serving:** `vxpu`'s planner and `TensorWorker` place weights
  across GPU HBM, host RAM, local NVMe, and `modelstore`. Concentrating an MoE
  model's active working set to `M = 32` experts per layer (`~4.1 GB` in FP4 or
  `~14.5 GB` in BF16 for expert weights) lets one GPU pin a domain's hot expert
  bank in HBM for near-HBM decode speed while keeping cold experts and other
  domain banks warm in host RAM for fast PCIe Gen5 swaps on domain switches.

## Run it

The notebook runs on any single GPU with at least `80 GB` of VRAM (for example
a `g4-standard-48` VM with an NVIDIA RTX PRO 6000 96 GB GPU, or an 80 GB
A100/H100). By default, it builds its strictly file-disjoint corpus from
`vxpu/pkg/router` and `vxpu/python/vxpu/kernels` relative to the repository
root.

```sh
# 1. Create a Python environment with PyTorch (CUDA), Transformers, and Matplotlib:
uv venv -p 3.13 .venv
uv pip install torch transformers accelerate matplotlib numpy jupyter

# 2. Launch JupyterLab from the repository root (or vxpu/):
.venv/bin/jupyter lab vxpu/examples/sticky-experts/sticky_experts.ipynb
```

Or run headless with `nbconvert`:

```sh
.venv/bin/jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=3600 \
    vxpu/examples/sticky-experts/sticky_experts.ipynb \
    --output /tmp/sticky_experts.executed.ipynb
```

Optional environment variables let you customize a run without editing cells:

- `STICKY_CORPUS_DIRS`: comma-separated paths to source directories (defaults
  to `vxpu/pkg/router,vxpu/python/vxpu/kernels`).
- `STICKY_STAGE1_STEPS` / `STICKY_STAGE2_STEPS`: override Stage 1 (default
  `80`) and Stage 2 (default `200`) training step counts.
- `STICKY_BUDGET_M`: override the hard expert budget per layer (default `32`).
- `STICKY_TOP_K_LORA`: override how many hot experts per layer receive Stage 2
  LoRA fix-up adapters (defaults to `min(16, STICKY_BUDGET_M)`).
- `STICKY_SKIP_DENSE_ANCHORS=1`: skip loading `Qwen3-4B` and `Qwen3-8B` if you
  only want to iterate on the MoE stages.
