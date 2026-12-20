# GRPO + LoRA RL fine-tuning on a remote GPU with vXPU

[`rl-grpo-on-vxpu.ipynb`](rl-grpo-on-vxpu.ipynb) runs a pure-PyTorch Group
Relative Policy Optimization (GRPO) reinforcement learning loop with LoRA
adapters against `Qwen/Qwen2.5-0.5B-Instruct` from a CPU-only notebook. The
notebook generates arithmetic rollouts on the remote accelerator, scores
completions with a verifiable reward function on the notebook CPU, optimizes
LoRA adapters against a zero-overhead frozen base reference policy, merges the
adapters on device, and publishes the trained weights directly to `modelstore`.

The training loop stays standard PyTorch and Hugging Face `transformers` around
two vXPU entry points:

```python
import vxpu

vxpu.remote.enable(model=MODEL_ID)
sequences = model.generate(**inputs, cache_implementation="static", do_sample=True)
compiled_fn = torch.compile(module)
# ... score rewards on CPU, update LoRA weights, merge ...
vxpu.remote.save_model_weights(OUTPUT_ARTIFACT, export_tensors, files=metadata_files)
```

`vxpu.remote.enable(model=MODEL_ID)` opens a `TensorWorker` session through
`vxpu-router` with an advisory model affinity hint so the router can co-locate
the session on a serving pod that already holds the base weights. While the
session is active and `VXPU_RL_COMPILE=1`, standard `torch.compile(...)`
automatically routes remote graphs to the worker. Hugging Face
`model.generate(..., cache_implementation="static")` auto-compiles its decode
step into a remote `TensorWorker` function, and `torch.compile(...)` lowers
frozen-reference log-probabilities, LoRA policy forward/backward passes,
gradient clipping, and `AdamW` updates the same way. Toggling the LoRA adapters
off runs the compiled reference KL pass over the same frozen `bfloat16` base
weights in device memory without duplicating the model. Finally,
`vxpu.remote.save_model_weights(...)` streams the merged `model.safetensors`
blob directly from the worker into `modelstore`.

## Prerequisites

- A running `vxpu-router` connected to `modelstore`, reachable via
  `VXPU_SERVER=host:port` or `kubectl` (`vxpu up`).
- A CPU-only Python 3.13 environment with `vxpu` and `jupyter` installed.

## Run it

```sh
# 1. Start the router connected to an existing modelstore (for example via `vxpu up`,
#    which deploys vxpu-router and connects to --modelstore, VXPU_MODELSTORE_URL, or
#    an existing modelstore.modelstore service in the cluster):
cd vxpu
go build -o bin/vxpu ./cmd/vxpu
bin/vxpu up
# Or point directly at an existing router that has --modelstore configured:
# export VXPU_SERVER=127.0.0.1:50051

# 2. Install the CPU-only notebook environment and launch Jupyter:
uv venv -p 3.13 .venv
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
uv pip install -e python/ jupyter
.venv/bin/jupyter lab examples/rl-grpo/rl-grpo-on-vxpu.ipynb
```

Or run it headless with `nbconvert`:

```sh
.venv/bin/jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=900 examples/rl-grpo/rl-grpo-on-vxpu.ipynb \
    --output /tmp/rl-grpo-on-vxpu.executed.ipynb
```

Environment variables override the defaults:

- `VXPU_RL_MODEL`: base model ID or local path (default
  `Qwen/Qwen2.5-0.5B-Instruct`).
- `VXPU_RL_ARTIFACT`: target `modelstore` repository and tag (default
  `local/qwen2.5-0.5b-grpo:main`).
- `VXPU_RL_STEPS`: number of GRPO optimization steps (default `20`).
- `VXPU_RL_GROUP_SIZE`: number of rollouts sampled per prompt (default `8`).
- `VXPU_RL_COMPILE`: set to `0` to disable `torch.compile` and run eager remote
  dispatch (default `1`).

## Serve the published model

After the notebook publishes the merged weights artifact to `modelstore`, `vxpu`
can compile and serve it immediately:

```sh
bin/vxpu ask --model local/qwen2.5-0.5b-grpo \
    "Compute (7 * 8) + 12. Reply using <reasoning>...</reasoning><answer>INT</answer>."
```

## What you should see

The committed notebook contains no outputs. On a GPU-less notebook connected to
a remote NVIDIA L4 through `vxpu-router`, the run prints:

```
CUDA available on this machine: False
Connected to 127.0.0.1:50051 (remote device: cuda:0)
CUDA available now: True (vXPU Remote (cuda:0))
Attached LoRA adapters to 96 linear layers
Trainable parameters: 1,081,344 / 495,114,112 (0.22%)
step  1/20  reward=...  fmt=...  exact=...  kl=...  loss=...
step 20/20  reward=...  fmt=...  exact=...  kl=...  loss=...
Session stats: live_tensors=...  live_functions=...  call_count=...
Merged 96 LoRA layers and published local/qwen2.5-0.5b-grpo:main ...
CUDA available after disable: False
```

After training, the notebook prints a side-by-side base vs RL-trained
comparison on held-out arithmetic prompts, reports `session.stats()` live
tensor and compiled function call counts, merges and publishes the weights to
`modelstore`, reloads the artifact in a fresh session via
`vxpu.remote.load_model_weights(...)`, and verifies greedy generation before
calling `vxpu.remote.disable()`.

## What is and is not covered

- Single-accelerator GRPO RL with native
  `model.generate(..., cache_implementation="static")` rollouts, verifiable CPU
  rewards, LoRA adapters with a shared frozen reference policy, default
  `torch.compile(...)` remote compilation, adapter merging, direct
  worker-to-`modelstore` publishing, and artifact reload verification run
  end-to-end.
- Multi-GPU distributed RL rollouts (FSDP / vLLM rollout pools) and multi-epoch
  clipped PPO off-policy mini-batches are out of scope for this example.
