# GRPO + LoRA RL fine-tuning on a remote GPU or TPU with vXPU

This directory contains three GRPO + LoRA reinforcement learning notebooks that
share the same verifiable XML arithmetic task
(`<reasoning>...</reasoning><answer>INT</answer>`) and run from a CPU-only
notebook with no local GPU:

- [`pure-qwen25-grpo-on-vxpu.ipynb`](pure-qwen25-grpo-on-vxpu.ipynb) runs a
  pure-PyTorch `vxpu.models.qwen2_5` model with custom LoRA adapters over
  `torch_vxpu` (`PrivateUse1`, `device="vxpu"`), lowering rollout decoding into
  a worker-local `WhileLoop` with zero per-token client round-trips, bound
  static weight handles, and compiled `aot_forward`/`aot_backward` updates on
  both GPU and TPU.
- [`rl-grpo-on-vxpu.ipynb`](rl-grpo-on-vxpu.ipynb) runs a pure-PyTorch GRPO
  loop with Hugging Face `transformers` (`AutoModelForCausalLM`) and custom LoRA
  adapters over `vxpu.remote.enable(...)`, merges the adapters on device,
  publishes the weights directly to `modelstore`, and verifies reloading.
- [`trl-grpo-on-vxpu.ipynb`](trl-grpo-on-vxpu.ipynb) runs unmodified Hugging
  Face **TRL `GRPOTrainer`** and **PEFT `LoraConfig`** over `torch_vxpu`
  (`PrivateUse1`, `device="vxpu"`), using a verified single-compile decode
  recipe (`live_functions=1`, zero recompiles).

## Pure-PyTorch notebook (`rl-grpo-on-vxpu.ipynb`)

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

### Prerequisites

- A running `vxpu-router` connected to `modelstore`, reachable via
  `VXPU_SERVER=host:port` or `kubectl` (`vxpu up`).
- A CPU-only Python 3.13 environment with `vxpu` and `jupyter` installed.

### Run it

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

### Serve the published model

After the notebook publishes the merged weights artifact to `modelstore`, `vxpu`
can compile and serve it immediately:

```sh
bin/vxpu ask --model local/qwen2.5-0.5b-grpo \
    "Compute (7 * 8) + 12. Reply using <reasoning>...</reasoning><answer>INT</answer>."
```

### What you should see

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

## TRL `GRPOTrainer` notebook (`trl-grpo-on-vxpu.ipynb`)

[`trl-grpo-on-vxpu.ipynb`](trl-grpo-on-vxpu.ipynb) runs unmodified Hugging Face
**TRL `GRPOTrainer`** and **PEFT `LoraConfig`** against
`Qwen/Qwen2.5-1.5B-Instruct` over `torch_vxpu`'s C++ `PrivateUse1` backend
(`device="vxpu"`). It uses the same verifiable XML arithmetic dataset and CPU
reward function as `rl-grpo-on-vxpu.ipynb` so the two approaches are directly
comparable.

```python
import torch_vxpu

session = torch_vxpu.connect(SERVER, device="cuda", model=MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": "vxpu"})
trainer = GRPOTrainer(model=model, reward_funcs=xml_arithmetic_reward, args=grpo_config, ...)
trainer.generation_config.disable_compile = False
trainer.generation_config.compile_config = compile_config
trainer.train()
torch_vxpu.disconnect()
```

Two TRL and `transformers` settings keep rollout generation fast on a remote
accelerator with a single compiled decode function (`live_functions=1`, zero
recompiles):

1. **Override TRL's hardcoded `disable_compile=True`**: `GRPOTrainer.__init__`
   constructs `self.generation_config` with `disable_compile=True`, which turns
   off `StaticCache` auto-compilation even when `cache_implementation="static"`
   is configured. Setting `trainer.generation_config.disable_compile = False`
   after constructing `GRPOTrainer` re-enables compiled decode.
2. **Pin `max_cache_len` and compile only the decode step**: Passing
   `"max_cache_len"` (a power-of-2 ceiling at least
   `max_prompt_len + max_completion_length`, minimum `128`) in
   `GRPOConfig.generation_kwargs` prevents `StaticCache` reallocation across
   prompts of varying lengths. Pairing `torch_compile=False` with
   `CompileConfig(mode="reduce-overhead" if remote_is_cuda else "default", dynamic=False, compile_prefill=False, compile_decode_step=True)`
   compiles the fixed-shape decode step into one worker function while avoiding
   dynamic-shape recompiles on TRL's variable-length prefill and `compute_loss`
   batches.

### Prerequisites and run commands for `trl-grpo-on-vxpu.ipynb`

Install the extra Hugging Face RL dependencies (`trl`, `peft`, `datasets`) in
the same CPU-only notebook environment:

```sh
cd vxpu
uv pip install -e python/ jupyter trl peft datasets
.venv/bin/jupyter lab examples/rl-grpo/trl-grpo-on-vxpu.ipynb
```

Or execute it headless with `nbconvert`:

```sh
.venv/bin/jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=900 examples/rl-grpo/trl-grpo-on-vxpu.ipynb \
    --output /tmp/trl-grpo-on-vxpu.executed.ipynb
```

Environment variables override the defaults:

- `VXPU_SERVER`: optional `host:port` for an existing `vxpu-router` (when
  omitted, `torch_vxpu.connect` port-forwards to `pod/vxpu-router`).
- `VXPU_TRL_DEVICE`: remote accelerator requested from `TensorWorker` (default
  `cuda`).
- `VXPU_TRL_MODEL`: base model ID or local path (default
  `Qwen/Qwen2.5-1.5B-Instruct`).
- `VXPU_TRL_STEPS`: number of GRPO optimization steps (default `12`).
- `VXPU_TRL_GROUP_SIZE`: number of rollouts sampled per prompt (default `8`).
- `VXPU_TRL_COMPILE`: set to `0` to disable `StaticCache` decode compilation
  and run eager remote dispatch (default `1`).

During training, a lightweight `TrainerCallback` prints per-step wall time and
warm-step mean/min alongside TRL's reward, KL, and loss logs. After training,
the notebook prints `torch_vxpu.stats()` client dispatch counters and worker
`GetSessionStats` (showing `live_functions` and mean `ms/tok`), compares base
vs. RL-trained completions on held-out arithmetic prompts, and disconnects
cleanly via `torch_vxpu.disconnect()`.

## Pure-PyTorch `vxpu.models.qwen2_5` notebook (`pure-qwen25-grpo-on-vxpu.ipynb`)

[`pure-qwen25-grpo-on-vxpu.ipynb`](pure-qwen25-grpo-on-vxpu.ipynb) runs a
compact pure-PyTorch `vxpu.models.qwen2_5.Qwen2_5ForCausalLM` model with LoRA
adapters against `Qwen/Qwen2.5-1.5B-Instruct` over `torch_vxpu`'s C++
`PrivateUse1` backend (`device="vxpu"`). Unlike the `transformers` and TRL
notebooks, it requires no `AutoModelForCausalLM`, `StaticCache` monkeypatches,
PEFT, or TRL dependencies, and exercises the full PyTorch-first `vxpu` stack on
both GPU and TPU:

```python
import torch_vxpu
from vxpu.models.generate import WhileLoopGenerator
from vxpu.models.hf_loader import load_pretrained, save_pretrained
from vxpu.models.lora import attach_lora, disable_lora, merge_lora

session = torch_vxpu.connect(SERVER, device="cuda", model=MODEL_ID)
loaded = load_pretrained(MODEL_ID, session=session, dtype=torch.bfloat16)
attach_lora(loaded.model, rank=8, alpha=16.0)
rollout_gen = WhileLoopGenerator(loaded.model, MAX_NEW_TOKENS, loaded.eos_token_ids, batch_size=GROUP_SIZE, max_cache_len=MAX_CACHE_LEN)
# ... score XML arithmetic rewards on CPU, run compiled ref/policy/AdamW updates, merge & reload ...
merge_lora(loaded.model)
save_pretrained(loaded.model, OUTPUT_ARTIFACT, session=session, tokenizer=tokenizer, files=loaded.config_files)
torch_vxpu.disconnect()
```

Key architectural pieces showcased in this notebook:

1. **Unified checkpoint loading and saving with `vxpu.models.hf_loader`**:
   `load_pretrained` hydrates weights directly on the remote worker via
   `session.load_model_weights(...)` when `modelstore` is configured and falls
   back to standard Hugging Face `.safetensors` files otherwise, while
   `save_pretrained` strips tied `lm_head.weight` tensors and publishes merged
   checkpoints with local fallback.
2. **Worker-local `WhileLoop` rollouts**: `WhileLoopGenerator` wraps prefill
   and autoregressive decoding with `torch._higher_order_ops.while_loop` and
   pure-functional Gumbel-max sampling so an entire rollout batch executes in
   one `CallFunction` RPC after one-time `DefineFunction` registration, with
   zero per-token client round-trips (using Inductor CUDA graphs on GPUs and
   OpenXLA `stablehlo.while` on TPUs). Uniform `MAX_PROMPT_LEN` left-padding
   shares one fixed-shape compiled rollout graph across baseline eval, every
   GRPO step, and post-RL eval with zero recompiles.
3. **Lightweight LoRA and compiled autograd**: `vxpu.models.lora` wraps
   attention projections with trainable `float32` adapters and provides
   `disable_lora` for frozen base reference KL evaluation, while static weights
   bind once at `DefineFunction` time and `policy_fn`, `ref_fn`, gradient
   clipping, and `AdamW.step` compile on the remote worker (`aot_forward` /
   `aot_backward` under Inductor on GPU or OpenXLA on TPU).

### Run commands and environment variables for `pure-qwen25-grpo-on-vxpu.ipynb`

```sh
cd vxpu
.venv/bin/jupyter lab examples/rl-grpo/pure-qwen25-grpo-on-vxpu.ipynb
```

Or execute it headless with `nbconvert`:

```sh
.venv/bin/jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=900 examples/rl-grpo/pure-qwen25-grpo-on-vxpu.ipynb \
    --output /tmp/pure-qwen25-grpo-on-vxpu.executed.ipynb
```

Environment variables override the defaults:

- `VXPU_SERVER`: optional `host:port` for an existing `vxpu-router` (when
  omitted, `torch_vxpu.connect` port-forwards to `pod/vxpu-router`).
- `VXPU_PURE_RL_DEVICE`: remote accelerator requested from `TensorWorker`, such
  as `cuda` or `tpu` (default `cuda`).
- `VXPU_PURE_RL_MODEL`: base model ID or local path (default
  `Qwen/Qwen2.5-1.5B-Instruct`).
- `VXPU_PURE_RL_ARTIFACT`: target `modelstore` repository and tag for merged
  weights (default `local/qwen2.5-1.5b-pure-grpo:main`).
- `VXPU_PURE_RL_STEPS`: number of GRPO optimization steps (default `12`).
- `VXPU_PURE_RL_GROUP_SIZE`: number of rollouts sampled per prompt (default `8`).
- `VXPU_PURE_RL_COMPILE`: set to `0` to disable `torch.compile` and run eager
  remote dispatch (default `1`).
- `VXPU_PURE_RL_TIMEOUT`: gRPC/stream timeout in seconds (default `300`).

During training, the notebook prints per-step rollout and training wall times,
warm-step averages, reward progression, `torch_vxpu.stats()` client dispatch
counters, and worker `GetSessionStats` (verifying compiled execution and
`live_functions`). After training, it compares base vs. RL-trained completions
on held-out arithmetic prompts, merges the LoRA adapters into `bfloat16` base
weights, publishes to `modelstore` (or saves a local safetensors directory when
`modelstore` is unavailable), reloads the merged model in a fresh session, and
verifies greedy generation before disconnecting cleanly.

## What is and is not covered

- Single-accelerator GRPO RL runs end-to-end across three styles: compact
  pure-PyTorch `vxpu.models.qwen2_5` with `WhileLoop` rollouts and compiled
  autograd over `torch_vxpu` (`pure-qwen25-grpo-on-vxpu.ipynb`), pure-PyTorch
  GRPO with `transformers` over `vxpu.remote` (`rl-grpo-on-vxpu.ipynb`), and
  unmodified Hugging Face TRL `GRPOTrainer` + PEFT LoRA over `torch_vxpu`
  (`trl-grpo-on-vxpu.ipynb`).
- Multi-GPU distributed RL rollouts (FSDP / vLLM rollout pools) and multi-epoch
  clipped PPO off-policy mini-batches are out of scope for this example.
