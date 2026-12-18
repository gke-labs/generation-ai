# LoRA fine-tune a Hugging Face model on a remote GPU with vXPU

[`finetune-on-vxpu.ipynb`](finetune-on-vxpu.ipynb) runs a pure-PyTorch LoRA
fine-tuning loop against `Qwen/Qwen2.5-0.5B-Instruct` from a CPU-only notebook,
merges the trained adapters on the remote accelerator, and publishes the
fine-tuned model directly to `modelstore`. The training code stays standard
PyTorch and Hugging Face `transformers` around three vXPU calls:

```python
import vxpu

session = vxpu.remote.enable(model=MODEL_ID)
train_model = torch.compile(model, backend=vxpu.remote.compiled_backend)
# ... attach LoRA adapters, train with AdamW, and merge ...
vxpu.remote.save_model_weights(OUTPUT_ARTIFACT, export_tensors, files=metadata_files)
```

`vxpu.remote.enable(model=MODEL_ID)` opens a `TensorWorker` session through
`vxpu-router` and installs PyTorch's `TorchDispatchMode`. The `model` argument
is an advisory affinity hint. When a ready serving pod already holds `MODEL_ID`,
`vxpu-router` co-locates the session onto that pod. Wrapping the training model
with `torch.compile(model, backend=vxpu.remote.compiled_backend)` lowers the
LoRA forward and backward passes into remote `DefineFunction` graphs compiled
with Inductor (on CUDA/CPU) or OpenXLA (on TPU), and replays them through
`CallFunction` instead of per-op eager RPCs. Keeping `model` itself unwrapped
leaves adapter merging and `model.state_dict()` export unchanged. Calling
`vxpu.remote.save_model_weights(...)` streams the merged `model.safetensors`
blob directly from the worker into `modelstore` along with the model's config
and tokenizer files, so weight bytes never travel through the notebook.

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
.venv/bin/jupyter lab examples/finetune/finetune-on-vxpu.ipynb
```

Or run it headless:

```sh
.venv/bin/jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=600 examples/finetune/finetune-on-vxpu.ipynb \
    --output /tmp/finetune-on-vxpu.executed.ipynb
```

Environment variables override the defaults:

- `VXPU_FINETUNE_MODEL`: base model ID or local path (default
  `Qwen/Qwen2.5-0.5B-Instruct`).
- `VXPU_FINETUNE_ARTIFACT`: target `modelstore` repository and tag (default
  `local/qwen2.5-0.5b-lora:main`).
- `VXPU_FINETUNE_STEPS`: number of `AdamW` steps (default `16`).
- `VXPU_FINETUNE_COMPILE`: set to `0` to disable
  `torch.compile(..., backend=vxpu.remote.compiled_backend)` and execute per-op
  eager RPCs instead (default `1`).

## Serve the published model

After the notebook publishes the merged weights artifact to `modelstore`, `vxpu`
can compile and serve it immediately:

```sh
bin/vxpu ask --model local/qwen2.5-0.5b-lora "Which port does Beacon listen on for metrics?"
```

## What you should see

The committed notebook contains no outputs. On a GPU-less notebook connected to
a remote NVIDIA L4 through `vxpu-router`, the run prints:

```
CUDA available on this machine: False
Base model: Qwen/Qwen2.5-0.5B-Instruct
Output artifact: local/qwen2.5-0.5b-lora:main
Training steps: 16
Compiled training: True
Connected to 127.0.0.1:50051 (remote device: cuda:0)
CUDA available now: True (vXPU Remote (cuda:0))
Attached LoRA adapters to 96 linear layers
Trainable parameters: 1,081,344 / 495,114,112 (0.22%)
step  1/16  loss=...
step 16/16  loss=...
Session stats: live_tensors=..., live_functions=..., CallFunction calls=..., total=...ms
Merged 96 LoRA layers and published local/qwen2.5-0.5b-lora:main ...
```

The final cell closes the training session, opens a fresh session, reloads the
published artifact directly from `modelstore` via
`vxpu.remote.load_model_weights(...)`, and verifies greedy generation from the
reloaded weights before calling `vxpu.remote.disable()`.

## What is and is not covered

- Single-accelerator LoRA fine-tuning of a Hugging Face causal LM, `AdamW`
  optimization, adapter merging, direct worker-to-`modelstore` publishing, and
  artifact reload verification run end-to-end.
- Multi-GPU distributed training (FSDP / DDP) and RL / GRPO training loops are
  out of scope for this example.
