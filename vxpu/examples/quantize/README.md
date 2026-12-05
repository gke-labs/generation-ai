# Quantize a Hugging Face model on a remote GPU with vXPU

[`quantize-on-vxpu.ipynb`](quantize-on-vxpu.ipynb) runs Hugging Face's standard
[`TorchAoConfig`](https://huggingface.co/docs/transformers/en/quantization/torchao)
INT8 weight-only quantization recipe against `Qwen/Qwen2.5-0.5B-Instruct` from
a CPU-only notebook. The quantization code runs verbatim after one vXPU setup
call:

```python
import vxpu

vxpu.remote.enable()
```

`vxpu.remote.enable()` opens a `TensorWorker` session through `vxpu-router` and
installs PyTorch's `TorchDispatchMode`. When `AutoModelForCausalLM.from_pretrained`
passes `device_map="cuda"` and `TorchAoConfig(Int8WeightOnlyConfig())`, weight
transfers, TorchAO quantization ops, and `generate()` execute on the remote GPU
while host Python sees standard `Int8Tensor` parameters. Calling `model.cpu()`
and `model.save_pretrained(...)` brings the quantized checkpoint back to local
disk as standard `model.safetensors` and `config.json` files.

## Run it

```sh
# 1. Start the router (either in GKE with `vxpu up`, or locally against a GPU agent):
cd vxpu
go build -o bin/vxpu ./cmd/vxpu
bin/vxpu up   # deploys vxpu-router; vxpu.remote.enable() port-forwards to it
# Or point directly at an existing router:
# export VXPU_ROUTER=127.0.0.1:50051

# 2. Install the CPU-only notebook environment and launch Jupyter:
uv venv -p 3.13 .venv
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
uv pip install -e python/ jupyter
.venv/bin/jupyter lab examples/quantize/quantize-on-vxpu.ipynb
```

Or run it headless:

```sh
.venv/bin/jupyter nbconvert --to notebook --execute 
    --ExecutePreprocessor.timeout=600 examples/quantize/quantize-on-vxpu.ipynb 
    --output /tmp/quantize-on-vxpu.executed.ipynb
```

Set `VXPU_QUANTIZE_MODEL` to override the default model ID
(`Qwen/Qwen2.5-0.5B-Instruct`), and set `VXPU_QUANTIZE_OUTPUT_DIR` to override
the checkpoint output directory (`./qwen2.5-0.5b-int8`).

## What you should see

The committed notebook contains no outputs. On a GPU-less notebook connected to
a remote NVIDIA L4 through `vxpu-router`, the run looks like this:

```
CUDA available on this machine: False
Connected to 127.0.0.1:50051 (remote device: cuda:0)
CUDA available now: True (vXPU Remote (cuda:0))
q_proj.weight: Int8Tensor  qdata=(896, 896) torch.int8 on cuda:0  scale=(896, 1) torch.float32 on cuda:0
```

Greedy generation runs on the remote GPU, `model.save_pretrained(...)` writes
`config.json`, `generation_config.json`, and `model.safetensors`, and reloading
the saved checkpoint on CPU after `vxpu.remote.disable()` reproduces the
quantized model's output.

## What is and is not covered

- Standard Hugging Face `TorchAoConfig(Int8WeightOnlyConfig())` quantization,
  remote greedy `generate()`, `safetensors` checkpoint export, and local reload
  run end-to-end.
- Quantization schemes that require external native CUDA extensions outside
  PyTorch's ATen operator set (such as `mslk`-backed INT4 kernels) are not
  covered by ATen passthrough.
