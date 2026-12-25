# pyright: strict
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the pure-PyTorch Qwen4 text model."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
import gc
import inspect
import json
import math
import os
import tempfile
from typing import Any, Protocol, cast
import unittest
import weakref

from safetensors import safe_open
import safetensors.torch as safetensors_torch
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from vxpu.fixtures import tiny_qwen4
from vxpu.models import hf_loader, layers, qwen4


class _ShapeRecorder(TorchDispatchMode):
    """Records output tensor shapes allocated during a forward pass."""

    def __init__(self) -> None:
        init_fn = cast(Callable[[TorchDispatchMode], None], getattr(TorchDispatchMode, "__init__"))
        init_fn(self)
        self.shapes: list[tuple[int, ...]] = []

    def __torch_dispatch__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        out: Any = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor):
            self.shapes.append(tuple(out.shape))
        elif isinstance(out, (tuple, list)):
            for item in cast(tuple[Any, ...] | list[Any], out):
                if isinstance(item, torch.Tensor):
                    self.shapes.append(tuple(item.shape))
        return cast(Any, out)


class _SafeOpenHandle(Protocol):
    def __enter__(self) -> _SafeOpenHandle: ...
    def __exit__(self, *args: object) -> None: ...
    def keys(self) -> Iterable[str]: ...
    def get_tensor(self, key: str) -> torch.Tensor: ...


def _backward(loss: torch.Tensor) -> None:
    fn: Callable[[], object] = getattr(loss, "backward")
    fn()


def _manual_seed(seed: int) -> None:
    fn = cast(Callable[[int], object], getattr(torch, "manual_seed"))
    fn(seed)


def _save_safetensors(tensors: dict[str, torch.Tensor], path: str) -> None:
    fn = cast(Callable[[dict[str, torch.Tensor], str], None], getattr(safetensors_torch, "save_file"))
    fn(tensors, path)


def _open_safetensors(path: str) -> _SafeOpenHandle:
    return cast(_SafeOpenHandle, safe_open(path, framework="pt", device="cpu"))


def _write_tiny_qwen4(out_dir: str) -> str:
    fn = cast(Callable[[str], str], getattr(tiny_qwen4, "write"))
    return fn(out_dir)


def _load_hf_model(ckpt_dir: str, dtype: torch.dtype) -> Any:
    from transformers import AutoModelForCausalLM

    loader = cast(Callable[..., Any], getattr(AutoModelForCausalLM, "from_pretrained"))
    return loader(ckpt_dir, dtype=dtype)


def _quantize_fp8_blocks(
    weight: torch.Tensor, block_size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes a 2D weight tensor (N, K) into float8_e4m3fn + [ceil(N/bn), ceil(K/bk)] scale_inv."""
    n, k = weight.shape
    bn, bk = block_size
    n_blocks = math.ceil(n / bn)
    k_blocks = math.ceil(k / bk)
    pad_n = n_blocks * bn - n
    pad_k = k_blocks * bk - k
    w = F.pad(weight.float(), (0, pad_k, 0, pad_n))
    blocks = w.view(n_blocks, bn, k_blocks, bk)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6)
    max_fp8 = float(torch.finfo(torch.float8_e4m3fn).max)
    scale_inv = (amax / max_fp8).to(torch.float32)
    q = (blocks / scale_inv[:, None, :, None]).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn)
    return q.reshape(n_blocks * bn, k_blocks * bk)[:n, :k].contiguous(), scale_inv.contiguous()


def _quantize_fp8_per_tensor(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes a tensor into float8_e4m3fn with a (1,) per-tensor weight_scale."""
    w = weight.float()
    max_fp8 = float(torch.finfo(torch.float8_e4m3fn).max)
    scale = (w.abs().amax().clamp_min(1e-6) / max_fp8).reshape(1).to(torch.float32)
    q = (w / scale).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


class Qwen4Test(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    _ckpt_dir: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._ckpt_dir = _write_tiny_qwen4(os.path.join(cls._tmpdir.name, "tiny_qwen4"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def tearDown(self) -> None:
        torch.compiler.reset()

    def test_no_vxpu_imports(self) -> None:
        sibling_modules = {"hf_loader", "layers"}
        for mod_obj in (qwen4, layers, hf_loader):
            src = inspect.getsource(mod_obj)
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("vxpu"), f"Unexpected vxpu import: {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if node.level == 1:
                        self.assertIn(
                            mod,
                            sibling_modules,
                            f"Unexpected relative import in {mod_obj.__name__}: .{mod}",
                        )
                    else:
                        self.assertEqual(
                            node.level, 0, f"Unexpected relative import in {mod_obj.__name__}: {mod}"
                        )
                        self.assertFalse(mod.startswith("vxpu"), f"Unexpected vxpu import: {mod}")

    def test_numerical_equivalence_prefill_and_decode_against_hf(self) -> None:
        from transformers import StaticCache

        prompt = torch.tensor([[7, 42, 13, 2, 19, 88, 5, 101, 23, 64]], dtype=torch.long)

        # 1. Float32 prefill equivalence (atol=1e-3).
        hf_f32 = _load_hf_model(self._ckpt_dir, torch.float32)
        hf_f32.eval()
        our_f32 = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=torch.float32)
        our_f32.eval()

        with torch.no_grad():
            hf_logits_f32 = cast(torch.Tensor, hf_f32(input_ids=prompt, use_cache=False).logits)
            our_logits_f32 = our_f32(prompt)
        max_diff_f32 = (hf_logits_f32 - our_logits_f32).abs().max().item()
        self.assertLess(max_diff_f32, 1e-3, f"float32 prefill max diff {max_diff_f32} >= 1e-3")

        # 2. Bfloat16 prefill equivalence (atol=2e-2).
        hf_bf16 = _load_hf_model(self._ckpt_dir, torch.bfloat16)
        hf_bf16.eval()
        our_bf16 = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=torch.bfloat16)
        our_bf16.eval()

        with torch.no_grad():
            hf_logits_bf16 = cast(torch.Tensor, hf_bf16(input_ids=prompt, use_cache=False).logits)
            our_logits_bf16 = our_bf16(prompt)
        max_diff_bf16 = (hf_logits_bf16.float() - our_logits_bf16.float()).abs().max().item()
        self.assertLess(max_diff_bf16, 2e-2, f"bfloat16 prefill max diff {max_diff_bf16} >= 2e-2")

        # 3. Multi-step greedy decode equivalence across 10 steps (crossing QSA indexer block boundaries).
        num_decode_steps = 10
        max_cache_len = prompt.shape[1] + num_decode_steps
        cache = our_f32.allocate_cache(batch_size=1, max_cache_len=max_cache_len)
        hf_cache: Any = StaticCache(config=hf_f32.config, max_cache_len=max_cache_len)

        with torch.no_grad():
            prefill_pos = torch.arange(prompt.shape[1], dtype=torch.long)
            hf_out = hf_f32(input_ids=prompt, past_key_values=hf_cache, cache_position=prefill_pos, use_cache=True)
            hf_next = cast(torch.Tensor, hf_out.logits)[:, -1].argmax(dim=-1, keepdim=True)

            our_prefill = our_f32(prompt, cache=cache, cache_position=prefill_pos)
            our_next = our_prefill[:, -1].argmax(dim=-1, keepdim=True)
            self.assertLess((cast(torch.Tensor, hf_out.logits) - our_prefill).abs().max().item(), 1e-3)
            self.assertEqual(int(hf_next.item()), int(our_next.item()))

            hf_tokens: list[int] = [int(hf_next.item())]
            our_tokens: list[int] = [int(our_next.item())]
            for step in range(num_decode_steps):
                pos = torch.tensor([prompt.shape[1] + step], dtype=torch.long)
                hf_step = hf_f32(input_ids=hf_next, past_key_values=hf_cache, cache_position=pos, use_cache=True)
                our_step = our_f32(our_next, cache=cache, cache_position=pos)
                step_diff = (cast(torch.Tensor, hf_step.logits) - our_step).abs().max().item()
                self.assertLess(step_diff, 1e-3, f"decode step {step} max diff {step_diff} >= 1e-3")

                hf_next = cast(torch.Tensor, hf_step.logits)[:, -1].argmax(dim=-1, keepdim=True)
                our_next = our_step[:, -1].argmax(dim=-1, keepdim=True)
                hf_tokens.append(int(hf_next.item()))
                our_tokens.append(int(our_next.item()))

        self.assertEqual(hf_tokens, our_tokens)

        # Verify cache.reset() reproduces exact prefill logits.
        cache.reset()
        with torch.no_grad():
            reset_prefill = our_f32(prompt, cache=cache, cache_position=torch.arange(prompt.shape[1], dtype=torch.long))
        self.assertEqual((our_prefill - reset_prefill).abs().max().item(), 0.0)

    def test_torch_compile_fullgraph_prefill_decode_and_training(self) -> None:
        model = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=torch.float32)
        model.eval()

        prompt = torch.tensor([[5, 11, 29, 4, 77, 18]], dtype=torch.long)
        max_len = 16

        # Eager reference for prefill + 3 decode steps.
        eager_cache = model.allocate_cache(batch_size=1, max_cache_len=max_len)
        with torch.no_grad():
            eager_prefill = model(prompt, cache=eager_cache, cache_position=torch.arange(prompt.shape[1]))
            tok = eager_prefill[:, -1].argmax(dim=-1, keepdim=True)
            eager_steps: list[torch.Tensor] = []
            for step in range(3):
                pos = torch.tensor([prompt.shape[1] + step], dtype=torch.long)
                out = model(tok, cache=eager_cache, cache_position=pos)
                eager_steps.append(out)
                tok = out[:, -1].argmax(dim=-1, keepdim=True)

        # Compiled fullgraph=True prefill and single-token decode.
        compiled_model: Any = torch.compile(model, fullgraph=True)
        comp_cache = model.allocate_cache(batch_size=1, max_cache_len=max_len)
        with torch.no_grad():
            comp_prefill = cast(
                torch.Tensor,
                compiled_model(prompt, cache=comp_cache, cache_position=torch.arange(prompt.shape[1])),
            )
            self.assertLess((eager_prefill - comp_prefill).abs().max().item(), 1e-4)
            tok = comp_prefill[:, -1].argmax(dim=-1, keepdim=True)
            for step in range(3):
                pos = torch.tensor([prompt.shape[1] + step], dtype=torch.long)
                comp_out = cast(torch.Tensor, compiled_model(tok, cache=comp_cache, cache_position=pos))
                self.assertLess((eager_steps[step] - comp_out).abs().max().item(), 1e-4)
                tok = comp_out[:, -1].argmax(dim=-1, keepdim=True)

        # Compiled fullgraph=True training forward + AOTAutograd backward matching eager gradients.
        eager_train = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=torch.float32)
        comp_train = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=torch.float32)
        targets = torch.tensor([[11, 29, 4, 77, 18, 9]], dtype=torch.long)

        eager_train.zero_grad(set_to_none=True)
        eager_logits = eager_train(prompt)
        eager_loss = F.cross_entropy(eager_logits.reshape(-1, eager_logits.shape[-1]), targets.reshape(-1))
        _backward(eager_loss)

        def loss_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            logits = comp_train(x)
            return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))

        compiled_loss: Any = torch.compile(loss_fn, fullgraph=True)
        comp_train.zero_grad(set_to_none=True)
        comp_loss = cast(torch.Tensor, compiled_loss(prompt, targets))
        _backward(comp_loss)

        self.assertTrue(torch.isfinite(comp_loss).item())
        self.assertLess((eager_loss - comp_loss).abs().item(), 1e-4)

        grads_checked = 0
        for (name, p_e), (_, p_c) in zip(eager_train.named_parameters(), comp_train.named_parameters(), strict=True):
            if p_e.requires_grad and p_e.grad is not None:
                assert p_c.grad is not None, f"Missing compiled grad for {name}"
                self.assertTrue(torch.isfinite(p_c.grad).all().item(), f"Non-finite grad for {name}")
                diff = (p_e.grad - p_c.grad).abs().max().item()
                self.assertLess(diff, 1e-3, f"Grad mismatch for {name}: {diff}")
                grads_checked += 1
        self.assertGreater(grads_checked, 20)

    def test_fp8_checkpoint_loading_equivalence_and_backward(self) -> None:
        with open(os.path.join(self._ckpt_dir, "config.json"), encoding="utf-8") as f:
            base_cfg: dict[str, Any] = json.load(f)

        block_size = (32, 32)
        # Wrap config as nested model_type="qwen4_moe" with quantization_config to exercise both formats.
        fp8_raw_cfg: dict[str, Any] = {
            "model_type": "qwen4_moe",
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": list(block_size),
            },
            "text_config": {**base_cfg, "model_type": "qwen4_moe_text"},
            "vision_config": {"model_type": "qwen4_moe_vision"},
        }
        fp8_cfg = qwen4.Qwen4Config.from_dict(fp8_raw_cfg)
        self.assertEqual(fp8_cfg.fp8_block_size, block_size)

        # Read tiny_qwen4 weights and synthesize an FP8 safetensors checkpoint + BF16 dequantized reference.
        raw_tensors: dict[str, torch.Tensor] = {}
        for fn in sorted(os.listdir(self._ckpt_dir)):
            if fn.endswith(".safetensors"):
                with _open_safetensors(os.path.join(self._ckpt_dir, fn)) as sf:
                    for k in sf.keys():
                        raw_tensors[k] = sf.get_tensor(k)

        fp8_tensors: dict[str, torch.Tensor] = {}
        ref_bf16_tensors: dict[str, torch.Tensor] = {}

        # Include vision + MTP tensors to confirm the loader skips them cleanly.
        fp8_tensors["model.visual.patch_embed.proj.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
        fp8_tensors["mtp.layers.0.eh_proj.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)

        # Collect n-gram shards first to quantize with one shared per-tensor weight_scale.
        ngram_prefix = "model.layers.0.ple.ple_embedding.ngram_embedding"
        ngram_shards = sorted(
            (int(k.split("shard_")[1].split(".")[0]), k)
            for k in raw_tensors
            if k.startswith(f"{ngram_prefix}.shard_")
        )
        full_ngram = torch.cat([raw_tensors[k] for _, k in ngram_shards], dim=0)
        q_ngram, ngram_scale = _quantize_fp8_per_tensor(full_ngram)
        deq_ngram = (q_ngram.to(torch.bfloat16) * ngram_scale.to(torch.bfloat16)).contiguous()

        row = 0
        for _, orig_key in ngram_shards:
            n = raw_tensors[orig_key].shape[0]
            lm_key = orig_key.replace("model.", "model.language_model.", 1)
            fp8_tensors[lm_key] = q_ngram[row : row + n].contiguous()
            ref_bf16_tensors[orig_key] = deq_ngram[row : row + n].contiguous()
            row += n
        fp8_tensors[f"model.language_model.{ngram_prefix[len('model.'):]}.weight_scale"] = ngram_scale

        # Quantize 2D projection weights (linears and per-expert projections) into block-scaled FP8.
        skip_quant = ("embed_tokens", "lm_head", "mlp.gate.weight", "shared_expert_gate")
        for key, tensor in raw_tensors.items():
            if f"{ngram_prefix}.shard_" in key:
                continue
            lm_key = key.replace("model.", "model.language_model.", 1) if key.startswith("model.") else key
            if tensor.ndim == 2 and key.endswith(".weight") and not any(s in key for s in skip_quant):
                q_w, scale_inv = _quantize_fp8_blocks(tensor, block_size)
                fp8_tensors[lm_key] = q_w
                fp8_tensors[f"{lm_key}_scale_inv"] = scale_inv
                ref_bf16_tensors[key] = qwen4.dequantize_fp8(q_w, scale_inv, block_size, torch.bfloat16).contiguous()
            else:
                fp8_tensors[lm_key] = tensor
                ref_bf16_tensors[key] = tensor

        # Save FP8 checkpoint as two safetensors shards on disk to test multi-shard directory loading.
        with tempfile.TemporaryDirectory() as fp8_dir:
            with open(os.path.join(fp8_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(fp8_raw_cfg, f)
            keys_sorted = sorted(fp8_tensors.keys())
            mid = len(keys_sorted) // 2
            _save_safetensors(
                {k: fp8_tensors[k] for k in keys_sorted[:mid]},
                os.path.join(fp8_dir, "model-00001-of-00002.safetensors"),
            )
            _save_safetensors(
                {k: fp8_tensors[k] for k in keys_sorted[mid:]},
                os.path.join(fp8_dir, "model-00002-of-00002.safetensors"),
            )

            fp8_model = qwen4.load_qwen4_from_hf(fp8_dir, device="cpu")
            # Also verify loading directly from an in-memory Mapping.
            fp8_from_mem = qwen4.load_qwen4_from_hf(fp8_tensors, fp8_cfg, device="cpu")
            ref_model = qwen4.load_qwen4_from_hf(ref_bf16_tensors, fp8_cfg, device="cpu")

        # Confirm FP8 weights stayed native float8_e4m3fn in memory.
        layer0 = cast(qwen4.DecoderLayer, fp8_model.model.layers[0])
        assert layer0.ple is not None
        self.assertEqual(layer0.ple.ple_embedding.ngram_embedding.weight.dtype, torch.float8_e4m3fn)
        self.assertIsNotNone(layer0.ple.ple_embedding.ngram_embedding.weight_scale)
        self.assertEqual(layer0.mlp.experts.gate_up_proj.dtype, torch.float8_e4m3fn)
        self.assertIsNotNone(layer0.mlp.experts.gate_up_proj_scale_inv)

        prompt = torch.tensor([[3, 17, 55, 2, 91, 14, 62, 8]], dtype=torch.long)
        with torch.no_grad():
            fp8_logits = fp8_model(prompt)
            mem_logits = fp8_from_mem(prompt)
            ref_logits = ref_model(prompt)

        self.assertEqual((fp8_logits - mem_logits).abs().max().item(), 0.0)
        max_diff = (fp8_logits.float() - ref_logits.float()).abs().max().item()
        self.assertLess(max_diff, 1e-4, f"FP8 vs dequantized BF16 reference max diff {max_diff}")

        # Verify backpropagation through FP8 model into trainable weights (embeddings, router, norms, lm_head).
        targets = torch.tensor([[17, 55, 2, 91, 14, 62, 8, 12]], dtype=torch.long)
        fp8_model.zero_grad(set_to_none=True)
        logits = fp8_model(prompt)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
        _backward(loss)
        self.assertTrue(torch.isfinite(loss).item())
        assert fp8_model.model.embed_tokens.weight.grad is not None
        assert fp8_model.lm_head.weight.grad is not None
        self.assertTrue(torch.isfinite(fp8_model.model.embed_tokens.weight.grad).all().item())
        self.assertGreater(fp8_model.model.embed_tokens.weight.grad.abs().max().item(), 0.0)
        self.assertGreater(fp8_model.lm_head.weight.grad.abs().max().item(), 0.0)

    def test_prestacked_experts_layout(self) -> None:
        base_cfg = qwen4.Qwen4Config.from_json_file(self._ckpt_dir)
        model_disk = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=torch.float32)
        # Re-load from state_dict (which already has pre-stacked gate_up_proj and down_proj).
        prestacked = {k: v.detach().clone() for k, v in model_disk.state_dict().items()}
        model_mem = qwen4.load_qwen4_from_hf(prestacked, base_cfg, device="cpu", dtype=torch.float32)

        prompt = torch.tensor([[1, 9, 27, 45]], dtype=torch.long)
        with torch.no_grad():
            diff = (model_disk(prompt) - model_mem(prompt)).abs().max().item()
        self.assertEqual(diff, 0.0)

    def test_routed_experts_avoids_per_token_weight_copies_and_compiles_bf16(self) -> None:
        base_cfg = qwen4.Qwen4Config.from_json_file(self._ckpt_dir)
        # Use num_tokens * top_k > num_experts so any (T*K, 2*I, H) gather is unmistakable.
        prompt = torch.tensor([[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]], dtype=torch.long)
        routed_pairs = prompt.shape[1] * base_cfg.num_experts_per_tok
        forbidden_gu = (routed_pairs, 2 * base_cfg.moe_intermediate_size, base_cfg.hidden_size)
        forbidden_dn = (routed_pairs, base_cfg.hidden_size, base_cfg.moe_intermediate_size)

        for dt in (torch.bfloat16, torch.float32):
            model = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=dt)
            model.eval()
            recorder = _ShapeRecorder()
            with torch.no_grad(), recorder:
                _ = model(prompt)
            self.assertNotIn(forbidden_gu, recorder.shapes, f"Unexpected (T*K, 2*I, H) gather in {dt}")
            self.assertNotIn(forbidden_dn, recorder.shapes, f"Unexpected (T*K, H, I) gather in {dt}")

        # Verify bfloat16 F.grouped_mm prefill + torch.bmm single-token decode under fullgraph=True.
        bf16_eval = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=torch.bfloat16)
        bf16_eval.eval()
        compiled_bf16: Any = torch.compile(bf16_eval, fullgraph=True)
        bf16_cache_e = bf16_eval.allocate_cache(batch_size=1, max_cache_len=prompt.shape[1] + 2)
        bf16_cache_c = bf16_eval.allocate_cache(batch_size=1, max_cache_len=prompt.shape[1] + 2)
        prefill_pos = torch.arange(prompt.shape[1], dtype=torch.long)
        next_pos = torch.tensor([prompt.shape[1]], dtype=torch.long)
        with torch.no_grad():
            e_pre = bf16_eval(prompt, cache=bf16_cache_e, cache_position=prefill_pos)
            c_pre = cast(torch.Tensor, compiled_bf16(prompt, cache=bf16_cache_c, cache_position=prefill_pos))
            self.assertLess((e_pre.float() - c_pre.float()).abs().max().item(), 2e-2)
            tok = e_pre[:, -1].argmax(dim=-1, keepdim=True)
            e_dec = bf16_eval(tok, cache=bf16_cache_e, cache_position=next_pos)
            c_dec = cast(torch.Tensor, compiled_bf16(tok, cache=bf16_cache_c, cache_position=next_pos))
            self.assertLess((e_dec.float() - c_dec.float()).abs().max().item(), 2e-2)

        # Verify bfloat16 F.grouped_mm training forward + backward under fullgraph=True.
        bf16_eager = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=torch.bfloat16)
        bf16_comp = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=torch.bfloat16)
        targets = torch.tensor([[7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]], dtype=torch.long)

        bf16_eager.zero_grad(set_to_none=True)
        e_logits = bf16_eager(prompt)
        e_loss = F.cross_entropy(e_logits.float().reshape(-1, e_logits.shape[-1]), targets.reshape(-1))
        _backward(e_loss)

        def bf16_loss_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            logits = bf16_comp(x)
            return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))

        compiled_bf16_loss: Any = torch.compile(bf16_loss_fn, fullgraph=True)
        bf16_comp.zero_grad(set_to_none=True)
        c_loss = cast(torch.Tensor, compiled_bf16_loss(prompt, targets))
        _backward(c_loss)
        self.assertLess((e_loss - c_loss).abs().item(), 2e-2)
        layer0_e = cast(qwen4.DecoderLayer, bf16_eager.model.layers[0])
        layer0_c = cast(qwen4.DecoderLayer, bf16_comp.model.layers[0])
        assert layer0_e.mlp.experts.gate_up_proj.grad is not None
        assert layer0_c.mlp.experts.gate_up_proj.grad is not None
        self.assertTrue(torch.isfinite(layer0_c.mlp.experts.gate_up_proj.grad).all().item())
        self.assertGreater(layer0_c.mlp.experts.gate_up_proj.grad.abs().max().item(), 0.0)

    def test_cached_attention_mask_hf_and_padded_shapes(self) -> None:
        model = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=torch.float32)
        model.eval()
        prompt = torch.tensor([[7, 42, 13, 2, 19, 88]], dtype=torch.long)
        next_tok = torch.tensor([[5]], dtype=torch.long)
        seq_len = prompt.shape[1]
        max_len = 16

        # Unmasked cached baseline.
        base_cache = model.allocate_cache(batch_size=1, max_cache_len=max_len)
        with torch.no_grad():
            base_prefill = model(prompt, cache=base_cache, cache_position=torch.arange(seq_len))
            base_decode = model(next_tok, cache=base_cache, cache_position=torch.tensor([seq_len]))

        # 1. HF-style mask of length cur_len < max_cache_len (prefill and decode).
        hf_cache = model.allocate_cache(batch_size=1, max_cache_len=max_len)
        with torch.no_grad():
            hf_prefill = model(
                prompt,
                cache=hf_cache,
                cache_position=torch.arange(seq_len),
                attention_mask=torch.ones((1, seq_len), dtype=torch.long),
            )
            hf_decode = model(
                next_tok,
                cache=hf_cache,
                cache_position=torch.tensor([seq_len]),
                attention_mask=torch.ones((1, seq_len + 1), dtype=torch.long),
            )
        self.assertLess((base_prefill - hf_prefill).abs().max().item(), 1e-6)
        self.assertLess((base_decode - hf_decode).abs().max().item(), 1e-6)

        # 2. Right-padded mask of length max_cache_len (must index token_mask at active pos, not zero tail).
        pad_cache = model.allocate_cache(batch_size=1, max_cache_len=max_len)
        prefill_mask = torch.zeros((1, max_len), dtype=torch.long)
        prefill_mask[:, :seq_len] = 1
        decode_mask = prefill_mask.clone()
        decode_mask[:, seq_len] = 1
        with torch.no_grad():
            pad_prefill = model(prompt, cache=pad_cache, cache_position=torch.arange(seq_len), attention_mask=prefill_mask)
            pad_decode = model(next_tok, cache=pad_cache, cache_position=torch.tensor([seq_len]), attention_mask=decode_mask)
        self.assertLess((base_prefill - pad_prefill).abs().max().item(), 1e-6)
        self.assertLess((base_decode - pad_decode).abs().max().item(), 1e-6)

        # 3. Single-token mask (cur_len == 1) at pos=[0] must not silently broadcast to unused slots.
        one_cache = model.allocate_cache(batch_size=1, max_cache_len=max_len)
        with torch.no_grad():
            one_out = model(
                prompt[:, :1],
                cache=one_cache,
                cache_position=torch.tensor([0]),
                attention_mask=torch.ones((1, 1), dtype=torch.long),
            )
        self.assertLess((base_prefill[:, :1] - one_out).abs().max().item(), 1e-6)

        # 4. Batched left-padded generation: HF-style (B, cur_len) and right-padded (B, max_len) agree.
        batch_prompt = torch.tensor([[0, 0, 7, 42, 13, 2], [7, 42, 13, 2, 19, 88]], dtype=torch.long)
        batch_next = torch.tensor([[19], [5]], dtype=torch.long)
        b_hf_pre_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
        b_hf_dec_mask = torch.cat((b_hf_pre_mask, torch.ones((2, 1), dtype=torch.long)), dim=1)
        b_pad_pre_mask = F.pad(b_hf_pre_mask, (0, max_len - seq_len), value=0)
        b_pad_dec_mask = F.pad(b_hf_dec_mask, (0, max_len - (seq_len + 1)), value=0)

        b_cache_hf = model.allocate_cache(batch_size=2, max_cache_len=max_len)
        b_cache_pad = model.allocate_cache(batch_size=2, max_cache_len=max_len)
        with torch.no_grad():
            bh_pre = model(batch_prompt, cache=b_cache_hf, cache_position=torch.arange(seq_len), attention_mask=b_hf_pre_mask)
            bp_pre = model(batch_prompt, cache=b_cache_pad, cache_position=torch.arange(seq_len), attention_mask=b_pad_pre_mask)
            bh_dec = model(batch_next, cache=b_cache_hf, cache_position=torch.tensor([seq_len]), attention_mask=b_hf_dec_mask)
            bp_dec = model(batch_next, cache=b_cache_pad, cache_position=torch.tensor([seq_len]), attention_mask=b_pad_dec_mask)
        self.assertLess((bh_pre - bp_pre).abs().max().item(), 1e-6)
        self.assertLess((bh_dec - bp_dec).abs().max().item(), 1e-6)
        self.assertLess((base_decode[0] - bh_dec[1]).abs().max().item(), 1e-6)

    def test_config_validation_dequantize_and_loader_checks(self) -> None:
        # Direct Qwen4Config construction populates default layer_types cleanly.
        direct_cfg = qwen4.Qwen4Config(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_experts=2,
            num_experts_per_tok=1,
            hc_count=2,
            hc_lowrank=8,
            ple_embed_dim=32,
        )
        self.assertEqual(
            direct_cfg.layer_types, ("linear_attention", "linear_attention", "linear_attention", "full_attention")
        )
        _ = qwen4.Qwen4ForCausalLM(direct_cfg)

        with self.assertRaisesRegex(ValueError, "layer_types length"):
            qwen4.Qwen4Config(num_hidden_layers=4, layer_types=("linear_attention",))

        # dequantize_fp8 handles non-block 2D scales (1, 1), (N, 1), and (1, K) without reshaping errors.
        w_fp8 = torch.ones((64, 64), dtype=torch.float8_e4m3fn)
        for scale_shape in ((1, 1), (64, 1), (1, 64)):
            scale = torch.full(scale_shape, 2.0, dtype=torch.float32)
            deq = qwen4.dequantize_fp8(w_fp8, scale, (32, 32), torch.float32)
            self.assertEqual(tuple(deq.shape), (64, 64))
            self.assertEqual((deq - 2.0).abs().max().item(), 0.0)

        # Loader rejects unexpected attributes and detects missing weights left on meta.
        base_cfg = qwen4.Qwen4Config.from_json_file(self._ckpt_dir)
        model_disk = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=torch.float32)
        full_state = {k: v.detach().clone() for k, v in model_disk.state_dict().items()}

        with_extra = dict(full_state)
        with_extra["model.embed_tokens.unexpected_extra"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "Unexpected checkpoint key"):
            qwen4.load_qwen4_from_hf(with_extra, base_cfg, device="cpu")

        missing_one = dict(full_state)
        missing_one.pop("lm_head.weight")
        with self.assertRaisesRegex(ValueError, "missing required weights"):
            qwen4.load_qwen4_from_hf(missing_one, base_cfg, device="cpu")

        # Reject stray keys targeting a submodule or plain scalar attribute.
        with_submod = dict(full_state)
        with_submod["model.layers.0.mlp"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "Unexpected checkpoint key"):
            qwen4.load_qwen4_from_hf(with_submod, base_cfg, device="cpu")

        with_scalar = dict(full_state)
        with_scalar["model.layers.1.self_attn.scaling"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "Unexpected checkpoint key"):
            qwen4.load_qwen4_from_hf(with_scalar, base_cfg, device="cpu")

        # Reject parameter and buffer shape mismatches.
        bad_param_shape = dict(full_state)
        bad_param_shape["model.layers.0.attn_hyper_connection.hc_norm.weight"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "Shape mismatch for parameter"):
            qwen4.load_qwen4_from_hf(bad_param_shape, base_cfg, device="cpu")

        bad_buf_shape = dict(full_state)
        bad_buf_shape["model.layers.0.ple.ple_embedding.layer_multipliers"] = torch.zeros(1, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "Shape mismatch for buffer"):
            qwen4.load_qwen4_from_hf(bad_buf_shape, base_cfg, device="cpu")

        # Load raw safetensors shards from tiny_qwen4 to test n-gram shard and per-expert validation.
        raw_shards: dict[str, torch.Tensor] = {}
        for fn in sorted(os.listdir(self._ckpt_dir)):
            if fn.endswith(".safetensors"):
                with _open_safetensors(os.path.join(self._ckpt_dir, fn)) as sf:
                    for k in sf.keys():
                        raw_shards[k] = sf.get_tensor(k)

        # Missing middle n-gram shard (gap: 0, 2, 3) -> contiguity error.
        gap_ngram = dict(raw_shards)
        gap_ngram.pop("model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight")
        with self.assertRaisesRegex(ValueError, "Non-contiguous n-gram shards"):
            qwen4.load_qwen4_from_hf(gap_ngram, base_cfg, device="cpu")

        # Missing trailing n-gram shard (0, 1, 2) -> shape mismatch on packed table.
        short_ngram = dict(raw_shards)
        short_ngram.pop("model.layers.0.ple.ple_embedding.ngram_embedding.shard_3.weight")
        with self.assertRaisesRegex(ValueError, "Shape mismatch for parameter"):
            qwen4.load_qwen4_from_hf(short_ngram, base_cfg, device="cpu")

        # Asymmetric gate_proj/up_proj FP8 scale keys -> ValueError.
        asym_scale = dict(raw_shards)
        for i in range(base_cfg.num_experts):
            asym_scale[f"model.layers.0.mlp.experts.{i}.gate_proj.weight_scale_inv"] = torch.ones((1, 1), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "Asymmetric expert weight_scale_inv"):
            qwen4.load_qwen4_from_hf(asym_scale, base_cfg, device="cpu")

        # Missing expert index -> ValueError (not bare KeyError).
        missing_exp = dict(raw_shards)
        missing_exp.pop("model.layers.0.mlp.experts.2.down_proj.weight")
        with self.assertRaisesRegex(ValueError, "Invalid expert indices"):
            qwen4.load_qwen4_from_hf(missing_exp, base_cfg, device="cpu")

        # Extra expert index >= num_experts -> ValueError.
        extra_exp = dict(raw_shards)
        extra_exp[f"model.layers.0.mlp.experts.{base_cfg.num_experts}.down_proj.weight"] = raw_shards[
            "model.layers.0.mlp.experts.0.down_proj.weight"
        ].clone()
        with self.assertRaisesRegex(ValueError, "Invalid expert indices"):
            qwen4.load_qwen4_from_hf(extra_exp, base_cfg, device="cpu")

    def test_fp8_backward_does_not_save_dequantized_weights(self) -> None:
        block_size = (32, 32)
        in_dim, out_dim, num_experts, inter_dim, top_k = 64, 64, 4, 32, 2
        _manual_seed(0)

        # 1. Frozen FP8 Linear: gradient parity + no dequantized BF16 weight saved (eager & fullgraph=True).
        raw_w = torch.randn(out_dim, in_dim, dtype=torch.bfloat16) * 0.1
        q_w, s_w = _quantize_fp8_blocks(raw_w, block_size)
        deq_w = qwen4.dequantize_fp8(q_w, s_w, block_size, torch.bfloat16)

        fp8_lin = qwen4.Linear(in_dim, out_dim, bias=True, block_size=block_size)
        fp8_lin.weight = torch.nn.Parameter(q_w, requires_grad=False)
        fp8_lin.weight_scale_inv = torch.nn.Parameter(s_w, requires_grad=False)
        assert fp8_lin.bias is not None
        fp8_lin.bias.data = torch.randn(out_dim, dtype=torch.bfloat16) * 0.05

        ref_lin = qwen4.Linear(in_dim, out_dim, bias=True, block_size=block_size)
        ref_lin.weight = torch.nn.Parameter(deq_w.clone(), requires_grad=False)
        assert ref_lin.bias is not None
        ref_lin.bias.data = fp8_lin.bias.data.clone()

        x_fp8 = torch.randn(8, in_dim, dtype=torch.bfloat16, requires_grad=True)
        x_ref = x_fp8.detach().clone().requires_grad_(True)
        grad_mask = torch.randn(8, out_dim, dtype=torch.bfloat16)

        saved_lin: list[tuple[tuple[int, ...], torch.dtype]] = []

        def record_pack(t: torch.Tensor) -> torch.Tensor:
            saved_lin.append((tuple(t.shape), t.dtype))
            return t

        with torch.autograd.graph.saved_tensors_hooks(record_pack, lambda t: t):
            _backward((fp8_lin(x_fp8) * grad_mask).sum())
        _backward((ref_lin(x_ref) * grad_mask).sum())

        assert x_fp8.grad is not None and x_ref.grad is not None
        self.assertLess((x_fp8.grad.float() - x_ref.grad.float()).abs().max().item(), 1e-3)
        self.assertNotIn(((out_dim, in_dim), torch.bfloat16), saved_lin)
        self.assertIn(((out_dim, in_dim), torch.float8_e4m3fn), saved_lin)

        # Verify compiled fullgraph=True FP8 Linear also saves only compact FP8 weight.
        saved_lin.clear()
        x_comp = x_ref.detach().clone().requires_grad_(True)
        fp8_lin.zero_grad(set_to_none=True)
        comp_lin: Any = torch.compile(fp8_lin, fullgraph=True)
        with torch.autograd.graph.saved_tensors_hooks(record_pack, lambda t: t):
            _backward((cast(torch.Tensor, comp_lin(x_comp)) * grad_mask).sum())
        assert x_comp.grad is not None
        self.assertLess((x_comp.grad.float() - x_ref.grad.float()).abs().max().item(), 2e-2)
        self.assertNotIn(((out_dim, in_dim), torch.bfloat16), saved_lin)

        # 2. Frozen FP8 RoutedExperts (grouped bf16, batched decode, and per-expert fp32): no dequantized banks saved.
        cfg = qwen4.Qwen4Config(
            hidden_size=in_dim,
            num_hidden_layers=1,
            layer_types=("linear_attention",),
            moe_intermediate_size=inter_dim,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            fp8_block_size=block_size,
        )
        raw_gu = torch.randn(num_experts, 2 * inter_dim, in_dim, dtype=torch.bfloat16) * 0.1
        raw_dn = torch.randn(num_experts, in_dim, inter_dim, dtype=torch.bfloat16) * 0.1
        q_gu_list: list[torch.Tensor] = []
        s_gu_list: list[torch.Tensor] = []
        q_dn_list: list[torch.Tensor] = []
        s_dn_list: list[torch.Tensor] = []
        for e in range(num_experts):
            qg, sg = _quantize_fp8_blocks(raw_gu[e], block_size)
            qd, sd = _quantize_fp8_blocks(raw_dn[e], block_size)
            q_gu_list.append(qg)
            s_gu_list.append(sg)
            q_dn_list.append(qd)
            s_dn_list.append(sd)
        q_gu, s_gu = torch.stack(q_gu_list), torch.stack(s_gu_list)
        q_dn, s_dn = torch.stack(q_dn_list), torch.stack(s_dn_list)

        fp8_exp = qwen4.RoutedExperts(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, cfg.fp8_block_size)
        fp8_exp.gate_up_proj = torch.nn.Parameter(q_gu, requires_grad=False)
        fp8_exp.gate_up_proj_scale_inv = torch.nn.Parameter(s_gu, requires_grad=False)
        fp8_exp.down_proj = torch.nn.Parameter(q_dn, requires_grad=False)
        fp8_exp.down_proj_scale_inv = torch.nn.Parameter(s_dn, requires_grad=False)

        for num_tokens, dt in ((6, torch.bfloat16), (2, torch.bfloat16), (6, torch.float32)):
            ref_exp = qwen4.RoutedExperts(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, cfg.fp8_block_size)
            ref_exp.gate_up_proj = torch.nn.Parameter(
                qwen4.dequantize_fp8(q_gu, s_gu, block_size, dt), requires_grad=False
            )
            ref_exp.down_proj = torch.nn.Parameter(
                qwen4.dequantize_fp8(q_dn, s_dn, block_size, dt), requires_grad=False
            )
            idx = torch.randint(0, num_experts, (num_tokens, top_k))
            w_tok = F.softmax(torch.randn(num_tokens, top_k), dim=-1).to(dt)
            xe = torch.randn(num_tokens, in_dim, dtype=dt, requires_grad=True)
            xr = xe.detach().clone().requires_grad_(True)
            gm = torch.randn(num_tokens, in_dim, dtype=dt)

            saved_exp: list[tuple[tuple[int, ...], torch.dtype]] = []

            def pack_exp(t: torch.Tensor) -> torch.Tensor:
                saved_exp.append((tuple(t.shape), t.dtype))
                return t

            with torch.autograd.graph.saved_tensors_hooks(pack_exp, lambda t: t):
                _backward((fp8_exp(xe, idx, w_tok) * gm).sum())
            _backward((ref_exp(xr, idx, w_tok) * gm).sum())

            assert xe.grad is not None and xr.grad is not None
            tol = 1e-2 if dt == torch.bfloat16 else 1e-4
            self.assertLess((xe.grad.float() - xr.grad.float()).abs().max().item(), tol)
            self.assertNotIn(((num_experts, 2 * inter_dim, in_dim), dt), saved_exp)
            self.assertNotIn(((num_experts, in_dim, inter_dim), dt), saved_exp)
            self.assertNotIn(((2 * inter_dim, in_dim), dt), saved_exp)
            self.assertNotIn(((in_dim, inter_dim), dt), saved_exp)

    def test_batched_decode_uses_active_expert_bmm(self) -> None:
        _manual_seed(1)
        cfg = qwen4.Qwen4Config(
            hidden_size=32,
            num_hidden_layers=1,
            layer_types=("linear_attention",),
            moe_intermediate_size=16,
            num_experts=16,
            num_experts_per_tok=2,
            fp8_block_size=(16, 16),
        )
        experts = qwen4.RoutedExperts(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, cfg.fp8_block_size)
        experts.gate_up_proj.data = torch.randn(16, 32, 32, dtype=torch.bfloat16) * 0.1
        experts.down_proj.data = torch.randn(16, 32, 16, dtype=torch.bfloat16) * 0.1

        # B=4, top_k=2 -> 8 <= 16 active expert pairs must take _forward_decode (torch.bmm).
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        idx = torch.tensor([[0, 3], [5, 7], [2, 11], [14, 15]], dtype=torch.long)
        weights = F.softmax(torch.randn(4, 2), dim=-1).to(torch.bfloat16)

        recorder = _ShapeRecorder()
        with torch.no_grad():
            with recorder:
                out_decode = experts(x, idx, weights)
            ref = torch.zeros_like(x)
            for t_i in range(x.shape[0]):
                for s_i in range(idx.shape[1]):
                    e = int(idx[t_i, s_i].item())
                    g, u = F.linear(x[t_i : t_i + 1], experts.gate_up_proj[e]).chunk(2, dim=-1)
                    ref[t_i] += F.linear(F.silu(g) * u, experts.down_proj[e])[0] * weights[t_i, s_i]
        self.assertLess((out_decode.float() - ref.float()).abs().max().item(), 2e-2)
        self.assertIn((8, 32, 32), recorder.shapes)
        self.assertNotIn((16, 32, 32), recorder.shapes)

        compiled_exp: Any = torch.compile(experts, fullgraph=True)
        with torch.no_grad():
            out_comp = cast(torch.Tensor, compiled_exp(x, idx, weights))
        self.assertLess((out_decode.float() - out_comp.float()).abs().max().item(), 2e-2)

        # Under grad with trainable BF16 experts, small-batch calls must use grouped dispatch
        # rather than retaining (T*K, 2*I, H) / (T*K, H, I) weight copies in autograd.
        x_train = x.detach().clone().requires_grad_(True)
        train_recorder = _ShapeRecorder()
        experts.zero_grad(set_to_none=True)
        with train_recorder:
            train_out = experts(x_train, idx, weights)
        _backward(train_out.sum())
        self.assertNotIn((8, 32, 32), train_recorder.shapes)
        self.assertNotIn((8, 32, 16), train_recorder.shapes)
        assert x_train.grad is not None and experts.gate_up_proj.grad is not None
        self.assertTrue(torch.isfinite(x_train.grad).all().item())
        self.assertGreater(experts.gate_up_proj.grad.abs().max().item(), 0.0)

    def test_load_from_mapping_releases_unreferenced_tensors(self) -> None:
        base_cfg = qwen4.Qwen4Config.from_json_file(self._ckpt_dir)
        refs: dict[str, weakref.ReferenceType[torch.Tensor]] = {}

        def build_raw_mapping() -> dict[str, torch.Tensor]:
            tensors: dict[str, torch.Tensor] = {}
            for fn in sorted(os.listdir(self._ckpt_dir)):
                if fn.endswith(".safetensors"):
                    with _open_safetensors(os.path.join(self._ckpt_dir, fn)) as sf:
                        for k in sf.keys():
                            tensors[k] = sf.get_tensor(k)
            skipped = torch.zeros((16, 16), dtype=torch.bfloat16)
            tensors["model.visual.patch_embed.proj.weight"] = skipped
            refs["skipped"] = weakref.ref(skipped)
            refs["ngram_shard"] = weakref.ref(tensors["model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"])
            refs["expert_shard"] = weakref.ref(tensors["model.layers.0.mlp.experts.0.gate_proj.weight"])
            return tensors

        observed_mid_load: dict[str, bool] = {"skipped": False, "ngram_shard": False, "expert_shard": False}

        class _MidLoadProbe(TorchDispatchMode):
            def __init__(self) -> None:
                init_fn = cast(Callable[[TorchDispatchMode], None], getattr(TorchDispatchMode, "__init__"))
                init_fn(self)

            def __torch_dispatch__(
                self,
                func: Callable[..., Any],
                types: tuple[type, ...],
                args: tuple[Any, ...] = (),
                kwargs: dict[str, Any] | None = None,
            ) -> Any:
                out: Any = func(*args, **(kwargs or {}))
                for name in observed_mid_load:
                    if not observed_mid_load[name] and name in refs and refs[name]() is None:
                        observed_mid_load[name] = True
                return out

        with _MidLoadProbe():
            model = qwen4.load_qwen4_from_hf(build_raw_mapping(), base_cfg, device="cpu")
        self.assertTrue(observed_mid_load["skipped"], "skipped tensor was not freed during load_qwen4_from_hf")
        self.assertTrue(observed_mid_load["ngram_shard"], "n-gram shard was not freed during load_qwen4_from_hf")
        self.assertTrue(observed_mid_load["expert_shard"], "expert shard was not freed during load_qwen4_from_hf")
        gc.collect()
        self.assertIsNone(refs["skipped"]())
        self.assertIsNone(refs["ngram_shard"]())
        self.assertIsNone(refs["expert_shard"]())
        self.assertIsNotNone(model.lm_head.weight)

    def test_left_padded_batch_matches_hf(self) -> None:
        hf_f32 = _load_hf_model(self._ckpt_dir, torch.float32)
        hf_f32.eval()
        our_f32 = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=torch.float32)
        our_f32.eval()

        ids = torch.tensor([[0, 0, 7, 42, 13, 2, 19, 88], [7, 42, 13, 2, 19, 88, 5, 101]], dtype=torch.long)
        mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)

        with torch.no_grad():
            hf_logits = cast(torch.Tensor, hf_f32(input_ids=ids, attention_mask=mask, use_cache=False).logits)
            our_logits = our_f32(ids, attention_mask=mask)
            our_unpad = our_f32(ids[0:1, 2:])

        self.assertLess((hf_logits[1] - our_logits[1]).abs().max().item(), 1e-3)
        self.assertLess((hf_logits[0, 2:] - our_logits[0, 2:]).abs().max().item(), 1e-3)
        self.assertLess((our_unpad[0] - our_logits[0, 2:]).abs().max().item(), 1e-3)

    def test_torch_compile_fullgraph_multiple_seq_lens(self) -> None:
        model = qwen4.load_qwen4_from_hf(self._ckpt_dir, device="cpu", dtype=torch.float32)
        model.eval()
        compiled: Any = torch.compile(model, fullgraph=True)

        # Exercise multiple lengths including >64 tokens (crossing chunk boundary in _chunk_gated_delta_rule).
        for seq_len in (12, 6, 8, 70):
            x = (torch.arange(seq_len, dtype=torch.long) % 200 + 1).unsqueeze(0)
            with torch.no_grad():
                eager_out = model(x)
                comp_out = cast(torch.Tensor, compiled(x))
            self.assertLess((eager_out - comp_out).abs().max().item(), 1e-4, f"mismatch at seq_len={seq_len}")


if __name__ == "__main__":
    unittest.main()
