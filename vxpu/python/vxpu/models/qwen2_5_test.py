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

"""Unit tests for the pure-PyTorch Qwen2.5 causal language model."""

from __future__ import annotations

import ast
from collections.abc import Callable
import inspect
import json
import math
import os
import tempfile
from typing import Any, cast
import unittest

import safetensors.torch as safetensors_torch
import torch
import torch.nn.functional as F

from vxpu.models import dequantize_fp8, qwen2_5


def _backward(loss: torch.Tensor) -> None:
    fn: Callable[[], object] = getattr(loss, "backward")
    fn()


def _manual_seed(seed: int) -> None:
    fn = cast(Callable[[int], object], getattr(torch, "manual_seed"))
    fn(seed)


def _save_safetensors(tensors: dict[str, torch.Tensor], path: str) -> None:
    fn = cast(Callable[[dict[str, torch.Tensor], str], None], getattr(safetensors_torch, "save_file"))
    fn(tensors, path)


def _quantize_fp8_blocks(
    weight: torch.Tensor, block_size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes a 2D weight tensor (N, K) into float8_e4m3fn + [ceil(N/bn), ceil(K/bk)] scale_inv."""
    n, k = weight.shape
    bn, bk = block_size
    n_blocks = math.ceil(n / bn)
    k_blocks = math.ceil(k / bk)
    w = F.pad(weight.float(), (0, k_blocks * bk - k, 0, n_blocks * bn - n))
    blocks = w.view(n_blocks, bn, k_blocks, bk)
    max_fp8 = float(torch.finfo(torch.float8_e4m3fn).max)
    scale_inv = (blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6) / max_fp8).to(torch.float32)
    q = (blocks / scale_inv[:, None, :, None]).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn)
    return q.reshape(n_blocks * bn, k_blocks * bk)[:n, :k].contiguous(), scale_inv.contiguous()


def _build_tiny_hf_qwen2(
    out_dir: str,
    *,
    tie_word_embeddings: bool = False,
    seed: int = 7,
) -> Any:
    """Creates and saves a tiny HF Qwen2ForCausalLM checkpoint with non-zero QKV biases."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    _manual_seed(seed)
    hf_cfg: Any = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 1000000.0, "rope_type": "default"},
        tie_word_embeddings=tie_word_embeddings,
        use_sliding_window=False,
    )
    hf_model: Any = Qwen2ForCausalLM(hf_cfg)
    with torch.no_grad():
        for name, param in hf_model.named_parameters():
            if name.endswith(".bias"):
                param.copy_(torch.randn_like(param) * 0.05)
    hf_model.eval()
    hf_model.save_pretrained(out_dir)
    return hf_model


class Qwen2_5Test(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    _untied_dir: str
    _tied_dir: str
    _hf_untied: Any
    _hf_tied: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._untied_dir = os.path.join(cls._tmpdir.name, "tiny_qwen2_5_untied")
        cls._tied_dir = os.path.join(cls._tmpdir.name, "tiny_qwen2_5_tied")
        cls._hf_untied = _build_tiny_hf_qwen2(cls._untied_dir, tie_word_embeddings=False, seed=7)
        cls._hf_tied = _build_tiny_hf_qwen2(cls._tied_dir, tie_word_embeddings=True, seed=11)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_no_vxpu_imports(self) -> None:
        sibling_modules = {"hf_loader", "layers"}
        tree = ast.parse(inspect.getsource(qwen2_5))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("vxpu"), f"Unexpected vxpu import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 1:
                    self.assertIn(mod, sibling_modules, f"Unexpected relative import: .{mod}")
                else:
                    self.assertEqual(node.level, 0, f"Unexpected relative import: {mod}")
                    self.assertFalse(mod.startswith("vxpu"), f"Unexpected vxpu import: {mod}")

    def test_load_hf_safetensors_and_mapping_untied_and_tied(self) -> None:
        prompt = torch.tensor([[3, 19, 42, 7, 101, 55]], dtype=torch.long)

        # Untied checkpoint: directory load (fp32 and bf16) and in-memory mapping load match HF.
        our_f32 = qwen2_5.load_qwen2_5_from_hf(self._untied_dir, device="cpu", dtype=torch.float32)
        our_bf16 = qwen2_5.load_qwen2_5_from_hf(self._untied_dir, device="cpu", dtype=torch.bfloat16)
        cfg = qwen2_5.Qwen2_5Config.from_json_file(self._untied_dir)
        mem_tensors = {k: v.detach().clone() for k, v in self._hf_untied.state_dict().items()}
        our_mem = qwen2_5.load_qwen2_5_from_hf(mem_tensors, cfg, device="cpu", dtype=torch.float32)

        with torch.no_grad():
            hf_logits = cast(torch.Tensor, self._hf_untied(input_ids=prompt, use_cache=False).logits)
            f32_logits = our_f32(prompt)
            mem_logits = our_mem(prompt)
            bf16_logits = our_bf16(prompt)
        self.assertLess((hf_logits - f32_logits).abs().max().item(), 1e-4)
        self.assertEqual((f32_logits - mem_logits).abs().max().item(), 0.0)
        self.assertLess((hf_logits - bf16_logits.float()).abs().max().item(), 2e-2)

        # Tied checkpoint: lm_head.weight omitted from safetensors must tie to embed_tokens.weight.
        tied_model = qwen2_5.load_qwen2_5_from_hf(self._tied_dir, device="cpu", dtype=torch.float32)
        self.assertIs(tied_model.lm_head.weight, tied_model.model.embed_tokens.weight)
        tied_cfg = qwen2_5.Qwen2_5Config.from_json_file(self._tied_dir)
        tied_mem_tensors = {
            k: v.detach().clone() for k, v in self._hf_tied.state_dict().items() if k != "lm_head.weight"
        }
        tied_from_mem = qwen2_5.load_qwen2_5_from_hf(tied_mem_tensors, tied_cfg, device="cpu", dtype=torch.float32)
        self.assertIs(tied_from_mem.lm_head.weight, tied_from_mem.model.embed_tokens.weight)
        with torch.no_grad():
            hf_tied_logits = cast(torch.Tensor, self._hf_tied(input_ids=prompt, use_cache=False).logits)
            our_tied_logits = tied_model(prompt)
            mem_tied_logits = tied_from_mem(prompt)
        self.assertLess((hf_tied_logits - our_tied_logits).abs().max().item(), 1e-4)
        self.assertEqual((our_tied_logits - mem_tied_logits).abs().max().item(), 0.0)

        # Config validation and loader error checks.
        custom_cfg = qwen2_5.Qwen2_5Config.from_dict({
            "model_type": "qwen2",
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 24,
            "rope_theta": 500000.0,
            "rope_scaling": {"type": "default"},
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32]},
        })
        self.assertEqual(custom_cfg.head_dim, 24)
        self.assertEqual(custom_cfg.rope_theta, 500000.0)
        self.assertEqual(custom_cfg.fp8_block_size, (32, 32))

        with self.assertRaisesRegex(ValueError, "does not support model_type"):
            qwen2_5.Qwen2_5Config.from_dict({"model_type": "llama"})
        with self.assertRaisesRegex(ValueError, "does not support sliding-window attention"):
            qwen2_5.Qwen2_5Config.from_dict({"model_type": "qwen2", "use_sliding_window": True, "sliding_window": 32})
        with self.assertRaisesRegex(ValueError, "does not support rope_type"):
            qwen2_5.Qwen2_5Config.from_dict({"model_type": "qwen2", "rope_parameters": {"rope_type": "yarn"}})
        with self.assertRaisesRegex(ValueError, "does not support rope_scaling"):
            qwen2_5.Qwen2_5Config.from_dict({"model_type": "qwen2", "rope_scaling": {"type": "yarn", "factor": 4.0}})
        with self.assertRaisesRegex(ValueError, "config is required"):
            qwen2_5.load_qwen2_5_from_hf(mem_tensors)
        missing = dict(mem_tensors)
        missing.pop("lm_head.weight")
        with self.assertRaisesRegex(ValueError, "missing required weights"):
            qwen2_5.load_qwen2_5_from_hf(missing, cfg, device="cpu")

    def test_block_fp8_checkpoint_loading_equivalence_and_backward(self) -> None:
        with open(os.path.join(self._untied_dir, "config.json"), encoding="utf-8") as f:
            base_cfg: dict[str, Any] = json.load(f)

        block_size = (32, 32)
        fp8_raw_cfg: dict[str, Any] = {
            **base_cfg,
            "dtype": "bfloat16",
            "quantization_config": {"quant_method": "fp8", "weight_block_size": list(block_size)},
        }
        fp8_cfg = qwen2_5.Qwen2_5Config.from_dict(fp8_raw_cfg)
        self.assertEqual(fp8_cfg.fp8_block_size, block_size)

        fp8_tensors: dict[str, torch.Tensor] = {}
        ref_bf16_tensors: dict[str, torch.Tensor] = {}
        for key, tensor in self._hf_untied.state_dict().items():
            t_bf16 = tensor.detach().to(torch.bfloat16).contiguous()
            if t_bf16.ndim == 2 and key.endswith(".weight") and not any(s in key for s in ("embed_tokens", "lm_head")):
                q_w, scale_inv = _quantize_fp8_blocks(t_bf16, block_size)
                fp8_tensors[key] = q_w
                fp8_tensors[f"{key}_scale_inv"] = scale_inv
                ref_bf16_tensors[key] = dequantize_fp8(q_w, scale_inv, block_size, torch.bfloat16).contiguous()
            else:
                fp8_tensors[key] = t_bf16
                ref_bf16_tensors[key] = t_bf16

        with tempfile.TemporaryDirectory() as fp8_dir:
            with open(os.path.join(fp8_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(fp8_raw_cfg, f)
            _save_safetensors(fp8_tensors, os.path.join(fp8_dir, "model.safetensors"))
            fp8_disk = qwen2_5.load_qwen2_5_from_hf(fp8_dir, device="cpu")
            fp8_mem = qwen2_5.load_qwen2_5_from_hf(fp8_tensors, fp8_cfg, device="cpu")
            ref_model = qwen2_5.load_qwen2_5_from_hf(ref_bf16_tensors, fp8_cfg, device="cpu")

        layer0 = cast(qwen2_5.Qwen2_5DecoderLayer, fp8_disk.model.layers[0])
        self.assertEqual(layer0.self_attn.q_proj.weight.dtype, torch.float8_e4m3fn)
        self.assertIsNotNone(layer0.self_attn.q_proj.weight_scale_inv)
        self.assertIsNotNone(layer0.self_attn.q_proj.bias)

        prompt = torch.tensor([[5, 13, 29, 77, 18, 9]], dtype=torch.long)
        with torch.no_grad():
            disk_logits = fp8_disk(prompt)
            mem_logits = fp8_mem(prompt)
            ref_logits = ref_model(prompt)
        self.assertEqual((disk_logits - mem_logits).abs().max().item(), 0.0)
        self.assertLess((disk_logits.float() - ref_logits.float()).abs().max().item(), 1e-4)

        targets = torch.tensor([[13, 29, 77, 18, 9, 2]], dtype=torch.long)
        fp8_disk.zero_grad(set_to_none=True)
        loss = F.cross_entropy(fp8_disk(prompt).float().reshape(-1, fp8_cfg.vocab_size), targets.reshape(-1))
        _backward(loss)
        self.assertTrue(torch.isfinite(loss).item())
        assert fp8_disk.model.embed_tokens.weight.grad is not None
        assert layer0.self_attn.q_proj.bias is not None and layer0.self_attn.q_proj.bias.grad is not None
        self.assertGreater(fp8_disk.model.embed_tokens.weight.grad.abs().max().item(), 0.0)
        self.assertGreater(layer0.self_attn.q_proj.bias.grad.abs().max().item(), 0.0)

    def test_prefill_and_cached_decode_with_and_without_left_padding(self) -> None:
        model = qwen2_5.load_qwen2_5_from_hf(self._untied_dir, device="cpu", dtype=torch.float32)
        model.eval()

        full_seq = torch.tensor([[7, 42, 13, 2, 19, 88, 5, 101, 23, 64]], dtype=torch.long)
        prefill_len = 6
        max_len = 16

        with torch.no_grad():
            full_logits = model(full_seq)

        # Unpadded incremental decode matches full prefill at every position.
        cache = model.allocate_cache(batch_size=1, max_cache_len=max_len)
        with torch.no_grad():
            pre_logits = model(
                full_seq[:, :prefill_len],
                cache=cache,
                cache_position=torch.arange(prefill_len, dtype=torch.long),
            )
            self.assertLess((full_logits[:, :prefill_len] - pre_logits).abs().max().item(), 1e-5)

            for pos_idx in range(prefill_len, full_seq.shape[1]):
                step_logits = model(
                    full_seq[:, pos_idx : pos_idx + 1],
                    cache=cache,
                    cache_position=torch.tensor([pos_idx], dtype=torch.long),
                )
                self.assertLess(
                    (full_logits[:, pos_idx : pos_idx + 1] - step_logits).abs().max().item(),
                    1e-5,
                    f"decode mismatch at position {pos_idx}",
                )

            cache.reset()
            reset_logits = model(
                full_seq[:, :prefill_len],
                cache=cache,
                cache_position=torch.arange(prefill_len, dtype=torch.long),
            )
            self.assertEqual((pre_logits - reset_logits).abs().max().item(), 0.0)

            # Mixed model/cache dtype (fp32 model with bfloat16 KV cache) keeps model output dtype.
            mixed_cache = model.allocate_cache(batch_size=1, max_cache_len=max_len, dtype=torch.bfloat16)
            mixed_pre = model(
                full_seq[:, :prefill_len],
                cache=mixed_cache,
                cache_position=torch.arange(prefill_len, dtype=torch.long),
            )
            mixed_step = model(
                full_seq[:, prefill_len : prefill_len + 1],
                cache=mixed_cache,
                cache_position=torch.tensor([prefill_len], dtype=torch.long),
            )
            self.assertEqual(mixed_pre.dtype, torch.float32)
            self.assertEqual(mixed_step.dtype, torch.float32)
            self.assertLess((full_logits[:, :prefill_len] - mixed_pre).abs().max().item(), 2e-2)
            self.assertLess((full_logits[:, prefill_len : prefill_len + 1] - mixed_step).abs().max().item(), 2e-2)

        # Batched left-padded prefill + decode (both HF-style cur_len and right-padded max_len masks).
        pad_seq_a = torch.tensor([[0, 0, 7, 42, 13, 2]], dtype=torch.long)
        unpad_seq_a = torch.tensor([[7, 42, 13, 2, 19, 88]], dtype=torch.long)
        batch_prompt = torch.cat((pad_seq_a, full_seq[:, :prefill_len]), dim=0)
        batch_next_0 = torch.tensor([[19], [full_seq[0, prefill_len].item()]], dtype=torch.long)
        batch_next_1 = torch.tensor([[88], [full_seq[0, prefill_len + 1].item()]], dtype=torch.long)

        hf_pre_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
        hf_dec0_mask = torch.cat((hf_pre_mask, torch.ones((2, 1), dtype=torch.long)), dim=1)
        hf_dec1_mask = torch.cat((hf_dec0_mask, torch.ones((2, 1), dtype=torch.long)), dim=1)
        pad_pre_mask = F.pad(hf_pre_mask, (0, max_len - prefill_len), value=0)
        pad_dec0_mask = F.pad(hf_dec0_mask, (0, max_len - (prefill_len + 1)), value=0)
        pad_dec1_mask = F.pad(hf_dec1_mask, (0, max_len - (prefill_len + 2)), value=0)

        cache_hf = model.allocate_cache(batch_size=2, max_cache_len=max_len)
        cache_pad = model.allocate_cache(batch_size=2, max_cache_len=max_len)
        with torch.no_grad():
            ref_a = model(unpad_seq_a)
            bh_pre = model(
                batch_prompt, cache=cache_hf, cache_position=torch.arange(prefill_len), attention_mask=hf_pre_mask
            )
            bp_pre = model(
                batch_prompt, cache=cache_pad, cache_position=torch.arange(prefill_len), attention_mask=pad_pre_mask
            )
            bh_d0 = model(
                batch_next_0, cache=cache_hf, cache_position=torch.tensor([prefill_len]), attention_mask=hf_dec0_mask
            )
            bp_d0 = model(
                batch_next_0, cache=cache_pad, cache_position=torch.tensor([prefill_len]), attention_mask=pad_dec0_mask
            )
            bh_d1 = model(
                batch_next_1,
                cache=cache_hf,
                cache_position=torch.tensor([prefill_len + 1]),
                attention_mask=hf_dec1_mask,
            )
            bp_d1 = model(
                batch_next_1,
                cache=cache_pad,
                cache_position=torch.tensor([prefill_len + 1]),
                attention_mask=pad_dec1_mask,
            )

        self.assertTrue(torch.isfinite(bh_pre).all().item())
        self.assertLess((bh_pre - bp_pre).abs().max().item(), 1e-6)
        self.assertLess((bh_d0 - bp_d0).abs().max().item(), 1e-6)
        self.assertLess((bh_d1 - bp_d1).abs().max().item(), 1e-6)
        self.assertLess((ref_a[0, :4] - bh_pre[0, 2:]).abs().max().item(), 1e-5)
        self.assertLess((ref_a[0, 4:5] - bh_d0[0]).abs().max().item(), 1e-5)
        self.assertLess((ref_a[0, 5:6] - bh_d1[0]).abs().max().item(), 1e-5)
        self.assertLess((full_logits[0, prefill_len : prefill_len + 1] - bh_d0[1]).abs().max().item(), 1e-5)
        self.assertLess((full_logits[0, prefill_len + 1 : prefill_len + 2] - bh_d1[1]).abs().max().item(), 1e-5)

    def test_torch_compile_fullgraph_prefill_decode_and_training(self) -> None:
        model = qwen2_5.load_qwen2_5_from_hf(self._untied_dir, device="cpu", dtype=torch.float32)
        model.eval()
        prompt = torch.tensor([[5, 11, 29, 4, 77, 18]], dtype=torch.long)
        max_len = 16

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

        eager_train = qwen2_5.load_qwen2_5_from_hf(self._untied_dir, device="cpu", dtype=torch.float32)
        comp_train = qwen2_5.load_qwen2_5_from_hf(self._untied_dir, device="cpu", dtype=torch.float32)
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


if __name__ == "__main__":
    unittest.main()
