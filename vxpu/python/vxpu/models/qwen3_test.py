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

"""Unit tests for the pure-PyTorch Qwen3 and Qwen3-MoE causal LM."""

from __future__ import annotations

import ast
from collections.abc import Callable
import importlib
import importlib.util
import inspect
import json
import math
import os
import tempfile
from typing import Any, cast
import unittest

import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F

from vxpu.models import dequantize_fp8, generate, hf_loader, lora, qwen3

_SAVE_FILE = cast(Callable[[dict[str, torch.Tensor], str], None], getattr(st, "save_file"))


def _backward(loss: torch.Tensor) -> None:
    cast(Callable[[], None], getattr(loss, "backward"))()


def _init_weights(model: nn.Module, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name and name.endswith(".weight"):
                param.copy_(1.0 + 0.05 * torch.randn(param.shape, generator=gen, dtype=torch.float32).to(param.dtype))
            else:
                param.copy_((0.05 * torch.randn(param.shape, generator=gen, dtype=torch.float32)).to(param.dtype))


def _quantize_fp8_blocks(weight: torch.Tensor, block_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    bn, bk = block_size
    n, k = weight.shape
    sn, sk = math.ceil(n / bn), math.ceil(k / bk)
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    q = torch.empty((n, k), dtype=torch.float8_e4m3fn)
    scales = torch.empty((sn, sk), dtype=torch.float32)
    w_f32 = weight.float()
    for i in range(sn):
        r0, r1 = i * bn, min((i + 1) * bn, n)
        for j in range(sk):
            c0, c1 = j * bk, min((j + 1) * bk, k)
            blk = w_f32[r0:r1, c0:c1]
            scale = max(float(blk.abs().max().item()) / fp8_max, 1e-6)
            scales[i, j] = scale
            q[r0:r1, c0:c1] = (blk / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return q, scales


def _unpack_experts_to_hf_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        if key.endswith(".mlp.experts.gate_up_proj"):
            prefix = key[: -len(".gate_up_proj")]
            for e in range(tensor.shape[0]):
                g, u = tensor[e].chunk(2, dim=0)
                out[f"{prefix}.{e}.gate_proj.weight"] = g.contiguous()
                out[f"{prefix}.{e}.up_proj.weight"] = u.contiguous()
        elif key.endswith(".mlp.experts.down_proj"):
            prefix = key[: -len(".down_proj")]
            for e in range(tensor.shape[0]):
                out[f"{prefix}.{e}.down_proj.weight"] = tensor[e].contiguous()
        else:
            out[key] = tensor
    return out


def _tiny_dense_config(
    *,
    head_dim: int = 8,
    attention_bias: bool = False,
    tie_word_embeddings: bool = False,
    dtype: torch.dtype = torch.float32,
) -> qwen3.Qwen3Config:
    return qwen3.Qwen3Config(
        model_type="qwen3",
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        attention_bias=attention_bias,
        tie_word_embeddings=tie_word_embeddings,
        dtype=dtype,
    )


def _tiny_moe_config(
    *,
    num_hidden_layers: int = 3,
    num_experts: int = 4,
    num_experts_per_tok: int = 2,
    moe_intermediate_size: int = 16,
    decoder_sparse_step: int = 1,
    mlp_only_layers: tuple[int, ...] = (0,),
    norm_topk_prob: bool = True,
    tie_word_embeddings: bool = False,
    fp8_block_size: tuple[int, int] = (128, 128),
    dtype: torch.dtype = torch.float32,
) -> qwen3.Qwen3Config:
    return qwen3.Qwen3Config(
        model_type="qwen3_moe",
        vocab_size=128,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=tie_word_embeddings,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=moe_intermediate_size,
        decoder_sparse_step=decoder_sparse_step,
        mlp_only_layers=mlp_only_layers,
        norm_topk_prob=norm_topk_prob,
        fp8_block_size=fp8_block_size,
        dtype=dtype,
    )


class Qwen3Test(unittest.TestCase):
    def test_module_has_no_vxpu_runtime_imports(self) -> None:
        tree = ast.parse(inspect.getsource(qwen3))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(
                        alias.name.startswith(("vxpu", "torch_vxpu")),
                        f"Forbidden runtime import in qwen3.py: {alias.name}",
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level > 0:
                    self.assertIn(mod, ("hf_loader", "layers"), f"Unexpected relative import: {mod}")
                else:
                    self.assertFalse(
                        mod.startswith(("vxpu", "torch_vxpu")),
                        f"Forbidden runtime import in qwen3.py: {mod}",
                    )

    def test_config_parsing_and_validation(self) -> None:
        dense_cfg = qwen3.Qwen3Config.from_dict({
            "model_type": "qwen3",
            "vocab_size": 151936,
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
            "layer_types": ["full_attention"] * 28,
            "use_sliding_window": False,
            "sliding_window": 4096,
            "tie_word_embeddings": True,
            "torch_dtype": "bfloat16",
        })
        self.assertEqual(dense_cfg.model_type, "qwen3")
        self.assertEqual(dense_cfg.head_dim, 128)
        self.assertEqual(dense_cfg.num_experts, 0)
        self.assertFalse(dense_cfg.is_moe_layer(0))

        moe_cfg = qwen3.Qwen3Config.from_dict({
            "model_type": "qwen3_moe",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "decoder_sparse_step": 2,
            "mlp_only_layers": [1],
            "norm_topk_prob": True,
        })
        self.assertEqual(moe_cfg.model_type, "qwen3_moe")
        self.assertEqual(moe_cfg.num_experts, 8)
        self.assertEqual(moe_cfg.head_dim, 16)
        self.assertEqual([moe_cfg.is_moe_layer(i) for i in range(4)], [False, False, False, True])

        # Explicit None fields fall back to defaults cleanly.
        null_cfg = qwen3.Qwen3Config.from_dict({
            "model_type": "qwen3",
            "hidden_act": None,
            "vocab_size": None,
            "hidden_size": None,
            "intermediate_size": None,
            "num_hidden_layers": None,
            "num_attention_heads": None,
            "num_key_value_heads": None,
            "rms_norm_eps": None,
            "rope_theta": None,
            "attention_bias": None,
            "tie_word_embeddings": None,
            "dtype": None,
            "torch_dtype": None,
        })
        self.assertEqual(null_cfg.num_key_value_heads, null_cfg.num_attention_heads)
        self.assertEqual(null_cfg.dtype, torch.bfloat16)

        # Constructing with num_experts > 0 promotes model_type to qwen3_moe.
        promoted = qwen3.Qwen3Config(
            hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
        )
        self.assertEqual(promoted.model_type, "qwen3_moe")

        # Invalid configs raise ValueError.
        for bad in (
            {"model_type": "qwen2"},
            {"model_type": "qwen3", "hidden_act": "gelu"},
            {"model_type": "qwen3", "use_sliding_window": True, "sliding_window": 128},
            {"model_type": "qwen3", "layer_types": ["full_attention", "sliding_attention"]},
            {"model_type": "qwen3", "rope_parameters": {"rope_type": "yarn"}},
            {"model_type": "qwen3", "rope_parameters": {"rope_type": ""}},
            {"model_type": "qwen3", "rope_scaling": {"type": "yarn", "factor": 4.0}},
            {"model_type": "qwen3", "rope_scaling": {"factor": 4.0}},
            {"model_type": "qwen3", "rope_scaling": {"mrope_section": [24, 20, 20]}},
            {"model_type": "qwen3", "rope_scaling": {"rope_type": "", "factor": 4.0}},
            {"model_type": "qwen3", "partial_rotary_factor": 0.5},
            {"model_type": "qwen3", "rope_parameters": {"partial_rotary_factor": None}, "partial_rotary_factor": 0.5},
            {"model_type": "qwen3_moe", "num_experts": 4, "num_experts_per_tok": 5, "moe_intermediate_size": 16},
            {"model_type": "qwen3_moe", "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 0},
            {"model_type": "qwen3_moe", "decoder_sparse_step": 0},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                qwen3.Qwen3Config.from_dict(bad)

        with self.assertRaises(ValueError):
            qwen3.load_qwen3_from_hf({})

        moe_tiny = qwen3.Qwen3ForCausalLM(_tiny_moe_config()).eval()
        unpacked = _unpack_experts_to_hf_dict(moe_tiny.state_dict())
        missing_expert = {k: v for k, v in unpacked.items() if k != "model.layers.1.mlp.experts.2.up_proj.weight"}
        with self.assertRaises(ValueError):
            qwen3.load_qwen3_from_hf(missing_expert, moe_tiny.config, device="cpu")
        asymmetric = {k: v for k, v in unpacked.items() if not k.endswith(".up_proj.weight")}
        with self.assertRaises(ValueError):
            qwen3.load_qwen3_from_hf(asymmetric, moe_tiny.config, device="cpu")
        dense_cfg_tiny = _tiny_dense_config()
        with self.assertRaises(ValueError):
            qwen3.load_qwen3_from_hf(unpacked, dense_cfg_tiny, device="cpu")

    def test_dense_prefill_decode_left_padding_and_while_loop(self) -> None:
        cfg = _tiny_dense_config(head_dim=16, attention_bias=True, tie_word_embeddings=True)
        model = qwen3.Qwen3ForCausalLM(cfg).eval()
        _init_weights(model, seed=11)

        full_seq = torch.tensor([[7, 42, 13, 2, 19, 88, 5, 101, 23, 64]], dtype=torch.long)
        prefill_len = 6
        max_len = 16

        with torch.no_grad():
            full_logits = model(full_seq)

            cache = model.allocate_cache(batch_size=1, max_cache_len=max_len)
            pre_logits = model(full_seq[:, :prefill_len], cache=cache, cache_position=torch.arange(prefill_len))
            self.assertLess((full_logits[:, :prefill_len] - pre_logits).abs().max().item(), 1e-5)

            for pos_idx in range(prefill_len, full_seq.shape[1]):
                step_logits = model(
                    full_seq[:, pos_idx : pos_idx + 1],
                    cache=cache,
                    cache_position=torch.tensor([pos_idx], dtype=torch.long),
                )
                self.assertLess((full_logits[:, pos_idx : pos_idx + 1] - step_logits).abs().max().item(), 1e-5)

            cache.reset()
            reset_logits = model(full_seq[:, :prefill_len], cache=cache, cache_position=torch.arange(prefill_len))
            self.assertEqual((pre_logits - reset_logits).abs().max().item(), 0.0)

            # Batched left-padded prefill + incremental decode.
            pad_a = torch.tensor([[0, 0, 7, 42, 13, 2]], dtype=torch.long)
            unpad_a = torch.tensor([[7, 42, 13, 2, 19, 88]], dtype=torch.long)
            batch_prompt = torch.cat((pad_a, full_seq[:, :prefill_len]), dim=0)
            batch_next_0 = torch.tensor([[19], [int(full_seq[0, prefill_len].item())]], dtype=torch.long)
            batch_next_1 = torch.tensor([[88], [int(full_seq[0, prefill_len + 1].item())]], dtype=torch.long)
            hf_pre_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
            hf_d0_mask = torch.cat((hf_pre_mask, torch.ones((2, 1), dtype=torch.long)), dim=1)
            hf_d1_mask = torch.cat((hf_d0_mask, torch.ones((2, 1), dtype=torch.long)), dim=1)
            pad_pre_mask = F.pad(hf_pre_mask, (0, max_len - prefill_len), value=0)
            pad_d0_mask = F.pad(hf_d0_mask, (0, max_len - (prefill_len + 1)), value=0)
            pad_d1_mask = F.pad(hf_d1_mask, (0, max_len - (prefill_len + 2)), value=0)

            ref_a = model(unpad_a)
            cache_hf = model.allocate_cache(batch_size=2, max_cache_len=max_len)
            cache_pad = model.allocate_cache(batch_size=2, max_cache_len=max_len)
            bh_pre = model(batch_prompt, cache=cache_hf, cache_position=torch.arange(prefill_len), attention_mask=hf_pre_mask)
            bp_pre = model(batch_prompt, cache=cache_pad, cache_position=torch.arange(prefill_len), attention_mask=pad_pre_mask)
            bh_d0 = model(batch_next_0, cache=cache_hf, cache_position=torch.tensor([prefill_len]), attention_mask=hf_d0_mask)
            bp_d0 = model(batch_next_0, cache=cache_pad, cache_position=torch.tensor([prefill_len]), attention_mask=pad_d0_mask)
            bh_d1 = model(batch_next_1, cache=cache_hf, cache_position=torch.tensor([prefill_len + 1]), attention_mask=hf_d1_mask)
            bp_d1 = model(batch_next_1, cache=cache_pad, cache_position=torch.tensor([prefill_len + 1]), attention_mask=pad_d1_mask)

            self.assertLess((bh_pre - bp_pre).abs().max().item(), 1e-6)
            self.assertLess((bh_d0 - bp_d0).abs().max().item(), 1e-6)
            self.assertLess((bh_d1 - bp_d1).abs().max().item(), 1e-6)
            self.assertLess((ref_a[0, :4] - bh_pre[0, 2:]).abs().max().item(), 1e-5)
            self.assertLess((ref_a[0, 4:5] - bh_d0[0]).abs().max().item(), 1e-5)
            self.assertLess((ref_a[0, 5:6] - bh_d1[0]).abs().max().item(), 1e-5)
            self.assertLess((full_logits[0, prefill_len : prefill_len + 1] - bh_d0[1]).abs().max().item(), 1e-5)
            self.assertLess((full_logits[0, prefill_len + 1 : prefill_len + 2] - bh_d1[1]).abs().max().item(), 1e-5)

            # WhileLoopGenerator matches step-by-step greedy decode.
            prompt = full_seq[:, :prefill_len]
            gen = generate.WhileLoopGenerator(model, max_new_tokens=4, batch_size=1, max_cache_len=max_len, compile=False)
            loop_toks = gen.generate(prompt)
            ref_cache = model.allocate_cache(batch_size=1, max_cache_len=max_len)
            logits = model(prompt, cache=ref_cache, cache_position=torch.arange(prefill_len))
            expected: list[int] = [int(logits[0, -1].argmax().item())]
            for step in range(3):
                step_in = torch.tensor([[expected[-1]]], dtype=torch.long)
                logits = model(step_in, cache=ref_cache, cache_position=torch.tensor([prefill_len + step]))
                expected.append(int(logits[0, -1].argmax().item()))
            self.assertEqual([int(x) for x in loop_toks[0]], expected)

    def test_moe_prefill_decode_while_loop_and_hf_loader_roundtrip(self) -> None:
        cfg = _tiny_moe_config(
            num_hidden_layers=4,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            decoder_sparse_step=2,
            mlp_only_layers=(1,),
            norm_topk_prob=True,
        )
        model = qwen3.Qwen3ForCausalLM(cfg).eval()
        _init_weights(model, seed=23)

        self.assertIsInstance(cast(qwen3.Qwen3DecoderLayer, model.model.layers[0]).mlp, qwen3.SwiGLUMLP)
        self.assertIsInstance(cast(qwen3.Qwen3DecoderLayer, model.model.layers[1]).mlp, qwen3.SwiGLUMLP)
        self.assertIsInstance(cast(qwen3.Qwen3DecoderLayer, model.model.layers[2]).mlp, qwen3.SwiGLUMLP)
        self.assertIsInstance(cast(qwen3.Qwen3DecoderLayer, model.model.layers[3]).mlp, qwen3.Qwen3SparseMoE)

        full_seq = torch.tensor([[3, 19, 55, 8, 72, 14, 91, 6]], dtype=torch.long)
        with torch.no_grad():
            full_logits = model(full_seq)
            cache = model.allocate_cache(batch_size=1, max_cache_len=16)
            pre = model(full_seq[:, :5], cache=cache, cache_position=torch.arange(5))
            steps = [model(full_seq[:, p : p + 1], cache=cache, cache_position=torch.tensor([p])) for p in range(5, 8)]
            inc = torch.cat([pre, *steps], dim=1)
            self.assertLess((full_logits - inc).abs().max().item(), 1e-5)

            gen = generate.WhileLoopGenerator(model, max_new_tokens=3, batch_size=1, max_cache_len=16, compile=False)
            loop_toks = gen.generate(full_seq[:, :5])
            self.assertEqual(tuple(loop_toks.shape), (1, 3))
            self.assertEqual(int(loop_toks[0, 0].item()), int(full_logits[0, 4].argmax().item()))

        with tempfile.TemporaryDirectory() as tmpdir:
            # Round-trip via hf_loader.save_pretrained / load_pretrained (pre-packed experts).
            packed_dir = os.path.join(tmpdir, "packed")
            hf_loader.save_pretrained(model, packed_dir)
            loaded = hf_loader.load_pretrained(packed_dir, device="cpu", dtype=torch.float32)
            self.assertEqual(loaded.model_type, "qwen3_moe")
            self.assertIsInstance(loaded.model, qwen3.Qwen3ForCausalLM)
            with torch.no_grad():
                reloaded_logits = cast(torch.Tensor, loaded.model(full_seq))
            self.assertLess((full_logits - reloaded_logits).abs().max().item(), 1e-6)

            # Per-expert HF Hub safetensors layout loads identically.
            unpacked_dir = os.path.join(tmpdir, "unpacked")
            os.makedirs(unpacked_dir)
            with open(os.path.join(packed_dir, "config.json"), encoding="utf-8") as f:
                raw_cfg = json.load(f)
            with open(os.path.join(unpacked_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(raw_cfg, f)
            _SAVE_FILE(_unpack_experts_to_hf_dict(model.state_dict()), os.path.join(unpacked_dir, "model.safetensors"))
            loaded_unpacked = hf_loader.load_pretrained(unpacked_dir, device="cpu", dtype=torch.float32)
            with torch.no_grad():
                unpacked_logits = cast(torch.Tensor, loaded_unpacked.model(full_seq))
            self.assertLess((full_logits - unpacked_logits).abs().max().item(), 1e-6)

            # Dense Qwen3 round-trip via hf_loader.
            dense_model = qwen3.Qwen3ForCausalLM(_tiny_dense_config(tie_word_embeddings=True)).eval()
            _init_weights(dense_model, seed=31)
            dense_dir = os.path.join(tmpdir, "dense")
            hf_loader.save_pretrained(dense_model, dense_dir)
            loaded_dense = hf_loader.load_pretrained(dense_dir, device="cpu", dtype=torch.float32)
            self.assertEqual(loaded_dense.model_type, "qwen3")
            self.assertIsInstance(loaded_dense.model, qwen3.Qwen3ForCausalLM)
            with torch.no_grad():
                self.assertLess(
                    (dense_model(full_seq) - cast(torch.Tensor, loaded_dense.model(full_seq))).abs().max().item(),
                    1e-6,
                )

    def test_lora_attach_and_merge_dense_and_moe(self) -> None:
        ids = torch.tensor([[2, 11, 31, 47]], dtype=torch.long)
        for name, cfg, targets, expected_count in (
            ("dense", _tiny_dense_config(), ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"), 10),
            ("moe", _tiny_moe_config(num_hidden_layers=2, mlp_only_layers=()), ("q_proj", "v_proj", "o_proj", "gate"), 8),
        ):
            with self.subTest(case=name):
                model = qwen3.Qwen3ForCausalLM(cfg).eval()
                _init_weights(model, seed=41)
                with torch.no_grad():
                    base_logits = model(ids)

                attached = lora.attach_lora(model, targets=targets, rank=4, alpha=8.0)
                self.assertEqual(attached, expected_count)
                with torch.no_grad():
                    for pname, param in model.named_parameters():
                        if pname.endswith("lora_b"):
                            param.fill_(0.02)
                    with lora.disable_lora(model):
                        self.assertLess((base_logits - model(ids)).abs().max().item(), 1e-6)
                    lora_full = model(ids)
                    self.assertGreater((lora_full - base_logits).abs().max().item(), 1e-4)

                    cache = model.allocate_cache(batch_size=1, max_cache_len=8)
                    pre = model(ids[:, :3], cache=cache, cache_position=torch.arange(3))
                    step = model(ids[:, 3:4], cache=cache, cache_position=torch.tensor([3]))
                    self.assertLess((lora_full[:, :3] - pre).abs().max().item(), 1e-5)
                    self.assertLess((lora_full[:, 3:4] - step).abs().max().item(), 1e-5)

                    merged = lora.merge_lora(model)
                    self.assertEqual(merged, expected_count)
                    self.assertLess((lora_full - model(ids)).abs().max().item(), 1e-5)

    def test_fp8_block_scaled_moe_loading_forward_and_backward(self) -> None:
        # Exercise non-divisible moe_intermediate_size (24 with block_size 16 -> split_gu_halves=True)
        # while keeping bfloat16 row strides 16-byte aligned for F.grouped_mm.
        block_size = (16, 16)
        cfg = _tiny_moe_config(
            num_hidden_layers=2,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=24,
            mlp_only_layers=(0,),
            norm_topk_prob=True,
            fp8_block_size=block_size,
            dtype=torch.bfloat16,
        )
        base_model = qwen3.Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()
        _init_weights(base_model, seed=53)

        fp8_tensors: dict[str, torch.Tensor] = {}
        ref_tensors: dict[str, torch.Tensor] = {}
        for key, tensor in _unpack_experts_to_hf_dict(base_model.state_dict()).items():
            if key.endswith(".weight") and any(
                tag in key for tag in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
            ):
                q, s = _quantize_fp8_blocks(tensor, block_size)
                fp8_tensors[key] = q
                fp8_tensors[key[: -len(".weight")] + ".weight_scale_inv"] = s
                ref_tensors[key] = dequantize_fp8(q, s, block_size, torch.bfloat16)
            else:
                fp8_tensors[key] = tensor.clone()
                ref_tensors[key] = tensor.clone()

        fp8_model = qwen3.load_qwen3_from_hf(fp8_tensors, cfg, device="cpu")
        ref_model = qwen3.load_qwen3_from_hf(ref_tensors, cfg, device="cpu")

        moe_layer = cast(qwen3.Qwen3DecoderLayer, fp8_model.model.layers[1])
        moe_block = cast(qwen3.Qwen3SparseMoE, moe_layer.mlp)
        self.assertEqual(moe_block.experts.gate_up_proj.dtype, torch.float8_e4m3fn)
        self.assertIsNotNone(moe_block.experts.gate_up_proj_scale_inv)
        self.assertIsNotNone(moe_block.experts.down_proj_scale_inv)

        # Prefill triggers grouped_mm (6 * 2 = 12 > 4 experts); decode step triggers bmm (1 * 2 = 2 <= 4).
        ids = torch.tensor([[5, 17, 29, 41, 63, 77]], dtype=torch.long)
        with torch.no_grad():
            fp8_pre = fp8_model(ids)
            ref_pre = ref_model(ids)
            self.assertLess((fp8_pre.float() - ref_pre.float()).abs().max().item(), 5e-2)

            fp8_cache = fp8_model.allocate_cache(batch_size=1, max_cache_len=16)
            ref_cache = ref_model.allocate_cache(batch_size=1, max_cache_len=16)
            fp8_model(ids[:, :5], cache=fp8_cache, cache_position=torch.arange(5))
            ref_model(ids[:, :5], cache=ref_cache, cache_position=torch.arange(5))
            fp8_dec = fp8_model(ids[:, 5:6], cache=fp8_cache, cache_position=torch.tensor([5]))
            ref_dec = ref_model(ids[:, 5:6], cache=ref_cache, cache_position=torch.tensor([5]))
            self.assertLess((fp8_dec.float() - ref_dec.float()).abs().max().item(), 5e-2)

            # save_pretrained / load_pretrained round-trip preserves pre-packed FP8 experts + scales.
            with tempfile.TemporaryDirectory() as tmpdir:
                hf_loader.save_pretrained(fp8_model, tmpdir)
                reloaded = cast(qwen3.Qwen3ForCausalLM, hf_loader.load_pretrained(tmpdir, device="cpu").model)
                self.assertEqual((fp8_pre - reloaded(ids)).abs().max().item(), 0.0)

            # Fullgraph torch.compile over FP8 Qwen3-MoE prefill (grouped_mm) and decode (bmm).
            compiled_fp8 = cast(Callable[..., torch.Tensor], torch.compile(fp8_model, fullgraph=True))
            cf_cache = fp8_model.allocate_cache(batch_size=1, max_cache_len=16)
            cf_pre = compiled_fp8(ids[:, :5], cache=cf_cache, cache_position=torch.arange(5))
            cf_dec = compiled_fp8(ids[:, 5:6], cache=cf_cache, cache_position=torch.tensor([5]))
            self.assertLess((cf_pre.float() - fp8_pre[:, :5].float()).abs().max().item(), 5e-2)
            self.assertLess((cf_dec.float() - fp8_dec.float()).abs().max().item(), 5e-2)

        # Frozen FP8 backward computes finite gradients for trainable weights (embeddings/norms/router).
        targets = torch.tensor([[17, 29, 41, 63, 77, 9]], dtype=torch.long)
        fp8_model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(fp8_model(ids).float().reshape(-1, cfg.vocab_size), targets.reshape(-1))
        _backward(loss)
        self.assertTrue(torch.isfinite(loss).item())
        assert fp8_model.model.embed_tokens.weight.grad is not None
        assert moe_block.gate.weight.grad is not None
        self.assertGreater(fp8_model.model.embed_tokens.weight.grad.abs().max().item(), 0.0)
        self.assertGreater(moe_block.gate.weight.grad.abs().max().item(), 0.0)

    def test_torch_compile_fullgraph_dense_and_moe(self) -> None:
        prompt = torch.tensor([[5, 11, 29, 4, 77, 18]], dtype=torch.long)
        targets = torch.tensor([[11, 29, 4, 77, 18, 9]], dtype=torch.long)

        # Dense Qwen3 compiled prefill, decode, and training.
        dense_cfg = _tiny_dense_config(dtype=torch.float32)
        dense_model = qwen3.Qwen3ForCausalLM(dense_cfg).eval()
        _init_weights(dense_model, seed=61)
        compiled_dense = cast(Callable[..., torch.Tensor], torch.compile(dense_model, fullgraph=True))
        with torch.no_grad():
            e_cache = dense_model.allocate_cache(1, 16)
            c_cache = dense_model.allocate_cache(1, 16)
            e_pre = dense_model(prompt, cache=e_cache, cache_position=torch.arange(6))
            c_pre = compiled_dense(prompt, cache=c_cache, cache_position=torch.arange(6))
            self.assertLess((e_pre - c_pre).abs().max().item(), 1e-4)
            tok = e_pre[:, -1].argmax(dim=-1, keepdim=True)
            e_step = dense_model(tok, cache=e_cache, cache_position=torch.tensor([6]))
            c_step = compiled_dense(tok, cache=c_cache, cache_position=torch.tensor([6]))
            self.assertLess((e_step - c_step).abs().max().item(), 1e-4)

        dense_model.train()
        dense_model.zero_grad(set_to_none=True)
        eager_loss = F.cross_entropy(dense_model(prompt).reshape(-1, dense_cfg.vocab_size), targets.reshape(-1))
        _backward(eager_loss)
        eager_grads = {n: p.grad.clone() for n, p in dense_model.named_parameters() if p.grad is not None}

        def loss_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(dense_model(x).reshape(-1, dense_cfg.vocab_size), y.reshape(-1))

        compiled_loss = cast(Callable[..., torch.Tensor], torch.compile(loss_fn, fullgraph=True))
        dense_model.zero_grad(set_to_none=True)
        comp_loss = compiled_loss(prompt, targets)
        _backward(comp_loss)
        self.assertLess((eager_loss - comp_loss).abs().item(), 1e-4)
        for name, param in dense_model.named_parameters():
            if name in eager_grads:
                assert param.grad is not None
                self.assertLess((eager_grads[name] - param.grad).abs().max().item(), 1e-3, name)

        # BF16 Qwen3-MoE compiled prefill (grouped_mm) and decode (bmm).
        moe_cfg = _tiny_moe_config(num_hidden_layers=2, mlp_only_layers=(), dtype=torch.bfloat16)
        moe_model = qwen3.Qwen3ForCausalLM(moe_cfg).to(torch.bfloat16).eval()
        _init_weights(moe_model, seed=67)
        compiled_moe = cast(Callable[..., torch.Tensor], torch.compile(moe_model, fullgraph=True))
        with torch.no_grad():
            em_cache = moe_model.allocate_cache(1, 16)
            cm_cache = moe_model.allocate_cache(1, 16)
            em_pre = moe_model(prompt, cache=em_cache, cache_position=torch.arange(6))
            cm_pre = compiled_moe(prompt, cache=cm_cache, cache_position=torch.arange(6))
            self.assertLess((em_pre.float() - cm_pre.float()).abs().max().item(), 5e-2)
            tok = em_pre[:, -1].argmax(dim=-1, keepdim=True)
            em_step = moe_model(tok, cache=em_cache, cache_position=torch.tensor([6]))
            cm_step = compiled_moe(tok, cache=cm_cache, cache_position=torch.tensor([6]))
            self.assertLess((em_step.float() - cm_step.float()).abs().max().item(), 5e-2)

    def test_hf_transformers_numerical_parity(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers is not installed")
        transformers_mod: Any = importlib.import_module("transformers")
        hf_qwen3_cfg_cls = getattr(transformers_mod, "Qwen3Config", None)
        hf_qwen3_cls = getattr(transformers_mod, "Qwen3ForCausalLM", None)
        hf_qwen3_moe_cfg_cls = getattr(transformers_mod, "Qwen3MoeConfig", None)
        hf_qwen3_moe_cls = getattr(transformers_mod, "Qwen3MoeForCausalLM", None)
        if (
            hf_qwen3_cfg_cls is None
            or hf_qwen3_cls is None
            or hf_qwen3_moe_cfg_cls is None
            or hf_qwen3_moe_cls is None
        ):
            self.skipTest("transformers Qwen3 / Qwen3Moe classes are not available")

        ids = torch.tensor([[3, 18, 44, 7, 62, 29, 15, 81]], dtype=torch.long)

        # 1. Dense Qwen3 (including non-standard head_dim != hidden_size // num_heads, tied embeddings, attention_bias).
        dense_cases: list[tuple[str, dict[str, Any]]] = [
            ("dense_untied", {"head_dim": 8, "tie_word_embeddings": False, "attention_bias": False}),
            ("dense_wide_head_tied_bias", {"head_dim": 16, "tie_word_embeddings": True, "attention_bias": True}),
        ]
        for name, extra in dense_cases:
            with self.subTest(case=name):
                hf_cfg: Any = hf_qwen3_cfg_cls(
                    vocab_size=96,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    rms_norm_eps=1e-6,
                    max_position_embeddings=256,
                    **extra,
                )
                hf_model: Any = hf_qwen3_cls(hf_cfg).to(dtype=torch.float32).eval()
                _init_weights(cast(nn.Module, hf_model), seed=101)
                if extra["tie_word_embeddings"]:
                    hf_model.tie_weights()

                with tempfile.TemporaryDirectory() as tmpdir:
                    hf_model.save_pretrained(tmpdir)
                    loaded = hf_loader.load_pretrained(tmpdir, device="cpu", dtype=torch.float32)
                    self.assertEqual(loaded.model_type, "qwen3")
                    our_model = cast(qwen3.Qwen3ForCausalLM, loaded.model).eval()

                with torch.no_grad():
                    hf_out = cast(torch.Tensor, hf_model(input_ids=ids, use_cache=False).logits)
                    self.assertLess((hf_out - our_model(ids)).abs().max().item(), 1e-4)

                    cache = our_model.allocate_cache(1, 16)
                    pre = our_model(ids[:, :5], cache=cache, cache_position=torch.arange(5))
                    steps = [our_model(ids[:, p : p + 1], cache=cache, cache_position=torch.tensor([p])) for p in range(5, 8)]
                    self.assertLess((hf_out - torch.cat([pre, *steps], dim=1)).abs().max().item(), 1e-4)

        # 2. Sparse Qwen3-MoE (both norm_topk_prob=False and norm_topk_prob=True, mixed dense/MoE layers).
        moe_cases: list[tuple[str, dict[str, Any]]] = [
            ("moe_all_sparse_unnorm", {"decoder_sparse_step": 1, "mlp_only_layers": [], "norm_topk_prob": False}),
            ("moe_mixed_norm_topk", {"decoder_sparse_step": 2, "mlp_only_layers": [0], "norm_topk_prob": True}),
        ]
        for name, extra in moe_cases:
            with self.subTest(case=name):
                hf_cfg = hf_qwen3_moe_cfg_cls(
                    vocab_size=96,
                    hidden_size=32,
                    intermediate_size=48,
                    moe_intermediate_size=16,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    num_experts=4,
                    num_experts_per_tok=2,
                    rms_norm_eps=1e-6,
                    max_position_embeddings=256,
                    tie_word_embeddings=False,
                    **extra,
                )
                hf_model = hf_qwen3_moe_cls(hf_cfg).to(dtype=torch.float32).eval()
                _init_weights(cast(nn.Module, hf_model), seed=202)

                with tempfile.TemporaryDirectory() as tmpdir:
                    hf_model.save_pretrained(tmpdir)
                    loaded = hf_loader.load_pretrained(tmpdir, device="cpu", dtype=torch.float32)
                    self.assertEqual(loaded.model_type, "qwen3_moe")
                    our_model = cast(qwen3.Qwen3ForCausalLM, loaded.model).eval()

                with torch.no_grad():
                    hf_out = cast(torch.Tensor, hf_model(input_ids=ids, use_cache=False).logits)
                    self.assertLess((hf_out - our_model(ids)).abs().max().item(), 1e-4)

                    cache = our_model.allocate_cache(1, 16)
                    pre = our_model(ids[:, :5], cache=cache, cache_position=torch.arange(5))
                    steps = [our_model(ids[:, p : p + 1], cache=cache, cache_position=torch.tensor([p])) for p in range(5, 8)]
                    self.assertLess((hf_out - torch.cat([pre, *steps], dim=1)).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
