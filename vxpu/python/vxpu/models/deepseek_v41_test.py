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

"""Unit tests for the pure-PyTorch DeepSeek-V4.1-Flash text causal LM."""

from __future__ import annotations

import ast
from collections.abc import Callable
import inspect
import json
import os
import tempfile
from typing import Any, cast
import unittest

import safetensors.torch as safetensors_torch
import torch
import torch.nn as nn
import torch.nn.functional as F

from vxpu.fixtures import tiny_deepseek_v41
from vxpu.models import deepseek_v41, generate, hf_loader, layers


def _manual_seed(seed: int) -> None:
    cast(Callable[[int], object], getattr(torch, "manual_seed"))(seed)


_save_file = cast(Callable[[dict[str, torch.Tensor], str], None], getattr(safetensors_torch, "save_file"))


def _tiny_config(
    *,
    dtype: torch.dtype = torch.float32,
    tie_word_embeddings: bool = False,
    engram_layer_ids: tuple[int, ...] = (1, 4),
    scoring_func: str = "sqrtsoftplus",
) -> deepseek_v41.DeepSeekV41Config:
    """6-layer tiny config exercising all CED modes, CSA2 sharing, candidates, HC, Engram, and MoE."""
    return deepseek_v41.DeepSeekV41Config(
        vocab_size=96,
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        qk_rope_head_dim=8,
        q_lora_rank=16,
        o_lora_rank=16,
        o_groups=2,
        swiglu_limit=6.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=tie_word_embeddings,
        max_position_embeddings=256,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        rope_type="yarn",
        rope_scaling_factor=4.0,
        rope_beta_fast=32.0,
        rope_beta_slow=1.0,
        rope_original_max_position_embeddings=64,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        scoring_func=scoring_func,
        gate_temp=1.0,
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        sliding_window=4,
        compress_ratios=(0, 0, 2, 2, 1, 1),
        kv_source_layer_ids=(2, 4),
        index_source_layer_ids=(2, 4, 5),
        index_n_heads=8,
        index_head_dim=16,
        index_topk=4,
        candidate_source_layer_id=4,
        candidate_topk_blocks=2,
        candidate_block_size=2,
        hc_mult=2,
        hc_sinkhorn_iters=4,
        hc_eps=1e-6,
        engram_layer_ids=engram_layer_ids,
        engram_max_ngram_size=3,
        engram_vocab_size=29,
        engram_n_heads=2,
        engram_head_dim=8,
        engram_pad_token_id=2,
        pad_token_id=2,
        fp8_block_size=(16, 16),
        dtype=dtype,
    )


def _init_tiny_model(cfg: deepseek_v41.DeepSeekV41Config, seed: int = 7) -> deepseek_v41.DeepSeekV41ForCausalLM:
    _manual_seed(seed)
    model = deepseek_v41.DeepSeekV41ForCausalLM(cfg).to(dtype=cfg.dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith((".hc_attn_scale", ".hc_ffn_scale")):
                param.fill_(0.25).add_(torch.randn_like(param) * 0.05)
            elif name.endswith((".hc_attn_base", ".hc_ffn_base", ".attn_sink", ".e_score_correction_bias")):
                param.normal_(0.0, 0.1)
            elif name.endswith((".hc_attn_fn", ".hc_ffn_fn")):
                param.normal_(0.0, 0.05)
            elif name.endswith((".q_weight", ".k_weight")):
                param.fill_(1.0).add_(torch.randn_like(param) * 0.05)
            elif name.endswith(".weight") and param.ndim == 1:
                param.fill_(1.0).add_(torch.randn_like(param) * 0.05)
            else:
                param.normal_(0.0, 0.05)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = cast(nn.Parameter, model.model.embed_tokens.weight)
    model.eval()
    return model


def _export_hf_style_tensors(model: deepseek_v41.DeepSeekV41ForCausalLM) -> dict[str, torch.Tensor]:
    """Converts model state_dict into published DeepSeek-V4.1 HF checkpoint naming (per-expert w1/w2/w3)."""
    out: dict[str, torch.Tensor] = {}
    for key, tensor in model.state_dict().items():
        if key == "model.embed_tokens.weight":
            out["model.embed.weight"] = tensor.contiguous()
        elif key == "lm_head.weight":
            out["head.weight"] = tensor.contiguous()
        elif key.endswith(".mlp.experts.gate_up_proj"):
            prefix = key[: -len(".gate_up_proj")]
            for e in range(tensor.shape[0]):
                w1, w3 = tensor[e].chunk(2, dim=0)
                out[f"{prefix}.{e}.w1.weight"] = w1.contiguous()
                out[f"{prefix}.{e}.w3.weight"] = w3.contiguous()
        elif key.endswith(".mlp.experts.down_proj"):
            prefix = key[: -len(".down_proj")]
            for e in range(tensor.shape[0]):
                out[f"{prefix}.{e}.w2.weight"] = tensor[e].contiguous()
        else:
            out[key] = tensor.contiguous()
    return out


def _pack_fp4_weight(weight: torch.Tensor, block_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Packs a [N, K] tensor onto the e2m1 FP4 grid with e8m0 power-of-two scales."""
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    n, k = weight.shape
    blocks = weight.float().view(n, k // block_size, block_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(6.0 * 2.0 ** -126)
    e = torch.frexp(amax / 6.0).exponent
    scale = torch.ldexp(torch.ones_like(amax), e).to(torch.float8_e8m0fnu)
    q = (blocks / scale.float()).clamp(-6.0, 6.0)
    idx = (torch.bucketize(q.abs(), grid, right=True) - 1).clamp(0, 7)
    lo = grid[idx]
    hi = grid[(idx + 1).clamp(max=7)]
    mid = (lo + hi) * 0.5
    up = (q.abs() > mid) | ((q.abs() == mid) & ((idx % 2) == 1))
    code = torch.where(up, (idx + 1).clamp(max=7), idx) | (q.signbit().to(torch.int64) << 3)
    pairs = code.reshape(n, k // 2, 2)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.uint8).view(torch.int8)
    return packed.contiguous(), scale.squeeze(-1).contiguous()


def _quantize_fp8_block(weight: torch.Tensor, block_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-quantizes a [N, K] weight to float8_e4m3fn with float8_e8m0fnu scales."""
    bn, bk = block_size
    n, k = weight.shape
    sn, sk = (n + bn - 1) // bn, (k + bk - 1) // bk
    padded = F.pad(weight.float(), (0, sk * bk - k, 0, sn * bn - n))
    blocks = padded.view(sn, bn, sk, bk)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-4)
    e = torch.frexp(amax / 448.0).exponent
    scale = torch.ldexp(torch.ones_like(amax), e).to(torch.float8_e8m0fnu)
    q = (blocks / scale.float().view(sn, 1, sk, 1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(sn * bn, sk * bk)[:n, :k].contiguous(), scale.contiguous()


def _greedy_uncached(
    model: deepseek_v41.DeepSeekV41ForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    seq = input_ids.clone()
    mask = attention_mask.clone() if attention_mask is not None else None
    generated: list[torch.Tensor] = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(seq, attention_mask=mask)
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_tok)
            seq = torch.cat((seq, next_tok), dim=1)
            if mask is not None:
                mask = torch.cat((mask, torch.ones_like(next_tok, dtype=mask.dtype)), dim=1)
    return torch.cat(generated, dim=1)


class DeepSeekV41Test(unittest.TestCase):
    def test_no_vxpu_imports_and_standard_engram_embedding(self) -> None:
        sibling_modules = {"hf_loader", "layers"}
        for mod_obj in (deepseek_v41, layers, hf_loader):
            src = inspect.getsource(mod_obj)
            self.assertNotIn("vxpu::", src, f"Forbidden vxpu:: op reference in {mod_obj.__name__}")
            self.assertNotIn("third_party", src, f"Forbidden third_party reference in {mod_obj.__name__}")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name.startswith(("vxpu", "torch_vxpu")),
                            f"Forbidden import in {mod_obj.__name__}: {alias.name}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if node.level == 1:
                        self.assertIn(mod, sibling_modules, f"Unexpected relative import in {mod_obj.__name__}: .{mod}")
                    else:
                        self.assertEqual(node.level, 0, f"Unexpected relative import in {mod_obj.__name__}: {mod}")
                        self.assertFalse(
                            mod.startswith(("vxpu", "torch_vxpu")),
                            f"Forbidden import in {mod_obj.__name__}: {mod}",
                        )

        cfg = _tiny_config()
        model = deepseek_v41.DeepSeekV41ForCausalLM(cfg)
        for layer_idx in cfg.engram_layer_ids:
            layer = cast(deepseek_v41.DeepSeekV41DecoderLayer, model.model.layers[layer_idx])
            self.assertIsNotNone(layer.engram)
            assert layer.engram is not None
            self.assertIs(type(layer.engram.embed), nn.Embedding)

    def test_config_parsing_and_validation(self) -> None:
        # 1. Published HF nested config (40 backbone + 3 MTP compress_ratios entries).
        hf_raw: dict[str, Any] = {
            "model_type": "deepseek_v41",
            "dtype": "bfloat16",
            "pad_token_id": 2,
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32]},
            "text_config": {
                "model_type": "deepseek_v41_text",
                "vocab_size": 129280,
                "hidden_size": 5120,
                "moe_intermediate_size": 2304,
                "num_hidden_layers": 40,
                "num_attention_heads": 64,
                "num_key_value_heads": 1,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "q_lora_rank": 1280,
                "o_lora_rank": 1024,
                "o_groups": 8,
                "hidden_act": "silu",
                "swiglu_limit": 10.0,
                "rms_norm_eps": 1e-20,
                "rope_theta": 10000.0,
                "compress_rope_theta": 160000.0,
                "rope_scaling": {
                    "rope_type": "yarn",
                    "factor": 16,
                    "beta_fast": 32,
                    "beta_slow": 1,
                    "original_max_position_embeddings": 65536,
                },
                "n_routed_experts": 384,
                "n_shared_experts": 1,
                "num_experts_per_tok": 6,
                "scoring_func": "sqrtsoftplus",
                "norm_topk_prob": True,
                "routed_scaling_factor": 1.5,
                "sliding_window": 128,
                "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
                "kv_source_layer_ids": [2, 8, 14, 20],
                "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
                "candidate_source_layer_id": 20,
                "engram_layer_ids": [1, 14],
                "engram_num_embeddings": [384006168, 384016682],
                "engram_compressed_vocab_size": 99092,
            },
        }
        cfg = deepseek_v41.DeepSeekV41Config.from_dict(hf_raw)
        self.assertEqual(cfg.num_hidden_layers, 40)
        self.assertEqual(len(cfg.compress_ratios), 40)
        self.assertEqual(cfg.layer_mode(0), "sliding_window")
        self.assertEqual(cfg.layer_mode(2), "encoder")
        self.assertEqual(cfg.layer_mode(20), "decoder")
        self.assertEqual(cfg.fp8_block_size, (32, 32))
        self.assertEqual(cfg.engram_num_embeddings, (384006168, 384016682))
        self.assertEqual(cfg.engram_compressed_vocab_size, 99092)

        # 2. tiny_deepseek_v41 fixture ARGS dict and config.json + model_args.json directory.
        fixture_cfg = deepseek_v41.DeepSeekV41Config.from_dict(tiny_deepseek_v41.ARGS)
        self.assertEqual(fixture_cfg.hidden_size, tiny_deepseek_v41.ARGS["dim"])
        self.assertEqual(fixture_cfg.num_hidden_layers, tiny_deepseek_v41.ARGS["n_layers"])
        self.assertEqual(fixture_cfg.sliding_window, tiny_deepseek_v41.ARGS["window_size"])
        self.assertEqual(fixture_cfg.kv_source_layer_ids, cast(tuple[int, ...], tiny_deepseek_v41.ARGS["kv_source_layers"]))
        self.assertEqual(fixture_cfg.engram_layer_ids, cast(tuple[int, ...], tiny_deepseek_v41.ARGS["engram_layer_ids"]))

        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model_type": "deepseek_v41", "vocab_size": 64}, f)
            with open(os.path.join(tmpdir, "model_args.json"), "w", encoding="utf-8") as f:
                json.dump(tiny_deepseek_v41.ARGS, f)
            from_dir = deepseek_v41.DeepSeekV41Config.from_json_file(tmpdir)
            self.assertEqual(from_dir.vocab_size, 64)
            self.assertEqual(from_dir.hidden_size, tiny_deepseek_v41.ARGS["dim"])

        # 3. Validation errors.
        with self.assertRaises(ValueError):
            deepseek_v41.DeepSeekV41Config.from_dict({"model_type": "llama"})
        with self.assertRaises(ValueError):
            deepseek_v41.DeepSeekV41Config.from_dict({"model_type": "deepseek_v41_text", "hidden_act": "gelu"})
        with self.assertRaises(ValueError):
            deepseek_v41.DeepSeekV41Config(
                num_hidden_layers=2,
                compress_ratios=(0, 2),
                kv_source_layer_ids=(),
                index_source_layer_ids=(),
            )
        with self.assertRaises(ValueError):
            deepseek_v41.DeepSeekV41Config(scoring_func="invalid")
        with self.assertRaisesRegex(ValueError, "smaller than required prime table size"):
            deepseek_v41.DeepSeekV41Config(
                num_hidden_layers=2,
                engram_layer_ids=(1,),
                engram_num_embeddings=(10,),
                engram_max_ngram_size=3,
                engram_vocab_size=29,
                engram_n_heads=2,
                engram_head_dim=8,
            )

    def test_prefill_decode_and_chunked_parity(self) -> None:
        for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
            with self.subTest(dtype=dtype):
                cfg = _tiny_config(dtype=dtype)
                model = _init_tiny_model(cfg, seed=13)
                ids = torch.tensor(
                    [
                        [5, 11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59],
                        [6, 12, 18, 24, 30, 32, 38, 42, 44, 48, 54, 60],
                    ],
                    dtype=torch.long,
                )
                with torch.no_grad():
                    ref = model(ids)
                    self.assertTrue(torch.isfinite(ref).all())

                    # Prefill (odd prefix length = 5 to exercise ratio=2 pending group) + 1-token decode.
                    cache = model.allocate_cache(batch_size=2, max_cache_len=24)
                    prefill_len = 5
                    pre_pos = torch.arange(prefill_len, dtype=torch.long)
                    pre_out = model(ids[:, :prefill_len], cache=cache, cache_position=pre_pos)
                    step_outs = [
                        model(ids[:, t : t + 1], cache=cache, cache_position=torch.tensor([t], dtype=torch.long))
                        for t in range(prefill_len, ids.shape[1])
                    ]
                    inc = torch.cat([pre_out, *step_outs], dim=1)
                    self.assertLess((ref - inc).abs().max().item(), tol)

                    # Multi-token chunked prefill with odd chunk boundaries: [0..2], [3..7], [8..11].
                    cache.reset()
                    chunks: list[torch.Tensor] = []
                    for start, end in ((0, 3), (3, 8), (8, 12)):
                        pos = torch.arange(start, end, dtype=torch.long)
                        chunks.append(model(ids[:, start:end], cache=cache, cache_position=pos))
                    chunked = torch.cat(chunks, dim=1)
                    self.assertLess((ref - chunked).abs().max().item(), tol)

    def test_while_loop_generator_parity_unpadded_and_left_padded(self) -> None:
        self.addCleanup(torch.compiler.reset)
        cfg = _tiny_config(dtype=torch.float32)
        model = _init_tiny_model(cfg, seed=19)
        max_new = 6
        gen = generate.WhileLoopGenerator(model, batch_size=2, max_cache_len=24, max_new_tokens=max_new, compile=True)

        # Unpadded batch.
        prompt = torch.tensor([[5, 11, 17, 23, 29, 31], [7, 13, 19, 25, 33, 39]], dtype=torch.long)
        expected = _greedy_uncached(model, prompt, max_new)
        got = gen.generate(prompt)
        torch.testing.assert_close(got, expected)

        # Left-padded batch (exercises attention_mask in window, compressor, indexer, and Engram).
        padded_prompt = torch.tensor([[2, 2, 5, 11, 17, 23], [7, 13, 19, 25, 33, 39]], dtype=torch.long)
        padded_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
        expected_padded = _greedy_uncached(model, padded_prompt, max_new, attention_mask=padded_mask)
        got_padded = gen.generate(padded_prompt, attention_mask=padded_mask)
        torch.testing.assert_close(got_padded, expected_padded)

    def test_hf_loader_round_trip_and_checkpoint_formats(self) -> None:
        cfg = _tiny_config(dtype=torch.float32)
        model = _init_tiny_model(cfg, seed=23)
        ids = torch.tensor([[4, 9, 15, 22, 31, 45, 52, 61]], dtype=torch.long)
        with torch.no_grad():
            expected = model(ids)

        # 1. save_pretrained -> load_pretrained round-trip (deepseek_v41_text).
        with tempfile.TemporaryDirectory() as tmpdir:
            hf_loader.save_pretrained(model, tmpdir)
            loaded = hf_loader.load_pretrained(tmpdir, dtype=torch.float32)
            loaded_model = cast(deepseek_v41.DeepSeekV41ForCausalLM, loaded.model)
            with torch.no_grad():
                torch.testing.assert_close(loaded_model(ids), expected, rtol=0.0, atol=1e-6)

        # 2. Published HF nested config (deepseek_v41) + per-expert w1/w2/w3 + ignored VL/MTP keys.
        with tempfile.TemporaryDirectory() as tmpdir:
            hf_tensors = _export_hf_style_tensors(model)
            hf_tensors["model.vision.dummy.weight"] = torch.zeros(4, 4)
            hf_tensors["model.aligner.dummy.weight"] = torch.zeros(4, 4)
            hf_tensors["model.image_start"] = torch.zeros(cfg.hidden_size)
            hf_tensors["model.mtp.0.norm.weight"] = torch.ones(cfg.hidden_size)
            hf_tensors["model.layers.0.mlp.gate.bias_vl"] = torch.zeros(cfg.n_routed_experts)
            _save_file(hf_tensors, os.path.join(tmpdir, "model.safetensors"))
            raw_cfg: dict[str, Any] = {
                "model_type": "deepseek_v41",
                "dtype": "float32",
                "text_config": {
                    "model_type": "deepseek_v41_text",
                    "vocab_size": cfg.vocab_size,
                    "hidden_size": cfg.hidden_size,
                    "moe_intermediate_size": cfg.moe_intermediate_size,
                    "num_hidden_layers": cfg.num_hidden_layers,
                    "num_attention_heads": cfg.num_attention_heads,
                    "num_key_value_heads": cfg.num_key_value_heads,
                    "head_dim": cfg.head_dim,
                    "qk_rope_head_dim": cfg.qk_rope_head_dim,
                    "q_lora_rank": cfg.q_lora_rank,
                    "o_lora_rank": cfg.o_lora_rank,
                    "o_groups": cfg.o_groups,
                    "swiglu_limit": cfg.swiglu_limit,
                    "rms_norm_eps": cfg.rms_norm_eps,
                    "max_position_embeddings": cfg.max_position_embeddings,
                    "rope_theta": cfg.rope_theta,
                    "compress_rope_theta": cfg.compress_rope_theta,
                    "rope_scaling": {
                        "rope_type": cfg.rope_type,
                        "factor": cfg.rope_scaling_factor,
                        "beta_fast": cfg.rope_beta_fast,
                        "beta_slow": cfg.rope_beta_slow,
                        "original_max_position_embeddings": cfg.rope_original_max_position_embeddings,
                    },
                    "n_routed_experts": cfg.n_routed_experts,
                    "n_shared_experts": cfg.n_shared_experts,
                    "num_experts_per_tok": cfg.num_experts_per_tok,
                    "scoring_func": cfg.scoring_func,
                    "gate_temp": cfg.gate_temp,
                    "norm_topk_prob": cfg.norm_topk_prob,
                    "routed_scaling_factor": cfg.routed_scaling_factor,
                    "sliding_window": cfg.sliding_window,
                    "compress_ratios": list(cfg.compress_ratios) + [0, 0],
                    "kv_source_layer_ids": list(cfg.kv_source_layer_ids),
                    "index_source_layer_ids": list(cfg.index_source_layer_ids),
                    "index_n_heads": cfg.index_n_heads,
                    "index_head_dim": cfg.index_head_dim,
                    "index_topk": cfg.index_topk,
                    "candidate_source_layer_id": cfg.candidate_source_layer_id,
                    "candidate_topk_blocks": cfg.candidate_topk_blocks,
                    "candidate_block_size": cfg.candidate_block_size,
                    "hc_mult": cfg.hc_mult,
                    "hc_sinkhorn_iters": cfg.hc_sinkhorn_iters,
                    "hc_eps": cfg.hc_eps,
                    "engram_layer_ids": list(cfg.engram_layer_ids),
                    "engram_num_embeddings": list(cfg.engram_num_embeddings),
                    "engram_max_ngram_size": cfg.engram_max_ngram_size,
                    "engram_vocab_size": cfg.engram_vocab_size,
                    "engram_n_heads": cfg.engram_n_heads,
                    "engram_head_dim": cfg.engram_head_dim,
                    "engram_pad_token_id": cfg.engram_pad_token_id,
                    "pad_token_id": cfg.pad_token_id,
                },
            }
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(raw_cfg, f)
            loaded_hf = hf_loader.load_pretrained(tmpdir, dtype=torch.float32)
            loaded_hf_model = cast(deepseek_v41.DeepSeekV41ForCausalLM, loaded_hf.model)
            with torch.no_grad():
                torch.testing.assert_close(loaded_hf_model(ids), expected, rtol=0.0, atol=1e-6)

        # 3. Fixture-style quantized checkpoint (FP8 dense + FP4 experts + FP8 Engram + layers.i.attn/ffn naming).
        q_cfg = deepseek_v41.DeepSeekV41Config.from_dict(tiny_deepseek_v41.ARGS)
        q_ref = _init_tiny_model(q_cfg, seed=29)
        fixture_tensors: dict[str, torch.Tensor] = {}
        for key, tensor in q_ref.state_dict().items():
            if key == "model.embed_tokens.weight":
                fixture_tensors["embed.weight"] = tensor.to(torch.bfloat16)
            elif key == "lm_head.weight":
                fixture_tensors["head.weight"] = tensor.to(torch.bfloat16)
            elif key == "model.norm.weight":
                fixture_tensors["norm.weight"] = tensor.to(torch.bfloat16)
            elif key.endswith(".mlp.experts.gate_up_proj"):
                layer_prefix = key.removeprefix("model.").replace(".mlp.", ".ffn.")[: -len(".gate_up_proj")]
                for e in range(tensor.shape[0]):
                    w1, w3 = tensor[e].chunk(2, dim=0)
                    p1, s1 = _pack_fp4_weight(w1, block_size=32)
                    p3, s3 = _pack_fp4_weight(w3, block_size=32)
                    fixture_tensors[f"{layer_prefix}.{e}.w1.weight"] = p1
                    fixture_tensors[f"{layer_prefix}.{e}.w1.scale"] = s1
                    fixture_tensors[f"{layer_prefix}.{e}.w3.weight"] = p3
                    fixture_tensors[f"{layer_prefix}.{e}.w3.scale"] = s3
            elif key.endswith(".mlp.experts.down_proj"):
                layer_prefix = key.removeprefix("model.").replace(".mlp.", ".ffn.")[: -len(".down_proj")]
                for e in range(tensor.shape[0]):
                    p2, s2 = _pack_fp4_weight(tensor[e], block_size=32)
                    fixture_tensors[f"{layer_prefix}.{e}.w2.weight"] = p2
                    fixture_tensors[f"{layer_prefix}.{e}.w2.scale"] = s2
            elif key.endswith(".engram.embed.weight"):
                short = key.removeprefix("model.")
                qw, qs = _quantize_fp8_block(tensor, (1, 32))
                fixture_tensors[short] = qw
                fixture_tensors[short.replace(".weight", ".scale")] = qs
            else:
                short = key.removeprefix("model.").replace(".self_attn.", ".attn.").replace(".mlp.", ".ffn.")
                short = short.replace(".e_score_correction_bias", ".bias")
                if tensor.ndim == 2 and any(
                    short.endswith(sfx)
                    for sfx in (
                        ".wq_a.weight",
                        ".wq_b.weight",
                        ".wkv.weight",
                        ".wo_b.weight",
                        ".shared_experts.w1.weight",
                        ".shared_experts.w2.weight",
                        ".shared_experts.w3.weight",
                    )
                ):
                    qw, qs = _quantize_fp8_block(tensor, q_cfg.fp8_block_size)
                    fixture_tensors[short] = qw
                    fixture_tensors[short.replace(".weight", ".scale")] = qs
                else:
                    fixture_tensors[short] = tensor.contiguous()

        loaded_q = deepseek_v41.load_deepseek_v41_from_hf(fixture_tensors, config=q_cfg, dtype=torch.bfloat16)
        # Also verify stacked fixture layout (layers.i.ffn.w1/w2/w3 + w1_scale/w2_scale/w3_scale).
        stacked_tensors: dict[str, torch.Tensor] = {}
        for k, v in fixture_tensors.items():
            if ".ffn.experts." not in k:
                stacked_tensors[k] = v
        for layer_idx in range(q_cfg.num_hidden_layers):
            prefix = f"layers.{layer_idx}.ffn"
            for proj in ("w1", "w2", "w3"):
                stacked_tensors[f"{prefix}.{proj}"] = torch.stack(
                    [fixture_tensors[f"{prefix}.experts.{e}.{proj}.weight"] for e in range(q_cfg.n_routed_experts)], dim=0
                )
                stacked_tensors[f"{prefix}.{proj}_scale"] = torch.stack(
                    [fixture_tensors[f"{prefix}.experts.{e}.{proj}.scale"] for e in range(q_cfg.n_routed_experts)], dim=0
                )
        loaded_stacked = deepseek_v41.load_deepseek_v41_from_hf(stacked_tensors, config=q_cfg, dtype=torch.bfloat16)
        for packed_model in (loaded_q, loaded_stacked):
            self._assert_packed_fp4_banks(packed_model, q_cfg, torch.int8, torch.float8_e8m0fnu, block_size=32)

        # Verify hf_loader.load_pretrained merges sibling model_args.json for local fixture directories.
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model_type": "deepseek_v41", "vocab_size": q_cfg.vocab_size}, f)
            with open(os.path.join(tmpdir, "model_args.json"), "w", encoding="utf-8") as f:
                json.dump(tiny_deepseek_v41.ARGS, f)
            _save_file(stacked_tensors, os.path.join(tmpdir, "model.safetensors"))
            loaded_fixture = hf_loader.load_pretrained(tmpdir, dtype=torch.bfloat16)
            self.assertEqual(cast(deepseek_v41.DeepSeekV41Config, loaded_fixture.config).hidden_size, q_cfg.hidden_size)
            self.assertEqual(cast(deepseek_v41.DeepSeekV41Config, loaded_fixture.config).num_hidden_layers, q_cfg.num_hidden_layers)
            with torch.no_grad():
                f_ids = torch.tensor([[3, 7, 11, 19]], dtype=torch.long)
                torch.testing.assert_close(
                    cast(deepseek_v41.DeepSeekV41ForCausalLM, loaded_fixture.model)(f_ids),
                    loaded_stacked(f_ids),
                    rtol=0.0,
                    atol=0.0,
                )

        q_ids = torch.tensor([[3, 7, 11, 19, 25, 31, 41, 47]], dtype=torch.long)
        with torch.no_grad():
            full_cache = loaded_q.allocate_cache(batch_size=1, max_cache_len=16)
            full_q = loaded_q(q_ids, cache=full_cache, cache_position=torch.arange(q_ids.shape[1], dtype=torch.long))
            self.assertTrue(torch.isfinite(full_q).all())
            stacked_cache = loaded_stacked.allocate_cache(batch_size=1, max_cache_len=16)
            full_stacked = loaded_stacked(
                q_ids, cache=stacked_cache, cache_position=torch.arange(q_ids.shape[1], dtype=torch.long)
            )
            torch.testing.assert_close(full_stacked, full_q, rtol=0.0, atol=0.0)
            q_cache = loaded_q.allocate_cache(batch_size=1, max_cache_len=16)
            pre_q = loaded_q(q_ids[:, :3], cache=q_cache, cache_position=torch.arange(3, dtype=torch.long))
            dec_q = [
                loaded_q(q_ids[:, t : t + 1], cache=q_cache, cache_position=torch.tensor([t], dtype=torch.long))
                for t in range(3, q_ids.shape[1])
            ]
            inc_q = torch.cat([pre_q, *dec_q], dim=1)
            self.assertLess((full_q - inc_q).abs().max().item(), 2e-2)

        # Reject missing FP4 scales and unconsumed extra expert keys with ValueError.
        bad_packed = dict(fixture_tensors)
        bad_packed.pop("layers.0.ffn.experts.0.w1.scale")
        with self.assertRaises(ValueError):
            deepseek_v41.load_deepseek_v41_from_hf(bad_packed, config=q_cfg, dtype=torch.bfloat16)

        bad_stacked = dict(stacked_tensors)
        bad_stacked.pop("layers.0.ffn.w1_scale")
        with self.assertRaises(ValueError):
            deepseek_v41.load_deepseek_v41_from_hf(bad_stacked, config=q_cfg, dtype=torch.bfloat16)

        extra_key = dict(fixture_tensors)
        extra_key["layers.0.ffn.experts.99.w1.weight"] = torch.zeros(1, 1)
        with self.assertRaisesRegex(ValueError, "Unconsumed unexpected checkpoint keys"):
            deepseek_v41.load_deepseek_v41_from_hf(extra_key, config=q_cfg, dtype=torch.bfloat16)

        # Reject non-FP4 packed checkpoints where expert 0 omits scale tensors while later experts provide them.
        fp8_exp_tensors = _export_hf_style_tensors(model)
        for layer_idx in range(cfg.num_hidden_layers):
            prefix = f"model.layers.{layer_idx}.mlp.experts"
            for e in range(cfg.n_routed_experts):
                for proj in ("w1", "w2", "w3"):
                    qw, qs = _quantize_fp8_block(fp8_exp_tensors[f"{prefix}.{e}.{proj}.weight"], cfg.fp8_block_size)
                    fp8_exp_tensors[f"{prefix}.{e}.{proj}.weight"] = qw
                    fp8_exp_tensors[f"{prefix}.{e}.{proj}.weight_scale_inv"] = qs
        missing_e0_gu = dict(fp8_exp_tensors)
        missing_e0_gu.pop("model.layers.0.mlp.experts.0.w1.weight_scale_inv")
        missing_e0_gu.pop("model.layers.0.mlp.experts.0.w3.weight_scale_inv")
        with self.assertRaisesRegex(ValueError, "Missing gate/up scale for expert"):
            deepseek_v41.load_deepseek_v41_from_hf(missing_e0_gu, config=cfg, dtype=torch.bfloat16)

        missing_e0_down = dict(fp8_exp_tensors)
        missing_e0_down.pop("model.layers.0.mlp.experts.0.w2.weight_scale_inv")
        with self.assertRaisesRegex(ValueError, "Missing down scale for expert"):
            deepseek_v41.load_deepseek_v41_from_hf(missing_e0_down, config=cfg, dtype=torch.bfloat16)

        # Map model.head.scale and model.head.weight_scale_inv identically to head.scale.
        for head_scale_key in ("model.head.scale", "model.head.weight_scale_inv"):
            head_fp8 = _export_hf_style_tensors(model)
            hw, hs = _quantize_fp8_block(head_fp8.pop("head.weight"), cfg.fp8_block_size)
            head_fp8["model.head.weight"] = hw
            head_fp8[head_scale_key] = hs
            loaded_head = deepseek_v41.load_deepseek_v41_from_hf(head_fp8, config=cfg, dtype=torch.bfloat16)
            self.assertIsNotNone(loaded_head.lm_head.weight_scale_inv)
            with torch.no_grad():
                self.assertTrue(torch.isfinite(loaded_head(ids)).all())

    def test_component_numerical_parity(self) -> None:
        # 1. Sinkhorn-Knopp produces doubly stochastic residual mixing matrix.
        _manual_seed(3)
        hc_mult = 4
        mixes = torch.randn(2, 5, (2 + hc_mult) * hc_mult)
        scale = torch.tensor([0.5, 0.5, 0.5])
        base = torch.randn((2 + hc_mult) * hc_mult) * 0.1
        pre, post, comb = deepseek_v41._hc_split_sinkhorn(mixes, scale, base, hc_mult, 20, 1e-6)  # pyright: ignore[reportPrivateUsage]
        self.assertTrue((pre > 0).all() and (pre < 1.0 + 1e-5).all())
        self.assertTrue((post > 0).all() and (post < 2.0).all())
        torch.testing.assert_close(comb.sum(dim=-1), torch.ones(2, 5, hc_mult), rtol=0.0, atol=1e-4)
        torch.testing.assert_close(comb.sum(dim=-2), torch.ones(2, 5, hc_mult), rtol=0.0, atol=1e-4)

        # 2. Gate sqrtsoftplus scoring + bias steers selection without altering selected raw weights.
        cfg = _tiny_config(scoring_func="sqrtsoftplus")
        gate = deepseek_v41.DeepSeekV41Gate(cfg)
        with torch.no_grad():
            gate.weight.copy_(torch.eye(cfg.n_routed_experts, cfg.hidden_size))
            gate.e_score_correction_bias.copy_(torch.tensor([0.0, 0.0, 10.0, 10.0]))
        x = torch.zeros(1, cfg.hidden_size)
        x[0, 0] = 2.0
        x[0, 1] = 1.0
        idx, w = gate(x)
        # Bias forces selection of experts 2 and 3 even though raw logits favor 0 and 1.
        self.assertEqual(set(idx[0].tolist()), {2, 3})
        raw = F.softplus(torch.zeros(2)).sqrt()
        expected_w = (raw / (raw.sum() + 1e-20)) * cfg.routed_scaling_factor
        torch.testing.assert_close(w[0], expected_w, rtol=0.0, atol=1e-6)

        # 3. swiglu_limit clamps both gate (upper) and up (symmetric) in shared MLP and RoutedExperts.
        mlp = deepseek_v41.DeepSeekV41MLP(4, 4, swiglu_limit=2.0)
        with torch.no_grad():
            mlp.w1.weight.copy_(torch.eye(4) * 5.0)
            mlp.w3.weight.copy_(torch.eye(4) * 5.0)
            mlp.w2.weight.copy_(torch.eye(4))
        inp = torch.tensor([[1.0, -1.0, 0.2, 0.0]])
        out = mlp(inp)
        expected_mid = F.silu((inp * 5.0).clamp(max=2.0)) * (inp * 5.0).clamp(min=-2.0, max=2.0)
        torch.testing.assert_close(out, expected_mid, rtol=0.0, atol=1e-6)

        experts = layers.RoutedExperts(4, 16, 8, swiglu_limit=2.0, weight_before_down=True).to(torch.bfloat16)
        x_exp = torch.randn(6, 16, dtype=torch.bfloat16)
        top_idx = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2]], dtype=torch.long)
        top_w = torch.full((6, 2), 0.75, dtype=torch.float32)
        with torch.no_grad():
            out_decode = experts._forward_decode(x_exp, top_idx, top_w)  # pyright: ignore[reportPrivateUsage]
            out_grouped = experts._forward_grouped(x_exp, top_idx, top_w)  # pyright: ignore[reportPrivateUsage]
            out_per_exp = experts._forward_per_expert(x_exp, top_idx, top_w)  # pyright: ignore[reportPrivateUsage]
            self.assertLess((out_decode - out_grouped).abs().max().item(), 2e-2)
            self.assertLess((out_decode - out_per_exp).abs().max().item(), 2e-2)

        # 4. Engram NgramHasher uncached vs incremental cache parity.
        hasher = deepseek_v41.DeepSeekV41NgramHasher(cfg)
        toks = torch.tensor([[5, 11, 17, 23, 29, 31]], dtype=torch.long)
        pos_full = torch.arange(toks.shape[1], dtype=torch.long)
        h_full = hasher(toks, pos_full)
        cache = deepseek_v41.DeepSeekV41Cache.allocate(cfg, batch_size=1, max_cache_len=12, dtype=torch.float32)
        h_steps = [
            hasher(toks[:, t : t + 1], torch.tensor([t], dtype=torch.long), cache=cache)
            for t in range(toks.shape[1])
        ]
        torch.testing.assert_close(torch.cat(h_steps, dim=1), h_full)

        # 5. Attention sink softmax stays finite on fully-masked queries and large sink values.
        sink_model = _init_tiny_model(cfg, seed=31)
        with torch.no_grad():
            for layer_mod in sink_model.model.layers:
                layer = cast(deepseek_v41.DeepSeekV41DecoderLayer, layer_mod)
                layer.self_attn.attn_sink.fill_(200.0)
            all_masked = torch.zeros((1, 4), dtype=torch.long)
            out_masked = sink_model(torch.tensor([[2, 2, 2, 2]], dtype=torch.long), attention_mask=all_masked)
            self.assertTrue(torch.isfinite(out_masked).all())

        # 6. Candidate source before a compression-ratio transition does not crash later indexers.
        trans_cfg = deepseek_v41.DeepSeekV41Config(
            vocab_size=64,
            hidden_size=32,
            moe_intermediate_size=16,
            num_hidden_layers=5,
            num_attention_heads=4,
            head_dim=16,
            qk_rope_head_dim=8,
            q_lora_rank=16,
            o_lora_rank=16,
            o_groups=2,
            n_routed_experts=4,
            num_experts_per_tok=2,
            sliding_window=4,
            compress_ratios=(0, 2, 2, 1, 1),
            kv_source_layer_ids=(1, 3),
            index_source_layer_ids=(1, 3),
            index_n_heads=4,
            index_head_dim=16,
            index_topk=4,
            candidate_source_layer_id=1,
            candidate_topk_blocks=2,
            candidate_block_size=2,
            hc_mult=2,
            hc_sinkhorn_iters=4,
            dtype=torch.float32,
        )
        trans_model = _init_tiny_model(trans_cfg, seed=37)
        with torch.no_grad():
            trans_out = trans_model(torch.tensor([[3, 5, 7, 9, 11, 13]], dtype=torch.long))
            self.assertTrue(torch.isfinite(trans_out).all())

        # 7. FP8 Engram lookup works when engram_head_dim is not divisible by fp8_block_size[1].
        engram_layer = deepseek_v41.DeepSeekV41Engram(cfg, layer_idx=1, engram_idx=0, num_embeddings=32)
        qw, qs = _quantize_fp8_block(torch.randn(32, cfg.engram_head_dim), (1, cfg.fp8_block_size[1]))
        engram_layer.embed.weight = nn.Parameter(qw, requires_grad=False)
        engram_layer.embed_scale_inv = nn.Parameter(qs, requires_grad=False)
        h_in = torch.randn(1, 3, cfg.hc_mult, cfg.hidden_size)
        h_ids = torch.randint(0, 32, (1, 3, (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads))
        with torch.no_grad():
            engram_out = engram_layer(h_in, h_ids)
            self.assertTrue(torch.isfinite(engram_out).all())

    def _assert_packed_fp4_banks(
        self,
        model: deepseek_v41.DeepSeekV41ForCausalLM,
        cfg: deepseek_v41.DeepSeekV41Config,
        weight_dtype: torch.dtype,
        scale_dtype: torch.dtype,
        block_size: int,
    ) -> None:
        e, inter, h = cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size
        for layer_mod in model.model.layers:
            ex = cast(deepseek_v41.DeepSeekV41DecoderLayer, layer_mod).mlp.experts
            self.assertEqual((ex.gate_up_proj.dtype, ex.down_proj.dtype), (weight_dtype, weight_dtype))
            self.assertEqual(tuple(ex.gate_up_proj.shape), (e, 2 * inter, h // 2))
            self.assertEqual(tuple(ex.down_proj.shape), (e, h, inter // 2))
            self.assertFalse(ex.gate_up_proj.requires_grad or ex.down_proj.requires_grad)
            assert ex.gate_up_proj_scale_inv is not None and ex.down_proj_scale_inv is not None
            self.assertEqual((ex.gate_up_proj_scale_inv.dtype, ex.down_proj_scale_inv.dtype), (scale_dtype, scale_dtype))
            self.assertEqual(tuple(ex.gate_up_proj_scale_inv.shape), (e, 2 * inter, h // block_size))
            self.assertEqual(tuple(ex.down_proj_scale_inv.shape), (e, h, inter // block_size))

    def test_packed_fp4_experts_parity_and_while_loop(self) -> None:
        self.addCleanup(torch.compiler.reset)
        cfg = _tiny_config(dtype=torch.bfloat16)
        base = _init_tiny_model(cfg, seed=41)
        block_size = 16

        last_packed: deepseek_v41.DeepSeekV41ForCausalLM | None = None
        for weight_dtype, scale_dtype in ((torch.int8, torch.float8_e8m0fnu), (torch.uint8, torch.float32)):
            with self.subTest(weight_dtype=weight_dtype, scale_dtype=scale_dtype):
                packed_tensors: dict[str, torch.Tensor] = {}
                unpacked_tensors: dict[str, torch.Tensor] = {}
                for key, tensor in _export_hf_style_tensors(base).items():
                    if ".mlp.experts." in key and key.endswith(".weight"):
                        p, s = _pack_fp4_weight(tensor, block_size=block_size)
                        p, s = p.view(weight_dtype).contiguous(), s.to(scale_dtype).contiguous()
                        packed_tensors[key] = p
                        packed_tensors[key.replace(".weight", ".scale")] = s
                        unpacked_tensors[key] = layers.dequantize_fp4(p, s, torch.bfloat16)
                    else:
                        packed_tensors[key] = unpacked_tensors[key] = tensor

                packed_model = deepseek_v41.load_deepseek_v41_from_hf(packed_tensors, config=cfg, dtype=torch.bfloat16)
                last_packed = packed_model
                ref_model = deepseek_v41.load_deepseek_v41_from_hf(unpacked_tensors, config=cfg, dtype=torch.bfloat16)
                self._assert_packed_fp4_banks(packed_model, cfg, weight_dtype, scale_dtype, block_size)

                # Prefill (grouped when seq_len * top_k > num_experts), short prefill (decode bmm), and 1-token decode.
                ids = torch.tensor([[5, 11, 17, 23, 29, 31, 37, 41]], dtype=torch.long)
                with torch.no_grad():
                    torch.testing.assert_close(packed_model(ids), ref_model(ids), rtol=0.0, atol=0.0)
                    torch.testing.assert_close(packed_model(ids[:, :2]), ref_model(ids[:, :2]), rtol=0.0, atol=0.0)

                    p_cache = packed_model.allocate_cache(batch_size=1, max_cache_len=16)
                    r_cache = ref_model.allocate_cache(batch_size=1, max_cache_len=16)
                    pre_pos = torch.arange(3, dtype=torch.long)
                    torch.testing.assert_close(
                        packed_model(ids[:, :3], cache=p_cache, cache_position=pre_pos),
                        ref_model(ids[:, :3], cache=r_cache, cache_position=pre_pos),
                        rtol=0.0, atol=0.0,
                    )
                    for t in range(3, ids.shape[1]):
                        step_pos = torch.tensor([t], dtype=torch.long)
                        torch.testing.assert_close(
                            packed_model(ids[:, t : t + 1], cache=p_cache, cache_position=step_pos),
                            ref_model(ids[:, t : t + 1], cache=r_cache, cache_position=step_pos),
                            rtol=0.0, atol=0.0,
                        )

                if weight_dtype == torch.int8:
                    with tempfile.TemporaryDirectory() as tmpdir:
                        hf_loader.save_pretrained(packed_model, tmpdir)
                        reloaded_model = cast(
                            deepseek_v41.DeepSeekV41ForCausalLM,
                            hf_loader.load_pretrained(tmpdir, dtype=torch.bfloat16).model,
                        )
                        self._assert_packed_fp4_banks(reloaded_model, cfg, torch.int8, torch.float8_e8m0fnu, block_size)
                        with torch.no_grad():
                            torch.testing.assert_close(reloaded_model(ids), ref_model(ids), rtol=0.0, atol=0.0)

                # WhileLoopGenerator parity against unpacked BF16 reference.
                # PyTorch Inductor skips decomposing auto_functionalized_v2(while_loop) when a captured parameter is
                # float8_e8m0fnu, so exercise Inductor WhileLoopGenerator with float32 scales and fullgraph
                # aot_eager WhileLoopDecoder + Inductor forward with float8_e8m0fnu scales.
                prompt = torch.tensor([[5, 11, 17, 23, 29, 31]], dtype=torch.long)
                expected_tokens = generate.WhileLoopGenerator(
                    ref_model, batch_size=1, max_cache_len=16, max_new_tokens=4, compile=False
                ).generate(prompt)
                gen_packed = generate.WhileLoopGenerator(
                    packed_model, batch_size=1, max_cache_len=16, max_new_tokens=4,
                    compile=(scale_dtype != torch.float8_e8m0fnu),
                )
                torch.testing.assert_close(gen_packed.generate(prompt), expected_tokens)
                if scale_dtype == torch.float8_e8m0fnu:
                    dec_cache = packed_model.allocate_cache(batch_size=1, max_cache_len=16)
                    aot_dec = torch.compile(
                        generate.WhileLoopDecoder(packed_model, dec_cache, max_new_tokens=4),
                        fullgraph=True, backend="aot_eager",
                    )
                    with torch.no_grad():
                        torch.testing.assert_close(aot_dec(prompt, torch.tensor(False), torch.tensor(1.0)), expected_tokens)
                        compiled_fwd = torch.compile(packed_model, fullgraph=True)
                        self.assertLess((compiled_fwd(ids[:, :2]) - ref_model(ids[:, :2])).abs().max().item(), 2e-2)

        # Direct RoutedExperts float32 per-expert path parity and missing-scale rejection.
        assert last_packed is not None
        ex_fp4 = cast(deepseek_v41.DeepSeekV41DecoderLayer, last_packed.model.layers[0]).mlp.experts
        x_f32 = torch.randn(5, cfg.hidden_size, dtype=torch.float32)
        top_idx = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3], [0, 3]], dtype=torch.long)
        top_w = torch.full((5, 2), 0.75, dtype=torch.float32)
        with torch.no_grad():
            ex_ref_f32 = layers.RoutedExperts(
                cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size,
                swiglu_limit=cfg.swiglu_limit, weight_before_down=True,
            )
            assert ex_fp4.gate_up_proj_scale_inv is not None and ex_fp4.down_proj_scale_inv is not None
            ex_ref_f32.gate_up_proj = nn.Parameter(
                layers.dequantize_fp4(ex_fp4.gate_up_proj, ex_fp4.gate_up_proj_scale_inv, torch.float32),
                requires_grad=False,
            )
            ex_ref_f32.down_proj = nn.Parameter(
                layers.dequantize_fp4(ex_fp4.down_proj, ex_fp4.down_proj_scale_inv, torch.float32),
                requires_grad=False,
            )
            torch.testing.assert_close(ex_fp4(x_f32, top_idx, top_w), ex_ref_f32(x_f32, top_idx, top_w), rtol=0.0, atol=0.0)

        bad_ex = layers.RoutedExperts(2, 32, 16)
        bad_ex.gate_up_proj = nn.Parameter(torch.zeros((2, 32, 16), dtype=torch.int8), requires_grad=False)
        with self.assertRaisesRegex(ValueError, "Packed FP4 expert weights require scale tensors"):
            bad_ex(torch.randn(1, 32, dtype=torch.bfloat16), torch.tensor([[0]]), torch.tensor([[1.0]]))

        # set_module_tensor rejects half-width int8/uint8 tensors on non-scale-bearing parameters,
        # and accepts packed FP4 expert weights regardless of whether the scale tensor is loaded first.
        with self.assertRaisesRegex(ValueError, "Shape mismatch"):
            hf_loader.set_module_tensor(
                last_packed,
                "model.embed_tokens.weight",
                torch.zeros((cfg.vocab_size, cfg.hidden_size // 2), dtype=torch.int8),
                optional_scale_attrs=hf_loader.EXPERT_SCALE_ATTRS,
            )
        with self.assertRaisesRegex(ValueError, "Shape mismatch"):
            hf_loader.set_module_tensor(
                last_packed,
                "model.layers.0.mlp.gate.weight",
                torch.zeros((cfg.n_routed_experts, cfg.hidden_size // 2), dtype=torch.uint8),
                optional_scale_attrs=hf_loader.EXPERT_SCALE_ATTRS,
            )
        scale_first_ex = layers.RoutedExperts(2, 32, 16)
        hf_loader.set_module_tensor(
            scale_first_ex,
            "gate_up_proj_scale_inv",
            torch.ones((2, 32, 1), dtype=torch.float32),
            optional_scale_attrs=hf_loader.EXPERT_SCALE_ATTRS,
        )
        hf_loader.set_module_tensor(
            scale_first_ex,
            "gate_up_proj",
            torch.zeros((2, 32, 16), dtype=torch.int8),
            optional_scale_attrs=hf_loader.EXPERT_SCALE_ATTRS,
        )
        self.assertEqual(tuple(scale_first_ex.gate_up_proj.shape), (2, 32, 16))

    def test_while_loop_pre_mix_pure_and_wo_a_bmm(self) -> None:
        _manual_seed(7)
        cfg = deepseek_v41.DeepSeekV41Config(
            vocab_size=64,
            hidden_size=32,
            moe_intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=8,
            num_key_value_heads=1,
            head_dim=32,
            qk_rope_head_dim=8,
            q_lora_rank=16,
            o_lora_rank=16,
            o_groups=4,
            sliding_window=4,
            compress_ratios=(0,),
            kv_source_layer_ids=(),
            index_source_layer_ids=(),
            engram_layer_ids=(),
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            hc_mult=2,
            hc_sinkhorn_iters=4,
            fp8_block_size=(16, 16),
            dtype=torch.float32,
        )
        model = deepseek_v41.DeepSeekV41ForCausalLM(cfg).eval()
        attn = cast(deepseek_v41.DeepSeekV41DecoderLayer, model.model.layers[0]).self_attn

        # Explicit torch.bmm wo_a matches torch.einsum for both M=1 and M>1 verify widths.
        for bsz, seq_len in ((1, 1), (1, 5), (2, 4)):
            o = torch.randn(bsz, seq_len, attn.o_groups, attn.num_heads * attn.head_dim // attn.o_groups)
            w_oa = attn.wo_a.weight.to(o.dtype)
            want = torch.einsum("bsgd,grd->bsgr", o, w_oa.view(attn.o_groups, attn.o_lora_rank, -1))
            got = (
                torch.bmm(
                    o.permute(2, 0, 1, 3).contiguous().reshape(attn.o_groups, bsz * seq_len, -1),
                    w_oa.view(attn.o_groups, attn.o_lora_rank, -1).transpose(1, 2),
                )
                .view(attn.o_groups, bsz, seq_len, attn.o_lora_rank)
                .permute(1, 2, 0, 3)
                .contiguous()
            )
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)

        # Trace WhileLoopDecoder body and verify pre_mix uses pure ops (no copy_/select.int)
        # and wo_a lowers to grouped aten.bmm.default with shape [o_groups, bsz*seq_len, D].
        from collections.abc import Iterable, Sequence
        from torch._functorch.aot_autograd import aot_module_simplified

        captured: list[torch.fx.GraphModule] = []

        def inspect_backend(gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Callable[..., Any]:
            def fw(gm: torch.fx.GraphModule, example_inputs: Sequence[Any]) -> torch.fx.GraphModule:
                del example_inputs
                captured.append(gm)
                return gm

            return aot_module_simplified(gm, example_inputs, fw_compiler=fw)

        cache = model.allocate_cache(1, 16)
        dec = generate.WhileLoopDecoder(model, cache, max_new_tokens=4, eos_token_ids=())
        prompt = torch.tensor([[3, 7, 11, 15]], dtype=torch.long)
        comp = torch.compile(dec, backend=inspect_backend, fullgraph=True, dynamic=False)
        with torch.no_grad():
            comp(prompt, None, None)

        subgraphs = [
            mod
            for name, mod in cast(Iterable[tuple[str, nn.Module]], captured[0].named_modules())
            if name and isinstance(mod, torch.fx.GraphModule)
        ]
        body = max(subgraphs, key=lambda m: len(list(m.graph.nodes)))
        call_nodes = [n for n in body.graph.nodes if n.op == "call_function"]

        # Only the 1 KV cache update uses aten.copy_.default; pre_mix must not.
        copy_nodes = [n for n in call_nodes if str(n.target) == "aten.copy_.default"]
        self.assertEqual(len(copy_nodes), 1)
        for n in copy_nodes:
            val = cast(torch.Tensor, n.meta["val"])
            self.assertNotEqual(tuple(val.shape), (1, 1, cfg.hc_mult))

        # Grouped wo_a bmm receives [o_groups, 1, head_dim_per_group] x [o_groups, head_dim_per_group, o_lora_rank].
        wo_a_bmms = [
            n
            for n in call_nodes
            if str(n.target) == "aten.bmm.default"
            and tuple(cast(torch.Tensor, cast(torch.fx.Node, n.args[0]).meta["val"]).shape) == (cfg.o_groups, 1, 64)
            and tuple(cast(torch.Tensor, cast(torch.fx.Node, n.args[1]).meta["val"]).shape)
            == (cfg.o_groups, 64, cfg.o_lora_rank)
        ]
        self.assertEqual(len(wo_a_bmms), 1)


if __name__ == "__main__":
    unittest.main()
