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

"""Unit tests for the pure-PyTorch DeepSeek-V2 (MLA + MoE) model."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import os
import tempfile
from collections.abc import Callable
from typing import Any, cast
import unittest
from unittest import mock

from safetensors import torch as st_torch
import torch
import torch.nn as nn

from vxpu.models import deepseek_v2, generate, hf_loader, lora

_SAVE_FILE = cast(Callable[[dict[str, torch.Tensor], str], None], getattr(st_torch, "save_file"))


def _init_weights(model: nn.Module, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.05)
            elif "norm" in name:
                param.fill_(1.0)
            else:
                param.zero_()


def _tiny_config(
    *,
    q_lora_rank: int | None = None,
    topk_method: str = "greedy",
    n_group: int = 1,
    topk_group: int = 1,
    routed_scaling_factor: float = 1.0,
    rope_type: str = "default",
    rope_scaling_factor: float = 1.0,
    rope_mscale: float = 0.0,
    rope_mscale_all_dim: float = 0.0,
    n_shared_experts: int | None = 1,
    tie_word_embeddings: bool = False,
    dtype: torch.dtype = torch.float32,
) -> deepseek_v2.DeepSeekV2Config:
    return deepseek_v2.DeepSeekV2Config(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=48,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=n_shared_experts,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_layer_freq=1,
        first_k_dense_replace=1,
        routed_scaling_factor=routed_scaling_factor,
        topk_method=topk_method,
        n_group=n_group,
        topk_group=topk_group,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=12,
        max_position_embeddings=256,
        rope_theta=10000.0,
        rope_type=rope_type,
        rope_scaling_factor=rope_scaling_factor,
        rope_original_max_position_embeddings=64,
        rope_mscale=rope_mscale,
        rope_mscale_all_dim=rope_mscale_all_dim,
        tie_word_embeddings=tie_word_embeddings,
        dtype=dtype,
    )


def _unpack_experts_to_hf_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Converts packed 3D expert tensors to per-expert HF safetensors keys."""
    out: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        if key.endswith(".experts.gate_up_proj"):
            prefix = key[: -len(".gate_up_proj")]
            for i in range(tensor.shape[0]):
                gate, up = tensor[i].chunk(2, dim=0)
                out[f"{prefix}.{i}.gate_proj.weight"] = gate.contiguous()
                out[f"{prefix}.{i}.up_proj.weight"] = up.contiguous()
        elif key.endswith(".experts.down_proj"):
            prefix = key[: -len(".down_proj")]
            for i in range(tensor.shape[0]):
                out[f"{prefix}.{i}.down_proj.weight"] = tensor[i].contiguous()
        else:
            out[key] = tensor.contiguous()
    return out


class DeepSeekV2Test(unittest.TestCase):
    def test_no_vxpu_imports(self) -> None:
        source = inspect.getsource(deepseek_v2)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("vxpu"), f"Unexpected vxpu import: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
                self.assertFalse(node.module.startswith("vxpu"), f"Unexpected vxpu import: {node.module}")

    def test_prefill_decode_and_while_loop_parity_with_and_without_q_lora(self) -> None:
        for idx, q_lora_rank in enumerate((None, 12)):
            with self.subTest(q_lora_rank=q_lora_rank):
                cfg = _tiny_config(
                    q_lora_rank=q_lora_rank,
                    topk_method="group_limited_greedy" if q_lora_rank is not None else "greedy",
                    n_group=2 if q_lora_rank is not None else 1,
                    topk_group=1,
                    routed_scaling_factor=2.5 if q_lora_rank is not None else 1.0,
                    rope_type="yarn" if q_lora_rank is not None else "default",
                    rope_scaling_factor=4.0 if q_lora_rank is not None else 1.0,
                    rope_mscale=0.707 if q_lora_rank is not None else 0.0,
                    rope_mscale_all_dim=0.707 if q_lora_rank is not None else 0.0,
                )
                model = deepseek_v2.DeepSeekV2ForCausalLM(cfg).eval()
                _init_weights(model, seed=10 + idx)

                layer0 = cast(deepseek_v2.DeepSeekV2DecoderLayer, model.model.layers[0])
                layer1 = cast(deepseek_v2.DeepSeekV2DecoderLayer, model.model.layers[1])
                self.assertNotIsInstance(layer0.mlp, deepseek_v2.DeepSeekV2MoE)
                self.assertIsInstance(layer1.mlp, deepseek_v2.DeepSeekV2MoE)

                ids = torch.tensor([[3, 17, 42, 8, 65, 29, 11, 54]], dtype=torch.long)
                with torch.no_grad():
                    eager_logits = model(ids)

                    # Prefill 5 tokens + incremental single-token decode for remaining 3 tokens.
                    cache = model.allocate_cache(batch_size=1, max_cache_len=16)
                    self.assertEqual(cache.kv_cache[0].shape, (1, 1, 16, cfg.kv_lora_rank))
                    self.assertEqual(cache.k_pe_cache[0].shape, (1, 1, 16, cfg.qk_rope_head_dim))

                    prefill_logits = model(ids[:, :5], cache=cache, cache_position=torch.arange(5, dtype=torch.long))
                    self.assertLess((eager_logits[:, :5] - prefill_logits).abs().max().item(), 1e-5)

                    step_logits: list[torch.Tensor] = []
                    for pos in range(5, ids.shape[1]):
                        out = model(
                            ids[:, pos : pos + 1],
                            cache=cache,
                            cache_position=torch.tensor([pos], dtype=torch.long),
                        )
                        step_logits.append(out)
                    decoded_logits = torch.cat(step_logits, dim=1)
                    self.assertLess((eager_logits[:, 5:] - decoded_logits).abs().max().item(), 1e-5)

                    # WhileLoopGenerator greedy parity against eager full-sequence autoregressive rollout.
                    prompt = ids[:, :5]
                    max_new = 4
                    eager_seq = prompt.clone()
                    for _ in range(max_new):
                        next_tok = model(eager_seq)[:, -1, :].argmax(dim=-1, keepdim=True)
                        eager_seq = torch.cat((eager_seq, next_tok), dim=1)

                    gen = generate.WhileLoopGenerator(
                        model, max_new_tokens=max_new, eos_token_ids=(), batch_size=1, max_cache_len=16, compile=False
                    )
                    gen_tokens = gen.generate(prompt)
                    self.assertTrue(torch.equal(gen_tokens, eager_seq[:, 5:]))

    def test_left_padded_batch_generation_matches_unpadded(self) -> None:
        cfg = _tiny_config(q_lora_rank=None)
        model = deepseek_v2.DeepSeekV2ForCausalLM(cfg).eval()
        _init_weights(model, seed=31)

        short_prompt = torch.tensor([[7, 19, 41]], dtype=torch.long)
        long_prompt = torch.tensor([[5, 13, 27, 33, 61]], dtype=torch.long)
        padded_batch = torch.tensor([[0, 0, 7, 19, 41], [5, 13, 27, 33, 61]], dtype=torch.long)
        attn_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)

        gen_single = generate.WhileLoopGenerator(
            model, max_new_tokens=3, eos_token_ids=(), batch_size=1, max_cache_len=16, compile=False
        )
        gen_batch = generate.WhileLoopGenerator(
            model, max_new_tokens=3, eos_token_ids=(), batch_size=2, max_cache_len=16, compile=False
        )
        with torch.no_grad():
            short_out = gen_single.generate(short_prompt)
            long_out = gen_single.generate(long_prompt)
            batch_out = gen_batch.generate(padded_batch, attention_mask=attn_mask)

        self.assertTrue(torch.equal(batch_out[0], short_out[0]))
        self.assertTrue(torch.equal(batch_out[1], long_out[0]))

    def test_load_and_save_pretrained_roundtrip_and_per_expert_hf_format(self) -> None:
        cfg = _tiny_config(
            q_lora_rank=12,
            topk_method="group_limited_greedy",
            n_group=2,
            topk_group=1,
            routed_scaling_factor=1.5,
            rope_type="yarn",
            rope_scaling_factor=4.0,
            rope_mscale=0.707,
            rope_mscale_all_dim=0.707,
        )
        model = deepseek_v2.DeepSeekV2ForCausalLM(cfg).eval()
        _init_weights(model, seed=55)
        ids = torch.tensor([[1, 9, 25, 63, 14, 72]], dtype=torch.long)
        with torch.no_grad():
            expected = model(ids)

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. save_pretrained -> load_pretrained round-trip (packed 3D expert tensors).
            saved_dir = os.path.join(tmpdir, "saved")
            hf_loader.save_pretrained(model, saved_dir)
            reloaded = cast(deepseek_v2.DeepSeekV2ForCausalLM, hf_loader.load_pretrained(saved_dir, device="cpu").model)
            self.assertEqual(reloaded.config, cfg)
            with torch.no_grad():
                actual = reloaded(ids)
            self.assertLess((expected - actual).abs().max().item(), 1e-6)

            # 2. Per-expert HF safetensors format (matching deepseek-ai/DeepSeek-V2-Lite-Chat on Hub).
            hf_dir = os.path.join(tmpdir, "hf_per_expert")
            os.makedirs(hf_dir)
            raw_hf_cfg: dict[str, Any] = {
                "model_type": "deepseek_v2",
                "vocab_size": cfg.vocab_size,
                "hidden_size": cfg.hidden_size,
                "intermediate_size": cfg.intermediate_size,
                "moe_intermediate_size": cfg.moe_intermediate_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "num_attention_heads": cfg.num_attention_heads,
                "num_key_value_heads": cfg.num_key_value_heads,
                "n_shared_experts": cfg.n_shared_experts,
                "n_routed_experts": cfg.n_routed_experts,
                "num_experts_per_tok": cfg.num_experts_per_tok,
                "moe_layer_freq": cfg.moe_layer_freq,
                "first_k_dense_replace": cfg.first_k_dense_replace,
                "routed_scaling_factor": cfg.routed_scaling_factor,
                "scoring_func": "softmax",
                "topk_method": cfg.topk_method,
                "n_group": cfg.n_group,
                "topk_group": cfg.topk_group,
                "q_lora_rank": cfg.q_lora_rank,
                "kv_lora_rank": cfg.kv_lora_rank,
                "qk_nope_head_dim": cfg.qk_nope_head_dim,
                "qk_rope_head_dim": cfg.qk_rope_head_dim,
                "v_head_dim": cfg.v_head_dim,
                "max_position_embeddings": cfg.max_position_embeddings,
                "rms_norm_eps": cfg.rms_norm_eps,
                "rope_theta": cfg.rope_theta,
                "rope_scaling": {
                    "type": "yarn",
                    "factor": cfg.rope_scaling_factor,
                    "original_max_position_embeddings": cfg.rope_original_max_position_embeddings,
                    "beta_fast": cfg.rope_beta_fast,
                    "beta_slow": cfg.rope_beta_slow,
                    "mscale": cfg.rope_mscale,
                    "mscale_all_dim": cfg.rope_mscale_all_dim,
                },
                "torch_dtype": "float32",
            }
            with open(os.path.join(hf_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(raw_hf_cfg, f)
            _SAVE_FILE(_unpack_experts_to_hf_dict(model.state_dict()), os.path.join(hf_dir, "model.safetensors"))

            loaded_hf = cast(deepseek_v2.DeepSeekV2ForCausalLM, hf_loader.load_pretrained(hf_dir, device="cpu").model)
            with torch.no_grad():
                actual_hf = loaded_hf(ids)
            self.assertLess((expected - actual_hf).abs().max().item(), 1e-6)

    def test_lora_attach_and_merge_on_mla_projections(self) -> None:
        cfg = _tiny_config(q_lora_rank=None)
        model = deepseek_v2.DeepSeekV2ForCausalLM(cfg).eval()
        _init_weights(model, seed=77)
        ids = torch.tensor([[2, 11, 31, 47]], dtype=torch.long)

        attached = lora.attach_lora(model, rank=4, alpha=8.0, targets=("q_proj", "kv_b_proj", "o_proj"))
        self.assertEqual(attached, 6)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith("lora_b"):
                    p.fill_(0.02)
            base_cache = model.allocate_cache(1, 8)
            lora_prefill = model(ids[:, :3], cache=base_cache, cache_position=torch.arange(3, dtype=torch.long))
            lora_step = model(ids[:, 3:4], cache=base_cache, cache_position=torch.tensor([3], dtype=torch.long))
            lora_full = model(ids)
            self.assertLess((lora_full[:, :3] - lora_prefill).abs().max().item(), 1e-5)
            self.assertLess((lora_full[:, 3:4] - lora_step).abs().max().item(), 1e-5)

            merged = lora.merge_lora(model)
            self.assertEqual(merged, 6)
            merged_full = model(ids)
            self.assertLess((lora_full - merged_full).abs().max().item(), 1e-5)

    def test_bfloat16_compile_fullgraph_prefill_and_decode(self) -> None:
        cfg = _tiny_config(q_lora_rank=None, dtype=torch.bfloat16)
        model = deepseek_v2.DeepSeekV2ForCausalLM(cfg).to(torch.bfloat16).eval()
        _init_weights(model, seed=91)
        ids = torch.tensor([[4, 15, 28, 51, 9, 37]], dtype=torch.long)

        with torch.no_grad():
            eager_cache = model.allocate_cache(1, 16)
            eager_prefill = model(ids[:, :5], cache=eager_cache, cache_position=torch.arange(5, dtype=torch.long))
            eager_step = model(ids[:, 5:6], cache=eager_cache, cache_position=torch.tensor([5], dtype=torch.long))

            comp_model = cast(Callable[..., torch.Tensor], torch.compile(model, fullgraph=True))
            comp_cache = model.allocate_cache(1, 16)
            comp_prefill = comp_model(ids[:, :5], cache=comp_cache, cache_position=torch.arange(5, dtype=torch.long))
            comp_step = comp_model(ids[:, 5:6], cache=comp_cache, cache_position=torch.tensor([5], dtype=torch.long))

        self.assertLess((eager_prefill.float() - comp_prefill.float()).abs().max().item(), 5e-2)
        self.assertLess((eager_step.float() - comp_step.float()).abs().max().item(), 5e-2)

    def test_cached_prefill_uses_absorbed_path_without_expanding_cache(self) -> None:
        cfg = _tiny_config(q_lora_rank=None)
        model = deepseek_v2.DeepSeekV2ForCausalLM(cfg).eval()
        _init_weights(model, seed=41)
        ids = torch.tensor([[3, 17, 42, 8, 65]], dtype=torch.long)

        with torch.no_grad():
            eager_logits = model(ids)
            cache = model.allocate_cache(batch_size=1, max_cache_len=64)
            layer0 = cast(deepseek_v2.DeepSeekV2DecoderLayer, model.model.layers[0])
            layer1 = cast(deepseek_v2.DeepSeekV2DecoderLayer, model.model.layers[1])
            with (
                mock.patch.object(
                    layer0.self_attn.kv_b_proj,
                    "forward",
                    side_effect=AssertionError("cached prefill must not expand max_cache_len via kv_b_proj"),
                ),
                mock.patch.object(
                    layer1.self_attn.kv_b_proj,
                    "forward",
                    side_effect=AssertionError("cached prefill must not expand max_cache_len via kv_b_proj"),
                ),
            ):
                prefill_logits = model(ids, cache=cache, cache_position=torch.arange(ids.shape[1], dtype=torch.long))
        self.assertLess((eager_logits - prefill_logits).abs().max().item(), 1e-5)

    def test_config_validation_and_loader_errors(self) -> None:
        with self.assertRaises(ValueError):
            deepseek_v2.DeepSeekV2Config.from_dict({"model_type": "qwen2"})
        with self.assertRaises(ValueError):
            deepseek_v2.DeepSeekV2Config.from_dict({"model_type": "deepseek_v2", "mlp_bias": True})
        with self.assertRaises(ValueError):
            deepseek_v2.DeepSeekV2Config.from_dict({"model_type": "deepseek_v2", "topk_method": "unsupported"})

        null_cfg = deepseek_v2.DeepSeekV2Config.from_dict({
            "model_type": "deepseek_v2",
            "hidden_act": None,
            "scoring_func": None,
            "topk_method": None,
            "vocab_size": None,
            "rms_norm_eps": None,
            "rope_theta": None,
            "norm_topk_prob": None,
            "attention_bias": None,
            "tie_word_embeddings": None,
            "dtype": None,
            "torch_dtype": None,
            "rope_scaling": {
                "type": None,
                "original_max_position_embeddings": None,
                "factor": None,
                "beta_fast": None,
                "beta_slow": None,
                "mscale": None,
                "mscale_all_dim": None,
                "truncate": None,
            },
        })
        defaults = deepseek_v2.DeepSeekV2Config()
        self.assertEqual(null_cfg, defaults)
        self.assertTrue(null_cfg.rope_truncate)

        no_trunc_cfg = deepseek_v2.DeepSeekV2Config.from_dict({
            "model_type": "deepseek_v2",
            "rope_scaling": {"type": "yarn", "factor": 4.0, "truncate": False},
        })
        self.assertFalse(no_trunc_cfg.rope_truncate)

        cfg = _tiny_config(q_lora_rank=None)
        model = deepseek_v2.DeepSeekV2ForCausalLM(cfg).eval()
        per_expert = _unpack_experts_to_hf_dict(model.state_dict())
        missing_expert = {k: v for k, v in per_expert.items() if k != "model.layers.1.mlp.experts.2.up_proj.weight"}
        with self.assertRaises(ValueError):
            deepseek_v2.load_deepseek_v2_from_hf(missing_expert, cfg, device="cpu")

    def test_hf_transformers_numerical_parity(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers is not installed")
        try:
            from transformers import DeepseekV2Config as HFConfig, DeepseekV2ForCausalLM as HFModel
        except ImportError:
            self.skipTest("transformers.DeepseekV2ForCausalLM is not available")

        cases: list[tuple[str, dict[str, Any]]] = [
            (
                "lite_no_q_lora_default_rope",
                {
                    "q_lora_rank": None,
                    "topk_method": "greedy",
                    "n_group": 1,
                    "topk_group": 1,
                    "routed_scaling_factor": 1.0,
                },
            ),
            (
                "full_q_lora_group_limited_yarn",
                {
                    "q_lora_rank": 12,
                    "topk_method": "group_limited_greedy",
                    "n_group": 2,
                    "topk_group": 1,
                    "routed_scaling_factor": 2.0,
                    "rope_parameters": {
                        "rope_type": "yarn",
                        "rope_theta": 10000.0,
                        "factor": 4.0,
                        "original_max_position_embeddings": 64,
                        "beta_fast": 32,
                        "beta_slow": 1,
                        "mscale": 0.707,
                        "mscale_all_dim": 0.707,
                    },
                },
            ),
        ]

        ids = torch.tensor([[3, 18, 44, 7, 62, 29, 15, 81]], dtype=torch.long)
        for name, extra in cases:
            with self.subTest(case=name):
                hf_cfg = HFConfig(
                    vocab_size=96,
                    hidden_size=32,
                    intermediate_size=48,
                    moe_intermediate_size=16,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=4,
                    first_k_dense_replace=1,
                    n_routed_experts=4,
                    n_shared_experts=1,
                    num_experts_per_tok=2,
                    kv_lora_rank=16,
                    qk_nope_head_dim=8,
                    qk_rope_head_dim=8,
                    v_head_dim=12,
                    max_position_embeddings=256,
                    rms_norm_eps=1e-6,
                    tie_word_embeddings=False,
                    **extra,
                )
                hf_model: Any = HFModel(hf_cfg)
                hf_model = hf_model.to(dtype=torch.float32).eval()
                _init_weights(cast(nn.Module, hf_model), seed=101 if extra["q_lora_rank"] is None else 202)

                with tempfile.TemporaryDirectory() as tmpdir:
                    hf_model.save_pretrained(tmpdir)
                    our_model = cast(
                        deepseek_v2.DeepSeekV2ForCausalLM,
                        hf_loader.load_pretrained(tmpdir, device="cpu", dtype=torch.float32).model,
                    ).eval()

                with torch.no_grad():
                    hf_out = cast(torch.Tensor, hf_model(input_ids=ids, use_cache=False).logits)
                    our_full = our_model(ids)
                    self.assertLess((hf_out - our_full).abs().max().item(), 1e-4)

                    cache = our_model.allocate_cache(1, 16)
                    our_pre = our_model(ids[:, :5], cache=cache, cache_position=torch.arange(5, dtype=torch.long))
                    our_steps = [
                        our_model(ids[:, p : p + 1], cache=cache, cache_position=torch.tensor([p], dtype=torch.long))
                        for p in range(5, ids.shape[1])
                    ]
                    our_inc = torch.cat([our_pre, *our_steps], dim=1)
                    self.assertLess((hf_out - our_inc).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
