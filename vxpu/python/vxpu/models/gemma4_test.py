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

"""Unit tests for the pure-PyTorch Gemma 4 causal language model."""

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
import torch.nn.functional as F

from vxpu.models import gemma4, generate, hf_loader, lora


def _manual_seed(seed: int) -> None:
    fn = cast(Callable[[int], object], getattr(torch, "manual_seed"))
    fn(seed)


def _backward(loss: torch.Tensor) -> None:
    fn: Callable[[], object] = getattr(loss, "backward")
    fn()


def _save_safetensors(tensors: dict[str, torch.Tensor], path: str) -> None:
    fn = cast(Callable[[dict[str, torch.Tensor], str], None], getattr(safetensors_torch, "save_file"))
    fn(tensors, path)


def _tiny_dense_config(*, tie_word_embeddings: bool = True) -> gemma4.Gemma4Config:
    return gemma4.Gemma4Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        sliding_window=4,
        layer_types=("sliding_attention", "full_attention", "sliding_attention", "full_attention"),
        attention_k_eq_v=True,
        num_kv_shared_layers=2,
        use_double_wide_mlp=True,
        final_logit_softcapping=30.0,
        vocab_size_per_layer_input=128,
        hidden_size_per_layer_input=16,
        tie_word_embeddings=tie_word_embeddings,
        dtype=torch.float32,
    )


def _tiny_moe_config() -> gemma4.Gemma4Config:
    return gemma4.Gemma4Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        sliding_window=4,
        layer_types=("sliding_attention", "full_attention"),
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        final_logit_softcapping=30.0,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=24,
        tie_word_embeddings=True,
        dtype=torch.float32,
    )


def _init_random_model(config: gemma4.Gemma4Config, seed: int = 7) -> gemma4.Gemma4ForCausalLM:
    _manual_seed(seed)
    model = gemma4.Gemma4ForCausalLM(config).to(dtype=config.dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".weight") and param.ndim == 2:
                param.normal_(0.0, 0.04)
            elif name.endswith(".weight") and param.ndim == 1:
                param.fill_(1.0).add_(torch.randn_like(param) * 0.05)
            elif name.endswith(("scale", "per_expert_scale")):
                param.fill_(1.0).add_(torch.randn_like(param) * 0.1)
            else:
                param.normal_(0.0, 0.04)
        for i, layer in enumerate(model.model.layers):
            cast(gemma4.Gemma4DecoderLayer, layer).layer_scalar.fill_(0.85 + 0.05 * i)
    model.eval()
    return model


class Gemma4Test(unittest.TestCase):
    def test_no_vxpu_imports(self) -> None:
        sibling_modules = {"hf_loader", "layers"}
        tree = ast.parse(inspect.getsource(gemma4))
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

    def test_prefill_decode_left_padding_while_loop_and_lora(self) -> None:
        cfg = _tiny_dense_config(tie_word_embeddings=True)
        model = _init_random_model(cfg, seed=7)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)

        # Sequence length 10 exceeds sliding_window=4 to exercise sliding truncation.
        full_seq = torch.tensor([[7, 42, 13, 2, 19, 88, 5, 101, 23, 64]], dtype=torch.long)
        prefill_len = 6
        max_len = 16

        with torch.no_grad():
            full_logits = model(full_seq)

        cache = model.allocate_cache(batch_size=1, max_cache_len=max_len)
        self.assertEqual(len(cache.k_cache), cfg.first_kv_shared_layer())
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

        # Batched left-padded prefill + decode matches unpadded single-sequence forward.
        pad_seq_a = torch.tensor([[0, 0, 7, 42, 13, 2]], dtype=torch.long)
        unpad_seq_a = torch.tensor([[7, 42, 13, 2, 19, 88]], dtype=torch.long)
        batch_prompt = torch.cat((pad_seq_a, full_seq[:, :prefill_len]), dim=0)
        batch_next_0 = torch.tensor([[19], [int(full_seq[0, prefill_len].item())]], dtype=torch.long)
        batch_next_1 = torch.tensor([[88], [int(full_seq[0, prefill_len + 1].item())]], dtype=torch.long)

        hf_pre_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
        hf_dec0_mask = torch.cat((hf_pre_mask, torch.ones((2, 1), dtype=torch.long)), dim=1)
        hf_dec1_mask = torch.cat((hf_dec0_mask, torch.ones((2, 1), dtype=torch.long)), dim=1)

        batch_cache = model.allocate_cache(batch_size=2, max_cache_len=max_len)
        with torch.no_grad():
            ref_a = model(unpad_seq_a)
            b_pre = model(
                batch_prompt, cache=batch_cache, cache_position=torch.arange(prefill_len), attention_mask=hf_pre_mask
            )
            b_d0 = model(
                batch_next_0, cache=batch_cache, cache_position=torch.tensor([prefill_len]), attention_mask=hf_dec0_mask
            )
            b_d1 = model(
                batch_next_1,
                cache=batch_cache,
                cache_position=torch.tensor([prefill_len + 1]),
                attention_mask=hf_dec1_mask,
            )
        self.assertTrue(torch.isfinite(b_pre).all().item())
        self.assertLess((ref_a[0, :4] - b_pre[0, 2:]).abs().max().item(), 1e-5)
        self.assertLess((ref_a[0, 4:5] - b_d0[0]).abs().max().item(), 1e-5)
        self.assertLess((ref_a[0, 5:6] - b_d1[0]).abs().max().item(), 1e-5)
        self.assertLess((full_logits[0, prefill_len : prefill_len + 1] - b_d0[1]).abs().max().item(), 1e-5)
        self.assertLess((full_logits[0, prefill_len + 1 : prefill_len + 2] - b_d1[1]).abs().max().item(), 1e-5)

        # WhileLoopGenerator matches eager greedy decode step-for-step.
        prompt = full_seq[:, :prefill_len]
        gen_steps = 5
        eager_seq = prompt.clone()
        with torch.no_grad():
            for _ in range(gen_steps):
                next_tok = model(eager_seq)[:, -1].argmax(dim=-1, keepdim=True)
                eager_seq = torch.cat((eager_seq, next_tok), dim=1)

        gen = generate.WhileLoopGenerator(
            model,
            max_new_tokens=gen_steps,
            eos_token_ids=(),
            batch_size=1,
            max_cache_len=max_len,
            pad_token_id=0,
        )
        gen_out = gen.generate(prompt, do_sample=False)
        self.assertTrue(torch.equal(gen_out[0], eager_seq[0, prefill_len:]))

        # LoRA attachment and merging work via vxpu.models.layers.Linear.
        lora_model = _init_random_model(cfg, seed=7)
        n_replaced = lora.attach_lora(lora_model, targets=("q_proj", "o_proj"), rank=4, alpha=8.0)
        self.assertEqual(n_replaced, 2 * cfg.num_hidden_layers)
        with torch.no_grad():
            lora_logits = lora_model(prompt)
        self.assertLess((full_logits[:, :prefill_len] - lora_logits).abs().max().item(), 1e-5)
        n_merged = lora.merge_lora(lora_model)
        self.assertEqual(n_merged, n_replaced)

    def test_hf_loader_round_trip_and_multimodal_checkpoint(self) -> None:
        cfg = _tiny_dense_config(tie_word_embeddings=True)
        model = _init_random_model(cfg, seed=13)
        prompt = torch.tensor([[3, 19, 42, 7, 101, 55]], dtype=torch.long)

        with tempfile.TemporaryDirectory() as tmp:
            # 1. save_pretrained without raw_config infers config.json and round-trips cleanly.
            saved_dir = os.path.join(tmp, "inferred_gemma4")
            hf_loader.save_pretrained(model, saved_dir)
            loaded = hf_loader.load_pretrained(saved_dir, device="cpu", dtype=torch.float32)
            self.assertIsInstance(loaded.model, gemma4.Gemma4ForCausalLM)
            self.assertEqual(loaded.config, cfg)
            reloaded = cast(gemma4.Gemma4ForCausalLM, loaded.model)
            self.assertIs(reloaded.lm_head.weight, reloaded.model.embed_tokens.weight)
            with torch.no_grad():
                torch.testing.assert_close(reloaded(prompt), model(prompt), rtol=0.0, atol=1e-6)

            # 2. Multimodal gemma4 checkpoint with nested text_config, model.language_model.* keys,
            # ignored vision/audio keys, and ignored redundant shared-layer KV keys.
            mm_dir = os.path.join(tmp, "multimodal_gemma4")
            os.makedirs(mm_dir)
            mm_config: dict[str, Any] = {
                "model_type": "gemma4",
                "tie_word_embeddings": True,
                "text_config": {
                    "model_type": "gemma4_text",
                    "vocab_size": cfg.vocab_size,
                    "hidden_size": cfg.hidden_size,
                    "intermediate_size": cfg.intermediate_size,
                    "num_hidden_layers": cfg.num_hidden_layers,
                    "num_attention_heads": cfg.num_attention_heads,
                    "num_key_value_heads": cfg.num_key_value_heads,
                    "num_global_key_value_heads": cfg.num_global_key_value_heads,
                    "head_dim": cfg.head_dim,
                    "global_head_dim": cfg.global_head_dim,
                    "sliding_window": cfg.sliding_window,
                    "layer_types": list(cfg.layer_types),
                    "attention_k_eq_v": cfg.attention_k_eq_v,
                    "num_kv_shared_layers": cfg.num_kv_shared_layers,
                    "use_double_wide_mlp": cfg.use_double_wide_mlp,
                    "final_logit_softcapping": cfg.final_logit_softcapping,
                    "vocab_size_per_layer_input": cfg.vocab_size_per_layer_input,
                    "hidden_size_per_layer_input": cfg.hidden_size_per_layer_input,
                    "use_bidirectional_attention": "vision",
                    "dtype": "float32",
                },
            }
            with open(os.path.join(mm_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(mm_config, f)

            mm_tensors: dict[str, torch.Tensor] = {}
            for k, v in model.state_dict().items():
                if k == "lm_head.weight":
                    continue
                if k.startswith("model."):
                    mm_tensors["model.language_model." + k[len("model.") :]] = v.detach().clone()
                else:
                    mm_tensors[k] = v.detach().clone()
            mm_tensors["model.vision_tower.patch_embed.weight"] = torch.zeros(4, 4)
            mm_tensors["model.audio_tower.conv.weight"] = torch.zeros(4, 4)
            mm_tensors["model.language_model.layers.2.self_attn.k_proj.weight"] = torch.zeros(32, 32)
            _save_safetensors(mm_tensors, os.path.join(mm_dir, "model.safetensors"))

            loaded_mm = hf_loader.load_pretrained(mm_dir, device="cpu", dtype=torch.float32)
            self.assertIsInstance(loaded_mm.model, gemma4.Gemma4ForCausalLM)
            self.assertEqual(loaded_mm.model_type, "gemma4")
            mm_model = cast(gemma4.Gemma4ForCausalLM, loaded_mm.model)
            self.assertIs(mm_model.lm_head.weight, mm_model.model.embed_tokens.weight)
            with torch.no_grad():
                torch.testing.assert_close(mm_model(prompt), model(prompt), rtol=0.0, atol=1e-6)

        with self.assertRaisesRegex(ValueError, "does not support model_type"):
            gemma4.Gemma4Config.from_dict({"model_type": "llama"})
        with self.assertRaisesRegex(ValueError, "does not support bidirectional attention"):
            gemma4.Gemma4Config.from_dict({"model_type": "gemma4_text", "use_bidirectional_attention": "all"})
        with self.assertRaisesRegex(ValueError, "config is required"):
            gemma4.load_gemma4_from_hf({})

        default_rope_cfg = gemma4.Gemma4Config.from_dict({
            "model_type": "gemma4_text",
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 32,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 1000000.0},
            },
        })
        self.assertEqual(default_rope_cfg.full_rope_type, "default")
        self.assertEqual(default_rope_cfg.full_partial_rotary_factor, 1.0)
        rotary = gemma4.Gemma4RotaryEmbedding(default_rope_cfg)
        self.assertEqual(rotary.full_inv_freq.shape, (16,))

        linear_rope_cfg = gemma4.Gemma4Config.from_dict({
            "model_type": "gemma4_text",
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 32,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {
                "full_attention": {"rope_type": "linear", "rope_theta": 1000000.0, "factor": 2.0},
            },
        })
        self.assertEqual(linear_rope_cfg.full_partial_rotary_factor, 1.0)

        explicit_partial_cfg = gemma4.Gemma4Config.from_dict({
            "model_type": "gemma4_text",
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 32,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
            },
        })
        self.assertEqual(explicit_partial_cfg.full_partial_rotary_factor, 0.5)

        prop_rope_cfg = gemma4.Gemma4Config.from_dict({
            "model_type": "gemma4_text",
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 32,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {
                "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0},
            },
        })
        self.assertEqual(prop_rope_cfg.full_partial_rotary_factor, 0.25)

    def test_torch_compile_fullgraph_dense_and_moe(self) -> None:
        for name, cfg in (("dense_ple", _tiny_dense_config()), ("moe", _tiny_moe_config())):
            with self.subTest(variant=name):
                model = _init_random_model(cfg, seed=19)
                prompt = torch.tensor([[5, 11, 29, 4, 77, 18]], dtype=torch.long)
                max_len = 16

                eager_cache = model.allocate_cache(batch_size=1, max_cache_len=max_len)
                with torch.no_grad():
                    eager_pre = model(prompt, cache=eager_cache, cache_position=torch.arange(prompt.shape[1]))
                    tok = eager_pre[:, -1].argmax(dim=-1, keepdim=True)
                    eager_dec = model(tok, cache=eager_cache, cache_position=torch.tensor([prompt.shape[1]]))

                compiled_model: Any = torch.compile(model, fullgraph=True)
                comp_cache = model.allocate_cache(batch_size=1, max_cache_len=max_len)
                with torch.no_grad():
                    comp_pre = cast(
                        torch.Tensor,
                        compiled_model(prompt, cache=comp_cache, cache_position=torch.arange(prompt.shape[1])),
                    )
                    comp_dec = cast(
                        torch.Tensor,
                        compiled_model(tok, cache=comp_cache, cache_position=torch.tensor([prompt.shape[1]])),
                    )
                self.assertLess((eager_pre - comp_pre).abs().max().item(), 1e-4)
                self.assertLess((eager_dec - comp_dec).abs().max().item(), 1e-4)

                # Training forward + backward compiles without graph breaks.
                model.train()
                model.zero_grad(set_to_none=True)
                targets = torch.tensor([[11, 29, 4, 77, 18, 9]], dtype=torch.long)

                def loss_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                    logits = model(x)
                    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))

                compiled_loss: Any = torch.compile(loss_fn, fullgraph=True)
                loss = cast(torch.Tensor, compiled_loss(prompt, targets))
                _backward(loss)
                self.assertTrue(torch.isfinite(loss).item())
                assert model.model.embed_tokens.weight.grad is not None
                self.assertGreater(model.model.embed_tokens.weight.grad.abs().max().item(), 0.0)

    def test_numerical_parity_against_hf_transformers(self) -> None:
        try:
            from transformers import (
                Gemma4Config,
                Gemma4ForCausalLM,
                Gemma4ForConditionalGeneration,
                Gemma4TextConfig,
            )
        except ImportError:
            self.skipTest("Installed transformers package does not provide Gemma 4 classes")

        prompt = torch.tensor([[3, 19, 42, 7, 101, 55, 12, 88]], dtype=torch.long)

        hf_text_cfg_cls: Any = Gemma4TextConfig
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Dense + PLE + KV-sharing + double-wide MLP + k=v + proportional RoPE + softcapping.
            _manual_seed(23)
            hf_dense_cfg: Any = hf_text_cfg_cls(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                global_head_dim=32,
                num_global_key_value_heads=1,
                sliding_window=4,
                layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                hidden_size_per_layer_input=16,
                vocab_size_per_layer_input=128,
                attention_k_eq_v=True,
                num_kv_shared_layers=2,
                use_double_wide_mlp=True,
                final_logit_softcapping=30.0,
                tie_word_embeddings=True,
            )
            hf_dense: Any = Gemma4ForCausalLM(hf_dense_cfg)
            with torch.no_grad():
                for i, layer in enumerate(hf_dense.model.layers):
                    layer.layer_scalar.fill_(0.8 + 0.07 * i)
            hf_dense.eval()
            dense_dir = os.path.join(tmp, "hf_dense")
            hf_dense.save_pretrained(dense_dir)

            our_dense_f32 = gemma4.load_gemma4_from_hf(dense_dir, device="cpu", dtype=torch.float32)
            our_dense_bf16 = gemma4.load_gemma4_from_hf(dense_dir, device="cpu", dtype=torch.bfloat16)
            with torch.no_grad():
                hf_logits = cast(torch.Tensor, hf_dense(input_ids=prompt, use_cache=False).logits)
                our_logits = our_dense_f32(prompt)
                our_bf16_logits = our_dense_bf16(prompt)
            self.assertLess((hf_logits - our_logits).abs().max().item(), 1e-4)
            self.assertLess((hf_logits - our_bf16_logits.float()).abs().max().item(), 5e-2)

            # 2. Multimodal Gemma4ForConditionalGeneration checkpoint loaded via hf_loader.load_pretrained.
            _manual_seed(29)
            hf_mm_cfg: Any = Gemma4Config(text_config=hf_dense_cfg, vision_config=None, audio_config=None)
            hf_mm: Any = Gemma4ForConditionalGeneration(hf_mm_cfg)
            hf_mm.eval()
            mm_dir = os.path.join(tmp, "hf_mm")
            hf_mm.save_pretrained(mm_dir)

            loaded_mm = hf_loader.load_pretrained(mm_dir, device="cpu", dtype=torch.float32)
            with torch.no_grad():
                hf_mm_logits = cast(torch.Tensor, hf_mm(input_ids=prompt, use_cache=False).logits)
                our_mm_logits = cast(torch.Tensor, loaded_mm.model(prompt))
            self.assertLess((hf_mm_logits - our_mm_logits).abs().max().item(), 1e-4)

            # 3. MoE variant (26B-A4B architecture) in both fp32 and bf16 grouped_mm prefill.
            _manual_seed(31)
            hf_moe_cfg: Any = hf_text_cfg_cls(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                global_head_dim=32,
                num_global_key_value_heads=1,
                sliding_window=4,
                layer_types=["sliding_attention", "full_attention"],
                hidden_size_per_layer_input=0,
                attention_k_eq_v=True,
                num_kv_shared_layers=0,
                enable_moe_block=True,
                num_experts=4,
                top_k_experts=2,
                moe_intermediate_size=24,
                final_logit_softcapping=30.0,
                tie_word_embeddings=True,
            )
            hf_moe: Any = Gemma4ForCausalLM(hf_moe_cfg)
            with torch.no_grad():
                for layer in hf_moe.model.layers:
                    layer.router.scale.fill_(1.0).add_(torch.randn_like(layer.router.scale) * 0.1)
                    layer.router.per_expert_scale.fill_(1.0).add_(
                        torch.randn_like(layer.router.per_expert_scale) * 0.2
                    )
            hf_moe.eval()
            moe_dir = os.path.join(tmp, "hf_moe")
            hf_moe.save_pretrained(moe_dir)

            our_moe_f32 = gemma4.load_gemma4_from_hf(moe_dir, device="cpu", dtype=torch.float32)
            our_moe_bf16 = gemma4.load_gemma4_from_hf(moe_dir, device="cpu", dtype=torch.bfloat16)
            with torch.no_grad():
                hf_moe_logits = cast(torch.Tensor, hf_moe(input_ids=prompt, use_cache=False).logits)
                our_moe_logits = our_moe_f32(prompt)
                our_moe_bf16_logits = our_moe_bf16(prompt)
                # Single-token decode exercises the bmm path in Gemma4Experts.
                hf_moe_1 = cast(torch.Tensor, hf_moe(input_ids=prompt[:, :1], use_cache=False).logits)
                our_moe_1 = our_moe_f32(prompt[:, :1])
            self.assertLess((hf_moe_logits - our_moe_logits).abs().max().item(), 1e-4)
            self.assertLess((hf_moe_1 - our_moe_1).abs().max().item(), 1e-4)
            self.assertLess((hf_moe_logits - our_moe_bf16_logits.float()).abs().max().item(), 5e-2)


if __name__ == "__main__":
    unittest.main()
