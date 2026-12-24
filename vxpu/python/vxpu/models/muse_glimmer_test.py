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

"""Unit tests for the pure-PyTorch Muse Glimmer text backbone."""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import asdict
import importlib
import inspect
import json
import os
import tempfile
from typing import Any, cast
import unittest

import safetensors.torch as safetensors_torch
import torch
import torch.nn as nn

from vxpu.models import generate, hf_loader, lora, muse_glimmer

_save_file = cast(Callable[[dict[str, torch.Tensor], str], None], getattr(safetensors_torch, "save_file"))


def _backward(loss: torch.Tensor) -> None:
    cast(Callable[[], object], getattr(loss, "backward"))()


def _init_weights(model: nn.Module, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.08)
            elif name.endswith("model.norm.weight"):
                param.copy_(1.0 + torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.05)
            else:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.05)


def _tiny_config(
    *,
    num_hidden_layers: int = 4,
    sliding_window: int | None = 4,
    layer_types: tuple[str, ...] = (),
    layer_rope_theta: tuple[float, ...] = (),
    tie_word_embeddings: bool = False,
) -> muse_glimmer.MuseGlimmerConfig:
    return muse_glimmer.MuseGlimmerConfig(
        vocab_size=96,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=4,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        qk_scale_factor=3.87,
        output_multiplier=0.25,
        final_logit_softcapping=20.0,
        rope_theta=500000.0,
        sliding_window=sliding_window,
        layer_types=layer_types,
        layer_rope_theta=layer_rope_theta,
        tie_word_embeddings=tie_word_embeddings,
        dtype=torch.float32,
    )


def _build_tiny_model(
    *,
    seed: int = 7,
    num_hidden_layers: int = 4,
    sliding_window: int | None = 4,
    layer_types: tuple[str, ...] = (),
    layer_rope_theta: tuple[float, ...] = (),
    tie_word_embeddings: bool = False,
) -> muse_glimmer.MuseGlimmerForCausalLM:
    cfg = _tiny_config(
        num_hidden_layers=num_hidden_layers,
        sliding_window=sliding_window,
        layer_types=layer_types,
        layer_rope_theta=layer_rope_theta,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = muse_glimmer.MuseGlimmerForCausalLM(cfg).eval()
    _init_weights(model, seed)
    return model


def _to_multimodal_state_dict(
    model: muse_glimmer.MuseGlimmerForCausalLM, *, include_vision: bool = True
) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for name, param in model.state_dict().items():
        if model.config.tie_word_embeddings and name == "lm_head.weight":
            continue
        if name.startswith("model."):
            hf_name = "model.language_model." + name[len("model.") :]
        else:
            hf_name = name
        tensors[hf_name] = param.detach().clone().contiguous()
    if include_vision:
        tensors["model.vision_tower.ln_pre.weight"] = torch.ones(16, dtype=torch.float32)
        tensors["model.vision_tower.patch_embedder.patch_embedding.weight"] = torch.zeros((16, 3, 2, 2))
        tensors["model.vision_adapter.fc1.weight"] = torch.zeros((16, 16))
        tensors["model.vision_projection.weight"] = torch.zeros((model.config.hidden_size, 16))
    return tensors


def _multimodal_raw_config(cfg: muse_glimmer.MuseGlimmerConfig) -> dict[str, Any]:
    text_cfg: dict[str, Any] = {
        **asdict(cfg),
        "model_type": "muse_glimmer_text",
        "hidden_activation": "silu",
        "rope_parameters": {"rope_theta": cfg.rope_theta, "rope_type": "default"},
        "eos_token_id": 91,
        "bos_token_id": 90,
    }
    text_cfg.pop("dtype", None)
    text_cfg.pop("fp8_block_size", None)
    text_cfg.pop("rope_theta", None)
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "dtype": "float32",
        "text_config": text_cfg,
        "vision_config": {"model_type": "muse_glimmer_vision", "hidden_size": 16},
    }


def _eager_greedy(
    model: muse_glimmer.MuseGlimmerForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    *,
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
            seq = torch.cat([seq, next_tok], dim=1)
            if mask is not None:
                mask = torch.cat([mask, torch.ones_like(next_tok, dtype=mask.dtype)], dim=1)
    return torch.cat(generated, dim=1)


class MuseGlimmerTest(unittest.TestCase):
    def test_no_vxpu_imports(self) -> None:
        tree = ast.parse(inspect.getsource(muse_glimmer))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith(("vxpu", "torch_vxpu")), f"Forbidden import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    self.assertIn(node.module, ("hf_loader", "layers"), f"Unexpected relative import: .{node.module}")
                elif node.module is not None:
                    self.assertFalse(
                        node.module.startswith(("vxpu", "torch_vxpu")),
                        f"Forbidden import: {node.module}",
                    )

    def test_config_parsing_and_validation(self) -> None:
        cfg_30b = muse_glimmer.MuseGlimmerConfig.from_dict({
            "model_type": "muse_glimmer",
            "dtype": "bfloat16",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "vocab_size": 202048,
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "hidden_activation": "silu",
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
                "sliding_window": 2048,
                "tie_word_embeddings": False,
            },
            "vision_config": {"model_type": "muse_glimmer_vision", "hidden_size": 1536},
        })
        self.assertEqual(cfg_30b.hidden_size, 6656)
        self.assertEqual(cfg_30b.num_attention_heads, 32)
        self.assertEqual(cfg_30b.num_key_value_heads, 2)
        self.assertEqual(cfg_30b.head_dim, 128)
        self.assertEqual(cfg_30b.dtype, torch.bfloat16)
        self.assertEqual(len(cfg_30b.layer_types), 52)
        self.assertEqual(
            cfg_30b.layer_types[:4],
            ("sliding_attention", "sliding_attention", "sliding_attention", "full_attention"),
        )
        self.assertEqual(cfg_30b.layer_types[-1], "full_attention")
        self.assertEqual(cfg_30b.layer_rope_theta[:4], (500000.0, 500000.0, 500000.0, 0.0))
        self.assertEqual(cfg_30b.layer_rope_theta[-1], 0.0)

        with self.assertRaises(ValueError):
            muse_glimmer.MuseGlimmerConfig.from_dict({"model_type": "llama"})
        with self.assertRaises(ValueError):
            muse_glimmer.MuseGlimmerConfig.from_dict({"model_type": "muse_glimmer_text", "hidden_activation": "gelu"})
        with self.assertRaises(ValueError):
            muse_glimmer.MuseGlimmerConfig.from_dict(
                {"model_type": "muse_glimmer_text", "hidden_activation": None, "hidden_act": "gelu"}
            )

        # Explicit JSON null values in text_config fall back to secondary keys and defaults.
        cfg_nulls = muse_glimmer.MuseGlimmerConfig.from_dict({
            "model_type": "muse_glimmer",
            "tie_word_embeddings": True,
            "pad_token_id": 0,
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_activation": None,
                "hidden_act": "silu",
                "rope_parameters": {"rope_theta": None, "rope_type": "default"},
                "rope_theta": 10000.0,
                "tie_word_embeddings": None,
                "pad_token_id": None,
                "num_hidden_layers": 2,
                "layer_types": ["full_attention", "sliding_attention"],
            },
        })
        self.assertEqual(cfg_nulls.rope_theta, 10000.0)
        self.assertTrue(cfg_nulls.tie_word_embeddings)
        self.assertEqual(cfg_nulls.pad_token_id, 0)
        # Default layer_rope_theta follows explicit layer_types (0.0 for full_attention, rope_theta for sliding).
        self.assertEqual(cfg_nulls.layer_rope_theta, (0.0, 10000.0))

        with self.assertRaises(ValueError):
            muse_glimmer.MuseGlimmerConfig.from_dict(
                {"model_type": "muse_glimmer_text", "rope_parameters": {"rope_type": "yarn"}}
            )
        with self.assertRaises(ValueError):
            muse_glimmer.MuseGlimmerConfig.from_dict(
                {"model_type": "muse_glimmer_text", "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"]}
            )
        with self.assertRaises(ValueError):
            muse_glimmer.MuseGlimmerConfig.from_dict({"model_type": "muse_glimmer_text", "sliding_window": 0})
        with self.assertRaises(ValueError):
            muse_glimmer.load_muse_glimmer_from_hf({})

        tiny = _build_tiny_model(seed=3)
        missing = {k: v for k, v in _to_multimodal_state_dict(tiny, include_vision=False).items() if k != "lm_head.weight"}
        with self.assertRaisesRegex(ValueError, "lm_head.weight"):
            muse_glimmer.load_muse_glimmer_from_hf(missing, tiny.config, device="cpu")

    def test_multimodal_checkpoint_loading_ignores_vision_weights(self) -> None:
        for tied in (False, True):
            orig = _build_tiny_model(seed=11 + int(tied), tie_word_embeddings=tied)
            mm_tensors = _to_multimodal_state_dict(orig, include_vision=True)
            raw_cfg = _multimodal_raw_config(orig.config)
            prompt = torch.tensor([[3, 14, 27, 5, 41, 62]], dtype=torch.long)

            with tempfile.TemporaryDirectory() as tmp:
                with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(raw_cfg, f)
                _save_file(mm_tensors, os.path.join(tmp, "model.safetensors"))

                loaded_disk = muse_glimmer.load_muse_glimmer_from_hf(tmp, device="cpu", dtype=torch.float32)
                loaded_mem = muse_glimmer.load_muse_glimmer_from_hf(
                    mm_tensors, orig.config, device="cpu", dtype=torch.float32
                )

            if tied:
                self.assertIs(loaded_disk.lm_head.weight, loaded_disk.model.embed_tokens.weight)
                self.assertIs(loaded_mem.lm_head.weight, loaded_mem.model.embed_tokens.weight)
            with torch.no_grad():
                expected = orig(prompt)
                torch.testing.assert_close(loaded_disk(prompt), expected, rtol=0.0, atol=1e-6)
                torch.testing.assert_close(loaded_mem(prompt), expected, rtol=0.0, atol=1e-6)

    def test_sliding_window_and_gated_attention_semantics(self) -> None:
        # 1. On a sliding-only 1-layer model with window=3, changing token 0 must not affect position >= 3.
        sw_model = _build_tiny_model(
            seed=23,
            num_hidden_layers=1,
            sliding_window=3,
            layer_types=("sliding_attention",),
            layer_rope_theta=(500000.0,),
        )
        seq_a = torch.tensor([[5, 11, 17, 23, 29, 31]], dtype=torch.long)
        seq_b = torch.tensor([[42, 11, 17, 23, 29, 31]], dtype=torch.long)
        with torch.no_grad():
            out_a = sw_model(seq_a)
            out_b = sw_model(seq_b)
        self.assertGreater((out_a[:, 2] - out_b[:, 2]).abs().max().item(), 1e-4)
        torch.testing.assert_close(out_a[:, 3:], out_b[:, 3:], rtol=0.0, atol=1e-6)

        # 2. On a hybrid 4-layer model ending in full_attention, changing token 0 DOES affect position 5.
        hybrid = _build_tiny_model(seed=29, num_hidden_layers=4, sliding_window=3)
        with torch.no_grad():
            h_a = hybrid(seq_a)
            h_b = hybrid(seq_b)
        self.assertGreater((h_a[:, 5] - h_b[:, 5]).abs().max().item(), 1e-4)

        # 3. Gated attention: shifting gate_proj weights changes attention output.
        with torch.no_grad():
            before = hybrid(seq_a)
            layer0 = cast(muse_glimmer.MuseGlimmerDecoderLayer, hybrid.model.layers[0])
            layer0.self_attn.gate_proj.weight.add_(1.5)
            after = hybrid(seq_a)
        self.assertGreater((before - after).abs().max().item(), 1e-3)

    def test_prefill_decode_and_while_loop_generator_parity(self) -> None:
        model = _build_tiny_model(seed=37, num_hidden_layers=4, sliding_window=4)

        # Unpadded prefill (len=5 > sliding_window=4) + 5 incremental decode steps.
        tokens = torch.tensor([[1, 8, 15, 22, 29, 36, 43, 50, 57, 64]], dtype=torch.long)
        prefill_len = 5
        with torch.no_grad():
            eager_full = model(tokens)
            cache = model.allocate_cache(batch_size=1, max_cache_len=16)
            prefill_pos = torch.arange(prefill_len, dtype=torch.long)
            prefill_out = model(tokens[:, :prefill_len], cache=cache, cache_position=prefill_pos)
            torch.testing.assert_close(prefill_out, eager_full[:, :prefill_len], rtol=1e-5, atol=1e-5)

            for step in range(prefill_len, tokens.shape[1]):
                pos = torch.tensor([step], dtype=torch.long)
                step_out = model(tokens[:, step : step + 1], cache=cache, cache_position=pos)
                torch.testing.assert_close(step_out, eager_full[:, step : step + 1], rtol=1e-5, atol=1e-5)

        # Batched left-padded prefill + incremental decode parity against eager full forward.
        batch_tokens = torch.tensor(
            [[0, 0, 4, 12, 20, 28, 36, 44], [2, 9, 16, 23, 30, 37, 45, 52]],
            dtype=torch.long,
        )
        batch_mask = torch.tensor(
            [[0, 0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]],
            dtype=torch.long,
        )
        b_prefill = 5
        with torch.no_grad():
            eager_batch = model(batch_tokens, attention_mask=batch_mask)
            b_cache = model.allocate_cache(batch_size=2, max_cache_len=16)
            p_pos = torch.arange(b_prefill, dtype=torch.long)
            p_out = model(
                batch_tokens[:, :b_prefill],
                cache=b_cache,
                cache_position=p_pos,
                attention_mask=batch_mask[:, :b_prefill],
            )
            self.assertTrue(torch.isfinite(p_out).all())
            torch.testing.assert_close(p_out[:, 2:], eager_batch[:, 2:b_prefill], rtol=1e-5, atol=1e-5)
            for step in range(b_prefill, batch_tokens.shape[1]):
                pos = torch.tensor([step], dtype=torch.long)
                s_out = model(
                    batch_tokens[:, step : step + 1],
                    cache=b_cache,
                    cache_position=pos,
                    attention_mask=batch_mask[:, : step + 1],
                )
                torch.testing.assert_close(s_out, eager_batch[:, step : step + 1], rtol=1e-5, atol=1e-5)

        # WhileLoopGenerator greedy parity (unpadded and batched left-padded, compiled fullgraph=True).
        prompt_unpadded = torch.tensor([[3, 10, 17, 24, 31]], dtype=torch.long)
        gen_unpadded = generate.WhileLoopGenerator(
            model, max_new_tokens=6, eos_token_ids=(95,), batch_size=1, max_cache_len=16, pad_token_id=0
        )
        expected_unpadded = _eager_greedy(model, prompt_unpadded, max_new_tokens=6)
        got_unpadded = gen_unpadded.generate(prompt_unpadded, do_sample=False)
        self.assertTrue(torch.equal(got_unpadded, expected_unpadded))

        prompt_padded = torch.tensor([[0, 0, 7, 14, 21], [5, 12, 19, 26, 33]], dtype=torch.long)
        mask_padded = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
        gen_padded = generate.WhileLoopGenerator(
            model, max_new_tokens=6, eos_token_ids=(95,), batch_size=2, max_cache_len=16, pad_token_id=0
        )
        expected_padded = _eager_greedy(model, prompt_padded, max_new_tokens=6, attention_mask=mask_padded)
        got_padded = gen_padded.generate(prompt_padded, attention_mask=mask_padded, do_sample=False)
        self.assertTrue(torch.equal(got_padded, expected_padded))

    def test_hf_loader_roundtrip(self) -> None:
        model = _build_tiny_model(seed=41, num_hidden_layers=4, sliding_window=4)
        prompt = torch.tensor([[2, 9, 18, 27, 36, 45]], dtype=torch.long)
        with torch.no_grad():
            expected_logits = model(prompt)

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Text-only save_pretrained -> load_pretrained round-trip (config auto-serialized).
            text_dir = os.path.join(tmp, "text_ckpt")
            hf_loader.save_pretrained(model, text_dir)
            loaded_text = hf_loader.load_pretrained(text_dir, device="cpu", dtype=torch.float32)
            self.assertIsInstance(loaded_text.model, muse_glimmer.MuseGlimmerForCausalLM)
            self.assertEqual(loaded_text.model_type, "muse_glimmer_text")
            self.assertEqual(loaded_text.config, model.config)
            with torch.no_grad():
                torch.testing.assert_close(loaded_text.model(prompt), expected_logits, rtol=0.0, atol=1e-6)

            # 2. Multimodal checkpoint with nested text_config + vision weights -> load_pretrained -> save_pretrained.
            mm_dir = os.path.join(tmp, "mm_ckpt")
            os.makedirs(mm_dir)
            with open(os.path.join(mm_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(_multimodal_raw_config(model.config), f)
            _save_file(_to_multimodal_state_dict(model, include_vision=True), os.path.join(mm_dir, "model.safetensors"))

            loaded_mm = hf_loader.load_pretrained(mm_dir, device="cpu", dtype=torch.float32)
            self.assertIsInstance(loaded_mm.model, muse_glimmer.MuseGlimmerForCausalLM)
            self.assertEqual(loaded_mm.model_type, "muse_glimmer")
            self.assertEqual(loaded_mm.eos_token_ids, (91,))
            with torch.no_grad():
                torch.testing.assert_close(loaded_mm.model(prompt), expected_logits, rtol=0.0, atol=1e-6)

            resaved_dir = os.path.join(tmp, "resaved_ckpt")
            hf_loader.save_pretrained(loaded_mm.model, resaved_dir, files=loaded_mm.config_files)
            reloaded = hf_loader.load_pretrained(resaved_dir, device="cpu", dtype=torch.float32)
            self.assertIsInstance(reloaded.model, muse_glimmer.MuseGlimmerForCausalLM)
            self.assertEqual(reloaded.eos_token_ids, (91,))
            with torch.no_grad():
                torch.testing.assert_close(reloaded.model(prompt), expected_logits, rtol=0.0, atol=1e-6)

    def test_lora_and_compile_compatibility(self) -> None:
        model = _build_tiny_model(seed=53, num_hidden_layers=4, sliding_window=4)
        prompt = torch.tensor([[1, 5, 9, 13, 17, 21]], dtype=torch.long)

        # torch.compile(fullgraph=True) on prefill and single-token static-cache decode.
        comp_fn = cast(Callable[..., Any], getattr(torch, "compile"))
        compiled = comp_fn(model, fullgraph=True)
        with torch.no_grad():
            eager_all = model(prompt)
            c_cache = model.allocate_cache(batch_size=1, max_cache_len=12)
            c_pre = compiled(prompt[:, :4], cache=c_cache, cache_position=torch.arange(4, dtype=torch.long))
            c_dec = compiled(prompt[:, 4:5], cache=c_cache, cache_position=torch.tensor([4], dtype=torch.long))
            torch.testing.assert_close(c_pre, eager_all[:, :4], rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(c_dec, eager_all[:, 4:5], rtol=1e-4, atol=1e-4)

        # LoRA attach, forward/backward, and merge.
        attached = lora.attach_lora(model, rank=2, alpha=4.0)
        self.assertEqual(attached, 4 * model.config.num_hidden_layers)
        logits = model(prompt)
        loss = logits.pow(2).mean()
        _backward(loss)
        lora_grads = [p.grad for n, p in model.named_parameters() if "lora_" in n]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in lora_grads))
        with torch.no_grad():
            before_merge = model(prompt)
        merged = lora.merge_lora(model)
        self.assertEqual(merged, attached)
        with torch.no_grad():
            after_merge = model(prompt)
        torch.testing.assert_close(after_merge, before_merge, rtol=1e-5, atol=1e-5)

    def test_hf_transformers_numerical_parity(self) -> None:
        try:
            hf_mod = importlib.import_module("transformers.models.muse_glimmer")
        except ImportError as exc:
            raise unittest.SkipTest(f"transformers MuseGlimmer not available: {exc}") from exc

        hf_cfg_cls = getattr(hf_mod, "MuseGlimmerConfig", None)
        hf_text_cfg_cls = getattr(hf_mod, "MuseGlimmerTextConfig", None)
        hf_vision_cfg_cls = getattr(hf_mod, "MuseGlimmerVisionConfig", None)
        hf_model_cls = getattr(hf_mod, "MuseGlimmerForConditionalGeneration", None)
        if any(x is None for x in (hf_cfg_cls, hf_text_cfg_cls, hf_vision_cfg_cls, hf_model_cls)):
            raise unittest.SkipTest("transformers MuseGlimmer classes not available in installed version")

        text_cfg = cast(Any, hf_text_cfg_cls)(
            vocab_size=96,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=4,
            num_attention_heads=16,
            num_key_value_heads=1,
            head_dim=4,
            rms_norm_eps=1e-5,
            post_norm_eps=1e-8,
            qk_scale_factor=3.87,
            output_multiplier=0.25,
            final_logit_softcapping=20.0,
            sliding_window=4,
            rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
            bos_token_id=90,
            eos_token_id=91,
            tie_word_embeddings=False,
        )
        vision_cfg = cast(Any, hf_vision_cfg_cls)(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            patch_size=2,
            pos_emb_height=4,
            pos_emb_width=4,
            merge_size=2,
        )
        hf_cfg = cast(Any, hf_cfg_cls)(
            text_config=text_cfg,
            vision_config=vision_cfg,
            projector_hidden_size=16,
            out_hidden_size=48,
        )
        hf_model = cast(nn.Module, cast(Any, hf_model_cls)(hf_cfg)).to(torch.float32).eval()
        _init_weights(hf_model, seed=71)

        with tempfile.TemporaryDirectory() as tmp:
            cast(Any, hf_model).save_pretrained(tmp, safe_serialization=True)
            loaded = hf_loader.load_pretrained(tmp, device="cpu", dtype=torch.float32)

        ours = cast(muse_glimmer.MuseGlimmerForCausalLM, loaded.model).eval()

        # Unpadded parity across length > sliding_window (exercising both sliding and full layers + NoPE/RoPE).
        input_ids = torch.tensor([[3, 11, 19, 27, 35, 43, 51, 59]], dtype=torch.long)
        with torch.no_grad():
            hf_out = cast(Any, hf_model)(input_ids=input_ids, use_cache=False).logits
            our_out = ours(input_ids)
        torch.testing.assert_close(our_out, hf_out, rtol=1e-4, atol=1e-4)

        # Left-padded batched parity.
        pad_ids = torch.tensor([[0, 0, 5, 13, 21, 29, 37, 45], [2, 8, 14, 20, 26, 32, 38, 44]], dtype=torch.long)
        pad_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
        with torch.no_grad():
            hf_pad_out = cast(Any, hf_model)(input_ids=pad_ids, attention_mask=pad_mask, use_cache=False).logits
            our_pad_out = ours(pad_ids, attention_mask=pad_mask)
        torch.testing.assert_close(our_pad_out[0, 2:], hf_pad_out[0, 2:], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(our_pad_out[1], hf_pad_out[1], rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
