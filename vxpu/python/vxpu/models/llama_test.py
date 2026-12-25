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

"""Unit tests for the pure-PyTorch Llama 3 and Mistral causal language model."""

from __future__ import annotations

import ast
from collections.abc import Callable
import inspect
import os
import tempfile
from typing import Any, cast
import unittest

import torch
import torch.nn.functional as F

from vxpu.models import generate, hf_loader, llama, lora


def _manual_seed(seed: int) -> None:
    cast(Callable[[int], object], getattr(torch, "manual_seed"))(seed)


def _backward(loss: torch.Tensor) -> None:
    cast(Callable[[], object], getattr(loss, "backward"))()


def _init_random_model(config: llama.LlamaConfig, seed: int = 7) -> llama.LlamaForCausalLM:
    _manual_seed(seed)
    model = llama.LlamaForCausalLM(config).to(dtype=config.dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".weight") and param.ndim == 2:
                param.normal_(0.0, 0.05)
            elif name.endswith(".weight") and param.ndim == 1:
                param.fill_(1.0).add_(torch.randn_like(param) * 0.05)
            else:
                param.normal_(0.0, 0.05)
    model.eval()
    return model


def _eager_greedy(
    model: llama.LlamaForCausalLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    cur = prompt_ids.clone()
    cur_mask = attention_mask.clone() if attention_mask is not None else None
    generated: list[torch.Tensor] = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(cur, attention_mask=cur_mask)
            next_tok = logits[:, -1, :].float().argmax(dim=-1, keepdim=True)
            generated.append(next_tok)
            cur = torch.cat((cur, next_tok), dim=1)
            if cur_mask is not None:
                cur_mask = torch.cat((cur_mask, torch.ones_like(next_tok, dtype=cur_mask.dtype)), dim=1)
    return torch.cat(generated, dim=1)


def _tiny_llama3_config(*, tie_word_embeddings: bool = True) -> llama.LlamaConfig:
    return llama.LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        rope_type="llama3",
        rope_factor=8.0,
        rope_low_freq_factor=1.0,
        rope_high_freq_factor=4.0,
        rope_original_max_position_embeddings=8192,
        tie_word_embeddings=tie_word_embeddings,
        dtype=torch.float32,
    )


def _tiny_mistral_config(*, sliding_window: int | None = 4) -> llama.LlamaConfig:
    return llama.LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=24,
        rms_norm_eps=1e-5,
        rope_theta=1000000.0,
        sliding_window=sliding_window,
        tie_word_embeddings=False,
        dtype=torch.float32,
    )


class LlamaTest(unittest.TestCase):
    def tearDown(self) -> None:
        torch.compiler.reset()

    def test_no_vxpu_imports(self) -> None:
        sibling_modules = {"hf_loader", "layers"}
        tree = ast.parse(inspect.getsource(llama))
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

    def _assert_cached_decode_and_while_loop_parity(self, model: llama.LlamaForCausalLM) -> None:
        full_seq = torch.tensor([[7, 42, 13, 2, 19, 88, 5, 101, 23, 64]], dtype=torch.long)
        prefill_len = 6
        max_len = 16

        with torch.no_grad():
            full_logits = model(full_seq)

        cache = model.allocate_cache(batch_size=1, max_cache_len=max_len)
        with torch.no_grad():
            pre_logits = model(full_seq[:, :prefill_len], cache=cache, cache_position=torch.arange(prefill_len))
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
            reset_logits = model(full_seq[:, :prefill_len], cache=cache, cache_position=torch.arange(prefill_len))
            self.assertEqual((pre_logits - reset_logits).abs().max().item(), 0.0)

        # Batched left-padded prefill + decode parity against unpadded sequences.
        pad_seq_a = torch.tensor([[0, 0, 7, 42, 13, 2]], dtype=torch.long)
        unpad_seq_a = torch.tensor([[7, 42, 13, 2, 19, 88]], dtype=torch.long)
        batch_prompt = torch.cat((pad_seq_a, full_seq[:, :prefill_len]), dim=0)
        batch_next_0 = torch.tensor([[19], [full_seq[0, prefill_len].item()]], dtype=torch.long)
        batch_next_1 = torch.tensor([[88], [full_seq[0, prefill_len + 1].item()]], dtype=torch.long)
        pre_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
        dec0_mask = torch.cat((pre_mask, torch.ones((2, 1), dtype=torch.long)), dim=1)
        dec1_mask = torch.cat((dec0_mask, torch.ones((2, 1), dtype=torch.long)), dim=1)

        batch_cache = model.allocate_cache(batch_size=2, max_cache_len=max_len)
        with torch.no_grad():
            ref_a = model(unpad_seq_a)
            b_pre = model(
                batch_prompt, cache=batch_cache, cache_position=torch.arange(prefill_len), attention_mask=pre_mask
            )
            b_d0 = model(
                batch_next_0, cache=batch_cache, cache_position=torch.tensor([prefill_len]), attention_mask=dec0_mask
            )
            b_d1 = model(
                batch_next_1,
                cache=batch_cache,
                cache_position=torch.tensor([prefill_len + 1]),
                attention_mask=dec1_mask,
            )
        self.assertTrue(torch.isfinite(b_pre).all().item())
        self.assertLess((ref_a[0, :4] - b_pre[0, 2:]).abs().max().item(), 1e-5)
        self.assertLess((ref_a[0, 4:5] - b_d0[0]).abs().max().item(), 1e-5)
        self.assertLess((ref_a[0, 5:6] - b_d1[0]).abs().max().item(), 1e-5)
        self.assertLess((full_logits[0, prefill_len : prefill_len + 1] - b_d0[1]).abs().max().item(), 1e-5)
        self.assertLess((full_logits[0, prefill_len + 1 : prefill_len + 2] - b_d1[1]).abs().max().item(), 1e-5)

        # WhileLoopGenerator (eager and compiled) matches full-sequence eager greedy decode.
        prompt = full_seq[:, :prefill_len]
        max_new = 5
        expected_tokens = _eager_greedy(model, prompt, max_new)
        for compile_flag in (False, True):
            gen = generate.WhileLoopGenerator(
                model, max_new_tokens=max_new, batch_size=1, max_cache_len=max_len, compile=compile_flag
            )
            actual = gen.generate(prompt)
            self.assertTrue(torch.equal(actual, expected_tokens), f"WhileLoop mismatch (compile={compile_flag})")

        # Left-padded batched WhileLoopGenerator parity.
        expected_batch = _eager_greedy(model, batch_prompt, 4, attention_mask=pre_mask)
        batch_gen = generate.WhileLoopGenerator(
            model, max_new_tokens=4, batch_size=2, max_cache_len=max_len, compile=False
        )
        self.assertTrue(torch.equal(batch_gen.generate(batch_prompt, attention_mask=pre_mask), expected_batch))

    def test_llama3_prefill_decode_while_loop_and_lora(self) -> None:
        cfg = _tiny_llama3_config(tie_word_embeddings=True)
        model = _init_random_model(cfg, seed=7)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        self._assert_cached_decode_and_while_loop_parity(model)

        # Verify LoRA attach / disable / merge works cleanly on LlamaAttention projections.
        prompt = torch.tensor([[3, 19, 42, 7, 101, 55]], dtype=torch.long)
        with torch.no_grad():
            base_logits = model(prompt)
        wrapped = lora.attach_lora(model, rank=4, alpha=8.0, seed=13)
        self.assertEqual(wrapped, cfg.num_hidden_layers * 4)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name.endswith(".lora_b"):
                    param.normal_(0.0, 0.05)
            adapted_logits = model(prompt)
            with lora.disable_lora(model):
                disabled_logits = model(prompt)
        self.assertLess((base_logits - disabled_logits).abs().max().item(), 1e-6)
        self.assertGreater((base_logits - adapted_logits).abs().max().item(), 1e-4)
        merged = lora.merge_lora(model)
        self.assertEqual(merged, wrapped)
        with torch.no_grad():
            merged_logits = model(prompt)
        self.assertLess((adapted_logits - merged_logits).abs().max().item(), 1e-5)

    def test_mistral_sliding_window_prefill_decode_and_while_loop(self) -> None:
        cfg = _tiny_mistral_config(sliding_window=4)
        model = _init_random_model(cfg, seed=11)
        self._assert_cached_decode_and_while_loop_parity(model)

        # Verify sliding_window=4 truncates attention beyond 4 tokens on a 1-layer model.
        single_cfg = llama.LlamaConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=24,
            sliding_window=4,
            dtype=torch.float32,
        )
        single = _init_random_model(single_cfg, seed=19)
        seq_a = torch.tensor([[7, 42, 13, 2, 19, 88, 5, 101]], dtype=torch.long)
        seq_b = seq_a.clone()
        seq_b[0, 0] = 99
        with torch.no_grad():
            out_a = single(seq_a)
            out_b = single(seq_b)
        self.assertGreater((out_a[:, 3] - out_b[:, 3]).abs().max().item(), 1e-4)
        self.assertLess((out_a[:, 4:] - out_b[:, 4:]).abs().max().item(), 1e-6)

    def test_hf_loader_round_trip_and_config_validation(self) -> None:
        prompt = torch.tensor([[5, 11, 29, 4, 77, 18, 9, 44]], dtype=torch.long)
        llama_model = _init_random_model(_tiny_llama3_config(tie_word_embeddings=True), seed=21)
        mistral_model = _init_random_model(_tiny_mistral_config(sliding_window=4), seed=23)

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Llama 3 round-trip via save_pretrained without raw_config (uses asdict + _CONFIG_MODEL_TYPES).
            llama_dir = os.path.join(tmp, "llama3_roundtrip")
            hf_loader.save_pretrained(llama_model, llama_dir)
            loaded_llama = hf_loader.load_pretrained(llama_dir, device="cpu", dtype=torch.float32)
            self.assertEqual(loaded_llama.model_type, "llama")
            reloaded_llama = cast(llama.LlamaForCausalLM, loaded_llama.model)
            self.assertEqual(reloaded_llama.config, llama_model.config)
            self.assertIs(reloaded_llama.lm_head.weight, reloaded_llama.model.embed_tokens.weight)
            with torch.no_grad():
                self.assertEqual((llama_model(prompt) - reloaded_llama(prompt)).abs().max().item(), 0.0)

            # 2. Mistral round-trip preserving model_type="mistral", sliding_window, and custom head_dim.
            mistral_dir = os.path.join(tmp, "mistral_roundtrip")
            mistral_raw = {
                "model_type": "mistral",
                "vocab_size": 128,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 24,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000000.0,
                "sliding_window": 4,
                "tie_word_embeddings": False,
                "eos_token_id": 2,
                "dtype": "float32",
            }
            hf_loader.save_pretrained(mistral_model, mistral_dir, raw_config=mistral_raw)
            loaded_mistral = hf_loader.load_pretrained(mistral_dir, device="cpu", dtype=torch.float32)
            self.assertEqual(loaded_mistral.model_type, "mistral")
            self.assertEqual(loaded_mistral.eos_token_ids, (2,))
            reloaded_mistral = cast(llama.LlamaForCausalLM, loaded_mistral.model)
            self.assertEqual(reloaded_mistral.config, mistral_model.config)
            with torch.no_grad():
                self.assertEqual((mistral_model(prompt) - reloaded_mistral(prompt)).abs().max().item(), 0.0)

        # Legacy v4 rope_scaling dict and ignored rotary_emb.inv_freq checkpoint key.
        v4_cfg = llama.LlamaConfig.from_dict({
            "model_type": "llama",
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
            "tie_word_embeddings": True,
            "torch_dtype": "float32",
        })
        self.assertEqual(v4_cfg.rope_type, "llama3")
        self.assertEqual(v4_cfg.rope_factor, 8.0)
        tensors = {k: v.detach().clone() for k, v in llama_model.state_dict().items() if k != "lm_head.weight"}
        tensors["model.layers.0.self_attn.rotary_emb.inv_freq"] = torch.zeros(8)
        loaded_legacy = llama.load_llama_from_hf(tensors, v4_cfg, device="cpu", dtype=torch.float32)
        with torch.no_grad():
            self.assertEqual((llama_model(prompt) - loaded_legacy(prompt)).abs().max().item(), 0.0)

        # Config and loader validation errors.
        with self.assertRaisesRegex(ValueError, "does not support model_type"):
            llama.LlamaConfig.from_dict({"model_type": "qwen2"})
        with self.assertRaisesRegex(ValueError, "does not support hidden_act"):
            llama.LlamaConfig.from_dict({"model_type": "llama", "hidden_act": "gelu"})
        with self.assertRaisesRegex(ValueError, "does not support mlp_bias"):
            llama.LlamaConfig.from_dict({"model_type": "llama", "mlp_bias": True})
        with self.assertRaisesRegex(ValueError, "does not support rope_type"):
            llama.LlamaConfig.from_dict({"model_type": "llama", "rope_scaling": {"type": "yarn", "factor": 4.0}})
        with self.assertRaisesRegex(ValueError, "does not support partial_rotary_factor"):
            llama.LlamaConfig.from_dict({"model_type": "llama", "rope_parameters": {"partial_rotary_factor": 0.5}})
        with self.assertRaisesRegex(ValueError, "sliding_window must be positive"):
            llama.LlamaConfig.from_dict({"model_type": "mistral", "sliding_window": 0})
        with self.assertRaisesRegex(ValueError, "config is required"):
            llama.load_llama_from_hf(tensors)

    def test_numerical_parity_against_hf_transformers(self) -> None:
        from transformers import LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM

        prompt = torch.tensor([[3, 19, 42, 7, 101, 55, 12, 88, 25, 61]], dtype=torch.long)

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Llama 3 with llama3 RoPE scaling and tied word embeddings.
            _manual_seed(31)
            hf_llama3_cfg: Any = LlamaConfig(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=16384,
                rms_norm_eps=1e-5,
                tie_word_embeddings=True,
                rope_parameters={
                    "rope_type": "llama3",
                    "rope_theta": 500000.0,
                    "factor": 8.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 8192,
                },
            )
            hf_llama3: Any = LlamaForCausalLM(hf_llama3_cfg).eval()
            llama3_dir = os.path.join(tmp, "hf_llama3")
            hf_llama3.save_pretrained(llama3_dir)

            our_llama3_f32 = cast(
                llama.LlamaForCausalLM, hf_loader.load_pretrained(llama3_dir, device="cpu", dtype=torch.float32).model
            )
            our_llama3_bf16 = llama.load_llama_from_hf(llama3_dir, device="cpu", dtype=torch.bfloat16)
            self.assertIs(our_llama3_f32.lm_head.weight, our_llama3_f32.model.embed_tokens.weight)
            with torch.no_grad():
                hf_logits = cast(torch.Tensor, hf_llama3(input_ids=prompt, use_cache=False).logits)
                our_logits = our_llama3_f32(prompt)
                our_bf16_logits = our_llama3_bf16(prompt)
            self.assertLess((hf_logits - our_logits).abs().max().item(), 1e-4)
            self.assertLess((hf_logits - our_bf16_logits.float()).abs().max().item(), 5e-2)

            # 2. Llama with untied embeddings and non-zero attention biases.
            _manual_seed(37)
            hf_bias_cfg: Any = LlamaConfig(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                rms_norm_eps=1e-6,
                attention_bias=True,
                tie_word_embeddings=False,
                rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
            )
            hf_bias: Any = LlamaForCausalLM(hf_bias_cfg)
            with torch.no_grad():
                for name, param in hf_bias.named_parameters():
                    if name.endswith(".bias"):
                        param.copy_(torch.randn_like(param) * 0.05)
            hf_bias.eval()
            bias_dir = os.path.join(tmp, "hf_llama_bias")
            hf_bias.save_pretrained(bias_dir)

            our_bias = llama.load_llama_from_hf(bias_dir, device="cpu", dtype=torch.float32)
            with torch.no_grad():
                hf_bias_logits = cast(torch.Tensor, hf_bias(input_ids=prompt, use_cache=False).logits)
                our_bias_logits = our_bias(prompt)
            self.assertLess((hf_bias_logits - our_bias_logits).abs().max().item(), 1e-4)

            # 3. Mistral with sliding_window=4 (< seq_len=10) and custom head_dim=24.
            _manual_seed(41)
            hf_mistral_cfg: Any = MistralConfig(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=24,
                rms_norm_eps=1e-5,
                sliding_window=4,
                rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
            )
            hf_mistral: Any = MistralForCausalLM(hf_mistral_cfg).eval()
            mistral_dir = os.path.join(tmp, "hf_mistral")
            hf_mistral.save_pretrained(mistral_dir)

            loaded_mistral = hf_loader.load_pretrained(mistral_dir, device="cpu", dtype=torch.float32)
            self.assertEqual(loaded_mistral.model_type, "mistral")
            our_mistral_f32 = cast(llama.LlamaForCausalLM, loaded_mistral.model)
            our_mistral_bf16 = llama.load_llama_from_hf(mistral_dir, device="cpu", dtype=torch.bfloat16)
            with torch.no_grad():
                hf_m_logits = cast(torch.Tensor, hf_mistral(input_ids=prompt, use_cache=False).logits)
                our_m_logits = our_mistral_f32(prompt)
                our_m_bf16 = our_mistral_bf16(prompt)
            self.assertLess((hf_m_logits - our_m_logits).abs().max().item(), 1e-4)
            self.assertLess((hf_m_logits - our_m_bf16.float()).abs().max().item(), 5e-2)

    def test_torch_compile_fullgraph_training(self) -> None:
        cfg = _tiny_llama3_config(tie_word_embeddings=True)
        eager = _init_random_model(cfg, seed=51).train()
        compiled_src = _init_random_model(cfg, seed=51).train()
        prompt = torch.tensor([[5, 11, 29, 4, 77, 18]], dtype=torch.long)
        targets = torch.tensor([[11, 29, 4, 77, 18, 9]], dtype=torch.long)

        eager.zero_grad(set_to_none=True)
        eager_logits = eager(prompt)
        eager_loss = F.cross_entropy(eager_logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
        _backward(eager_loss)

        def loss_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            logits = compiled_src(x)
            return F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))

        compiled_loss_fn: Any = torch.compile(loss_fn, fullgraph=True)
        compiled_src.zero_grad(set_to_none=True)
        comp_loss = cast(torch.Tensor, compiled_loss_fn(prompt, targets))
        _backward(comp_loss)

        self.assertTrue(torch.isfinite(comp_loss).item())
        self.assertLess((eager_loss - comp_loss).abs().item(), 1e-4)
        for (name, p_e), (_, p_c) in zip(eager.named_parameters(), compiled_src.named_parameters(), strict=True):
            assert p_e.grad is not None and p_c.grad is not None, f"Missing grad for {name}"
            self.assertLess((p_e.grad - p_c.grad).abs().max().item(), 1e-3, f"Grad mismatch for {name}")


if __name__ == "__main__":
    unittest.main()
