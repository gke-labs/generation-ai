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

"""Tests for opt-in paged KV cache export (--paged-kv) of uniform GQA Hugging Face models."""

import json
import os
import subprocess
import sys
import tempfile
from typing import Any, cast
import unittest

import torch
import transformers
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from . import engine as engine_mod
from . import export as export_mod
from . import export_paged, lower, paged_kv
from .engine import SamplingParams


def _write_checkpoint(out_dir: str, cfg: Any, *, seed: int = 7) -> str:
    """Writes a deterministic tiny Hugging Face CausalLM checkpoint to out_dir."""
    manual_seed: Any = getattr(torch, "manual_seed")
    manual_seed(seed)
    model: Any = getattr(transformers.AutoModelForCausalLM, "from_config")(cfg)
    os.makedirs(out_dir, exist_ok=True)
    getattr(model, "save_pretrained")(out_dir, safe_serialization=True)
    with open(os.path.join(out_dir, "generation_config.json"), "w") as f:
        json.dump({"do_sample": False}, f)
    return out_dir


def _hf_greedy(model_dir: str, prompt: list[int], max_new_tokens: int) -> list[int]:
    """Runs greedy decoding with Hugging Face transformers for reference parity."""
    model: Any = getattr(transformers.AutoModelForCausalLM, "from_pretrained")(model_dir, dtype="auto").eval()
    generated = list(prompt)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            ids = torch.tensor([generated], dtype=torch.long)
            out: Any = model(input_ids=ids, use_cache=False)
            next_id = int(cast(torch.Tensor, out.logits)[0, -1].argmax(-1).item())
            generated.append(next_id)
    return generated[len(prompt) :]


def _engine_greedy(
    eng: Any,
    session_id: str,
    prompt: list[int],
    max_new_tokens: int,
) -> list[int]:
    """Runs greedy prefill and decode through Engine for a single turn."""
    tokens: list[int] = []
    gen: Any = getattr(eng, "generate")(
        session_id, prompt, max_new_tokens, SamplingParams(do_sample=False)
    )
    for chunk in cast(list[dict[str, Any]], list(gen)):
        tokens.extend(cast(list[int], chunk.get("token_ids", [])))
    return tokens


def _count_op_calls(pt2_path: str, op_name: str) -> int:
    ep = torch.export.load(pt2_path)
    return sum(1 for _, rec, _, _ in lower.call_sites(ep.module()) if rec.op == op_name)


class ExportPagedTest(unittest.TestCase):
    """Behavior tests for supports_paged_kv, --paged-kv export, and Engine parity."""

    def test_supports_paged_kv_accepts_uniform_and_rejects_heterogeneous_configs(self) -> None:
        llama_cfg = transformers.LlamaConfig(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        qwen2_cfg = transformers.Qwen2Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        qwen3_cfg = transformers.Qwen3Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=256,
        )
        mistral_full = transformers.MistralConfig(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            sliding_window=None,
        )

        self.assertTrue(export_paged.supports_paged_kv(llama_cfg))
        self.assertTrue(export_mod.supports_paged_kv(llama_cfg))
        self.assertTrue(export_paged.supports_paged_kv(qwen2_cfg))
        self.assertTrue(export_paged.supports_paged_kv(qwen3_cfg))
        self.assertTrue(export_paged.supports_paged_kv(mistral_full))

        qwen2_sw = transformers.Qwen2Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            use_sliding_window=True,
            max_window_layers=1,
            sliding_window=64,
        )
        mistral_sw = transformers.MistralConfig(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            sliding_window=64,
        )
        llama_shared_kv = transformers.LlamaConfig(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        setattr(llama_shared_kv, "num_kv_shared_layers", 1)

        self.assertFalse(export_paged.supports_paged_kv(qwen2_sw))
        self.assertFalse(export_paged.supports_paged_kv(mistral_sw))
        self.assertFalse(export_paged.supports_paged_kv(llama_shared_kv))
        self.assertFalse(export_paged.supports_paged_kv(transformers.Gemma2Config()))
        self.assertFalse(export_paged.supports_paged_kv(transformers.Gemma3Config()))
        if hasattr(transformers, "Gemma4Config"):
            self.assertFalse(export_paged.supports_paged_kv(getattr(transformers, "Gemma4Config")()))

    def test_ineligible_checkpoint_raises_value_error(self) -> None:
        qwen2_sw = transformers.Qwen2Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            use_sliding_window=True,
            max_window_layers=1,
            sliding_window=64,
            dtype=torch.float32,
        )
        export_fn: Any = export_mod.export_artifact
        with tempfile.TemporaryDirectory() as td:
            model_dir = _write_checkpoint(os.path.join(td, "sw_model"), qwen2_sw)
            with self.assertRaisesRegex(ValueError, "sliding-window"):
                export_fn(model_dir, os.path.join(td, "sw_art"), paged_kv=True)

    def test_export_and_engine_parity_for_llama_and_qwen2(self) -> None:
        cases: list[tuple[str, Any]] = [
            (
                "llama",
                transformers.LlamaConfig(
                    vocab_size=128,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=256,
                    dtype=torch.float32,
                ),
            ),
            (
                "qwen2",
                transformers.Qwen2Config(
                    vocab_size=128,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=16384,
                    dtype=torch.bfloat16,
                ),
            ),
        ]
        export_fn: Any = export_mod.export_artifact
        assert_no_dups: Any = getattr(export_mod, "assert_no_duplicate_constants")

        for name, cfg in cases:
            with self.subTest(model=name), tempfile.TemporaryDirectory() as td:
                model_dir = _write_checkpoint(os.path.join(td, name), cfg, seed=13)
                art_dir = os.path.join(td, f"{name}_paged_art")
                _, binding = export_fn(model_dir, art_dir, max_cache_len=64, paged_kv=True)

                # Scoped registration must not leak vxpu_paged after export returns.
                self.assertNotIn(export_paged.ATTN_IMPL_NAME, ALL_ATTENTION_FUNCTIONS)

                max_pos = int(cfg.max_position_embeddings)
                dtype_name = str(cfg.dtype).removeprefix("torch.")
                self.assertEqual(binding["state"], [])
                self.assertEqual(binding["max_cache_len"], max_pos)
                self.assertEqual(binding["max_position_embeddings"], max_pos)
                self.assertEqual(
                    binding["paged_kv"],
                    {
                        "page_size": paged_kv.DEFAULT_PAGE_SIZE,
                        "num_layers": 2,
                        "num_kv_heads": 2,
                        "head_dim": 8,
                        "dtype": dtype_name,
                        "max_blocks": (max_pos + paged_kv.DEFAULT_PAGE_SIZE - 1) // paged_kv.DEFAULT_PAGE_SIZE,
                    },
                )

                for pt2_name in ("prefill.pt2", "decode.pt2"):
                    pt2_path = os.path.join(art_dir, pt2_name)
                    self.assertTrue(os.path.exists(pt2_path))
                    self.assertEqual(_count_op_calls(pt2_path, "vxpu::paged_kv_write"), 2)
                    self.assertEqual(_count_op_calls(pt2_path, "vxpu::paged_gqa_attention"), 2)
                    assert_no_dups(pt2_path)

                # Verify single-turn (crossing the 16-token page boundary) and multi-turn suffix prefill parity.
                eng: Any = engine_mod.Engine(art_dir, device="cpu")
                pool: paged_kv.KVPagePool = eng._kv_pool
                self.assertIsNotNone(pool)
                initial_free = pool.free_pages

                sid = cast(str, eng.new_session())
                turn1_prompt = [3, 11, 27, 42, 5, 19, 63, 7, 29, 81, 14, 52, 9, 33, 71, 22, 48, 61]
                turn1_got = _engine_greedy(eng, sid, turn1_prompt, 5)
                turn1_want = _hf_greedy(model_dir, turn1_prompt, 5)
                self.assertEqual(turn1_got, turn1_want)
                self.assertLess(pool.free_pages, initial_free)

                # Turn 2 extends turn 1 with new suffix tokens and reuses the cached prefix pages.
                turn2_prompt = turn1_prompt + turn1_got + [17, 38, 95, 4]
                turn2_got = _engine_greedy(eng, sid, turn2_prompt, 4)
                turn2_want = _hf_greedy(model_dir, turn2_prompt, 4)
                self.assertEqual(turn2_got, turn2_want)

                eng.close_session(sid)
                self.assertEqual(pool.free_pages, initial_free)
                eng.close()

    def test_cli_paged_kv_flag_and_default_static_export_unchanged(self) -> None:
        cfg = transformers.LlamaConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            dtype=torch.float32,
        )
        export_fn: Any = export_mod.export_artifact
        with tempfile.TemporaryDirectory() as td:
            model_dir = _write_checkpoint(os.path.join(td, "llama"), cfg, seed=19)
            static_dir = os.path.join(td, "static_art")
            _, static_binding = export_fn(model_dir, static_dir, max_cache_len=64)
            self.assertNotIn("paged_kv", static_binding)
            self.assertEqual(static_binding["max_cache_len"], 64)
            self.assertGreater(len(static_binding["state"]), 0)

            paged_dir = os.path.join(td, "paged_art")
            proc = subprocess.run(
                [sys.executable, "-m", "vxpu.export", model_dir, "-o", paged_dir, "--paged-kv"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            with open(os.path.join(paged_dir, "binding.json")) as f:
                disk_binding = cast(dict[str, Any], json.load(f))
            self.assertIn("paged_kv", disk_binding)
            self.assertEqual(disk_binding["max_cache_len"], 256)
            self.assertEqual(disk_binding["state"], [])


if __name__ == "__main__":
    unittest.main()
