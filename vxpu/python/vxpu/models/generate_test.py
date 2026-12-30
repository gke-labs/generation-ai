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

"""Unit tests for the shared WhileLoop generation helper."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import ast
import inspect
import sys
import types
from typing import Any, cast
import unittest
from unittest import mock
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from vxpu.models import generate, qwen2_5, qwen4


def _manual_seed(seed: int) -> None:
    cast(Callable[[int], object], getattr(torch, "manual_seed"))(seed)


def _rows(tokens: torch.Tensor) -> list[list[int]]:
    fn = cast(Callable[[], list[list[int]]], getattr(tokens, "tolist"))
    return fn()


def _tiny_qwen25(seed: int = 7) -> qwen2_5.Qwen2_5ForCausalLM:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cfg = qwen2_5.Qwen2_5Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
        dtype=torch.float32,
    )
    model = qwen2_5.Qwen2_5ForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.2)
            elif "norm" in name:
                param.fill_(1.0)
            else:
                param.zero_()
    return model


def _tiny_qwen4(seed: int = 11) -> qwen4.Qwen4ForCausalLM:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cfg = qwen4.Qwen4Config(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        layer_types=("linear_attention", "full_attention"),
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=4,
        indexer_compress_ratio=2,
        ple_layer_ids=(1,),
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=256,
        make_ngram_vocab_size_divisible_by=16,
        hc_count=2,
        hc_lowrank=8,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        eos_token_id=2,
        pad_token_id=0,
        dtype=torch.float32,
    )
    model = qwen4.Qwen4ForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "A_log" in name:
                param.fill_(-1.0)
            elif param.ndim >= 2:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.05)
            else:
                param.zero_()
    return model


def _step_by_step_greedy(
    model: generate.CausalLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    max_cache_len: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    bsz, prompt_len = prompt_ids.shape
    cache = model.allocate_cache(bsz, max_cache_len)
    decode_mask: torch.Tensor | None = (
        torch.cat((attention_mask.bool(), torch.ones((bsz, max_new_tokens), dtype=torch.bool)), dim=1)
        if attention_mask is not None
        else None
    )
    with torch.no_grad():
        logits = model(
            prompt_ids,
            cache=cache,
            cache_position=torch.arange(prompt_len, dtype=torch.long),
            attention_mask=attention_mask,
        )
        tok = logits[:, -1, :].float().argmax(dim=-1)
        rows = [tok]
        for step in range(1, max_new_tokens):
            pos = torch.tensor([prompt_len - 1 + step], dtype=torch.long)
            step_logits = model(tok.unsqueeze(1), cache=cache, cache_position=pos, attention_mask=decode_mask)
            tok = step_logits[:, -1, :].float().argmax(dim=-1)
            rows.append(tok)
    return torch.stack(rows, dim=1)


class _ScriptedCache:
    """Minimal static cache tracking decode iterations with an in-place tensor counter."""

    def __init__(self, max_cache_len: int) -> None:
        self.max_cache_len = max_cache_len
        self.decode_steps = torch.zeros((), dtype=torch.long)

    def reset(self) -> None:
        self.decode_steps.zero_()


class _ScriptedLM(nn.Module):
    """Emits a scripted next-token sequence per batch row using pure tensor ops."""

    table: torch.Tensor

    def __init__(self, vocab_size: int, prompt_len: int, sequences: Sequence[Sequence[int]]) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.prompt_len = prompt_len
        self.register_buffer("table", torch.tensor(sequences, dtype=torch.long), persistent=False)
        self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)

    def allocate_cache(
        self,
        batch_size: int,
        max_cache_len: int,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> _ScriptedCache:
        del batch_size, device, dtype
        return _ScriptedCache(max_cache_len)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Any = None,
        cache_position: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert cache_position is not None
        assert attention_mask is None
        bsz, seq_len = input_ids.shape
        if seq_len == 1 and isinstance(cache, _ScriptedCache):
            cache.decode_steps.add_(1)
        step_idx = (cache_position[-1:] - (self.prompt_len - 1)).clamp(min=0, max=self.table.shape[1] - 1)
        targets = self.table.index_select(1, step_idx).squeeze(1)
        last_logits = F.one_hot(targets, self.vocab_size).to(torch.float32) * 20.0 - 10.0
        if seq_len == 1:
            return last_logits.unsqueeze(1)
        pad_logits = torch.zeros((bsz, seq_len - 1, self.vocab_size), dtype=torch.float32, device=input_ids.device)
        return torch.cat((pad_logits, last_logits.unsqueeze(1)), dim=1)


class GenerateTest(unittest.TestCase):
    def tearDown(self) -> None:
        torch.compiler.reset()

    def test_no_vxpu_imports(self) -> None:
        tree = ast.parse(inspect.getsource(generate))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith(("vxpu", "torch_vxpu")), f"Unexpected import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertEqual(node.level, 0, f"Unexpected relative import: {mod}")
                self.assertFalse(mod.startswith(("vxpu", "torch_vxpu")), f"Unexpected import: {mod}")

    def test_greedy_exact_parity_unpadded_and_left_padded(self) -> None:
        model = _tiny_qwen25(seed=3)
        max_new = 8
        max_cache = 24

        # Unpadded batch: omit attention_mask completely.
        unpadded = torch.tensor([[3, 12, 25, 7], [5, 18, 9, 41]], dtype=torch.long)
        ref_unpadded = _step_by_step_greedy(model, unpadded, max_new, max_cache_len=max_cache)
        gen = generate.WhileLoopGenerator(
            model, max_new_tokens=max_new, eos_token_ids=(), batch_size=2, max_cache_len=max_cache, compile=False
        )
        got_unpadded = gen.generate(unpadded, do_sample=False)
        self.assertTrue(torch.equal(got_unpadded, ref_unpadded))

        # Left-padded batch: row 0 has 2 leading pad tokens, row 1 is unpadded.
        padded = torch.tensor([[0, 0, 12, 25, 7], [5, 18, 9, 41, 2]], dtype=torch.long)
        mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
        ref_padded = _step_by_step_greedy(model, padded, max_new, max_cache_len=max_cache, attention_mask=mask)
        got_padded = gen.generate(padded, attention_mask=mask, do_sample=False)
        self.assertTrue(torch.equal(got_padded, ref_padded))

        # Row 0 of left-padded output must match decoding [12, 25, 7] standalone without padding.
        solo_gen = generate.WhileLoopGenerator(
            model, max_new_tokens=max_new, eos_token_ids=(), batch_size=1, max_cache_len=max_cache, compile=False
        )
        solo_out = solo_gen.generate(torch.tensor([[12, 25, 7]], dtype=torch.long), do_sample=False)
        self.assertTrue(torch.equal(got_padded[0:1], solo_out))

    def test_temperature_sampling_and_zero_temp_fallback(self) -> None:
        model = _tiny_qwen25(seed=5)
        prompt = torch.tensor([[4, 9, 15, 22]] * 8, dtype=torch.long)
        gen = generate.WhileLoopGenerator(
            model, max_new_tokens=6, eos_token_ids=(), batch_size=8, max_cache_len=16, compile=False
        )
        greedy = gen.generate(prompt, do_sample=False)

        # Temperature 0 with do_sample=True must fall back cleanly to greedy with no NaNs.
        zero_temp = gen.generate(prompt, do_sample=True, temperature=0.0)
        self.assertTrue(torch.equal(zero_temp, greedy))

        # High-temperature sampling across 8 identical rows must produce diverse valid tokens.
        _manual_seed(123)
        sampled = gen.generate(prompt, do_sample=True, temperature=1.5)
        self.assertEqual(tuple(sampled.shape), (8, 6))
        self.assertTrue(bool(((sampled >= 0) & (sampled < model.config.vocab_size)).all().item()))
        unique_rows = {tuple(row) for row in _rows(sampled)}
        self.assertGreater(len(unique_rows), 1)

    def test_multi_eos_early_stopping_padding_and_trim(self) -> None:
        # Row 0 hits secondary EOS 3 at index 1; row 1 hits primary EOS 2 at index 3.
        # Loop must exit after decode step 3 without running step 4 or 5.
        lm = _ScriptedLM(vocab_size=32, prompt_len=3, sequences=[[10, 3, 19, 20, 21, 22], [11, 12, 13, 2, 24, 25]])
        prompt = torch.tensor([[1, 4, 5], [1, 6, 7]], dtype=torch.long)
        cache = lm.allocate_cache(2, 16)
        gen = generate.WhileLoopGenerator(
            lm, max_new_tokens=6, eos_token_ids=(2, 3), cache=cache, compile=False
        )
        out = gen.generate(prompt, do_sample=False)
        self.assertEqual(int(cache.decode_steps.item()), 3)
        rows = _rows(out)
        self.assertEqual(rows, [[10, 3, 2, 2, 2, 2], [11, 12, 13, 2, 2, 2]])
        self.assertEqual(gen.trim(rows), [[10, 3], [11, 12, 13, 2]])
        self.assertEqual(gen.trim(rows, include_eos=False), [[10], [11, 12, 13]])
        self.assertEqual(generate.trim_eos([[7, 8, 9], [3, 2, 2]], (2, 3)), [[7, 8, 9], [3]])
        self.assertEqual(generate.trim_eos([[7, 8, 9], [3, 2, 2]], (2, 3), include_eos=False), [[7, 8, 9], []])
        self.assertEqual(generate.trim_eos([[7, 2, 9]], ()), [[7, 2, 9]])

        # All rows hitting EOS on prefill must execute zero decode steps.
        lm_zero = _ScriptedLM(vocab_size=32, prompt_len=3, sequences=[[3, 9, 9], [2, 8, 8]])
        cache_zero = lm_zero.allocate_cache(2, 16)
        gen_zero = generate.WhileLoopGenerator(
            lm_zero, max_new_tokens=4, eos_token_ids=(2, 3), cache=cache_zero, compile=False
        )
        out_zero = gen_zero.generate(prompt, do_sample=False)
        self.assertEqual(int(cache_zero.decode_steps.item()), 0)
        self.assertEqual(_rows(out_zero), [[3, 2, 2, 2], [2, 2, 2, 2]])

    def test_compiled_qwen25_parity_unpadded_and_left_padded(self) -> None:
        model = _tiny_qwen25(seed=13)
        prompt = torch.tensor([[3, 7, 11, 19], [5, 13, 17, 23]], dtype=torch.long)
        ref = _step_by_step_greedy(model, prompt, max_new_tokens=6, max_cache_len=16)

        compiled_gen = generate.WhileLoopGenerator(
            model, max_new_tokens=6, eos_token_ids=(), batch_size=2, max_cache_len=16, compile=True
        )
        got1 = compiled_gen.generate(prompt, do_sample=False)
        _manual_seed(99)
        sampled = compiled_gen.generate(prompt, do_sample=True, temperature=0.8)
        got2 = compiled_gen.generate(prompt, do_sample=False)
        self.assertTrue(torch.equal(got1, ref))
        self.assertTrue(torch.equal(got2, ref))
        self.assertEqual(tuple(sampled.shape), (2, 6))

        padded = torch.tensor([[0, 7, 11, 19], [5, 13, 17, 23]], dtype=torch.long)
        pad_mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.long)
        ref_padded = _step_by_step_greedy(model, padded, max_new_tokens=6, max_cache_len=16, attention_mask=pad_mask)
        got_padded = compiled_gen.generate(padded, attention_mask=pad_mask, do_sample=False)
        self.assertTrue(torch.equal(got_padded, ref_padded))

    def test_no_recompile_and_unpadded_decode_mask(self) -> None:
        model = _tiny_qwen25(seed=13)
        prompt = torch.tensor([[3, 7, 11, 19], [5, 13, 17, 23]], dtype=torch.long)
        captured_graphs: list[torch.fx.GraphModule] = []

        def _capture_backend(gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Callable[..., Any]:
            del example_inputs
            captured_graphs.append(gm)
            return gm.forward

        decoder = generate.WhileLoopDecoder(model, model.allocate_cache(2, 16), max_new_tokens=5, eos_token_ids=(2,))
        traced = cast(
            Callable[..., torch.Tensor],
            torch.compile(decoder, backend=_capture_backend, fullgraph=True, dynamic=False),
        )
        s_false = torch.tensor(False, dtype=torch.bool)
        s_true = torch.tensor(True, dtype=torch.bool)
        t_one = torch.tensor(1.0, dtype=torch.float32)
        t_low = torch.tensor(0.7, dtype=torch.float32)
        with torch.no_grad():
            traced(prompt, s_false, t_one)
            traced(prompt, s_true, t_low)
            traced(prompt, s_false, t_low)
        self.assertEqual(len(captured_graphs), 1)

        # Inspect while_loop body subgraph: unpadded SDPA masks have batch dim 1, not B=2.
        body_gms = [
            mod
            for name, mod in captured_graphs[0].named_children()
            if isinstance(mod, torch.fx.GraphModule) and "body" in name
        ]
        self.assertEqual(len(body_gms), 1)
        sdpa_mask_shapes: list[tuple[int, ...]] = []
        for node in body_gms[0].graph.nodes:
            if node.op == "call_function" and getattr(node.target, "__name__", "") == "scaled_dot_product_attention":
                mask_node = node.kwargs.get("attn_mask", node.args[3] if len(node.args) > 3 else None)
                self.assertIsInstance(mask_node, torch.fx.Node)
                assert isinstance(mask_node, torch.fx.Node)
                mask_val = mask_node.meta.get("example_value")
                self.assertIsInstance(mask_val, torch.Tensor)
                assert isinstance(mask_val, torch.Tensor)
                sdpa_mask_shapes.append(tuple(mask_val.shape))
        self.assertEqual(sdpa_mask_shapes, [(1, 1, 1, 16), (1, 1, 1, 16)])

    def test_greedy_traces_direct_argmax_without_sampling_ops(self) -> None:
        model = _tiny_qwen25(seed=19)
        prompt = torch.tensor([[3, 7, 11, 19], [5, 13, 17, 23]], dtype=torch.long)
        ref = _step_by_step_greedy(model, prompt, max_new_tokens=5, max_cache_len=16)
        captured_graphs: list[torch.fx.GraphModule] = []

        def _capture_backend(gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Callable[..., Any]:
            del example_inputs
            captured_graphs.append(gm)
            return gm.forward

        gen = generate.WhileLoopGenerator(
            model, max_new_tokens=5, eos_token_ids=(), batch_size=2, max_cache_len=16, compile=False
        )
        setattr(
            gen,
            "_runner",
            cast(
                Callable[..., torch.Tensor],
                torch.compile(gen.decoder, backend=_capture_backend, fullgraph=True, dynamic=False),
            ),
        )

        # Greedy (do_sample=False) and temperature=0 share one graph with direct argmax only.
        got_greedy = gen.generate(prompt, do_sample=False)
        got_zero_temp = gen.generate(prompt, do_sample=True, temperature=0.0)
        self.assertEqual(len(captured_graphs), 1)
        self.assertTrue(torch.equal(got_greedy, ref))
        self.assertTrue(torch.equal(got_zero_temp, ref))

        greedy_gm = captured_graphs[0]
        body_gms = [
            mod
            for name, mod in greedy_gm.named_children()
            if isinstance(mod, torch.fx.GraphModule) and "body" in name
        ]
        self.assertEqual(len(body_gms), 1)
        for gm in (greedy_gm, body_gms[0]):
            op_names = [
                getattr(node.target, "__name__", str(node.target))
                for node in gm.graph.nodes
                if node.op in ("call_function", "call_method")
            ]
            self.assertNotIn("rand_like", op_names)
            self.assertNotIn("log", op_names)
            self.assertNotIn("where", op_names)
            argmax_nodes = [
                node
                for node in gm.graph.nodes
                if node.op in ("call_function", "call_method")
                and getattr(node.target, "__name__", "") == "argmax"
            ]
            self.assertEqual(len(argmax_nodes), 1)
            dim_arg = argmax_nodes[0].kwargs.get("dim", argmax_nodes[0].args[1] if len(argmax_nodes[0].args) > 1 else None)
            self.assertEqual(dim_arg, -1)
            logits_node = argmax_nodes[0].args[0]
            self.assertIsInstance(logits_node, torch.fx.Node)
            assert isinstance(logits_node, torch.fx.Node)
            self.assertEqual(len(logits_node.users), 1)

        # Stochastic sampling compiles one shared sampling graph reused across temperatures.
        _manual_seed(77)
        sampled_a = gen.generate(prompt, do_sample=True, temperature=0.8)
        sampled_b = gen.generate(prompt, do_sample=True, temperature=1.2)
        self.assertEqual(len(captured_graphs), 2)
        self.assertEqual(tuple(sampled_a.shape), (2, 5))
        self.assertEqual(tuple(sampled_b.shape), (2, 5))
        sampled_body = [
            mod
            for name, mod in captured_graphs[1].named_children()
            if isinstance(mod, torch.fx.GraphModule) and "body" in name
        ]
        self.assertEqual(len(sampled_body), 1)
        sampled_ops = [
            getattr(node.target, "__name__", str(node.target))
            for node in sampled_body[0].graph.nodes
            if node.op in ("call_function", "call_method")
        ]
        self.assertIn("rand_like", sampled_ops)
        self.assertIn("where", sampled_ops)

        # Switching back to greedy reuses the direct-argmax graph without recompiling.
        self.assertTrue(torch.equal(gen.generate(prompt, do_sample=False), ref))
        self.assertEqual(len(captured_graphs), 2)

        # Direct WhileLoopDecoder greedy call omits sampling tensors cleanly.
        direct_decoder = generate.WhileLoopDecoder(model, model.allocate_cache(2, 16), max_new_tokens=5, eos_token_ids=())
        with torch.no_grad():
            self.assertTrue(torch.equal(direct_decoder(prompt), ref))

    def test_qwen4_protocol_eager_aot_eager_and_repeated_reset(self) -> None:
        model = _tiny_qwen4(seed=17)
        prompt = torch.tensor([[3, 5, 7, 9], [4, 6, 8, 10]], dtype=torch.long)
        ref = _step_by_step_greedy(model, prompt, max_new_tokens=5, max_cache_len=16)

        eager_gen = generate.WhileLoopGenerator(
            model, max_new_tokens=5, eos_token_ids=(), batch_size=2, max_cache_len=16, compile=False
        )
        eager1 = eager_gen.generate(prompt, do_sample=False)
        eager2 = eager_gen.generate(prompt, do_sample=False)
        self.assertTrue(torch.equal(eager1, ref))
        self.assertTrue(torch.equal(eager2, ref))

        decoder = generate.WhileLoopDecoder(model, model.allocate_cache(2, 16), max_new_tokens=5, eos_token_ids=())
        traced = cast(
            Callable[..., torch.Tensor],
            torch.compile(decoder, backend="aot_eager", fullgraph=True, dynamic=False),
        )
        s_false = torch.tensor(False, dtype=torch.bool)
        t_one = torch.tensor(1.0, dtype=torch.float32)
        with torch.no_grad():
            traced1 = traced(prompt, s_false, t_one)
            traced2 = traced(prompt, s_false, t_one)
        self.assertTrue(torch.equal(traced1, ref))
        self.assertTrue(torch.equal(traced2, ref))

    def test_resolve_compile_mode_single_token_and_validation(self) -> None:
        self.assertEqual(generate.resolve_compile_mode(torch.device("cpu")), "default")
        self.assertEqual(generate.resolve_compile_mode(torch.device("cuda:0")), "reduce-overhead")
        self.assertEqual(generate.resolve_compile_mode(torch.device("meta")), "default")

        vxpu_dev = cast(torch.device, types.SimpleNamespace(type="vxpu"))
        fake_cuda = types.SimpleNamespace(active_session=lambda: types.SimpleNamespace(remote_device="cuda:0", closed=False))
        fake_closed = types.SimpleNamespace(active_session=lambda: types.SimpleNamespace(remote_device="cuda:0", closed=True))
        fake_tpu = types.SimpleNamespace(active_session=lambda: types.SimpleNamespace(remote_device="tpu:0", closed=False))
        with mock.patch.dict(sys.modules, {"torch_vxpu": fake_cuda}):
            self.assertEqual(generate.resolve_compile_mode(vxpu_dev), "reduce-overhead")
        with mock.patch.dict(sys.modules, {"torch_vxpu": fake_closed}):
            self.assertEqual(generate.resolve_compile_mode(vxpu_dev), "default")
        with mock.patch.dict(sys.modules, {"torch_vxpu": fake_tpu}):
            self.assertEqual(generate.resolve_compile_mode(vxpu_dev), "default")

        model = _tiny_qwen25(seed=21)
        prompt = torch.tensor([[3, 5, 7]], dtype=torch.long)
        one_tok_ref = _step_by_step_greedy(model, prompt, max_new_tokens=1, max_cache_len=8)
        one_tok_gen = generate.WhileLoopGenerator(
            model, max_new_tokens=1, eos_token_ids=(2,), cache=model.allocate_cache(1, 8), compile=False
        )
        self.assertTrue(torch.equal(one_tok_gen.generate(prompt), one_tok_ref))

        with self.assertRaisesRegex(ValueError, "max_new_tokens"):
            generate.WhileLoopDecoder(model, model.allocate_cache(1, 8), max_new_tokens=0)
        with self.assertRaisesRegex(ValueError, "provide either cache"):
            generate.WhileLoopGenerator(model, max_new_tokens=2)
        with self.assertRaisesRegex(ValueError, "not both"):
            generate.WhileLoopGenerator(model, max_new_tokens=2, cache=model.allocate_cache(1, 8), batch_size=1, max_cache_len=8)
        for bad_temp in (-0.1, float("nan"), float("inf"), float("-inf")):
            with self.assertRaisesRegex(ValueError, "temperature"):
                one_tok_gen.generate(prompt, do_sample=True, temperature=bad_temp)
        with self.assertRaisesRegex(ValueError, "prompt_ids"):
            one_tok_gen.generate(torch.empty((0, 3), dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "max_cache_len"):
            generate.WhileLoopGenerator(model, max_new_tokens=6, batch_size=1, max_cache_len=7, compile=False).generate(prompt)
        with self.assertRaisesRegex(ValueError, "attention_mask shape"):
            one_tok_gen.generate(prompt, attention_mask=torch.ones((1, 2), dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "do_sample and temperature"):
            one_tok_gen.decoder(prompt, torch.tensor(True))
        with self.assertRaisesRegex(ValueError, "do_sample and temperature"):
            one_tok_gen.decoder(prompt, temperature=torch.tensor(1.0))

    def test_local_cuda_cudagraph_mark_and_clone_behavior(self) -> None:
        model = _tiny_qwen25(seed=23)
        prompt = torch.tensor([[3, 5, 7]], dtype=torch.long)
        fixed_out = torch.tensor([[9]], dtype=torch.long)

        def _fixed_runner(*_args: Any) -> torch.Tensor:
            return fixed_out

        gen = generate.WhileLoopGenerator(
            model, max_new_tokens=1, eos_token_ids=(2,), batch_size=1, max_cache_len=8, compile=False
        )
        setattr(gen, "_runner", _fixed_runner)

        # Non-CUDA (CPU or vxpu): no cudagraph_mark_step_begin and no extra clone.
        with mock.patch.object(torch.compiler, "cudagraph_mark_step_begin") as mark_mock:
            out_cpu = gen.generate(prompt)
        mark_mock.assert_not_called()
        self.assertIs(out_cpu, fixed_out)

        # Compiled local CUDA reduce-overhead: marks step begin and clones output.
        setattr(gen, "_mark_cudagraph_step", True)
        setattr(gen, "_clone_cudagraph_out", True)
        with mock.patch.object(torch.compiler, "cudagraph_mark_step_begin") as mark_mock:
            out_cuda = gen.generate(prompt)
        mark_mock.assert_called_once_with()
        self.assertIsNot(out_cuda, fixed_out)
        self.assertTrue(torch.equal(out_cuda, fixed_out))

    def test_prompt_bucketing_reuses_compiled_graph_and_matches_unbucketed(self) -> None:
        model = _tiny_qwen25(seed=29)
        max_new, max_cache = 6, 20
        captured_graphs: list[torch.fx.GraphModule] = []

        def _capture_backend(gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Callable[..., Any]:
            del example_inputs
            captured_graphs.append(gm)
            return gm.forward

        # Drop buckets above max_cache - max_new + 1 (= 15) and sort unique entries.
        bucketed = generate.WhileLoopGenerator(
            model,
            max_new_tokens=max_new,
            eos_token_ids=(),
            batch_size=2,
            max_cache_len=max_cache,
            pad_token_id=2,
            compile=False,
            prompt_buckets=(12, 6, 12, 32),
        )
        self.assertEqual(bucketed.prompt_buckets, (6, 12))
        setattr(
            bucketed,
            "_runner",
            cast(
                Callable[..., torch.Tensor],
                torch.compile(bucketed.decoder, backend=_capture_backend, fullgraph=True, dynamic=False),
            ),
        )
        unbucketed = generate.WhileLoopGenerator(
            model, max_new_tokens=max_new, eos_token_ids=(), batch_size=2, max_cache_len=max_cache, compile=False
        )

        # Variable-length prompts in bucket 6 (len 3, 5, exact 6, and pre-masked len 5) compile once.
        p3 = torch.tensor([[3, 12, 25], [5, 18, 9]], dtype=torch.long)
        p5 = torch.tensor([[3, 12, 25, 7, 1], [5, 18, 9, 41, 2]], dtype=torch.long)
        p6 = torch.tensor([[3, 12, 25, 7, 1, 14], [5, 18, 9, 41, 2, 19]], dtype=torch.long)
        masked_p5 = torch.tensor([[0, 0, 12, 25, 7], [5, 18, 9, 41, 2]], dtype=torch.long)
        mask5 = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)

        for prompt, mask in ((p3, None), (p5, None), (p6, None), (masked_p5, mask5)):
            got = bucketed.generate(prompt, attention_mask=mask, do_sample=False)
            ref = unbucketed.generate(prompt, attention_mask=mask, do_sample=False)
            self.assertTrue(torch.equal(got, ref))
        self.assertEqual(len(captured_graphs), 1)

        # Crossing into bucket 12 compiles a second graph and reuses it across lengths 9 and 11.
        p9 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2, 1]], dtype=torch.long)
        p11 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [9, 8, 7, 6, 5, 4, 3, 2, 1, 12, 13]], dtype=torch.long)
        for prompt in (p9, p11):
            self.assertTrue(torch.equal(bucketed.generate(prompt), unbucketed.generate(prompt)))
        self.assertEqual(len(captured_graphs), 2)

        # Real torch.compile path matches unbucketed output bit-for-bit as well.
        compiled_bucketed = generate.WhileLoopGenerator(
            model, max_new_tokens=max_new, batch_size=2, max_cache_len=max_cache, compile=True, prompt_buckets=(6, 12)
        )
        self.assertTrue(torch.equal(compiled_bucketed.generate(p3), unbucketed.generate(p3)))
        self.assertTrue(
            torch.equal(
                compiled_bucketed.generate(masked_p5, attention_mask=mask5),
                unbucketed.generate(masked_p5, attention_mask=mask5),
            )
        )

    def test_prompt_bucketing_validation(self) -> None:
        model = _tiny_qwen25(seed=31)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            generate.WhileLoopGenerator(model, max_new_tokens=4, batch_size=1, max_cache_len=16, compile=False, prompt_buckets=())
        with self.assertRaisesRegex(ValueError, ">= 1"):
            generate.WhileLoopGenerator(model, max_new_tokens=4, batch_size=1, max_cache_len=16, compile=False, prompt_buckets=(0, 8))
        with self.assertRaisesRegex(ValueError, "fit max_prompt_len"):
            generate.WhileLoopGenerator(model, max_new_tokens=4, batch_size=1, max_cache_len=16, compile=False, prompt_buckets=(16, 32))

        gen = generate.WhileLoopGenerator(
            model, max_new_tokens=4, batch_size=1, max_cache_len=16, compile=False, prompt_buckets=(4, 8, 32)
        )
        self.assertEqual(gen.prompt_buckets, (4, 8))
        with self.assertRaisesRegex(ValueError, "exceeds largest valid prompt bucket 8"):
            gen.generate(torch.ones((1, 9), dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "prompt_ids"):
            gen.generate(torch.empty((1, 0), dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "attention_mask shape"):
            gen.generate(torch.ones((1, 5), dtype=torch.long), attention_mask=torch.ones((1, 4), dtype=torch.long))

    def test_multiple_compiled_generators_avoid_shared_recompile_limit(self) -> None:
        dynamo_cfg: object = getattr(getattr(torch, "_dynamo"), "config")
        model_refs: list[weakref.ReferenceType[_ScriptedLM]] = []
        cache_refs: list[weakref.ReferenceType[_ScriptedCache]] = []
        with mock.patch.object(dynamo_cfg, "recompile_limit", 2):
            for idx, (bsz, prompt_len, max_new) in enumerate(((1, 2, 3), (2, 3, 3), (1, 4, 4))):
                seqs = [[(idx + row + step + 1) % 30 + 1 for step in range(max_new)] for row in range(bsz)]
                lm = _ScriptedLM(vocab_size=32, prompt_len=prompt_len, sequences=seqs)
                cache = lm.allocate_cache(bsz, 16)
                model_refs.append(weakref.ref(lm))
                cache_refs.append(weakref.ref(cache))
                gen = generate.WhileLoopGenerator(lm, max_new_tokens=max_new, cache=cache, compile=True)
                prompt = torch.ones((bsz, prompt_len), dtype=torch.long)
                out = gen.generate(prompt, do_sample=False)
                self.assertEqual(_rows(out), seqs)
                del gen, cache, lm, out

        self.assertTrue(all(ref() is None for ref in model_refs), "compiled WhileLoopGenerator retained model")
        self.assertTrue(all(ref() is None for ref in cache_refs), "compiled WhileLoopGenerator retained cache")


if __name__ == "__main__":
    unittest.main()
