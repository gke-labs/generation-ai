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

"""Unit tests for the Qwen3-MoE model adapter and tiny-config CI fixture."""

import json
import os
import tempfile
import unittest
import unittest.mock
from typing import Any, cast

import safetensors.torch
import torch
import transformers

from . import aoti, compile_package, engine as engine_mod, lower, ops, paged_kv, plan as plan_mod, plan_pb2, qwen3_moe, segments, speculation, testutil
from .engine import Engine, SamplingParams
from .export import export_artifact
from .fixtures import tiny_qwen3_moe
from .kernels import (
    fused_add_rmsnorm as fused_add_rmsnorm_mod,
    fused_qk_norm_rope as fused_qk_norm_rope_mod,
    int4_linear as int4_linear_mod,
    int4_moe as int4_moe_mod,
    moe_topk_softmax as moe_topk_softmax_mod,
)
from .kernels.fused_add_rmsnorm.gpu_triton import gpu_triton as fused_add_rmsnorm_triton
from .kernels.fused_qk_norm_rope.gpu_triton import gpu_triton as fused_qk_norm_rope_triton
from .kernels.gqa_attention.gpu_triton import gpu_triton as gqa_attention_triton
from .kernels.int4_linear.gpu_triton import gpu_triton as int4_linear_triton
from .kernels.int4_moe.gpu_triton import gpu_triton as int4_moe_triton
from .kernels.moe_topk_softmax.gpu_triton import gpu_triton as moe_topk_softmax_triton
from .rehydrate import repack_int4

_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.int32: "I32",
}


def _load_eager(model_dir: str, device: str = "cpu") -> qwen3_moe.Qwen3MoeForCausalLM:
    """Loads a local Qwen3-MoE safetensors directory into an eager Qwen3MoeForCausalLM."""
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = qwen3_moe.config_from_dict(cast(dict[str, Any], json.load(f)))
    load_file_fn: Any = getattr(safetensors.torch, "load_file")
    state: dict[str, torch.Tensor] = {}
    for fname in sorted(os.listdir(model_dir)):
        if fname.endswith(".safetensors"):
            state.update(cast(dict[str, torch.Tensor], load_file_fn(os.path.join(model_dir, fname))))
    tensors = {n: {"shape": list(t.shape), "dtype": _DTYPE_NAMES.get(t.dtype, str(t.dtype))} for n, t in state.items()}
    _, merged = qwen3_moe.checkpoint_view(tensors)
    model = qwen3_moe.Qwen3MoeForCausalLM(cfg, tensors).eval()
    assembled = dict(state)
    for target, spec in merged.items():
        assembled[target] = torch.stack(
            [torch.cat([state[n] for n in part], dim=int(spec["cat_dim"])) for part in spec["parts"]], dim=0
        )
    if "lm_head.weight" not in assembled and "model.embed_tokens.weight" in assembled:
        assembled["lm_head.weight"] = assembled["model.embed_tokens.weight"]
    assembled = qwen3_moe.canonicalize_state_dict(model, assembled)
    _ = model.load_state_dict(assembled, strict=False)
    return model.to(device)


def _engine_greedy(
    engine: Engine, session_id: str, prompt: list[int], max_new_tokens: int
) -> tuple[list[int], list[torch.Tensor]]:
    """Runs greedy generation on an Engine session and captures tokens and logits."""
    tokens: list[int] = []
    logits_list: list[torch.Tensor] = []

    def sink(_pos: int, logits: torch.Tensor) -> None:
        logits_list.append(logits.detach().cpu().float().clone())

    gen: Any = getattr(engine, "generate")(
        session_id, prompt, max_new_tokens, SamplingParams(do_sample=False), logits_sink=sink
    )
    for chunk in cast(list[dict[str, Any]], list(gen)):
        tokens.extend(cast(list[int], chunk.get("token_ids", [])))
    return tokens, logits_list


def _eager_greedy(
    model: qwen3_moe.Qwen3MoeForCausalLM, prompt: list[int], max_new_tokens: int, device: str
) -> tuple[list[int], list[torch.Tensor]]:
    """Runs greedy prefill + decode on an eager paged-KV Qwen3MoeForCausalLM."""
    geom = qwen3_moe.paged_kv_geometry(model.config)
    total_needed = len(prompt) + max_new_tokens
    num_pages = max(paged_kv.MIN_POOL_PAGES, (total_needed + geom.page_size - 1) // geom.page_size)
    pool = paged_kv.PagedKVPool(geom, num_pages, device)
    session = pool.new_session()
    pool.ensure_tokens(session, total_needed)

    tokens: list[int] = []
    logits_list: list[torch.Tensor] = []
    with torch.no_grad():
        qwen3_moe.set_experts_grouped(model, True)
        ids = torch.tensor([prompt], dtype=torch.long, device=device)
        pos = torch.arange(len(prompt), dtype=torch.long, device=device)
        logits = model(ids, pos, pool.k_pool, pool.v_pool, session.block_table)
        step_logits = logits[0, -1]
        logits_list.append(step_logits.detach().cpu().float().clone())
        next_id = int(step_logits.argmax(-1).item())
        cur_pos = len(prompt)
        qwen3_moe.set_experts_grouped(model, False)
        for _ in range(max_new_tokens):
            tokens.append(next_id)
            if len(tokens) == max_new_tokens:
                break
            logits = model(
                torch.tensor([[next_id]], dtype=torch.long, device=device),
                torch.tensor([cur_pos], dtype=torch.long, device=device),
                pool.k_pool,
                pool.v_pool,
                session.block_table,
            )
            cur_pos += 1
            step_logits = logits[0, -1]
            logits_list.append(step_logits.detach().cpu().float().clone())
            next_id = int(step_logits.argmax(-1).item())
    return tokens, logits_list


def _transformers_greedy(model_dir: str, prompt: list[int], max_new_tokens: int, device: str) -> list[int]:
    """Runs greedy generation through upstream transformers Qwen3MoeForCausalLM."""
    from_pretrained: Any = getattr(transformers.AutoModelForCausalLM, "from_pretrained")
    model: Any = from_pretrained(model_dir, dtype="auto").to(device).eval()
    with torch.no_grad():
        ids = torch.tensor([prompt], dtype=torch.long, device=device)
        out: torch.Tensor = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
    tail = out[0, len(prompt) :]
    return [int(tail[i].item()) for i in range(int(tail.shape[0]))]


def _assert_prefill_uses_grouped_mm_without_expert_gather(test: unittest.TestCase, art_dir: str, num_moe_layers: int) -> None:
    """Asserts prefill.pt2 uses grouped_mm and never gathers expert weight tensors by T * top_k."""
    prefill = torch.export.load(os.path.join(art_dir, "prefill.pt2"))
    decode = torch.export.load(os.path.join(art_dir, "decode.pt2"))
    expert_placeholders = {
        spec.arg.name
        for spec in prefill.graph_signature.input_specs
        if spec.target and ".mlp.experts." in spec.target
    }
    test.assertGreater(len(expert_placeholders), 0)

    grouped_mm_count = 0
    for node in prefill.graph.nodes:
        if node.op != "call_function":
            continue
        target_name = str(node.target)
        if "_grouped_mm" in target_name:
            grouped_mm_count += 1
        if "index_select" in target_name or target_name.startswith("aten.index."):
            arg0 = node.args[0] if node.args else None
            if hasattr(arg0, "name"):
                test.assertNotIn(
                    cast(Any, arg0).name,
                    expert_placeholders,
                    f"prefill.pt2 must not gather expert weight tensor {cast(Any, arg0).name} per token-expert pair",
                )
    test.assertEqual(grouped_mm_count, num_moe_layers * 2)

    decode_bmm_count = sum(
        1 for n in decode.graph.nodes if n.op == "call_function" and "aten.bmm" in str(n.target)
    )
    test.assertEqual(decode_bmm_count, num_moe_layers * 2)


class Qwen3MoeAdapterTest(unittest.TestCase):
    """Verifies Qwen3-MoE export, Engine execution, INT4 layouts, and boundary isolation."""

    def test_bf16_export_and_engine_match_eager_and_transformers_cpu(self) -> None:
        """Verifies BF16 export + Engine matches both eager adapter and transformers on CPU."""
        prompt = [3, 17, 42, 91, 128, 7]
        max_new = 6
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = tiny_qwen3_moe.write(os.path.join(tmp, "model"), dtype=torch.bfloat16, seed=21)
            art_dir = os.path.join(tmp, "artifact")
            manifest, binding = export_artifact(model_dir, art_dir, max_cache_len=64)
            max_pos = int(manifest["config"]["max_position_embeddings"])

            self.assertGreater(len(binding["bound"]), 0)
            self.assertGreater(len(binding["stacked"]), 0)
            self.assertEqual(binding["state"], [])
            self.assertEqual(binding["max_position_embeddings"], max_pos)
            self.assertEqual(binding["max_cache_len"], max_pos)
            self.assertEqual(
                binding["paged_kv"],
                {
                    "page_size": paged_kv.DEFAULT_PAGE_SIZE,
                    "num_layers": tiny_qwen3_moe.NUM_LAYERS,
                    "num_kv_heads": tiny_qwen3_moe.NUM_KEY_VALUE_HEADS,
                    "head_dim": tiny_qwen3_moe.HEAD_DIM,
                    "dtype": "BF16",
                    "max_blocks": (max_pos + paged_kv.DEFAULT_PAGE_SIZE - 1) // paged_kv.DEFAULT_PAGE_SIZE,
                },
            )
            self.assertNotIn("quantization", binding)
            _assert_prefill_uses_grouped_mm_without_expert_gather(self, art_dir, tiny_qwen3_moe.NUM_LAYERS)

            eager = _load_eager(model_dir, device="cpu")
            eager_tokens, eager_logits = _eager_greedy(eager, prompt, max_new, "cpu")

            engine = Engine(art_dir, device="cpu")
            sid = engine.new_session()
            eng_tokens, eng_logits = _engine_greedy(engine, sid, prompt, max_new)
            self.assertEqual(eng_tokens, eager_tokens)
            for got, want in zip(eng_logits, eager_logits):
                torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

            tf_tokens = _transformers_greedy(model_dir, prompt, max_new, "cpu")
            self.assertEqual(eng_tokens, tf_tokens)

            # Verify multi-turn suffix prefill reuses KV cache identically to fresh prompt.
            turn2_prompt = prompt + eng_tokens[:2] + [55, 66, 77]
            turn2_tokens, _ = _engine_greedy(engine, sid, turn2_prompt, 4)
            fresh_sid = engine.new_session()
            fresh_tokens, _ = _engine_greedy(engine, fresh_sid, turn2_prompt, 4)
            self.assertEqual(turn2_tokens, fresh_tokens)

    def test_paged_kv_multipage_lifecycle_and_pool_exhaustion_cpu(self) -> None:
        """Verifies multi-page prefill/decode, page reuse on reset/close, and pool exhaustion."""
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = tiny_qwen3_moe.write(os.path.join(tmp, "model"), dtype=torch.bfloat16, seed=29)
            art_dir = os.path.join(tmp, "artifact")
            _, binding = export_artifact(model_dir, art_dir)

            geom = paged_kv.PagedKVGeometry.from_binding(binding)
            expected_page_bytes = (
                2
                * tiny_qwen3_moe.NUM_LAYERS
                * tiny_qwen3_moe.NUM_KEY_VALUE_HEADS
                * paged_kv.DEFAULT_PAGE_SIZE
                * tiny_qwen3_moe.HEAD_DIM
                * 2
            )
            self.assertEqual(geom.bytes_per_page(), expected_page_bytes)

            eager = _load_eager(model_dir, device="cpu")
            # Prompt spans 2 pages (22 > 16) and decode crosses into pages 3 and 4 (22 + 28 = 50 tokens).
            prompt = [(i * 13 + 5) % 256 for i in range(22)]
            eager_tokens, eager_logits = _eager_greedy(eager, prompt, 28, "cpu")

            # Same artifact runs cleanly with an explicit 4-page pool.
            engine = Engine(art_dir, device="cpu", kv_pool_pages=4)
            pool = engine.kv_pool
            assert pool is not None
            self.assertEqual(pool.num_pages, 4)
            self.assertEqual(pool.free_pages, 4)

            sid = engine.new_session()
            self.assertEqual(pool.free_pages, 4)
            eng_tokens, eng_logits = _engine_greedy(engine, sid, prompt, 28)
            self.assertEqual(eng_tokens, eager_tokens)
            for got, want in zip(eng_logits, eager_logits):
                torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)
            self.assertEqual(pool.allocated_pages, 4)
            self.assertEqual(pool.free_pages, 0)

            # Second session fails cleanly when pool is exhausted by prompt prefill.
            sid2 = engine.new_session()
            gen_fn: Any = getattr(engine, "generate")
            with self.assertRaises(paged_kv.KVPoolExhaustedError):
                _ = list(gen_fn(sid2, [1, 2, 3, 4], 4, SamplingParams(do_sample=False)))
            # Existing session remains intact after failed prefill on another session.
            self.assertEqual(pool.allocated_pages, 4)

            # Reset returns pages so another session can reuse them immediately.
            engine.reset_session(sid)
            self.assertEqual(pool.free_pages, 4)
            sid2_tokens, _ = _engine_greedy(engine, sid2, prompt[:10], 10)
            self.assertEqual(len(sid2_tokens), 10)
            self.assertEqual(pool.allocated_pages, 2)

            # Close releases pages back to the pool.
            engine.close_session(sid2)
            self.assertEqual(pool.free_pages, 4)
            sessions: dict[str, Any] = cast(dict[str, Any], getattr(engine, "sessions"))
            self.assertNotIn(sid2, sessions)

            # Mid-generation pool exhaustion returns a clean capacity finish_reason.
            tight = Engine(art_dir, device="cpu", kv_pool_pages=2)
            t_sid = tight.new_session()
            tight_gen: Any = getattr(tight, "generate")
            chunks = cast(
                list[dict[str, Any]],
                list(tight_gen(t_sid, prompt, 20, SamplingParams(do_sample=False), ignore_eos=True)),
            )
            done = chunks[-1]
            self.assertTrue(done["done"])
            self.assertEqual(done["finish_reason"], "capacity")
            self.assertEqual(done["generated"], 32 - len(prompt))

            # Two sessions competing for a 3-page pool: second hits mid-decode exhaustion cleanly.
            shared_eng = Engine(art_dir, device="cpu", kv_pool_pages=3)
            s_a = shared_eng.new_session()
            _ = _engine_greedy(shared_eng, s_a, prompt, 4)  # Holds 2 of 3 pages (26 tokens).
            s_b = shared_eng.new_session()
            shared_gen: Any = getattr(shared_eng, "generate")
            b_chunks = cast(
                list[dict[str, Any]],
                list(
                    shared_gen(
                        s_b,
                        [3, 5, 7, 9, 11, 13, 15, 17, 19, 21],
                        20,
                        SamplingParams(do_sample=False),
                        ignore_eos=True,
                    )
                ),
            )
            b_done = b_chunks[-1]
            self.assertTrue(b_done["done"])
            self.assertEqual(b_done["finish_reason"], "capacity")
            self.assertLess(b_done["generated"], 20)

    def test_repack_int4_matches_unpack_int4(self) -> None:
        """Verifies load-time repack_int4 converts AWQ and GPTQ v1 into canonical GPTQ v2 bit-identically."""
        gen = torch.Generator(device="cpu").manual_seed(101)
        k_dim, n_dim, group_size = 64, 32, 32
        n_groups = k_dim // group_size
        w_q = torch.randint(0, 16, (k_dim, n_dim), generator=gen, dtype=torch.int32)
        z_q = torch.randint(1, 16, (n_groups, n_dim), generator=gen, dtype=torch.int32)
        scales = torch.empty((n_groups, n_dim), dtype=torch.float32).uniform_(0.01, 0.1, generator=gen).to(torch.bfloat16)

        qw_v2, qz_v2 = tiny_qwen3_moe.pack_int4(w_q, z_q, "gptq", checkpoint_format="gptq_v2")
        qw_v1, qz_v1 = tiny_qwen3_moe.pack_int4(w_q, z_q, "gptq", checkpoint_format="gptq")
        qw_awq, qz_awq = tiny_qwen3_moe.pack_int4(w_q, z_q, "awq")

        self.assertTrue(torch.equal(qw_v1, qw_v2))
        self.assertTrue(torch.equal(repack_int4(qz_v1, "gptq_v1_qzeros"), qz_v2))
        self.assertTrue(torch.equal(repack_int4(qw_awq, "awq_qweight"), qw_v2))
        self.assertTrue(torch.equal(repack_int4(qz_awq, "awq_qzeros"), qz_v2))
        want = qwen3_moe.unpack_int4(qw_v2, scales, qz_v2, "gptq", "gptq_v2")
        torch.testing.assert_close(
            qwen3_moe.unpack_int4(repack_int4(qw_awq, "awq_qweight"), scales, repack_int4(qz_awq, "awq_qzeros"), "gptq", "gptq_v2"),
            want,
            rtol=0.0,
            atol=0.0,
        )

    def test_unpack_int4_hardcoded_packed_literals(self) -> None:
        """Verifies unpack_int4 against literal packed hex words for GPTQ v1, GPTQ v2, and AWQ."""
        scales = torch.full((1, 8), 0.25, dtype=torch.bfloat16)
        # Signed int32 representations of 0x88888888 (all 8s) and 0x99999999 (all 9s).
        all_8 = -0x77777778
        all_9 = -0x66666667

        # GPTQ v1 stores zero_point - 1: 0x77777777 encodes zero point 8.
        qw_8 = torch.full((1, 8), all_8, dtype=torch.int32)
        qw_9 = torch.full((1, 8), all_9, dtype=torch.int32)
        qz_v1 = torch.full((1, 1), 0x77777777, dtype=torch.int32)
        torch.testing.assert_close(
            qwen3_moe.unpack_int4(qw_8, scales, qz_v1, "gptq"),
            torch.zeros((8, 8), dtype=torch.float32),
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            qwen3_moe.unpack_int4(qw_9, scales, qz_v1, "gptq", "gptq"),
            torch.full((8, 8), 0.25, dtype=torch.float32),
            rtol=0.0,
            atol=0.0,
        )

        # GPTQ v2 stores raw zero points: 0x88888888 encodes zero point 8.
        qz_raw8 = torch.full((1, 1), all_8, dtype=torch.int32)
        torch.testing.assert_close(
            qwen3_moe.unpack_int4(qw_8, scales, qz_raw8, "gptq", "gptq_v2"),
            torch.zeros((8, 8), dtype=torch.float32),
            rtol=0.0,
            atol=0.0,
        )

        # AWQ stores raw zero points and interleaves columns [0, 2, 4, 6, 1, 3, 5, 7] into nibbles 0..7.
        # Word 0x76543210 has nibble j == j, so logical columns 0..7 unpack to [0, 4, 1, 5, 2, 6, 3, 7].
        qw_awq = torch.full((8, 1), 0x76543210, dtype=torch.int32)
        qz_awq_zero = torch.zeros((1, 1), dtype=torch.int32)
        expected_row = torch.tensor([0.0, 4.0, 1.0, 5.0, 2.0, 6.0, 3.0, 7.0], dtype=torch.float32) * 0.25
        torch.testing.assert_close(
            qwen3_moe.unpack_int4(qw_awq, scales, qz_awq_zero, "awq"),
            expected_row.unsqueeze(0).expand(8, 8),
            rtol=0.0,
            atol=0.0,
        )

    def test_pack_unpack_roundtrip_awq_and_gptq(self) -> None:
        """Verifies pack_int4 and unpack_int4 recover exact weights across AWQ, GPTQ v1, and GPTQ v2."""
        gen = torch.Generator(device="cpu").manual_seed(99)
        k_dim, n_dim, group_size = 64, 32, 32
        n_groups = k_dim // group_size
        w_q = torch.randint(0, 16, (k_dim, n_dim), generator=gen, dtype=torch.int32)
        z_q = torch.randint(1, 16, (n_groups, n_dim), generator=gen, dtype=torch.int32)
        scales = torch.empty((n_groups, n_dim), dtype=torch.float32).uniform_(0.01, 0.1, generator=gen).to(torch.bfloat16)
        expected = (
            (w_q.reshape(n_groups, group_size, n_dim).float() - z_q.unsqueeze(1).float())
            * scales.unsqueeze(1).float()
        ).reshape(k_dim, n_dim)

        for layout, ckpt_fmt in (("awq", ""), ("gptq", "gptq"), ("gptq", "gptq_v2")):
            qw, qz = tiny_qwen3_moe.pack_int4(w_q, z_q, layout, checkpoint_format=ckpt_fmt)
            got = qwen3_moe.unpack_int4(qw, scales, qz, layout, ckpt_fmt)
            torch.testing.assert_close(got, expected, rtol=0.0, atol=0.0)

    def test_tied_embeddings_and_dense_mlp_layer(self) -> None:
        """Verifies tie_word_embeddings and mlp_only_layers export and match eager."""
        prompt = [4, 8, 15, 16, 23]
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = tiny_qwen3_moe.write(
                os.path.join(tmp, "model"),
                dtype=torch.bfloat16,
                tie_word_embeddings=True,
                mlp_only_layers=(0,),
                seed=7,
            )
            art_dir = os.path.join(tmp, "artifact")
            export_artifact(model_dir, art_dir, max_cache_len=64)
            _assert_prefill_uses_grouped_mm_without_expert_gather(self, art_dir, tiny_qwen3_moe.NUM_LAYERS - 1)

            eager = _load_eager(model_dir, device="cpu")
            eager_tokens, _ = _eager_greedy(eager, prompt, 5, "cpu")
            engine = Engine(art_dir, device="cpu")
            eng_tokens, _ = _engine_greedy(engine, engine.new_session(), prompt, 5)
            self.assertEqual(eng_tokens, eager_tokens)

    def test_int4_dense_mlp_layer_dispatches_int4_moe_swiglu(self) -> None:
        """Verifies INT4 dense MLP layers dispatch gate+up+SiLU through vxpu::int4_moe_swiglu."""
        prompt = [4, 8, 15, 16, 23]
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = tiny_qwen3_moe.write(
                os.path.join(tmp, "model_int4_dense_mlp"),
                dtype=torch.bfloat16,
                quant_method="gptq",
                checkpoint_format="gptq_v2",
                mlp_only_layers=(0,),
                seed=13,
            )
            art_dir = os.path.join(tmp, "artifact")
            export_artifact(model_dir, art_dir, max_cache_len=64)

            for graph_name in ("prefill.pt2", "decode.pt2"):
                prog = torch.export.load(os.path.join(art_dir, graph_name))
                sites = lower.call_sites(prog.module())
                swiglu_sites = [rec for _, rec, _, _ in sites if rec.op == "vxpu::int4_moe_swiglu"]
                moe_sites = [rec for _, rec, _, _ in sites if rec.op == "vxpu::int4_moe"]
                write_sites = [rec for _, rec, _, _ in sites if rec.op == "vxpu::paged_kv_write"]
                gqa_sites = [rec for _, rec, _, _ in sites if rec.op == "vxpu::paged_gqa_attention"]
                self.assertEqual(len(swiglu_sites), 1, f"{graph_name}: expected 1 int4_moe_swiglu site")
                self.assertEqual(len(moe_sites), tiny_qwen3_moe.NUM_LAYERS - 1, f"{graph_name}: expected remaining layers to use int4_moe")
                self.assertEqual(len(write_sites), tiny_qwen3_moe.NUM_LAYERS, f"{graph_name}: expected every layer to use paged_kv_write")
                self.assertEqual(len(gqa_sites), tiny_qwen3_moe.NUM_LAYERS, f"{graph_name}: expected every layer to use paged_gqa_attention")

            eager = _load_eager(model_dir, device="cpu")
            eager_tokens, eager_logits = _eager_greedy(eager, prompt, 5, "cpu")
            engine = Engine(art_dir, device="cpu")
            eng_tokens, eng_logits = _engine_greedy(engine, engine.new_session(), prompt, 5)
            self.assertEqual(eng_tokens, eager_tokens)
            for got, want in zip(eng_logits, eager_logits):
                torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

    def test_dense_qwen3_int4_tied_embeddings_export_and_parity(self) -> None:
        """Verifies dense 4-bit model_type='qwen3' with tie_word_embeddings exports and matches eager."""
        prompt = [4, 8, 15, 16, 23]
        cases: tuple[tuple[str, str, bool, torch.dtype | None, int], ...] = (
            ("gptq_sym_f16scales", "gptq", True, torch.float16, 31),
            ("awq", "awq", False, None, 37),
        )
        for label, quant_method, sym, scales_dtype, seed in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                model_dir = tiny_qwen3_moe.write_draft(
                    os.path.join(tmp, "model"),
                    quant_method=quant_method,
                    checkpoint_format="gptq",
                    sym=sym,
                    scales_dtype=scales_dtype,
                    tie_word_embeddings=True,
                    seed=seed,
                )
                art_dir = os.path.join(tmp, "artifact")
                manifest, binding = export_artifact(model_dir, art_dir, max_cache_len=64)

                self.assertEqual(manifest["config"]["model_type"], "qwen3")
                self.assertEqual(binding["model_type"], "qwen3")
                tied_bound = [k for k in ("model.embed_tokens.weight", "lm_head.weight") if k in binding["bound"]]
                self.assertEqual(len(tied_bound), 1, f"tied embedding must be bound once, got {tied_bound}")
                self.assertEqual(binding["quantization"]["quant_method"], quant_method)
                self.assertEqual(binding["quantization"]["int4_modules"], 7)

                for graph_name in ("prefill.pt2", "decode.pt2"):
                    prog = torch.export.load(os.path.join(art_dir, graph_name))
                    ops_seen = {rec.op for _, rec, _, _ in lower.call_sites(prog.module())}
                    for want_op in (
                        "vxpu::int4_linear",
                        "vxpu::int4_moe_swiglu",
                        "vxpu::paged_kv_write",
                        "vxpu::paged_gqa_attention",
                        "vxpu::fused_qk_norm_rope",
                        "vxpu::fused_add_rmsnorm",
                    ):
                        self.assertIn(want_op, ops_seen, f"{label}/{graph_name}: missing {want_op}")
                    self.assertNotIn("vxpu::int4_moe", ops_seen)

                eager = _load_eager(model_dir, device="cpu")
                eager_tokens, eager_logits = _eager_greedy(eager, prompt, 5, "cpu")
                engine = Engine(art_dir, device="cpu")
                eng_tokens, eng_logits = _engine_greedy(engine, engine.new_session(), prompt, 5)
                self.assertEqual(eng_tokens, eager_tokens)
                for got, want in zip(eng_logits, eager_logits):
                    torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

    def test_handles_leaves_fp8_to_transformers_and_rejects_invalid_quant(self) -> None:
        """Verifies FP8 qwen3/qwen3_moe stays on the fp8 path and invalid INT4 configs fail clearly."""
        self.assertTrue(qwen3_moe.handles({"config": {"model_type": "qwen3_moe"}}))
        self.assertTrue(qwen3_moe.handles({"config": {"model_type": "qwen3"}}))
        self.assertTrue(
            qwen3_moe.handles({"config": {"model_type": "qwen3_moe", "quantization_config": {"quant_method": "awq"}}})
        )
        self.assertTrue(
            qwen3_moe.handles({"config": {"model_type": "qwen3", "quantization_config": {"quant_method": "gptq"}}})
        )
        self.assertFalse(
            qwen3_moe.handles({"config": {"model_type": "qwen3_moe", "quantization_config": {"quant_method": "fp8"}}})
        )
        self.assertFalse(
            qwen3_moe.handles({"config": {"model_type": "qwen3", "quantization_config": {"quant_method": "fp8"}}})
        )
        self.assertFalse(qwen3_moe.handles({"config": {"model_type": "llama"}}))
        self.assertIsInstance(
            speculation.resolve_adapter({"model_type": "qwen3"}),
            qwen3_moe.Qwen3MoeDrafterAdapter,
        )
        self.assertIsInstance(
            speculation.resolve_adapter({}, {"config": {"model_type": "qwen3"}}),
            qwen3_moe.Qwen3MoeDrafterAdapter,
        )

        base: dict[str, Any] = {
            "model_type": "qwen3_moe",
            "vocab_size": 128,
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
        }
        with self.assertRaises(ValueError):
            qwen3_moe.config_from_dict({**base, "quantization_config": {"quant_method": "gptq", "desc_act": True}})
        with self.assertRaises(ValueError):
            qwen3_moe.config_from_dict({**base, "quantization_config": {"quant_method": "awq", "bits": 8}})
        with self.assertRaises(ValueError):
            qwen3_moe.config_from_dict({**base, "quantization_config": {"quant_method": "awq", "zero_point": False}})
        with self.assertRaises(ValueError):
            qwen3_moe.config_from_dict({**base, "quantization_config": {"quant_method": "awq", "version": "marlin"}})
        with self.assertRaises(ValueError):
            qwen3_moe.config_from_dict(
                {**base, "quantization_config": {"quant_method": "gptq", "checkpoint_format": "marlin"}}
            )
        with self.assertRaises(ValueError):
            qwen3_moe.config_from_dict({**base, "quantization_config": {"quant_method": "gptq", "group_size": -1}})
        with self.assertRaises(ValueError):
            qwen3_moe.config_from_dict({**base, "quantization_config": {"quant_method": "exl2"}})

        parsed_sym = qwen3_moe.config_from_dict(
            {**base, "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": True}}
        )
        self.assertIsNotNone(parsed_sym.quant)
        assert parsed_sym.quant is not None
        self.assertTrue(parsed_sym.quant.sym)
        self.assertEqual(parsed_sym.quant.checkpoint_format, "gptq")

    def test_model_boundary_has_no_qwen3_references_in_core_modules(self) -> None:
        """Verifies engine.py, ops.py, stepgraph.py, lower.py, kernels/, and Go planner stay Qwen3-free."""
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        core_files = [
            os.path.join(pkg_dir, "engine.py"),
            os.path.join(pkg_dir, "ops.py"),
            os.path.join(pkg_dir, "stepgraph.py"),
            os.path.join(pkg_dir, "lower.py"),
        ]
        kernels_dir = os.path.join(pkg_dir, "kernels")
        for root, _, files in os.walk(kernels_dir):
            for fname in files:
                if fname.endswith(".py"):
                    core_files.append(os.path.join(root, fname))
        planner_dir = os.path.normpath(os.path.join(pkg_dir, "..", "..", "pkg", "planner"))
        if os.path.isdir(planner_dir):
            for fname in os.listdir(planner_dir):
                if fname.endswith(".go") and not fname.endswith("_test.go"):
                    core_files.append(os.path.join(planner_dir, fname))

        for path in core_files:
            with open(path, encoding="utf-8") as f:
                text = f.read().lower()
            self.assertNotIn("qwen3", text, f"unexpected Qwen3 reference in {path}")


def _compile_graphed_program(
    artifact_dir: str,
    program_name: str,
    cache_dir: str,
    plan_cfg: Any,
) -> tuple[torch.fx.GraphModule, torch.nn.Module]:
    """Loads, lowers to gpu_triton, AOTI-compiles, and CUDA-graph-wraps one dense program."""
    eng: Any = engine_mod
    segs: Any = segments
    aoti_mod: Any = aoti
    gm = cast(
        torch.fx.GraphModule,
        eng.load_dense_decode_artifact(artifact_dir, plan_cfg, device="cuda", program_name=program_name),
    )
    split, host = cast(tuple[torch.fx.GraphModule, list[str]], segs.decode_segments(gm, plan_cfg, device="cuda"))
    if host:
        raise AssertionError(f"expected single dense segment for {program_name}, got host ops {host}")
    sub = cast(torch.fx.GraphModule, getattr(split, "submod_0"))
    example = cast(tuple[Any, ...], aoti_mod.example_args(split, "submod_0", sub, "cuda"))
    dyn = aoti_mod.dynamic_shapes_for_segment(split, "submod_0", sub)
    key = program_name.replace(".", "_")
    pt2_path = os.path.join(cache_dir, f"{key}.pt2")
    aoti_mod.build_segment_package(sub, example, pt2_path, dynamic_shapes=dyn)
    runner = aoti_mod.open_package(cache_dir, key)
    static = cast(list[bool], aoti_mod.static_arguments(split, "submod_0"))
    pool = torch.cuda.graph_pool_handle()
    setattr(split, "submod_0", aoti_mod.GraphedSegment("submod_0", sub, static, runner, pool, example_args=example))
    return gm, split


@testutil.requires_cuda_triton
class Qwen3MoeVerifyParityGPUTest(unittest.TestCase):
    """Verifies M=1 vs M=4 parity across all 6 Qwen3-MoE Triton kernels and compiled verify.pt2."""

    def test_six_triton_kernels_m1_vs_m4_bit_exact(self) -> None:
        """All 6 Qwen3-MoE gpu_triton kernels produce bit-identical rows for M=4 and M=1."""
        for dtype_name, dtype in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
            for shape in (
                f"4x2048->4096 g=128 {dtype_name}",
                f"4x2048->512 g=128 {dtype_name}",
                f"4x4096->2048 g=128 {dtype_name}",
                f"4x72->64 g=24 {dtype_name}",
            ):
                x, qw, sc, qz = int4_linear_mod.inputs(shape, "cuda", seed=42)
                y4 = int4_linear_triton(x, qw, sc, qz)
                y1 = torch.cat([int4_linear_triton(x[i : i + 1], qw, sc, qz) for i in range(4)], dim=0)
                self.assertTrue(torch.equal(y4, y1), f"int4_linear M=4 vs M=1 mismatch for {shape}")

            moe_args = int4_moe_mod.inputs(f"4x2048->768 e=128 k=8 g=128 {dtype_name}", "cuda", seed=42)
            x_m, ids_m, ws_m, gqw, gsc, gqz, uqw, usc, uqz, dqw, dsc, dqz = moe_args
            my4 = int4_moe_triton(x_m, ids_m, ws_m, gqw, gsc, gqz, uqw, usc, uqz, dqw, dsc, dqz)
            my1 = torch.cat(
                [
                    int4_moe_triton(
                        x_m[i : i + 1], ids_m[i : i + 1], ws_m[i : i + 1],
                        gqw, gsc, gqz, uqw, usc, uqz, dqw, dsc, dqz,
                    )
                    for i in range(4)
                ],
                dim=0,
            )
            self.assertTrue(torch.equal(my4, my1), f"int4_moe M=4 vs M=1 mismatch for {dtype_name}")

            gen = torch.Generator(device="cpu").manual_seed(42)
            q_bshd = (torch.randn((1, 4, 32, 128), generator=gen) * 0.5).to(dtype).cuda()
            q_attn = q_bshd.transpose(1, 2)  # Non-contiguous [B, Hq, M, D], matching Qwen3MoeAttention.
            k_cache = (torch.randn((1, 4, 256, 128), generator=gen) * 0.5).to(dtype).cuda()
            v_cache = (torch.randn((1, 4, 256, 128), generator=gen) * 0.5).to(dtype).cuda()
            scale = float(128**-0.5)
            for start_pos in (4, 15, 29, 30, 31, 32, 62):
                pos4 = torch.arange(start_pos, start_pos + 4, dtype=torch.int64, device="cuda")
                ay4 = gqa_attention_triton(q_attn, k_cache, v_cache, pos4, scale)
                ay1 = torch.cat(
                    [gqa_attention_triton(q_attn[:, :, i : i + 1, :], k_cache, v_cache, pos4[i : i + 1], scale) for i in range(4)],
                    dim=2,
                )
                self.assertTrue(
                    torch.equal(ay4, ay1),
                    f"gqa_attention M=4 vs M=1 mismatch for {dtype_name} start_pos={start_pos}",
                )

            q_r, k_r, qw_r, kw_r, cos, sin, eps = fused_qk_norm_rope_mod.inputs(
                f"1x4x32+4x128 {dtype_name}", "cuda", seed=42
            )
            qo4, ko4 = fused_qk_norm_rope_triton(q_r, k_r, qw_r, kw_r, cos, sin, eps)
            qo1 = torch.cat(
                [
                    fused_qk_norm_rope_triton(
                        q_r[:, i : i + 1], k_r[:, i : i + 1], qw_r, kw_r, cos[:, i : i + 1], sin[:, i : i + 1], eps
                    )[0]
                    for i in range(4)
                ],
                dim=1,
            )
            ko1 = torch.cat(
                [
                    fused_qk_norm_rope_triton(
                        q_r[:, i : i + 1], k_r[:, i : i + 1], qw_r, kw_r, cos[:, i : i + 1], sin[:, i : i + 1], eps
                    )[1]
                    for i in range(4)
                ],
                dim=1,
            )
            self.assertTrue(torch.equal(qo4, qo1), f"fused_qk_norm_rope Q mismatch for {dtype_name}")
            self.assertTrue(torch.equal(ko4, ko1), f"fused_qk_norm_rope K mismatch for {dtype_name}")

            x_n, res_n, w_n, eps_n = fused_add_rmsnorm_mod.inputs(f"1x4x2048 {dtype_name}", "cuda", seed=42)
            n4, h4 = fused_add_rmsnorm_triton(x_n, res_n, w_n, eps_n)
            n1 = torch.cat(
                [fused_add_rmsnorm_triton(x_n[:, i : i + 1], res_n[:, i : i + 1], w_n, eps_n)[0] for i in range(4)],
                dim=1,
            )
            h1 = torch.cat(
                [fused_add_rmsnorm_triton(x_n[:, i : i + 1], res_n[:, i : i + 1], w_n, eps_n)[1] for i in range(4)],
                dim=1,
            )
            self.assertTrue(torch.equal(n4, n1), f"fused_add_rmsnorm normed mismatch for {dtype_name}")
            self.assertTrue(torch.equal(h4, h1), f"fused_add_rmsnorm hidden mismatch for {dtype_name}")

            logits, top_k, renorm = moe_topk_softmax_mod.inputs(f"4x128 k=8 {dtype_name}", "cuda", seed=42)
            w4, id4 = moe_topk_softmax_triton(logits, top_k, renorm)
            w1 = torch.cat([moe_topk_softmax_triton(logits[i : i + 1], top_k, renorm)[0] for i in range(4)], dim=0)
            id1 = torch.cat([moe_topk_softmax_triton(logits[i : i + 1], top_k, renorm)[1] for i in range(4)], dim=0)
            self.assertTrue(torch.equal(w4, w1), f"moe_topk_softmax weights mismatch for {dtype_name}")
            self.assertTrue(torch.equal(id4, id1), f"moe_topk_softmax ids mismatch for {dtype_name}")

        # Verify fp32 fallback also stays bit-exact between M=4 and M=1.
        x32, qw32, sc32, qz32 = int4_linear_mod.inputs("4x256->128 g=128 float32", "cuda", seed=42)
        y4_32 = int4_linear_triton(x32, qw32, sc32, qz32)
        y1_32 = torch.cat([int4_linear_triton(x32[i : i + 1], qw32, sc32, qz32) for i in range(4)], dim=0)
        self.assertTrue(torch.equal(y4_32, y1_32), "int4_linear float32 M=4 vs M=1 mismatch")

    def test_compiled_verify_matches_decode_and_kv_cache(self) -> None:
        """Compiled CUDA-graphed paged-KV verify.pt2 (M=4) matches decode.pt2 (M=1) across mixed rejections."""
        ops_mod: Any = ops
        plan_cfg = plan_mod.Plan("cuda", {"triton": True})
        ext: Any = ops_mod.External()
        ext.plan = plan_cfg

        for dtype in (torch.float16, torch.bfloat16):
            with tempfile.TemporaryDirectory() as td:
                model_dir = tiny_qwen3_moe.write(os.path.join(td, "model"), dtype=dtype, quant_method="gptq", seed=21)
                art_dir = os.path.join(td, "artifact")
                cache_dir = os.path.join(td, "aoti")
                os.makedirs(cache_dir, exist_ok=True)
                _, binding = export_artifact(model_dir, art_dir, step_tokens=4)
                geom = paged_kv.PagedKVGeometry.from_binding(binding)

                with torch.no_grad(), ops_mod.bound(ext):
                    _, dec_run = _compile_graphed_program(art_dir, "decode.pt2", cache_dir, plan_cfg)
                    _, ver_run = _compile_graphed_program(art_dir, "verify.pt2", cache_dir, plan_cfg)

                    # Use runtime num_pages=10 (distinct from export example num_pages=4).
                    dec_pool = paged_kv.PagedKVPool(geom, num_pages=10, device="cuda")
                    ver_pool = paged_kv.PagedKVPool(geom, num_pages=10, device="cuda")
                    dec_sess = dec_pool.new_session()
                    ver_sess = ver_pool.new_session()
                    dec_pool.ensure_tokens(dec_sess, 4)
                    ver_pool.ensure_tokens(ver_sess, 4)

                    def _run_logits(
                        mod: torch.nn.Module,
                        ids: torch.Tensor,
                        positions: torch.Tensor,
                        pool: paged_kv.PagedKVPool,
                        sess: paged_kv.SessionPages,
                    ) -> torch.Tensor:
                        out: Any = mod(ids, positions, pool.k_pool, pool.v_pool, sess.block_table)
                        if isinstance(out, tuple):
                            return cast(torch.Tensor, cast(tuple[Any, ...], out)[0]).clone()
                        return cast(torch.Tensor, out).clone()

                    # Seed prompt KV cache identically through decode.pt2.
                    pos = 0
                    for tok in (3, 11, 27, 42):
                        _ = _run_logits(
                            dec_run,
                            torch.tensor([[tok]], dtype=torch.int64, device="cuda"),
                            torch.tensor([pos], dtype=torch.int64, device="cuda"),
                            dec_pool,
                            dec_sess,
                        )
                        pos += 1
                    ver_pool.k_pool.copy_(dec_pool.k_pool)
                    ver_pool.v_pool.copy_(dec_pool.v_pool)

                    # Exercise warmup, CUDA graph capture, and replays with mixed accept/reject counts
                    # growing across multiple 16-token pages without re-capturing CUDA graphs.
                    gen = torch.Generator(device="cpu").manual_seed(99)
                    cur_tok = 55
                    for n_acc in (2, 0, 3, 1, 2, 0, 1, 3, 3, 0, 2, 1, 2, 3, 1):
                        drafts = [int(torch.randint(0, 256, (1,), generator=gen).item()) for _ in range(3)]
                        ver_pool.ensure_tokens(ver_sess, pos + 4)
                        dec_pool.ensure_tokens(dec_sess, pos + n_acc + 1)
                        ver_ids = torch.tensor([[cur_tok] + drafts], dtype=torch.int64, device="cuda")
                        ver_pos = torch.arange(pos, pos + 4, dtype=torch.int64, device="cuda")
                        y_ver = _run_logits(ver_run, ver_ids, ver_pos, ver_pool, ver_sess)

                        dec_steps: list[torch.Tensor] = []
                        for i in range(n_acc + 1):
                            tok_i = cur_tok if i == 0 else drafts[i - 1]
                            y_step = _run_logits(
                                dec_run,
                                torch.tensor([[tok_i]], dtype=torch.int64, device="cuda"),
                                torch.tensor([pos + i], dtype=torch.int64, device="cuda"),
                                dec_pool,
                                dec_sess,
                            )
                            dec_steps.append(y_step)
                        y_dec = torch.cat(dec_steps, dim=1)

                        accepted_end = pos + n_acc + 1
                        for p in range(accepted_end):
                            blk = p // geom.page_size
                            off = p % geom.page_size
                            d_page = dec_sess.pages[blk]
                            v_page = ver_sess.pages[blk]
                            self.assertTrue(
                                torch.equal(dec_pool.k_pool[:, d_page, :, off, :], ver_pool.k_pool[:, v_page, :, off, :]),
                                f"{dtype} K cache mismatch at pos={p} acc={n_acc}",
                            )
                            self.assertTrue(
                                torch.equal(dec_pool.v_pool[:, d_page, :, off, :], ver_pool.v_pool[:, v_page, :, off, :]),
                                f"{dtype} V cache mismatch at pos={p} acc={n_acc}",
                            )
                        self.assertTrue(
                            torch.equal(y_ver[0, : n_acc + 1].argmax(dim=-1), y_dec[0].argmax(dim=-1)),
                            f"{dtype} greedy token mismatch at pos={pos} acc={n_acc}",
                        )
                        torch.testing.assert_close(
                            y_ver[:, : n_acc + 1, :].float(),
                            y_dec.float(),
                            rtol=1e-2,
                            atol=5e-3,
                        )
                        pos = accepted_end
                        cur_tok = int(y_dec[0, -1].argmax().item())

                    dec_seg: Any = getattr(dec_run, "submod_0")
                    ver_seg: Any = getattr(ver_run, "submod_0")
                    self.assertEqual(dec_seg.capture_count, 1)
                    self.assertEqual(ver_seg.capture_count, 1)

    def test_paged_kv_engine_gpu_parity_and_cuda_graph_no_recapture(self) -> None:
        """One exported artifact and one AOTI package match eager GPU across multi-page prefill, decode, prefix reuse, and CUDA graph capture."""
        with tempfile.TemporaryDirectory() as td:
            model_dir = tiny_qwen3_moe.write(os.path.join(td, "model"), dtype=torch.bfloat16, quant_method="gptq", seed=23)
            art_dir = os.path.join(td, "artifact")
            aoti_dir = os.path.join(td, "aoti")
            os.makedirs(aoti_dir, exist_ok=True)
            export_artifact(model_dir, art_dir)

            # Build a captured AOTI decode plan for submod_0 using gpu_triton paged KV kernels.
            plan_cfg = plan_mod.Plan("cuda", {"triton": True})
            gm_dec = engine_mod.load_dense_decode_artifact(art_dir, plan_cfg, device="cuda", load_weights=False)
            segs_mod: Any = segments
            split_dec, _ = cast(
                tuple[torch.fx.GraphModule, list[str]],
                segs_mod.decode_segments(gm_dec, plan_cfg, device="cuda"),
            )
            sub_dec = cast(torch.fx.GraphModule, getattr(split_dec, "submod_0"))
            call_node = next(n for n in split_dec.graph.nodes if n.op == "call_module" and n.target == "submod_0")
            reads: list[plan_pb2.Value] = []
            for arg in call_node.args:
                assert isinstance(arg, torch.fx.Node)
                if arg.op == "placeholder":
                    reads.append(plan_pb2.Value(name=arg.name, kind=plan_pb2.VALUE_KIND_STEP_INPUT))
                elif arg.op == "get_attr":
                    reads.append(
                        plan_pb2.Value(
                            name=str(arg.target),
                            kind=plan_pb2.VALUE_KIND_RESIDENT,
                            resident=str(arg.target),
                        )
                    )
            out_node = next(n for n in reversed(sub_dec.graph.nodes) if n.op == "output")
            raw_out: Any = out_node.args[0]
            out_nodes: list[torch.fx.Node] = (
                list(cast(tuple[torch.fx.Node, ...], raw_out))
                if isinstance(raw_out, (tuple, list))
                else [cast(torch.fx.Node, raw_out)]
            )
            writes = [
                plan_pb2.Value(name=n.name, kind=plan_pb2.VALUE_KIND_STEP_OUTPUT)
                for n in out_nodes
            ]
            pkg_key = "paged_decode_pkg"
            prog = plan_pb2.Program(
                name="decode",
                graph="decode.pt2",
                segments=[
                    plan_pb2.Segment(
                        name="submod_0",
                        run=plan_pb2.SEGMENT_RUN_CAPTURED,
                        package_key=pkg_key,
                        reads=reads,
                        writes=writes,
                    )
                ],
            )
            plan_file = plan_pb2.PlanFile(programs=[prog])
            compiled, failures = compile_package.compile_packages(
                art_dir,
                aoti_dir,
                [plan_pb2.Package(name="submod_0", key=pkg_key)],
                plan_cfg,
                "test-gpu",
                "test-sw",
                device="cuda",
                parallel_builds=1,
            )
            self.assertEqual(failures, [])
            self.assertEqual(len(compiled), 1)

            eager = _load_eager(model_dir, device="cuda")
            prompt1 = [(i * 11 + 3) % 256 for i in range(22)]  # Spans 2 pages (page_size=16).
            eager_t1, _ = _eager_greedy(eager, prompt1, 26, "cuda")  # Grows to 48 tokens (3 pages).
            prompt2 = prompt1 + eager_t1[:10] + [71, 73, 79, 83, 89, 97]  # Prefix reuse + suffix crossing page 3.
            eager_t2, _ = _eager_greedy(eager, prompt2, 18, "cuda")  # Grows to 56 tokens (4 pages).

            # Execute the SAME compiled AOTI package with two distinct runtime pool sizes (4 and 10 pages).
            with unittest.mock.patch.dict(os.environ, {"VXPU_AOTI_CACHE_DIR": aoti_dir}):
                for pool_pages in (4, 10):
                    with self.subTest(kv_pool_pages=pool_pages):
                        engine = Engine(
                            art_dir,
                            device="cuda",
                            plan=plan_file,
                            kv_pool_pages=pool_pages,
                        )
                        pool = engine.kv_pool
                        assert pool is not None
                        self.assertEqual(pool.num_pages, pool_pages)

                        sid = engine.new_session()
                        got_t1, _ = _engine_greedy(engine, sid, prompt1, 26)
                        self.assertEqual(got_t1, eager_t1)
                        self.assertEqual(pool.allocated_pages, 3)

                        got_t2, _ = _engine_greedy(engine, sid, prompt2, 18)
                        self.assertEqual(got_t2, eager_t2)
                        self.assertEqual(pool.allocated_pages, 4)

                        # Verify CUDA graph captured exactly once despite growing across 2 -> 3 -> 4 pages.
                        decode_split: Any = getattr(engine, "_decode_split")
                        seg: Any = getattr(decode_split.split, "submod_0")
                        self.assertEqual(seg.capture_count, 1)

                        # Verify reset and close return all pages and allow reuse without re-capturing.
                        engine.reset_session(sid)
                        self.assertEqual(pool.free_pages, pool_pages)
                        got_again, _ = _engine_greedy(engine, sid, prompt1, 26)
                        self.assertEqual(got_again, eager_t1)
                        self.assertEqual(seg.capture_count, 1)
                        engine.close_session(sid)
                        self.assertEqual(pool.free_pages, pool_pages)


if __name__ == "__main__":
    unittest.main()
