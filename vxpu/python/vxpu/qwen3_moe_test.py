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
from typing import Any, cast

import safetensors.torch
import torch
import transformers

from . import aoti, engine as engine_mod, lower, ops, paged_kv, plan as plan_mod, plan_pb2, qwen3_moe, segments, speculation, testutil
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


def _load_eager(model_dir: str, max_cache_len: int = 0, device: str = "cpu") -> qwen3_moe.Qwen3MoeForCausalLM:
    """Loads a local Qwen3-MoE safetensors directory into an eager Qwen3MoeForCausalLM."""
    del max_cache_len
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
    """Runs greedy prefill + decode on an eager Qwen3MoeForCausalLM."""
    tokens: list[int] = []
    logits_list: list[torch.Tensor] = []
    cfg = model.config
    page_size = paged_kv.DEFAULT_PAGE_SIZE
    max_blocks = (cfg.max_position_embeddings + page_size - 1) // page_size
    num_pages = max(paged_kv.MIN_POOL_PAGES, (len(prompt) + max_new_tokens + page_size - 1) // page_size)
    k_pool = torch.zeros(
        cfg.num_hidden_layers, num_pages, cfg.num_key_value_heads, page_size, cfg.head_dim, dtype=cfg.dtype, device=device
    )
    v_pool = torch.zeros_like(k_pool)
    block_table = torch.full((1, max_blocks), -1, dtype=torch.int32, device=device)
    block_table[0, :num_pages] = torch.arange(num_pages, dtype=torch.int32, device=device)
    with torch.no_grad():
        qwen3_moe.set_experts_grouped(model, True)
        ids = torch.tensor([prompt], dtype=torch.long, device=device)
        pos = torch.arange(len(prompt), dtype=torch.long, device=device)
        logits = model(ids, pos, k_pool, v_pool, block_table)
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
                k_pool,
                v_pool,
                block_table,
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
            _, binding = export_artifact(model_dir, art_dir, max_cache_len=64)

            self.assertGreater(len(binding["bound"]), 0)
            self.assertGreater(len(binding["stacked"]), 0)
            self.assertEqual(binding["state"], [])
            self.assertIn("paged_kv", binding)
            self.assertEqual(binding["max_position_embeddings"], 1024)
            self.assertNotIn("quantization", binding)
            _assert_prefill_uses_grouped_mm_without_expert_gather(self, art_dir, tiny_qwen3_moe.NUM_LAYERS)

            eager = _load_eager(model_dir, max_cache_len=64, device="cpu")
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

            eager = _load_eager(model_dir, max_cache_len=64, device="cpu")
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
                kv_write_sites = [rec for _, rec, _, _ in sites if rec.op == "vxpu::paged_kv_write"]
                gqa_sites = [rec for _, rec, _, _ in sites if rec.op == "vxpu::paged_gqa_attention"]
                self.assertEqual(len(swiglu_sites), 1, f"{graph_name}: expected 1 int4_moe_swiglu site")
                self.assertEqual(len(moe_sites), tiny_qwen3_moe.NUM_LAYERS - 1, f"{graph_name}: expected remaining layers to use int4_moe")
                self.assertEqual(len(kv_write_sites), tiny_qwen3_moe.NUM_LAYERS, f"{graph_name}: expected every layer to use paged_kv_write")
                self.assertEqual(len(gqa_sites), tiny_qwen3_moe.NUM_LAYERS, f"{graph_name}: expected every layer to use paged_gqa_attention")

            eager = _load_eager(model_dir, max_cache_len=64, device="cpu")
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

                eager = _load_eager(model_dir, max_cache_len=64, device="cpu")
                eager_tokens, eager_logits = _eager_greedy(eager, prompt, 5, "cpu")
                engine = Engine(art_dir, device="cpu")
                eng_tokens, eng_logits = _engine_greedy(engine, engine.new_session(), prompt, 5)
                self.assertEqual(eng_tokens, eager_tokens)
                for got, want in zip(eng_logits, eager_logits):
                    torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

    def test_paged_kv_binding_lifecycle_and_exhaustion(self) -> None:
        """Verifies paged KV binding metadata, multi-page parity, prefix reuse, reset/close, and exhaustion."""
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = tiny_qwen3_moe.write(os.path.join(tmp, "model"), dtype=torch.bfloat16, seed=29)
            art_dir = os.path.join(tmp, "artifact")
            _, binding = export_artifact(model_dir, art_dir, max_cache_len=64)

            self.assertEqual(binding["state"], [])
            self.assertEqual(binding["max_position_embeddings"], 1024)
            self.assertEqual(binding["max_cache_len"], 1024)
            self.assertEqual(
                binding["paged_kv"],
                {
                    "page_size": paged_kv.DEFAULT_PAGE_SIZE,
                    "num_layers": tiny_qwen3_moe.NUM_LAYERS,
                    "num_kv_heads": 2,
                    "head_dim": 32,
                    "dtype": "bfloat16",
                    "max_blocks": 1024 // paged_kv.DEFAULT_PAGE_SIZE,
                },
            )

            decode_sites = lower.call_sites(torch.export.load(os.path.join(art_dir, "decode.pt2")).module())
            write_shapes = {rec.shapes for _, rec, _, _ in decode_sites if rec.op == "vxpu::paged_kv_write"}
            attn_shapes = {rec.shapes for _, rec, _, _ in decode_sites if rec.op == "vxpu::paged_gqa_attention"}
            self.assertEqual(write_shapes, {"1x1 hkv=2 d=32 ps=16 blocks=64"})
            self.assertEqual(attn_shapes, {"1x1 hq=4 hkv=2 d=32 ps=16 blocks=64"})

            eager = _load_eager(model_dir, device="cpu")
            # 22-token prompt crosses the 16-token page boundary during prefill; 14 decode tokens cross a third page.
            prompt_22 = [3 + (i * 7) % 100 for i in range(22)]
            eager_tokens, eager_logits = _eager_greedy(eager, prompt_22, 14, "cpu")

            plan_4 = plan_pb2.PlanFile(
                kv_page_pool=plan_pb2.KVPagePoolPlan(
                    num_pages=4,
                    page_size=paged_kv.DEFAULT_PAGE_SIZE,
                    max_concurrency=1,
                )
            )
            engine = Engine(art_dir, device="cpu", plan=plan_4)
            pool = engine._kv_pool  # pyright: ignore[reportPrivateUsage]
            assert pool is not None
            self.assertEqual(pool.num_pages, 4)
            self.assertEqual(pool.free_pages, 4)

            s1 = engine.new_session()
            eng_tokens, eng_logits = _engine_greedy(engine, s1, prompt_22, 14)
            self.assertEqual(eng_tokens, eager_tokens)
            for got, want in zip(eng_logits, eager_logits):
                torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)
            # 22 prompt + 13 decoded steps fed back = 35 cached tokens -> 3 pages used, 1 free.
            self.assertEqual(pool.free_pages, 1)

            # Prefix reuse + shortening: 28-token turn2 prompt trims the 3rd page and reuses 2 pages.
            turn2_prompt = prompt_22 + eng_tokens[:4] + [19, 23]
            eager_t2, _ = _eager_greedy(eager, turn2_prompt, 4, "cpu")
            eng_t2, _ = _engine_greedy(engine, s1, turn2_prompt, 4)
            self.assertEqual(eng_t2, eager_t2)
            # 28 prompt + 3 decoded steps = 31 cached tokens -> 2 pages used, 2 free.
            self.assertEqual(pool.free_pages, 2)

            # Second session prefilling > 2 pages fails cleanly with KVPoolExhaustedError without mutating free_pages.
            s2 = engine.new_session()
            prompt_35 = [3 + (i * 5) % 100 for i in range(35)]
            with self.assertRaises(paged_kv.KVPoolExhaustedError):
                _engine_greedy(engine, s2, prompt_35, 2)
            self.assertEqual(pool.free_pages, 2)

            # ExecuteChat maps KVPoolExhaustedError to gRPC RESOURCE_EXHAUSTED rather than INTERNAL.
            import grpc
            from . import server as server_mod, vxpu_pb2

            class _StubContext:
                def __init__(self) -> None:
                    self.code: Any = None
                    self.details: str = ""

                def set_code(self, code: Any) -> None:
                    self.code = code

                def set_details(self, details: str) -> None:
                    self.details = details

            class _ExhaustedChatEngine:
                def chat(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                    raise paged_kv.KVPoolExhaustedError("pool full")

            servicer: Any = server_mod.ExecutorServicer(device="cpu")
            servicer.engine = _ExhaustedChatEngine()
            chat_ctx = _StubContext()
            chat_req = vxpu_pb2.ExecuteChatRequest(
                request=vxpu_pb2.ChatRequest(session_id="s1", text="hi", max_new_tokens=4)
            )
            _ = servicer.ExecuteChat(chat_req, chat_ctx)
            self.assertEqual(chat_ctx.code, grpc.StatusCode.RESOURCE_EXHAUSTED)
            self.assertIn("pool full", chat_ctx.details)

            # Decode exhaustion stops cleanly with FINISH_REASON_CACHE_LIMIT once the remaining 2 pages fill (32 tokens).
            s2_prompt = [5 + (i * 3) % 100 for i in range(28)]
            gen_fn: Any = getattr(engine, "generate")
            chunks = cast(list[dict[str, Any]], list(gen_fn(s2, s2_prompt, 10, SamplingParams(do_sample=False))))
            done_chunk = chunks[-1]
            self.assertTrue(done_chunk["done"])
            self.assertEqual(done_chunk["finish_reason"], vxpu_pb2.FINISH_REASON_CACHE_LIMIT)
            self.assertEqual(done_chunk["generated"], 5)  # 28 prompt + 4 decode steps fill 32 slots + 1 final token
            self.assertEqual(pool.free_pages, 0)

            # Reset and close release all pages back to the pool for reuse.
            engine.reset_session(s1)
            self.assertEqual(pool.free_pages, 2)
            engine.close_session(s2)
            self.assertEqual(pool.free_pages, 4)

            eng_after_reuse, _ = _engine_greedy(engine, s1, prompt_22, 14)
            self.assertEqual(eng_after_reuse, eager_tokens)

            # Packages.path resolves segment_dynamic_shapes identically to Packages._build_all.
            import torch._inductor.config as inductor_config

            plan_cfg = plan_mod.Plan("cpu")
            gm = engine_mod.load_dense_decode_artifact(art_dir, plan_cfg, device="cpu", program_name="decode.pt2")
            decode_segments_fn: Any = getattr(segments, "decode_segments")
            split, _ = cast(tuple[torch.fx.GraphModule, list[str]], decode_segments_fn(gm, plan_cfg, device="cpu"))
            sub = cast(torch.fx.GraphModule, getattr(split, "submod_0"))
            example = aoti.example_args(split, "submod_0", sub, "cpu")
            resolved_dyn = aoti.segment_dynamic_shapes(sub)
            self.assertIsNotNone(resolved_dyn)
            cache_key_fn: Any = getattr(aoti, "cache_key")
            patch_fn: Any = getattr(inductor_config, "patch")
            with patch_fn(deterministic=True):
                expected_key = cast(str, cache_key_fn(sub, example, extra=repr(resolved_dyn)))
            pkgs = aoti.Packages(os.path.join(tmp, "aoti_keys"))
            seen_keys: list[str] = []

            def _fake_path(
                _sub: Any, _args: Any, extra: str, code: Any, dynamic_shapes: Any = None, name: Any = None
            ) -> str:
                del dynamic_shapes, name
                seen_keys.append(cast(str, cache_key_fn(_sub, _args, extra, code)))
                return ""

            setattr(pkgs, "_path", _fake_path)
            path_fn: Any = getattr(pkgs, "path")
            _ = path_fn(sub, example)
            self.assertEqual(seen_keys, [expected_key])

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
    key = program_name.replace(".", "_")
    pt2_path = os.path.join(cache_dir, f"{key}.pt2")
    aoti_mod.build_segment_package(sub, example, pt2_path)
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
        """Compiled CUDA-graphed verify.pt2 (M=4) matches decode.pt2 (M=1) across mixed rejections with paged KV."""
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
                _, binding = export_artifact(model_dir, art_dir, max_cache_len=128, step_tokens=4)
                spec = paged_kv.parse_paged_kv_spec(binding["paged_kv"])

                with torch.no_grad(), ops_mod.bound(ext):
                    _, dec_run = _compile_graphed_program(art_dir, "decode.pt2", cache_dir, plan_cfg)
                    _, ver_run = _compile_graphed_program(art_dir, "verify.pt2", cache_dir, plan_cfg)

                    # Use non-default pool size (10 pages, different from export's example 4) and non-trivial page order.
                    dec_pool = paged_kv.KVPagePool(spec, 10, "cuda")
                    ver_pool = paged_kv.KVPagePool(spec, 10, "cuda")
                    page_order = [7, 2, 9, 4, 1, 6]
                    dec_pool.bind(page_order)
                    ver_pool.bind(page_order)

                    def _run_logits(
                        mod: torch.nn.Module,
                        ids: torch.Tensor,
                        positions: torch.Tensor,
                        pool: paged_kv.KVPagePool,
                    ) -> torch.Tensor:
                        out: Any = mod(ids, positions, pool.k_pool, pool.v_pool, pool.block_table)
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
                        )
                        pos += 1
                    ver_pool.k_pool.copy_(dec_pool.k_pool)
                    ver_pool.v_pool.copy_(dec_pool.v_pool)

                    # Exercise warmup, CUDA graph capture, and replays with mixed accept/reject counts
                    # crossing multiple 16-token KV pages and the BLOCK_N=32 attention boundary.
                    gen = torch.Generator(device="cpu").manual_seed(99)
                    cur_tok = 55
                    ps = spec["page_size"]
                    for n_acc in (2, 0, 3, 1, 2, 0, 1, 3, 3, 0, 2, 1, 2, 3, 1):
                        drafts = [int(torch.randint(0, 256, (1,), generator=gen).item()) for _ in range(3)]
                        ver_ids = torch.tensor([[cur_tok] + drafts], dtype=torch.int64, device="cuda")
                        ver_pos = torch.arange(pos, pos + 4, dtype=torch.int64, device="cuda")
                        y_ver = _run_logits(ver_run, ver_ids, ver_pos, ver_pool)

                        dec_steps: list[torch.Tensor] = []
                        for i in range(n_acc + 1):
                            tok_i = cur_tok if i == 0 else drafts[i - 1]
                            y_step = _run_logits(
                                dec_run,
                                torch.tensor([[tok_i]], dtype=torch.int64, device="cuda"),
                                torch.tensor([pos + i], dtype=torch.int64, device="cuda"),
                                dec_pool,
                            )
                            dec_steps.append(y_step)
                        y_dec = torch.cat(dec_steps, dim=1)

                        accepted_end = pos + n_acc + 1
                        for t in range(accepted_end):
                            phys = page_order[t // ps]
                            slot = t % ps
                            self.assertTrue(
                                torch.equal(dec_pool.k_pool[:, phys, :, slot, :], ver_pool.k_pool[:, phys, :, slot, :]),
                                f"{dtype} k_pool mismatch at token={t} pos={pos} acc={n_acc}",
                            )
                            self.assertTrue(
                                torch.equal(dec_pool.v_pool[:, phys, :, slot, :], ver_pool.v_pool[:, phys, :, slot, :]),
                                f"{dtype} v_pool mismatch at token={t} pos={pos} acc={n_acc}",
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

    def test_paged_kv_gpu_parity_and_cuda_graph_growth(self) -> None:
        """One compiled AOTI CUDA-graph package matches eager qwen3_moe across multi-page prefill, decode, prefix reuse, and pool sizes."""
        with tempfile.TemporaryDirectory() as td:
            model_dir = tiny_qwen3_moe.write(os.path.join(td, "model"), dtype=torch.bfloat16, quant_method="gptq", seed=21)
            art_dir = os.path.join(td, "artifact")
            cache_dir = os.path.join(td, "aoti")
            os.makedirs(cache_dir, exist_ok=True)
            export_artifact(model_dir, art_dir)

            plan_cfg = plan_mod.Plan("cuda", {"triton": True})
            gm = engine_mod.load_dense_decode_artifact(art_dir, plan_cfg, device="cuda", program_name="decode.pt2")
            decode_segments_fn: Any = getattr(segments, "decode_segments")
            split, host = cast(tuple[torch.fx.GraphModule, list[str]], decode_segments_fn(gm, plan_cfg, device="cuda"))
            self.assertEqual(host, [])
            sub = cast(torch.fx.GraphModule, getattr(split, "submod_0"))
            example = aoti.example_args(split, "submod_0", sub, "cuda")
            pkg_key = "decode_paged_kv"
            aoti.build_segment_package(sub, example, os.path.join(cache_dir, f"{pkg_key}.pt2"))

            call_node = next(n for n in split.graph.nodes if n.op == "call_module" and n.target == "submod_0")
            reads: list[plan_pb2.Value] = []
            for arg in call_node.args:
                assert isinstance(arg, torch.fx.Node)
                if arg.op == "get_attr":
                    reads.append(
                        plan_pb2.Value(name=arg.name, kind=plan_pb2.VALUE_KIND_RESIDENT, resident=str(arg.target))
                    )
                else:
                    reads.append(plan_pb2.Value(name=str(arg.target), kind=plan_pb2.VALUE_KIND_STEP_INPUT))
            out_node = next(n for n in sub.graph.nodes if n.op == "output")
            out_arg = out_node.args[0]
            out_nodes: list[torch.fx.Node] = (
                list(cast(tuple[torch.fx.Node, ...], out_arg))
                if isinstance(out_arg, (tuple, list))
                else [cast(torch.fx.Node, out_arg)]
            )
            writes = [
                plan_pb2.Value(name=n.name, kind=plan_pb2.VALUE_KIND_STEP_OUTPUT)
                for n in out_nodes
            ]
            plan_file = plan_pb2.PlanFile(
                programs=[
                    plan_pb2.Program(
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
                ]
            )
            env_patch = {"VXPU_AOTI_CACHE_DIR": cache_dir}
            old_env = {k: os.environ.get(k) for k in env_patch}
            os.environ.update(env_patch)
            try:
                eager = _load_eager(model_dir, device="cuda")
                # 22-token prompt crosses 2 pages; 20 decode tokens cross a 3rd page (41 cached tokens).
                prompt = [3 + (i * 11) % 120 for i in range(22)]
                eager_tokens, _ = _eager_greedy(eager, prompt, 20, "cuda")

                # Run the SAME compiled AOTI package under two distinct GPU pool sizes (6 pages and 12 pages)
                # instructed via PlanFile.kv_page_pool.
                for pool_pages in (6, 12):
                    sized_plan = plan_pb2.PlanFile()
                    sized_plan.CopyFrom(plan_file)
                    sized_plan.kv_page_pool.CopyFrom(
                        plan_pb2.KVPagePoolPlan(
                            num_pages=pool_pages,
                            page_size=paged_kv.DEFAULT_PAGE_SIZE,
                        )
                    )
                    engine = Engine(
                        art_dir,
                        device="cuda",
                        plan=sized_plan,
                    )
                    pool = engine._kv_pool  # pyright: ignore[reportPrivateUsage]
                    assert pool is not None
                    self.assertEqual(pool.num_pages, pool_pages)
                    decode_split: Any = engine._decode_split  # pyright: ignore[reportPrivateUsage]
                    graphed_seg = cast(aoti.GraphedSegment, getattr(decode_split.split, "submod_0"))

                    s1 = engine.new_session()
                    eng_tokens, _ = _engine_greedy(engine, s1, prompt, 20)
                    self.assertEqual(eng_tokens, eager_tokens, f"pool_pages={pool_pages}: multi-page parity mismatch")
                    self.assertIsNotNone(graphed_seg.graph)
                    captured_graph_id = id(graphed_seg.graph)

                    # Follow-up turn reuses cached prefix and grows across another page boundary without re-capturing.
                    turn2_prompt = prompt + eng_tokens[:6] + [17, 29, 43]
                    eager_t2, _ = _eager_greedy(eager, turn2_prompt, 12, "cuda")
                    eng_t2, _ = _engine_greedy(engine, s1, turn2_prompt, 12)
                    self.assertEqual(eng_t2, eager_t2, f"pool_pages={pool_pages}: prefix reuse parity mismatch")
                    self.assertEqual(id(graphed_seg.graph), captured_graph_id, "CUDA graph re-captured during session growth")

                    # Switching to a second session reuses the same CUDA graph without re-capture.
                    s2 = engine.new_session()
                    eng_s2, _ = _engine_greedy(engine, s2, prompt[:18], 6)
                    eager_s2, _ = _eager_greedy(eager, prompt[:18], 6, "cuda")
                    self.assertEqual(eng_s2, eager_s2, f"pool_pages={pool_pages}: second session parity mismatch")
                    self.assertEqual(id(graphed_seg.graph), captured_graph_id, "CUDA graph re-captured on session switch")
                    engine.close_session(s2)
                    engine.close_session(s1)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
