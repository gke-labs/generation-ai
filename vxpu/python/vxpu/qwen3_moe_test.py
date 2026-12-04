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

from . import lower, qwen3_moe, speculation
from .engine import Engine, SamplingParams
from .export import export_artifact
from .fixtures import tiny_qwen3_moe
from .rehydrate import repack_int4

_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.int32: "I32",
}


def _load_eager(model_dir: str, max_cache_len: int, device: str = "cpu") -> qwen3_moe.Qwen3MoeForCausalLM:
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
    model = qwen3_moe.Qwen3MoeForCausalLM(cfg, max_cache_len, tensors).eval()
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
    with torch.no_grad():
        qwen3_moe.set_experts_grouped(model, True)
        ids = torch.tensor([prompt], dtype=torch.long, device=device)
        pos = torch.arange(len(prompt), dtype=torch.long, device=device)
        logits = model(ids, pos)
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
            self.assertGreater(len(binding["state"]), 0)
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
                gqa_sites = [rec for _, rec, _, _ in sites if rec.op == "vxpu::gqa_attention"]
                self.assertEqual(len(swiglu_sites), 1, f"{graph_name}: expected 1 int4_moe_swiglu site")
                self.assertEqual(len(moe_sites), tiny_qwen3_moe.NUM_LAYERS - 1, f"{graph_name}: expected remaining layers to use int4_moe")
                self.assertEqual(len(gqa_sites), tiny_qwen3_moe.NUM_LAYERS, f"{graph_name}: expected every layer to use gqa_attention")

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
                        "vxpu::gqa_attention",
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


if __name__ == "__main__":
    unittest.main()
