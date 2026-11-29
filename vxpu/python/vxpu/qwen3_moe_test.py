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

from . import hero_int4_moe, lower, qwen3_moe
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


def _assert_int4_dispatches_custom_ops(test: unittest.TestCase, art_dir: str, num_layers: int) -> None:
    """Asserts prefill.pt2 and decode.pt2 dispatch INT4, fused norm/RoPE, and MoE routing custom ops."""
    for graph_name in ("prefill.pt2", "decode.pt2"):
        prog = torch.export.load(os.path.join(art_dir, graph_name))
        sites = lower.call_sites(prog.module())
        lin_sites = [rec for _, rec, _, _ in sites if rec.op == "vxpu::int4_linear"]
        moe_sites = [rec for _, rec, _, _ in sites if rec.op == "vxpu::int4_moe"]
        add_norm_sites = [rec for _, rec, _, _ in sites if rec.op == "vxpu::fused_add_rmsnorm"]
        qk_rope_sites = [rec for _, rec, _, _ in sites if rec.op == "vxpu::fused_qk_norm_rope"]
        router_sites = [rec for _, rec, _, _ in sites if rec.op == "vxpu::moe_topk_softmax"]
        test.assertEqual(len(lin_sites), num_layers * 4, f"{graph_name}: expected 4 int4_linear sites per layer")
        test.assertEqual(len(moe_sites), num_layers, f"{graph_name}: expected 1 int4_moe site per layer")
        test.assertEqual(len(add_norm_sites), num_layers * 2, f"{graph_name}: expected 2 fused_add_rmsnorm sites per layer")
        test.assertEqual(len(qk_rope_sites), num_layers, f"{graph_name}: expected 1 fused_qk_norm_rope site per layer")
        test.assertEqual(len(router_sites), num_layers, f"{graph_name}: expected 1 moe_topk_softmax site per layer")


class Qwen3MoeAdapterTest(unittest.TestCase):
    """Verifies Qwen3-MoE export, Engine execution, INT4 layouts, and boundary isolation."""

    def test_bf16_export_and_engine_match_eager_and_transformers_cpu(self) -> None:
        """Verifies BF16 export + Engine matches both eager adapter and transformers on CPU."""
        self._verify_dense_variant(dtype=torch.bfloat16, device="cpu", check_transformers=True)

    def test_fp16_export_and_engine_match_eager_cpu(self) -> None:
        """Verifies FP16 export + Engine matches eager reference on CPU."""
        self._verify_dense_variant(dtype=torch.float16, device="cpu", check_transformers=False)

    def test_bf16_export_and_engine_match_eager_and_transformers_cuda(self) -> None:
        """Verifies BF16 export + Engine matches eager and transformers on CUDA when available."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self._verify_dense_variant(dtype=torch.bfloat16, device="cuda", check_transformers=True)

    def _verify_dense_variant(self, *, dtype: torch.dtype, device: str, check_transformers: bool) -> None:
        prompt = [3, 17, 42, 91, 128, 7]
        max_new = 6
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = tiny_qwen3_moe.write(os.path.join(tmp, "model"), dtype=dtype, seed=21)
            art_dir = os.path.join(tmp, "artifact")
            _, binding = export_artifact(model_dir, art_dir, max_cache_len=64)

            self.assertGreater(len(binding["bound"]), 0)
            self.assertGreater(len(binding["stacked"]), 0)
            self.assertGreater(len(binding["state"]), 0)
            self.assertNotIn("quantization", binding)
            _assert_prefill_uses_grouped_mm_without_expert_gather(self, art_dir, tiny_qwen3_moe.NUM_LAYERS)

            eager = _load_eager(model_dir, max_cache_len=64, device=device)
            eager_tokens, eager_logits = _eager_greedy(eager, prompt, max_new, device)

            engine = Engine(art_dir, device=device)
            sid = engine.new_session()
            eng_tokens, eng_logits = _engine_greedy(engine, sid, prompt, max_new)
            self.assertEqual(eng_tokens, eager_tokens)
            for got, want in zip(eng_logits, eager_logits):
                torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

            if check_transformers:
                tf_tokens = _transformers_greedy(model_dir, prompt, max_new, device)
                self.assertEqual(eng_tokens, tf_tokens)

            # Verify multi-turn suffix prefill reuses KV cache identically to fresh prompt.
            turn2_prompt = prompt + eng_tokens[:2] + [55, 66, 77]
            turn2_tokens, _ = _engine_greedy(engine, sid, turn2_prompt, 4)
            fresh_sid = engine.new_session()
            fresh_tokens, _ = _engine_greedy(engine, fresh_sid, turn2_prompt, 4)
            self.assertEqual(turn2_tokens, fresh_tokens)

    def test_int4_awq_export_and_engine_load_cleanly_cpu(self) -> None:
        """Verifies packed INT4 AWQ weights export, stay packed in binding, and match eager on CPU."""
        self._verify_int4_variant("awq", device="cpu")

    def test_int4_gptq_v1_and_v2_export_and_engine_load_cleanly_cpu(self) -> None:
        """Verifies packed INT4 GPTQ v1 (default) and v2 weights export and match eager on CPU."""
        self._verify_int4_variant("gptq", checkpoint_format="gptq", device="cpu")
        self._verify_int4_variant("gptq", checkpoint_format="gptq_v2", device="cpu")

    def test_int4_awq_and_gptq_cuda(self) -> None:
        """Verifies packed INT4 AWQ and GPTQ export + Engine match eager on CUDA when available."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self._verify_int4_variant("awq", device="cuda")
        self._verify_int4_variant("gptq", checkpoint_format="gptq", device="cuda")

    def _verify_int4_variant(self, quant_method: str, *, checkpoint_format: str = "gptq", device: str) -> None:
        prompt = [11, 22, 33, 44, 55]
        max_new = 6
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = tiny_qwen3_moe.write(
                os.path.join(tmp, f"model_{quant_method}_{checkpoint_format}"),
                dtype=torch.bfloat16,
                quant_method=quant_method,
                checkpoint_format=checkpoint_format,
                seed=31,
            )
            art_dir = os.path.join(tmp, f"artifact_{quant_method}_{checkpoint_format}")
            _, binding = export_artifact(model_dir, art_dir, max_cache_len=64)

            quant_meta = cast(dict[str, Any], binding["quantization"])
            self.assertEqual(quant_meta["quant_method"], quant_method)
            self.assertEqual(quant_meta["bits"], 4)
            self.assertEqual(quant_meta["group_size"], tiny_qwen3_moe.GROUP_SIZE)
            self.assertGreater(quant_meta["int4_modules"], 0)
            _assert_int4_dispatches_custom_ops(self, art_dir, tiny_qwen3_moe.NUM_LAYERS)

            # Packed int32 weights stay packed in bound and stacked tables (gate, up, down per layer).
            bound_qweights = [k for k in binding["bound"] if k.endswith(".qweight")]
            stacked_qweights = [k for k in binding["stacked"] if k.endswith("_qweight")]
            self.assertEqual(len(bound_qweights), tiny_qwen3_moe.NUM_LAYERS * 4)
            self.assertEqual(len(stacked_qweights), tiny_qwen3_moe.NUM_LAYERS * 3)
            for k in bound_qweights:
                self.assertEqual(binding["bound"][k]["dtype"], "I32")

            eager = _load_eager(model_dir, max_cache_len=64, device=device)
            eager_tokens, eager_logits = _eager_greedy(eager, prompt, max_new, device)

            engine = Engine(art_dir, device=device)
            sid = engine.new_session()
            eng_tokens, eng_logits = _engine_greedy(engine, sid, prompt, max_new)
            self.assertEqual(eng_tokens, eager_tokens)
            for got, want in zip(eng_logits, eager_logits):
                torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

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

    def test_active_decode_bytes_supports_num_experts_and_num_local_experts(self) -> None:
        """Verifies active_decode_bytes scales stacked experts identically under num_experts and num_local_experts."""
        tensors = {
            "model.embed_tokens.weight": {"shape": [256, 128], "dtype": "BF16"},
            "lm_head.weight": {"shape": [256, 128], "dtype": "BF16"},
            **{f"e{i}.gate": {"shape": [16, 64], "dtype": "I32"} for i in range(8)},
        }
        binding = {
            "bound": {
                "model.embed_tokens.weight": tensors["model.embed_tokens.weight"],
                "lm_head.weight": tensors["lm_head.weight"],
            },
            "stacked": {
                "model.layers.0.mlp.experts.gate_qweight": {
                    "parts": [[f"e{i}.gate"] for i in range(8)],
                    "cat_dim": 0,
                    "stack": True,
                }
            },
        }
        expected = 128 * 2 + (256 * 128 * 2) + 2 * (16 * 64 * 4)
        for key in ("num_experts", "num_local_experts"):
            with tempfile.TemporaryDirectory() as tmp:
                manifest = {"config": {key: 8, "num_experts_per_tok": 2}, "tensors": tensors}
                with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8") as f:
                    json.dump(manifest, f)
                with open(os.path.join(tmp, "binding.json"), "w", encoding="utf-8") as f:
                    json.dump(binding, f)
                self.assertEqual(hero_int4_moe.active_decode_bytes(tmp), expected, f"failed for config key {key!r}")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_int4_hero_journey_passthrough_vs_speed_cuda(self) -> None:
        """Verifies 4-bit tiny Qwen3-MoE pass-through vs --goal=speed with fused INT4 Triton + CUDA graph."""
        prompt = [11, 22, 33, 44, 55]
        with tempfile.TemporaryDirectory(prefix="vxpu-qwen3-hero-test-") as tmp:
            model_dir = tiny_qwen3_moe.write(
                os.path.join(tmp, "model_gptq_v2"),
                dtype=torch.bfloat16,
                quant_method="gptq",
                checkpoint_format="gptq_v2",
                seed=1,
            )
            report = hero_int4_moe.run_hero_journey(
                model_dir,
                prompt=prompt,
                max_new_tokens=16,
                max_cache_len=128,
                work_dir=os.path.join(tmp, "work"),
                device="cuda",
            )
            print("\n" + hero_int4_moe.format_report(report), flush=True)
            self.assertTrue(report.tokens_match, f"greedy tokens diverged: {report}")
            self.assertEqual(report.num_int4_linear, tiny_qwen3_moe.NUM_LAYERS * 4)
            self.assertEqual(report.num_int4_moe, tiny_qwen3_moe.NUM_LAYERS)
            self.assertEqual(report.segment_run, "SEGMENT_RUN_CAPTURED")
            self.assertEqual(report.explain_planned_sites, tiny_qwen3_moe.NUM_LAYERS * 10)
            self.assertEqual(report.explain_differing_sites, 0)
            self.assertEqual(report.explain_unmatched_sites, 0)
            self.assertGreater(report.passthrough_ms_per_tok, 0.0)
            self.assertGreater(report.optimized_ms_per_tok, 0.0)
            self.assertGreater(report.floor_fraction, 0.0)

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

    def test_handles_leaves_fp8_to_transformers_and_rejects_invalid_quant(self) -> None:
        """Verifies FP8 qwen3_moe stays on the fp8 path and invalid INT4 configs fail clearly."""
        self.assertTrue(qwen3_moe.handles({"config": {"model_type": "qwen3_moe"}}))
        self.assertTrue(
            qwen3_moe.handles({"config": {"model_type": "qwen3_moe", "quantization_config": {"quant_method": "awq"}}})
        )
        self.assertFalse(
            qwen3_moe.handles({"config": {"model_type": "qwen3_moe", "quantization_config": {"quant_method": "fp8"}}})
        )
        self.assertFalse(qwen3_moe.handles({"config": {"model_type": "llama"}}))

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

    def test_multishard_awq_gptq_and_prestacked_match_dequantized_reference(self) -> None:
        """Verifies multi-shard AWQ, GPTQ sym=True, and pre-stacked 3D experts match dequantized reference weights."""
        from . import manifest as vxpu_manifest

        prompt = [3, 11, 27, 42]
        cases: list[tuple[str, str, bool, bool, str]] = [
            ("awq", "", False, False, "hf"),
            ("gptq", "gptq", True, False, "hf"),
            ("awq", "", False, True, "hf"),
            ("gptq", "gptq", True, True, "canonical"),
        ]
        for quant_method, ckpt_fmt, sym, prestacked, style in cases:
            with self.subTest(quant=quant_method, sym=sym, prestacked=prestacked, style=style):
                with tempfile.TemporaryDirectory() as tmp:
                    model_dir = tiny_qwen3_moe.write(
                        os.path.join(tmp, "model"),
                        dtype=torch.bfloat16,
                        quant_method=quant_method,
                        checkpoint_format=ckpt_fmt or "gptq",
                        num_shards=3,
                        sym=sym,
                        prestacked_experts=prestacked,
                        prestacked_style=style,
                        seed=31,
                    )
                    self.assertTrue(os.path.isfile(os.path.join(model_dir, "model.safetensors.index.json")))
                    mf = vxpu_manifest.build_manifest(model_dir)
                    self.assertEqual(len(mf["files"]), 3)

                    # Load quantized checkpoint shard by shard.
                    loaded = qwen3_moe.load_checkpoint(model_dir, max_cache_len=32, device="cpu")
                    # Build a dequantized dense reference model directly from the raw shards.
                    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
                        raw_cfg = cast(dict[str, Any], json.load(f))
                    dense_cfg_raw = {k: v for k, v in raw_cfg.items() if k != "quantization_config"}
                    dense_cfg = qwen3_moe.config_from_dict(dense_cfg_raw)
                    dense_model = qwen3_moe.Qwen3MoeForCausalLM(dense_cfg, max_cache_len=32, tensors={}).eval()
                    load_file_fn: Any = getattr(safetensors.torch, "load_file")
                    raw_state: dict[str, torch.Tensor] = {}
                    for fname in sorted(os.listdir(model_dir)):
                        if fname.endswith(".safetensors"):
                            raw_state.update(cast(dict[str, torch.Tensor], load_file_fn(os.path.join(model_dir, fname))))
                    dense_state: dict[str, torch.Tensor] = {}
                    for name, tensor in raw_state.items():
                        if name.endswith((".qweight", ".qzeros", ".scales", ".g_idx", "_qweight", "_qzeros", "_scales")):
                            continue
                        dense_state[name] = tensor
                    for prefix_mod, mod in list(cast(Any, loaded.named_modules())):
                        if isinstance(mod, qwen3_moe.Int4Linear):
                            w_deq = qwen3_moe.unpack_int4(
                                raw_state[f"{prefix_mod}.qweight"],
                                raw_state[f"{prefix_mod}.scales"],
                                raw_state[f"{prefix_mod}.qzeros"],
                                quant_method,
                                ckpt_fmt or "gptq",
                            )
                            w_loaded = qwen3_moe.unpack_int4(mod.qweight, mod.scales, mod.qzeros, "gptq", "gptq_v2")
                            torch.testing.assert_close(w_loaded, w_deq, atol=0.0, rtol=0.0)
                            dense_state[f"{prefix_mod}.weight"] = w_deq.transpose(0, 1).to(dense_cfg.dtype)
                        elif isinstance(mod, qwen3_moe.Int4MoeExperts):
                            gates: list[torch.Tensor] = []
                            ups: list[torch.Tensor] = []
                            downs: list[torch.Tensor] = []
                            if prestacked:
                                for proj, stem, out_list in (
                                    ("gate_proj", "gate", gates),
                                    ("up_proj", "up", ups),
                                    ("down_proj", "down", downs),
                                ):
                                    k_base = f"{prefix_mod}.{proj}." if style == "hf" else f"{prefix_mod}.{stem}_"
                                    w_deq = qwen3_moe.unpack_int4(
                                        raw_state[f"{k_base}qweight"],
                                        raw_state[f"{k_base}scales"],
                                        raw_state[f"{k_base}qzeros"],
                                        quant_method,
                                        ckpt_fmt or "gptq",
                                    )
                                    w_loaded = qwen3_moe.unpack_int4(
                                        getattr(mod, f"{stem}_qweight"),
                                        getattr(mod, f"{stem}_scales"),
                                        getattr(mod, f"{stem}_qzeros"),
                                        "gptq",
                                        "gptq_v2",
                                    )
                                    torch.testing.assert_close(w_loaded, w_deq, atol=0.0, rtol=0.0)
                                    out_list.extend(list(w_deq.transpose(1, 2).to(dense_cfg.dtype).unbind(0)))
                            else:
                                for e in range(dense_cfg.num_experts):
                                    for proj, stem, out_list in (
                                        ("gate_proj", "gate", gates),
                                        ("up_proj", "up", ups),
                                        ("down_proj", "down", downs),
                                    ):
                                        ep = f"{prefix_mod}.{e}.{proj}"
                                        w_deq = qwen3_moe.unpack_int4(
                                            raw_state[f"{ep}.qweight"],
                                            raw_state[f"{ep}.scales"],
                                            raw_state[f"{ep}.qzeros"],
                                            quant_method,
                                            ckpt_fmt or "gptq",
                                        )
                                        w_loaded = qwen3_moe.unpack_int4(
                                            getattr(mod, f"{stem}_qweight")[e],
                                            getattr(mod, f"{stem}_scales")[e],
                                            getattr(mod, f"{stem}_qzeros")[e],
                                            "gptq",
                                            "gptq_v2",
                                        )
                                        torch.testing.assert_close(w_loaded, w_deq, atol=0.0, rtol=0.0)
                                        out_list.append(w_deq.transpose(0, 1).to(dense_cfg.dtype))
                            dense_state[f"{prefix_mod}.gate_up_proj"] = torch.stack(
                                [torch.cat((g, u), dim=0) for g, u in zip(gates, ups)], dim=0
                            )
                            dense_state[f"{prefix_mod}.down_proj"] = torch.stack(downs, dim=0)
                    _ = dense_model.load_state_dict(dense_state, strict=False)

                    loaded_tokens, loaded_logits = _eager_greedy(loaded, prompt, 4, "cpu")
                    ref_tokens, ref_logits = _eager_greedy(dense_model, prompt, 4, "cpu")
                    self.assertEqual(loaded_tokens, ref_tokens)
                    # Quantized kernels accumulate in fp32 while dense reference rounds weights to bf16.
                    torch.testing.assert_close(loaded_logits, ref_logits, atol=5e-2, rtol=5e-2)

                    # Export weightlessly and verify Engine matches shard-by-shard loaded model.
                    art_dir = os.path.join(tmp, "artifact")
                    export_artifact(model_dir, art_dir, max_cache_len=32)
                    engine = Engine(art_dir, device="cpu")
                    eng_tokens, eng_logits = _engine_greedy(engine, engine.new_session(), prompt, 4)
                    self.assertEqual(eng_tokens, loaded_tokens)
                    for step_eng, step_loaded in zip(eng_logits, loaded_logits):
                        torch.testing.assert_close(step_eng, step_loaded, atol=2e-2, rtol=2e-2)

                    # Deleting one referenced shard must fail fast in both manifest and load_checkpoint.
                    os.remove(os.path.join(model_dir, "model-00002-of-00003.safetensors"))
                    with self.assertRaises(FileNotFoundError):
                        vxpu_manifest.build_manifest(model_dir)
                    with self.assertRaises(FileNotFoundError):
                        qwen3_moe.load_checkpoint(model_dir, max_cache_len=32, device="cpu")

                    # Non-string or unhashable weight_map entries must raise ValueError rather than TypeError.
                    with open(os.path.join(model_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                        json.dump({"weight_map": {"model.norm.weight": ["bad-shard"]}}, f)
                    with self.assertRaises(ValueError):
                        vxpu_manifest.build_manifest(model_dir)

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
