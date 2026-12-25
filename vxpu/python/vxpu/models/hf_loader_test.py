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

"""Unit tests for unified load_pretrained and save_pretrained model helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import json
import os
import pathlib
import tempfile
from typing import Any, cast
import unittest
from unittest import mock
import weakref

import grpc
from safetensors import safe_open
import torch
import torch.nn as nn

from vxpu.models.hf_loader import load_pretrained, save_pretrained
from vxpu.models.qwen2_5 import Qwen2_5Config, Qwen2_5ForCausalLM
from vxpu.models.qwen4 import Qwen4Config, Qwen4ForCausalLM


def _init_weights(model: torch.nn.Module, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "A_log" in name:
                param.fill_(-1.0)
            elif param.ndim >= 2:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.05)


def _build_tiny_qwen2_5(*, tie_word_embeddings: bool = False, seed: int = 7) -> tuple[Qwen2_5ForCausalLM, dict[str, Any]]:
    cfg = Qwen2_5Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=tie_word_embeddings,
        dtype=torch.float32,
    )
    model = Qwen2_5ForCausalLM(cfg).eval()
    _init_weights(model, seed)
    raw_cfg: dict[str, Any] = {
        **asdict(cfg),
        "model_type": "qwen2",
        "eos_token_id": 120,
        "dtype": "float32",
    }
    return model, raw_cfg


def _build_tiny_qwen4(seed: int = 13) -> tuple[Qwen4ForCausalLM, dict[str, Any]]:
    cfg = Qwen4Config(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=("linear_attention", "full_attention"),
        linear_conv_kernel_dim=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=(),
        ple_embed_dim=32,
        eos_token_id=127,
        dtype=torch.float32,
    )
    model = Qwen4ForCausalLM(cfg).eval()
    _init_weights(model, seed)
    text_cfg: dict[str, Any] = {
        **asdict(cfg),
        "model_type": "qwen4_moe_text",
        "dtype": "float32",
    }
    raw_cfg: dict[str, Any] = {
        "model_type": "qwen4_moe",
        "text_config": text_cfg,
    }
    return model, raw_cfg


class _FakeRpcError(grpc.RpcError):
    def __init__(self, status_code: grpc.StatusCode, details: str = "error") -> None:
        super().__init__(details)
        self._code = status_code
        self._details = details

    def code(self) -> grpc.StatusCode:
        return self._code

    def details(self) -> str:
        return self._details


@dataclass(frozen=True)
class _FakeSavedArtifact:
    artifact: str
    tensor_count: int
    commit: str = "commit-1"
    digest: str = "sha256:abc"
    weights_bytes: int = 1024


class _FakeSession:
    def __init__(
        self,
        *,
        weights: Mapping[str, torch.Tensor] | None = None,
        load_error: BaseException | None = None,
        save_error: BaseException | None = None,
    ) -> None:
        self.device = torch.device("cpu")
        self._weights = dict(weights) if weights is not None else {}
        self._load_error = load_error
        self._save_error = save_error
        self.load_calls: list[str] = []
        self.saved_calls: list[tuple[str, dict[str, torch.Tensor], dict[str, bytes], dict[str, str]]] = []

    def load_model_weights(self, artifact: str) -> Mapping[str, torch.Tensor]:
        self.load_calls.append(artifact)
        if self._load_error is not None:
            raise self._load_error
        return dict(self._weights)

    def save_model_weights(
        self,
        artifact: str,
        tensors: Mapping[str, torch.Tensor],
        *,
        weights_filename: str = "model.safetensors",
        files: Mapping[str, bytes] | None = None,
        safetensors_metadata: Mapping[str, str] | None = None,
        annotations: Mapping[str, str] | None = None,
        base_artifact: str = "",
    ) -> _FakeSavedArtifact:
        del weights_filename, annotations, base_artifact
        if self._save_error is not None:
            raise self._save_error
        self.saved_calls.append((
            artifact,
            dict(tensors),
            dict(files or {}),
            dict(safetensors_metadata or {}),
        ))
        return _FakeSavedArtifact(artifact=artifact, tensor_count=len(tensors))


class _FakeTokenizer:
    def save_pretrained(self, save_directory: str) -> None:
        with open(os.path.join(save_directory, "tokenizer.json"), "w", encoding="utf-8") as f:
            json.dump({"version": "1.0"}, f)
        with open(os.path.join(save_directory, "tokenizer_config.json"), "w", encoding="utf-8") as f:
            json.dump({"eos_token": "<|im_end|>"}, f)


class HfLoaderPretrainedTest(unittest.TestCase):
    def _assert_models_match(self, orig: nn.Module, loaded: nn.Module, prompt: torch.Tensor) -> None:
        orig_state = orig.state_dict()
        loaded_state = loaded.state_dict()
        self.assertEqual(set(orig_state.keys()), set(loaded_state.keys()))
        for key, expected in orig_state.items():
            self.assertTrue(torch.equal(loaded_state[key], expected), f"Weight mismatch for {key!r}")
        with torch.no_grad():
            expected_logits = cast(torch.Tensor, orig(prompt))
            got_logits = cast(torch.Tensor, loaded(prompt))
        self.assertTrue(torch.isfinite(got_logits).all())
        torch.testing.assert_close(got_logits, expected_logits, rtol=0.0, atol=1e-6)

    def test_auto_dispatch_qwen2_and_qwen4(self) -> None:
        q2_model, q2_cfg = _build_tiny_qwen2_5(tie_word_embeddings=False, seed=3)
        q4_model, q4_cfg = _build_tiny_qwen4(seed=5)
        prompt = torch.tensor([[1, 7, 19, 42]], dtype=torch.long)

        with tempfile.TemporaryDirectory() as tmp:
            q2_dir = os.path.join(tmp, "qwen2")
            q4_dir = os.path.join(tmp, "qwen4")
            save_pretrained(
                q2_model,
                q2_dir,
                raw_config=q2_cfg,
                files={"generation_config.json": json.dumps({"eos_token_id": [120, 121]}).encode("utf-8")},
            )
            save_pretrained(q4_model, q4_dir, raw_config=q4_cfg)

            loaded_q2 = load_pretrained(q2_dir, device="cpu", dtype=torch.float32)
            self.assertIsInstance(loaded_q2.model, Qwen2_5ForCausalLM)
            self.assertEqual(loaded_q2.config, q2_model.config)
            self.assertEqual(loaded_q2.model_type, "qwen2")
            self.assertEqual(loaded_q2.eos_token_ids, (120, 121))
            self.assertEqual(loaded_q2.load_source, "safetensors")
            self.assertIn("config.json", loaded_q2.config_files)
            self.assertIn("generation_config.json", loaded_q2.config_files)
            self._assert_models_match(q2_model, loaded_q2.model, prompt)

            loaded_q4 = load_pretrained(q4_dir, device="cpu", dtype=torch.float32)
            self.assertIsInstance(loaded_q4.model, Qwen4ForCausalLM)
            self.assertEqual(loaded_q4.config, q4_model.config)
            self.assertEqual(loaded_q4.model_type, "qwen4_moe")
            self.assertEqual(loaded_q4.eos_token_ids, (127,))
            self.assertEqual(loaded_q4.load_source, "safetensors")
            self._assert_models_match(q4_model, loaded_q4.model, prompt)

            bad_dir = os.path.join(tmp, "unsupported")
            os.makedirs(bad_dir)
            with open(os.path.join(bad_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model_type": "unknown_model"}, f)
            with self.assertRaisesRegex(ValueError, "Unsupported model_type 'unknown_model'"):
                load_pretrained(bad_dir, device="cpu")

    def test_modelstore_load_and_fallback_to_safetensors(self) -> None:
        model, raw_cfg = _build_tiny_qwen2_5(tie_word_embeddings=True, seed=9)
        prompt = torch.tensor([[2, 11, 29]], dtype=torch.long)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = os.path.join(tmp, "ckpt")
            save_pretrained(
                model,
                ckpt_dir,
                raw_config=raw_cfg,
                files={"generation_config.json": json.dumps({"eos_token_id": [120, 125]}).encode("utf-8")},
            )

            # 1. Direct modelstore hydration with raw_config avoids HF Hub calls.
            store_weights = {
                name: tensor.detach().clone()
                for name, tensor in model.state_dict().items()
                if name != "lm_head.weight"
            }
            ok_session = _FakeSession(weights=store_weights)
            loaded_ms = load_pretrained(
                "local/tiny-qwen2:main",
                session=ok_session,
                dtype=torch.float32,
                raw_config=raw_cfg,
            )
            self.assertEqual(loaded_ms.load_source, "modelstore")
            self.assertEqual(ok_session.load_calls, ["local/tiny-qwen2:main"])
            loaded_q2 = cast(Qwen2_5ForCausalLM, loaded_ms.model)
            self.assertIs(loaded_q2.lm_head.weight, loaded_q2.model.embed_tokens.weight)
            self._assert_models_match(model, loaded_q2, prompt)

            # 2. Fallback gRPC error falls back cleanly to HF Hub snapshot safetensors.
            fallback_session = _FakeSession(
                load_error=_FakeRpcError(grpc.StatusCode.FAILED_PRECONDITION, "modelstore not configured")
            )

            def fake_hub_download(repo_id: str, filename: str, revision: str | None = None) -> str:
                del repo_id, revision
                return os.path.join(ckpt_dir, filename)

            with (
                mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_hub_download),
                mock.patch("huggingface_hub.snapshot_download", return_value=ckpt_dir) as snap_mock,
            ):
                loaded_fb = load_pretrained("org/tiny-qwen2", session=fallback_session, dtype=torch.float32)
            self.assertEqual(loaded_fb.load_source, "safetensors")
            self.assertEqual(fallback_session.load_calls, ["org/tiny-qwen2"])
            self.assertEqual(loaded_fb.eos_token_ids, (120, 125))
            snap_mock.assert_called_once()
            self._assert_models_match(model, loaded_fb.model, prompt)

            # 3. Non-fallback gRPC errors propagate instead of falling back.
            timeout_session = _FakeSession(
                load_error=_FakeRpcError(grpc.StatusCode.DEADLINE_EXCEEDED, "rpc timeout")
            )
            with self.assertRaises(_FakeRpcError):
                load_pretrained(
                    "org/tiny-qwen2:main",
                    session=timeout_session,
                    dtype=torch.float32,
                    raw_config=raw_cfg,
                )

    def test_save_pretrained_tied_embeddings_round_trip_and_modelstore_fallback(self) -> None:
        model, raw_cfg = _build_tiny_qwen2_5(tie_word_embeddings=True, seed=17)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        prompt = torch.tensor([[4, 8, 15, 16]], dtype=torch.long)
        tokenizer = _FakeTokenizer()

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Local save strips lm_head.weight, bundles metadata, and round-trips cleanly.
            local_dir = os.path.join(tmp, "tied_local")
            saved_local = save_pretrained(
                model,
                local_dir,
                raw_config=raw_cfg,
                tokenizer=tokenizer,
                files={"generation_config.json": json.dumps({"eos_token_id": 122}).encode("utf-8")},
                safetensors_metadata={"base_model": "org/tiny-qwen2"},
            )
            self.assertEqual(saved_local.save_source, "safetensors")
            self.assertEqual(saved_local.target, local_dir)
            self.assertGreater(saved_local.weights_bytes, 0)
            self.assertTrue(os.path.isfile(os.path.join(local_dir, "tokenizer.json")))
            self.assertTrue(os.path.isfile(os.path.join(local_dir, "config.json")))
            self.assertTrue(os.path.isfile(os.path.join(local_dir, "generation_config.json")))

            with cast(Any, safe_open(os.path.join(local_dir, "model.safetensors"), framework="pt", device="cpu")) as f:
                saved_keys: set[str] = set(cast(list[str], f.keys()))
                st_meta = cast(dict[str, str], f.metadata())
            self.assertNotIn("lm_head.weight", saved_keys)
            self.assertIn("model.embed_tokens.weight", saved_keys)
            self.assertEqual(st_meta.get("format"), "pt")
            self.assertEqual(st_meta.get("base_model"), "org/tiny-qwen2")

            reloaded = load_pretrained(local_dir, device="cpu", dtype=torch.float32)
            reloaded_q2 = cast(Qwen2_5ForCausalLM, reloaded.model)
            self.assertIs(reloaded_q2.lm_head.weight, reloaded_q2.model.embed_tokens.weight)
            self.assertEqual(reloaded.eos_token_ids, (120, 122))
            self._assert_models_match(model, reloaded_q2, prompt)

            # 2. Save without raw_config infers config.json from model.config and reloads cleanly.
            inferred_dir = os.path.join(tmp, "inferred_cfg")
            save_pretrained(model, inferred_dir)
            reloaded_inferred = load_pretrained(inferred_dir, device="cpu", dtype=torch.float32)
            self._assert_models_match(model, reloaded_inferred.model, prompt)

            # 3. Session save publishes to modelstore with lm_head.weight stripped and metadata bundled.
            ok_session = _FakeSession()
            saved_ms = save_pretrained(
                model,
                "local/tiny-qwen2-ft:main",
                session=ok_session,
                tokenizer=tokenizer,
                files=reloaded.config_files,
                safetensors_metadata={"stage": "grpo"},
            )
            self.assertEqual(saved_ms.save_source, "modelstore")
            self.assertEqual(saved_ms.target, "local/tiny-qwen2-ft:main")
            self.assertEqual(len(ok_session.saved_calls), 1)
            artifact_arg, tensors_arg, files_arg, meta_arg = ok_session.saved_calls[0]
            self.assertEqual(artifact_arg, "local/tiny-qwen2-ft:main")
            self.assertNotIn("lm_head.weight", tensors_arg)
            self.assertIn("model.embed_tokens.weight", tensors_arg)
            self.assertIn("config.json", files_arg)
            self.assertIn("generation_config.json", files_arg)
            self.assertIn("tokenizer.json", files_arg)
            self.assertEqual(meta_arg.get("format"), "pt")
            self.assertEqual(meta_arg.get("stage"), "grpo")

            # 4. Fallback gRPC error on save writes to local_fallback_dir and reloads cleanly.
            fb_dir = os.path.join(tmp, "fallback_save")
            fb_session = _FakeSession(
                save_error=_FakeRpcError(grpc.StatusCode.UNIMPLEMENTED, "save unavailable")
            )
            saved_fb = save_pretrained(
                model,
                "local/tiny-qwen2-ft:main",
                session=fb_session,
                local_fallback_dir=fb_dir,
                files=reloaded.config_files,
            )
            self.assertEqual(saved_fb.save_source, "safetensors")
            self.assertEqual(saved_fb.target, fb_dir)
            reloaded_fb = load_pretrained(saved_fb.target, device="cpu", dtype=torch.float32)
            self._assert_models_match(model, reloaded_fb.model, prompt)

            # 5. Non-fallback gRPC error on save propagates.
            err_session = _FakeSession(save_error=_FakeRpcError(grpc.StatusCode.INTERNAL, "boom"))
            with self.assertRaises(_FakeRpcError):
                save_pretrained(model, "local/tiny-qwen2-ft:main", session=err_session)

    def test_tied_weights_without_config_flag_and_path_validation(self) -> None:
        class _PlainTiedModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                embed = nn.Embedding(16, 8)
                self.model.embed_tokens = embed
                self.lm_head = nn.Linear(8, 16, bias=False)
                self.lm_head.weight = embed.weight

        plain = _PlainTiedModel()
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Tied weights without model.config or raw_config still drop lm_head.weight.
            out_dir = os.path.join(tmp, "plain_tied")
            save_pretrained(plain, out_dir)
            with cast(Any, safe_open(os.path.join(out_dir, "model.safetensors"), framework="pt", device="cpu")) as f:
                saved_keys: set[str] = set(cast(list[str], f.keys()))
            self.assertNotIn("lm_head.weight", saved_keys)
            self.assertIn("model.embed_tokens.weight", saved_keys)

            # 2. Invalid relative paths fail atomically before creating directories or calling session.
            sess = _FakeSession()
            for bad_rel in ("", ".", "./", "a/..", "../escape", "/abs.json"):
                bad_dir = os.path.join(tmp, f"bad_file_{abs(hash(bad_rel))}")
                with self.assertRaises(ValueError):
                    save_pretrained(plain, bad_dir, files={"ok.json": b"{}", bad_rel: b"x"})
                self.assertFalse(os.path.exists(bad_dir))
                with self.assertRaises(ValueError):
                    save_pretrained(plain, bad_dir, weights_filename=bad_rel)
                self.assertFalse(os.path.exists(bad_dir))
                with self.assertRaises(ValueError):
                    save_pretrained(plain, "org/model:v1", session=sess, files={bad_rel: b"x"})
            self.assertEqual(sess.saved_calls, [])

    def test_missing_local_path_tilde_expansion_and_malformed_hub_json(self) -> None:
        model, raw_cfg = _build_tiny_qwen2_5(tie_word_embeddings=True, seed=29)
        prompt = torch.tensor([[1, 3, 5]], dtype=torch.long)

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Missing local paths raise FileNotFoundError without calling Hub or modelstore.
            sess = _FakeSession()
            with mock.patch("huggingface_hub.hf_hub_download") as hub_mock:
                for missing in (
                    os.path.join(tmp, "does_not_exist"),
                    "./does_not_exist_vxpu_ckpt",
                    pathlib.Path(tmp) / "missing_path_obj",
                    "~/does_not_exist_tilde_ckpt",
                ):
                    with self.assertRaises(FileNotFoundError):
                        load_pretrained(missing, device="cpu")
                    with self.assertRaises(FileNotFoundError):
                        load_pretrained(missing, session=sess, raw_config=raw_cfg)
            self.assertEqual(sess.load_calls, [])
            hub_mock.assert_not_called()

            # 2. Tilde paths expand consistently on save, load, and local_fallback_dir.
            with mock.patch.dict(os.environ, {"HOME": tmp}):
                saved = save_pretrained(model, "~/tilde_ckpt", session=sess, raw_config=raw_cfg)
                self.assertEqual(saved.save_source, "safetensors")
                self.assertEqual(saved.target, os.path.join(tmp, "tilde_ckpt"))
                self.assertEqual(sess.saved_calls, [])
                loaded = load_pretrained("~/tilde_ckpt", device="cpu", dtype=torch.float32)
                self._assert_models_match(model, loaded.model, prompt)

                fb_sess = _FakeSession(save_error=_FakeRpcError(grpc.StatusCode.UNIMPLEMENTED, "off"))
                saved_fb = save_pretrained(
                    model, "local/tilde-fb:main", session=fb_sess, local_fallback_dir="~/tilde_fb", raw_config=raw_cfg
                )
                self.assertEqual(saved_fb.target, os.path.join(tmp, "tilde_fb"))
                self.assertTrue(os.path.isfile(os.path.join(tmp, "tilde_fb", "model.safetensors")))

            # 3. Malformed Hub generation_config.json raises JSONDecodeError instead of being swallowed.
            bad_hub_dir = os.path.join(tmp, "bad_hub")
            save_pretrained(model, bad_hub_dir, raw_config=raw_cfg)
            with open(os.path.join(bad_hub_dir, "generation_config.json"), "w", encoding="utf-8") as f:
                f.write("{invalid json")

            def fake_hub_download(repo_id: str, filename: str, revision: str | None = None) -> str:
                del repo_id, revision
                return os.path.join(bad_hub_dir, filename)

            with mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_hub_download):
                with self.assertRaises(json.JSONDecodeError):
                    load_pretrained("org/bad-gen-config", device="cpu")

            # 4. Modelstore load does not pin the raw weights mapping across loader_fn.
            class _TrackableWeights(dict[str, torch.Tensor]):
                pass

            raw_weights: list[_TrackableWeights] = [
                _TrackableWeights({
                    name: tensor.detach().clone()
                    for name, tensor in model.state_dict().items()
                    if name != "lm_head.weight"
                })
            ]
            weak_weights = weakref.ref(raw_weights[0])
            ms_sess = _FakeSession()

            def load_weights_once(artifact: str) -> Mapping[str, torch.Tensor]:
                ms_sess.load_calls.append(artifact)
                return raw_weights.pop()

            was_freed_during_load = False

            def spy_loader(
                path_or_tensors: object, *, config: object, device: torch.device, dtype: torch.dtype | None
            ) -> nn.Module:
                nonlocal was_freed_during_load
                del config, device, dtype, path_or_tensors
                was_freed_during_load = weak_weights() is None
                return model

            with (
                mock.patch.object(ms_sess, "load_model_weights", new=load_weights_once),
                mock.patch("vxpu.models.qwen2_5.load_qwen2_5_from_hf", new=spy_loader),
            ):
                load_pretrained("local/release-check:main", session=ms_sess, raw_config=raw_cfg)
            self.assertTrue(was_freed_during_load)


if __name__ == "__main__":
    unittest.main()
