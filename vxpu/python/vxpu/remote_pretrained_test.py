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

# pyright: strict

"""Unit tests for vxpu.remote_pretrained shard handle release."""

from __future__ import annotations

from collections.abc import Mapping
import gc
from typing import TYPE_CHECKING
import unittest
import weakref

if TYPE_CHECKING:
    import torch
    from . import remote_pretrained

try:
    import torch

    _has_torch = True
except ImportError:
    _has_torch = False

if _has_torch:
    from . import remote_pretrained


class _FakePretrainedSession:
    """Minimal PretrainedSession stub for testing _HydrationContext reference lifetimes."""

    def __init__(self, weights: Mapping[str, torch.Tensor]) -> None:
        self.device = torch.device("cpu")
        self._closed = False
        self._weights = dict(weights)
        self.flush_calls = 0

    @property
    def closed(self) -> bool:
        return self._closed

    def load_model_weights(self, artifact: str) -> Mapping[str, torch.Tensor]:
        del artifact
        weights = self._weights
        self._weights = {}
        return weights

    def flush_frees(self) -> object:
        self.flush_calls += 1
        return None


@unittest.skipUnless(_has_torch, "requires torch")
class TestRemotePretrainedRelease(unittest.TestCase):
    """Tests metadata caching and immediate tensor release on shard consumption."""

    def test_metadata_and_partial_slice_preserve_tensor(self) -> None:
        t = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        wref = weakref.ref(t)
        session = _FakePretrainedSession({"w": t})
        del t

        ctx = remote_pretrained._HydrationContext(session, "org/model", "main")  # pyright: ignore[reportPrivateUsage]
        try:
            stubs = ctx.stubs_for_files(["model.safetensors"])
            assert stubs is not None
            stub_open = remote_pretrained._make_stub_reader(  # pyright: ignore[reportPrivateUsage]
                lambda *_a, **_kw: self.fail("unexpected fallback"),
                as_dict=False,
            )
            with stub_open(stubs[0]) as sf:
                sl = sf.get_slice("w")
                self.assertEqual(sl.get_shape(), [3, 4])
                self.assertEqual(sl.get_dtype(), "F32")
                self.assertEqual(sl.device, torch.device("cpu"))
                partial = sl[0:2]
                self.assertEqual(list(partial.shape), [2, 4])
                del partial

                gc.collect()
                self.assertIsNotNone(wref())
                self.assertIsNotNone(sl._tensor)  # pyright: ignore[reportPrivateUsage]
                self.assertIn("w", sf._tensors)  # pyright: ignore[reportPrivateUsage]
                assert ctx.loaded is not None
                self.assertIn("w", ctx.loaded)
        finally:
            ctx.close(had_error=False)

    def test_full_slice_consumption_drops_all_references(self) -> None:
        for full_key in (Ellipsis, slice(None)):
            with self.subTest(key=full_key):
                t = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
                wref = weakref.ref(t)
                freed = False

                def _on_finalize() -> None:
                    nonlocal freed
                    freed = True

                weakref.finalize(t, _on_finalize)
                session = _FakePretrainedSession({"w": t})
                del t

                ctx = remote_pretrained._HydrationContext(session, "org/model", "main")  # pyright: ignore[reportPrivateUsage]
                try:
                    stubs = ctx.stubs_for_files(["model.safetensors"])
                    assert stubs is not None
                    stub_open = remote_pretrained._make_stub_reader(  # pyright: ignore[reportPrivateUsage]
                        lambda *_a, **_kw: self.fail("unexpected fallback"),
                        as_dict=False,
                    )
                    with stub_open(stubs[0]) as sf:
                        sl = sf.get_slice("w")
                        consumed = sl[full_key]
                        self.assertIsNone(sl._tensor)  # pyright: ignore[reportPrivateUsage]
                        self.assertNotIn("w", sf._tensors)  # pyright: ignore[reportPrivateUsage]
                        assert ctx.loaded is not None
                        self.assertNotIn("w", ctx.loaded)
                        # Cached metadata remains readable after consumption.
                        self.assertEqual(sl.get_shape(), [2, 4])
                        self.assertEqual(sl.get_dtype(), "BF16")
                        self.assertEqual(sl.device, torch.device("cpu"))
                        with self.assertRaises(RuntimeError):
                            _ = sl[...]
                        self.assertFalse(freed)

                        del consumed
                        gc.collect()
                        self.assertTrue(freed)
                        self.assertIsNone(wref())
                finally:
                    ctx.close(had_error=False)

    def test_get_tensor_and_load_file_drop_all_references(self) -> None:
        t1 = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        t2 = torch.arange(4, dtype=torch.float16).reshape(2, 2)
        wref1 = weakref.ref(t1)
        wref2 = weakref.ref(t2)
        session = _FakePretrainedSession({"a": t1, "b": t2})
        del t1, t2

        ctx = remote_pretrained._HydrationContext(session, "org/model", "main")  # pyright: ignore[reportPrivateUsage]
        try:
            stubs = ctx.stubs_for_files(["model.safetensors"])
            assert stubs is not None
            stub_open = remote_pretrained._make_stub_reader(  # pyright: ignore[reportPrivateUsage]
                lambda *_a, **_kw: self.fail("unexpected fallback"),
                as_dict=False,
            )
            stub_load = remote_pretrained._make_stub_reader(  # pyright: ignore[reportPrivateUsage]
                lambda *_a, **_kw: self.fail("unexpected fallback"),
                as_dict=True,
            )
            with stub_open(stubs[0]) as sf:
                a = sf.get_tensor("a")
                self.assertNotIn("a", sf._tensors)  # pyright: ignore[reportPrivateUsage]
                assert ctx.loaded is not None
                self.assertNotIn("a", ctx.loaded)
                self.assertIn("b", ctx.loaded)
                del a
                gc.collect()
                self.assertIsNone(wref1())
                self.assertIsNotNone(wref2())

            loaded_dict = stub_load(stubs[0])
            self.assertEqual(list(loaded_dict.keys()), ["b"])
            assert ctx.loaded is not None
            self.assertNotIn("b", ctx.loaded)
            del loaded_dict
            gc.collect()
            self.assertIsNone(wref2())
        finally:
            ctx.close(had_error=False)


if __name__ == "__main__":
    unittest.main()
