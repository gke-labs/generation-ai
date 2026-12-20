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

"""Unit tests for the prototype TorchTPU (torch_tpu) executor backend."""

from collections.abc import Callable
from concurrent import futures
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import types
from typing import Any, cast
import unittest
from unittest import mock

import grpc
import torch

from . import (
    plan,
    plan_pb2,
    remote,
    segments,
    server,
    torchtpu_runtime,
    vxpu_pb2,
    worker_memory,
    worker_pb2,
    worker_pb2_grpc,
    worker_server,
    xla_runtime,
)


@dataclass(frozen=True)
class _FakeTpuDevice:
    """Minimal torch.device stand-in for testing 'tpu:N' on CPU-only hosts."""

    index: int | None = 0
    type: str = "tpu"

    def __str__(self) -> str:
        return f"tpu:{self.index}" if self.index is not None else "tpu"


class _FakeTpuTensor(torch.Tensor):
    """CPU-backed tensor subclass reporting a fake 'tpu:N' device for unit tests."""

    _inner: torch.Tensor
    _fake_device: _FakeTpuDevice

    @staticmethod
    def __new__(cls: type["_FakeTpuTensor"], data: torch.Tensor, dev: _FakeTpuDevice) -> "_FakeTpuTensor":
        t = torch.Tensor._make_wrapper_subclass(  # pyright: ignore[reportAttributeAccessIssue]
            cls,
            data.size(),
            strides=data.stride(),
            dtype=data.dtype,
            device=torch.device("cpu"),
            requires_grad=False,
        )
        t._inner = data
        t._fake_device = dev
        return t

    @property
    def device(self) -> torch.device:  # pyright: ignore[reportIncompatibleVariableOverride]
        return cast(torch.device, self._fake_device)

    def detach(self) -> "_FakeTpuTensor":
        return _FakeTpuTensor(self._inner.detach(), self._fake_device)

    def to(self, *args: object, **kwargs: object) -> torch.Tensor:  # pyright: ignore[reportIncompatibleMethodOverride]
        dev = kwargs.get("device", args[0] if args else None)
        if dev is not None and str(dev).startswith("cpu"):
            return self._inner.detach().clone()
        return self

    @classmethod
    def __torch_dispatch__(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls,
        func: Any,
        types_: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        del types_
        kw = dict(kwargs or {})
        if func is torch.ops.aten._to_copy.default:
            target = kw.get("device")
            src = args[0]
            assert isinstance(src, _FakeTpuTensor)
            if isinstance(target, torch.device) and target.type == "cpu":
                return src._inner.detach().clone()
        unwrapped_args = tuple(a._inner if isinstance(a, _FakeTpuTensor) else a for a in args)
        unwrapped_kw = {k: (v._inner if isinstance(v, _FakeTpuTensor) else v) for k, v in kw.items()}
        out = func(*unwrapped_args, **unwrapped_kw)
        if isinstance(out, torch.Tensor):
            return _FakeTpuTensor(out, _FakeTpuDevice(0))
        return out


class _StubTorchTPUServicer(worker_server.TensorWorkerServicer):
    """CPU-backed TensorWorkerServicer that reports device='tpu:0' like a TorchTPU worker."""

    def __init__(self) -> None:
        super().__init__(default_device="cpu")
        self.requested_devices: list[str] = []
        self.sync_waits: list[bool] = []
        self.define_compile_flags: list[bool] = []

    def CreateSession(
        self,
        request: worker_pb2.CreateSessionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.CreateSessionResponse:
        self.requested_devices.append(request.device)
        cpu_req = worker_pb2.CreateSessionRequest(device="cpu", model=request.model)
        resp = super().CreateSession(cpu_req, context)
        return worker_pb2.CreateSessionResponse(session_id=resp.session_id, device="tpu:0")

    def Sync(
        self,
        request: worker_pb2.SyncRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.SyncResponse:
        self.sync_waits.append(bool(request.wait))
        return super().Sync(request, context)

    def DefineFunction(
        self,
        request: worker_pb2.DefineFunctionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.DefineFunctionResponse:
        self.define_compile_flags.append(bool(request.compile))
        return super().DefineFunction(request, context)


def _reset_torchtpu_cache_state() -> None:
    torchtpu_runtime._cache_state = None  # pyright: ignore[reportPrivateUsage]


class TorchTPURuntimeTest(unittest.TestCase):
    def setUp(self) -> None:
        _reset_torchtpu_cache_state()

    def tearDown(self) -> None:
        _reset_torchtpu_cache_state()

    def test_detection_and_device_name_helpers(self) -> None:
        self.assertTrue(torchtpu_runtime.is_tpu_device_name("tpu"))
        self.assertTrue(torchtpu_runtime.is_tpu_device_name(" TPU:2 "))
        self.assertFalse(torchtpu_runtime.is_tpu_device_name("xla"))
        self.assertFalse(torchtpu_runtime.is_tpu_device_name("xla:0"))
        self.assertFalse(torchtpu_runtime.is_tpu_device_name("cuda:0"))
        self.assertFalse(torchtpu_runtime.is_tpu_device_name("cpu"))

        self.assertIsNone(torchtpu_runtime.parse_tpu_device_index("tpu"))
        self.assertEqual(torchtpu_runtime.parse_tpu_device_index("tpu:3"), 3)
        self.assertEqual(torchtpu_runtime.format_tpu_device_name(""), "tpu:0")
        self.assertEqual(torchtpu_runtime.format_tpu_device_name("tpu"), "tpu:0")
        self.assertEqual(torchtpu_runtime.format_tpu_device_name("tpu:2"), "tpu:2")
        with self.assertRaisesRegex(ValueError, "non-negative"):
            torchtpu_runtime.parse_tpu_device_index("tpu:-1")
        with self.assertRaisesRegex(ValueError, "invalid index"):
            torchtpu_runtime.parse_tpu_device_index("tpu:abc")

        with mock.patch("importlib.util.find_spec", return_value=None):
            self.assertFalse(torchtpu_runtime.is_torch_tpu_available())
            self.assertFalse(torchtpu_runtime.should_use_torch_tpu("tpu"))
        with mock.patch("importlib.util.find_spec", return_value=object()):
            self.assertTrue(torchtpu_runtime.is_torch_tpu_available())
            self.assertTrue(torchtpu_runtime.should_use_torch_tpu("tpu:0"))
            self.assertFalse(torchtpu_runtime.should_use_torch_tpu("xla:0"))

    def test_device_resolution_and_xla_precedence(self) -> None:
        fake_mod = types.ModuleType("torch_tpu")
        real_device = torch.device

        def _fake_device(dev: Any, idx: int | None = None) -> torch.device:
            if dev == "tpu":
                return cast(torch.device, _FakeTpuDevice(0 if idx is None else idx))
            if idx is None:
                return real_device(dev)
            return real_device(dev, idx)

        with (
            mock.patch.dict("sys.modules", {"torch_tpu": fake_mod}),
            mock.patch.object(
                torch.accelerator,
                "current_accelerator",
                return_value=cast(torch.device, _FakeTpuDevice(0)),
            ),
            mock.patch.object(torch.accelerator, "device_count", return_value=4),
            mock.patch.object(torch, "device", side_effect=_fake_device),
            mock.patch.object(xla_runtime, "is_torch_xla_available", return_value=True),
            mock.patch.object(
                xla_runtime, "resolve_device", return_value=real_device("xla", 0)
            ) as mock_xla_resolve,
            mock.patch.object(torch.cuda, "is_available", return_value=False),
        ):
            self.assertEqual(str(worker_server.resolve_device("tpu")), "tpu:0")
            self.assertEqual(str(worker_server.resolve_device("tpu:2")), "tpu:2")
            mock_xla_resolve.assert_not_called()

            # Explicit xla specifiers stay on legacy PyTorch/XLA.
            self.assertEqual(worker_server.resolve_device("xla:0"), real_device("xla", 0))
            mock_xla_resolve.assert_called_once_with("xla:0")

            # Out-of-range TPU index raises ValueError.
            with self.assertRaisesRegex(ValueError, "out of range"):
                worker_server.resolve_device("tpu:4")

        # When only torch_tpu is installed without attached TPU hardware,
        # TensorWorkerServicer prefers TorchTPU and falls back to CPU.
        with (
            mock.patch.dict("sys.modules", {"torch_tpu": fake_mod}),
            mock.patch.object(torch.accelerator, "current_accelerator", return_value=None),
            mock.patch.object(torch.accelerator, "device_count", return_value=0),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            mock.patch.object(xla_runtime, "is_torch_xla_available", return_value=False),
        ):
            self.assertIsNone(torchtpu_runtime.try_default_tpu_device())
            with self.assertRaisesRegex(RuntimeError, "no TPU accelerator detected"):
                worker_server.resolve_device("tpu")
            servicer = worker_server.TensorWorkerServicer(default_device="", keep_alive_s=0)
            try:
                self.assertEqual(servicer._status_device_name(), "tpu:0")  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(servicer.default_device, torch.device("cpu"))
            finally:
                servicer.close()

    def test_server_default_device_and_load_model_refusal_on_torchtpu(self) -> None:
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torchtpu_runtime, "is_torch_tpu_available", return_value=True),
            mock.patch.object(xla_runtime, "is_torch_xla_available", return_value=False),
        ):
            self.assertEqual(server.default_device(), "cuda")

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            mock.patch.object(torchtpu_runtime, "is_torch_tpu_available", return_value=False),
            mock.patch.object(xla_runtime, "is_torch_xla_available", return_value=False),
        ):
            self.assertEqual(server.default_device(), "cpu")

        # On a TorchTPU-only host, default_device() resolves to "tpu" and
        # ExecutorServicer.LoadModel refuses cleanly before hitting XLA-only
        # plan checks or Engine initialization.
        xla_plan = plan_pb2.PlanFile(
            programs=[
                plan_pb2.Program(
                    name="decode",
                    graph="decode.pt2",
                    segments=[
                        plan_pb2.Segment(name="submod_0", run=plan_pb2.SEGMENT_RUN_XLA),
                    ],
                )
            ],
            sharding=plan_pb2.ShardingPlan(
                strategy=plan_pb2.SHARDING_STRATEGY_TENSOR_PARALLEL,
                chip_count=4,
                topology="2x2",
                mesh_shape=[4],
                mesh_axes=["model"],
                tensor_parallel_degree=4,
            ),
        )
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            mock.patch.object(torchtpu_runtime, "is_torch_tpu_available", return_value=True),
            mock.patch.object(xla_runtime, "is_torch_xla_available", return_value=False),
            mock.patch.object(segments, "check_plan") as mock_check_plan,
            mock.patch.object(xla_runtime, "check_sharding_plan") as mock_check_sharding,
            mock.patch.object(server, "Engine") as mock_engine,
        ):
            self.assertEqual(server.default_device(), "tpu")
            grpc_server, servicer = server.create_server(
                device="",
                keep_alive_s=0,
                work_dir=tmpdir,
                max_workers=2,
            )
            self.assertEqual(servicer.device, "tpu")
            port = grpc_server.add_insecure_port("127.0.0.1:0")
            grpc_server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            load_model = channel.unary_unary(
                "/vxpu.Executor/LoadModel",
                request_serializer=vxpu_pb2.LoadModelRequest.SerializeToString,
                response_deserializer=vxpu_pb2.LoadModelResponse.FromString,
            )
            try:
                with self.assertRaises(grpc.RpcError) as ctx:
                    load_model(vxpu_pb2.LoadModelRequest(plan_file=xla_plan))
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                self.assertIn("TorchTPU", ctx.exception.details() or "")
                mock_check_plan.assert_not_called()
                mock_check_sharding.assert_not_called()
                mock_engine.assert_not_called()
            finally:
                channel.close()
                grpc_server.stop(grace=1)
                servicer.close()

    def test_spmd_mesh_rejected_on_torchtpu(self) -> None:
        fake_mod = types.ModuleType("torch_tpu")
        fake_spmd = xla_runtime.SPMDMesh(
            mesh=object(),
            mesh_shape=(2,),
            mesh_axes=("model",),
            _spmd=cast(Any, object()),
        )
        mesh_pb = worker_pb2.MeshSpec(shape=[2], axes=["model"])
        servicer = worker_server.TensorWorkerServicer(default_device="", keep_alive_s=0)
        grpc_server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        worker_pb2_grpc.add_TensorWorkerServicer_to_server(servicer, grpc_server)
        port = grpc_server.add_insecure_port("127.0.0.1:0")
        grpc_server.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        stub = worker_pb2_grpc.TensorWorkerStub(channel)
        try:
            with (
                mock.patch.dict("sys.modules", {"torch_tpu": fake_mod}),
                mock.patch.object(torch.cuda, "is_available", return_value=False),
                mock.patch.object(xla_runtime, "is_torch_xla_available", return_value=True),
                mock.patch.object(
                    xla_runtime, "activate_spmd_mesh", return_value=fake_spmd
                ) as mock_activate,
                mock.patch.object(
                    xla_runtime, "resolve_device", return_value=torch.device("xla", 0)
                ),
            ):
                for dev_spec in ("tpu", "tpu:0", ""):
                    with self.assertRaises(grpc.RpcError) as ctx:
                        stub.CreateSession(
                            worker_pb2.CreateSessionRequest(device=dev_spec, mesh=mesh_pb)
                        )
                    self.assertEqual(ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                    with self.assertRaisesRegex(RuntimeError, "not supported on TorchTPU"):
                        servicer.open_session(dev_spec, spmd=fake_spmd)
                mock_activate.assert_not_called()
                self.assertIsNone(servicer._xla_mode)  # pyright: ignore[reportPrivateUsage]
                self.assertIsNone(servicer._active_spmd)  # pyright: ignore[reportPrivateUsage]

                # Explicit device="xla" still activates legacy PyTorch/XLA SPMD.
                resp = stub.CreateSession(
                    worker_pb2.CreateSessionRequest(device="xla", mesh=mesh_pb)
                )
                self.assertEqual(resp.device, "xla:0")
                mock_activate.assert_called_once()
        finally:
            channel.close()
            grpc_server.stop(grace=1)
            servicer.close()

    def test_tier3_persistent_cache_initialization(self) -> None:
        fake_mod = types.ModuleType("torch_tpu")
        with tempfile.TemporaryDirectory() as tmpdir, plan.override_env(
            torchtpu_runtime.CACHE_ENV_VAR, ""
        ):
            cache_dir = os.path.join(tmpdir, "torchtpu")
            env_seen_at_resolve: list[str] = []

            def _fake_resolve(spec: str) -> torch.device:
                del spec
                env_seen_at_resolve.append(plan.env_text(torchtpu_runtime.CACHE_ENV_VAR, "")[0])
                return cast(torch.device, _FakeTpuDevice(0))

            with (
                mock.patch.dict("sys.modules", {"torch_tpu": fake_mod}),
                mock.patch.object(torchtpu_runtime, "resolve_device", side_effect=_fake_resolve),
                mock.patch.object(torch.cuda, "is_available", return_value=False),
            ):
                servicer = worker_server.TensorWorkerServicer(
                    default_device="tpu", package_dir=tmpdir, keep_alive_s=0
                )
                try:
                    # Status check reports tpu:0 without resolving TPU hardware.
                    self.assertEqual(servicer._status_device_name(), "tpu:0")  # pyright: ignore[reportPrivateUsage]
                    self.assertEqual(env_seen_at_resolve, [])

                    # Opening a session configures TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT before device init.
                    _, dev = servicer.open_session("tpu")
                    self.assertEqual(str(dev), "tpu:0")
                    self.assertEqual(env_seen_at_resolve, [os.path.abspath(cache_dir)])
                    self.assertTrue(os.path.isdir(cache_dir))

                    # Second call is a no-op (once per process).
                    other_dir = os.path.join(tmpdir, "ignored")
                    self.assertTrue(torchtpu_runtime.initialize_cache(other_dir))
                    self.assertFalse(os.path.exists(other_dir))
                    self.assertEqual(
                        plan.env_text(torchtpu_runtime.CACHE_ENV_VAR, "")[0],
                        os.path.abspath(cache_dir),
                    )
                finally:
                    servicer.close()

        # Explicit environment override is preserved and memoized once per process.
        _reset_torchtpu_cache_state()
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_cache = os.path.join(tmpdir, "custom_tpu_cache")
            pkg_dir = os.path.join(tmpdir, "pkg")
            with plan.override_env(torchtpu_runtime.CACHE_ENV_VAR, custom_cache):
                self.assertFalse(torchtpu_runtime.initialize_cache(os.path.join(pkg_dir, "torchtpu")))
                self.assertEqual(plan.env_text(torchtpu_runtime.CACHE_ENV_VAR, "")[0], custom_cache)
                self.assertFalse(os.path.exists(pkg_dir))
            with plan.override_env(torchtpu_runtime.CACHE_ENV_VAR, ""):
                self.assertFalse(torchtpu_runtime.initialize_cache(os.path.join(pkg_dir, "torchtpu")))
                self.assertFalse(os.path.exists(pkg_dir))

        # Unwritable cache path logs a warning and fails soft without raising.
        _reset_torchtpu_cache_state()
        with tempfile.TemporaryDirectory() as tmpdir, plan.override_env(
            torchtpu_runtime.CACHE_ENV_VAR, ""
        ):
            blocker = Path(tmpdir) / "not_a_dir"
            blocker.write_text("file", encoding="utf-8")
            with self.assertLogs(torchtpu_runtime.__name__, level="WARNING") as logs:
                self.assertFalse(torchtpu_runtime.initialize_cache(str(blocker)))
            self.assertTrue(any("not writable" in msg for msg in logs.output))
            self.assertEqual(plan.env_text(torchtpu_runtime.CACHE_ENV_VAR, "")[0], "")

    def test_define_function_tpu_compile_and_sync_without_xla_barriers(self) -> None:
        fake_mod = types.ModuleType("torch_tpu")
        tpu_dev = cast(torch.device, _FakeTpuDevice(0))
        self.assertEqual(
            worker_server._compile_backend_for_device(tpu_dev),  # pyright: ignore[reportPrivateUsage]
            "tpu",
        )

        # compile_module delegates directly to torch.compile(..., backend="tpu").
        compile_calls: list[str] = []

        def _fake_torch_compile(mod: torch.nn.Module, **kwargs: Any) -> Callable[..., object]:
            compile_calls.append(str(kwargs.get("backend")))
            return mod

        req = worker_pb2.DefineFunctionRequest(
            name="add_one",
            num_inputs=1,
            ops=[
                worker_pb2.FunctionOp(
                    op="aten.add.Tensor",
                    args=[
                        worker_pb2.OpArg(value_slot=0),
                        worker_pb2.OpArg(float_val=1.0),
                    ],
                )
            ],
            output_slots=[1],
            compile=True,
        )
        with (
            mock.patch.dict("sys.modules", {"torch_tpu": fake_mod}),
            mock.patch.object(torch, "compile", side_effect=_fake_torch_compile),
            mock.patch.object(xla_runtime, "sync") as mock_xla_sync,
            mock.patch.object(torch.accelerator, "synchronize") as mock_accel_sync,
        ):
            fn = worker_server.compile_function(req, tpu_dev)
            self.assertEqual(compile_calls, ["tpu"])
            self.assertIsNotNone(fn._compiled_entry)  # pyright: ignore[reportPrivateUsage]
            assert fn._compiled_entry is not None  # pyright: ignore[reportPrivateUsage]
            self.assertEqual(fn._compiled_entry.backend, "tpu")  # pyright: ignore[reportPrivateUsage]

            inp = worker_memory.ResidentTensor(tensor=torch.tensor([1.0, 2.0]), read_only=False)
            outs = fn.execute([inp])
            torch.testing.assert_close(outs[0].tensor, torch.tensor([2.0, 3.0]))
            # TorchTPU DefineFunction must not invoke legacy OpenXLA step barriers.
            mock_xla_sync.assert_not_called()

            # Non-blocking sync is a no-op on eager-first TorchTPU; blocking sync calls torch.accelerator.synchronize.
            worker_server.sync_device(tpu_dev, wait=False)
            mock_accel_sync.assert_not_called()
            worker_server.sync_device(tpu_dev, wait=True)
            mock_accel_sync.assert_called_once_with(tpu_dev)

        # Compilation error degrades cleanly to eager execution.
        with (
            mock.patch.dict("sys.modules", {"torch_tpu": fake_mod}),
            mock.patch.object(
                torchtpu_runtime, "compile_module", side_effect=RuntimeError("tpu compile boom")
            ),
        ):
            fn_fallback = worker_server.compile_function(req, tpu_dev)
            self.assertIsNone(fn_fallback._compiled_entry)  # pyright: ignore[reportPrivateUsage]
            outs_fb = fn_fallback.execute(
                [worker_memory.ResidentTensor(tensor=torch.tensor([3.0, 4.0]), read_only=False)]
            )
            torch.testing.assert_close(outs_fb[0].tensor, torch.tensor([4.0, 5.0]))

    def test_worker_memory_tpu_swappable_and_copy_to_host(self) -> None:
        tpu_dev = cast(torch.device, _FakeTpuDevice(0))
        self.assertTrue(worker_memory.is_swappable_device(tpu_dev))
        self.assertFalse(worker_memory.supports_storage_key(tpu_dev))

        fake_mod = types.ModuleType("torch_tpu")
        t = _FakeTpuTensor(torch.tensor([5.0, 6.0]), _FakeTpuDevice(0))
        with (
            mock.patch.dict("sys.modules", {"torch_tpu": fake_mod}),
            mock.patch.object(torch.accelerator, "synchronize") as mock_accel_sync,
        ):
            host = worker_memory._copy_to_host(t)  # pyright: ignore[reportPrivateUsage]
            self.assertEqual(host.device, torch.device("cpu"))
            torch.testing.assert_close(host, torch.tensor([5.0, 6.0]))
            mock_accel_sync.assert_called_once_with(tpu_dev)

    def test_remote_client_torchtpu_session_on_cpu_host(self) -> None:
        servicer = _StubTorchTPUServicer()
        grpc_server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        worker_pb2_grpc.add_TensorWorkerServicer_to_server(servicer, grpc_server)
        port = grpc_server.add_insecure_port("127.0.0.1:0")
        grpc_server.start()
        addr = f"127.0.0.1:{port}"
        orig_cuda_avail = torch.cuda.is_available
        try:
            with remote.enable(router=addr, device="tpu") as sess:
                self.assertEqual(servicer.requested_devices, ["tpu"])
                self.assertEqual(sess.remote_device, "tpu:0")
                # On CPU-only hosts without torch_tpu registered, session.device maps to xla:0
                # and does not install the torch.cuda shim.
                self.assertEqual(sess.device, torch.device("xla", 0))
                self.assertIs(torch.cuda.is_available, orig_cuda_avail)

                self.assertTrue(remote.is_remote_device(sess, "tpu"))
                self.assertTrue(remote.is_remote_device(sess, "tpu:0"))
                with self.assertRaisesRegex(ValueError, "out of range"):
                    remote.is_remote_device(sess, "tpu:1")

                a = torch.zeros((2, 3), device="tpu")
                b = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device="tpu:0")
                c = torch.ones((2, 3)).to("tpu")
                self.assertIsInstance(a, remote.RemoteTensor)
                self.assertIsInstance(b, remote.RemoteTensor)
                self.assertIsInstance(c, remote.RemoteTensor)
                self.assertFalse(remote.is_host_transfer(sess, torch.Tensor.to, (b, "tpu"), {}))
                self.assertFalse(
                    remote.is_host_transfer(sess, torch.Tensor.to, (b,), {"device": "tpu:0"})
                )
                self.assertTrue(remote.is_host_transfer(sess, torch.Tensor.to, (b, "cpu"), {}))

                with self.assertRaisesRegex(ValueError, "out of range"):
                    _ = torch.zeros((2,), device="tpu:1")

                out = (a + b + c) * 2.0
                torch.testing.assert_close(
                    out.cpu(),
                    torch.tensor([[4.0, 6.0, 8.0], [10.0, 12.0, 14.0]]),
                )

                sess.sync(wait=False)
                sess.sync(wait=True)
                self.assertEqual(servicer.sync_waits, [False, True])

                # Compiled remote execution normalizes "tpu" without graph breaks and sends
                # DefineFunction(compile=True) to the TorchTPU worker.
                def _step(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                    return (x.to("tpu") + y + torch.ones((2, 3), device="tpu")) * 3.0

                compiled = torch.compile(_step, backend=remote.compiled_backend, fullgraph=True)
                res = compiled(b, c)
                self.assertIsInstance(res, remote.RemoteTensor)
                torch.testing.assert_close(
                    res.cpu(),
                    torch.tensor([[9.0, 12.0, 15.0], [18.0, 21.0, 24.0]]),
                )
                self.assertIn(True, servicer.define_compile_flags)
        finally:
            remote.disable()
            grpc_server.stop(grace=1)
            servicer.close()


if __name__ == "__main__":
    unittest.main()
