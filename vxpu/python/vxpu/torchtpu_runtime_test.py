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

from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent import futures
import contextlib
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
import torch._higher_order_ops as _higher_order_ops
import torch.fx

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
    unimplemented_errors: dict[object, Exception] = {
        torch.ops.aten.nansum.default: RuntimeError("operator 'aten::nansum' is not implemented for TPU"),
        torch.ops.aten.nansum.out: RuntimeError("operator 'aten::nansum' is not implemented for TPU"),
        torch.ops.aten.logsumexp.default: RuntimeError(
            "operator 'aten::logsumexp' is not implemented for TPU"
        ),
        torch.ops.aten.logsumexp.out: RuntimeError(
            "operator 'aten::logsumexp' is not implemented for TPU"
        ),
        torch.ops.aten.hardswish.default: NotImplementedError(
            "Could not run 'aten::hardswish' with arguments from the 'TPU' backend."
        ),
    }
    extra_unimplemented_errors: dict[object, Exception] = {}
    unimplemented_calls: list[object] = []
    native_calls: list[object] = []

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
        exc = cls.extra_unimplemented_errors.get(func) or cls.unimplemented_errors.get(func)
        if exc is not None:
            cls.unimplemented_calls.append(func)
            raise exc
        cls.native_calls.append(func)
        kw = dict(kwargs or {})
        if func is torch.ops.aten._to_copy.default:
            target = kw.get("device")
            src = args[0]
            assert isinstance(src, _FakeTpuTensor)
            if isinstance(target, torch.device) and target.type == "cpu":
                return src._inner.detach().clone()
        out_arg = kw.get("out")
        unwrapped_args = tuple(a._inner if isinstance(a, _FakeTpuTensor) else a for a in args)
        unwrapped_kw = {k: (v._inner if isinstance(v, _FakeTpuTensor) else v) for k, v in kw.items()}
        out = func(*unwrapped_args, **unwrapped_kw)
        if isinstance(out_arg, _FakeTpuTensor) and out is out_arg._inner:
            return out_arg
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
    worker_server._decomposed_overloads.clear()  # pyright: ignore[reportPrivateUsage]
    worker_server._lowered_op_names.clear()  # pyright: ignore[reportPrivateUsage]
    _FakeTpuTensor.unimplemented_calls.clear()
    _FakeTpuTensor.native_calls.clear()
    _FakeTpuTensor.extra_unimplemented_errors.clear()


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


    def _assert_nansum_parity(self, got: torch.Tensor, want: torch.Tensor) -> None:
        self.assertEqual(got.dtype, want.dtype)
        self.assertEqual(got.shape, want.shape)
        if want.is_floating_point():
            self.assertTrue(torch.equal(torch.isnan(got), torch.isnan(want)))
            got_clean = torch.where(torch.isnan(got), torch.zeros_like(got), got)
            want_clean = torch.where(torch.isnan(want), torch.zeros_like(want), want)
            self.assertTrue(torch.equal(got_clean, want_clean), f"got={got} want={want}")
            self.assertTrue(
                torch.equal(torch.signbit(got_clean), torch.signbit(want_clean)),
                f"signbit mismatch got={got} want={want}",
            )
        else:
            self.assertTrue(torch.equal(got, want), f"got={got} want={want}")

    def test_core_aten_decomposition_nansum_parity_and_caching(self) -> None:
        tpu_dev = cast(torch.device, _FakeTpuDevice(0))
        float_cases: list[tuple[str, torch.Tensor]] = []
        for dt in (torch.float32, torch.bfloat16):
            float_cases.extend([
                (
                    f"{dt}_mixed_nans_infs",
                    torch.tensor(
                        [
                            [[1.0, float("nan"), -0.0], [float("inf"), 2.5, float("-inf")]],
                            [[float("nan"), float("nan"), -3.0], [4.0, -0.0, 0.5]],
                        ],
                        dtype=dt,
                    ),
                ),
                (f"{dt}_all_nans", torch.full((2, 3), float("nan"), dtype=dt)),
                (f"{dt}_neg_zeros", torch.tensor([[-0.0, -0.0], [-0.0, float("nan")]], dtype=dt)),
                (f"{dt}_empty_1d", torch.empty((0,), dtype=dt)),
                (f"{dt}_empty_3d", torch.empty((2, 0, 3), dtype=dt)),
                (f"{dt}_scalar_nan", torch.tensor(float("nan"), dtype=dt)),
                (f"{dt}_scalar_neg_zero", torch.tensor(-0.0, dtype=dt)),
            ])
        int_bool_cases: list[tuple[str, torch.Tensor]] = [
            ("int64_3d", torch.tensor([[[1, -2, 3], [4, 5, -6]], [[7, 8, 9], [-1, 0, 2]]], dtype=torch.int64)),
            ("int64_empty", torch.empty((2, 0, 3), dtype=torch.int64)),
            ("int64_scalar", torch.tensor(7, dtype=torch.int64)),
            ("bool_3d", torch.tensor([[[True, False, True], [False, False, True]], [[True, True, False], [False, True, True]]], dtype=torch.bool)),
            ("bool_empty", torch.empty((2, 0, 3), dtype=torch.bool)),
            ("bool_scalar", torch.tensor(True, dtype=torch.bool)),
        ]

        op_def = worker_server.resolve_op("aten.nansum.default")
        op_out = worker_server.resolve_op("aten.nansum.out")
        op_pkt = worker_server.resolve_op("aten.nansum")

        for name, x in (*float_cases, *int_bool_cases):
            dim_options: list[int | list[int] | tuple[int, ...] | None] = [None, []]
            if x.ndim >= 1:
                dim_options.extend([0, [0], [-1]])
            if x.ndim >= 2:
                dim_options.append([0, 1])
            if x.ndim >= 3:
                dim_options.append((0, 2))

            dtype_options: list[torch.dtype | None] = [None, torch.float32]
            if x.dtype == torch.float32:
                dtype_options.append(torch.float64)
            elif x.dtype == torch.bfloat16:
                dtype_options.append(torch.bfloat16)
            elif x.dtype == torch.bool:
                dtype_options.append(torch.int64)

            x_tpu = _FakeTpuTensor(x, _FakeTpuDevice(0))
            for dim in dim_options:
                for keepdim in (False, True):
                    for dtype in dtype_options:
                        with self.subTest(case=name, dim=dim, keepdim=keepdim, dtype=dtype):
                            want = torch.nansum(x, dim=dim, keepdim=keepdim, dtype=dtype)
                            got_default = cast(
                                torch.Tensor,
                                worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                                    tpu_dev,
                                    "aten.nansum.default",
                                    op_def,
                                    (x_tpu, dim, keepdim),
                                    {"dtype": dtype},
                                ),
                            )
                            got_packet = cast(
                                torch.Tensor,
                                worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                                    tpu_dev,
                                    "aten.nansum",
                                    op_pkt,
                                    (x_tpu, dim, keepdim),
                                    {"dtype": dtype},
                                ),
                            )
                            self._assert_nansum_parity(got_default.to("cpu"), want)
                            self._assert_nansum_parity(got_packet.to("cpu"), want)

                            out_ref = torch.empty(want.shape, dtype=want.dtype)
                            out_dec = _FakeTpuTensor(
                                torch.empty(want.shape, dtype=want.dtype), _FakeTpuDevice(0)
                            )
                            out_pkt = _FakeTpuTensor(
                                torch.empty(want.shape, dtype=want.dtype), _FakeTpuDevice(0)
                            )
                            ret_ref = torch.ops.aten.nansum.out(
                                x, dim, keepdim, dtype=dtype, out=out_ref
                            )
                            ret_dec = worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                                tpu_dev,
                                "aten.nansum.out",
                                op_out,
                                (x_tpu, dim, keepdim),
                                {"dtype": dtype, "out": out_dec},
                            )
                            ret_pkt = worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                                tpu_dev,
                                "aten.nansum",
                                op_pkt,
                                (x_tpu, dim, keepdim),
                                {"dtype": dtype, "out": out_pkt},
                            )
                            self.assertIs(ret_ref, out_ref)
                            self.assertIs(ret_dec, out_dec)
                            self.assertIs(ret_pkt, out_pkt)
                            self._assert_nansum_parity(out_dec.to("cpu"), out_ref)
                            self._assert_nansum_parity(out_pkt.to("cpu"), out_ref)

        # Each unimplemented OpOverload fails at most once per entry point, then lowers from cache.
        self.assertEqual(
            _FakeTpuTensor.unimplemented_calls.count(torch.ops.aten.nansum.default), 2
        )
        self.assertEqual(
            _FakeTpuTensor.unimplemented_calls.count(torch.ops.aten.nansum.out), 1
        )
        self.assertIn(
            ("tpu", torch.ops.aten.nansum.default),
            worker_server._decomposed_overloads,  # pyright: ignore[reportPrivateUsage]
        )
        self.assertIn(
            ("tpu", torch.ops.aten.nansum.out),
            worker_server._decomposed_overloads,  # pyright: ignore[reportPrivateUsage]
        )
        self.assertIn(("tpu", "aten.nansum.default"), worker_server._lowered_op_names)  # pyright: ignore[reportPrivateUsage]
        self.assertIn(("tpu", "aten.nansum.out"), worker_server._lowered_op_names)  # pyright: ignore[reportPrivateUsage]
        self.assertIn(("tpu", "aten.nansum"), worker_server._lowered_op_names)  # pyright: ignore[reportPrivateUsage]

    def test_core_aten_decomposition_general_ops_and_out_synthesis(self) -> None:
        tpu_dev = cast(torch.device, _FakeTpuDevice(0))
        x = torch.tensor([[-2.0, 0.5, 3.0], [1.0, -4.0, 2.0]], dtype=torch.float32)
        x_tpu = _FakeTpuTensor(x, _FakeTpuDevice(0))

        # aten.logsumexp.default is directly in core_aten_decompositions(); aten.logsumexp.out is not
        # and exercises schema-based functional-to-out wrapper synthesis.
        table = worker_server._get_core_aten_decompositions()  # pyright: ignore[reportPrivateUsage]
        self.assertIn(torch.ops.aten.logsumexp.default, table)
        self.assertNotIn(torch.ops.aten.logsumexp.out, table)

        lse_def = worker_server.resolve_op("aten.logsumexp.default")
        lse_out = worker_server.resolve_op("aten.logsumexp.out")
        want_lse = torch.logsumexp(x, dim=[1], keepdim=True)
        for _ in range(2):
            got_lse = cast(
                torch.Tensor,
                worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                    tpu_dev, "aten.logsumexp.default", lse_def, (x_tpu, [1], True), {}
                ),
            )
            torch.testing.assert_close(got_lse.to("cpu"), want_lse)
        self.assertEqual(
            _FakeTpuTensor.unimplemented_calls.count(torch.ops.aten.logsumexp.default), 1
        )

        # Matching-shape '.out' calls do not dispatch an unnecessary aten.resize_.
        _FakeTpuTensor.native_calls.clear()
        for _ in range(2):
            buf = _FakeTpuTensor(torch.zeros((2, 1), dtype=torch.float32), _FakeTpuDevice(0))
            ret = worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev, "aten.logsumexp.out", lse_out, (x_tpu, [1], True), {"out": buf}
            )
            self.assertIs(ret, buf)
            torch.testing.assert_close(buf.to("cpu"), want_lse)
        self.assertEqual(
            _FakeTpuTensor.unimplemented_calls.count(torch.ops.aten.logsumexp.out), 1
        )
        self.assertNotIn(torch.ops.aten.resize_.default, _FakeTpuTensor.native_calls)

        # Verify synthesized '.out' wrapper resizes mismatched output buffers.
        out_decomp = worker_server._lookup_overload_decomposition(  # pyright: ignore[reportPrivateUsage]
            cast(Any, lse_out)
        )
        assert out_decomp is not None
        empty_buf = torch.empty((0,), dtype=torch.float32)
        resized = out_decomp(x, [1], True, out=empty_buf)
        self.assertIs(resized, empty_buf)
        self.assertEqual(tuple(empty_buf.shape), (2, 1))
        torch.testing.assert_close(empty_buf, want_lse)

        # Schema matching binds aten.var.out -> aten.var.dim (not aten.var.default) and avoids
        # misbinding aten.mean.out -> aten.mean.default.
        self.assertIsNone(
            worker_server._lookup_overload_decomposition(  # pyright: ignore[reportPrivateUsage]
                cast(Any, torch.ops.aten.mean.out)
            )
        )
        _FakeTpuTensor.extra_unimplemented_errors[torch.ops.aten.var.out] = RuntimeError(
            "operator 'aten::var' is not implemented for PrivateUse1"
        )
        var_buf = _FakeTpuTensor(torch.zeros((2,), dtype=torch.float32), _FakeTpuDevice(0))
        var_ret = worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
            tpu_dev,
            "aten.var.out",
            worker_server.resolve_op("aten.var.out"),
            (x_tpu, [1]),
            {"out": var_buf},
        )
        self.assertIs(var_ret, var_buf)
        torch.testing.assert_close(var_buf.to("cpu"), torch.var(x, dim=[1]))

        # Verify NotImplementedError triggers lowering and caching for another non-core op.
        hs_op = worker_server.resolve_op("aten.hardswish.default")
        want_hs = torch.nn.functional.hardswish(x)
        for _ in range(2):
            got_hs = cast(
                torch.Tensor,
                worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                    tpu_dev, "aten.hardswish.default", hs_op, (x_tpu,), {}
                ),
            )
            torch.testing.assert_close(got_hs.to("cpu"), want_hs)
        self.assertEqual(
            _FakeTpuTensor.unimplemented_calls.count(torch.ops.aten.hardswish.default), 1
        )

    def test_core_aten_decomposition_recursive_packet_siblings_and_not_implemented(self) -> None:
        tpu_dev = cast(torch.device, _FakeTpuDevice(0))
        x = torch.tensor([[-2.0, 0.5, 3.0], [1.0, -4.0, 2.0]], dtype=torch.float32)
        y = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
        x_tpu = _FakeTpuTensor(x, _FakeTpuDevice(0))
        y_tpu = _FakeTpuTensor(y, _FakeTpuDevice(0))

        # Multi-hop recursive lowering: aten.logsumexp.default calls aten.masked_fill.Scalar,
        # and both are unimplemented on TPU.
        _FakeTpuTensor.extra_unimplemented_errors[torch.ops.aten.masked_fill.Scalar] = RuntimeError(
            "operator 'aten::masked_fill' is not implemented for TPU"
        )
        lse_def = worker_server.resolve_op("aten.logsumexp.default")
        want_lse = torch.logsumexp(x, dim=[1], keepdim=True)
        for _ in range(2):
            got = cast(
                torch.Tensor,
                worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                    tpu_dev, "aten.logsumexp.default", lse_def, (x_tpu, [1], True), {}
                ),
            )
            torch.testing.assert_close(got.to("cpu"), want_lse)
        self.assertEqual(
            _FakeTpuTensor.unimplemented_calls.count(torch.ops.aten.logsumexp.default), 1
        )
        self.assertEqual(
            _FakeTpuTensor.unimplemented_calls.count(torch.ops.aten.masked_fill.Scalar), 1
        )
        self.assertIn(
            ("tpu", torch.ops.aten.masked_fill.Scalar),
            worker_server._decomposed_overloads,  # pyright: ignore[reportPrivateUsage]
        )

        # Packet sibling isolation: lowering aten.xlogy.Tensor via packet "aten.xlogy" leaves
        # natively supported sibling aten.xlogy.Scalar_Other on native dispatch.
        _FakeTpuTensor.extra_unimplemented_errors[torch.ops.aten.xlogy.Tensor] = RuntimeError(
            "operator 'aten::xlogy' is not implemented for TPU"
        )
        xlogy_pkt = worker_server.resolve_op("aten.xlogy")
        for _ in range(2):
            got_t = cast(
                torch.Tensor,
                worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                    tpu_dev, "aten.xlogy", xlogy_pkt, (x_tpu, y_tpu), {}
                ),
            )
            torch.testing.assert_close(got_t.to("cpu"), torch.xlogy(x, y))
        self.assertEqual(
            _FakeTpuTensor.unimplemented_calls.count(torch.ops.aten.xlogy.Tensor), 1
        )
        self.assertNotIn(
            ("tpu", torch.ops.aten.xlogy.Scalar_Other),
            worker_server._decomposed_overloads,  # pyright: ignore[reportPrivateUsage]
        )
        _FakeTpuTensor.native_calls.clear()
        got_s_pos = cast(
            torch.Tensor,
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev, "aten.xlogy", xlogy_pkt, (x_tpu, 2.0), {}
            ),
        )
        got_s_kw = cast(
            torch.Tensor,
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev, "aten.xlogy", xlogy_pkt, (x_tpu,), {"other": 2.0}
            ),
        )
        torch.testing.assert_close(got_s_pos.to("cpu"), torch.xlogy(x, 2.0))
        torch.testing.assert_close(got_s_kw.to("cpu"), torch.xlogy(x, 2.0))
        self.assertEqual(
            _FakeTpuTensor.native_calls.count(torch.ops.aten.xlogy.Scalar_Other), 2
        )

        # NotImplemented returned on first failure re-raises original error without caching.
        def _return_not_implemented(*args: object, **kwargs: object) -> object:
            del args, kwargs
            return NotImplemented

        def _self_calling_silu(*args: object, **kwargs: object) -> object:
            del kwargs
            return torch.ops.aten.silu.default(cast(torch.Tensor, args[0]))

        _FakeTpuTensor.extra_unimplemented_errors[torch.ops.aten.silu.default] = RuntimeError(
            "operator 'aten::silu' is not implemented for TPU"
        )
        silu_op = worker_server.resolve_op("aten.silu.default")
        with mock.patch.object(
            worker_server,
            "_lookup_overload_decomposition",
            return_value=_return_not_implemented,
        ):
            with self.assertRaisesRegex(RuntimeError, "aten::silu"):
                worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                    tpu_dev, "aten.silu.default", silu_op, (x_tpu,), {}
                )
        self.assertNotIn(
            ("tpu", torch.ops.aten.silu.default),
            worker_server._decomposed_overloads,  # pyright: ignore[reportPrivateUsage]
        )
        self.assertNotIn(("tpu", "aten.silu.default"), worker_server._lowered_op_names)  # pyright: ignore[reportPrivateUsage]

        # _wrap_out_decomposition propagates NotImplemented instead of turning it into TypeError.
        wrapped_ni = worker_server._wrap_out_decomposition(  # pyright: ignore[reportPrivateUsage]
            _return_not_implemented
        )
        self.assertIs(wrapped_ni(x, out=torch.empty_like(x)), NotImplemented)

        # Cached decomposition returning NotImplemented falls back to native func(*args, **kwargs).
        _FakeTpuTensor.extra_unimplemented_errors.pop(torch.ops.aten.silu.default, None)
        worker_server._decomposed_overloads[("tpu", torch.ops.aten.silu.default)] = (  # pyright: ignore[reportPrivateUsage]
            _return_not_implemented
        )
        worker_server._lowered_op_names.add(("tpu", "aten.silu.default"))  # pyright: ignore[reportPrivateUsage]
        _FakeTpuTensor.native_calls.clear()
        got_silu = cast(
            torch.Tensor,
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev, "aten.silu.default", silu_op, (x_tpu,), {}
            ),
        )
        torch.testing.assert_close(got_silu.to("cpu"), torch.nn.functional.silu(x))
        self.assertIn(torch.ops.aten.silu.default, _FakeTpuTensor.native_calls)

        # Cycle guard prevents infinite recursion if a decomposition re-invokes its own overload.
        worker_server._decomposed_overloads[("tpu", torch.ops.aten.silu.default)] = (  # pyright: ignore[reportPrivateUsage]
            _self_calling_silu
        )
        _FakeTpuTensor.native_calls.clear()
        got_self_call = cast(
            torch.Tensor,
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev, "aten.silu.default", silu_op, (x_tpu,), {}
            ),
        )
        torch.testing.assert_close(got_self_call.to("cpu"), torch.nn.functional.silu(x))
        self.assertEqual(
            _FakeTpuTensor.native_calls.count(torch.ops.aten.silu.default), 1
        )

    def test_core_aten_decomposition_errors_and_native_devices(self) -> None:
        tpu_dev = cast(torch.device, _FakeTpuDevice(0))
        cpu_dev = torch.device("cpu")
        x_cpu = torch.tensor([[1.0, float("nan")], [2.0, 3.0]])
        x_tpu = _FakeTpuTensor(x_cpu, _FakeTpuDevice(0))

        # Dtype/feature NotImplementedError and non-backend "is not implemented for ..." errors
        # must not be lowered or cached.
        for dev_type, exc in (
            ("cpu", NotImplementedError('"hardswish_cpu" not implemented for \'Long\'')),
            ("tpu", NotImplementedError('"hardswish_tpu" not implemented for \'Long\'')),
            ("tpu", RuntimeError("operator 'aten::nansum' is not implemented for sparse tensors")),
            (
                "cpu",
                NotImplementedError(
                    "Could not run 'aten::hardswish' with arguments from the 'SparseCPU' backend."
                ),
            ),
            ("cpu", RuntimeError("operator 'aten::nansum' is not implemented for TPU")),
        ):
            with self.subTest(dev_type=dev_type, msg=str(exc)):
                self.assertFalse(
                    worker_server._is_unimplemented_op_error(exc, dev_type)  # pyright: ignore[reportPrivateUsage]
                )
        for dev_type, exc in (
            ("tpu", RuntimeError("operator 'aten::nansum' is not implemented for TPU")),
            ("tpu", RuntimeError("operator 'aten::nansum' is not implemented for PrivateUse1")),
            (
                "tpu",
                NotImplementedError(
                    "Could not run 'aten::hardswish' with arguments from the 'TPU' backend."
                ),
            ),
            (
                "tpu",
                NotImplementedError(
                    "Could not run 'aten::hardswish' with arguments from the 'PrivateUse1' backend."
                ),
            ),
        ):
            with self.subTest(dev_type=dev_type, msg=str(exc)):
                self.assertTrue(
                    worker_server._is_unimplemented_op_error(exc, dev_type)  # pyright: ignore[reportPrivateUsage]
                )

        _FakeTpuTensor.extra_unimplemented_errors[torch.ops.aten.silu.default] = (
            NotImplementedError('"silu_tpu" not implemented for \'Long\'')
        )
        with self.assertRaisesRegex(NotImplementedError, "Long"):
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev,
                "aten.silu.default",
                worker_server.resolve_op("aten.silu.default"),
                (x_tpu,),
                {},
            )
        self.assertNotIn(
            ("tpu", torch.ops.aten.silu.default),
            worker_server._decomposed_overloads,  # pyright: ignore[reportPrivateUsage]
        )

        # Shape mismatch RuntimeError is not swallowed or cached.
        add_op = worker_server.resolve_op("aten.add.Tensor")
        with self.assertRaises(RuntimeError):
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev,
                "aten.add.Tensor",
                add_op,
                (x_tpu, _FakeTpuTensor(torch.zeros((3, 3)), _FakeTpuDevice(0))),
                {},
            )
        self.assertNotIn(("tpu", "aten.add.Tensor"), worker_server._lowered_op_names)  # pyright: ignore[reportPrivateUsage]

        # Argument-type, missing-argument, and unknown-keyword errors are not swallowed or cached.
        nansum_def = worker_server.resolve_op("aten.nansum.default")
        nansum_out = worker_server.resolve_op("aten.nansum.out")
        with self.assertRaisesRegex(RuntimeError, "Expected a value of type"):
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev, "aten.nansum.default", nansum_def, (x_tpu, "0"), {}
            )
        with self.assertRaisesRegex(RuntimeError, "Unknown keyword argument"):
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev, "aten.nansum.default", nansum_def, (x_tpu,), {"bogus_kwarg": 1}
            )
        with self.assertRaisesRegex(RuntimeError, "missing value for argument 'self'"):
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev, "aten.nansum.default", nansum_def, (), {}
            )
        with self.assertRaises((TypeError, RuntimeError)):
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev, "aten.nansum.out", nansum_out, (x_tpu,), {"out": None}
            )
        self.assertNotIn(("tpu", "aten.nansum.default"), worker_server._lowered_op_names)  # pyright: ignore[reportPrivateUsage]
        self.assertNotIn(("tpu", "aten.nansum.out"), worker_server._lowered_op_names)  # pyright: ignore[reportPrivateUsage]

        # Even after caching a '.out' decomposition, C++ schema validation rejects invalid out=.
        buf = _FakeTpuTensor(torch.zeros((2,)), _FakeTpuDevice(0))
        worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
            tpu_dev, "aten.nansum.out", nansum_out, (x_tpu, [1]), {"out": buf}
        )
        with self.assertRaises((TypeError, RuntimeError)):
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev, "aten.nansum.out", nansum_out, (x_tpu, [1]), {"out": None}
            )
        with self.assertRaises((TypeError, RuntimeError)):
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev, "aten.nansum.out", nansum_out, (x_tpu, [1]), {"out": 123}
            )

        # Complex-input RuntimeError on CPU is not misclassified as backend-unimplemented.
        with self.assertRaisesRegex(RuntimeError, "complex"):
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                cpu_dev,
                "aten.nansum.default",
                nansum_def,
                (torch.tensor([1.0 + 2.0j]),),
                {},
            )
        self.assertNotIn(("cpu", "aten.nansum.default"), worker_server._lowered_op_names)  # pyright: ignore[reportPrivateUsage]

        # An unimplemented op without a core ATen decomposition propagates its error unchanged.
        _FakeTpuTensor.extra_unimplemented_errors[torch.ops.aten.mm.default] = RuntimeError(
            "operator 'aten::mm' is not implemented for TPU"
        )
        mm_op = worker_server.resolve_op("aten.mm.default")
        with self.assertRaisesRegex(RuntimeError, "aten::mm"):
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                tpu_dev, "aten.mm.default", mm_op, (x_tpu, x_tpu), {}
            )
        self.assertNotIn(("tpu", "aten.mm.default"), worker_server._lowered_op_names)  # pyright: ignore[reportPrivateUsage]

        # Native CPU (and CUDA when available) execution succeeds natively and stays uncached,
        # even when ('tpu', op_name) is already cached.
        worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
            tpu_dev, "aten.nansum.default", nansum_def, (x_tpu,), {}
        )
        self.assertIn(("tpu", "aten.nansum.default"), worker_server._lowered_op_names)  # pyright: ignore[reportPrivateUsage]
        cpu_got = cast(
            torch.Tensor,
            worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                cpu_dev, "aten.nansum.default", nansum_def, (x_cpu,), {}
            ),
        )
        self._assert_nansum_parity(cpu_got, torch.nansum(x_cpu))
        self.assertNotIn(("cpu", "aten.nansum.default"), worker_server._lowered_op_names)  # pyright: ignore[reportPrivateUsage]
        if torch.cuda.is_available():
            cuda_dev = torch.device("cuda", 0)
            cuda_got = cast(
                torch.Tensor,
                worker_server._call_op(  # pyright: ignore[reportPrivateUsage]
                    cuda_dev, "aten.nansum.default", nansum_def, (x_cpu.to(cuda_dev),), {}
                ),
            )
            self._assert_nansum_parity(cuda_got.cpu(), torch.nansum(x_cpu))
            self.assertNotIn(("cuda", "aten.nansum.default"), worker_server._lowered_op_names)  # pyright: ignore[reportPrivateUsage]

    @staticmethod
    def _int_list_arg(*vals: int) -> worker_pb2.OpArg:
        return worker_pb2.OpArg(
            sequence_val=worker_pb2.OpArgList(
                items=[worker_pb2.OpArg(int_val=v) for v in vals]
            )
        )

    @contextlib.contextmanager
    def _fake_tpu_worker_session(self) -> Generator["_FakeTpuWorkerSession", None, None]:
        tpu_dev = cast(torch.device, _FakeTpuDevice(0))
        fake_mod = types.ModuleType("torch_tpu")
        servicer = worker_server.TensorWorkerServicer(default_device="tpu:0")
        orig_bytes_to_tensor = worker_server.bytes_to_tensor

        def _fake_bytes_to_tensor(
            data: bytes,
            shape: Sequence[int],
            dtype_name: str,
            device: torch.device,
        ) -> torch.Tensor:
            cpu_t = orig_bytes_to_tensor(data, shape, dtype_name, torch.device("cpu"))
            return _FakeTpuTensor(cpu_t, _FakeTpuDevice(0)) if device.type == "tpu" else cpu_t

        class _ContextStub:
            def abort(self, code: grpc.StatusCode, details: str) -> None:
                raise AssertionError(f"unexpected gRPC abort ({code}): {details}")

            def is_active(self) -> bool:
                return True

        ctx = cast(grpc.ServicerContext, _ContextStub())
        with (
            mock.patch.dict("sys.modules", {"torch_tpu": fake_mod}),
            mock.patch.object(torchtpu_runtime, "resolve_device", return_value=tpu_dev),
            mock.patch.object(torchtpu_runtime, "sync"),
            mock.patch.object(worker_server, "bytes_to_tensor", side_effect=_fake_bytes_to_tensor),
        ):
            try:
                resp = servicer.CreateSession(
                    worker_pb2.CreateSessionRequest(device="tpu:0"), ctx
                )
                yield _FakeTpuWorkerSession(
                    servicer=servicer,
                    ctx=ctx,
                    sid=resp.session_id,
                    device=tpu_dev,
                    decode_cpu=orig_bytes_to_tensor,
                )
            finally:
                servicer.close()

    def test_worker_canonical_resolution_and_schema_traits(self) -> None:
        expected = (
            ("aten.nansum", torch.ops.aten.nansum),
            ("aten.nansum.default", torch.ops.aten.nansum.default),
            ("aten.nansum.out", torch.ops.aten.nansum.out),
            ("aten.logsumexp.out", torch.ops.aten.logsumexp.out),
        )
        for name, native_fn in expected:
            self.assertIs(worker_server.resolve_op(name), native_fn)

        default_traits = worker_server._inspect_op(  # pyright: ignore[reportPrivateUsage]
            "aten.nansum.default", torch.ops.aten.nansum.default
        )
        out_traits = worker_server._inspect_op(  # pyright: ignore[reportPrivateUsage]
            "aten.nansum.out", torch.ops.aten.nansum.out
        )
        self.assertTrue(default_traits.deterministic)
        self.assertFalse(default_traits.always_mutating)
        self.assertFalse(default_traits.may_alias)
        self.assertTrue(out_traits.deterministic)
        self.assertTrue(out_traits.always_mutating)
        self.assertIn("out", out_traits.write_kwarg_names)

        ro_tensor = torch.zeros((2,))
        with self.assertRaises(worker_server._ReadOnlyTensorError):  # pyright: ignore[reportPrivateUsage]
            worker_server._reject_read_only_mutation(  # pyright: ignore[reportPrivateUsage]
                "aten.nansum.out",
                torch.ops.aten.nansum.out,
                [torch.tensor([[1.0, float("nan")], [2.0, 3.0]]), [1]],
                {"out": ro_tensor},
                [ro_tensor],
            )

        sample = torch.tensor([[1.0, float("nan")], [2.0, 3.0]])
        with self.assertRaisesRegex(RuntimeError, "aten::nansum"):
            torch.ops.aten.nansum.default(_FakeTpuTensor(sample, _FakeTpuDevice(0)))

    def test_worker_tpu_decomp_eager_run_op_and_batch(self) -> None:
        sample = torch.tensor([[1.0, float("nan"), 2.0], [float("nan"), float("nan"), 3.0]])
        finite = torch.tensor([[-2.0, 0.5, 3.0], [1.0, -4.0, 2.0]])
        with self._fake_tpu_worker_session() as s:
            h_x = s.put(sample)
            h_f = s.put(finite)
            h_out = s.put(torch.zeros((2,), dtype=torch.float32))
            h_lse_out = s.put(torch.zeros((2,), dtype=torch.float32))

            r_def = s.servicer.RunOp(
                worker_pb2.RunOpRequest(
                    session_id=s.sid,
                    op="aten.nansum.default",
                    args=[
                        worker_pb2.OpArg(tensor_handle=h_x),
                        self._int_list_arg(1),
                        worker_pb2.OpArg(bool_val=True),
                    ],
                    kwargs=[
                        worker_pb2.NamedOpArg(
                            name="dtype", value=worker_pb2.OpArg(dtype_val="float64")
                        )
                    ],
                ),
                s.ctx,
            )
            self._assert_nansum_parity(
                s.get(int(r_def.result.tensor.handle)),
                torch.nansum(sample, dim=[1], keepdim=True, dtype=torch.float64),
            )

            r_out = s.servicer.RunOp(
                worker_pb2.RunOpRequest(
                    session_id=s.sid,
                    op="aten.nansum.out",
                    args=[worker_pb2.OpArg(tensor_handle=h_x), self._int_list_arg(1)],
                    kwargs=[
                        worker_pb2.NamedOpArg(
                            name="out", value=worker_pb2.OpArg(tensor_handle=h_out)
                        )
                    ],
                ),
                s.ctx,
            )
            want_dim1 = torch.nansum(sample, dim=[1])
            self._assert_nansum_parity(s.get(h_out), want_dim1)
            self._assert_nansum_parity(s.get(int(r_out.result.tensor.handle)), want_dim1)

            h_batch_out = s.put(torch.zeros((), dtype=torch.float32))
            batch = s.servicer.RunOps(
                worker_pb2.RunOpsRequest(
                    session_id=s.sid,
                    ops=[
                        worker_pb2.BatchOp(
                            op="aten.nansum.default",
                            args=[worker_pb2.OpArg(tensor_handle=h_x)],
                        ),
                        worker_pb2.BatchOp(
                            op="aten.nansum.out",
                            args=[worker_pb2.OpArg(tensor_handle=h_x)],
                            kwargs=[
                                worker_pb2.NamedOpArg(
                                    name="out", value=worker_pb2.OpArg(tensor_handle=h_batch_out)
                                )
                            ],
                        ),
                        worker_pb2.BatchOp(
                            op="aten.logsumexp.out",
                            args=[worker_pb2.OpArg(tensor_handle=h_f), self._int_list_arg(1)],
                            kwargs=[
                                worker_pb2.NamedOpArg(
                                    name="out", value=worker_pb2.OpArg(tensor_handle=h_lse_out)
                                )
                            ],
                        ),
                        worker_pb2.BatchOp(
                            op="aten.hardswish.default",
                            args=[worker_pb2.OpArg(tensor_handle=h_f)],
                        ),
                    ],
                ),
                s.ctx,
            )
            want_all = torch.nansum(sample)
            self._assert_nansum_parity(s.get(int(batch.results[0].tensor.handle)), want_all)
            self._assert_nansum_parity(s.get(h_batch_out), want_all)
            torch.testing.assert_close(s.get(h_lse_out), torch.logsumexp(finite, dim=[1]))
            torch.testing.assert_close(
                s.get(int(batch.results[3].tensor.handle)),
                torch.nn.functional.hardswish(finite),
            )
            # Subsequent RunOps invocations hit the cached decompositions without re-raising.
            self.assertEqual(
                _FakeTpuTensor.unimplemented_calls.count(torch.ops.aten.nansum.default), 1
            )
            self.assertEqual(
                _FakeTpuTensor.unimplemented_calls.count(torch.ops.aten.nansum.out), 1
            )

    def test_worker_tpu_decomp_tensor_stream(self) -> None:
        sample = torch.tensor([[1.0, float("nan"), 2.0], [float("nan"), float("nan"), 3.0]])
        finite = torch.tensor([[-2.0, 0.5, 3.0], [1.0, -4.0, 2.0]])
        with self._fake_tpu_worker_session() as s:
            h_x = s.put(sample)
            h_f = s.put(finite)
            h_buf = s.put(torch.zeros((2,), dtype=torch.float32))
            h_lse_buf = s.put(torch.zeros((2,), dtype=torch.float32))
            h_stream_out = (1 << 63) + 1
            h_stream_ret = (1 << 63) + 2
            h_stream_lse = (1 << 63) + 3
            reqs = [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=s.sid)),
                worker_pb2.StreamRequest(
                    intern_op=worker_pb2.StreamInternOp(op_id=1, op_name="aten.nansum.default")
                ),
                worker_pb2.StreamRequest(
                    run_op=worker_pb2.StreamRunOp(
                        op_id=1,
                        args=[worker_pb2.OpArg(tensor_handle=h_x)],
                        output_handles=[h_stream_out],
                    )
                ),
                worker_pb2.StreamRequest(
                    run_op=worker_pb2.StreamRunOp(
                        op="aten.nansum.out",
                        args=[worker_pb2.OpArg(tensor_handle=h_x), self._int_list_arg(1)],
                        kwargs=[
                            worker_pb2.NamedOpArg(
                                name="out", value=worker_pb2.OpArg(tensor_handle=h_buf)
                            )
                        ],
                        output_handles=[h_stream_ret],
                    )
                ),
                worker_pb2.StreamRequest(
                    run_op=worker_pb2.StreamRunOp(
                        op="aten.logsumexp.out",
                        args=[worker_pb2.OpArg(tensor_handle=h_f), self._int_list_arg(1)],
                        kwargs=[
                            worker_pb2.NamedOpArg(
                                name="out", value=worker_pb2.OpArg(tensor_handle=h_lse_buf)
                            )
                        ],
                        output_handles=[h_stream_lse],
                    )
                ),
                worker_pb2.StreamRequest(
                    get_tensor=worker_pb2.StreamGetTensor(request_id=1, handle=h_stream_out)
                ),
                worker_pb2.StreamRequest(
                    get_tensor=worker_pb2.StreamGetTensor(request_id=2, handle=h_buf)
                ),
                worker_pb2.StreamRequest(
                    get_tensor=worker_pb2.StreamGetTensor(request_id=3, handle=h_lse_buf)
                ),
            ]
            resps = list(s.servicer.TensorStream(iter(reqs), s.ctx))
            self.assertEqual(len(resps), 4)
            self.assertEqual(resps[0].WhichOneof("frame"), "stream_opened")
            self._assert_nansum_parity(s.decode_reply(resps[1].get_tensor_reply), torch.nansum(sample))
            self._assert_nansum_parity(
                s.decode_reply(resps[2].get_tensor_reply), torch.nansum(sample, dim=[1])
            )
            torch.testing.assert_close(
                s.decode_reply(resps[3].get_tensor_reply), torch.logsumexp(finite, dim=[1])
            )

    def test_worker_tpu_decomp_define_function_eager_and_compiled(self) -> None:
        sample = torch.tensor([[1.0, float("nan"), 2.0], [float("nan"), float("nan"), 3.0]])
        tpu_dev = cast(torch.device, _FakeTpuDevice(0))
        traced_targets: list[str] = []

        def _recording_backend(
            gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]
        ) -> Callable[..., Any]:
            del example_inputs
            traced_targets.extend(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
            return gm.forward

        ops = [
            worker_pb2.FunctionOp(
                op="aten.nansum.default", args=[worker_pb2.OpArg(value_slot=0)]
            ),
            worker_pb2.FunctionOp(
                op="aten.nansum.out",
                args=[worker_pb2.OpArg(value_slot=0), self._int_list_arg(1)],
                kwargs=[
                    worker_pb2.NamedOpArg(name="out", value=worker_pb2.OpArg(value_slot=1))
                ],
            ),
        ]

        def _compile_mod(mod: torch.nn.Module) -> Callable[..., Any]:
            return torch.compile(mod, backend=_recording_backend, fullgraph=True)

        # Compiled DefineFunction keeps canonical ATen ops so the compiler runs decompositions.
        with mock.patch.object(
            torchtpu_runtime,
            "compile_module",
            side_effect=_compile_mod,
        ):
            def_req = worker_pb2.DefineFunctionRequest(
                name="nansum_fn", num_inputs=2, ops=ops, output_slots=[2, 3], compile=True
            )
            fn_compiled = worker_server.compile_function(def_req, tpu_dev)
            self.assertIsNotNone(fn_compiled._compiled_entry)  # pyright: ignore[reportPrivateUsage]
            buf = torch.zeros((2,), dtype=torch.float32)
            outs = fn_compiled.execute([
                worker_memory.ResidentTensor(tensor=sample, read_only=False),
                worker_memory.ResidentTensor(tensor=buf, read_only=False),
            ])
            self._assert_nansum_parity(outs[0].tensor, torch.nansum(sample))
            self._assert_nansum_parity(outs[1].tensor, torch.nansum(sample, dim=[1]))
            self._assert_nansum_parity(buf, torch.nansum(sample, dim=[1]))
            self.assertIn("aten.nansum.default", traced_targets)
            self.assertIn("aten.nansum.out", traced_targets)

        # Eager DefineFunction (compile=False) lowers unimplemented ops via core_aten_decompositions.
        eager_req = worker_pb2.DefineFunctionRequest(
            name="nansum_eager_fn", num_inputs=2, ops=ops, output_slots=[2, 3], compile=False
        )
        outs_eager = worker_server.compile_function(eager_req, tpu_dev).execute([
            worker_memory.ResidentTensor(
                tensor=_FakeTpuTensor(sample, _FakeTpuDevice(0)), read_only=False
            ),
            worker_memory.ResidentTensor(
                tensor=_FakeTpuTensor(torch.zeros((2,), dtype=torch.float32), _FakeTpuDevice(0)),
                read_only=False,
            ),
        ])
        self._assert_nansum_parity(outs_eager[0].tensor.to("cpu"), torch.nansum(sample))
        self._assert_nansum_parity(outs_eager[1].tensor.to("cpu"), torch.nansum(sample, dim=[1]))

        # Compiled DefineFunction falling back to eager also lowers via core_aten_decompositions.
        worker_server._decomposed_overloads.clear()  # pyright: ignore[reportPrivateUsage]
        worker_server._lowered_op_names.clear()  # pyright: ignore[reportPrivateUsage]
        with mock.patch.object(
            torchtpu_runtime,
            "compile_module",
            side_effect=RuntimeError("tpu compile boom"),
        ):
            fallback_req = worker_pb2.DefineFunctionRequest(
                name="nansum_fallback_fn", num_inputs=2, ops=ops, output_slots=[2, 3], compile=True
            )
            with self.assertLogs(worker_server.__name__, level="WARNING"):
                fn_fallback = worker_server.compile_function(fallback_req, tpu_dev)
            self.assertIsNone(fn_fallback._compiled_entry)  # pyright: ignore[reportPrivateUsage]
            outs_fb = fn_fallback.execute([
                worker_memory.ResidentTensor(
                    tensor=_FakeTpuTensor(sample, _FakeTpuDevice(0)), read_only=False
                ),
                worker_memory.ResidentTensor(
                    tensor=_FakeTpuTensor(torch.zeros((2,), dtype=torch.float32), _FakeTpuDevice(0)),
                    read_only=False,
                ),
            ])
            self._assert_nansum_parity(outs_fb[0].tensor.to("cpu"), torch.nansum(sample))
            self._assert_nansum_parity(outs_fb[1].tensor.to("cpu"), torch.nansum(sample, dim=[1]))

    @unittest.skipUnless(torchtpu_runtime.is_torch_tpu_available(), "torch_tpu is not installed")
    def test_higher_order_while_loop_unsupported_canary(self) -> None:
        """Canary that fails when a torch_tpu upgrade adds higher_order.while_loop support."""
        _assert_torchtpu_while_loop_unsupported()

    def test_higher_order_while_loop_canary_detects_simulated_support(self) -> None:
        """Verifies the while_loop canary fails with planner guidance when support is simulated."""
        fake_mod = types.ModuleType("torch_tpu")
        py_kernels = cast(dict[object, object], getattr(torch.ops.higher_order.while_loop, "py_kernels"))
        dispatch_key: Any = getattr(torch._C, "DispatchKey")  # pyright: ignore[reportPrivateUsage]
        expected_msg = r"higher_order\.while_loop.*vxpu/pkg/router/.*native while_loop.*scan"
        orig_compile: Callable[..., Any] = torch.compile
        seen_backends: list[object] = []

        def fake_compile(fn: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
            seen_backends.append(kwargs.get("backend"))
            if kwargs.get("backend") == "tpu":
                return cast(Callable[..., Any], orig_compile(fn, backend="eager", fullgraph=True))
            return cast(Callable[..., Any], orig_compile(fn, **kwargs))

        def fail_on_call(*_args: object) -> Any:
            raise RuntimeError("example_value")

        with mock.patch.object(torchtpu_runtime, "_import_torch_tpu", return_value=fake_mod):
            with mock.patch.object(torchtpu_runtime, "try_default_tpu_device", return_value=None):
                _assert_torchtpu_while_loop_unsupported()
            with mock.patch.dict(py_kernels, {dispatch_key.PrivateUse1: object()}):
                with self.assertRaisesRegex(AssertionError, expected_msg):
                    _assert_torchtpu_while_loop_unsupported()
            with mock.patch.object(torchtpu_runtime, "try_default_tpu_device", return_value=torch.device("cpu")):
                with mock.patch.object(torch, "compile", return_value=fail_on_call):
                    _assert_torchtpu_while_loop_unsupported()
                with mock.patch.object(torch, "compile", side_effect=fake_compile):
                    with self.assertRaisesRegex(AssertionError, expected_msg):
                        _assert_torchtpu_while_loop_unsupported()
        self.assertIn("tpu", seen_backends)


_WHILE_LOOP_CANARY_MSG = (
    "torch_tpu now supports torch.ops.higher_order.while_loop ({reason}). "
    "Update the Go planner in vxpu/pkg/router/ to emit native while_loop on TPU "
    "and benchmark native while_loop against scan."
)


def _assert_torchtpu_while_loop_unsupported() -> None:
    """Asserts that torch_tpu does not yet support torch.ops.higher_order.while_loop."""
    torchtpu_runtime._import_torch_tpu()  # pyright: ignore[reportPrivateUsage]
    py_kernels = cast(Mapping[object, object], getattr(torch.ops.higher_order.while_loop, "py_kernels", {}))
    dispatch_key: Any = getattr(torch._C, "DispatchKey")  # pyright: ignore[reportPrivateUsage]
    for key_name in ("PrivateUse1", "TPU"):
        key: object = getattr(dispatch_key, key_name, None)
        if key is not None and key in py_kernels:
            raise AssertionError(_WHILE_LOOP_CANARY_MSG.format(reason=f"DispatchKey.{key_name} kernel registered"))

    tpu_dev = torchtpu_runtime.try_default_tpu_device()
    if tpu_dev is None:
        return
    while_loop_fn: Callable[..., Any] = getattr(_higher_order_ops, "while_loop")

    def two_step(step: torch.Tensor, acc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        def cond_fn(s: torch.Tensor, _a: torch.Tensor) -> torch.Tensor:
            return s < 2

        def body_fn(s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return s + 1, a + 1

        return cast(tuple[torch.Tensor, torch.Tensor], while_loop_fn(cond_fn, body_fn, (step, acc)))

    step = torch.zeros((), dtype=torch.int64, device=tpu_dev)
    acc = torch.ones((2,), dtype=torch.float32, device=tpu_dev)
    try:
        out_step, out_acc = torch.compile(two_step, backend="tpu", fullgraph=True)(step, acc)
        ok = torch.equal(out_step.cpu(), torch.tensor(2, dtype=torch.int64)) and torch.equal(
            out_acc.cpu(), torch.tensor([3.0, 3.0], dtype=torch.float32)
        )
    except (RuntimeError, NotImplementedError):
        return
    if ok:
        raise AssertionError(_WHILE_LOOP_CANARY_MSG.format(reason='torch.compile(..., backend="tpu") succeeded'))


@dataclass
class _FakeTpuWorkerSession:
    """Thin test handle around a patched TPU TensorWorkerServicer session."""

    servicer: worker_server.TensorWorkerServicer
    ctx: grpc.ServicerContext
    sid: str
    device: torch.device
    decode_cpu: Callable[[bytes, Sequence[int], str, torch.device], torch.Tensor]

    def put(self, tensor: torch.Tensor) -> int:
        resp = self.servicer.PutTensor(
            worker_pb2.PutTensorRequest(
                session_id=self.sid,
                shape=list(tensor.shape),
                dtype=worker_server.dtype_to_name(tensor.dtype),
                data=worker_server.tensor_to_bytes(tensor),
            ),
            self.ctx,
        )
        return int(resp.tensor.handle)

    def get(self, handle: int) -> torch.Tensor:
        resp = self.servicer.GetTensor(
            worker_pb2.GetTensorRequest(session_id=self.sid, handle=handle), self.ctx
        )
        return self.decode_cpu(resp.data, resp.tensor.shape, resp.tensor.dtype, torch.device("cpu"))

    def decode_reply(self, reply: worker_pb2.StreamGetTensorReply) -> torch.Tensor:
        return self.decode_cpu(
            reply.data, reply.tensor.shape, reply.tensor.dtype, torch.device("cpu")
        )


if __name__ == "__main__":
    unittest.main()
