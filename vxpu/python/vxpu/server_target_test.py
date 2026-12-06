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

"""Unit tests for VXPU_SERVER URI parsing and Python client connection dispatch."""

from __future__ import annotations

import gc
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

from vxpu.server_target import (
    DEFAULT_ROUTER_NAME,
    DEFAULT_ROUTER_PORT,
    ServerTarget,
    parse_server_target,
    resolve_server_spec,
    start_k8s_port_forward,
)

if TYPE_CHECKING:
    import grpc
    from vxpu import client, modeling, remote

_has_grpc = importlib.util.find_spec("grpc") is not None
if _has_grpc:
    import grpc
    from vxpu import client

_has_remote = _has_grpc and importlib.util.find_spec("torch") is not None
if _has_remote:
    from vxpu import remote

_has_modeling = (
    _has_remote and importlib.util.find_spec("transformers") is not None
)
if _has_modeling:
    from vxpu import modeling


class _FakeForward:
    """In-memory PortForwardHandle for testing start_k8s_port_forward."""

    def __init__(self, result: str | RuntimeError) -> None:
        self._result = result
        self.started = False
        self.stopped = False

    def start(self) -> str:
        self.started = True
        if isinstance(self._result, RuntimeError):
            raise self._result
        return self._result

    def stop(self) -> None:
        self.stopped = True


class TestParseServerTarget(unittest.TestCase):
    def test_valid_targets_match_go_cli(self) -> None:
        cases: list[tuple[str, ServerTarget]] = [
            (
                "10.0.0.5:50051",
                ServerTarget(kind="direct", address="10.0.0.5:50051"),
            ),
            (
                "localhost:50051",
                ServerTarget(kind="direct", address="localhost:50051"),
            ),
            (
                "[::1]:50051",
                ServerTarget(kind="direct", address="[::1]:50051"),
            ),
            (
                "grpc://10.0.0.5:50051",
                ServerTarget(kind="direct", address="10.0.0.5:50051"),
            ),
            (
                "GRPC://[::1]:50052",
                ServerTarget(kind="direct", address="[::1]:50052"),
            ),
            (
                "  grpc://vxpu-router.default.svc:50051  ",
                ServerTarget(
                    kind="direct", address="vxpu-router.default.svc:50051"
                ),
            ),
            (
                "k8s://",
                ServerTarget(
                    kind="k8s",
                    resource_kind="auto",
                    name=DEFAULT_ROUTER_NAME,
                    port=DEFAULT_ROUTER_PORT,
                ),
            ),
            (
                "K8S://",
                ServerTarget(
                    kind="k8s",
                    resource_kind="auto",
                    name=DEFAULT_ROUTER_NAME,
                    port=DEFAULT_ROUTER_PORT,
                ),
            ),
            (
                "k8s://?context=gke_proj_us-central1_cluster",
                ServerTarget(
                    kind="k8s",
                    context="gke_proj_us-central1_cluster",
                    resource_kind="auto",
                    name=DEFAULT_ROUTER_NAME,
                    port=DEFAULT_ROUTER_PORT,
                ),
            ),
            (
                "k8s://my-router",
                ServerTarget(
                    kind="k8s",
                    resource_kind="auto",
                    name="my-router",
                    port=DEFAULT_ROUTER_PORT,
                ),
            ),
            (
                "k8s://my-router:50052",
                ServerTarget(
                    kind="k8s",
                    resource_kind="auto",
                    name="my-router",
                    port=50052,
                ),
            ),
            (
                "k8s://ml-prod/my-router",
                ServerTarget(
                    kind="k8s",
                    namespace="ml-prod",
                    resource_kind="auto",
                    name="my-router",
                    port=DEFAULT_ROUTER_PORT,
                ),
            ),
            (
                "k8s://ml-prod/my-router:50052?context=prod-ctx",
                ServerTarget(
                    kind="k8s",
                    context="prod-ctx",
                    namespace="ml-prod",
                    resource_kind="auto",
                    name="my-router",
                    port=50052,
                ),
            ),
            (
                "k8s://svc/my-router:50053",
                ServerTarget(
                    kind="k8s",
                    resource_kind="svc",
                    name="my-router",
                    port=50053,
                ),
            ),
            (
                "k8s://service/my-router",
                ServerTarget(
                    kind="k8s",
                    resource_kind="svc",
                    name="my-router",
                    port=DEFAULT_ROUTER_PORT,
                ),
            ),
            (
                "k8s://pod/my-router",
                ServerTarget(
                    kind="k8s",
                    resource_kind="pod",
                    name="my-router",
                    port=DEFAULT_ROUTER_PORT,
                ),
            ),
            (
                "k8s://ml-prod/svc/my-router:50054?context=staging",
                ServerTarget(
                    kind="k8s",
                    context="staging",
                    namespace="ml-prod",
                    resource_kind="svc",
                    name="my-router",
                    port=50054,
                ),
            ),
            (
                "k8s://ml-prod/pod/my-router-0",
                ServerTarget(
                    kind="k8s",
                    namespace="ml-prod",
                    resource_kind="pod",
                    name="my-router-0",
                    port=DEFAULT_ROUTER_PORT,
                ),
            ),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(parse_server_target(raw), expected)

    def test_invalid_targets_match_go_cli(self) -> None:
        cases: list[tuple[str, str]] = [
            ("", "empty server target"),
            ("   ", "empty server target"),
            ("http://10.0.0.5:50051", "unsupported server URI scheme"),
            ("k8s:vxpu-router", "invalid k8s server URI"),
            ("grpc:localhost:50051", "invalid grpc server URI"),
            ("10.0.0.5", "expected host:port"),
            (":50051", "missing host"),
            ("10.0.0.5:0", "invalid port"),
            ("10.0.0.5:70000", "invalid port"),
            ("10.0.0.5:grpc", "invalid port"),
            ("10.0.0.5:+50051", "invalid port"),
            ("::1:50051", "expected host:port"),
            ("[::1]", "expected host:port"),
            ("[]:50051", "missing host"),
            ("grpc://", "missing host:port"),
            ("grpc://10.0.0.5", "expected host:port"),
            ("grpc://10.0.0.5:50051/extra", "without path"),
            ("grpc://10.0.0.5:50051?foo=bar", "without path"),
            ("grpc://user@10.0.0.5:50051", "without path"),
            ("k8s:///vxpu-router", "empty path segment"),
            ("k8s://default/", "empty path segment"),
            ("k8s://svc/", "empty path segment"),
            ("k8s://:50051", "missing target name"),
            ("k8s://default/deploy/vxpu-router", "unknown resource kind"),
            ("k8s://a/b/c/d", "too many path segments"),
            ("k8s://BAD_NS/vxpu-router", "invalid namespace"),
            ("k8s://default/BAD_NAME", "invalid target name"),
            ("k8s://default/vxpu-router:0", "invalid port"),
            ("k8s://?", "empty query"),
            ("k8s://?context=", "context query parameter must not be empty"),
            ("k8s://?context=a&context=b", "duplicate context"),
            ("k8s://?ns=default", "unknown query parameter"),
            ("k8s://?context=a;foo=b", "semicolon"),
            ("k8s://?context=%ZZ", "invalid URL escape"),
            ("k8s://vxpu-router#frag", "fragments are not supported"),
        ]
        for raw, err_substr in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as ctx:
                    parse_server_target(raw)
                self.assertIn(err_substr, str(ctx.exception))


class TestResolveServerSpec(unittest.TestCase):
    def test_precedence_explicit_then_vxpu_server_then_vxpu_router(self) -> None:
        self.assertEqual(
            resolve_server_spec(
                "10.0.0.1:50051",
                env={
                    "VXPU_SERVER": "invalid://ignored",
                    "VXPU_ROUTER": "10.0.0.2:50051",
                },
            ),
            "10.0.0.1:50051",
        )
        self.assertEqual(
            resolve_server_spec(
                "   ",
                env={
                    "VXPU_SERVER": "  k8s://ml/router?context=prod  ",
                    "VXPU_ROUTER": "10.0.0.2:50051",
                },
            ),
            "k8s://ml/router?context=prod",
        )
        self.assertEqual(
            resolve_server_spec(
                "",
                env={"VXPU_SERVER": "   ", "VXPU_ROUTER": " 10.0.0.2:50051 "},
            ),
            "10.0.0.2:50051",
        )
        self.assertEqual(resolve_server_spec("", env={}), "")


class TestStartK8sPortForward(unittest.TestCase):
    def test_auto_uses_service_first(self) -> None:
        calls: list[tuple[str, int, str | None, str | None]] = []
        created: list[_FakeForward] = []

        def factory(
            target: str,
            *,
            remote_port: int,
            namespace: str | None,
            context: str | None,
        ) -> _FakeForward:
            calls.append((target, remote_port, namespace, context))
            pf = _FakeForward("127.0.0.1:41001")
            created.append(pf)
            return pf

        target = parse_server_target("k8s://ml/router:50052?context=prod")
        addr, pf = start_k8s_port_forward(target, factory)
        self.assertEqual(addr, "127.0.0.1:41001")
        self.assertIs(pf, created[0])
        self.assertEqual(calls, [("svc/router", 50052, "ml", "prod")])
        self.assertTrue(pf.started)
        self.assertFalse(pf.stopped)

    def test_auto_falls_back_to_pod_when_service_not_found(self) -> None:
        calls: list[tuple[str, int, str | None, str | None]] = []
        created: list[_FakeForward] = []

        def factory(
            target: str,
            *,
            remote_port: int,
            namespace: str | None,
            context: str | None,
        ) -> _FakeForward:
            calls.append((target, remote_port, namespace, context))
            if target.startswith("svc/"):
                pf = _FakeForward(
                    RuntimeError(
                        'port-forward to svc/vxpu-router did not start: '
                        'Error from server (NotFound): services "vxpu-router" not found'
                    )
                )
            else:
                pf = _FakeForward("127.0.0.1:41002")
            created.append(pf)
            return pf

        target = parse_server_target("k8s://?context=dev")
        addr, pf = start_k8s_port_forward(target, factory)
        self.assertEqual(addr, "127.0.0.1:41002")
        self.assertIs(pf, created[1])
        self.assertTrue(created[0].stopped)
        self.assertFalse(created[1].stopped)
        self.assertEqual(
            calls,
            [
                ("svc/vxpu-router", 50051, None, "dev"),
                ("pod/vxpu-router", 50051, None, "dev"),
            ],
        )

    def test_auto_does_not_fall_back_on_non_not_found_error(self) -> None:
        calls: list[str] = []

        def factory(
            target: str,
            *,
            remote_port: int,
            namespace: str | None,
            context: str | None,
        ) -> _FakeForward:
            del remote_port, namespace, context
            calls.append(target)
            return _FakeForward(
                RuntimeError('context "missing" does not exist')
            )

        with self.assertRaises(RuntimeError) as ctx:
            start_k8s_port_forward(
                parse_server_target("k8s://?context=missing"), factory
            )
        self.assertIn('context "missing" does not exist', str(ctx.exception))
        self.assertEqual(calls, ["svc/vxpu-router"])

    def test_explicit_svc_does_not_fall_back_to_pod(self) -> None:
        calls: list[str] = []

        def factory(
            target: str,
            *,
            remote_port: int,
            namespace: str | None,
            context: str | None,
        ) -> _FakeForward:
            del remote_port, namespace, context
            calls.append(target)
            return _FakeForward(RuntimeError('services "vxpu-router" not found'))

        with self.assertRaises(RuntimeError):
            start_k8s_port_forward(
                parse_server_target("k8s://svc/vxpu-router"), factory
            )
        self.assertEqual(calls, ["svc/vxpu-router"])

    def test_explicit_pod_skips_service(self) -> None:
        calls: list[tuple[str, int, str | None, str | None]] = []

        def factory(
            target: str,
            *,
            remote_port: int,
            namespace: str | None,
            context: str | None,
        ) -> _FakeForward:
            calls.append((target, remote_port, namespace, context))
            return _FakeForward("127.0.0.1:41003")

        addr, _ = start_k8s_port_forward(
            parse_server_target("k8s://ml/pod/router-0:50055?context=c1"),
            factory,
        )
        self.assertEqual(addr, "127.0.0.1:41003")
        self.assertEqual(calls, [("pod/router-0", 50055, "ml", "c1")])


@unittest.skipUnless(_has_grpc, "requires grpc")
class TestPortForwardAndClientDispatch(unittest.TestCase):
    def test_port_forward_passes_context_namespace_and_port(self) -> None:
        for ctx_name in ("prod-ctx", "--kubeconfig=/tmp/evil"):
            with self.subTest(context=ctx_name):
                fake_proc = mock.MagicMock()
                fake_stdout = io.StringIO(
                    "Forwarding from 127.0.0.1:42123 -> 50052" + os.linesep
                )
                fake_proc.stdout = fake_stdout
                fake_proc.poll.return_value = None

                with mock.patch(
                    "subprocess.Popen", return_value=fake_proc
                ) as popen:
                    with client.PortForward(
                        "svc/my-router",
                        remote_port=50052,
                        namespace="ml-prod",
                        context=ctx_name,
                    ) as pf:
                        self.assertEqual(pf.address, "127.0.0.1:42123")
                    self.assertIsNone(pf.process)
                    self.assertTrue(fake_stdout.closed)
                    # Finalizer was disarmed by stop(); GC must not kill/wait again.
                    del pf
                    gc.collect()
                    popen.assert_called_once_with(
                        [
                            "kubectl",
                            "port-forward",
                            "svc/my-router",
                            ":50052",
                            "-n",
                            "ml-prod",
                            f"--context={ctx_name}",
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    fake_proc.kill.assert_called_once()
                    fake_proc.wait.assert_called_once()

    def test_port_forward_start_oserror_reports_launch_failure(self) -> None:
        with mock.patch(
            "subprocess.Popen", side_effect=FileNotFoundError("kubectl missing")
        ):
            pf = client.PortForward("svc/my-router")
            with self.assertRaises(RuntimeError) as ctx:
                pf.start()
        self.assertIn("failed to launch kubectl", str(ctx.exception))
        self.assertIn("kubectl missing", str(ctx.exception))
        self.assertIsNone(pf.process)

    def test_port_forward_start_error_output_and_stdout_closed_when_exited(
        self,
    ) -> None:
        for raw_output, expected_substr in (
            (
                'Error from server (NotFound): services "my-router" not found'
                + os.linesep,
                'services "my-router" not found',
            ),
            ("", "port-forward to svc/my-router did not start"),
        ):
            with self.subTest(raw_output=raw_output):
                fake_proc = mock.MagicMock()
                fake_stdout = io.StringIO(raw_output)
                fake_proc.stdout = fake_stdout
                fake_proc.poll.return_value = 1

                with mock.patch("subprocess.Popen", return_value=fake_proc):
                    pf = client.PortForward("svc/my-router")
                    with self.assertRaises(RuntimeError) as ctx:
                        pf.start()
                self.assertIn(expected_substr, str(ctx.exception))
                self.assertIsNone(pf.process)
                self.assertTrue(fake_stdout.closed)
                fake_proc.kill.assert_not_called()
                fake_proc.wait.assert_called_once()

    def test_port_forward_start_interruption_cleans_up_process_and_pipe(
        self,
    ) -> None:
        class _InterruptingStdout:
            def __init__(self) -> None:
                self.closed = False

            def __iter__(self) -> _InterruptingStdout:
                return self

            def __next__(self) -> str:
                raise KeyboardInterrupt("interrupted")

            def close(self) -> None:
                self.closed = True

        fake_proc = mock.MagicMock()
        fake_stdout = _InterruptingStdout()
        fake_proc.stdout = fake_stdout
        fake_proc.poll.return_value = None

        with mock.patch("subprocess.Popen", return_value=fake_proc):
            pf = client.PortForward("svc/my-router")
            with self.assertRaises(KeyboardInterrupt):
                pf.start()

        self.assertIsNone(pf.process)
        self.assertTrue(fake_stdout.closed)
        fake_proc.kill.assert_called_once()
        fake_proc.wait.assert_called_once()

    def test_port_forward_drains_stdout_and_disarms_finalizer_on_stop(
        self,
    ) -> None:
        real_popen = subprocess.Popen
        script = (
            "import sys; "
            "print('Forwarding from 127.0.0.1:42125 -> 50051', flush=True); "
            "sys.stdout.write('x' * 200000); "
            "sys.stdout.flush()"
        )

        def spawn_writer(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
            del args
            return real_popen([sys.executable, "-c", script], **kwargs)

        with mock.patch("subprocess.Popen", side_effect=spawn_writer):
            pf = client.PortForward("svc/my-router")
            addr = pf.start()
            proc = pf.process
            assert proc is not None
            stdout = proc.stdout
            assert stdout is not None
            try:
                self.assertEqual(addr, "127.0.0.1:42125")
                # Child writes >64KB pipe buffer and must exit without blocking.
                self.assertEqual(proc.wait(timeout=5), 0)
            finally:
                pf.stop()
            self.assertIsNone(pf.process)
            self.assertTrue(stdout.closed)
            # Finalizer was disarmed by stop(); GC must not fail or re-run it.
            del pf
            gc.collect()

    def test_port_forward_gc_finalizer_kills_process_and_closes_stdout(
        self,
    ) -> None:
        real_popen = subprocess.Popen
        script = (
            "import time; "
            "print('Forwarding from 127.0.0.1:42126 -> 50051', flush=True); "
            "time.sleep(60)"
        )

        def spawn_sleeper(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
            del args
            return real_popen([sys.executable, "-c", script], **kwargs)

        proc: subprocess.Popen[str] | None = None
        try:
            with mock.patch("subprocess.Popen", side_effect=spawn_sleeper):
                pf: client.PortForward | None = client.PortForward(
                    "svc/my-router"
                )
                addr = pf.start()
                self.assertEqual(addr, "127.0.0.1:42126")
                proc = pf.process
                assert proc is not None
                stdout = proc.stdout
                assert stdout is not None
                self.assertIsNone(proc.poll())
                # Drop the PortForward without calling stop().
                pf = None
                gc.collect()

            self.assertNotEqual(proc.wait(timeout=5), 0)
            self.assertTrue(stdout.closed)
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()

    def test_client_stops_port_forward_on_channel_error_and_close_error(
        self,
    ) -> None:
        # If grpc.insecure_channel raises, Client.__init__ must stop PortForward.
        fake_pf = mock.MagicMock(spec=client.PortForward)
        fake_pf.start.return_value = "127.0.0.1:43002"
        with (
            mock.patch.dict(
                os.environ,
                {"VXPU_SERVER": "k8s://svc/my-router", "VXPU_ROUTER": ""},
            ),
            mock.patch.object(client, "PortForward", return_value=fake_pf),
            mock.patch.object(
                grpc, "insecure_channel", side_effect=RuntimeError("chan boom")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "chan boom"):
                client.Client()
        fake_pf.stop.assert_called_once()

        # If channel.close() raises, Client.close() still stops PortForward.
        fake_pf2 = mock.MagicMock(spec=client.PortForward)
        fake_pf2.start.return_value = "127.0.0.1:43003"
        fake_chan = mock.MagicMock()
        fake_chan.close.side_effect = RuntimeError("close boom")
        with (
            mock.patch.dict(
                os.environ,
                {"VXPU_SERVER": "k8s://svc/my-router", "VXPU_ROUTER": ""},
            ),
            mock.patch.object(client, "PortForward", return_value=fake_pf2),
            mock.patch.object(grpc, "insecure_channel", return_value=fake_chan),
        ):
            c = client.Client()
            with self.assertRaisesRegex(RuntimeError, "close boom"):
                c.close()
        fake_pf2.stop.assert_called_once()
        # A subsequent close should not stop the already-cleared forward again.
        fake_chan.close.side_effect = None
        c.close()
        fake_pf2.stop.assert_called_once()

    def test_client_direct_vxpu_server_skips_port_forward(self) -> None:
        for env_val, want_addr in (
            ("10.0.0.5:50051", "10.0.0.5:50051"),
            ("grpc://10.0.0.6:50052", "10.0.0.6:50052"),
        ):
            with self.subTest(env_val=env_val):
                with mock.patch.dict(
                    os.environ,
                    {"VXPU_SERVER": env_val, "VXPU_ROUTER": "10.0.0.9:50051"},
                ):
                    with mock.patch.object(client, "PortForward") as pf_cls:
                        with client.Client() as c:
                            self.assertEqual(c.address, want_addr)
                        pf_cls.assert_not_called()

    def test_client_k8s_vxpu_server_starts_and_stops_port_forward(self) -> None:
        fake_pf = mock.MagicMock(spec=client.PortForward)
        fake_pf.start.return_value = "127.0.0.1:43001"
        with mock.patch.dict(
            os.environ,
            {
                "VXPU_SERVER": "k8s://ml/svc/my-router:50052?context=prod",
                "VXPU_ROUTER": "",
            },
        ):
            with mock.patch.object(
                client, "PortForward", return_value=fake_pf
            ) as pf_cls:
                with client.Client() as c:
                    self.assertEqual(c.address, "127.0.0.1:43001")
                    pf_cls.assert_called_once_with(
                        "svc/my-router",
                        remote_port=50052,
                        namespace="ml",
                        context="prod",
                    )
                    fake_pf.start.assert_called_once()
                    fake_pf.stop.assert_not_called()
                fake_pf.stop.assert_called_once()

    def test_client_precedence_and_legacy_vxpu_router_and_default(self) -> None:
        # Explicit argument beats malformed VXPU_SERVER.
        with mock.patch.dict(
            os.environ,
            {"VXPU_SERVER": "http://bad", "VXPU_ROUTER": "10.0.0.2:50051"},
        ):
            with mock.patch.object(client, "PortForward") as pf_cls:
                with client.Client("grpc://10.0.0.1:50051") as c:
                    self.assertEqual(c.address, "10.0.0.1:50051")
                pf_cls.assert_not_called()

        # Legacy VXPU_ROUTER fallback works when VXPU_SERVER is unset.
        with mock.patch.dict(
            os.environ, {"VXPU_SERVER": "", "VXPU_ROUTER": "10.0.0.2:50051"}
        ):
            with mock.patch.object(client, "PortForward") as pf_cls:
                with client.Client() as c:
                    self.assertEqual(c.address, "10.0.0.2:50051")
                pf_cls.assert_not_called()

        # Default localhost:50051 when neither argument nor env is set.
        with mock.patch.dict(os.environ, {"VXPU_SERVER": "", "VXPU_ROUTER": ""}):
            with mock.patch.object(client, "PortForward") as pf_cls:
                with client.Client() as c:
                    self.assertEqual(c.address, "localhost:50051")
                pf_cls.assert_not_called()

        # Malformed VXPU_SERVER raises ValueError.
        with mock.patch.dict(os.environ, {"VXPU_SERVER": "http://bad"}):
            with self.assertRaises(ValueError):
                client.Client()


@unittest.skipUnless(_has_modeling, "requires torch, transformers, and grpc")
class TestModelingConnectionDispatch(unittest.TestCase):
    def _make_fake_artifact(self, tmpdir: str) -> None:
        manifest: dict[str, Any] = {
            "config": {
                "model_type": "llama",
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
            },
            "source": {"commit_sha": "main"},
        }
        with open(os.path.join(tmpdir, "manifest.json"), "w") as f:
            json.dump(manifest, f)
        for name in client.ARTIFACT_FILES:
            path = os.path.join(tmpdir, name)
            if not os.path.exists(path):
                with open(path, "wb") as f:
                    f.write(b"")

    def test_from_pretrained_honors_vxpu_server_direct_and_k8s(self) -> None:
        from transformers import GenerationConfig

        fake_session = mock.MagicMock()
        fake_session.session_id = "sess-1"

        with tempfile.TemporaryDirectory() as tmpdir:
            self._make_fake_artifact(tmpdir)

            # Direct VXPU_SERVER=grpc://host:port skips PortForward.
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "VXPU_SERVER": "grpc://10.0.0.5:50051",
                        "VXPU_ROUTER": "10.0.0.9:50051",
                    },
                ),
                mock.patch.object(
                    GenerationConfig,
                    "from_pretrained",
                    return_value=GenerationConfig(),
                ),
                mock.patch.object(client, "PortForward") as pf_cls,
                mock.patch.object(
                    client.Client, "load_artifact", return_value=fake_session
                ),
            ):
                model = modeling.AutoModelForCausalLM.from_pretrained(
                    "org/model", artifact_dir=tmpdir
                )
                try:
                    self.assertEqual(model.client.address, "10.0.0.5:50051")
                    pf_cls.assert_not_called()
                finally:
                    model.close()

            # VXPU_SERVER=k8s://... opens and closes PortForward cleanly.
            fake_pf = mock.MagicMock(spec=client.PortForward)
            fake_pf.start.return_value = "127.0.0.1:44001"
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "VXPU_SERVER": "k8s://ml/svc/my-router:50052?context=prod",
                        "VXPU_ROUTER": "",
                    },
                ),
                mock.patch.object(
                    GenerationConfig,
                    "from_pretrained",
                    return_value=GenerationConfig(),
                ),
                mock.patch.object(
                    client, "PortForward", return_value=fake_pf
                ) as pf_cls,
                mock.patch.object(
                    client.Client, "load_artifact", return_value=fake_session
                ),
            ):
                model = modeling.AutoModelForCausalLM.from_pretrained(
                    "org/model", artifact_dir=tmpdir
                )
                self.assertEqual(model.client.address, "127.0.0.1:44001")
                pf_cls.assert_called_once_with(
                    "svc/my-router",
                    remote_port=50052,
                    namespace="ml",
                    context="prod",
                )
                fake_pf.start.assert_called_once()
                fake_pf.stop.assert_not_called()
                model.close()
                fake_pf.stop.assert_called_once()

            # Malformed VXPU_SERVER fails before exporting.
            with (
                mock.patch.dict(os.environ, {"VXPU_SERVER": "http://bad"}),
                mock.patch.object(modeling, "_export_into") as export_fn,
            ):
                with self.assertRaises(ValueError):
                    modeling.AutoModelForCausalLM.from_pretrained(
                        "org/model",
                        artifact_dir=os.path.join(tmpdir, "missing"),
                    )
                export_fn.assert_not_called()

            # Explicit router= overrides malformed VXPU_SERVER.
            with (
                mock.patch.dict(os.environ, {"VXPU_SERVER": "http://bad"}),
                mock.patch.object(
                    GenerationConfig,
                    "from_pretrained",
                    return_value=GenerationConfig(),
                ),
                mock.patch.object(client, "PortForward") as pf_cls,
                mock.patch.object(
                    client.Client, "load_artifact", return_value=fake_session
                ),
            ):
                model = modeling.AutoModelForCausalLM.from_pretrained(
                    "org/model",
                    router="10.0.0.8:50051",
                    artifact_dir=tmpdir,
                )
                try:
                    self.assertEqual(model.client.address, "10.0.0.8:50051")
                    pf_cls.assert_not_called()
                finally:
                    model.close()

    def test_modeling_stops_port_forward_when_client_close_raises(self) -> None:
        from transformers import GenerationConfig

        fake_session = mock.MagicMock()
        fake_session.session_id = "sess-1"

        with tempfile.TemporaryDirectory() as tmpdir:
            self._make_fake_artifact(tmpdir)

            # On from_pretrained failure, forward.stop() runs even if client.close() raises.
            fake_pf = mock.MagicMock(spec=client.PortForward)
            fake_pf.start.return_value = "127.0.0.1:44002"
            with (
                mock.patch.dict(
                    os.environ,
                    {"VXPU_SERVER": "k8s://svc/my-router", "VXPU_ROUTER": ""},
                ),
                mock.patch.object(
                    GenerationConfig,
                    "from_pretrained",
                    return_value=GenerationConfig(),
                ),
                mock.patch.object(client, "PortForward", return_value=fake_pf),
                mock.patch.object(
                    client.Client,
                    "load_artifact",
                    side_effect=RuntimeError("load boom"),
                ),
                mock.patch.object(
                    client.Client,
                    "close",
                    side_effect=RuntimeError("close boom"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "close boom"):
                    modeling.AutoModelForCausalLM.from_pretrained(
                        "org/model", artifact_dir=tmpdir
                    )
            fake_pf.stop.assert_called_once()

            # On model.close(), forward.stop() runs and clears _forward even if client.close() raises.
            fake_pf2 = mock.MagicMock(spec=client.PortForward)
            fake_pf2.start.return_value = "127.0.0.1:44003"
            with (
                mock.patch.dict(
                    os.environ,
                    {"VXPU_SERVER": "k8s://svc/my-router", "VXPU_ROUTER": ""},
                ),
                mock.patch.object(
                    GenerationConfig,
                    "from_pretrained",
                    return_value=GenerationConfig(),
                ),
                mock.patch.object(client, "PortForward", return_value=fake_pf2),
                mock.patch.object(
                    client.Client, "load_artifact", return_value=fake_session
                ),
            ):
                model = modeling.AutoModelForCausalLM.from_pretrained(
                    "org/model", artifact_dir=tmpdir
                )
            with mock.patch.object(
                model.client, "close", side_effect=RuntimeError("close boom")
            ):
                with self.assertRaisesRegex(RuntimeError, "close boom"):
                    model.close()
            fake_pf2.stop.assert_called_once()
            # Calling close() again should not invoke stop() a second time.
            model.close()
            fake_pf2.stop.assert_called_once()


@unittest.skipUnless(_has_remote, "requires torch and grpc")
class TestRemoteSessionLifecycle(unittest.TestCase):
    def test_remote_session_stops_port_forward_on_channel_error(self) -> None:
        fake_pf = mock.MagicMock(spec=client.PortForward)
        fake_pf.start.return_value = "127.0.0.1:45001"
        with (
            mock.patch.dict(
                os.environ,
                {"VXPU_SERVER": "k8s://svc/my-router", "VXPU_ROUTER": ""},
            ),
            mock.patch.object(client, "PortForward", return_value=fake_pf),
            mock.patch.object(
                grpc, "insecure_channel", side_effect=RuntimeError("chan boom")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "chan boom"):
                remote.RemoteSession(
                    router="",
                    device="cpu",
                    target="pod/vxpu-router",
                    namespace="",
                    timeout=30.0,
                )
        fake_pf.stop.assert_called_once()

    def test_remote_session_close_stops_port_forward_on_channel_close_error(
        self,
    ) -> None:
        fake_pf = mock.MagicMock(spec=client.PortForward)
        fake_pf.start.return_value = "127.0.0.1:45002"
        fake_chan = mock.MagicMock()
        fake_chan.close.side_effect = RuntimeError("close boom")
        fake_stub = mock.MagicMock()
        fake_stub.CreateSession.side_effect = RuntimeError("create boom")
        with (
            mock.patch.dict(
                os.environ,
                {"VXPU_SERVER": "k8s://svc/my-router", "VXPU_ROUTER": ""},
            ),
            mock.patch.object(client, "PortForward", return_value=fake_pf),
            mock.patch.object(grpc, "insecure_channel", return_value=fake_chan),
            mock.patch.object(
                remote.worker_pb2_grpc,
                "TensorWorkerStub",
                return_value=fake_stub,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "close boom"):
                remote.RemoteSession(
                    router="",
                    device="cpu",
                    target="pod/vxpu-router",
                    namespace="",
                    timeout=30.0,
                )
        fake_pf.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
