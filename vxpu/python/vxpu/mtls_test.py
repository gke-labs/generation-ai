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

"""Tests for vxpu.mtls server credentials and coordinator SPIFFE interceptor."""

from collections.abc import Mapping, Sequence
from concurrent import futures
import os
import subprocess
import tempfile
import unittest

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from . import mtls


def _health_check(channel: grpc.Channel, timeout: float = 5.0) -> health_pb2.HealthCheckResponse:
    rpc = channel.unary_unary(
        "/grpc.health.v1.Health/Check",
        request_serializer=health_pb2.HealthCheckRequest.SerializeToString,
        response_deserializer=health_pb2.HealthCheckResponse.FromString,
    )
    return rpc(health_pb2.HealthCheckRequest(), timeout=timeout)


def _health_watch_first(channel: grpc.Channel, timeout: float = 5.0) -> health_pb2.HealthCheckResponse:
    rpc = channel.unary_stream(
        "/grpc.health.v1.Health/Watch",
        request_serializer=health_pb2.HealthCheckRequest.SerializeToString,
        response_deserializer=health_pb2.HealthCheckResponse.FromString,
    )
    stream = rpc(health_pb2.HealthCheckRequest(), timeout=timeout)
    try:
        return next(stream)
    finally:
        stream.cancel()


def _run_openssl(args: list[str]) -> None:
    res = subprocess.run(["openssl", *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"openssl {' '.join(args)} failed: {res.stderr}")


def _mint_ca(work_dir: str, prefix: str = "ca") -> tuple[str, str]:
    key_path = os.path.join(work_dir, f"{prefix}.key")
    cert_path = os.path.join(work_dir, f"{prefix}.crt")
    cfg_path = os.path.join(work_dir, f"{prefix}.cnf")
    cfg_lines = [
        "[req]",
        "distinguished_name = dn",
        "x509_extensions = v3_ca",
        "prompt = no",
        "[dn]",
        f"CN = {prefix}",
        "[v3_ca]",
        "basicConstraints = critical,CA:TRUE,pathlen:0",
        "keyUsage = critical,keyCertSign,cRLSign",
    ]
    with open(cfg_path, "w", encoding="utf-8") as f:
        for line in cfg_lines:
            f.write(line)
            f.write(os.linesep)
    _run_openssl(["ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", key_path])
    _run_openssl(
        [
            "req",
            "-new",
            "-x509",
            "-key",
            key_path,
            "-out",
            cert_path,
            "-days",
            "1",
            "-config",
            cfg_path,
        ]
    )
    return cert_path, key_path


def _mint_leaf(
    work_dir: str,
    name: str,
    ca_cert: str,
    ca_key: str,
    san: str,
    eku: str,
) -> tuple[str, str]:
    key_path = os.path.join(work_dir, f"{name}.key")
    csr_path = os.path.join(work_dir, f"{name}.csr")
    cert_path = os.path.join(work_dir, f"{name}.crt")
    ext_path = os.path.join(work_dir, f"{name}.ext")
    _run_openssl(["ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", key_path])
    _run_openssl(["req", "-new", "-key", key_path, "-subj", f"/CN={name}", "-out", csr_path])
    lines = [
        "basicConstraints = critical,CA:FALSE",
        "keyUsage = critical,digitalSignature",
        f"extendedKeyUsage = {eku}",
    ]
    if san:
        lines.append(f"subjectAltName = {san}")
    with open(ext_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line)
            f.write(os.linesep)
    _run_openssl(
        [
            "x509",
            "-req",
            "-in",
            csr_path,
            "-CA",
            ca_cert,
            "-CAkey",
            ca_key,
            "-CAcreateserial",
            "-out",
            cert_path,
            "-days",
            "1",
            "-extfile",
            ext_path,
        ]
    )
    return cert_path, key_path


def _write_tls_dir(target_dir: str, ca_cert: str, leaf_cert: str, leaf_key: str) -> None:
    os.makedirs(target_dir, exist_ok=True)
    for dst_name, src_path in (("ca.crt", ca_cert), ("tls.crt", leaf_cert), ("tls.key", leaf_key)):
        with open(src_path, "rb") as src, open(os.path.join(target_dir, dst_name), "wb") as dst:
            dst.write(src.read())


class _FakeAbortError(Exception):
    def __init__(self, code: grpc.StatusCode, details: str) -> None:
        super().__init__(f"{code}: {details}")
        self.code = code
        self.details = details


class _FakeContext:
    def __init__(self, auth: Mapping[str, Sequence[bytes]]) -> None:
        self._auth = auth

    def auth_context(self) -> Mapping[str, Sequence[bytes]]:
        return self._auth

    def peer(self) -> str:
        return "ipv4:127.0.0.1:12345"

    def abort(self, code: grpc.StatusCode, details: str) -> object:
        raise _FakeAbortError(code, details)


class ServerMTLSTest(unittest.TestCase):
    def test_grpc_server_accepts_coordinator_and_rejects_unauthorized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ca_cert, ca_key = _mint_ca(tmp, "ca")
            other_ca_cert, other_ca_key = _mint_ca(tmp, "other-ca")

            # Include DNS:localhost alongside the single SPIFFE URI SAN so Python's
            # grpc.secure_channel hostname check passes during in-process tests.
            agent_cert, agent_key = _mint_leaf(
                tmp,
                "agent",
                ca_cert,
                ca_key,
                "URI:spiffe://cluster.local/ns/default/sa/vxpu-agent,DNS:localhost",
                "serverAuth",
            )
            agent_dir = os.path.join(tmp, "agent-tls")
            _write_tls_dir(agent_dir, ca_cert, agent_cert, agent_key)

            coord_cert, coord_key = _mint_leaf(
                tmp,
                "coord",
                ca_cert,
                ca_key,
                "URI:spiffe://cluster.local/ns/default/sa/vxpu-router",
                "clientAuth",
            )
            wrong_id_cert, wrong_id_key = _mint_leaf(
                tmp,
                "wrong-id",
                ca_cert,
                ca_key,
                "URI:spiffe://cluster.local/ns/default/sa/vxpu-agent",
                "clientAuth",
            )
            wrong_ns_cert, wrong_ns_key = _mint_leaf(
                tmp,
                "wrong-ns",
                ca_cert,
                ca_key,
                "URI:spiffe://cluster.local/ns/other/sa/vxpu-router",
                "clientAuth",
            )
            multi_uri_cert, multi_uri_key = _mint_leaf(
                tmp,
                "multi-uri",
                ca_cert,
                ca_key,
                "URI:spiffe://cluster.local/ns/default/sa/vxpu-router,URI:spiffe://cluster.local/ns/default/sa/extra",
                "clientAuth",
            )
            dns_spoof_cert, dns_spoof_key = _mint_leaf(
                tmp,
                "dns-spoof",
                ca_cert,
                ca_key,
                "DNS:spiffe://cluster.local/ns/default/sa/vxpu-router",
                "clientAuth",
            )
            untrusted_cert, untrusted_key = _mint_leaf(
                tmp,
                "untrusted",
                other_ca_cert,
                other_ca_key,
                "URI:spiffe://cluster.local/ns/default/sa/vxpu-router",
                "clientAuth",
            )

            server_mtls = mtls.load_server_mtls(agent_dir)
            self.assertEqual(server_mtls.identity, "spiffe://cluster.local/ns/default/sa/vxpu-agent")
            self.assertEqual(server_mtls.expected_coordinator, "spiffe://cluster.local/ns/default/sa/vxpu-router")

            server = grpc.server(
                futures.ThreadPoolExecutor(max_workers=4),
                interceptors=[server_mtls.interceptor],
            )
            health_servicer = health.HealthServicer()
            health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
            health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)  # pyright: ignore[reportUnknownMemberType]
            port = mtls.bind_port(server, "127.0.0.1:0", server_mtls)
            self.assertGreater(port, 0)
            server.start()
            try:
                addr = f"127.0.0.1:{port}"
                with open(ca_cert, "rb") as f:
                    ca_bytes = f.read()

                def dial(cert_path: str | None, key_path: str | None) -> grpc.Channel:
                    cert_bytes: bytes | None = None
                    key_bytes: bytes | None = None
                    if cert_path is not None and key_path is not None:
                        with open(cert_path, "rb") as f:
                            cert_bytes = f.read()
                        with open(key_path, "rb") as f:
                            key_bytes = f.read()
                    creds = grpc.ssl_channel_credentials(
                        root_certificates=ca_bytes,
                        private_key=key_bytes,
                        certificate_chain=cert_bytes,
                    )
                    return grpc.secure_channel(
                        addr,
                        creds,
                        options=[("grpc.ssl_target_name_override", "localhost")],
                    )

                # Valid coordinator certificate succeeds on unary and streaming RPCs.
                with dial(coord_cert, coord_key) as ch:
                    resp = _health_check(ch)
                    self.assertEqual(resp.status, health_pb2.HealthCheckResponse.SERVING)
                    first = _health_watch_first(ch)
                    self.assertEqual(first.status, health_pb2.HealthCheckResponse.SERVING)

                # Plaintext caller is rejected.
                with grpc.insecure_channel(addr) as ch:
                    with self.assertRaises(grpc.RpcError):
                        _health_check(ch, timeout=3.0)

                # TLS caller without client certificate is rejected.
                with dial(None, None) as ch:
                    with self.assertRaises(grpc.RpcError):
                        _health_check(ch, timeout=3.0)

                # Untrusted CA and serverAuth-only certs are rejected at handshake.
                for cert_path, key_path in ((untrusted_cert, untrusted_key), (agent_cert, agent_key)):
                    with dial(cert_path, key_path) as ch:
                        with self.assertRaises(grpc.RpcError):
                            _health_check(ch, timeout=3.0)

                # Wrong-identity, wrong-namespace, multi-URI, and DNS-spoof client certs
                # pass TLS verification and are rejected by CoordinatorSPIFFEInterceptor.
                for cert_path, key_path in (
                    (wrong_id_cert, wrong_id_key),
                    (wrong_ns_cert, wrong_ns_key),
                    (multi_uri_cert, multi_uri_key),
                    (dns_spoof_cert, dns_spoof_key),
                ):
                    with dial(cert_path, key_path) as ch:
                        with self.assertRaises(grpc.RpcError) as ctx:
                            _health_check(ch)
                        self.assertEqual(ctx.exception.code(), grpc.StatusCode.PERMISSION_DENIED)
                        with self.assertRaises(grpc.RpcError) as sctx:
                            _health_watch_first(ch)
                        self.assertEqual(sctx.exception.code(), grpc.StatusCode.PERMISSION_DENIED)
            finally:
                server.stop(0)

    def test_load_server_mtls_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ca_cert, ca_key = _mint_ca(tmp, "ca")
            vm_cert, vm_key = _mint_leaf(
                tmp,
                "vm",
                ca_cert,
                ca_key,
                "URI:spiffe://cluster.local/ns/prod/vm/gpu-1",
                "serverAuth",
            )
            vm_dir = os.path.join(tmp, "vm-tls")
            _write_tls_dir(vm_dir, ca_cert, vm_cert, vm_key)
            loaded = mtls.load_server_mtls(vm_dir)
            self.assertEqual(loaded.identity, "spiffe://cluster.local/ns/prod/vm/gpu-1")
            self.assertEqual(loaded.expected_coordinator, "spiffe://cluster.local/ns/prod/sa/vxpu-router")

            # Coordinator cert is rejected as a server credential.
            coord_cert, coord_key = _mint_leaf(
                tmp,
                "coord",
                ca_cert,
                ca_key,
                "URI:spiffe://cluster.local/ns/default/sa/vxpu-router",
                "clientAuth",
            )
            coord_dir = os.path.join(tmp, "coord-tls")
            _write_tls_dir(coord_dir, ca_cert, coord_cert, coord_key)
            with self.assertRaises(ValueError):
                mtls.load_server_mtls(coord_dir)

            # Certificate with zero URI SANs is rejected.
            no_san_cert, no_san_key = _mint_leaf(tmp, "nosan", ca_cert, ca_key, "", "serverAuth")
            no_san_dir = os.path.join(tmp, "nosan-tls")
            _write_tls_dir(no_san_dir, ca_cert, no_san_cert, no_san_key)
            with self.assertRaises(ValueError):
                mtls.load_server_mtls(no_san_dir)

            # Certificate with two URI SANs is rejected.
            two_uri_cert, two_uri_key = _mint_leaf(
                tmp,
                "twouri",
                ca_cert,
                ca_key,
                "URI:spiffe://cluster.local/ns/default/sa/vxpu-agent,URI:spiffe://cluster.local/ns/default/vm/a",
                "serverAuth",
            )
            two_uri_dir = os.path.join(tmp, "twouri-tls")
            _write_tls_dir(two_uri_dir, ca_cert, two_uri_cert, two_uri_key)
            with self.assertRaises(ValueError):
                mtls.load_server_mtls(two_uri_dir)

            # Empty directory path and missing files fail fast.
            with self.assertRaises(ValueError):
                mtls.load_server_mtls("")
            with self.assertRaises(FileNotFoundError):
                mtls.load_server_mtls(os.path.join(tmp, "does-not-exist"))

    def test_interceptor_requires_tls_1_3(self) -> None:
        interceptor = mtls.CoordinatorSPIFFEInterceptor("spiffe://cluster.local/ns/default/sa/vxpu-router")
        ctx = _FakeContext(
            {
                "ssl_tls_version": [b"TLSv1.2"],
                "peer_uri": [b"spiffe://cluster.local/ns/default/sa/vxpu-router"],
            }
        )
        with self.assertRaises(_FakeAbortError) as err:
            interceptor._authorize(ctx)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(err.exception.code, grpc.StatusCode.UNAUTHENTICATED)

    def test_coordinator_spiffe_rejects_malformed_uris(self) -> None:
        bad_uris = [
            "spiffe://@cluster.local/ns/default/sa/vxpu-agent",
            "spiffe://user@cluster.local/ns/default/sa/vxpu-agent",
            "spiffe://cluster.local/ns/%2e%2e/sa/vxpu-agent",
            "spiffe://cluster.local/ns/default/sa/vxpu%2dagent",
            "spiffe://cluster.local/ns/default/vm/a%2fb",
            "spiffe://cluster.local:443/ns/default/sa/vxpu-agent",
            "spiffe://cluster.local/ns/default/sa/vxpu-agent?k=v",
            "spiffe://cluster.local/ns/default/sa/vxpu-agent#frag",
            "spiffe://cluster.local/ns/../sa/vxpu-agent",
            "spiffe://cluster.local/ns/default/sa/vxpu-router",
        ]
        for uri in bad_uris:
            with self.subTest(uri=uri), self.assertRaises(ValueError):
                mtls._coordinator_spiffe_for_agent(uri)  # pyright: ignore[reportPrivateUsage]


if __name__ == "__main__":
    unittest.main()
