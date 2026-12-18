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

"""SPIFFE mTLS credentials, caller-identity verification, and bootstrap helpers for Python gRPC servers."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent import futures
from dataclasses import dataclass
from pathlib import Path
import signal
import ssl
import sys
import threading
from typing import Protocol, TypeVar
from urllib.parse import urlsplit, urlunsplit

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

_SAN_OID_DER: bytes = b"\x55\x1d\x11"  # 2.5.29.17 (id-ce-subjectAltName)
_PEM_BEGIN: str = "-----BEGIN CERTIFICATE-----"
_PEM_END: str = "-----END CERTIFICATE-----"
_TReq = TypeVar("_TReq")
_TResp = TypeVar("_TResp")
_TIn = TypeVar("_TIn")
_TOut = TypeVar("_TOut")


class _AuthContext(Protocol):
    def auth_context(self) -> Mapping[str, Sequence[bytes] | bytes]: ...
    def peer(self) -> str: ...
    def abort(self, code: grpc.StatusCode, details: str) -> object: ...


def _auth_values(auth: Mapping[str, Sequence[bytes] | bytes], key: str) -> list[bytes]:
    raw = auth.get(key)
    if raw is None:
        return []
    return [raw] if isinstance(raw, bytes) else list(raw)


def _read_tlv(data: bytes, offset: int) -> tuple[int, bytes, int]:
    if offset + 2 > len(data):
        raise ValueError("truncated ASN.1 DER element")
    tag, first_len = data[offset], data[offset + 1]
    offset += 2
    if first_len < 0x80:
        length = first_len
    else:
        n = first_len & 0x7F
        if n == 0 or offset + n > len(data):
            raise ValueError("invalid ASN.1 DER length")
        length = int.from_bytes(data[offset : offset + n], "big")
        offset += n
    if offset + length > len(data):
        raise ValueError("ASN.1 DER element exceeds buffer")
    return tag, data[offset : offset + length], offset + length


def _iter_tlv(data: bytes) -> Iterator[tuple[int, bytes]]:
    pos = 0
    while pos < len(data):
        tag, val, pos = _read_tlv(data, pos)
        yield tag, val


def _cert_uri_sans(cert_pem: bytes) -> list[str]:
    text = cert_pem.decode("ascii")
    start, end = text.find(_PEM_BEGIN), text.find(_PEM_END)
    if start < 0 or end < start:
        raise ValueError("tls.crt does not contain a PEM certificate")
    der = ssl.PEM_cert_to_DER_cert(text[start : end + len(_PEM_END)])

    cert_tag, cert_seq, _ = _read_tlv(der, 0)
    tbs_tag, tbs, _ = _read_tlv(cert_seq, 0)
    if cert_tag != 0x30 or tbs_tag != 0x30:
        raise ValueError("certificate is not an ASN.1 SEQUENCE")

    uris: list[str] = []
    for el_tag, el_val in _iter_tlv(tbs):
        if el_tag != 0xA3:  # [3] EXPLICIT Extensions
            continue
        ext_seq_tag, ext_seq, _ = _read_tlv(el_val, 0)
        if ext_seq_tag != 0x30:
            raise ValueError("extensions field is not a SEQUENCE")
        for etag, ext in _iter_tlv(ext_seq):
            if etag != 0x30:
                continue
            oid_tag, oid_val, fpos = _read_tlv(ext, 0)
            if oid_tag != 0x06 or oid_val != _SAN_OID_DER:
                continue
            val_tag, val_bytes, fpos = _read_tlv(ext, fpos)
            if val_tag == 0x01:  # optional critical BOOLEAN
                val_tag, val_bytes, _ = _read_tlv(ext, fpos)
            gn_tag, gn_seq, _ = _read_tlv(val_bytes, 0)
            if val_tag != 0x04 or gn_tag != 0x30:
                raise ValueError("malformed SubjectAltName extension")
            uris.extend(gval.decode("utf-8") for gtag, gval in _iter_tlv(gn_seq) if gtag == 0x86)
    return uris


def _coordinator_spiffe_for_agent(uri: str) -> str:
    parsed = urlsplit(uri)
    if (
        parsed.scheme != "spiffe"
        or not parsed.netloc
        or ":" in parsed.netloc
        or "@" in parsed.netloc
        or "%" in uri
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or urlunsplit(parsed) != uri
    ):
        raise ValueError(f"invalid SPIFFE URI {uri!r}")
    parts = parsed.path.split("/")
    if len(parts) != 5 or parts[0] != "" or parts[1] != "ns":
        raise ValueError(f"SPIFFE URI {uri!r} does not match /ns/<ns>/<kind>/<name>")
    namespace, kind, name = parts[2], parts[3], parts[4]
    if not namespace or namespace in (".", "..") or not name or name in (".", ".."):
        raise ValueError(f"SPIFFE URI {uri!r} has invalid path segment")
    if not ((kind == "sa" and name == "vxpu-agent") or kind == "vm"):
        raise ValueError(f"server certificate URI {uri!r} is not a vxpu agent identity")
    return f"spiffe://{parsed.netloc}/ns/{namespace}/sa/vxpu-router"


class CoordinatorSPIFFEInterceptor(grpc.ServerInterceptor):
    """Rejects RPCs whose client certificate lacks TLS 1.3 or the coordinator SPIFFE URI SAN."""

    def __init__(self, expected_uri: str) -> None:
        self._expected_uri: str = expected_uri
        self._expected_bytes: bytes = expected_uri.encode("utf-8")

    def _authorize(self, context: _AuthContext) -> None:
        auth = context.auth_context()
        tls_versions = _auth_values(auth, "ssl_tls_version")
        if tls_versions != [b"TLSv1.3"]:
            presented_tls = ",".join(v.decode("utf-8", errors="replace") for v in tls_versions) or "none"
            print(
                f"[vxpu] refused mTLS RPC from peer={context.peer()} tls={presented_tls} reason=TLS 1.3 required",
                file=sys.stderr,
                flush=True,
            )
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "mTLS requires TLS 1.3")

        uris = _auth_values(auth, "peer_uri")
        if uris != [self._expected_bytes]:
            presented = ",".join(u.decode("utf-8", errors="replace") for u in uris) or "none"
            print(
                f"[vxpu] refused mTLS RPC from peer={context.peer()} uri={presented} expected={self._expected_uri}",
                file=sys.stderr,
                flush=True,
            )
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "caller SPIFFE identity is not authorized")

    def _guard(
        self,
        fn: Callable[[_TIn, grpc.ServicerContext], _TOut],
    ) -> Callable[[_TIn, grpc.ServicerContext], _TOut]:
        def wrapped(request: _TIn, context: grpc.ServicerContext) -> _TOut:
            self._authorize(context)
            return fn(request, context)

        return wrapped

    def intercept_service(
        self,
        continuation: Callable[[grpc.HandlerCallDetails], grpc.RpcMethodHandler[_TReq, _TResp] | None],
        handler_call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler[_TReq, _TResp] | None:
        handler = continuation(handler_call_details)
        if handler is None:
            return None
        des, ser = handler.request_deserializer, handler.response_serializer
        if handler.unary_unary is not None:
            return grpc.unary_unary_rpc_method_handler(self._guard(handler.unary_unary), des, ser)
        if handler.unary_stream is not None:
            return grpc.unary_stream_rpc_method_handler(self._guard(handler.unary_stream), des, ser)
        if handler.stream_unary is not None:
            return grpc.stream_unary_rpc_method_handler(self._guard(handler.stream_unary), des, ser)
        if handler.stream_stream is not None:
            return grpc.stream_stream_rpc_method_handler(self._guard(handler.stream_stream), des, ser)
        return handler


@dataclass(frozen=True)
class ServerMTLS:
    """Loaded server mTLS credentials and coordinator SPIFFE interceptor."""

    credentials: grpc.ServerCredentials
    interceptor: grpc.ServerInterceptor
    identity: str
    expected_coordinator: str


def load_server_mtls(tls_dir: str) -> ServerMTLS:
    """Loads ca.crt, tls.crt, and tls.key from tls_dir for coordinator-authenticated mTLS."""
    if not tls_dir:
        raise ValueError("tls_dir must not be empty")
    base = Path(tls_dir)
    ca_path, cert_path, key_path = base / "ca.crt", base / "tls.crt", base / "tls.key"

    # Validate PEM format and certificate/key pairing on startup before binding.
    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    ssl_ctx.load_verify_locations(cafile=str(ca_path))

    ca_pem, cert_pem, key_pem = ca_path.read_bytes(), cert_path.read_bytes(), key_path.read_bytes()
    uris = _cert_uri_sans(cert_pem)
    if len(uris) != 1:
        raise ValueError(f"server certificate must carry exactly 1 URI SAN, got {len(uris)}")
    identity = uris[0]
    expected_coordinator = _coordinator_spiffe_for_agent(identity)

    creds = grpc.ssl_server_credentials([(key_pem, cert_pem)], root_certificates=ca_pem, require_client_auth=True)
    return ServerMTLS(
        credentials=creds,
        interceptor=CoordinatorSPIFFEInterceptor(expected_coordinator),
        identity=identity,
        expected_coordinator=expected_coordinator,
    )


def bind_port(server: grpc.Server, address: str, server_mtls: ServerMTLS | None) -> int:
    """Binds a gRPC server to address with mTLS when server_mtls is set, else plaintext."""
    if server_mtls is not None:
        return server.add_secure_port(address, server_mtls.credentials)
    return server.add_insecure_port(address)


def add_tls_argument(parser: argparse.ArgumentParser) -> None:
    """Adds the standard --tls-dir flag for coordinator mTLS to parser."""
    parser.add_argument(
        "--tls-dir",
        default="",
        help="directory containing ca.crt, tls.crt, and tls.key for coordinator mTLS; empty serves plaintext",
    )


def new_grpc_server(
    max_workers: int = 10,
    max_message_bytes: int | None = None,
    server_mtls: ServerMTLS | None = None,
) -> grpc.Server:
    """Creates a gRPC server with keepalive options, optional mTLS, and Health SERVING."""
    # Clients ping to keep port-forward tunnels alive through long RPCs; accept them.
    options: list[tuple[str, int]] = [
        ("grpc.http2.min_recv_ping_interval_without_data_ms", 10000),
        ("grpc.keepalive_permit_without_calls", 1),
        ("grpc.http2.max_pings_without_data", 0),
    ]
    if max_message_bytes is not None:
        options += [
            ("grpc.max_receive_message_length", max_message_bytes),
            ("grpc.max_send_message_length", max_message_bytes),
        ]
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        interceptors=[server_mtls.interceptor] if server_mtls is not None else None,
        options=options,
    )
    health_servicer = health.HealthServicer()
    health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)  # pyright: ignore[reportUnknownMemberType]
    return server


def serve(
    server: grpc.Server,
    bind_addrs: Sequence[str],
    server_mtls: ServerMTLS | None,
    label: str,
    ready_message: str,
    on_close: Callable[[], None] | None = None,
) -> None:
    """Binds, starts, and runs a gRPC server until termination or SIGTERM/SIGINT."""
    last_addr = ""
    for addr in bind_addrs:
        last_addr = addr
        if bind_port(server, addr, server_mtls) != 0:
            break
    else:
        if on_close is not None:
            on_close()
        raise RuntimeError(f"failed to bind {label} on {last_addr}")

    prev = None
    if threading.current_thread() is threading.main_thread():
        prev = signal.signal(signal.SIGTERM, lambda _s, _f: sys.exit(0))
    server.start()
    print(ready_message, flush=True)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop(0)
        if prev is not None:
            signal.signal(signal.SIGTERM, prev)
        if on_close is not None:
            on_close()
