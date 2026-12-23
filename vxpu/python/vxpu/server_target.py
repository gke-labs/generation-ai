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

"""Unified VXPU_SERVER URI parsing and target resolution for Python clients.

Mirrors the Go CLI grammar in ``vxpu/cmd/vxpu/server.go`` so Python clients
(``vxpu.client.Client``, ``vxpu.AutoModelForCausalLM``, and ``vxpu.remote``)
and the ``vxpu`` CLI accept the exact same ``VXPU_SERVER`` specifications.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import re
from typing import Literal, Protocol, TypeVar
from urllib.parse import unquote_plus

from . import plan

SERVER_ENV_VAR = "VXPU_SERVER"
LEGACY_ROUTER_ENV_VAR = "VXPU_ROUTER"
KUBERNETES_SERVICE_HOST_ENV_VAR = "KUBERNETES_SERVICE_HOST"
KUBECONFIG_ENV_VAR = "KUBECONFIG"
SERVICE_ACCOUNT_NAMESPACE_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"
DEFAULT_ROUTER_NAME = "vxpu-router"
DEFAULT_ROUTER_PORT = 50051

ServerTargetKind = Literal["direct", "k8s"]
K8sResourceKind = Literal["auto", "svc", "pod"]

_DNS1123_LABEL_RE = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
_DNS1123_SUBDOMAIN_RE = re.compile(
    r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$"
)
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


class PortForwardHandle(Protocol):
    """Lifecycle surface of a Kubernetes port-forward tunnel."""

    def start(self) -> str: ...

    def stop(self) -> None: ...


_PF_co = TypeVar("_PF_co", bound=PortForwardHandle, covariant=True)


class PortForwardFactory(Protocol[_PF_co]):
    """Constructs a port-forward tunnel for a Kubernetes target."""

    def __call__(
        self,
        target: str,
        *,
        remote_port: int,
        namespace: str | None,
        context: str | None,
    ) -> _PF_co: ...


@dataclasses.dataclass(frozen=True)
class ServerTarget:
    """Parsed router connection target from an explicit argument or VXPU_SERVER."""

    kind: ServerTargetKind
    address: str = ""
    context: str = ""
    namespace: str = ""
    resource_kind: K8sResourceKind = "auto"
    name: str = ""
    port: int = 0


def resolve_server_spec(
    explicit: str = "", *, env: Mapping[str, str] | None = None
) -> str:
    """Chooses the router target specification from an argument or environment.

    Precedence is: explicit argument, then ``VXPU_SERVER``, then
    ``VXPU_ROUTER``. Returns an empty string when none is set.
    """
    if stripped := explicit.strip():
        return stripped
    env_server = plan.env_text(SERVER_ENV_VAR, "", env=env)[0].strip()
    if env_server:
        return env_server
    return plan.env_text(LEGACY_ROUTER_ENV_VAR, "", env=env)[0].strip()


def parse_server_target(raw: str) -> ServerTarget:
    """Parses a router target specification.

    Supported forms are ``k8s://[namespace/][svc|pod/]name[:port][?context=CTX]``,
    ``grpc://host:port``, and ``host:port``. Raises ``ValueError`` for
    malformed or unsupported specifications.
    """
    spec = raw.strip()
    if not spec:
        raise ValueError("empty server target")
    if "://" in spec:
        scheme, rest = spec.split("://", 1)
        scheme_lower = scheme.lower()
        if scheme_lower == "k8s":
            return _parse_k8s_server_target(rest, spec)
        if scheme_lower == "grpc":
            return _parse_direct_server_target(rest, spec)
        raise ValueError(
            f"unsupported server URI scheme {scheme!r} in {spec!r} "
            "(supported: k8s://, grpc://, or host:port)"
        )
    lower = spec.lower()
    if lower.startswith("k8s:"):
        raise ValueError(
            f"invalid k8s server URI {spec!r}: expected "
            "k8s://[namespace/][svc|pod/]name[:port][?context=CTX]"
        )
    if lower.startswith("grpc:"):
        raise ValueError(
            f"invalid grpc server URI {spec!r}: expected grpc://host:port"
        )
    return _parse_direct_server_target(spec, spec)


def in_cluster(*, env: Mapping[str, str] | None = None) -> bool:
    """Reports whether the process should use in-cluster Kubernetes defaults.

    Returns True when ``KUBERNETES_SERVICE_HOST`` is set and ``KUBECONFIG`` is
    empty, so an explicit kubeconfig targeting another cluster takes precedence.
    """
    return bool(
        plan.env_text(KUBERNETES_SERVICE_HOST_ENV_VAR, "", env=env)[0].strip()
    ) and not plan.env_text(KUBECONFIG_ENV_VAR, "", env=env)[0].strip()


def in_cluster_namespace(path: str | None = None) -> str:
    """Reads the pod namespace from the mounted Kubernetes service-account file."""
    try:
        with open(SERVICE_ACCOUNT_NAMESPACE_PATH if path is None else path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def in_cluster_service_address(
    target: ServerTarget,
    *,
    env: Mapping[str, str] | None = None,
    namespace_path: str | None = None,
) -> str | None:
    """Returns cluster Service DNS for an in-cluster k8s target, or None to port-forward."""
    if (
        target.kind != "k8s"
        or target.context
        or target.resource_kind not in ("auto", "svc")
        or not in_cluster(env=env)
    ):
        return None
    name = target.name or DEFAULT_ROUTER_NAME
    port = target.port or DEFAULT_ROUTER_PORT
    namespace = target.namespace or in_cluster_namespace(namespace_path)
    return f"{name}.{namespace}.svc:{port}" if namespace else f"{name}:{port}"


def default_in_cluster_address(
    *,
    target: str = "",
    namespace: str = "",
    env: Mapping[str, str] | None = None,
    namespace_path: str | None = None,
) -> str | None:
    """Resolves the default router fallback to Service DNS when running in-cluster."""
    if not in_cluster(env=env):
        return None
    trimmed, ns = target.strip(), namespace.strip()
    if ns and not _is_dns1123_label(ns):
        return None
    if not trimmed or trimmed == f"pod/{DEFAULT_ROUTER_NAME}":
        parsed = ServerTarget(
            kind="k8s",
            namespace=ns,
            resource_kind="auto",
            name=DEFAULT_ROUTER_NAME,
            port=DEFAULT_ROUTER_PORT,
        )
    else:
        kind, sep, name = trimmed.partition("/")
        if (
            not sep
            or "/" in name
            or _parse_k8s_resource_kind(kind) != "svc"
            or not _is_dns1123_subdomain(name)
        ):
            return None
        parsed = ServerTarget(
            kind="k8s",
            namespace=ns,
            resource_kind="svc",
            name=name,
            port=DEFAULT_ROUTER_PORT,
        )
    return in_cluster_service_address(parsed, env=env, namespace_path=namespace_path)


def start_k8s_port_forward(
    target: ServerTarget, factory: PortForwardFactory[_PF_co]
) -> tuple[str, _PF_co]:
    """Starts a Kubernetes port-forward tunnel for a parsed ``k8s://`` target.

    When ``target.resource_kind`` is ``"auto"``, tries ``svc/<name>`` first and
    falls back to ``pod/<name>`` if the Service is not found.
    """
    if target.kind != "k8s":
        raise ValueError(f"expected k8s server target, got {target.kind!r}")
    namespace = target.namespace or None
    context = target.context or None

    if target.resource_kind == "pod":
        return _start_one(
            factory, f"pod/{target.name}", target.port, namespace, context
        )
    if target.resource_kind == "svc":
        return _start_one(
            factory, f"svc/{target.name}", target.port, namespace, context
        )

    try:
        return _start_one(
            factory, f"svc/{target.name}", target.port, namespace, context
        )
    except RuntimeError as svc_err:
        if "not found" not in str(svc_err).lower():
            raise
        try:
            return _start_one(
                factory, f"pod/{target.name}", target.port, namespace, context
            )
        except RuntimeError as pod_err:
            if "not found" in str(pod_err).lower():
                location = (
                    f"{target.namespace}/{target.name}"
                    if target.namespace
                    else target.name
                )
                raise RuntimeError(
                    f"router {location} not found as a Service or Pod; "
                    f"start it with `vxpu up` or check {SERVER_ENV_VAR}"
                ) from pod_err
            raise


def _start_one(
    factory: PortForwardFactory[_PF_co],
    k8s_target: str,
    remote_port: int,
    namespace: str | None,
    context: str | None,
) -> tuple[str, _PF_co]:
    forward = factory(
        k8s_target,
        remote_port=remote_port,
        namespace=namespace,
        context=context,
    )
    try:
        address = forward.start()
    except BaseException:
        forward.stop()
        raise
    return address, forward


def _parse_direct_server_target(host_port: str, orig: str) -> ServerTarget:
    if not host_port:
        raise ValueError(f"invalid server target {orig!r}: missing host:port")
    if any(ch in "/?#@" or ch.isspace() for ch in host_port):
        raise ValueError(
            f"invalid server target {orig!r}: expected host:port without "
            "path, query, fragment, userinfo, or whitespace"
        )
    host, port_str = _split_host_port(host_port, orig)
    if not host:
        raise ValueError(f"invalid server target {orig!r}: missing host")
    try:
        port = _parse_tcp_port(port_str)
    except ValueError as e:
        raise ValueError(f"invalid server target {orig!r}: {e}") from None
    normalized = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    return ServerTarget(kind="direct", address=normalized)


def _split_host_port(host_port: str, orig: str) -> tuple[str, str]:
    if host_port.startswith("["):
        end = host_port.find("]")
        if end < 0 or end + 1 >= len(host_port) or host_port[end + 1] != ":":
            raise ValueError(
                f"invalid server target {orig!r}: missing port in address (expected host:port)"
            )
        host = host_port[1:end]
        port_str = host_port[end + 2 :]
        if "[" in host or "]" in host or ":" in port_str or "[" in port_str or "]" in port_str:
            raise ValueError(
                f"invalid server target {orig!r}: invalid host:port (expected host:port)"
            )
        return host, port_str
    if "[" in host_port or "]" in host_port:
        raise ValueError(
            f"invalid server target {orig!r}: invalid host:port (expected host:port)"
        )
    colon_count = host_port.count(":")
    if colon_count == 0:
        raise ValueError(
            f"invalid server target {orig!r}: missing port in address (expected host:port)"
        )
    if colon_count > 1:
        raise ValueError(
            f"invalid server target {orig!r}: too many colons in address (expected host:port)"
        )
    host, port_str = host_port.split(":", 1)
    return host, port_str


def _parse_k8s_server_target(rest: str, orig: str) -> ServerTarget:
    if "#" in rest:
        raise ValueError(
            f"invalid k8s server URI {orig!r}: fragments are not supported"
        )
    context = ""
    if "?" in rest:
        path_part, query_part = rest.split("?", 1)
        context = _parse_k8s_query(query_part, orig)
    else:
        path_part = rest

    if not path_part:
        return ServerTarget(
            kind="k8s",
            context=context,
            resource_kind="auto",
            name=DEFAULT_ROUTER_NAME,
            port=DEFAULT_ROUTER_PORT,
        )
    if "@" in path_part or any(ch.isspace() for ch in path_part):
        raise ValueError(
            f"invalid k8s server URI {orig!r}: unexpected whitespace or userinfo"
        )
    segs = path_part.split("/")
    if any(not seg for seg in segs):
        raise ValueError(
            f"invalid k8s server URI {orig!r}: empty path segment"
        )

    namespace = ""
    resource_kind: K8sResourceKind = "auto"
    if len(segs) == 1:
        name_port = segs[0]
    elif len(segs) == 2:
        rk = _parse_k8s_resource_kind(segs[0])
        if rk is not None:
            resource_kind = rk
        else:
            namespace = segs[0]
        name_port = segs[1]
    elif len(segs) == 3:
        namespace = segs[0]
        rk = _parse_k8s_resource_kind(segs[1])
        if rk is None:
            raise ValueError(
                f"invalid k8s server URI {orig!r}: unknown resource kind "
                f"{segs[1]!r} (expected svc or pod)"
            )
        resource_kind = rk
        name_port = segs[2]
    else:
        raise ValueError(
            f"invalid k8s server URI {orig!r}: too many path segments "
            "(expected k8s://[namespace/][svc|pod/]name[:port])"
        )

    if namespace and not _is_dns1123_label(namespace):
        raise ValueError(
            f"invalid k8s server URI {orig!r}: invalid namespace {namespace!r}: "
            "must be a lowercase DNS-1123 label"
        )

    name, sep, port_str = name_port.partition(":")
    if not name:
        raise ValueError(
            f"invalid k8s server URI {orig!r}: missing target name"
        )
    if not _is_dns1123_subdomain(name):
        raise ValueError(
            f"invalid k8s server URI {orig!r}: invalid target name {name!r}: "
            "must be a lowercase DNS-1123 subdomain"
        )
    port = DEFAULT_ROUTER_PORT
    if sep:
        try:
            port = _parse_tcp_port(port_str)
        except ValueError as e:
            raise ValueError(f"invalid k8s server URI {orig!r}: {e}") from None

    return ServerTarget(
        kind="k8s",
        context=context,
        namespace=namespace,
        resource_kind=resource_kind,
        name=name,
        port=port,
    )


def _parse_k8s_query(query: str, orig: str) -> str:
    if not query:
        raise ValueError(f"invalid k8s server URI {orig!r}: empty query string")
    if ";" in query:
        raise ValueError(
            f"invalid k8s server URI {orig!r}: parsing query: invalid semicolon separator"
        )
    context = ""
    seen_context = False
    for pair in query.split("&"):
        if not pair:
            continue
        key_raw, _, val_raw = pair.partition("=")
        key = _unquote_query_component(key_raw, orig)
        val = _unquote_query_component(val_raw, orig)
        if key != "context":
            raise ValueError(
                f"invalid k8s server URI {orig!r}: unknown query parameter "
                f"{key!r} (supported: context)"
            )
        if seen_context:
            raise ValueError(
                f"invalid k8s server URI {orig!r}: duplicate context query parameter"
            )
        seen_context = True
        ctx_name = val.strip()
        if not ctx_name:
            raise ValueError(
                f"invalid k8s server URI {orig!r}: context query parameter must not be empty"
            )
        context = ctx_name
    return context


def _unquote_query_component(text: str, orig: str) -> str:
    idx = 0
    while (pos := text.find("%", idx)) != -1:
        if (
            pos + 2 >= len(text)
            or text[pos + 1] not in _HEX_DIGITS
            or text[pos + 2] not in _HEX_DIGITS
        ):
            raise ValueError(
                f"invalid k8s server URI {orig!r}: parsing query: invalid URL escape"
            )
        idx = pos + 3
    return unquote_plus(text)


def _parse_k8s_resource_kind(raw: str) -> K8sResourceKind | None:
    lower = raw.lower()
    if lower in ("svc", "service", "services"):
        return "svc"
    if lower in ("pod", "pods"):
        return "pod"
    return None


def _parse_tcp_port(raw: str) -> int:
    if not raw:
        raise ValueError("missing port")
    if not (raw.isascii() and raw.isdigit()):
        raise ValueError(
            f"invalid port {raw!r} (must be an integer from 1 to 65535)"
        )
    port = int(raw)
    if port < 1 or port > 65535:
        raise ValueError(
            f"invalid port {raw!r} (must be an integer from 1 to 65535)"
        )
    return port


def _is_dns1123_label(value: str) -> bool:
    return len(value) <= 63 and _DNS1123_LABEL_RE.match(value) is not None


def _is_dns1123_subdomain(value: str) -> bool:
    return len(value) <= 253 and _DNS1123_SUBDOMAIN_RE.match(value) is not None
