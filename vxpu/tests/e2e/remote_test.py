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

"""End-to-end test for vxpu.remote TensorWorker and torch.compile through vxpu-router.

Verifies eager remote execution, torch.compile forward and backward parity with
local CPU PyTorch, GetSessionStats reporting, and clean teardown on disable().
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import copy

import torch
from torch import nn

import vxpu.remote


def _manual_seed(seed: int) -> None:
    fn: Callable[[int], object] = getattr(torch, "manual_seed")
    fn(seed)


def _backward(loss: torch.Tensor) -> None:
    fn: Callable[[], object] = getattr(loss, "backward")
    fn()


class _SmallMLP(nn.Module):
    """Two-layer MLP exercising linear ops, GELU activation, and autograd."""

    def __init__(self, in_features: int = 16, hidden: int = 32, out_features: int = 8) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h: torch.Tensor = self.fc1(x)
        h = self.act(h)
        out: torch.Tensor = self.fc2(h)
        return out


def _compute_local_reference(
    base_model: _SmallMLP,
    x_eager: torch.Tensor,
    x_train: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Computes local CPU reference outputs and gradients before enabling vxpu.remote."""
    with torch.no_grad():
        ref_eager: torch.Tensor = base_model(x_eager)

    ref_train_model = copy.deepcopy(base_model)
    ref_out: torch.Tensor = ref_train_model(x_train)
    ref_loss = ref_out.pow(2).mean()
    _backward(ref_loss)

    ref_grads: dict[str, torch.Tensor] = {}
    for name, param in ref_train_model.named_parameters():
        if param.grad is None:
            raise AssertionError(f"expected local gradient for parameter {name}")
        ref_grads[name] = param.grad.detach().clone()

    return ref_eager.detach().clone(), ref_loss.detach().clone(), ref_grads


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify vxpu.remote TensorWorker and torch.compile end-to-end through vxpu-router"
    )
    parser.add_argument(
        "--router",
        default="",
        help="vxpu-router gRPC address (host:port); omit to port-forward pod/vxpu-router",
    )
    args = parser.parse_args()
    router: str = args.router

    _manual_seed(0)
    base_model = _SmallMLP()
    x_eager_cpu = torch.randn(4, 16)
    x_train_cpu = torch.randn(4, 16)

    ref_eager, ref_loss, ref_grads = _compute_local_reference(base_model, x_eager_cpu, x_train_cpu)

    session = vxpu.remote.enable(router=router, device="cpu")
    try:
        # 1. Verify eager remote PyTorch execution matches local CPU PyTorch.
        eager_model = copy.deepcopy(base_model).to("cuda")
        x_eager_remote = x_eager_cpu.to("cuda")
        with torch.no_grad():
            remote_eager: torch.Tensor = eager_model(x_eager_remote)
        if not isinstance(remote_eager, vxpu.remote.RemoteTensor):
            raise AssertionError(f"expected RemoteTensor from eager forward, got {type(remote_eager).__name__}")
        torch.testing.assert_close(remote_eager.cpu(), ref_eager, rtol=1e-4, atol=1e-5)

        # 2. Verify torch.compile forward and backward gradients match local CPU PyTorch.
        train_model = copy.deepcopy(base_model).to("cuda")
        x_train_remote = x_train_cpu.to("cuda")
        compiled_model: Callable[[torch.Tensor], torch.Tensor] = torch.compile(
            train_model, backend=vxpu.remote.backend
        )
        compiled_out = compiled_model(x_train_remote)
        if not isinstance(compiled_out, vxpu.remote.RemoteTensor):
            raise AssertionError(
                f"expected RemoteTensor from compiled forward, got {type(compiled_out).__name__}"
            )
        compiled_loss = compiled_out.pow(2).mean()
        torch.testing.assert_close(compiled_loss.cpu(), ref_loss, rtol=1e-4, atol=1e-5)

        _backward(compiled_loss)
        for name, param in train_model.named_parameters():
            if param.grad is None:
                raise AssertionError(f"expected remote gradient for parameter {name}")
            if not isinstance(param.grad, vxpu.remote.RemoteTensor):
                raise AssertionError(
                    f"expected RemoteTensor gradient for {name}, got {type(param.grad).__name__}"
                )
            torch.testing.assert_close(param.grad.cpu(), ref_grads[name], rtol=1e-4, atol=1e-5)

        # 3. Verify GetSessionStats reports live tensors and compiled function calls.
        stats = session.stats()
        if stats.session_id != session.session_id:
            raise AssertionError(
                f"stats session_id {stats.session_id!r} != active session_id {session.session_id!r}"
            )
        total_fn_calls = sum(int(fn.call_count) for fn in stats.functions)
        if stats.live_tensors <= 0:
            raise AssertionError(f"expected live_tensors > 0 before disable, got {stats.live_tensors}")
        if total_fn_calls < 2:
            raise AssertionError(
                f"expected at least 2 compiled function calls (forward and backward), got {total_fn_calls}"
            )
        print(
            f"Remote session stats: session_id={stats.session_id} device={stats.device} "
            f"live_tensors={stats.live_tensors} live_functions={stats.live_functions} "
            f"function_calls={total_fn_calls}",
            flush=True,
        )

        # 4. Disable the session and confirm local PyTorch works cleanly afterward.
        vxpu.remote.disable()
        if not session.closed:
            raise AssertionError("expected session.closed to be True after vxpu.remote.disable()")
        if vxpu.remote.active_session() is not None:
            raise AssertionError("expected active_session() to be None after vxpu.remote.disable()")
    finally:
        vxpu.remote.disable()

    with torch.no_grad():
        post_disable: torch.Tensor = base_model(x_eager_cpu)
    if isinstance(post_disable, vxpu.remote.RemoteTensor):
        raise AssertionError("expected local CPU Tensor after vxpu.remote.disable()")
    torch.testing.assert_close(post_disable, ref_eager, rtol=1e-4, atol=1e-5)

    print(
        "Remote TensorWorker e2e test passed: eager forward, torch.compile forward/backward, "
        "session stats, and disable cleanup verified!",
        flush=True,
    )


if __name__ == "__main__":
    main()
