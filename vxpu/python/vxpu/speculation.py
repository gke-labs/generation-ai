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

"""Fixed-depth speculative decoding execution driven strictly by PlanFile.

This module executes only what the plan states: it never chooses a speculation
policy or draft depth. Model-specific drafter and verify program contracts live
behind DrafterAdapter implementations in the model adapters.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

from . import plan_pb2

LogitsSink = Callable[[int, torch.Tensor], None]


@dataclass(frozen=True)
class DrafterSpec:
    """Artifact facts describing an exported drafter and verify program pair."""

    draft_program: str
    verify_program: str
    draft_block: int
    verify_step_tokens: int

    @property
    def step_span(self) -> int:
        """Maximum sequence positions touched in one draft-and-verify step."""
        return max(self.draft_block, self.verify_step_tokens)


class ProgramCallable(Protocol):
    """Exported graph module accepting input_ids and cache_position tensors."""

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
    ) -> torch.Tensor: ...


class DrafterAdapter(Protocol):
    """Model-specific boundary for reading drafter facts and invoking programs."""

    def drafter_spec(
        self,
        artifact_dir: str,
        binding: Mapping[str, object],
    ) -> DrafterSpec | None: ...

    def draft_tokens(
        self,
        draft_module: ProgramCallable,
        token_id: int,
        position: int,
        depth: int,
        device: str,
    ) -> list[int]: ...

    def verify_logits(
        self,
        verify_module: ProgramCallable,
        token_id: int,
        draft_ids: Sequence[int],
        position: int,
        step_tokens: int,
        device: str,
    ) -> torch.Tensor: ...


class TokenSampler(Protocol):
    """Greedy or penalized token selector matching Engine's Sampler."""

    repetition_penalty: float

    def pick(self, logits: torch.Tensor, history: Sequence[int]) -> int: ...


class PlanSwitches(Protocol):
    """Read-only view of resolved runtime plan switches."""

    def __getitem__(self, name: str, /) -> object: ...


@dataclass(frozen=True)
class FixedSpeculation:
    """Validated fixed-depth speculation configuration ready to execute."""

    depth: int
    spec: DrafterSpec
    adapter: DrafterAdapter


def validate_plan(plan_file: plan_pb2.PlanFile | None) -> int:
    """Validates PlanFile.speculation and returns fixed draft depth, or 0 if disabled."""
    if plan_file is None or not plan_file.HasField("speculation"):
        return 0
    sp = plan_file.speculation
    if sp.policy == plan_pb2.SPECULATION_POLICY_UNSPECIFIED:
        if sp.depth != 0:
            raise ValueError(
                f"speculation plan sets depth={sp.depth} with unspecified policy"
            )
        return 0
    if sp.policy == plan_pb2.SPECULATION_POLICY_FIXED:
        if sp.depth <= 0:
            raise ValueError(
                f"fixed speculation requires depth > 0, got {sp.depth}"
            )
        return int(sp.depth)
    raise ValueError(f"unsupported speculation policy: {sp.policy}")


def check_plan_compatibility(
    plan_file: plan_pb2.PlanFile | None,
    plan_cfg: PlanSwitches,
) -> None:
    """Refuses speculation combined with execution modes that bypass verify.pt2."""
    if validate_plan(plan_file) == 0:
        return
    assert plan_file is not None
    if plan_file.segments:
        raise ValueError(
            "speculative decoding does not support PlanFile.segments"
        )
    if plan_cfg["dataflow"]:
        raise ValueError("speculative decoding does not support dataflow")
    if plan_cfg["step_graph"] or plan_cfg["step_graph_file"] or plan_cfg["step_plan_file"]:
        raise ValueError("speculative decoding does not support step_graph")
    if plan_cfg["layer_range"] or plan_cfg["remote_ranges"]:
        raise ValueError(
            "speculative decoding does not support layer_range or remote_ranges"
        )


def resolve_adapter(binding: Mapping[str, object]) -> DrafterAdapter | None:
    """Returns the model-specific drafter adapter for the artifact's model_type."""
    model_type = binding.get("model_type")
    if model_type == "deepseek_v41":
        from . import deepseek_v41

        return deepseek_v41.drafter_adapter()
    if model_type == "qwen3_moe":
        from . import qwen3_moe

        return qwen3_moe.drafter_adapter()
    return None


def resolve_speculation(
    plan_file: plan_pb2.PlanFile | None,
    artifact_dir: str,
    binding: Mapping[str, object],
) -> FixedSpeculation | None:
    """Validates PlanFile.speculation against artifact facts and returns execution config."""
    depth = validate_plan(plan_file)
    if depth == 0:
        return None

    adapter = resolve_adapter(binding)
    if adapter is None:
        raise ValueError(
            f"plan requests fixed speculation (depth={depth}), but model_type="
            f"{binding.get('model_type')!r} has no drafter adapter"
        )

    spec = adapter.drafter_spec(artifact_dir, binding)
    if spec is None:
        raise ValueError(
            f"plan requests fixed speculation (depth={depth}), but artifact "
            f"{artifact_dir!r} does not export a drafter and verify program"
        )

    if spec.draft_block <= 0:
        raise ValueError(
            f"artifact {artifact_dir!r} reports invalid drafter block size {spec.draft_block}"
        )
    if spec.verify_step_tokens <= 1:
        raise ValueError(
            f"artifact {artifact_dir!r} reports invalid verify step_tokens {spec.verify_step_tokens}"
        )
    if depth > spec.draft_block:
        raise ValueError(
            f"plan requests fixed speculation depth={depth}, which exceeds "
            f"artifact drafter block size {spec.draft_block}"
        )
    if depth + 1 > spec.verify_step_tokens:
        raise ValueError(
            f"plan requests fixed speculation depth={depth} (requires {depth + 1} "
            f"verify rows), which exceeds artifact step_tokens={spec.verify_step_tokens}"
        )

    return FixedSpeculation(depth=depth, spec=spec, adapter=adapter)


def accept_prefix(draft_ids: Sequence[int], target_ids: Sequence[int]) -> int:
    """Counts matching draft tokens up to the first mismatch.

    This initial implementation compares drafts on the host. A later step moves
    acceptance to the device.
    """
    accepted = 0
    for draft, target in zip(draft_ids, target_ids):
        if draft != target:
            break
        accepted += 1
    return accepted


def step_fixed(
    cfg: FixedSpeculation,
    draft_module: ProgramCallable,
    verify_module: ProgramCallable,
    token_id: int,
    position: int,
    cached_history: Sequence[int],
    sampler: TokenSampler,
    device: str,
    *,
    logits_sink: LogitsSink | None = None,
    logits_start_pos: int = 0,
    max_emit: int = 1,
    eos_ids: frozenset[int] | None = None,
) -> tuple[list[int], int]:
    """Drafts cfg.depth tokens, verifies them in one step, and accepts the matching prefix.

    Returns (accepted_drafts, verified_next) where accepted_drafts contains the
    accepted drafted tokens (up to cfg.depth) and verified_next is the verified
    token following them. Stops early without evaluating trailing positions if
    an accepted draft matches eos_ids or reaches max_emit.
    """
    draft_ids = cfg.adapter.draft_tokens(
        draft_module, token_id, position, cfg.depth, device
    )
    verify_logits = cfg.adapter.verify_logits(
        verify_module,
        token_id,
        draft_ids,
        position,
        cfg.spec.verify_step_tokens,
        device,
    )

    accepted_drafts: list[int] = []
    # This initial implementation compares drafts on the host. A later step
    # moves acceptance to the device.
    if sampler.repetition_penalty == 1.0:
        argmax_row = verify_logits[0, : cfg.depth + 1].argmax(dim=-1).cpu()
        target_ids = [int(argmax_row[i].item()) for i in range(cfg.depth + 1)]
        accepted = accept_prefix(draft_ids, target_ids[: cfg.depth])
        for j in range(accepted + 1):
            if logits_sink is not None:
                logits_sink(logits_start_pos + j, verify_logits[0, j])
            chosen = target_ids[j]
            if j < accepted:
                accepted_drafts.append(chosen)
                if (eos_ids is not None and chosen in eos_ids) or len(
                    accepted_drafts
                ) >= max_emit:
                    return accepted_drafts, chosen
            else:
                return accepted_drafts, chosen

    history = list(cached_history)
    history.append(token_id)
    for j in range(cfg.depth):
        if logits_sink is not None:
            logits_sink(logits_start_pos + j, verify_logits[0, j])
        chosen = sampler.pick(verify_logits[0, j], history)
        if chosen != draft_ids[j]:
            return accepted_drafts, chosen
        accepted_drafts.append(chosen)
        history.append(chosen)
        if (eos_ids is not None and chosen in eos_ids) or len(
            accepted_drafts
        ) >= max_emit:
            return accepted_drafts, chosen

    if logits_sink is not None:
        logits_sink(logits_start_pos + cfg.depth, verify_logits[0, cfg.depth])
    bonus = sampler.pick(verify_logits[0, cfg.depth], history)
    return accepted_drafts, bonus
