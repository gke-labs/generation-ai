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
policy, draft model, or draft depth. Model-specific drafter and verify program
contracts live behind DrafterAdapter implementations in the model adapters.
"""

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
import json
import os
import time
from typing import Protocol, cast

import torch

from . import physplan, plan_pb2

LogitsSink = Callable[[int, torch.Tensor], None]


@dataclass(frozen=True)
class StepTiming:
    """Measured draft and verify durations for one speculative step."""

    draft_ms: float
    verify_ms: float

_DRAFT_ARTIFACT_FILES: tuple[str, ...] = (
    "manifest.json",
    "binding.json",
    "prefill.pt2",
    "decode.pt2",
)

# SeparateModelDrafter steps short draft prompts through the compiled
# decode_step instead of eager prefill_step. That path avoids eager weight
# dequantization and warms the draft CUDA graph during prefill.
_DRAFT_DECODE_PREFILL_MAX = 32


@dataclass(frozen=True)
class DrafterSpec:
    """Artifact facts describing an exported drafter and verify program pair."""

    draft_program: str
    verify_program: str
    draft_block: int
    verify_step_tokens: int
    draft_artifact: str = ""
    draft_max_cache_len: int = 0

    @property
    def is_separate_model(self) -> bool:
        """Reports whether proposals come from a separate draft-model artifact."""
        return bool(self.draft_artifact)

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


class DraftRuntime(Protocol):
    """Stateful runtime for a separate draft model with per-session KV cache."""

    def new_session(self) -> str: ...

    def reset_session(self, session_id: str) -> None: ...

    def prefill_prefix(
        self,
        session_id: str,
        cached_prefix: Sequence[int],
        device: str,
    ) -> None: ...

    def draft_tokens(
        self,
        session_id: str,
        cached_prefix: Sequence[int],
        token_id: int,
        position: int,
        depth: int,
        device: str,
    ) -> list[int]: ...

    def rollback(self, session_id: str, valid_len: int) -> None: ...


class DrafterAdapter(Protocol):
    """Model-specific boundary for reading drafter facts and invoking programs."""

    def drafter_spec(
        self,
        artifact_dir: str,
        binding: Mapping[str, object],
        manifest: Mapping[str, object] | None = None,
        draft_artifact: str = "",
        has_verify_graph: bool = False,
        has_draft_graph: bool = False,
    ) -> DrafterSpec | None: ...

    def load_draft_runtime(
        self,
        spec: DrafterSpec,
        device: str,
        *,
        cas_dir: str | None = None,
        draft_program: plan_pb2.Program | None = None,
        kv_page_pool: plan_pb2.KVPagePoolPlan | None = None,
        aoti_cache_dir: str | None = None,
        blob_dir: str | None = None,
    ) -> DraftRuntime | None: ...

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


class _DraftEngine(Protocol):
    """Minimal Engine surface used by SeparateModelDrafter."""

    binding: Mapping[str, object]
    min_prefill_len: int

    def new_session(self) -> str: ...

    def external_scope(self) -> AbstractContextManager[object]: ...

    def reset_session(self, session_id: str) -> None: ...

    def bind_session(self, session_id: str) -> None: ...

    def prefill_step(
        self, input_ids: torch.Tensor, cache_position: torch.Tensor
    ) -> torch.Tensor: ...

    def decode_step(
        self, input_ids: torch.Tensor, cache_position: torch.Tensor
    ) -> torch.Tensor: ...


@dataclass(frozen=True)
class FixedSpeculation:
    """Validated fixed-depth speculation configuration ready to execute."""

    depth: int
    spec: DrafterSpec
    adapter: DrafterAdapter
    draft_program: plan_pb2.Program | None = None


def _positive_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _as_mapping(value: object) -> Mapping[str, object] | None:
    if isinstance(value, Mapping):
        return cast(Mapping[str, object], value)
    return None


def manifest_vocab_size(manifest: Mapping[str, object] | None) -> int | None:
    """Extracts config.vocab_size (or text_config.vocab_size) from manifest.json."""
    if manifest is None:
        return None
    config = _as_mapping(manifest.get("config"))
    if config is None:
        return None
    vocab = _positive_int(config.get("vocab_size"))
    if vocab is not None:
        return vocab
    text_cfg = _as_mapping(config.get("text_config"))
    if text_cfg is not None:
        return _positive_int(text_cfg.get("vocab_size"))
    return None


def _manifest_model_type(manifest: Mapping[str, object] | None) -> str | None:
    if manifest is None:
        return None
    config = _as_mapping(manifest.get("config"))
    if config is None:
        return None
    model_type = config.get("model_type")
    if isinstance(model_type, str) and model_type:
        return model_type
    return None


def validate_separate_draft_artifact(
    draft_artifact: str,
    target_manifest: Mapping[str, object] | None,
    min_cache_len: int,
) -> int:
    """Validates a separate draft-model artifact directory and returns its max_cache_len."""
    if not os.path.isdir(draft_artifact):
        raise ValueError(
            f"draft artifact {draft_artifact!r} does not exist or is not a directory"
        )
    for fname in _DRAFT_ARTIFACT_FILES:
        path = os.path.join(draft_artifact, fname)
        if not os.path.isfile(path):
            raise ValueError(
                f"draft artifact {draft_artifact!r} is missing {fname}"
            )
    try:
        with open(os.path.join(draft_artifact, "manifest.json")) as f:
            draft_manifest_raw: object = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(
            f"draft artifact {draft_artifact!r} has invalid manifest.json: {e}"
        ) from e
    if not isinstance(draft_manifest_raw, Mapping):
        raise ValueError(
            f"draft artifact {draft_artifact!r} manifest.json must be a JSON object"
        )
    draft_manifest = cast(Mapping[str, object], draft_manifest_raw)

    try:
        with open(os.path.join(draft_artifact, "binding.json")) as f:
            draft_binding_raw: object = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(
            f"draft artifact {draft_artifact!r} has invalid binding.json: {e}"
        ) from e
    if not isinstance(draft_binding_raw, Mapping):
        raise ValueError(
            f"draft artifact {draft_artifact!r} binding.json must be a JSON object"
        )
    draft_binding = cast(Mapping[str, object], draft_binding_raw)

    target_vocab = manifest_vocab_size(target_manifest)
    if target_vocab is None:
        raise ValueError("target manifest is missing config.vocab_size")
    draft_vocab = manifest_vocab_size(draft_manifest)
    if draft_vocab is None:
        raise ValueError(
            f"draft artifact {draft_artifact!r} manifest is missing config.vocab_size"
        )
    if draft_vocab != target_vocab:
        raise ValueError(
            f"draft artifact vocab_size ({draft_vocab}) does not match "
            f"target vocab_size ({target_vocab})"
        )

    draft_max_cache = _positive_int(draft_binding.get("max_cache_len"))
    if draft_max_cache is None:
        raise ValueError(
            f"draft artifact {draft_artifact!r} binding.json has invalid max_cache_len"
        )
    if draft_max_cache < min_cache_len:
        raise ValueError(
            f"draft artifact max_cache_len ({draft_max_cache}) is smaller than "
            f"required verify step_tokens ({min_cache_len})"
        )
    return draft_max_cache


class SeparateModelDrafter:
    """Stateful drafter backed by a separate exported draft-model artifact.

    Maintains an independent per-session KV cache, synchronizes it to the
    target's accepted prefix before proposing tokens, and rolls back rejected
    positions after verification.
    """

    def __init__(
        self,
        artifact_dir: str,
        device: str,
        *,
        cas_dir: str | None = None,
        program: plan_pb2.Program | None = None,
        kv_page_pool: plan_pb2.KVPagePoolPlan | None = None,
        aoti_cache_dir: str | None = None,
        blob_dir: str | None = None,
    ) -> None:
        from . import engine as engine_mod

        draft_plan: plan_pb2.PlanFile | None = (
            plan_pb2.PlanFile(
                artifact_md5=program.artifact_md5,
                programs=[program],
            )
            if program is not None
            else None
        )
        if kv_page_pool is not None:
            draft_binding_path = os.path.join(artifact_dir, "binding.json")
            with open(draft_binding_path) as f:
                draft_binding_obj: object = json.load(f)
            if isinstance(draft_binding_obj, Mapping) and isinstance(
                cast(Mapping[str, object], draft_binding_obj).get("paged_kv"),
                Mapping,
            ):
                if draft_plan is None:
                    draft_plan = plan_pb2.PlanFile()
                draft_plan.kv_page_pool.CopyFrom(kv_page_pool)
        draft_segments = len(program.segments) if program is not None else 0
        draft_captured = (
            sum(
                1
                for seg in program.segments
                if seg.run == plan_pb2.SEGMENT_RUN_CAPTURED
            )
            if program is not None
            else 0
        )
        print(
            f"[vxpu] loading separate draft model from {artifact_dir} "
            f"(plan={'yes' if program is not None else 'none'}, "
            f"segments={draft_segments}, captured={draft_captured})",
            flush=True,
        )
        self._compiled_decode: bool = draft_segments > 0 and any(
            seg.run in (plan_pb2.SEGMENT_RUN_PACKAGE, plan_pb2.SEGMENT_RUN_CAPTURED)
            for seg in (program.segments if program is not None else ())
        )
        self._engine: _DraftEngine = cast(
            _DraftEngine,
            engine_mod.Engine(
                artifact_dir,
                device=device,
                cas_dir=cas_dir,
                plan=draft_plan,
                plan_given=None,
                run_record_file="",
                apply_process_knobs=False,
                aoti_cache_dir=aoti_cache_dir,
                blob_dir=blob_dir,
            ),
        )
        self._cached_ids: dict[str, list[int]] = {}

    def new_session(self) -> str:
        """Creates a new draft KV cache session and returns its identifier."""
        session_id = self._engine.new_session()
        self._cached_ids[session_id] = []
        return session_id

    def reset_session(self, session_id: str) -> None:
        """Zeroes the draft KV cache and clears cached token history for session_id."""
        self._engine.reset_session(session_id)
        self._cached_ids[session_id] = []

    def rollback(self, session_id: str, valid_len: int) -> None:
        """Rolls the draft session's logical KV position back to valid_len."""
        cached = self._cached_ids[session_id]
        if valid_len < len(cached):
            self._cached_ids[session_id] = cached[:valid_len]

    def _step_decode_tokens(
        self,
        tokens: Sequence[int],
        start: int,
        device: str,
    ) -> None:
        if not tokens:
            return
        token_ids = torch.tensor(
            list(tokens), dtype=torch.long, device=device
        ).unsqueeze(1)
        positions = torch.arange(
            start, start + len(tokens), dtype=torch.long, device=device
        )
        for offset in range(len(tokens)):
            _ = self._engine.decode_step(
                token_ids[offset : offset + 1],
                positions[offset : offset + 1],
            )

    def _sync_prefix(
        self,
        session_id: str,
        cached_prefix: Sequence[int],
        position: int,
        device: str,
        *,
        allow_prefill: bool,
    ) -> None:
        draft_cached = self._cached_ids[session_id]
        common = 0
        limit = min(len(draft_cached), position)
        while common < limit and draft_cached[common] == cached_prefix[common]:
            common += 1

        if self._engine.binding.get("prefill_from_zero") and common < len(draft_cached):
            self._engine.reset_session(session_id)
            common = 0

        if position > common:
            delta = cached_prefix[common:position]
            use_prefill = (
                allow_prefill
                and len(delta) >= self._engine.min_prefill_len
                and not (common > 0 and self._engine.binding.get("prefill_from_zero"))
                and not (self._compiled_decode and len(delta) <= _DRAFT_DECODE_PREFILL_MAX)
            )
            if use_prefill:
                _ = self._engine.prefill_step(
                    torch.tensor([list(delta)], dtype=torch.long, device=device),
                    torch.arange(common, position, dtype=torch.long, device=device),
                )
            else:
                self._step_decode_tokens(delta, common, device)

        self._cached_ids[session_id] = list(cached_prefix[:position])

    def prefill_prefix(
        self,
        session_id: str,
        cached_prefix: Sequence[int],
        device: str,
    ) -> None:
        """Syncs the draft KV cache to cached_prefix during the prefill phase."""
        with torch.no_grad(), self._engine.external_scope():
            self._engine.bind_session(session_id)
            self._sync_prefix(
                session_id,
                cached_prefix,
                len(cached_prefix),
                device,
                allow_prefill=True,
            )

    def draft_tokens(
        self,
        session_id: str,
        cached_prefix: Sequence[int],
        token_id: int,
        position: int,
        depth: int,
        device: str,
    ) -> list[int]:
        """Syncs the draft KV cache to cached_prefix and proposes depth greedy tokens."""
        with torch.no_grad(), self._engine.external_scope():
            self._engine.bind_session(session_id)
            self._sync_prefix(
                session_id,
                cached_prefix,
                position,
                device,
                allow_prefill=False,
            )

            next_cached = self._cached_ids[session_id]
            if depth <= 0:
                return []

            cur_tensor = torch.tensor([[token_id]], dtype=torch.long, device=device)
            positions = torch.arange(
                position, position + depth, dtype=torch.long, device=device
            )
            proposal_tensors: list[torch.Tensor] = []
            for step in range(depth):
                logits = self._engine.decode_step(
                    cur_tensor,
                    positions[step : step + 1],
                )
                cur_tensor = logits[:, -1:].argmax(dim=-1)
                proposal_tensors.append(cur_tensor)

            stacked = torch.cat(proposal_tensors, dim=1)[0].cpu()
            proposals = [int(stacked[i].item()) for i in range(depth)]
            next_cached.append(token_id)
            next_cached.extend(proposals[:-1])
            return proposals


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
        if sp.verify_program:
            raise ValueError(
                f"speculation plan sets verify_program={sp.verify_program!r} "
                f"with unspecified policy"
            )
        if sp.draft_program:
            raise ValueError(
                f"speculation plan sets draft_program={sp.draft_program!r} "
                f"with unspecified policy"
            )
        return 0
    if sp.policy == plan_pb2.SPECULATION_POLICY_FIXED:
        if sp.depth <= 0:
            raise ValueError(
                f"fixed speculation requires depth > 0, got {sp.depth}"
            )
        if sp.verify_program and plan_file.programs:
            _ = physplan.select_program(plan_file, sp.verify_program)
        if sp.draft_program:
            draft_prog = physplan.select_program(plan_file, sp.draft_program)
            if draft_prog is None or not draft_prog.artifact:
                raise ValueError(
                    f"speculation draft_program {sp.draft_program!r} has empty artifact"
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
    if plan_cfg["dataflow"]:
        raise ValueError("speculative decoding does not support dataflow")
    if plan_cfg["step_graph"] or plan_cfg["step_graph_file"] or plan_cfg["step_plan_file"]:
        raise ValueError("speculative decoding does not support step_graph")
    if plan_cfg["layer_range"] or plan_cfg["remote_ranges"]:
        raise ValueError(
            "speculative decoding does not support layer_range or remote_ranges"
        )


def resolve_adapter(
    binding: Mapping[str, object],
    manifest: Mapping[str, object] | None = None,
) -> DrafterAdapter | None:
    """Returns the model-specific drafter adapter for the artifact's model_type."""
    model_type = binding.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        model_type = _manifest_model_type(manifest)
    if model_type == "deepseek_v41":
        from . import deepseek_v41

        return deepseek_v41.drafter_adapter()
    if model_type in ("qwen3_moe", "qwen3"):
        from . import qwen3_moe

        return qwen3_moe.drafter_adapter()
    return None


def resolve_speculation(
    plan_file: plan_pb2.PlanFile | None,
    artifact_dir: str,
    binding: Mapping[str, object],
    manifest: Mapping[str, object] | None = None,
    *,
    has_verify_graph: bool = False,
    has_draft_graph: bool = False,
) -> FixedSpeculation | None:
    """Validates PlanFile.speculation against artifact facts and returns execution config."""
    depth = validate_plan(plan_file)
    if depth == 0:
        return None
    assert plan_file is not None

    draft_program: plan_pb2.Program | None = None
    draft_artifact = ""
    if plan_file.speculation.draft_program:
        draft_program = physplan.select_program(
            plan_file, plan_file.speculation.draft_program
        )
        assert draft_program is not None
        draft_artifact = draft_program.artifact

    adapter = resolve_adapter(binding, manifest)
    if adapter is None:
        model_type = binding.get("model_type") or _manifest_model_type(manifest)
        raise ValueError(
            f"plan requests fixed speculation (depth={depth}), but model_type="
            f"{model_type!r} has no drafter adapter"
        )

    spec = adapter.drafter_spec(
        artifact_dir,
        binding,
        manifest=manifest,
        draft_artifact=draft_artifact,
        has_verify_graph=has_verify_graph,
        has_draft_graph=has_draft_graph,
    )
    if spec is None:
        raise ValueError(
            f"plan requests fixed speculation (depth={depth}), but artifact "
            f"{artifact_dir!r} does not export a drafter and verify program"
        )

    if spec.verify_step_tokens <= 1:
        raise ValueError(
            f"artifact {artifact_dir!r} reports invalid verify step_tokens {spec.verify_step_tokens}"
        )
    if not spec.is_separate_model:
        if spec.draft_block <= 0:
            raise ValueError(
                f"artifact {artifact_dir!r} reports invalid drafter block size {spec.draft_block}"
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

    return FixedSpeculation(
        depth=depth,
        spec=spec,
        adapter=adapter,
        draft_program=draft_program,
    )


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
    draft_module: ProgramCallable | None,
    verify_module: ProgramCallable,
    token_id: int,
    position: int,
    cached_history: Sequence[int],
    sampler: TokenSampler,
    device: str,
    *,
    draft_runtime: DraftRuntime | None = None,
    draft_session_id: str | None = None,
    logits_sink: LogitsSink | None = None,
    logits_start_pos: int = 0,
    max_emit: int = 1,
    eos_ids: frozenset[int] | None = None,
    timings: list[StepTiming] | None = None,
) -> tuple[list[int], int]:
    """Drafts cfg.depth tokens, verifies them in one step, and accepts the matching prefix.

    Returns (accepted_drafts, verified_next) where accepted_drafts contains the
    accepted drafted tokens (up to cfg.depth) and verified_next is the verified
    token following them. Stops early without evaluating trailing positions if
    an accepted draft matches eos_ids or reaches max_emit. Rolls back a separate
    draft model's KV position to match the accepted prefix before returning.
    """
    draft_started = time.perf_counter() if timings is not None else 0.0
    if draft_runtime is not None:
        if draft_session_id is None:
            raise ValueError("separate draft runtime requires a draft_session_id")
        draft_ids = draft_runtime.draft_tokens(
            draft_session_id,
            cached_history,
            token_id,
            position,
            cfg.depth,
            device,
        )
    else:
        if draft_module is None:
            raise ValueError("in-model speculation requires a loaded draft_module")
        draft_ids = cfg.adapter.draft_tokens(
            draft_module, token_id, position, cfg.depth, device
        )

    verify_started = time.perf_counter() if timings is not None else 0.0
    verify_logits = cfg.adapter.verify_logits(
        verify_module,
        token_id,
        draft_ids,
        position,
        cfg.spec.verify_step_tokens,
        device,
    )

    accepted_drafts, verified_next = _accept_verified(
        cfg.depth,
        draft_ids,
        verify_logits,
        token_id,
        cached_history,
        sampler,
        logits_sink=logits_sink,
        logits_start_pos=logits_start_pos,
        max_emit=max_emit,
        eos_ids=eos_ids,
    )
    if draft_runtime is not None and draft_session_id is not None:
        draft_runtime.rollback(draft_session_id, position + 1 + len(accepted_drafts))
    if timings is not None:
        verify_finished = time.perf_counter()
        timings.append(
            StepTiming(
                draft_ms=(verify_started - draft_started) * 1e3,
                verify_ms=(verify_finished - verify_started) * 1e3,
            )
        )
    return accepted_drafts, verified_next


def _accept_verified(
    depth: int,
    draft_ids: Sequence[int],
    verify_logits: torch.Tensor,
    token_id: int,
    cached_history: Sequence[int],
    sampler: TokenSampler,
    *,
    logits_sink: LogitsSink | None,
    logits_start_pos: int,
    max_emit: int,
    eos_ids: frozenset[int] | None,
) -> tuple[list[int], int]:
    accepted_drafts: list[int] = []
    # This initial implementation compares drafts on the host. A later step
    # moves acceptance to the device.
    if sampler.repetition_penalty == 1.0:
        argmax_row = verify_logits[0, : depth + 1].argmax(dim=-1).cpu()
        target_ids = [int(argmax_row[i].item()) for i in range(depth + 1)]
        accepted = accept_prefix(draft_ids, target_ids[:depth])
        for j in range(accepted + 1):
            if logits_sink is not None:
                logits_sink(logits_start_pos + j, verify_logits[0, j])
            chosen = target_ids[j]
            if j < accepted:
                if (eos_ids is not None and chosen in eos_ids) or (
                    len(accepted_drafts) + 1 >= max_emit
                ):
                    return accepted_drafts, chosen
                accepted_drafts.append(chosen)
            else:
                return accepted_drafts, chosen

    history = list(cached_history)
    history.append(token_id)
    for j in range(depth):
        if logits_sink is not None:
            logits_sink(logits_start_pos + j, verify_logits[0, j])
        chosen = sampler.pick(verify_logits[0, j], history)
        if chosen != draft_ids[j]:
            return accepted_drafts, chosen
        if (eos_ids is not None and chosen in eos_ids) or (
            len(accepted_drafts) + 1 >= max_emit
        ):
            return accepted_drafts, chosen
        accepted_drafts.append(chosen)
        history.append(chosen)

    if logits_sink is not None:
        logits_sink(logits_start_pos + depth, verify_logits[0, depth])
    bonus = sampler.pick(verify_logits[0, depth], history)
    return accepted_drafts, bonus
