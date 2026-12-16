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

from . import plan_pb2 as _plan_pb2
from . import worker_pb2 as _worker_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class JobPhase(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    JOB_PHASE_UNSPECIFIED: _ClassVar[JobPhase]
    JOB_PHASE_PENDING: _ClassVar[JobPhase]
    JOB_PHASE_RUNNING: _ClassVar[JobPhase]
    JOB_PHASE_SUCCEEDED: _ClassVar[JobPhase]
    JOB_PHASE_FAILED: _ClassVar[JobPhase]

class Telemetry(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    TELEMETRY_NONE: _ClassVar[Telemetry]
    TELEMETRY_SUMMARY: _ClassVar[Telemetry]
    TELEMETRY_TRACE: _ClassVar[Telemetry]

class FinishReason(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    FINISH_REASON_UNSPECIFIED: _ClassVar[FinishReason]
    FINISH_REASON_EOS: _ClassVar[FinishReason]
    FINISH_REASON_LENGTH: _ClassVar[FinishReason]
    FINISH_REASON_CACHE_LIMIT: _ClassVar[FinishReason]

class LoadState(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    LOAD_STATE_NONE: _ClassVar[LoadState]
    LOAD_STATE_LOADING: _ClassVar[LoadState]
    LOAD_STATE_READY: _ClassVar[LoadState]
    LOAD_STATE_FAILED: _ClassVar[LoadState]

class InstancePhase(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    INSTANCE_PHASE_UNSPECIFIED: _ClassVar[InstancePhase]
    INSTANCE_PHASE_NOT_LOADED: _ClassVar[InstancePhase]
    INSTANCE_PHASE_LOADING: _ClassVar[InstancePhase]
    INSTANCE_PHASE_CHECKING: _ClassVar[InstancePhase]
    INSTANCE_PHASE_PASSED: _ClassVar[InstancePhase]
    INSTANCE_PHASE_REFUSED: _ClassVar[InstancePhase]
    INSTANCE_PHASE_FAILED: _ClassVar[InstancePhase]

class HardwarePlanSource(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    HARDWARE_PLAN_SOURCE_UNSPECIFIED: _ClassVar[HardwarePlanSource]
    HARDWARE_PLAN_SOURCE_MODELED: _ClassVar[HardwarePlanSource]
    HARDWARE_PLAN_SOURCE_OBSERVED: _ClassVar[HardwarePlanSource]
    HARDWARE_PLAN_SOURCE_MEASURED: _ClassVar[HardwarePlanSource]

class ExplainNodeKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    EXPLAIN_NODE_KIND_UNSPECIFIED: _ClassVar[ExplainNodeKind]
    EXPLAIN_NODE_KIND_MODEL_STEP: _ClassVar[ExplainNodeKind]
    EXPLAIN_NODE_KIND_SEGMENT: _ClassVar[ExplainNodeKind]
    EXPLAIN_NODE_KIND_STAGE: _ClassVar[ExplainNodeKind]
    EXPLAIN_NODE_KIND_LAYER_GROUP: _ClassVar[ExplainNodeKind]
    EXPLAIN_NODE_KIND_LAYER: _ClassVar[ExplainNodeKind]
    EXPLAIN_NODE_KIND_SUB_BLOCK: _ClassVar[ExplainNodeKind]
    EXPLAIN_NODE_KIND_OP: _ClassVar[ExplainNodeKind]
    EXPLAIN_NODE_KIND_OVERHEAD: _ClassVar[ExplainNodeKind]
    EXPLAIN_NODE_KIND_UNATTRIBUTED: _ClassVar[ExplainNodeKind]

class ExplainAttributionMethod(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    EXPLAIN_ATTRIBUTION_METHOD_UNSPECIFIED: _ClassVar[ExplainAttributionMethod]
    EXPLAIN_ATTRIBUTION_METHOD_EXACT_KERNEL: _ClassVar[ExplainAttributionMethod]
    EXPLAIN_ATTRIBUTION_METHOD_ORDER_MATCHED: _ClassVar[ExplainAttributionMethod]
    EXPLAIN_ATTRIBUTION_METHOD_ROLLED_UP: _ClassVar[ExplainAttributionMethod]
    EXPLAIN_ATTRIBUTION_METHOD_SEGMENT_LEVEL: _ClassVar[ExplainAttributionMethod]
    EXPLAIN_ATTRIBUTION_METHOD_UNATTRIBUTED_OVERHEAD: _ClassVar[ExplainAttributionMethod]

class ExplainBottleneck(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    EXPLAIN_BOTTLENECK_UNSPECIFIED: _ClassVar[ExplainBottleneck]
    EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH: _ClassVar[ExplainBottleneck]
    EXPLAIN_BOTTLENECK_COMPUTE: _ClassVar[ExplainBottleneck]
    EXPLAIN_BOTTLENECK_LAUNCH: _ClassVar[ExplainBottleneck]
    EXPLAIN_BOTTLENECK_NETWORK: _ClassVar[ExplainBottleneck]

class ExplainDerivation(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    EXPLAIN_DERIVATION_UNSPECIFIED: _ClassVar[ExplainDerivation]
    EXPLAIN_DERIVATION_LOWERED_CALL_SITES: _ClassVar[ExplainDerivation]
    EXPLAIN_DERIVATION_MANIFEST_WEIGHTS: _ClassVar[ExplainDerivation]
    EXPLAIN_DERIVATION_HYBRID: _ClassVar[ExplainDerivation]
JOB_PHASE_UNSPECIFIED: JobPhase
JOB_PHASE_PENDING: JobPhase
JOB_PHASE_RUNNING: JobPhase
JOB_PHASE_SUCCEEDED: JobPhase
JOB_PHASE_FAILED: JobPhase
TELEMETRY_NONE: Telemetry
TELEMETRY_SUMMARY: Telemetry
TELEMETRY_TRACE: Telemetry
FINISH_REASON_UNSPECIFIED: FinishReason
FINISH_REASON_EOS: FinishReason
FINISH_REASON_LENGTH: FinishReason
FINISH_REASON_CACHE_LIMIT: FinishReason
LOAD_STATE_NONE: LoadState
LOAD_STATE_LOADING: LoadState
LOAD_STATE_READY: LoadState
LOAD_STATE_FAILED: LoadState
INSTANCE_PHASE_UNSPECIFIED: InstancePhase
INSTANCE_PHASE_NOT_LOADED: InstancePhase
INSTANCE_PHASE_LOADING: InstancePhase
INSTANCE_PHASE_CHECKING: InstancePhase
INSTANCE_PHASE_PASSED: InstancePhase
INSTANCE_PHASE_REFUSED: InstancePhase
INSTANCE_PHASE_FAILED: InstancePhase
HARDWARE_PLAN_SOURCE_UNSPECIFIED: HardwarePlanSource
HARDWARE_PLAN_SOURCE_MODELED: HardwarePlanSource
HARDWARE_PLAN_SOURCE_OBSERVED: HardwarePlanSource
HARDWARE_PLAN_SOURCE_MEASURED: HardwarePlanSource
EXPLAIN_NODE_KIND_UNSPECIFIED: ExplainNodeKind
EXPLAIN_NODE_KIND_MODEL_STEP: ExplainNodeKind
EXPLAIN_NODE_KIND_SEGMENT: ExplainNodeKind
EXPLAIN_NODE_KIND_STAGE: ExplainNodeKind
EXPLAIN_NODE_KIND_LAYER_GROUP: ExplainNodeKind
EXPLAIN_NODE_KIND_LAYER: ExplainNodeKind
EXPLAIN_NODE_KIND_SUB_BLOCK: ExplainNodeKind
EXPLAIN_NODE_KIND_OP: ExplainNodeKind
EXPLAIN_NODE_KIND_OVERHEAD: ExplainNodeKind
EXPLAIN_NODE_KIND_UNATTRIBUTED: ExplainNodeKind
EXPLAIN_ATTRIBUTION_METHOD_UNSPECIFIED: ExplainAttributionMethod
EXPLAIN_ATTRIBUTION_METHOD_EXACT_KERNEL: ExplainAttributionMethod
EXPLAIN_ATTRIBUTION_METHOD_ORDER_MATCHED: ExplainAttributionMethod
EXPLAIN_ATTRIBUTION_METHOD_ROLLED_UP: ExplainAttributionMethod
EXPLAIN_ATTRIBUTION_METHOD_SEGMENT_LEVEL: ExplainAttributionMethod
EXPLAIN_ATTRIBUTION_METHOD_UNATTRIBUTED_OVERHEAD: ExplainAttributionMethod
EXPLAIN_BOTTLENECK_UNSPECIFIED: ExplainBottleneck
EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH: ExplainBottleneck
EXPLAIN_BOTTLENECK_COMPUTE: ExplainBottleneck
EXPLAIN_BOTTLENECK_LAUNCH: ExplainBottleneck
EXPLAIN_BOTTLENECK_NETWORK: ExplainBottleneck
EXPLAIN_DERIVATION_UNSPECIFIED: ExplainDerivation
EXPLAIN_DERIVATION_LOWERED_CALL_SITES: ExplainDerivation
EXPLAIN_DERIVATION_MANIFEST_WEIGHTS: ExplainDerivation
EXPLAIN_DERIVATION_HYBRID: ExplainDerivation

class LoadModelRequest(_message.Message):
    __slots__ = ("manifest_json", "binding_json", "prefill_graph", "decode_graph", "plan", "plan_file", "goal", "verify_graph", "draft_graph", "allow_fallback")
    class PlanEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    MANIFEST_JSON_FIELD_NUMBER: _ClassVar[int]
    BINDING_JSON_FIELD_NUMBER: _ClassVar[int]
    PREFILL_GRAPH_FIELD_NUMBER: _ClassVar[int]
    DECODE_GRAPH_FIELD_NUMBER: _ClassVar[int]
    PLAN_FIELD_NUMBER: _ClassVar[int]
    PLAN_FILE_FIELD_NUMBER: _ClassVar[int]
    GOAL_FIELD_NUMBER: _ClassVar[int]
    VERIFY_GRAPH_FIELD_NUMBER: _ClassVar[int]
    DRAFT_GRAPH_FIELD_NUMBER: _ClassVar[int]
    ALLOW_FALLBACK_FIELD_NUMBER: _ClassVar[int]
    manifest_json: str
    binding_json: str
    prefill_graph: bytes
    decode_graph: bytes
    plan: _containers.ScalarMap[str, str]
    plan_file: _plan_pb2.PlanFile
    goal: _plan_pb2.PlanGoal
    verify_graph: bytes
    draft_graph: bytes
    allow_fallback: bool
    def __init__(self, manifest_json: _Optional[str] = ..., binding_json: _Optional[str] = ..., prefill_graph: _Optional[bytes] = ..., decode_graph: _Optional[bytes] = ..., plan: _Optional[_Mapping[str, str]] = ..., plan_file: _Optional[_Union[_plan_pb2.PlanFile, _Mapping]] = ..., goal: _Optional[_Union[_plan_pb2.PlanGoal, str]] = ..., verify_graph: _Optional[bytes] = ..., draft_graph: _Optional[bytes] = ..., allow_fallback: _Optional[bool] = ...) -> None: ...

class LoadModelResponse(_message.Message):
    __slots__ = ("success", "serving_fallback")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    SERVING_FALLBACK_FIELD_NUMBER: _ClassVar[int]
    success: bool
    serving_fallback: bool
    def __init__(self, success: _Optional[bool] = ..., serving_fallback: _Optional[bool] = ...) -> None: ...

class RegisterModelRequest(_message.Message):
    __slots__ = ("model", "revision", "plan", "golden", "plan_file", "goal", "weights_only")
    class PlanEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    MODEL_FIELD_NUMBER: _ClassVar[int]
    REVISION_FIELD_NUMBER: _ClassVar[int]
    PLAN_FIELD_NUMBER: _ClassVar[int]
    GOLDEN_FIELD_NUMBER: _ClassVar[int]
    PLAN_FILE_FIELD_NUMBER: _ClassVar[int]
    GOAL_FIELD_NUMBER: _ClassVar[int]
    WEIGHTS_ONLY_FIELD_NUMBER: _ClassVar[int]
    model: str
    revision: str
    plan: _containers.ScalarMap[str, str]
    golden: _plan_pb2.GoldenFile
    plan_file: _plan_pb2.PlanFile
    goal: _plan_pb2.PlanGoal
    weights_only: bool
    def __init__(self, model: _Optional[str] = ..., revision: _Optional[str] = ..., plan: _Optional[_Mapping[str, str]] = ..., golden: _Optional[_Union[_plan_pb2.GoldenFile, _Mapping]] = ..., plan_file: _Optional[_Union[_plan_pb2.PlanFile, _Mapping]] = ..., goal: _Optional[_Union[_plan_pb2.PlanGoal, str]] = ..., weights_only: _Optional[bool] = ...) -> None: ...

class RegisterModelResponse(_message.Message):
    __slots__ = ("model", "revision", "commit", "artifact", "compiled", "weight_bytes")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    REVISION_FIELD_NUMBER: _ClassVar[int]
    COMMIT_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    COMPILED_FIELD_NUMBER: _ClassVar[int]
    WEIGHT_BYTES_FIELD_NUMBER: _ClassVar[int]
    model: str
    revision: str
    commit: str
    artifact: str
    compiled: bool
    weight_bytes: int
    def __init__(self, model: _Optional[str] = ..., revision: _Optional[str] = ..., commit: _Optional[str] = ..., artifact: _Optional[str] = ..., compiled: _Optional[bool] = ..., weight_bytes: _Optional[int] = ...) -> None: ...

class ListModelsRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class ModelInfo(_message.Message):
    __slots__ = ("model", "revision", "commit", "weights_imported", "import_phase", "compiled", "artifact", "weight_bytes", "phase", "active_executors", "serving_executors")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    REVISION_FIELD_NUMBER: _ClassVar[int]
    COMMIT_FIELD_NUMBER: _ClassVar[int]
    WEIGHTS_IMPORTED_FIELD_NUMBER: _ClassVar[int]
    IMPORT_PHASE_FIELD_NUMBER: _ClassVar[int]
    COMPILED_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    WEIGHT_BYTES_FIELD_NUMBER: _ClassVar[int]
    PHASE_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_EXECUTORS_FIELD_NUMBER: _ClassVar[int]
    SERVING_EXECUTORS_FIELD_NUMBER: _ClassVar[int]
    model: str
    revision: str
    commit: str
    weights_imported: bool
    import_phase: str
    compiled: bool
    artifact: str
    weight_bytes: int
    phase: InstancePhase
    active_executors: int
    serving_executors: int
    def __init__(self, model: _Optional[str] = ..., revision: _Optional[str] = ..., commit: _Optional[str] = ..., weights_imported: _Optional[bool] = ..., import_phase: _Optional[str] = ..., compiled: _Optional[bool] = ..., artifact: _Optional[str] = ..., weight_bytes: _Optional[int] = ..., phase: _Optional[_Union[InstancePhase, str]] = ..., active_executors: _Optional[int] = ..., serving_executors: _Optional[int] = ...) -> None: ...

class ListModelsResponse(_message.Message):
    __slots__ = ("models",)
    MODELS_FIELD_NUMBER: _ClassVar[int]
    models: _containers.RepeatedCompositeFieldContainer[ModelInfo]
    def __init__(self, models: _Optional[_Iterable[_Union[ModelInfo, _Mapping]]] = ...) -> None: ...

class JobProgress(_message.Message):
    __slots__ = ("stage", "files_completed", "files_total", "bytes_completed", "detail")
    STAGE_FIELD_NUMBER: _ClassVar[int]
    FILES_COMPLETED_FIELD_NUMBER: _ClassVar[int]
    FILES_TOTAL_FIELD_NUMBER: _ClassVar[int]
    BYTES_COMPLETED_FIELD_NUMBER: _ClassVar[int]
    DETAIL_FIELD_NUMBER: _ClassVar[int]
    stage: str
    files_completed: int
    files_total: int
    bytes_completed: int
    detail: str
    def __init__(self, stage: _Optional[str] = ..., files_completed: _Optional[int] = ..., files_total: _Optional[int] = ..., bytes_completed: _Optional[int] = ..., detail: _Optional[str] = ...) -> None: ...

class JobResult(_message.Message):
    __slots__ = ("model", "revision", "commit", "artifact", "compiled", "weight_bytes")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    REVISION_FIELD_NUMBER: _ClassVar[int]
    COMMIT_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    COMPILED_FIELD_NUMBER: _ClassVar[int]
    WEIGHT_BYTES_FIELD_NUMBER: _ClassVar[int]
    model: str
    revision: str
    commit: str
    artifact: str
    compiled: bool
    weight_bytes: int
    def __init__(self, model: _Optional[str] = ..., revision: _Optional[str] = ..., commit: _Optional[str] = ..., artifact: _Optional[str] = ..., compiled: _Optional[bool] = ..., weight_bytes: _Optional[int] = ...) -> None: ...

class Job(_message.Message):
    __slots__ = ("id", "kind", "target", "phase", "progress", "message", "created_at", "updated_at", "completed_at", "result")
    ID_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    TARGET_FIELD_NUMBER: _ClassVar[int]
    PHASE_FIELD_NUMBER: _ClassVar[int]
    PROGRESS_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_FIELD_NUMBER: _ClassVar[int]
    UPDATED_AT_FIELD_NUMBER: _ClassVar[int]
    COMPLETED_AT_FIELD_NUMBER: _ClassVar[int]
    RESULT_FIELD_NUMBER: _ClassVar[int]
    id: str
    kind: str
    target: str
    phase: JobPhase
    progress: JobProgress
    message: str
    created_at: str
    updated_at: str
    completed_at: str
    result: JobResult
    def __init__(self, id: _Optional[str] = ..., kind: _Optional[str] = ..., target: _Optional[str] = ..., phase: _Optional[_Union[JobPhase, str]] = ..., progress: _Optional[_Union[JobProgress, _Mapping]] = ..., message: _Optional[str] = ..., created_at: _Optional[str] = ..., updated_at: _Optional[str] = ..., completed_at: _Optional[str] = ..., result: _Optional[_Union[JobResult, _Mapping]] = ...) -> None: ...

class StartImportJobRequest(_message.Message):
    __slots__ = ("request",)
    REQUEST_FIELD_NUMBER: _ClassVar[int]
    request: RegisterModelRequest
    def __init__(self, request: _Optional[_Union[RegisterModelRequest, _Mapping]] = ...) -> None: ...

class GetJobRequest(_message.Message):
    __slots__ = ("id",)
    ID_FIELD_NUMBER: _ClassVar[int]
    id: str
    def __init__(self, id: _Optional[str] = ...) -> None: ...

class ListJobsRequest(_message.Message):
    __slots__ = ("kind",)
    KIND_FIELD_NUMBER: _ClassVar[int]
    kind: str
    def __init__(self, kind: _Optional[str] = ...) -> None: ...

class ListJobsResponse(_message.Message):
    __slots__ = ("jobs",)
    JOBS_FIELD_NUMBER: _ClassVar[int]
    jobs: _containers.RepeatedCompositeFieldContainer[Job]
    def __init__(self, jobs: _Optional[_Iterable[_Union[Job, _Mapping]]] = ...) -> None: ...

class NewSessionRequest(_message.Message):
    __slots__ = ("model", "revision", "allow_fallback", "include_worker_handles")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    REVISION_FIELD_NUMBER: _ClassVar[int]
    ALLOW_FALLBACK_FIELD_NUMBER: _ClassVar[int]
    INCLUDE_WORKER_HANDLES_FIELD_NUMBER: _ClassVar[int]
    model: str
    revision: str
    allow_fallback: bool
    include_worker_handles: bool
    def __init__(self, model: _Optional[str] = ..., revision: _Optional[str] = ..., allow_fallback: _Optional[bool] = ..., include_worker_handles: _Optional[bool] = ...) -> None: ...

class NewSessionResponse(_message.Message):
    __slots__ = ("session_id", "plan_hash", "serving_fallback", "worker_session_id", "weights", "kv_cache", "functions")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    PLAN_HASH_FIELD_NUMBER: _ClassVar[int]
    SERVING_FALLBACK_FIELD_NUMBER: _ClassVar[int]
    WORKER_SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    KV_CACHE_FIELD_NUMBER: _ClassVar[int]
    FUNCTIONS_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    plan_hash: str
    serving_fallback: bool
    worker_session_id: str
    weights: _containers.RepeatedCompositeFieldContainer[_worker_pb2.NamedTensorMeta]
    kv_cache: _containers.RepeatedCompositeFieldContainer[_worker_pb2.NamedTensorMeta]
    functions: _containers.RepeatedCompositeFieldContainer[_worker_pb2.FunctionInfo]
    def __init__(self, session_id: _Optional[str] = ..., plan_hash: _Optional[str] = ..., serving_fallback: _Optional[bool] = ..., worker_session_id: _Optional[str] = ..., weights: _Optional[_Iterable[_Union[_worker_pb2.NamedTensorMeta, _Mapping]]] = ..., kv_cache: _Optional[_Iterable[_Union[_worker_pb2.NamedTensorMeta, _Mapping]]] = ..., functions: _Optional[_Iterable[_Union[_worker_pb2.FunctionInfo, _Mapping]]] = ...) -> None: ...

class ChatRequest(_message.Message):
    __slots__ = ("session_id", "text", "max_new_tokens", "raw_prompt")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    MAX_NEW_TOKENS_FIELD_NUMBER: _ClassVar[int]
    RAW_PROMPT_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    text: str
    max_new_tokens: int
    raw_prompt: bool
    def __init__(self, session_id: _Optional[str] = ..., text: _Optional[str] = ..., max_new_tokens: _Optional[int] = ..., raw_prompt: _Optional[bool] = ...) -> None: ...

class SpeculationStats(_message.Message):
    __slots__ = ("depth", "decode_steps", "drafted_by_position", "accepted_by_position", "median_draft_ms", "median_verify_ms")
    DEPTH_FIELD_NUMBER: _ClassVar[int]
    DECODE_STEPS_FIELD_NUMBER: _ClassVar[int]
    DRAFTED_BY_POSITION_FIELD_NUMBER: _ClassVar[int]
    ACCEPTED_BY_POSITION_FIELD_NUMBER: _ClassVar[int]
    MEDIAN_DRAFT_MS_FIELD_NUMBER: _ClassVar[int]
    MEDIAN_VERIFY_MS_FIELD_NUMBER: _ClassVar[int]
    depth: int
    decode_steps: int
    drafted_by_position: _containers.RepeatedScalarFieldContainer[int]
    accepted_by_position: _containers.RepeatedScalarFieldContainer[int]
    median_draft_ms: float
    median_verify_ms: float
    def __init__(self, depth: _Optional[int] = ..., decode_steps: _Optional[int] = ..., drafted_by_position: _Optional[_Iterable[int]] = ..., accepted_by_position: _Optional[_Iterable[int]] = ..., median_draft_ms: _Optional[float] = ..., median_verify_ms: _Optional[float] = ...) -> None: ...

class ChatResponse(_message.Message):
    __slots__ = ("text", "session_tokens", "new_prompt_tokens", "generated", "prefill_ms", "ms_per_token", "peak_gpu_bytes", "speculation", "finish_reason")
    TEXT_FIELD_NUMBER: _ClassVar[int]
    SESSION_TOKENS_FIELD_NUMBER: _ClassVar[int]
    NEW_PROMPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    GENERATED_FIELD_NUMBER: _ClassVar[int]
    PREFILL_MS_FIELD_NUMBER: _ClassVar[int]
    MS_PER_TOKEN_FIELD_NUMBER: _ClassVar[int]
    PEAK_GPU_BYTES_FIELD_NUMBER: _ClassVar[int]
    SPECULATION_FIELD_NUMBER: _ClassVar[int]
    FINISH_REASON_FIELD_NUMBER: _ClassVar[int]
    text: str
    session_tokens: int
    new_prompt_tokens: int
    generated: int
    prefill_ms: float
    ms_per_token: float
    peak_gpu_bytes: int
    speculation: SpeculationStats
    finish_reason: FinishReason
    def __init__(self, text: _Optional[str] = ..., session_tokens: _Optional[int] = ..., new_prompt_tokens: _Optional[int] = ..., generated: _Optional[int] = ..., prefill_ms: _Optional[float] = ..., ms_per_token: _Optional[float] = ..., peak_gpu_bytes: _Optional[int] = ..., speculation: _Optional[_Union[SpeculationStats, _Mapping]] = ..., finish_reason: _Optional[_Union[FinishReason, str]] = ...) -> None: ...

class ExecuteChatRequest(_message.Message):
    __slots__ = ("request", "telemetry")
    REQUEST_FIELD_NUMBER: _ClassVar[int]
    TELEMETRY_FIELD_NUMBER: _ClassVar[int]
    request: ChatRequest
    telemetry: Telemetry
    def __init__(self, request: _Optional[_Union[ChatRequest, _Mapping]] = ..., telemetry: _Optional[_Union[Telemetry, str]] = ...) -> None: ...

class ExecuteChatResponse(_message.Message):
    __slots__ = ("response", "telemetry_json")
    RESPONSE_FIELD_NUMBER: _ClassVar[int]
    TELEMETRY_JSON_FIELD_NUMBER: _ClassVar[int]
    response: ChatResponse
    telemetry_json: str
    def __init__(self, response: _Optional[_Union[ChatResponse, _Mapping]] = ..., telemetry_json: _Optional[str] = ...) -> None: ...

class GenerateRequest(_message.Message):
    __slots__ = ("session_id", "input_ids", "max_new_tokens", "do_sample", "temperature", "top_k", "top_p", "repetition_penalty", "eos_token_id", "seed", "ignore_eos")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    INPUT_IDS_FIELD_NUMBER: _ClassVar[int]
    MAX_NEW_TOKENS_FIELD_NUMBER: _ClassVar[int]
    DO_SAMPLE_FIELD_NUMBER: _ClassVar[int]
    TEMPERATURE_FIELD_NUMBER: _ClassVar[int]
    TOP_K_FIELD_NUMBER: _ClassVar[int]
    TOP_P_FIELD_NUMBER: _ClassVar[int]
    REPETITION_PENALTY_FIELD_NUMBER: _ClassVar[int]
    EOS_TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    IGNORE_EOS_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    input_ids: _containers.RepeatedScalarFieldContainer[int]
    max_new_tokens: int
    do_sample: bool
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    eos_token_id: _containers.RepeatedScalarFieldContainer[int]
    seed: int
    ignore_eos: bool
    def __init__(self, session_id: _Optional[str] = ..., input_ids: _Optional[_Iterable[int]] = ..., max_new_tokens: _Optional[int] = ..., do_sample: _Optional[bool] = ..., temperature: _Optional[float] = ..., top_k: _Optional[int] = ..., top_p: _Optional[float] = ..., repetition_penalty: _Optional[float] = ..., eos_token_id: _Optional[_Iterable[int]] = ..., seed: _Optional[int] = ..., ignore_eos: _Optional[bool] = ...) -> None: ...

class GenerateResponse(_message.Message):
    __slots__ = ("token_ids", "done", "finish_reason", "prompt_tokens", "prefilled_tokens", "generated", "prefill_ms", "ms_per_token", "peak_gpu_bytes", "speculation")
    TOKEN_IDS_FIELD_NUMBER: _ClassVar[int]
    DONE_FIELD_NUMBER: _ClassVar[int]
    FINISH_REASON_FIELD_NUMBER: _ClassVar[int]
    PROMPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    PREFILLED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    GENERATED_FIELD_NUMBER: _ClassVar[int]
    PREFILL_MS_FIELD_NUMBER: _ClassVar[int]
    MS_PER_TOKEN_FIELD_NUMBER: _ClassVar[int]
    PEAK_GPU_BYTES_FIELD_NUMBER: _ClassVar[int]
    SPECULATION_FIELD_NUMBER: _ClassVar[int]
    token_ids: _containers.RepeatedScalarFieldContainer[int]
    done: bool
    finish_reason: FinishReason
    prompt_tokens: int
    prefilled_tokens: int
    generated: int
    prefill_ms: float
    ms_per_token: float
    peak_gpu_bytes: int
    speculation: SpeculationStats
    def __init__(self, token_ids: _Optional[_Iterable[int]] = ..., done: _Optional[bool] = ..., finish_reason: _Optional[_Union[FinishReason, str]] = ..., prompt_tokens: _Optional[int] = ..., prefilled_tokens: _Optional[int] = ..., generated: _Optional[int] = ..., prefill_ms: _Optional[float] = ..., ms_per_token: _Optional[float] = ..., peak_gpu_bytes: _Optional[int] = ..., speculation: _Optional[_Union[SpeculationStats, _Mapping]] = ...) -> None: ...

class DecodeKernelEvent(_message.Message):
    __slots__ = ("name", "segment", "start_us", "duration_us", "order", "stream")
    NAME_FIELD_NUMBER: _ClassVar[int]
    SEGMENT_FIELD_NUMBER: _ClassVar[int]
    START_US_FIELD_NUMBER: _ClassVar[int]
    DURATION_US_FIELD_NUMBER: _ClassVar[int]
    ORDER_FIELD_NUMBER: _ClassVar[int]
    STREAM_FIELD_NUMBER: _ClassVar[int]
    name: str
    segment: str
    start_us: float
    duration_us: float
    order: int
    stream: int
    def __init__(self, name: _Optional[str] = ..., segment: _Optional[str] = ..., start_us: _Optional[float] = ..., duration_us: _Optional[float] = ..., order: _Optional[int] = ..., stream: _Optional[int] = ...) -> None: ...

class DecodeStepTrace(_message.Message):
    __slots__ = ("step_index", "wall_ms", "cuda_event_ms", "kernel_sum_us", "events")
    STEP_INDEX_FIELD_NUMBER: _ClassVar[int]
    WALL_MS_FIELD_NUMBER: _ClassVar[int]
    CUDA_EVENT_MS_FIELD_NUMBER: _ClassVar[int]
    KERNEL_SUM_US_FIELD_NUMBER: _ClassVar[int]
    EVENTS_FIELD_NUMBER: _ClassVar[int]
    step_index: int
    wall_ms: float
    cuda_event_ms: float
    kernel_sum_us: float
    events: _containers.RepeatedCompositeFieldContainer[DecodeKernelEvent]
    def __init__(self, step_index: _Optional[int] = ..., wall_ms: _Optional[float] = ..., cuda_event_ms: _Optional[float] = ..., kernel_sum_us: _Optional[float] = ..., events: _Optional[_Iterable[_Union[DecodeKernelEvent, _Mapping]]] = ...) -> None: ...

class DecodeKernelProfile(_message.Message):
    __slots__ = ("plan_hash", "device", "backend", "measured_step_ms", "steps")
    PLAN_HASH_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    BACKEND_FIELD_NUMBER: _ClassVar[int]
    MEASURED_STEP_MS_FIELD_NUMBER: _ClassVar[int]
    STEPS_FIELD_NUMBER: _ClassVar[int]
    plan_hash: str
    device: str
    backend: str
    measured_step_ms: float
    steps: _containers.RepeatedCompositeFieldContainer[DecodeStepTrace]
    def __init__(self, plan_hash: _Optional[str] = ..., device: _Optional[str] = ..., backend: _Optional[str] = ..., measured_step_ms: _Optional[float] = ..., steps: _Optional[_Iterable[_Union[DecodeStepTrace, _Mapping]]] = ...) -> None: ...

class ExecuteRequest(_message.Message):
    __slots__ = ("request", "telemetry", "record_run", "profile_decode_steps")
    REQUEST_FIELD_NUMBER: _ClassVar[int]
    TELEMETRY_FIELD_NUMBER: _ClassVar[int]
    RECORD_RUN_FIELD_NUMBER: _ClassVar[int]
    PROFILE_DECODE_STEPS_FIELD_NUMBER: _ClassVar[int]
    request: GenerateRequest
    telemetry: Telemetry
    record_run: bool
    profile_decode_steps: int
    def __init__(self, request: _Optional[_Union[GenerateRequest, _Mapping]] = ..., telemetry: _Optional[_Union[Telemetry, str]] = ..., record_run: _Optional[bool] = ..., profile_decode_steps: _Optional[int] = ...) -> None: ...

class ExecuteResponse(_message.Message):
    __slots__ = ("response", "telemetry_json", "run_record", "decode_profile")
    RESPONSE_FIELD_NUMBER: _ClassVar[int]
    TELEMETRY_JSON_FIELD_NUMBER: _ClassVar[int]
    RUN_RECORD_FIELD_NUMBER: _ClassVar[int]
    DECODE_PROFILE_FIELD_NUMBER: _ClassVar[int]
    response: GenerateResponse
    telemetry_json: str
    run_record: _plan_pb2.PlanFile
    decode_profile: DecodeKernelProfile
    def __init__(self, response: _Optional[_Union[GenerateResponse, _Mapping]] = ..., telemetry_json: _Optional[str] = ..., run_record: _Optional[_Union[_plan_pb2.PlanFile, _Mapping]] = ..., decode_profile: _Optional[_Union[DecodeKernelProfile, _Mapping]] = ...) -> None: ...

class GetModelStatsRequest(_message.Message):
    __slots__ = ("model", "records")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    RECORDS_FIELD_NUMBER: _ClassVar[int]
    model: str
    records: bool
    def __init__(self, model: _Optional[str] = ..., records: _Optional[bool] = ...) -> None: ...

class GetModelStatsResponse(_message.Message):
    __slots__ = ("summary_json", "records_jsonl")
    SUMMARY_JSON_FIELD_NUMBER: _ClassVar[int]
    RECORDS_JSONL_FIELD_NUMBER: _ClassVar[int]
    summary_json: str
    records_jsonl: str
    def __init__(self, summary_json: _Optional[str] = ..., records_jsonl: _Optional[str] = ...) -> None: ...

class DescribeRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class DescribeResponse(_message.Message):
    __slots__ = ("hardware_json",)
    HARDWARE_JSON_FIELD_NUMBER: _ClassVar[int]
    hardware_json: str
    def __init__(self, hardware_json: _Optional[str] = ...) -> None: ...

class ExplainModelRequest(_message.Message):
    __slots__ = ("model",)
    MODEL_FIELD_NUMBER: _ClassVar[int]
    model: str
    def __init__(self, model: _Optional[str] = ...) -> None: ...

class ExplainModelResponse(_message.Message):
    __slots__ = ("plan_json",)
    PLAN_JSON_FIELD_NUMBER: _ClassVar[int]
    plan_json: str
    def __init__(self, plan_json: _Optional[str] = ...) -> None: ...

class DescribeNodesRequest(_message.Message):
    __slots__ = ("manifest_json", "binding_json", "decode_graph", "prefill_graph")
    MANIFEST_JSON_FIELD_NUMBER: _ClassVar[int]
    BINDING_JSON_FIELD_NUMBER: _ClassVar[int]
    DECODE_GRAPH_FIELD_NUMBER: _ClassVar[int]
    PREFILL_GRAPH_FIELD_NUMBER: _ClassVar[int]
    manifest_json: str
    binding_json: str
    decode_graph: bytes
    prefill_graph: bytes
    def __init__(self, manifest_json: _Optional[str] = ..., binding_json: _Optional[str] = ..., decode_graph: _Optional[bytes] = ..., prefill_graph: _Optional[bytes] = ...) -> None: ...

class DescribeNodesResponse(_message.Message):
    __slots__ = ("nodes_json", "cuts_json")
    NODES_JSON_FIELD_NUMBER: _ClassVar[int]
    CUTS_JSON_FIELD_NUMBER: _ClassVar[int]
    nodes_json: str
    cuts_json: str
    def __init__(self, nodes_json: _Optional[str] = ..., cuts_json: _Optional[str] = ...) -> None: ...

class ServeNodesRequest(_message.Message):
    __slots__ = ("manifest_json", "binding_json", "decode_graph", "nodes")
    MANIFEST_JSON_FIELD_NUMBER: _ClassVar[int]
    BINDING_JSON_FIELD_NUMBER: _ClassVar[int]
    DECODE_GRAPH_FIELD_NUMBER: _ClassVar[int]
    NODES_FIELD_NUMBER: _ClassVar[int]
    manifest_json: str
    binding_json: str
    decode_graph: bytes
    nodes: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, manifest_json: _Optional[str] = ..., binding_json: _Optional[str] = ..., decode_graph: _Optional[bytes] = ..., nodes: _Optional[_Iterable[str]] = ...) -> None: ...

class ServeNodesResponse(_message.Message):
    __slots__ = ("port",)
    PORT_FIELD_NUMBER: _ClassVar[int]
    port: int
    def __init__(self, port: _Optional[int] = ...) -> None: ...

class ServeRangeRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class ServeRangeResponse(_message.Message):
    __slots__ = ("port", "layer_range", "state")
    PORT_FIELD_NUMBER: _ClassVar[int]
    LAYER_RANGE_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    port: int
    layer_range: str
    state: LoadState
    def __init__(self, port: _Optional[int] = ..., layer_range: _Optional[str] = ..., state: _Optional[_Union[LoadState, str]] = ...) -> None: ...

class GetLoadRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class GetLoadResponse(_message.Message):
    __slots__ = ("state", "error", "bytes_rehydrated", "plan_hash")
    STATE_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    BYTES_REHYDRATED_FIELD_NUMBER: _ClassVar[int]
    PLAN_HASH_FIELD_NUMBER: _ClassVar[int]
    state: LoadState
    error: str
    bytes_rehydrated: int
    plan_hash: str
    def __init__(self, state: _Optional[_Union[LoadState, str]] = ..., error: _Optional[str] = ..., bytes_rehydrated: _Optional[int] = ..., plan_hash: _Optional[str] = ...) -> None: ...

class ChatMessage(_message.Message):
    __slots__ = ("role", "content")
    ROLE_FIELD_NUMBER: _ClassVar[int]
    CONTENT_FIELD_NUMBER: _ClassVar[int]
    role: str
    content: str
    def __init__(self, role: _Optional[str] = ..., content: _Optional[str] = ...) -> None: ...

class TokenizeChatRequest(_message.Message):
    __slots__ = ("model", "messages", "add_generation_prompt", "chat_template_kwargs_json")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    MESSAGES_FIELD_NUMBER: _ClassVar[int]
    ADD_GENERATION_PROMPT_FIELD_NUMBER: _ClassVar[int]
    CHAT_TEMPLATE_KWARGS_JSON_FIELD_NUMBER: _ClassVar[int]
    model: str
    messages: _containers.RepeatedCompositeFieldContainer[ChatMessage]
    add_generation_prompt: bool
    chat_template_kwargs_json: str
    def __init__(self, model: _Optional[str] = ..., messages: _Optional[_Iterable[_Union[ChatMessage, _Mapping]]] = ..., add_generation_prompt: _Optional[bool] = ..., chat_template_kwargs_json: _Optional[str] = ...) -> None: ...

class TokenizeChatResponse(_message.Message):
    __slots__ = ("input_ids",)
    INPUT_IDS_FIELD_NUMBER: _ClassVar[int]
    input_ids: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, input_ids: _Optional[_Iterable[int]] = ...) -> None: ...

class GetVocabRequest(_message.Message):
    __slots__ = ("model",)
    MODEL_FIELD_NUMBER: _ClassVar[int]
    model: str
    def __init__(self, model: _Optional[str] = ...) -> None: ...

class GetVocabResponse(_message.Message):
    __slots__ = ("pieces", "special_token_ids")
    PIECES_FIELD_NUMBER: _ClassVar[int]
    SPECIAL_TOKEN_IDS_FIELD_NUMBER: _ClassVar[int]
    pieces: _containers.RepeatedScalarFieldContainer[bytes]
    special_token_ids: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, pieces: _Optional[_Iterable[bytes]] = ..., special_token_ids: _Optional[_Iterable[int]] = ...) -> None: ...

class CompileRequest(_message.Message):
    __slots__ = ("artifact", "plan", "machine_kind", "software_version", "device", "packages", "parallel_builds", "model", "program")
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    PLAN_FIELD_NUMBER: _ClassVar[int]
    MACHINE_KIND_FIELD_NUMBER: _ClassVar[int]
    SOFTWARE_VERSION_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    PACKAGES_FIELD_NUMBER: _ClassVar[int]
    PARALLEL_BUILDS_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    PROGRAM_FIELD_NUMBER: _ClassVar[int]
    artifact: str
    plan: _plan_pb2.PlanFile
    machine_kind: str
    software_version: str
    device: str
    packages: _containers.RepeatedCompositeFieldContainer[_plan_pb2.Package]
    parallel_builds: int
    model: str
    program: str
    def __init__(self, artifact: _Optional[str] = ..., plan: _Optional[_Union[_plan_pb2.PlanFile, _Mapping]] = ..., machine_kind: _Optional[str] = ..., software_version: _Optional[str] = ..., device: _Optional[str] = ..., packages: _Optional[_Iterable[_Union[_plan_pb2.Package, _Mapping]]] = ..., parallel_builds: _Optional[int] = ..., model: _Optional[str] = ..., program: _Optional[str] = ...) -> None: ...

class CompileResponse(_message.Message):
    __slots__ = ("report",)
    REPORT_FIELD_NUMBER: _ClassVar[int]
    report: _plan_pb2.PackageReport
    def __init__(self, report: _Optional[_Union[_plan_pb2.PackageReport, _Mapping]] = ...) -> None: ...

class BodyCompileTarget(_message.Message):
    __slots__ = ("op", "body", "node")
    OP_FIELD_NUMBER: _ClassVar[int]
    BODY_FIELD_NUMBER: _ClassVar[int]
    NODE_FIELD_NUMBER: _ClassVar[int]
    op: str
    body: str
    node: str
    def __init__(self, op: _Optional[str] = ..., body: _Optional[str] = ..., node: _Optional[str] = ...) -> None: ...

class CompileBodiesRequest(_message.Message):
    __slots__ = ("artifact", "plan", "machine_kind", "software_version", "device", "targets", "program")
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    PLAN_FIELD_NUMBER: _ClassVar[int]
    MACHINE_KIND_FIELD_NUMBER: _ClassVar[int]
    SOFTWARE_VERSION_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    TARGETS_FIELD_NUMBER: _ClassVar[int]
    PROGRAM_FIELD_NUMBER: _ClassVar[int]
    artifact: str
    plan: _plan_pb2.PlanFile
    machine_kind: str
    software_version: str
    device: str
    targets: _containers.RepeatedCompositeFieldContainer[BodyCompileTarget]
    program: str
    def __init__(self, artifact: _Optional[str] = ..., plan: _Optional[_Union[_plan_pb2.PlanFile, _Mapping]] = ..., machine_kind: _Optional[str] = ..., software_version: _Optional[str] = ..., device: _Optional[str] = ..., targets: _Optional[_Iterable[_Union[BodyCompileTarget, _Mapping]]] = ..., program: _Optional[str] = ...) -> None: ...

class CompileBodiesResponse(_message.Message):
    __slots__ = ("outcomes",)
    OUTCOMES_FIELD_NUMBER: _ClassVar[int]
    outcomes: _containers.RepeatedCompositeFieldContainer[_plan_pb2.BodyCompileOutcome]
    def __init__(self, outcomes: _Optional[_Iterable[_Union[_plan_pb2.BodyCompileOutcome, _Mapping]]] = ...) -> None: ...

class ModelHardwareSummary(_message.Message):
    __slots__ = ("machine", "machine_kind", "accelerator", "device", "executor_count", "best_measured_tok_per_sec", "best_measured_ms_per_token")
    MACHINE_FIELD_NUMBER: _ClassVar[int]
    MACHINE_KIND_FIELD_NUMBER: _ClassVar[int]
    ACCELERATOR_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    EXECUTOR_COUNT_FIELD_NUMBER: _ClassVar[int]
    BEST_MEASURED_TOK_PER_SEC_FIELD_NUMBER: _ClassVar[int]
    BEST_MEASURED_MS_PER_TOKEN_FIELD_NUMBER: _ClassVar[int]
    machine: str
    machine_kind: str
    accelerator: str
    device: str
    executor_count: int
    best_measured_tok_per_sec: float
    best_measured_ms_per_token: float
    def __init__(self, machine: _Optional[str] = ..., machine_kind: _Optional[str] = ..., accelerator: _Optional[str] = ..., device: _Optional[str] = ..., executor_count: _Optional[int] = ..., best_measured_tok_per_sec: _Optional[float] = ..., best_measured_ms_per_token: _Optional[float] = ...) -> None: ...

class FleetModel(_message.Message):
    __slots__ = ("model", "commit", "artifact", "slug", "dense_bytes", "expert_bytes", "active_decode_bytes", "active_executor_count", "best_measured_tok_per_sec", "active_hardware")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    COMMIT_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    SLUG_FIELD_NUMBER: _ClassVar[int]
    DENSE_BYTES_FIELD_NUMBER: _ClassVar[int]
    EXPERT_BYTES_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_DECODE_BYTES_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_EXECUTOR_COUNT_FIELD_NUMBER: _ClassVar[int]
    BEST_MEASURED_TOK_PER_SEC_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_HARDWARE_FIELD_NUMBER: _ClassVar[int]
    model: str
    commit: str
    artifact: str
    slug: str
    dense_bytes: int
    expert_bytes: int
    active_decode_bytes: int
    active_executor_count: int
    best_measured_tok_per_sec: float
    active_hardware: _containers.RepeatedCompositeFieldContainer[ModelHardwareSummary]
    def __init__(self, model: _Optional[str] = ..., commit: _Optional[str] = ..., artifact: _Optional[str] = ..., slug: _Optional[str] = ..., dense_bytes: _Optional[int] = ..., expert_bytes: _Optional[int] = ..., active_decode_bytes: _Optional[int] = ..., active_executor_count: _Optional[int] = ..., best_measured_tok_per_sec: _Optional[float] = ..., active_hardware: _Optional[_Iterable[_Union[ModelHardwareSummary, _Mapping]]] = ...) -> None: ...

class FleetInstance(_message.Message):
    __slots__ = ("key", "model", "artifact", "phase", "executor", "machine_kind", "generation", "observed_generation", "plan_hash", "has_plan", "last_error", "next_attempt_rfc3339", "has_estimates", "model_slug", "machine", "accelerator", "measured_tok_per_sec", "measured_ms_per_token", "requests_served", "serving_fallback", "target_plan_hash", "device")
    KEY_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    PHASE_FIELD_NUMBER: _ClassVar[int]
    EXECUTOR_FIELD_NUMBER: _ClassVar[int]
    MACHINE_KIND_FIELD_NUMBER: _ClassVar[int]
    GENERATION_FIELD_NUMBER: _ClassVar[int]
    OBSERVED_GENERATION_FIELD_NUMBER: _ClassVar[int]
    PLAN_HASH_FIELD_NUMBER: _ClassVar[int]
    HAS_PLAN_FIELD_NUMBER: _ClassVar[int]
    LAST_ERROR_FIELD_NUMBER: _ClassVar[int]
    NEXT_ATTEMPT_RFC3339_FIELD_NUMBER: _ClassVar[int]
    HAS_ESTIMATES_FIELD_NUMBER: _ClassVar[int]
    MODEL_SLUG_FIELD_NUMBER: _ClassVar[int]
    MACHINE_FIELD_NUMBER: _ClassVar[int]
    ACCELERATOR_FIELD_NUMBER: _ClassVar[int]
    MEASURED_TOK_PER_SEC_FIELD_NUMBER: _ClassVar[int]
    MEASURED_MS_PER_TOKEN_FIELD_NUMBER: _ClassVar[int]
    REQUESTS_SERVED_FIELD_NUMBER: _ClassVar[int]
    SERVING_FALLBACK_FIELD_NUMBER: _ClassVar[int]
    TARGET_PLAN_HASH_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    key: str
    model: str
    artifact: str
    phase: InstancePhase
    executor: str
    machine_kind: str
    generation: int
    observed_generation: int
    plan_hash: str
    has_plan: bool
    last_error: str
    next_attempt_rfc3339: str
    has_estimates: bool
    model_slug: str
    machine: str
    accelerator: str
    measured_tok_per_sec: float
    measured_ms_per_token: float
    requests_served: int
    serving_fallback: bool
    target_plan_hash: str
    device: str
    def __init__(self, key: _Optional[str] = ..., model: _Optional[str] = ..., artifact: _Optional[str] = ..., phase: _Optional[_Union[InstancePhase, str]] = ..., executor: _Optional[str] = ..., machine_kind: _Optional[str] = ..., generation: _Optional[int] = ..., observed_generation: _Optional[int] = ..., plan_hash: _Optional[str] = ..., has_plan: _Optional[bool] = ..., last_error: _Optional[str] = ..., next_attempt_rfc3339: _Optional[str] = ..., has_estimates: _Optional[bool] = ..., model_slug: _Optional[str] = ..., machine: _Optional[str] = ..., accelerator: _Optional[str] = ..., measured_tok_per_sec: _Optional[float] = ..., measured_ms_per_token: _Optional[float] = ..., requests_served: _Optional[int] = ..., serving_fallback: _Optional[bool] = ..., target_plan_hash: _Optional[str] = ..., device: _Optional[str] = ...) -> None: ...

class WorkerPodInfo(_message.Message):
    __slots__ = ("pod_name", "agent_host", "endpoint", "device", "active_sessions", "shared_device_weights", "tiers", "last_error")
    POD_NAME_FIELD_NUMBER: _ClassVar[int]
    AGENT_HOST_FIELD_NUMBER: _ClassVar[int]
    ENDPOINT_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_SESSIONS_FIELD_NUMBER: _ClassVar[int]
    SHARED_DEVICE_WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    TIERS_FIELD_NUMBER: _ClassVar[int]
    LAST_ERROR_FIELD_NUMBER: _ClassVar[int]
    pod_name: str
    agent_host: str
    endpoint: str
    device: str
    active_sessions: int
    shared_device_weights: int
    tiers: _containers.RepeatedCompositeFieldContainer[_worker_pb2.MemoryTierInfo]
    last_error: str
    def __init__(self, pod_name: _Optional[str] = ..., agent_host: _Optional[str] = ..., endpoint: _Optional[str] = ..., device: _Optional[str] = ..., active_sessions: _Optional[int] = ..., shared_device_weights: _Optional[int] = ..., tiers: _Optional[_Iterable[_Union[_worker_pb2.MemoryTierInfo, _Mapping]]] = ..., last_error: _Optional[str] = ...) -> None: ...

class RouterStatus(_message.Message):
    __slots__ = ("models", "instances", "workers")
    MODELS_FIELD_NUMBER: _ClassVar[int]
    INSTANCES_FIELD_NUMBER: _ClassVar[int]
    WORKERS_FIELD_NUMBER: _ClassVar[int]
    models: _containers.RepeatedCompositeFieldContainer[FleetModel]
    instances: _containers.RepeatedCompositeFieldContainer[FleetInstance]
    workers: _containers.RepeatedCompositeFieldContainer[WorkerPodInfo]
    def __init__(self, models: _Optional[_Iterable[_Union[FleetModel, _Mapping]]] = ..., instances: _Optional[_Iterable[_Union[FleetInstance, _Mapping]]] = ..., workers: _Optional[_Iterable[_Union[WorkerPodInfo, _Mapping]]] = ...) -> None: ...

class HardwareEstimate(_message.Message):
    __slots__ = ("machine", "description", "is_gpu", "accelerator", "cpu_threads", "ram_bytes", "gpu_memory_bytes", "gpu_count", "is_current", "fits", "infeasible_reason", "ms_per_token", "tokens_per_sec", "on_demand_usd_per_hour", "spot_usd_per_hour", "on_demand_usd_per_million_tokens", "spot_usd_per_million_tokens", "basis", "price_basis", "accelerator_device")
    MACHINE_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    IS_GPU_FIELD_NUMBER: _ClassVar[int]
    ACCELERATOR_FIELD_NUMBER: _ClassVar[int]
    CPU_THREADS_FIELD_NUMBER: _ClassVar[int]
    RAM_BYTES_FIELD_NUMBER: _ClassVar[int]
    GPU_MEMORY_BYTES_FIELD_NUMBER: _ClassVar[int]
    GPU_COUNT_FIELD_NUMBER: _ClassVar[int]
    IS_CURRENT_FIELD_NUMBER: _ClassVar[int]
    FITS_FIELD_NUMBER: _ClassVar[int]
    INFEASIBLE_REASON_FIELD_NUMBER: _ClassVar[int]
    MS_PER_TOKEN_FIELD_NUMBER: _ClassVar[int]
    TOKENS_PER_SEC_FIELD_NUMBER: _ClassVar[int]
    ON_DEMAND_USD_PER_HOUR_FIELD_NUMBER: _ClassVar[int]
    SPOT_USD_PER_HOUR_FIELD_NUMBER: _ClassVar[int]
    ON_DEMAND_USD_PER_MILLION_TOKENS_FIELD_NUMBER: _ClassVar[int]
    SPOT_USD_PER_MILLION_TOKENS_FIELD_NUMBER: _ClassVar[int]
    BASIS_FIELD_NUMBER: _ClassVar[int]
    PRICE_BASIS_FIELD_NUMBER: _ClassVar[int]
    ACCELERATOR_DEVICE_FIELD_NUMBER: _ClassVar[int]
    machine: str
    description: str
    is_gpu: bool
    accelerator: str
    cpu_threads: int
    ram_bytes: int
    gpu_memory_bytes: int
    gpu_count: int
    is_current: bool
    fits: bool
    infeasible_reason: str
    ms_per_token: float
    tokens_per_sec: float
    on_demand_usd_per_hour: float
    spot_usd_per_hour: float
    on_demand_usd_per_million_tokens: float
    spot_usd_per_million_tokens: float
    basis: _containers.RepeatedScalarFieldContainer[str]
    price_basis: str
    accelerator_device: str
    def __init__(self, machine: _Optional[str] = ..., description: _Optional[str] = ..., is_gpu: _Optional[bool] = ..., accelerator: _Optional[str] = ..., cpu_threads: _Optional[int] = ..., ram_bytes: _Optional[int] = ..., gpu_memory_bytes: _Optional[int] = ..., gpu_count: _Optional[int] = ..., is_current: _Optional[bool] = ..., fits: _Optional[bool] = ..., infeasible_reason: _Optional[str] = ..., ms_per_token: _Optional[float] = ..., tokens_per_sec: _Optional[float] = ..., on_demand_usd_per_hour: _Optional[float] = ..., spot_usd_per_hour: _Optional[float] = ..., on_demand_usd_per_million_tokens: _Optional[float] = ..., spot_usd_per_million_tokens: _Optional[float] = ..., basis: _Optional[_Iterable[str]] = ..., price_basis: _Optional[str] = ..., accelerator_device: _Optional[str] = ...) -> None: ...

class InstanceEstimates(_message.Message):
    __slots__ = ("key", "model", "artifact", "current_machine", "current_machine_kind", "dense_bytes", "expert_bytes", "active_decode_bytes", "estimates")
    KEY_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    CURRENT_MACHINE_FIELD_NUMBER: _ClassVar[int]
    CURRENT_MACHINE_KIND_FIELD_NUMBER: _ClassVar[int]
    DENSE_BYTES_FIELD_NUMBER: _ClassVar[int]
    EXPERT_BYTES_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_DECODE_BYTES_FIELD_NUMBER: _ClassVar[int]
    ESTIMATES_FIELD_NUMBER: _ClassVar[int]
    key: str
    model: str
    artifact: str
    current_machine: str
    current_machine_kind: str
    dense_bytes: int
    expert_bytes: int
    active_decode_bytes: int
    estimates: _containers.RepeatedCompositeFieldContainer[HardwareEstimate]
    def __init__(self, key: _Optional[str] = ..., model: _Optional[str] = ..., artifact: _Optional[str] = ..., current_machine: _Optional[str] = ..., current_machine_kind: _Optional[str] = ..., dense_bytes: _Optional[int] = ..., expert_bytes: _Optional[int] = ..., active_decode_bytes: _Optional[int] = ..., estimates: _Optional[_Iterable[_Union[HardwareEstimate, _Mapping]]] = ...) -> None: ...

class BenchmarkModeResult(_message.Message):
    __slots__ = ("name", "plan_hash", "generated_tokens", "prefill_ms", "ms_per_token", "tok_per_sec", "speedup", "percent_of_floor", "peak_gpu_bytes", "speculation_depth", "accepted_drafts_a_step", "tokens_a_stream_a_step")
    NAME_FIELD_NUMBER: _ClassVar[int]
    PLAN_HASH_FIELD_NUMBER: _ClassVar[int]
    GENERATED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    PREFILL_MS_FIELD_NUMBER: _ClassVar[int]
    MS_PER_TOKEN_FIELD_NUMBER: _ClassVar[int]
    TOK_PER_SEC_FIELD_NUMBER: _ClassVar[int]
    SPEEDUP_FIELD_NUMBER: _ClassVar[int]
    PERCENT_OF_FLOOR_FIELD_NUMBER: _ClassVar[int]
    PEAK_GPU_BYTES_FIELD_NUMBER: _ClassVar[int]
    SPECULATION_DEPTH_FIELD_NUMBER: _ClassVar[int]
    ACCEPTED_DRAFTS_A_STEP_FIELD_NUMBER: _ClassVar[int]
    TOKENS_A_STREAM_A_STEP_FIELD_NUMBER: _ClassVar[int]
    name: str
    plan_hash: str
    generated_tokens: int
    prefill_ms: float
    ms_per_token: float
    tok_per_sec: float
    speedup: float
    percent_of_floor: float
    peak_gpu_bytes: int
    speculation_depth: int
    accepted_drafts_a_step: float
    tokens_a_stream_a_step: float
    def __init__(self, name: _Optional[str] = ..., plan_hash: _Optional[str] = ..., generated_tokens: _Optional[int] = ..., prefill_ms: _Optional[float] = ..., ms_per_token: _Optional[float] = ..., tok_per_sec: _Optional[float] = ..., speedup: _Optional[float] = ..., percent_of_floor: _Optional[float] = ..., peak_gpu_bytes: _Optional[int] = ..., speculation_depth: _Optional[int] = ..., accepted_drafts_a_step: _Optional[float] = ..., tokens_a_stream_a_step: _Optional[float] = ...) -> None: ...

class BenchmarkSummary(_message.Message):
    __slots__ = ("model", "machine_kind", "bandwidth_gbs", "active_bytes_per_token", "floor_ms_per_token", "floor_tok_per_sec", "tokens_match", "modes", "machine")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    MACHINE_KIND_FIELD_NUMBER: _ClassVar[int]
    BANDWIDTH_GBS_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_BYTES_PER_TOKEN_FIELD_NUMBER: _ClassVar[int]
    FLOOR_MS_PER_TOKEN_FIELD_NUMBER: _ClassVar[int]
    FLOOR_TOK_PER_SEC_FIELD_NUMBER: _ClassVar[int]
    TOKENS_MATCH_FIELD_NUMBER: _ClassVar[int]
    MODES_FIELD_NUMBER: _ClassVar[int]
    MACHINE_FIELD_NUMBER: _ClassVar[int]
    model: str
    machine_kind: str
    bandwidth_gbs: float
    active_bytes_per_token: int
    floor_ms_per_token: float
    floor_tok_per_sec: float
    tokens_match: bool
    modes: _containers.RepeatedCompositeFieldContainer[BenchmarkModeResult]
    machine: str
    def __init__(self, model: _Optional[str] = ..., machine_kind: _Optional[str] = ..., bandwidth_gbs: _Optional[float] = ..., active_bytes_per_token: _Optional[int] = ..., floor_ms_per_token: _Optional[float] = ..., floor_tok_per_sec: _Optional[float] = ..., tokens_match: _Optional[bool] = ..., modes: _Optional[_Iterable[_Union[BenchmarkModeResult, _Mapping]]] = ..., machine: _Optional[str] = ...) -> None: ...

class MeasuredHardwarePoint(_message.Message):
    __slots__ = ("label", "source", "machine", "machine_kind", "tok_per_sec", "ms_per_token", "percent_of_predicted", "percent_of_floor", "is_speculative", "device", "instance_key")
    LABEL_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    MACHINE_FIELD_NUMBER: _ClassVar[int]
    MACHINE_KIND_FIELD_NUMBER: _ClassVar[int]
    TOK_PER_SEC_FIELD_NUMBER: _ClassVar[int]
    MS_PER_TOKEN_FIELD_NUMBER: _ClassVar[int]
    PERCENT_OF_PREDICTED_FIELD_NUMBER: _ClassVar[int]
    PERCENT_OF_FLOOR_FIELD_NUMBER: _ClassVar[int]
    IS_SPECULATIVE_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    INSTANCE_KEY_FIELD_NUMBER: _ClassVar[int]
    label: str
    source: str
    machine: str
    machine_kind: str
    tok_per_sec: float
    ms_per_token: float
    percent_of_predicted: float
    percent_of_floor: float
    is_speculative: bool
    device: str
    instance_key: str
    def __init__(self, label: _Optional[str] = ..., source: _Optional[str] = ..., machine: _Optional[str] = ..., machine_kind: _Optional[str] = ..., tok_per_sec: _Optional[float] = ..., ms_per_token: _Optional[float] = ..., percent_of_predicted: _Optional[float] = ..., percent_of_floor: _Optional[float] = ..., is_speculative: _Optional[bool] = ..., device: _Optional[str] = ..., instance_key: _Optional[str] = ...) -> None: ...

class ModelDetail(_message.Message):
    __slots__ = ("model", "slug", "commit", "artifact", "dense_bytes", "expert_bytes", "active_decode_bytes", "estimates", "benchmarks", "measured", "instances", "active_hardware")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    SLUG_FIELD_NUMBER: _ClassVar[int]
    COMMIT_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    DENSE_BYTES_FIELD_NUMBER: _ClassVar[int]
    EXPERT_BYTES_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_DECODE_BYTES_FIELD_NUMBER: _ClassVar[int]
    ESTIMATES_FIELD_NUMBER: _ClassVar[int]
    BENCHMARKS_FIELD_NUMBER: _ClassVar[int]
    MEASURED_FIELD_NUMBER: _ClassVar[int]
    INSTANCES_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_HARDWARE_FIELD_NUMBER: _ClassVar[int]
    model: str
    slug: str
    commit: str
    artifact: str
    dense_bytes: int
    expert_bytes: int
    active_decode_bytes: int
    estimates: _containers.RepeatedCompositeFieldContainer[HardwareEstimate]
    benchmarks: _containers.RepeatedCompositeFieldContainer[BenchmarkSummary]
    measured: _containers.RepeatedCompositeFieldContainer[MeasuredHardwarePoint]
    instances: _containers.RepeatedCompositeFieldContainer[FleetInstance]
    active_hardware: _containers.RepeatedCompositeFieldContainer[ModelHardwareSummary]
    def __init__(self, model: _Optional[str] = ..., slug: _Optional[str] = ..., commit: _Optional[str] = ..., artifact: _Optional[str] = ..., dense_bytes: _Optional[int] = ..., expert_bytes: _Optional[int] = ..., active_decode_bytes: _Optional[int] = ..., estimates: _Optional[_Iterable[_Union[HardwareEstimate, _Mapping]]] = ..., benchmarks: _Optional[_Iterable[_Union[BenchmarkSummary, _Mapping]]] = ..., measured: _Optional[_Iterable[_Union[MeasuredHardwarePoint, _Mapping]]] = ..., instances: _Optional[_Iterable[_Union[FleetInstance, _Mapping]]] = ..., active_hardware: _Optional[_Iterable[_Union[ModelHardwareSummary, _Mapping]]] = ...) -> None: ...

class TimingPart(_message.Message):
    __slots__ = ("name", "ms_per_token")
    NAME_FIELD_NUMBER: _ClassVar[int]
    MS_PER_TOKEN_FIELD_NUMBER: _ClassVar[int]
    name: str
    ms_per_token: float
    def __init__(self, name: _Optional[str] = ..., ms_per_token: _Optional[float] = ...) -> None: ...

class ExplainNode(_message.Message):
    __slots__ = ("id", "label", "kind", "detail", "predicted_ms", "per_layer_ms", "percent_of_step", "active_bytes", "total_bytes", "op", "kernel_body", "device", "bottleneck", "site", "layer_index", "layer_start", "layer_end", "repeat_count", "variant", "segment_run", "package_key", "children", "member_layers", "actual_ms", "actual_per_layer_ms", "actual_percent_of_step", "actual_kernel_count", "attribution_method", "attribution_confidence", "actual_kernel_names", "actual_predicted_ratio", "actual_delta_ms")
    ID_FIELD_NUMBER: _ClassVar[int]
    LABEL_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    DETAIL_FIELD_NUMBER: _ClassVar[int]
    PREDICTED_MS_FIELD_NUMBER: _ClassVar[int]
    PER_LAYER_MS_FIELD_NUMBER: _ClassVar[int]
    PERCENT_OF_STEP_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_BYTES_FIELD_NUMBER: _ClassVar[int]
    TOTAL_BYTES_FIELD_NUMBER: _ClassVar[int]
    OP_FIELD_NUMBER: _ClassVar[int]
    KERNEL_BODY_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    BOTTLENECK_FIELD_NUMBER: _ClassVar[int]
    SITE_FIELD_NUMBER: _ClassVar[int]
    LAYER_INDEX_FIELD_NUMBER: _ClassVar[int]
    LAYER_START_FIELD_NUMBER: _ClassVar[int]
    LAYER_END_FIELD_NUMBER: _ClassVar[int]
    REPEAT_COUNT_FIELD_NUMBER: _ClassVar[int]
    VARIANT_FIELD_NUMBER: _ClassVar[int]
    SEGMENT_RUN_FIELD_NUMBER: _ClassVar[int]
    PACKAGE_KEY_FIELD_NUMBER: _ClassVar[int]
    CHILDREN_FIELD_NUMBER: _ClassVar[int]
    MEMBER_LAYERS_FIELD_NUMBER: _ClassVar[int]
    ACTUAL_MS_FIELD_NUMBER: _ClassVar[int]
    ACTUAL_PER_LAYER_MS_FIELD_NUMBER: _ClassVar[int]
    ACTUAL_PERCENT_OF_STEP_FIELD_NUMBER: _ClassVar[int]
    ACTUAL_KERNEL_COUNT_FIELD_NUMBER: _ClassVar[int]
    ATTRIBUTION_METHOD_FIELD_NUMBER: _ClassVar[int]
    ATTRIBUTION_CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    ACTUAL_KERNEL_NAMES_FIELD_NUMBER: _ClassVar[int]
    ACTUAL_PREDICTED_RATIO_FIELD_NUMBER: _ClassVar[int]
    ACTUAL_DELTA_MS_FIELD_NUMBER: _ClassVar[int]
    id: str
    label: str
    kind: ExplainNodeKind
    detail: str
    predicted_ms: float
    per_layer_ms: float
    percent_of_step: float
    active_bytes: int
    total_bytes: int
    op: str
    kernel_body: str
    device: str
    bottleneck: ExplainBottleneck
    site: str
    layer_index: int
    layer_start: int
    layer_end: int
    repeat_count: int
    variant: str
    segment_run: _plan_pb2.SegmentRun
    package_key: str
    children: _containers.RepeatedCompositeFieldContainer[ExplainNode]
    member_layers: _containers.RepeatedCompositeFieldContainer[ExplainNode]
    actual_ms: float
    actual_per_layer_ms: float
    actual_percent_of_step: float
    actual_kernel_count: int
    attribution_method: ExplainAttributionMethod
    attribution_confidence: float
    actual_kernel_names: _containers.RepeatedScalarFieldContainer[str]
    actual_predicted_ratio: float
    actual_delta_ms: float
    def __init__(self, id: _Optional[str] = ..., label: _Optional[str] = ..., kind: _Optional[_Union[ExplainNodeKind, str]] = ..., detail: _Optional[str] = ..., predicted_ms: _Optional[float] = ..., per_layer_ms: _Optional[float] = ..., percent_of_step: _Optional[float] = ..., active_bytes: _Optional[int] = ..., total_bytes: _Optional[int] = ..., op: _Optional[str] = ..., kernel_body: _Optional[str] = ..., device: _Optional[str] = ..., bottleneck: _Optional[_Union[ExplainBottleneck, str]] = ..., site: _Optional[str] = ..., layer_index: _Optional[int] = ..., layer_start: _Optional[int] = ..., layer_end: _Optional[int] = ..., repeat_count: _Optional[int] = ..., variant: _Optional[str] = ..., segment_run: _Optional[_Union[_plan_pb2.SegmentRun, str]] = ..., package_key: _Optional[str] = ..., children: _Optional[_Iterable[_Union[ExplainNode, _Mapping]]] = ..., member_layers: _Optional[_Iterable[_Union[ExplainNode, _Mapping]]] = ..., actual_ms: _Optional[float] = ..., actual_per_layer_ms: _Optional[float] = ..., actual_percent_of_step: _Optional[float] = ..., actual_kernel_count: _Optional[int] = ..., attribution_method: _Optional[_Union[ExplainAttributionMethod, str]] = ..., attribution_confidence: _Optional[float] = ..., actual_kernel_names: _Optional[_Iterable[str]] = ..., actual_predicted_ratio: _Optional[float] = ..., actual_delta_ms: _Optional[float] = ...) -> None: ...

class ExplainTree(_message.Message):
    __slots__ = ("derivation", "total_predicted_ms", "total_active_bytes", "total_weight_bytes", "layer_count", "collapsed_group_count", "root", "has_actuals", "total_actual_ms", "total_kernel_ms", "unattributed_ms", "total_kernel_count", "profiled_steps", "profile_backend", "profile_device", "actual_predicted_ratio")
    DERIVATION_FIELD_NUMBER: _ClassVar[int]
    TOTAL_PREDICTED_MS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_ACTIVE_BYTES_FIELD_NUMBER: _ClassVar[int]
    TOTAL_WEIGHT_BYTES_FIELD_NUMBER: _ClassVar[int]
    LAYER_COUNT_FIELD_NUMBER: _ClassVar[int]
    COLLAPSED_GROUP_COUNT_FIELD_NUMBER: _ClassVar[int]
    ROOT_FIELD_NUMBER: _ClassVar[int]
    HAS_ACTUALS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_ACTUAL_MS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_KERNEL_MS_FIELD_NUMBER: _ClassVar[int]
    UNATTRIBUTED_MS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_KERNEL_COUNT_FIELD_NUMBER: _ClassVar[int]
    PROFILED_STEPS_FIELD_NUMBER: _ClassVar[int]
    PROFILE_BACKEND_FIELD_NUMBER: _ClassVar[int]
    PROFILE_DEVICE_FIELD_NUMBER: _ClassVar[int]
    ACTUAL_PREDICTED_RATIO_FIELD_NUMBER: _ClassVar[int]
    derivation: ExplainDerivation
    total_predicted_ms: float
    total_active_bytes: int
    total_weight_bytes: int
    layer_count: int
    collapsed_group_count: int
    root: ExplainNode
    has_actuals: bool
    total_actual_ms: float
    total_kernel_ms: float
    unattributed_ms: float
    total_kernel_count: int
    profiled_steps: int
    profile_backend: str
    profile_device: str
    actual_predicted_ratio: float
    def __init__(self, derivation: _Optional[_Union[ExplainDerivation, str]] = ..., total_predicted_ms: _Optional[float] = ..., total_active_bytes: _Optional[int] = ..., total_weight_bytes: _Optional[int] = ..., layer_count: _Optional[int] = ..., collapsed_group_count: _Optional[int] = ..., root: _Optional[_Union[ExplainNode, _Mapping]] = ..., has_actuals: _Optional[bool] = ..., total_actual_ms: _Optional[float] = ..., total_kernel_ms: _Optional[float] = ..., unattributed_ms: _Optional[float] = ..., total_kernel_count: _Optional[int] = ..., profiled_steps: _Optional[int] = ..., profile_backend: _Optional[str] = ..., profile_device: _Optional[str] = ..., actual_predicted_ratio: _Optional[float] = ...) -> None: ...

class ModelHardwarePlan(_message.Message):
    __slots__ = ("model", "slug", "machine", "machine_kind", "artifact", "source", "instance_key", "plan_hash", "estimate", "placement_reasons", "timing_parts", "paged_layers", "measured", "tree", "dense_bytes", "expert_bytes", "active_decode_bytes", "explain_tree")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    SLUG_FIELD_NUMBER: _ClassVar[int]
    MACHINE_FIELD_NUMBER: _ClassVar[int]
    MACHINE_KIND_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    INSTANCE_KEY_FIELD_NUMBER: _ClassVar[int]
    PLAN_HASH_FIELD_NUMBER: _ClassVar[int]
    ESTIMATE_FIELD_NUMBER: _ClassVar[int]
    PLACEMENT_REASONS_FIELD_NUMBER: _ClassVar[int]
    TIMING_PARTS_FIELD_NUMBER: _ClassVar[int]
    PAGED_LAYERS_FIELD_NUMBER: _ClassVar[int]
    MEASURED_FIELD_NUMBER: _ClassVar[int]
    TREE_FIELD_NUMBER: _ClassVar[int]
    DENSE_BYTES_FIELD_NUMBER: _ClassVar[int]
    EXPERT_BYTES_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_DECODE_BYTES_FIELD_NUMBER: _ClassVar[int]
    EXPLAIN_TREE_FIELD_NUMBER: _ClassVar[int]
    model: str
    slug: str
    machine: str
    machine_kind: str
    artifact: str
    source: HardwarePlanSource
    instance_key: str
    plan_hash: str
    estimate: HardwareEstimate
    placement_reasons: _containers.RepeatedScalarFieldContainer[str]
    timing_parts: _containers.RepeatedCompositeFieldContainer[TimingPart]
    paged_layers: _containers.RepeatedScalarFieldContainer[int]
    measured: _containers.RepeatedCompositeFieldContainer[MeasuredHardwarePoint]
    tree: _plan_pb2.ModelTree
    dense_bytes: int
    expert_bytes: int
    active_decode_bytes: int
    explain_tree: ExplainTree
    def __init__(self, model: _Optional[str] = ..., slug: _Optional[str] = ..., machine: _Optional[str] = ..., machine_kind: _Optional[str] = ..., artifact: _Optional[str] = ..., source: _Optional[_Union[HardwarePlanSource, str]] = ..., instance_key: _Optional[str] = ..., plan_hash: _Optional[str] = ..., estimate: _Optional[_Union[HardwareEstimate, _Mapping]] = ..., placement_reasons: _Optional[_Iterable[str]] = ..., timing_parts: _Optional[_Iterable[_Union[TimingPart, _Mapping]]] = ..., paged_layers: _Optional[_Iterable[int]] = ..., measured: _Optional[_Iterable[_Union[MeasuredHardwarePoint, _Mapping]]] = ..., tree: _Optional[_Union[_plan_pb2.ModelTree, _Mapping]] = ..., dense_bytes: _Optional[int] = ..., expert_bytes: _Optional[int] = ..., active_decode_bytes: _Optional[int] = ..., explain_tree: _Optional[_Union[ExplainTree, _Mapping]] = ...) -> None: ...

class StaticSnapshotMetadata(_message.Message):
    __slots__ = ("commit", "captured_at_rfc3339", "source", "hardware", "benchmarks")
    COMMIT_FIELD_NUMBER: _ClassVar[int]
    CAPTURED_AT_RFC3339_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    HARDWARE_FIELD_NUMBER: _ClassVar[int]
    BENCHMARKS_FIELD_NUMBER: _ClassVar[int]
    commit: str
    captured_at_rfc3339: str
    source: str
    hardware: str
    benchmarks: _containers.RepeatedCompositeFieldContainer[BenchmarkSummary]
    def __init__(self, commit: _Optional[str] = ..., captured_at_rfc3339: _Optional[str] = ..., source: _Optional[str] = ..., hardware: _Optional[str] = ..., benchmarks: _Optional[_Iterable[_Union[BenchmarkSummary, _Mapping]]] = ...) -> None: ...
