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

from google.protobuf import descriptor_pb2 as _descriptor_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class SiteKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SITE_KIND_UNSPECIFIED: _ClassVar[SiteKind]
    SITE_KIND_DENSE_GEMV: _ClassVar[SiteKind]
    SITE_KIND_EXPERT_OP: _ClassVar[SiteKind]
    SITE_KIND_SUM_SITE: _ClassVar[SiteKind]
    SITE_KIND_ATTENTION: _ClassVar[SiteKind]
    SITE_KIND_DRAFTER: _ClassVar[SiteKind]

class PlanGoal(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    PLAN_GOAL_PASS_THROUGH: _ClassVar[PlanGoal]
    PLAN_GOAL_SPEED: _ClassVar[PlanGoal]

class SpeculationPolicy(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SPECULATION_POLICY_UNSPECIFIED: _ClassVar[SpeculationPolicy]
    SPECULATION_POLICY_FIXED: _ClassVar[SpeculationPolicy]

class ShardingStrategy(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SHARDING_STRATEGY_UNSPECIFIED: _ClassVar[ShardingStrategy]
    SHARDING_STRATEGY_TENSOR_PARALLEL: _ClassVar[ShardingStrategy]

class SegmentRun(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SEGMENT_RUN_UNSPECIFIED: _ClassVar[SegmentRun]
    SEGMENT_RUN_PLAIN_TORCH: _ClassVar[SegmentRun]
    SEGMENT_RUN_JIT: _ClassVar[SegmentRun]
    SEGMENT_RUN_PACKAGE: _ClassVar[SegmentRun]
    SEGMENT_RUN_CAPTURED: _ClassVar[SegmentRun]
    SEGMENT_RUN_XLA: _ClassVar[SegmentRun]

class ValueKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    VALUE_KIND_UNSPECIFIED: _ClassVar[ValueKind]
    VALUE_KIND_STEP_INPUT: _ClassVar[ValueKind]
    VALUE_KIND_RESIDENT: _ClassVar[ValueKind]
    VALUE_KIND_INTERMEDIATE: _ClassVar[ValueKind]
    VALUE_KIND_STEP_OUTPUT: _ClassVar[ValueKind]
SITE_KIND_UNSPECIFIED: SiteKind
SITE_KIND_DENSE_GEMV: SiteKind
SITE_KIND_EXPERT_OP: SiteKind
SITE_KIND_SUM_SITE: SiteKind
SITE_KIND_ATTENTION: SiteKind
SITE_KIND_DRAFTER: SiteKind
PLAN_GOAL_PASS_THROUGH: PlanGoal
PLAN_GOAL_SPEED: PlanGoal
SPECULATION_POLICY_UNSPECIFIED: SpeculationPolicy
SPECULATION_POLICY_FIXED: SpeculationPolicy
SHARDING_STRATEGY_UNSPECIFIED: ShardingStrategy
SHARDING_STRATEGY_TENSOR_PARALLEL: ShardingStrategy
SEGMENT_RUN_UNSPECIFIED: SegmentRun
SEGMENT_RUN_PLAIN_TORCH: SegmentRun
SEGMENT_RUN_JIT: SegmentRun
SEGMENT_RUN_PACKAGE: SegmentRun
SEGMENT_RUN_CAPTURED: SegmentRun
SEGMENT_RUN_XLA: SegmentRun
VALUE_KIND_UNSPECIFIED: ValueKind
VALUE_KIND_STEP_INPUT: ValueKind
VALUE_KIND_RESIDENT: ValueKind
VALUE_KIND_INTERMEDIATE: ValueKind
VALUE_KIND_STEP_OUTPUT: ValueKind
COMPILED_IN_FIELD_NUMBER: int
compiled_in: _descriptor.FieldDescriptor

class KernelTable(_message.Message):
    __slots__ = ("gpu", "knobs", "sites", "knobs_by_rows")
    GPU_FIELD_NUMBER: _ClassVar[int]
    KNOBS_FIELD_NUMBER: _ClassVar[int]
    SITES_FIELD_NUMBER: _ClassVar[int]
    KNOBS_BY_ROWS_FIELD_NUMBER: _ClassVar[int]
    gpu: str
    knobs: Knobs
    sites: _containers.RepeatedCompositeFieldContainer[SiteEntry]
    knobs_by_rows: _containers.RepeatedCompositeFieldContainer[KnobsByRows]
    def __init__(self, gpu: _Optional[str] = ..., knobs: _Optional[_Union[Knobs, _Mapping[_Any, _Any]]] = ..., sites: _Optional[_Iterable[_Union[SiteEntry, _Mapping[_Any, _Any]]]] = ..., knobs_by_rows: _Optional[_Iterable[_Union[KnobsByRows, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class KnobsByRows(_message.Message):
    __slots__ = ("rows_max", "knobs")
    ROWS_MAX_FIELD_NUMBER: _ClassVar[int]
    KNOBS_FIELD_NUMBER: _ClassVar[int]
    rows_max: int
    knobs: Knobs
    def __init__(self, rows_max: _Optional[int] = ..., knobs: _Optional[_Union[Knobs, _Mapping[_Any, _Any]]] = ...) -> None: ...

class SiteEntry(_message.Message):
    __slots__ = ("op", "site", "shapes", "impl")
    OP_FIELD_NUMBER: _ClassVar[int]
    SITE_FIELD_NUMBER: _ClassVar[int]
    SHAPES_FIELD_NUMBER: _ClassVar[int]
    IMPL_FIELD_NUMBER: _ClassVar[int]
    op: str
    site: str
    shapes: str
    impl: str
    def __init__(self, op: _Optional[str] = ..., site: _Optional[str] = ..., shapes: _Optional[str] = ..., impl: _Optional[str] = ...) -> None: ...

class Knobs(_message.Message):
    __slots__ = ("GEMV_ROWS_MAX", "FP4_DIRECT_MAX", "FFN_FRONT_EB", "FFN_FRONT_BD", "FRONT_SPLIT_BD", "FRONT_SPLIT_EB", "FRONT_SPLIT_RB", "FP4_KSPLIT", "FP4_NATIVE", "FP4_DIRECT", "MXFP8_RECODE", "FP4_GU_BN", "FP4_GU_BK", "FP4_GU_WARPS", "FP4_GU_STAGES", "FP4_DN_BN", "FP4_DN_BK", "FP4_DN_WARPS", "FP4_DN_STAGES", "FOLD_POST", "FOLD_POST_RB", "FP4_ONE_LAUNCH", "FP4_ONE_PER_SM", "FP4_ONE_WARPS", "FP4_ONE_STAGES", "FP4_PDL", "PDL_ALL", "FP4_DIRECT_COMPACT", "FP4_DIRECT_GROUP", "FP4_DIRECT_FIRST", "SHARED_FFN_GEMM_MIN_ROWS", "FP4_GU_KS", "FP4_DN_KS", "FP4_GEMM_MIN_PAIRS", "FP4_GG_BM", "FP4_GG_BN", "FP4_GG_BK", "FP4_GG_WARPS", "FP4_GG_STAGES", "FP4_GD_BM", "FP4_GD_BN", "FP4_GD_BK", "FP4_GD_WARPS", "FP4_GD_STAGES", "FP4_FUSE_EPI", "ALLREDUCE_SCATTER", "ALLREDUCE_SCATTER_MIN_ROWS", "ALLREDUCE_PUSH_BF16", "ALLREDUCE_PULL", "DRAFT_ALLREDUCE_PULL", "ALLREDUCE_BLOCK", "TP_PARTIALS_BF16", "GEMV_PUSH_BN")
    GEMV_ROWS_MAX_FIELD_NUMBER: _ClassVar[int]
    FP4_DIRECT_MAX_FIELD_NUMBER: _ClassVar[int]
    FFN_FRONT_EB_FIELD_NUMBER: _ClassVar[int]
    FFN_FRONT_BD_FIELD_NUMBER: _ClassVar[int]
    FRONT_SPLIT_BD_FIELD_NUMBER: _ClassVar[int]
    FRONT_SPLIT_EB_FIELD_NUMBER: _ClassVar[int]
    FRONT_SPLIT_RB_FIELD_NUMBER: _ClassVar[int]
    FP4_KSPLIT_FIELD_NUMBER: _ClassVar[int]
    FP4_NATIVE_FIELD_NUMBER: _ClassVar[int]
    FP4_DIRECT_FIELD_NUMBER: _ClassVar[int]
    MXFP8_RECODE_FIELD_NUMBER: _ClassVar[int]
    FP4_GU_BN_FIELD_NUMBER: _ClassVar[int]
    FP4_GU_BK_FIELD_NUMBER: _ClassVar[int]
    FP4_GU_WARPS_FIELD_NUMBER: _ClassVar[int]
    FP4_GU_STAGES_FIELD_NUMBER: _ClassVar[int]
    FP4_DN_BN_FIELD_NUMBER: _ClassVar[int]
    FP4_DN_BK_FIELD_NUMBER: _ClassVar[int]
    FP4_DN_WARPS_FIELD_NUMBER: _ClassVar[int]
    FP4_DN_STAGES_FIELD_NUMBER: _ClassVar[int]
    FOLD_POST_FIELD_NUMBER: _ClassVar[int]
    FOLD_POST_RB_FIELD_NUMBER: _ClassVar[int]
    FP4_ONE_LAUNCH_FIELD_NUMBER: _ClassVar[int]
    FP4_ONE_PER_SM_FIELD_NUMBER: _ClassVar[int]
    FP4_ONE_WARPS_FIELD_NUMBER: _ClassVar[int]
    FP4_ONE_STAGES_FIELD_NUMBER: _ClassVar[int]
    FP4_PDL_FIELD_NUMBER: _ClassVar[int]
    PDL_ALL_FIELD_NUMBER: _ClassVar[int]
    FP4_DIRECT_COMPACT_FIELD_NUMBER: _ClassVar[int]
    FP4_DIRECT_GROUP_FIELD_NUMBER: _ClassVar[int]
    FP4_DIRECT_FIRST_FIELD_NUMBER: _ClassVar[int]
    SHARED_FFN_GEMM_MIN_ROWS_FIELD_NUMBER: _ClassVar[int]
    FP4_GU_KS_FIELD_NUMBER: _ClassVar[int]
    FP4_DN_KS_FIELD_NUMBER: _ClassVar[int]
    FP4_GEMM_MIN_PAIRS_FIELD_NUMBER: _ClassVar[int]
    FP4_GG_BM_FIELD_NUMBER: _ClassVar[int]
    FP4_GG_BN_FIELD_NUMBER: _ClassVar[int]
    FP4_GG_BK_FIELD_NUMBER: _ClassVar[int]
    FP4_GG_WARPS_FIELD_NUMBER: _ClassVar[int]
    FP4_GG_STAGES_FIELD_NUMBER: _ClassVar[int]
    FP4_GD_BM_FIELD_NUMBER: _ClassVar[int]
    FP4_GD_BN_FIELD_NUMBER: _ClassVar[int]
    FP4_GD_BK_FIELD_NUMBER: _ClassVar[int]
    FP4_GD_WARPS_FIELD_NUMBER: _ClassVar[int]
    FP4_GD_STAGES_FIELD_NUMBER: _ClassVar[int]
    FP4_FUSE_EPI_FIELD_NUMBER: _ClassVar[int]
    ALLREDUCE_SCATTER_FIELD_NUMBER: _ClassVar[int]
    ALLREDUCE_SCATTER_MIN_ROWS_FIELD_NUMBER: _ClassVar[int]
    ALLREDUCE_PUSH_BF16_FIELD_NUMBER: _ClassVar[int]
    ALLREDUCE_PULL_FIELD_NUMBER: _ClassVar[int]
    DRAFT_ALLREDUCE_PULL_FIELD_NUMBER: _ClassVar[int]
    ALLREDUCE_BLOCK_FIELD_NUMBER: _ClassVar[int]
    TP_PARTIALS_BF16_FIELD_NUMBER: _ClassVar[int]
    GEMV_PUSH_BN_FIELD_NUMBER: _ClassVar[int]
    GEMV_ROWS_MAX: int
    FP4_DIRECT_MAX: int
    FFN_FRONT_EB: int
    FFN_FRONT_BD: int
    FRONT_SPLIT_BD: int
    FRONT_SPLIT_EB: int
    FRONT_SPLIT_RB: int
    FP4_KSPLIT: int
    FP4_NATIVE: bool
    FP4_DIRECT: bool
    MXFP8_RECODE: bool
    FP4_GU_BN: int
    FP4_GU_BK: int
    FP4_GU_WARPS: int
    FP4_GU_STAGES: int
    FP4_DN_BN: int
    FP4_DN_BK: int
    FP4_DN_WARPS: int
    FP4_DN_STAGES: int
    FOLD_POST: bool
    FOLD_POST_RB: int
    FP4_ONE_LAUNCH: bool
    FP4_ONE_PER_SM: int
    FP4_ONE_WARPS: int
    FP4_ONE_STAGES: int
    FP4_PDL: int
    PDL_ALL: bool
    FP4_DIRECT_COMPACT: bool
    FP4_DIRECT_GROUP: bool
    FP4_DIRECT_FIRST: bool
    SHARED_FFN_GEMM_MIN_ROWS: int
    FP4_GU_KS: int
    FP4_DN_KS: int
    FP4_GEMM_MIN_PAIRS: int
    FP4_GG_BM: int
    FP4_GG_BN: int
    FP4_GG_BK: int
    FP4_GG_WARPS: int
    FP4_GG_STAGES: int
    FP4_GD_BM: int
    FP4_GD_BN: int
    FP4_GD_BK: int
    FP4_GD_WARPS: int
    FP4_GD_STAGES: int
    FP4_FUSE_EPI: int
    ALLREDUCE_SCATTER: bool
    ALLREDUCE_SCATTER_MIN_ROWS: int
    ALLREDUCE_PUSH_BF16: bool
    ALLREDUCE_PULL: bool
    DRAFT_ALLREDUCE_PULL: bool
    ALLREDUCE_BLOCK: int
    TP_PARTIALS_BF16: bool
    GEMV_PUSH_BN: int
    def __init__(self, GEMV_ROWS_MAX: _Optional[int] = ..., FP4_DIRECT_MAX: _Optional[int] = ..., FFN_FRONT_EB: _Optional[int] = ..., FFN_FRONT_BD: _Optional[int] = ..., FRONT_SPLIT_BD: _Optional[int] = ..., FRONT_SPLIT_EB: _Optional[int] = ..., FRONT_SPLIT_RB: _Optional[int] = ..., FP4_KSPLIT: _Optional[int] = ..., FP4_NATIVE: _Optional[bool] = ..., FP4_DIRECT: _Optional[bool] = ..., MXFP8_RECODE: _Optional[bool] = ..., FP4_GU_BN: _Optional[int] = ..., FP4_GU_BK: _Optional[int] = ..., FP4_GU_WARPS: _Optional[int] = ..., FP4_GU_STAGES: _Optional[int] = ..., FP4_DN_BN: _Optional[int] = ..., FP4_DN_BK: _Optional[int] = ..., FP4_DN_WARPS: _Optional[int] = ..., FP4_DN_STAGES: _Optional[int] = ..., FOLD_POST: _Optional[bool] = ..., FOLD_POST_RB: _Optional[int] = ..., FP4_ONE_LAUNCH: _Optional[bool] = ..., FP4_ONE_PER_SM: _Optional[int] = ..., FP4_ONE_WARPS: _Optional[int] = ..., FP4_ONE_STAGES: _Optional[int] = ..., FP4_PDL: _Optional[int] = ..., PDL_ALL: _Optional[bool] = ..., FP4_DIRECT_COMPACT: _Optional[bool] = ..., FP4_DIRECT_GROUP: _Optional[bool] = ..., FP4_DIRECT_FIRST: _Optional[bool] = ..., SHARED_FFN_GEMM_MIN_ROWS: _Optional[int] = ..., FP4_GU_KS: _Optional[int] = ..., FP4_DN_KS: _Optional[int] = ..., FP4_GEMM_MIN_PAIRS: _Optional[int] = ..., FP4_GG_BM: _Optional[int] = ..., FP4_GG_BN: _Optional[int] = ..., FP4_GG_BK: _Optional[int] = ..., FP4_GG_WARPS: _Optional[int] = ..., FP4_GG_STAGES: _Optional[int] = ..., FP4_GD_BM: _Optional[int] = ..., FP4_GD_BN: _Optional[int] = ..., FP4_GD_BK: _Optional[int] = ..., FP4_GD_WARPS: _Optional[int] = ..., FP4_GD_STAGES: _Optional[int] = ..., FP4_FUSE_EPI: _Optional[int] = ..., ALLREDUCE_SCATTER: _Optional[bool] = ..., ALLREDUCE_SCATTER_MIN_ROWS: _Optional[int] = ..., ALLREDUCE_PUSH_BF16: _Optional[bool] = ..., ALLREDUCE_PULL: _Optional[bool] = ..., DRAFT_ALLREDUCE_PULL: _Optional[bool] = ..., ALLREDUCE_BLOCK: _Optional[int] = ..., TP_PARTIALS_BF16: _Optional[bool] = ..., GEMV_PUSH_BN: _Optional[int] = ...) -> None: ...

class SiteExecutionStats(_message.Message):
    __slots__ = ("measured_us",)
    MEASURED_US_FIELD_NUMBER: _ClassVar[int]
    measured_us: float
    def __init__(self, measured_us: _Optional[float] = ...) -> None: ...

class ExecutedBody(_message.Message):
    __slots__ = ("body", "row_counts")
    BODY_FIELD_NUMBER: _ClassVar[int]
    ROW_COUNTS_FIELD_NUMBER: _ClassVar[int]
    body: str
    row_counts: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, body: _Optional[str] = ..., row_counts: _Optional[_Iterable[int]] = ...) -> None: ...

class PlanSite(_message.Message):
    __slots__ = ("id", "kind", "shape", "row_counts", "strategy", "stats", "body", "executed_bodies", "measured", "body_reason")
    ID_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    ROW_COUNTS_FIELD_NUMBER: _ClassVar[int]
    STRATEGY_FIELD_NUMBER: _ClassVar[int]
    STATS_FIELD_NUMBER: _ClassVar[int]
    BODY_FIELD_NUMBER: _ClassVar[int]
    EXECUTED_BODIES_FIELD_NUMBER: _ClassVar[int]
    MEASURED_FIELD_NUMBER: _ClassVar[int]
    BODY_REASON_FIELD_NUMBER: _ClassVar[int]
    id: str
    kind: SiteKind
    shape: _containers.RepeatedScalarFieldContainer[int]
    row_counts: _containers.RepeatedScalarFieldContainer[int]
    strategy: str
    stats: SiteExecutionStats
    body: str
    executed_bodies: _containers.RepeatedCompositeFieldContainer[ExecutedBody]
    measured: bool
    body_reason: str
    def __init__(self, id: _Optional[str] = ..., kind: _Optional[_Union[SiteKind, str]] = ..., shape: _Optional[_Iterable[int]] = ..., row_counts: _Optional[_Iterable[int]] = ..., strategy: _Optional[str] = ..., stats: _Optional[_Union[SiteExecutionStats, _Mapping[_Any, _Any]]] = ..., body: _Optional[str] = ..., executed_bodies: _Optional[_Iterable[_Union[ExecutedBody, _Mapping[_Any, _Any]]]] = ..., measured: _Optional[bool] = ..., body_reason: _Optional[str] = ...) -> None: ...

class SpeculationPlan(_message.Message):
    __slots__ = ("policy", "depth", "verify_program", "draft_program")
    POLICY_FIELD_NUMBER: _ClassVar[int]
    DEPTH_FIELD_NUMBER: _ClassVar[int]
    VERIFY_PROGRAM_FIELD_NUMBER: _ClassVar[int]
    DRAFT_PROGRAM_FIELD_NUMBER: _ClassVar[int]
    policy: SpeculationPolicy
    depth: int
    verify_program: str
    draft_program: str
    def __init__(self, policy: _Optional[_Union[SpeculationPolicy, str]] = ..., depth: _Optional[int] = ..., verify_program: _Optional[str] = ..., draft_program: _Optional[str] = ...) -> None: ...

class TensorShardingRule(_message.Message):
    __slots__ = ("pattern", "partition_spec")
    PATTERN_FIELD_NUMBER: _ClassVar[int]
    PARTITION_SPEC_FIELD_NUMBER: _ClassVar[int]
    pattern: str
    partition_spec: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, pattern: _Optional[str] = ..., partition_spec: _Optional[_Iterable[str]] = ...) -> None: ...

class ShardingPlan(_message.Message):
    __slots__ = ("strategy", "chip_count", "topology", "mesh_shape", "mesh_axes", "tensor_parallel_degree", "tensor_rules")
    STRATEGY_FIELD_NUMBER: _ClassVar[int]
    CHIP_COUNT_FIELD_NUMBER: _ClassVar[int]
    TOPOLOGY_FIELD_NUMBER: _ClassVar[int]
    MESH_SHAPE_FIELD_NUMBER: _ClassVar[int]
    MESH_AXES_FIELD_NUMBER: _ClassVar[int]
    TENSOR_PARALLEL_DEGREE_FIELD_NUMBER: _ClassVar[int]
    TENSOR_RULES_FIELD_NUMBER: _ClassVar[int]
    strategy: ShardingStrategy
    chip_count: int
    topology: str
    mesh_shape: _containers.RepeatedScalarFieldContainer[int]
    mesh_axes: _containers.RepeatedScalarFieldContainer[str]
    tensor_parallel_degree: int
    tensor_rules: _containers.RepeatedCompositeFieldContainer[TensorShardingRule]
    def __init__(self, strategy: _Optional[_Union[ShardingStrategy, str]] = ..., chip_count: _Optional[int] = ..., topology: _Optional[str] = ..., mesh_shape: _Optional[_Iterable[int]] = ..., mesh_axes: _Optional[_Iterable[str]] = ..., tensor_parallel_degree: _Optional[int] = ..., tensor_rules: _Optional[_Iterable[_Union[TensorShardingRule, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class KVPagePoolPlan(_message.Message):
    __slots__ = ("num_pages", "page_size", "max_concurrency")
    NUM_PAGES_FIELD_NUMBER: _ClassVar[int]
    PAGE_SIZE_FIELD_NUMBER: _ClassVar[int]
    MAX_CONCURRENCY_FIELD_NUMBER: _ClassVar[int]
    num_pages: int
    page_size: int
    max_concurrency: int
    def __init__(self, num_pages: _Optional[int] = ..., page_size: _Optional[int] = ..., max_concurrency: _Optional[int] = ...) -> None: ...

class Program(_message.Message):
    __slots__ = ("name", "graph", "model", "artifact", "artifact_md5", "sites", "knobs", "segments")
    NAME_FIELD_NUMBER: _ClassVar[int]
    GRAPH_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_MD5_FIELD_NUMBER: _ClassVar[int]
    SITES_FIELD_NUMBER: _ClassVar[int]
    KNOBS_FIELD_NUMBER: _ClassVar[int]
    SEGMENTS_FIELD_NUMBER: _ClassVar[int]
    name: str
    graph: str
    model: str
    artifact: str
    artifact_md5: str
    sites: _containers.RepeatedCompositeFieldContainer[PlanSite]
    knobs: Knobs
    segments: _containers.RepeatedCompositeFieldContainer[Segment]
    def __init__(self, name: _Optional[str] = ..., graph: _Optional[str] = ..., model: _Optional[str] = ..., artifact: _Optional[str] = ..., artifact_md5: _Optional[str] = ..., sites: _Optional[_Iterable[_Union[PlanSite, _Mapping[_Any, _Any]]]] = ..., knobs: _Optional[_Union[Knobs, _Mapping[_Any, _Any]]] = ..., segments: _Optional[_Iterable[_Union[Segment, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class PlanFile(_message.Message):
    __slots__ = ("artifact_md5", "tree_commit", "stats", "goal", "plan_hash", "speculation", "programs", "sharding", "kv_page_pool")
    ARTIFACT_MD5_FIELD_NUMBER: _ClassVar[int]
    TREE_COMMIT_FIELD_NUMBER: _ClassVar[int]
    STATS_FIELD_NUMBER: _ClassVar[int]
    GOAL_FIELD_NUMBER: _ClassVar[int]
    PLAN_HASH_FIELD_NUMBER: _ClassVar[int]
    SPECULATION_FIELD_NUMBER: _ClassVar[int]
    PROGRAMS_FIELD_NUMBER: _ClassVar[int]
    SHARDING_FIELD_NUMBER: _ClassVar[int]
    KV_PAGE_POOL_FIELD_NUMBER: _ClassVar[int]
    artifact_md5: str
    tree_commit: str
    stats: PlanExecutionStats
    goal: PlanGoal
    plan_hash: str
    speculation: SpeculationPlan
    programs: _containers.RepeatedCompositeFieldContainer[Program]
    sharding: ShardingPlan
    kv_page_pool: KVPagePoolPlan
    def __init__(self, artifact_md5: _Optional[str] = ..., tree_commit: _Optional[str] = ..., stats: _Optional[_Union[PlanExecutionStats, _Mapping[_Any, _Any]]] = ..., goal: _Optional[_Union[PlanGoal, str]] = ..., plan_hash: _Optional[str] = ..., speculation: _Optional[_Union[SpeculationPlan, _Mapping[_Any, _Any]]] = ..., programs: _Optional[_Iterable[_Union[Program, _Mapping[_Any, _Any]]]] = ..., sharding: _Optional[_Union[ShardingPlan, _Mapping[_Any, _Any]]] = ..., kv_page_pool: _Optional[_Union[KVPagePoolPlan, _Mapping[_Any, _Any]]] = ...) -> None: ...

class PlanExecutionStats(_message.Message):
    __slots__ = ("plan_hash", "knobs", "median_step_ms", "tokens_a_stream_a_step", "accepted_drafts_a_step", "checks", "per_card_peak_memory", "per_class_device_times", "decode_steps", "drafted_by_position", "accepted_by_position", "median_draft_ms", "median_verify_ms")
    class ChecksEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: bool
        def __init__(self, key: _Optional[str] = ..., value: _Optional[bool] = ...) -> None: ...
    class PerClassDeviceTimesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    PLAN_HASH_FIELD_NUMBER: _ClassVar[int]
    KNOBS_FIELD_NUMBER: _ClassVar[int]
    MEDIAN_STEP_MS_FIELD_NUMBER: _ClassVar[int]
    TOKENS_A_STREAM_A_STEP_FIELD_NUMBER: _ClassVar[int]
    ACCEPTED_DRAFTS_A_STEP_FIELD_NUMBER: _ClassVar[int]
    CHECKS_FIELD_NUMBER: _ClassVar[int]
    PER_CARD_PEAK_MEMORY_FIELD_NUMBER: _ClassVar[int]
    PER_CLASS_DEVICE_TIMES_FIELD_NUMBER: _ClassVar[int]
    DECODE_STEPS_FIELD_NUMBER: _ClassVar[int]
    DRAFTED_BY_POSITION_FIELD_NUMBER: _ClassVar[int]
    ACCEPTED_BY_POSITION_FIELD_NUMBER: _ClassVar[int]
    MEDIAN_DRAFT_MS_FIELD_NUMBER: _ClassVar[int]
    MEDIAN_VERIFY_MS_FIELD_NUMBER: _ClassVar[int]
    plan_hash: str
    knobs: Knobs
    median_step_ms: float
    tokens_a_stream_a_step: float
    accepted_drafts_a_step: float
    checks: _containers.ScalarMap[str, bool]
    per_card_peak_memory: _containers.RepeatedScalarFieldContainer[int]
    per_class_device_times: _containers.ScalarMap[str, float]
    decode_steps: int
    drafted_by_position: _containers.RepeatedScalarFieldContainer[int]
    accepted_by_position: _containers.RepeatedScalarFieldContainer[int]
    median_draft_ms: float
    median_verify_ms: float
    def __init__(self, plan_hash: _Optional[str] = ..., knobs: _Optional[_Union[Knobs, _Mapping[_Any, _Any]]] = ..., median_step_ms: _Optional[float] = ..., tokens_a_stream_a_step: _Optional[float] = ..., accepted_drafts_a_step: _Optional[float] = ..., checks: _Optional[_Mapping[str, bool]] = ..., per_card_peak_memory: _Optional[_Iterable[int]] = ..., per_class_device_times: _Optional[_Mapping[str, float]] = ..., decode_steps: _Optional[int] = ..., drafted_by_position: _Optional[_Iterable[int]] = ..., accepted_by_position: _Optional[_Iterable[int]] = ..., median_draft_ms: _Optional[float] = ..., median_verify_ms: _Optional[float] = ...) -> None: ...

class GoldenPrompt(_message.Message):
    __slots__ = ("ids", "tokens")
    IDS_FIELD_NUMBER: _ClassVar[int]
    TOKENS_FIELD_NUMBER: _ClassVar[int]
    ids: _containers.RepeatedScalarFieldContainer[int]
    tokens: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, ids: _Optional[_Iterable[int]] = ..., tokens: _Optional[_Iterable[int]] = ...) -> None: ...

class GoldenFile(_message.Message):
    __slots__ = ("format", "tokens_per_prompt", "source", "prompts")
    FORMAT_FIELD_NUMBER: _ClassVar[int]
    TOKENS_PER_PROMPT_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    PROMPTS_FIELD_NUMBER: _ClassVar[int]
    format: str
    tokens_per_prompt: int
    source: str
    prompts: _containers.RepeatedCompositeFieldContainer[GoldenPrompt]
    def __init__(self, format: _Optional[str] = ..., tokens_per_prompt: _Optional[int] = ..., source: _Optional[str] = ..., prompts: _Optional[_Iterable[_Union[GoldenPrompt, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class SiteBytes(_message.Message):
    __slots__ = ("weights", "activations", "state")
    WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    ACTIVATIONS_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    weights: int
    activations: int
    state: int
    def __init__(self, weights: _Optional[int] = ..., activations: _Optional[int] = ..., state: _Optional[int] = ...) -> None: ...

class SiteRecord(_message.Message):
    __slots__ = ("op", "site", "node", "shapes", "layer", "chosen", "source", "why", "fused", "kernels", "measured_us", "bytes", "rows", "dtype", "sinkhorn_supported")
    OP_FIELD_NUMBER: _ClassVar[int]
    SITE_FIELD_NUMBER: _ClassVar[int]
    NODE_FIELD_NUMBER: _ClassVar[int]
    SHAPES_FIELD_NUMBER: _ClassVar[int]
    LAYER_FIELD_NUMBER: _ClassVar[int]
    CHOSEN_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    WHY_FIELD_NUMBER: _ClassVar[int]
    FUSED_FIELD_NUMBER: _ClassVar[int]
    KERNELS_FIELD_NUMBER: _ClassVar[int]
    MEASURED_US_FIELD_NUMBER: _ClassVar[int]
    BYTES_FIELD_NUMBER: _ClassVar[int]
    ROWS_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    SINKHORN_SUPPORTED_FIELD_NUMBER: _ClassVar[int]
    op: str
    site: str
    node: str
    shapes: str
    layer: int
    chosen: str
    source: str
    why: str
    fused: bool
    kernels: _containers.RepeatedScalarFieldContainer[str]
    measured_us: float
    bytes: SiteBytes
    rows: int
    dtype: str
    sinkhorn_supported: bool
    def __init__(self, op: _Optional[str] = ..., site: _Optional[str] = ..., node: _Optional[str] = ..., shapes: _Optional[str] = ..., layer: _Optional[int] = ..., chosen: _Optional[str] = ..., source: _Optional[str] = ..., why: _Optional[str] = ..., fused: _Optional[bool] = ..., kernels: _Optional[_Iterable[str]] = ..., measured_us: _Optional[float] = ..., bytes: _Optional[_Union[SiteBytes, _Mapping[_Any, _Any]]] = ..., rows: _Optional[int] = ..., dtype: _Optional[str] = ..., sinkhorn_supported: _Optional[bool] = ...) -> None: ...

class KernelCondition(_message.Message):
    __slots__ = ("max_rows", "exact_rows", "min_rows", "dtype", "require_sinkhorn_supported", "require_external_fact")
    MAX_ROWS_FIELD_NUMBER: _ClassVar[int]
    EXACT_ROWS_FIELD_NUMBER: _ClassVar[int]
    MIN_ROWS_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    REQUIRE_SINKHORN_SUPPORTED_FIELD_NUMBER: _ClassVar[int]
    REQUIRE_EXTERNAL_FACT_FIELD_NUMBER: _ClassVar[int]
    max_rows: int
    exact_rows: int
    min_rows: int
    dtype: str
    require_sinkhorn_supported: bool
    require_external_fact: str
    def __init__(self, max_rows: _Optional[int] = ..., exact_rows: _Optional[int] = ..., min_rows: _Optional[int] = ..., dtype: _Optional[str] = ..., require_sinkhorn_supported: _Optional[bool] = ..., require_external_fact: _Optional[str] = ...) -> None: ...

class KernelBody(_message.Message):
    __slots__ = ("op", "name", "devices", "numerics", "lowerable", "kind", "condition", "host")
    OP_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    DEVICES_FIELD_NUMBER: _ClassVar[int]
    NUMERICS_FIELD_NUMBER: _ClassVar[int]
    LOWERABLE_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    CONDITION_FIELD_NUMBER: _ClassVar[int]
    HOST_FIELD_NUMBER: _ClassVar[int]
    op: str
    name: str
    devices: _containers.RepeatedScalarFieldContainer[str]
    numerics: str
    lowerable: bool
    kind: SiteKind
    condition: KernelCondition
    host: bool
    def __init__(self, op: _Optional[str] = ..., name: _Optional[str] = ..., devices: _Optional[_Iterable[str]] = ..., numerics: _Optional[str] = ..., lowerable: _Optional[bool] = ..., kind: _Optional[_Union[SiteKind, str]] = ..., condition: _Optional[_Union[KernelCondition, _Mapping[_Any, _Any]]] = ..., host: _Optional[bool] = ...) -> None: ...

class KernelCatalog(_message.Message):
    __slots__ = ("bodies",)
    BODIES_FIELD_NUMBER: _ClassVar[int]
    bodies: _containers.RepeatedCompositeFieldContainer[KernelBody]
    def __init__(self, bodies: _Optional[_Iterable[_Union[KernelBody, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class KernelRecord(_message.Message):
    __slots__ = ("knobs", "device", "gpu_capability", "sites")
    KNOBS_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    GPU_CAPABILITY_FIELD_NUMBER: _ClassVar[int]
    SITES_FIELD_NUMBER: _ClassVar[int]
    knobs: Knobs
    device: str
    gpu_capability: str
    sites: _containers.RepeatedCompositeFieldContainer[SiteRecord]
    def __init__(self, knobs: _Optional[_Union[Knobs, _Mapping[_Any, _Any]]] = ..., device: _Optional[str] = ..., gpu_capability: _Optional[str] = ..., sites: _Optional[_Iterable[_Union[SiteRecord, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class Package(_message.Message):
    __slots__ = ("name", "key")
    NAME_FIELD_NUMBER: _ClassVar[int]
    KEY_FIELD_NUMBER: _ClassVar[int]
    name: str
    key: str
    def __init__(self, name: _Optional[str] = ..., key: _Optional[str] = ...) -> None: ...

class CompileFailure(_message.Message):
    __slots__ = ("package", "machine_kind", "software_version", "reason")
    PACKAGE_FIELD_NUMBER: _ClassVar[int]
    MACHINE_KIND_FIELD_NUMBER: _ClassVar[int]
    SOFTWARE_VERSION_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    package: Package
    machine_kind: str
    software_version: str
    reason: str
    def __init__(self, package: _Optional[_Union[Package, _Mapping[_Any, _Any]]] = ..., machine_kind: _Optional[str] = ..., software_version: _Optional[str] = ..., reason: _Optional[str] = ...) -> None: ...

class BodyCompileOutcome(_message.Message):
    __slots__ = ("op", "body", "machine_kind", "software_version", "compiled", "reason")
    OP_FIELD_NUMBER: _ClassVar[int]
    BODY_FIELD_NUMBER: _ClassVar[int]
    MACHINE_KIND_FIELD_NUMBER: _ClassVar[int]
    SOFTWARE_VERSION_FIELD_NUMBER: _ClassVar[int]
    COMPILED_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    op: str
    body: str
    machine_kind: str
    software_version: str
    compiled: bool
    reason: str
    def __init__(self, op: _Optional[str] = ..., body: _Optional[str] = ..., machine_kind: _Optional[str] = ..., software_version: _Optional[str] = ..., compiled: _Optional[bool] = ..., reason: _Optional[str] = ...) -> None: ...

class PackageReport(_message.Message):
    __slots__ = ("required", "present", "missing", "failed", "machine_kind", "body_outcomes")
    REQUIRED_FIELD_NUMBER: _ClassVar[int]
    PRESENT_FIELD_NUMBER: _ClassVar[int]
    MISSING_FIELD_NUMBER: _ClassVar[int]
    FAILED_FIELD_NUMBER: _ClassVar[int]
    MACHINE_KIND_FIELD_NUMBER: _ClassVar[int]
    BODY_OUTCOMES_FIELD_NUMBER: _ClassVar[int]
    required: _containers.RepeatedCompositeFieldContainer[Package]
    present: _containers.RepeatedCompositeFieldContainer[Package]
    missing: _containers.RepeatedCompositeFieldContainer[Package]
    failed: _containers.RepeatedCompositeFieldContainer[CompileFailure]
    machine_kind: str
    body_outcomes: _containers.RepeatedCompositeFieldContainer[BodyCompileOutcome]
    def __init__(self, required: _Optional[_Iterable[_Union[Package, _Mapping[_Any, _Any]]]] = ..., present: _Optional[_Iterable[_Union[Package, _Mapping[_Any, _Any]]]] = ..., missing: _Optional[_Iterable[_Union[Package, _Mapping[_Any, _Any]]]] = ..., failed: _Optional[_Iterable[_Union[CompileFailure, _Mapping[_Any, _Any]]]] = ..., machine_kind: _Optional[str] = ..., body_outcomes: _Optional[_Iterable[_Union[BodyCompileOutcome, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class CallSite(_message.Message):
    __slots__ = ("op", "node", "site", "plan_site", "stats", "shapes", "rows", "dtype", "sinkhorn_supported", "row_counts", "body", "executed_bodies", "in_record", "measured", "body_reason")
    OP_FIELD_NUMBER: _ClassVar[int]
    NODE_FIELD_NUMBER: _ClassVar[int]
    SITE_FIELD_NUMBER: _ClassVar[int]
    PLAN_SITE_FIELD_NUMBER: _ClassVar[int]
    STATS_FIELD_NUMBER: _ClassVar[int]
    SHAPES_FIELD_NUMBER: _ClassVar[int]
    ROWS_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    SINKHORN_SUPPORTED_FIELD_NUMBER: _ClassVar[int]
    ROW_COUNTS_FIELD_NUMBER: _ClassVar[int]
    BODY_FIELD_NUMBER: _ClassVar[int]
    EXECUTED_BODIES_FIELD_NUMBER: _ClassVar[int]
    IN_RECORD_FIELD_NUMBER: _ClassVar[int]
    MEASURED_FIELD_NUMBER: _ClassVar[int]
    BODY_REASON_FIELD_NUMBER: _ClassVar[int]
    op: str
    node: str
    site: str
    plan_site: PlanSite
    stats: SiteExecutionStats
    shapes: str
    rows: int
    dtype: str
    sinkhorn_supported: bool
    row_counts: _containers.RepeatedScalarFieldContainer[int]
    body: str
    executed_bodies: _containers.RepeatedCompositeFieldContainer[ExecutedBody]
    in_record: bool
    measured: bool
    body_reason: str
    def __init__(self, op: _Optional[str] = ..., node: _Optional[str] = ..., site: _Optional[str] = ..., plan_site: _Optional[_Union[PlanSite, _Mapping[_Any, _Any]]] = ..., stats: _Optional[_Union[SiteExecutionStats, _Mapping[_Any, _Any]]] = ..., shapes: _Optional[str] = ..., rows: _Optional[int] = ..., dtype: _Optional[str] = ..., sinkhorn_supported: _Optional[bool] = ..., row_counts: _Optional[_Iterable[int]] = ..., body: _Optional[str] = ..., executed_bodies: _Optional[_Iterable[_Union[ExecutedBody, _Mapping[_Any, _Any]]]] = ..., in_record: _Optional[bool] = ..., measured: _Optional[bool] = ..., body_reason: _Optional[str] = ...) -> None: ...

class Value(_message.Message):
    __slots__ = ("name", "kind", "resident")
    NAME_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    RESIDENT_FIELD_NUMBER: _ClassVar[int]
    name: str
    kind: ValueKind
    resident: str
    def __init__(self, name: _Optional[str] = ..., kind: _Optional[_Union[ValueKind, str]] = ..., resident: _Optional[str] = ...) -> None: ...

class Segment(_message.Message):
    __slots__ = ("name", "host", "call_sites", "total_measured_time_us", "run", "reads", "writes", "package_key")
    NAME_FIELD_NUMBER: _ClassVar[int]
    HOST_FIELD_NUMBER: _ClassVar[int]
    CALL_SITES_FIELD_NUMBER: _ClassVar[int]
    TOTAL_MEASURED_TIME_US_FIELD_NUMBER: _ClassVar[int]
    RUN_FIELD_NUMBER: _ClassVar[int]
    READS_FIELD_NUMBER: _ClassVar[int]
    WRITES_FIELD_NUMBER: _ClassVar[int]
    PACKAGE_KEY_FIELD_NUMBER: _ClassVar[int]
    name: str
    host: bool
    call_sites: _containers.RepeatedCompositeFieldContainer[CallSite]
    total_measured_time_us: float
    run: SegmentRun
    reads: _containers.RepeatedCompositeFieldContainer[Value]
    writes: _containers.RepeatedCompositeFieldContainer[Value]
    package_key: str
    def __init__(self, name: _Optional[str] = ..., host: _Optional[bool] = ..., call_sites: _Optional[_Iterable[_Union[CallSite, _Mapping[_Any, _Any]]]] = ..., total_measured_time_us: _Optional[float] = ..., run: _Optional[_Union[SegmentRun, str]] = ..., reads: _Optional[_Iterable[_Union[Value, _Mapping[_Any, _Any]]]] = ..., writes: _Optional[_Iterable[_Union[Value, _Mapping[_Any, _Any]]]] = ..., package_key: _Optional[str] = ...) -> None: ...

class PlanKnob(_message.Message):
    __slots__ = ("name", "value", "compiled_in")
    NAME_FIELD_NUMBER: _ClassVar[int]
    VALUE_FIELD_NUMBER: _ClassVar[int]
    COMPILED_IN_FIELD_NUMBER: _ClassVar[int]
    name: str
    value: str
    compiled_in: bool
    def __init__(self, name: _Optional[str] = ..., value: _Optional[str] = ..., compiled_in: _Optional[bool] = ...) -> None: ...

class SlowestCallSite(_message.Message):
    __slots__ = ("rank", "node", "op", "segment", "measured_time_us", "percent")
    RANK_FIELD_NUMBER: _ClassVar[int]
    NODE_FIELD_NUMBER: _ClassVar[int]
    OP_FIELD_NUMBER: _ClassVar[int]
    SEGMENT_FIELD_NUMBER: _ClassVar[int]
    MEASURED_TIME_US_FIELD_NUMBER: _ClassVar[int]
    PERCENT_FIELD_NUMBER: _ClassVar[int]
    rank: int
    node: str
    op: str
    segment: str
    measured_time_us: float
    percent: float
    def __init__(self, rank: _Optional[int] = ..., node: _Optional[str] = ..., op: _Optional[str] = ..., segment: _Optional[str] = ..., measured_time_us: _Optional[float] = ..., percent: _Optional[float] = ...) -> None: ...

class ModelTree(_message.Message):
    __slots__ = ("model", "segments", "planned_call_sites", "knobs", "artifact_md5", "tree_commit", "unmatched_plan_sites", "stats", "total_measured_time_us", "measured_call_sites", "unmatched_measurements", "slowest_call_sites", "total_call_sites", "has_plan", "has_measurements", "differing_call_sites", "unmeasured_call_sites", "goal")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    SEGMENTS_FIELD_NUMBER: _ClassVar[int]
    PLANNED_CALL_SITES_FIELD_NUMBER: _ClassVar[int]
    KNOBS_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_MD5_FIELD_NUMBER: _ClassVar[int]
    TREE_COMMIT_FIELD_NUMBER: _ClassVar[int]
    UNMATCHED_PLAN_SITES_FIELD_NUMBER: _ClassVar[int]
    STATS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_MEASURED_TIME_US_FIELD_NUMBER: _ClassVar[int]
    MEASURED_CALL_SITES_FIELD_NUMBER: _ClassVar[int]
    UNMATCHED_MEASUREMENTS_FIELD_NUMBER: _ClassVar[int]
    SLOWEST_CALL_SITES_FIELD_NUMBER: _ClassVar[int]
    TOTAL_CALL_SITES_FIELD_NUMBER: _ClassVar[int]
    HAS_PLAN_FIELD_NUMBER: _ClassVar[int]
    HAS_MEASUREMENTS_FIELD_NUMBER: _ClassVar[int]
    DIFFERING_CALL_SITES_FIELD_NUMBER: _ClassVar[int]
    UNMEASURED_CALL_SITES_FIELD_NUMBER: _ClassVar[int]
    GOAL_FIELD_NUMBER: _ClassVar[int]
    model: str
    segments: _containers.RepeatedCompositeFieldContainer[Segment]
    planned_call_sites: int
    knobs: _containers.RepeatedCompositeFieldContainer[PlanKnob]
    artifact_md5: str
    tree_commit: str
    unmatched_plan_sites: _containers.RepeatedCompositeFieldContainer[PlanSite]
    stats: PlanExecutionStats
    total_measured_time_us: float
    measured_call_sites: int
    unmatched_measurements: _containers.RepeatedCompositeFieldContainer[PlanSite]
    slowest_call_sites: _containers.RepeatedCompositeFieldContainer[SlowestCallSite]
    total_call_sites: int
    has_plan: bool
    has_measurements: bool
    differing_call_sites: int
    unmeasured_call_sites: int
    goal: PlanGoal
    def __init__(self, model: _Optional[str] = ..., segments: _Optional[_Iterable[_Union[Segment, _Mapping[_Any, _Any]]]] = ..., planned_call_sites: _Optional[int] = ..., knobs: _Optional[_Iterable[_Union[PlanKnob, _Mapping[_Any, _Any]]]] = ..., artifact_md5: _Optional[str] = ..., tree_commit: _Optional[str] = ..., unmatched_plan_sites: _Optional[_Iterable[_Union[PlanSite, _Mapping[_Any, _Any]]]] = ..., stats: _Optional[_Union[PlanExecutionStats, _Mapping[_Any, _Any]]] = ..., total_measured_time_us: _Optional[float] = ..., measured_call_sites: _Optional[int] = ..., unmatched_measurements: _Optional[_Iterable[_Union[PlanSite, _Mapping[_Any, _Any]]]] = ..., slowest_call_sites: _Optional[_Iterable[_Union[SlowestCallSite, _Mapping[_Any, _Any]]]] = ..., total_call_sites: _Optional[int] = ..., has_plan: _Optional[bool] = ..., has_measurements: _Optional[bool] = ..., differing_call_sites: _Optional[int] = ..., unmeasured_call_sites: _Optional[int] = ..., goal: _Optional[_Union[PlanGoal, str]] = ...) -> None: ...

class PromptEquivalence(_message.Message):
    __slots__ = ("prompt_index", "input_ids", "reference_tokens", "optimized_tokens", "equivalent", "mismatch_position", "reference_token", "optimized_token")
    PROMPT_INDEX_FIELD_NUMBER: _ClassVar[int]
    INPUT_IDS_FIELD_NUMBER: _ClassVar[int]
    REFERENCE_TOKENS_FIELD_NUMBER: _ClassVar[int]
    OPTIMIZED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    EQUIVALENT_FIELD_NUMBER: _ClassVar[int]
    MISMATCH_POSITION_FIELD_NUMBER: _ClassVar[int]
    REFERENCE_TOKEN_FIELD_NUMBER: _ClassVar[int]
    OPTIMIZED_TOKEN_FIELD_NUMBER: _ClassVar[int]
    prompt_index: int
    input_ids: _containers.RepeatedScalarFieldContainer[int]
    reference_tokens: _containers.RepeatedScalarFieldContainer[int]
    optimized_tokens: _containers.RepeatedScalarFieldContainer[int]
    equivalent: bool
    mismatch_position: int
    reference_token: int
    optimized_token: int
    def __init__(self, prompt_index: _Optional[int] = ..., input_ids: _Optional[_Iterable[int]] = ..., reference_tokens: _Optional[_Iterable[int]] = ..., optimized_tokens: _Optional[_Iterable[int]] = ..., equivalent: _Optional[bool] = ..., mismatch_position: _Optional[int] = ..., reference_token: _Optional[int] = ..., optimized_token: _Optional[int] = ...) -> None: ...

class EquivalenceTiming(_message.Message):
    __slots__ = ("reference_ms_per_token", "optimized_ms_per_token", "reference_prefill_ms", "optimized_prefill_ms", "speedup")
    REFERENCE_MS_PER_TOKEN_FIELD_NUMBER: _ClassVar[int]
    OPTIMIZED_MS_PER_TOKEN_FIELD_NUMBER: _ClassVar[int]
    REFERENCE_PREFILL_MS_FIELD_NUMBER: _ClassVar[int]
    OPTIMIZED_PREFILL_MS_FIELD_NUMBER: _ClassVar[int]
    SPEEDUP_FIELD_NUMBER: _ClassVar[int]
    reference_ms_per_token: float
    optimized_ms_per_token: float
    reference_prefill_ms: float
    optimized_prefill_ms: float
    speedup: float
    def __init__(self, reference_ms_per_token: _Optional[float] = ..., optimized_ms_per_token: _Optional[float] = ..., reference_prefill_ms: _Optional[float] = ..., optimized_prefill_ms: _Optional[float] = ..., speedup: _Optional[float] = ...) -> None: ...

class PlanEquivalenceReport(_message.Message):
    __slots__ = ("equivalent", "discrepancy", "reference_plan_hash", "optimized_plan_hash", "target_op", "reference_body", "optimized_body", "reference_observed_bodies", "optimized_observed_bodies", "prompts", "timing")
    EQUIVALENT_FIELD_NUMBER: _ClassVar[int]
    DISCREPANCY_FIELD_NUMBER: _ClassVar[int]
    REFERENCE_PLAN_HASH_FIELD_NUMBER: _ClassVar[int]
    OPTIMIZED_PLAN_HASH_FIELD_NUMBER: _ClassVar[int]
    TARGET_OP_FIELD_NUMBER: _ClassVar[int]
    REFERENCE_BODY_FIELD_NUMBER: _ClassVar[int]
    OPTIMIZED_BODY_FIELD_NUMBER: _ClassVar[int]
    REFERENCE_OBSERVED_BODIES_FIELD_NUMBER: _ClassVar[int]
    OPTIMIZED_OBSERVED_BODIES_FIELD_NUMBER: _ClassVar[int]
    PROMPTS_FIELD_NUMBER: _ClassVar[int]
    TIMING_FIELD_NUMBER: _ClassVar[int]
    equivalent: bool
    discrepancy: str
    reference_plan_hash: str
    optimized_plan_hash: str
    target_op: str
    reference_body: str
    optimized_body: str
    reference_observed_bodies: _containers.RepeatedScalarFieldContainer[str]
    optimized_observed_bodies: _containers.RepeatedScalarFieldContainer[str]
    prompts: _containers.RepeatedCompositeFieldContainer[PromptEquivalence]
    timing: EquivalenceTiming
    def __init__(self, equivalent: _Optional[bool] = ..., discrepancy: _Optional[str] = ..., reference_plan_hash: _Optional[str] = ..., optimized_plan_hash: _Optional[str] = ..., target_op: _Optional[str] = ..., reference_body: _Optional[str] = ..., optimized_body: _Optional[str] = ..., reference_observed_bodies: _Optional[_Iterable[str]] = ..., optimized_observed_bodies: _Optional[_Iterable[str]] = ..., prompts: _Optional[_Iterable[_Union[PromptEquivalence, _Mapping[_Any, _Any]]]] = ..., timing: _Optional[_Union[EquivalenceTiming, _Mapping[_Any, _Any]]] = ...) -> None: ...
