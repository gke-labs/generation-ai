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

from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class WhileLoopLowering(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    WHILE_LOOP_LOWERING_UNSPECIFIED: _ClassVar[WhileLoopLowering]
    WHILE_LOOP_LOWERING_SUBGRAPHS: _ClassVar[WhileLoopLowering]
    WHILE_LOOP_LOWERING_SCAN: _ClassVar[WhileLoopLowering]
    WHILE_LOOP_LOWERING_NATIVE: _ClassVar[WhileLoopLowering]

class SpeculationDrafter(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SPECULATION_DRAFTER_UNSPECIFIED: _ClassVar[SpeculationDrafter]
    SPECULATION_DRAFTER_NGRAM: _ClassVar[SpeculationDrafter]
    SPECULATION_DRAFTER_MARKOV: _ClassVar[SpeculationDrafter]

class BoundWeightTier(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    BOUND_WEIGHT_TIER_UNSPECIFIED: _ClassVar[BoundWeightTier]
    BOUND_WEIGHT_TIER_DEVICE: _ClassVar[BoundWeightTier]
    BOUND_WEIGHT_TIER_HOST_RAM: _ClassVar[BoundWeightTier]
    BOUND_WEIGHT_TIER_HOST_MMAP: _ClassVar[BoundWeightTier]

class FunctionCompileStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    FUNCTION_COMPILE_STATUS_UNSPECIFIED: _ClassVar[FunctionCompileStatus]
    FUNCTION_COMPILE_STATUS_DISABLED: _ClassVar[FunctionCompileStatus]
    FUNCTION_COMPILE_STATUS_UNCOMPILED: _ClassVar[FunctionCompileStatus]
    FUNCTION_COMPILE_STATUS_COMPILED: _ClassVar[FunctionCompileStatus]
    FUNCTION_COMPILE_STATUS_EAGER_FALLBACK: _ClassVar[FunctionCompileStatus]

class MemoryTier(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    MEMORY_TIER_UNSPECIFIED: _ClassVar[MemoryTier]
    MEMORY_TIER_DEVICE: _ClassVar[MemoryTier]
    MEMORY_TIER_HOST: _ClassVar[MemoryTier]
    MEMORY_TIER_DISK: _ClassVar[MemoryTier]
    MEMORY_TIER_BLOB: _ClassVar[MemoryTier]
    MEMORY_TIER_DROPPED: _ClassVar[MemoryTier]
WHILE_LOOP_LOWERING_UNSPECIFIED: WhileLoopLowering
WHILE_LOOP_LOWERING_SUBGRAPHS: WhileLoopLowering
WHILE_LOOP_LOWERING_SCAN: WhileLoopLowering
WHILE_LOOP_LOWERING_NATIVE: WhileLoopLowering
SPECULATION_DRAFTER_UNSPECIFIED: SpeculationDrafter
SPECULATION_DRAFTER_NGRAM: SpeculationDrafter
SPECULATION_DRAFTER_MARKOV: SpeculationDrafter
BOUND_WEIGHT_TIER_UNSPECIFIED: BoundWeightTier
BOUND_WEIGHT_TIER_DEVICE: BoundWeightTier
BOUND_WEIGHT_TIER_HOST_RAM: BoundWeightTier
BOUND_WEIGHT_TIER_HOST_MMAP: BoundWeightTier
FUNCTION_COMPILE_STATUS_UNSPECIFIED: FunctionCompileStatus
FUNCTION_COMPILE_STATUS_DISABLED: FunctionCompileStatus
FUNCTION_COMPILE_STATUS_UNCOMPILED: FunctionCompileStatus
FUNCTION_COMPILE_STATUS_COMPILED: FunctionCompileStatus
FUNCTION_COMPILE_STATUS_EAGER_FALLBACK: FunctionCompileStatus
MEMORY_TIER_UNSPECIFIED: MemoryTier
MEMORY_TIER_DEVICE: MemoryTier
MEMORY_TIER_HOST: MemoryTier
MEMORY_TIER_DISK: MemoryTier
MEMORY_TIER_BLOB: MemoryTier
MEMORY_TIER_DROPPED: MemoryTier

class MeshSpec(_message.Message):
    __slots__ = ("shape", "axes")
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    AXES_FIELD_NUMBER: _ClassVar[int]
    shape: _containers.RepeatedScalarFieldContainer[int]
    axes: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, shape: _Optional[_Iterable[int]] = ..., axes: _Optional[_Iterable[str]] = ...) -> None: ...

class TensorMeta(_message.Message):
    __slots__ = ("handle", "shape", "dtype", "stride", "read_only")
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    STRIDE_FIELD_NUMBER: _ClassVar[int]
    READ_ONLY_FIELD_NUMBER: _ClassVar[int]
    handle: int
    shape: _containers.RepeatedScalarFieldContainer[int]
    dtype: str
    stride: _containers.RepeatedScalarFieldContainer[int]
    read_only: bool
    def __init__(self, handle: _Optional[int] = ..., shape: _Optional[_Iterable[int]] = ..., dtype: _Optional[str] = ..., stride: _Optional[_Iterable[int]] = ..., read_only: _Optional[bool] = ...) -> None: ...

class CreateSessionRequest(_message.Message):
    __slots__ = ("device", "model", "mesh")
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    MESH_FIELD_NUMBER: _ClassVar[int]
    device: str
    model: str
    mesh: MeshSpec
    def __init__(self, device: _Optional[str] = ..., model: _Optional[str] = ..., mesh: _Optional[_Union[MeshSpec, _Mapping[_Any, _Any]]] = ...) -> None: ...

class DeviceProperties(_message.Message):
    __slots__ = ("name", "major", "minor", "total_memory_bytes", "free_memory_bytes", "multi_processor_count", "memory_clock_rate_khz", "memory_bus_width_bits", "clock_rate_khz", "l2_cache_size_bytes", "is_integrated", "warp_size")
    NAME_FIELD_NUMBER: _ClassVar[int]
    MAJOR_FIELD_NUMBER: _ClassVar[int]
    MINOR_FIELD_NUMBER: _ClassVar[int]
    TOTAL_MEMORY_BYTES_FIELD_NUMBER: _ClassVar[int]
    FREE_MEMORY_BYTES_FIELD_NUMBER: _ClassVar[int]
    MULTI_PROCESSOR_COUNT_FIELD_NUMBER: _ClassVar[int]
    MEMORY_CLOCK_RATE_KHZ_FIELD_NUMBER: _ClassVar[int]
    MEMORY_BUS_WIDTH_BITS_FIELD_NUMBER: _ClassVar[int]
    CLOCK_RATE_KHZ_FIELD_NUMBER: _ClassVar[int]
    L2_CACHE_SIZE_BYTES_FIELD_NUMBER: _ClassVar[int]
    IS_INTEGRATED_FIELD_NUMBER: _ClassVar[int]
    WARP_SIZE_FIELD_NUMBER: _ClassVar[int]
    name: str
    major: int
    minor: int
    total_memory_bytes: int
    free_memory_bytes: int
    multi_processor_count: int
    memory_clock_rate_khz: int
    memory_bus_width_bits: int
    clock_rate_khz: int
    l2_cache_size_bytes: int
    is_integrated: bool
    warp_size: int
    def __init__(self, name: _Optional[str] = ..., major: _Optional[int] = ..., minor: _Optional[int] = ..., total_memory_bytes: _Optional[int] = ..., free_memory_bytes: _Optional[int] = ..., multi_processor_count: _Optional[int] = ..., memory_clock_rate_khz: _Optional[int] = ..., memory_bus_width_bits: _Optional[int] = ..., clock_rate_khz: _Optional[int] = ..., l2_cache_size_bytes: _Optional[int] = ..., is_integrated: _Optional[bool] = ..., warp_size: _Optional[int] = ...) -> None: ...

class CreateSessionResponse(_message.Message):
    __slots__ = ("session_id", "device", "mesh", "device_properties")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    MESH_FIELD_NUMBER: _ClassVar[int]
    DEVICE_PROPERTIES_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    device: str
    mesh: MeshSpec
    device_properties: DeviceProperties
    def __init__(self, session_id: _Optional[str] = ..., device: _Optional[str] = ..., mesh: _Optional[_Union[MeshSpec, _Mapping[_Any, _Any]]] = ..., device_properties: _Optional[_Union[DeviceProperties, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CloseSessionRequest(_message.Message):
    __slots__ = ("session_id",)
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    def __init__(self, session_id: _Optional[str] = ...) -> None: ...

class CloseSessionResponse(_message.Message):
    __slots__ = ("freed_tensors", "freed_functions")
    FREED_TENSORS_FIELD_NUMBER: _ClassVar[int]
    FREED_FUNCTIONS_FIELD_NUMBER: _ClassVar[int]
    freed_tensors: int
    freed_functions: int
    def __init__(self, freed_tensors: _Optional[int] = ..., freed_functions: _Optional[int] = ...) -> None: ...

class PutTensorRequest(_message.Message):
    __slots__ = ("session_id", "shape", "dtype", "data", "partition_spec")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    PARTITION_SPEC_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    shape: _containers.RepeatedScalarFieldContainer[int]
    dtype: str
    data: bytes
    partition_spec: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, session_id: _Optional[str] = ..., shape: _Optional[_Iterable[int]] = ..., dtype: _Optional[str] = ..., data: _Optional[bytes] = ..., partition_spec: _Optional[_Iterable[str]] = ...) -> None: ...

class PutTensorResponse(_message.Message):
    __slots__ = ("tensor",)
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    tensor: TensorMeta
    def __init__(self, tensor: _Optional[_Union[TensorMeta, _Mapping[_Any, _Any]]] = ...) -> None: ...

class GetTensorRequest(_message.Message):
    __slots__ = ("session_id", "handle", "prefix_ops", "free_handles")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    PREFIX_OPS_FIELD_NUMBER: _ClassVar[int]
    FREE_HANDLES_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    handle: int
    prefix_ops: _containers.RepeatedCompositeFieldContainer[BatchOp]
    free_handles: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, session_id: _Optional[str] = ..., handle: _Optional[int] = ..., prefix_ops: _Optional[_Iterable[_Union[BatchOp, _Mapping[_Any, _Any]]]] = ..., free_handles: _Optional[_Iterable[int]] = ...) -> None: ...

class GetTensorResponse(_message.Message):
    __slots__ = ("tensor", "data")
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    tensor: TensorMeta
    data: bytes
    def __init__(self, tensor: _Optional[_Union[TensorMeta, _Mapping[_Any, _Any]]] = ..., data: _Optional[bytes] = ...) -> None: ...

class OpArg(_message.Message):
    __slots__ = ("tensor_handle", "bool_val", "int_val", "float_val", "string_val", "none_val", "dtype_val", "device_val", "memory_format_val", "layout_val", "sequence_val", "value_slot")
    TENSOR_HANDLE_FIELD_NUMBER: _ClassVar[int]
    BOOL_VAL_FIELD_NUMBER: _ClassVar[int]
    INT_VAL_FIELD_NUMBER: _ClassVar[int]
    FLOAT_VAL_FIELD_NUMBER: _ClassVar[int]
    STRING_VAL_FIELD_NUMBER: _ClassVar[int]
    NONE_VAL_FIELD_NUMBER: _ClassVar[int]
    DTYPE_VAL_FIELD_NUMBER: _ClassVar[int]
    DEVICE_VAL_FIELD_NUMBER: _ClassVar[int]
    MEMORY_FORMAT_VAL_FIELD_NUMBER: _ClassVar[int]
    LAYOUT_VAL_FIELD_NUMBER: _ClassVar[int]
    SEQUENCE_VAL_FIELD_NUMBER: _ClassVar[int]
    VALUE_SLOT_FIELD_NUMBER: _ClassVar[int]
    tensor_handle: int
    bool_val: bool
    int_val: int
    float_val: float
    string_val: str
    none_val: bool
    dtype_val: str
    device_val: str
    memory_format_val: str
    layout_val: str
    sequence_val: OpArgList
    value_slot: int
    def __init__(self, tensor_handle: _Optional[int] = ..., bool_val: _Optional[bool] = ..., int_val: _Optional[int] = ..., float_val: _Optional[float] = ..., string_val: _Optional[str] = ..., none_val: _Optional[bool] = ..., dtype_val: _Optional[str] = ..., device_val: _Optional[str] = ..., memory_format_val: _Optional[str] = ..., layout_val: _Optional[str] = ..., sequence_val: _Optional[_Union[OpArgList, _Mapping[_Any, _Any]]] = ..., value_slot: _Optional[int] = ...) -> None: ...

class OpArgList(_message.Message):
    __slots__ = ("items", "is_tuple")
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    IS_TUPLE_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[OpArg]
    is_tuple: bool
    def __init__(self, items: _Optional[_Iterable[_Union[OpArg, _Mapping[_Any, _Any]]]] = ..., is_tuple: _Optional[bool] = ...) -> None: ...

class NamedOpArg(_message.Message):
    __slots__ = ("name", "value")
    NAME_FIELD_NUMBER: _ClassVar[int]
    VALUE_FIELD_NUMBER: _ClassVar[int]
    name: str
    value: OpArg
    def __init__(self, name: _Optional[str] = ..., value: _Optional[_Union[OpArg, _Mapping[_Any, _Any]]] = ...) -> None: ...

class RunOpRequest(_message.Message):
    __slots__ = ("session_id", "op", "args", "kwargs", "free_handles")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    OP_FIELD_NUMBER: _ClassVar[int]
    ARGS_FIELD_NUMBER: _ClassVar[int]
    KWARGS_FIELD_NUMBER: _ClassVar[int]
    FREE_HANDLES_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    op: str
    args: _containers.RepeatedCompositeFieldContainer[OpArg]
    kwargs: _containers.RepeatedCompositeFieldContainer[NamedOpArg]
    free_handles: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, session_id: _Optional[str] = ..., op: _Optional[str] = ..., args: _Optional[_Iterable[_Union[OpArg, _Mapping[_Any, _Any]]]] = ..., kwargs: _Optional[_Iterable[_Union[NamedOpArg, _Mapping[_Any, _Any]]]] = ..., free_handles: _Optional[_Iterable[int]] = ...) -> None: ...

class OpResult(_message.Message):
    __slots__ = ("tensor", "bool_val", "int_val", "float_val", "string_val", "none_val", "sequence_val")
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    BOOL_VAL_FIELD_NUMBER: _ClassVar[int]
    INT_VAL_FIELD_NUMBER: _ClassVar[int]
    FLOAT_VAL_FIELD_NUMBER: _ClassVar[int]
    STRING_VAL_FIELD_NUMBER: _ClassVar[int]
    NONE_VAL_FIELD_NUMBER: _ClassVar[int]
    SEQUENCE_VAL_FIELD_NUMBER: _ClassVar[int]
    tensor: TensorMeta
    bool_val: bool
    int_val: int
    float_val: float
    string_val: str
    none_val: bool
    sequence_val: OpResultList
    def __init__(self, tensor: _Optional[_Union[TensorMeta, _Mapping[_Any, _Any]]] = ..., bool_val: _Optional[bool] = ..., int_val: _Optional[int] = ..., float_val: _Optional[float] = ..., string_val: _Optional[str] = ..., none_val: _Optional[bool] = ..., sequence_val: _Optional[_Union[OpResultList, _Mapping[_Any, _Any]]] = ...) -> None: ...

class OpResultList(_message.Message):
    __slots__ = ("items", "is_tuple")
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    IS_TUPLE_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[OpResult]
    is_tuple: bool
    def __init__(self, items: _Optional[_Iterable[_Union[OpResult, _Mapping[_Any, _Any]]]] = ..., is_tuple: _Optional[bool] = ...) -> None: ...

class RunOpResponse(_message.Message):
    __slots__ = ("result",)
    RESULT_FIELD_NUMBER: _ClassVar[int]
    result: OpResult
    def __init__(self, result: _Optional[_Union[OpResult, _Mapping[_Any, _Any]]] = ...) -> None: ...

class BatchOp(_message.Message):
    __slots__ = ("op", "args", "kwargs", "free_handles", "output_handles")
    OP_FIELD_NUMBER: _ClassVar[int]
    ARGS_FIELD_NUMBER: _ClassVar[int]
    KWARGS_FIELD_NUMBER: _ClassVar[int]
    FREE_HANDLES_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_HANDLES_FIELD_NUMBER: _ClassVar[int]
    op: str
    args: _containers.RepeatedCompositeFieldContainer[OpArg]
    kwargs: _containers.RepeatedCompositeFieldContainer[NamedOpArg]
    free_handles: _containers.RepeatedScalarFieldContainer[int]
    output_handles: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, op: _Optional[str] = ..., args: _Optional[_Iterable[_Union[OpArg, _Mapping[_Any, _Any]]]] = ..., kwargs: _Optional[_Iterable[_Union[NamedOpArg, _Mapping[_Any, _Any]]]] = ..., free_handles: _Optional[_Iterable[int]] = ..., output_handles: _Optional[_Iterable[int]] = ...) -> None: ...

class RunOpsRequest(_message.Message):
    __slots__ = ("session_id", "ops", "free_handles")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    OPS_FIELD_NUMBER: _ClassVar[int]
    FREE_HANDLES_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    ops: _containers.RepeatedCompositeFieldContainer[BatchOp]
    free_handles: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, session_id: _Optional[str] = ..., ops: _Optional[_Iterable[_Union[BatchOp, _Mapping[_Any, _Any]]]] = ..., free_handles: _Optional[_Iterable[int]] = ...) -> None: ...

class RunOpsResponse(_message.Message):
    __slots__ = ("results",)
    RESULTS_FIELD_NUMBER: _ClassVar[int]
    results: _containers.RepeatedCompositeFieldContainer[OpResult]
    def __init__(self, results: _Optional[_Iterable[_Union[OpResult, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class FreeTensorsRequest(_message.Message):
    __slots__ = ("session_id", "handles")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    HANDLES_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    handles: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, session_id: _Optional[str] = ..., handles: _Optional[_Iterable[int]] = ...) -> None: ...

class FreeTensorsResponse(_message.Message):
    __slots__ = ("freed_count",)
    FREED_COUNT_FIELD_NUMBER: _ClassVar[int]
    freed_count: int
    def __init__(self, freed_count: _Optional[int] = ...) -> None: ...

class SyncRequest(_message.Message):
    __slots__ = ("session_id", "wait")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    WAIT_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    wait: bool
    def __init__(self, session_id: _Optional[str] = ..., wait: _Optional[bool] = ...) -> None: ...

class SyncResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class SlotMeta(_message.Message):
    __slots__ = ("shape", "dtype")
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    shape: _containers.RepeatedScalarFieldContainer[int]
    dtype: str
    def __init__(self, shape: _Optional[_Iterable[int]] = ..., dtype: _Optional[str] = ...) -> None: ...

class ModuleScope(_message.Message):
    __slots__ = ("parent_id", "path_id", "type_id")
    PARENT_ID_FIELD_NUMBER: _ClassVar[int]
    PATH_ID_FIELD_NUMBER: _ClassVar[int]
    TYPE_ID_FIELD_NUMBER: _ClassVar[int]
    parent_id: int
    path_id: int
    type_id: int
    def __init__(self, parent_id: _Optional[int] = ..., path_id: _Optional[int] = ..., type_id: _Optional[int] = ...) -> None: ...

class OpProvenance(_message.Message):
    __slots__ = ("module_id", "source_id")
    MODULE_ID_FIELD_NUMBER: _ClassVar[int]
    SOURCE_ID_FIELD_NUMBER: _ClassVar[int]
    module_id: int
    source_id: int
    def __init__(self, module_id: _Optional[int] = ..., source_id: _Optional[int] = ...) -> None: ...

class FunctionProvenance(_message.Message):
    __slots__ = ("module_paths", "module_types", "source_locations", "modules", "entries")
    MODULE_PATHS_FIELD_NUMBER: _ClassVar[int]
    MODULE_TYPES_FIELD_NUMBER: _ClassVar[int]
    SOURCE_LOCATIONS_FIELD_NUMBER: _ClassVar[int]
    MODULES_FIELD_NUMBER: _ClassVar[int]
    ENTRIES_FIELD_NUMBER: _ClassVar[int]
    module_paths: _containers.RepeatedScalarFieldContainer[str]
    module_types: _containers.RepeatedScalarFieldContainer[str]
    source_locations: _containers.RepeatedScalarFieldContainer[str]
    modules: _containers.RepeatedCompositeFieldContainer[ModuleScope]
    entries: _containers.RepeatedCompositeFieldContainer[OpProvenance]
    def __init__(self, module_paths: _Optional[_Iterable[str]] = ..., module_types: _Optional[_Iterable[str]] = ..., source_locations: _Optional[_Iterable[str]] = ..., modules: _Optional[_Iterable[_Union[ModuleScope, _Mapping[_Any, _Any]]]] = ..., entries: _Optional[_Iterable[_Union[OpProvenance, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class FunctionSubgraph(_message.Message):
    __slots__ = ("num_inputs", "ops", "output_slots", "slot_meta")
    NUM_INPUTS_FIELD_NUMBER: _ClassVar[int]
    OPS_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_SLOTS_FIELD_NUMBER: _ClassVar[int]
    SLOT_META_FIELD_NUMBER: _ClassVar[int]
    num_inputs: int
    ops: _containers.RepeatedCompositeFieldContainer[FunctionOp]
    output_slots: _containers.RepeatedScalarFieldContainer[int]
    slot_meta: _containers.RepeatedCompositeFieldContainer[SlotMeta]
    def __init__(self, num_inputs: _Optional[int] = ..., ops: _Optional[_Iterable[_Union[FunctionOp, _Mapping[_Any, _Any]]]] = ..., output_slots: _Optional[_Iterable[int]] = ..., slot_meta: _Optional[_Iterable[_Union[SlotMeta, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class WhileLoopSpeculationPlan(_message.Message):
    __slots__ = ("verify_body", "max_draft_depth", "initial_draft_depth", "max_ngram_order", "step_carried_index", "token_carried_index", "output_tokens_carried_index", "has_done_carried", "done_carried_index", "position_offset", "max_steps", "max_cache_len", "pad_token_id", "has_eos", "eos_invariant_index", "has_prompt_slot", "prompt_outer_slot", "sample_guard", "verify_carried_indices", "verify_invariant_indices", "output_tokens_inplace", "drafter")
    VERIFY_BODY_FIELD_NUMBER: _ClassVar[int]
    MAX_DRAFT_DEPTH_FIELD_NUMBER: _ClassVar[int]
    INITIAL_DRAFT_DEPTH_FIELD_NUMBER: _ClassVar[int]
    MAX_NGRAM_ORDER_FIELD_NUMBER: _ClassVar[int]
    STEP_CARRIED_INDEX_FIELD_NUMBER: _ClassVar[int]
    TOKEN_CARRIED_INDEX_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_TOKENS_CARRIED_INDEX_FIELD_NUMBER: _ClassVar[int]
    HAS_DONE_CARRIED_FIELD_NUMBER: _ClassVar[int]
    DONE_CARRIED_INDEX_FIELD_NUMBER: _ClassVar[int]
    POSITION_OFFSET_FIELD_NUMBER: _ClassVar[int]
    MAX_STEPS_FIELD_NUMBER: _ClassVar[int]
    MAX_CACHE_LEN_FIELD_NUMBER: _ClassVar[int]
    PAD_TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    HAS_EOS_FIELD_NUMBER: _ClassVar[int]
    EOS_INVARIANT_INDEX_FIELD_NUMBER: _ClassVar[int]
    HAS_PROMPT_SLOT_FIELD_NUMBER: _ClassVar[int]
    PROMPT_OUTER_SLOT_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_GUARD_FIELD_NUMBER: _ClassVar[int]
    VERIFY_CARRIED_INDICES_FIELD_NUMBER: _ClassVar[int]
    VERIFY_INVARIANT_INDICES_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_TOKENS_INPLACE_FIELD_NUMBER: _ClassVar[int]
    DRAFTER_FIELD_NUMBER: _ClassVar[int]
    verify_body: FunctionSubgraph
    max_draft_depth: int
    initial_draft_depth: int
    max_ngram_order: int
    step_carried_index: int
    token_carried_index: int
    output_tokens_carried_index: int
    has_done_carried: bool
    done_carried_index: int
    position_offset: int
    max_steps: int
    max_cache_len: int
    pad_token_id: int
    has_eos: bool
    eos_invariant_index: int
    has_prompt_slot: bool
    prompt_outer_slot: int
    sample_guard: FunctionSubgraph
    verify_carried_indices: _containers.RepeatedScalarFieldContainer[int]
    verify_invariant_indices: _containers.RepeatedScalarFieldContainer[int]
    output_tokens_inplace: bool
    drafter: SpeculationDrafter
    def __init__(self, verify_body: _Optional[_Union[FunctionSubgraph, _Mapping[_Any, _Any]]] = ..., max_draft_depth: _Optional[int] = ..., initial_draft_depth: _Optional[int] = ..., max_ngram_order: _Optional[int] = ..., step_carried_index: _Optional[int] = ..., token_carried_index: _Optional[int] = ..., output_tokens_carried_index: _Optional[int] = ..., has_done_carried: _Optional[bool] = ..., done_carried_index: _Optional[int] = ..., position_offset: _Optional[int] = ..., max_steps: _Optional[int] = ..., max_cache_len: _Optional[int] = ..., pad_token_id: _Optional[int] = ..., has_eos: _Optional[bool] = ..., eos_invariant_index: _Optional[int] = ..., has_prompt_slot: _Optional[bool] = ..., prompt_outer_slot: _Optional[int] = ..., sample_guard: _Optional[_Union[FunctionSubgraph, _Mapping[_Any, _Any]]] = ..., verify_carried_indices: _Optional[_Iterable[int]] = ..., verify_invariant_indices: _Optional[_Iterable[int]] = ..., output_tokens_inplace: _Optional[bool] = ..., drafter: _Optional[_Union[SpeculationDrafter, str]] = ...) -> None: ...

class WhileLoopOp(_message.Message):
    __slots__ = ("cond", "body", "carried_slots", "invariant_slots", "max_iterations", "fixed_iterations", "lowering", "speculation")
    COND_FIELD_NUMBER: _ClassVar[int]
    BODY_FIELD_NUMBER: _ClassVar[int]
    CARRIED_SLOTS_FIELD_NUMBER: _ClassVar[int]
    INVARIANT_SLOTS_FIELD_NUMBER: _ClassVar[int]
    MAX_ITERATIONS_FIELD_NUMBER: _ClassVar[int]
    FIXED_ITERATIONS_FIELD_NUMBER: _ClassVar[int]
    LOWERING_FIELD_NUMBER: _ClassVar[int]
    SPECULATION_FIELD_NUMBER: _ClassVar[int]
    cond: FunctionSubgraph
    body: FunctionSubgraph
    carried_slots: _containers.RepeatedScalarFieldContainer[int]
    invariant_slots: _containers.RepeatedScalarFieldContainer[int]
    max_iterations: int
    fixed_iterations: int
    lowering: WhileLoopLowering
    speculation: WhileLoopSpeculationPlan
    def __init__(self, cond: _Optional[_Union[FunctionSubgraph, _Mapping[_Any, _Any]]] = ..., body: _Optional[_Union[FunctionSubgraph, _Mapping[_Any, _Any]]] = ..., carried_slots: _Optional[_Iterable[int]] = ..., invariant_slots: _Optional[_Iterable[int]] = ..., max_iterations: _Optional[int] = ..., fixed_iterations: _Optional[int] = ..., lowering: _Optional[_Union[WhileLoopLowering, str]] = ..., speculation: _Optional[_Union[WhileLoopSpeculationPlan, _Mapping[_Any, _Any]]] = ...) -> None: ...

class FunctionOp(_message.Message):
    __slots__ = ("op", "args", "kwargs", "unpack_outputs", "provenance_id", "while_loop")
    OP_FIELD_NUMBER: _ClassVar[int]
    ARGS_FIELD_NUMBER: _ClassVar[int]
    KWARGS_FIELD_NUMBER: _ClassVar[int]
    UNPACK_OUTPUTS_FIELD_NUMBER: _ClassVar[int]
    PROVENANCE_ID_FIELD_NUMBER: _ClassVar[int]
    WHILE_LOOP_FIELD_NUMBER: _ClassVar[int]
    op: str
    args: _containers.RepeatedCompositeFieldContainer[OpArg]
    kwargs: _containers.RepeatedCompositeFieldContainer[NamedOpArg]
    unpack_outputs: int
    provenance_id: int
    while_loop: WhileLoopOp
    def __init__(self, op: _Optional[str] = ..., args: _Optional[_Iterable[_Union[OpArg, _Mapping[_Any, _Any]]]] = ..., kwargs: _Optional[_Iterable[_Union[NamedOpArg, _Mapping[_Any, _Any]]]] = ..., unpack_outputs: _Optional[int] = ..., provenance_id: _Optional[int] = ..., while_loop: _Optional[_Union[WhileLoopOp, _Mapping[_Any, _Any]]] = ...) -> None: ...

class DefineFunctionRequest(_message.Message):
    __slots__ = ("session_id", "name", "num_inputs", "ops", "output_slots", "compile", "slot_meta", "provenance", "compile_mode", "bound_input_handles", "bound_input_tiers")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    NUM_INPUTS_FIELD_NUMBER: _ClassVar[int]
    OPS_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_SLOTS_FIELD_NUMBER: _ClassVar[int]
    COMPILE_FIELD_NUMBER: _ClassVar[int]
    SLOT_META_FIELD_NUMBER: _ClassVar[int]
    PROVENANCE_FIELD_NUMBER: _ClassVar[int]
    COMPILE_MODE_FIELD_NUMBER: _ClassVar[int]
    BOUND_INPUT_HANDLES_FIELD_NUMBER: _ClassVar[int]
    BOUND_INPUT_TIERS_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    name: str
    num_inputs: int
    ops: _containers.RepeatedCompositeFieldContainer[FunctionOp]
    output_slots: _containers.RepeatedScalarFieldContainer[int]
    compile: bool
    slot_meta: _containers.RepeatedCompositeFieldContainer[SlotMeta]
    provenance: FunctionProvenance
    compile_mode: str
    bound_input_handles: _containers.RepeatedScalarFieldContainer[int]
    bound_input_tiers: _containers.RepeatedScalarFieldContainer[BoundWeightTier]
    def __init__(self, session_id: _Optional[str] = ..., name: _Optional[str] = ..., num_inputs: _Optional[int] = ..., ops: _Optional[_Iterable[_Union[FunctionOp, _Mapping[_Any, _Any]]]] = ..., output_slots: _Optional[_Iterable[int]] = ..., compile: _Optional[bool] = ..., slot_meta: _Optional[_Iterable[_Union[SlotMeta, _Mapping[_Any, _Any]]]] = ..., provenance: _Optional[_Union[FunctionProvenance, _Mapping[_Any, _Any]]] = ..., compile_mode: _Optional[str] = ..., bound_input_handles: _Optional[_Iterable[int]] = ..., bound_input_tiers: _Optional[_Iterable[_Union[BoundWeightTier, str]]] = ...) -> None: ...

class DefineFunctionResponse(_message.Message):
    __slots__ = ("handle", "name", "num_inputs", "num_outputs")
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    NUM_INPUTS_FIELD_NUMBER: _ClassVar[int]
    NUM_OUTPUTS_FIELD_NUMBER: _ClassVar[int]
    handle: int
    name: str
    num_inputs: int
    num_outputs: int
    def __init__(self, handle: _Optional[int] = ..., name: _Optional[str] = ..., num_inputs: _Optional[int] = ..., num_outputs: _Optional[int] = ...) -> None: ...

class SpeculationRunStats(_message.Message):
    __slots__ = ("decode_steps", "drafted_by_position", "accepted_by_position", "base_step_count", "base_step_total_ms", "verify_step_count", "verify_step_total_ms", "draft_step_total_ms", "active_depth", "active_drafter")
    DECODE_STEPS_FIELD_NUMBER: _ClassVar[int]
    DRAFTED_BY_POSITION_FIELD_NUMBER: _ClassVar[int]
    ACCEPTED_BY_POSITION_FIELD_NUMBER: _ClassVar[int]
    BASE_STEP_COUNT_FIELD_NUMBER: _ClassVar[int]
    BASE_STEP_TOTAL_MS_FIELD_NUMBER: _ClassVar[int]
    VERIFY_STEP_COUNT_FIELD_NUMBER: _ClassVar[int]
    VERIFY_STEP_TOTAL_MS_FIELD_NUMBER: _ClassVar[int]
    DRAFT_STEP_TOTAL_MS_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_DEPTH_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_DRAFTER_FIELD_NUMBER: _ClassVar[int]
    decode_steps: int
    drafted_by_position: _containers.RepeatedScalarFieldContainer[int]
    accepted_by_position: _containers.RepeatedScalarFieldContainer[int]
    base_step_count: int
    base_step_total_ms: float
    verify_step_count: int
    verify_step_total_ms: float
    draft_step_total_ms: float
    active_depth: int
    active_drafter: SpeculationDrafter
    def __init__(self, decode_steps: _Optional[int] = ..., drafted_by_position: _Optional[_Iterable[int]] = ..., accepted_by_position: _Optional[_Iterable[int]] = ..., base_step_count: _Optional[int] = ..., base_step_total_ms: _Optional[float] = ..., verify_step_count: _Optional[int] = ..., verify_step_total_ms: _Optional[float] = ..., draft_step_total_ms: _Optional[float] = ..., active_depth: _Optional[int] = ..., active_drafter: _Optional[_Union[SpeculationDrafter, str]] = ...) -> None: ...

class CallFunctionRequest(_message.Message):
    __slots__ = ("session_id", "handle", "input_handles", "free_handles", "prefix_ops", "speculation_depth", "speculation_drafter")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    INPUT_HANDLES_FIELD_NUMBER: _ClassVar[int]
    FREE_HANDLES_FIELD_NUMBER: _ClassVar[int]
    PREFIX_OPS_FIELD_NUMBER: _ClassVar[int]
    SPECULATION_DEPTH_FIELD_NUMBER: _ClassVar[int]
    SPECULATION_DRAFTER_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    handle: int
    input_handles: _containers.RepeatedScalarFieldContainer[int]
    free_handles: _containers.RepeatedScalarFieldContainer[int]
    prefix_ops: _containers.RepeatedCompositeFieldContainer[BatchOp]
    speculation_depth: int
    speculation_drafter: SpeculationDrafter
    def __init__(self, session_id: _Optional[str] = ..., handle: _Optional[int] = ..., input_handles: _Optional[_Iterable[int]] = ..., free_handles: _Optional[_Iterable[int]] = ..., prefix_ops: _Optional[_Iterable[_Union[BatchOp, _Mapping[_Any, _Any]]]] = ..., speculation_depth: _Optional[int] = ..., speculation_drafter: _Optional[_Union[SpeculationDrafter, str]] = ...) -> None: ...

class CallFunctionResponse(_message.Message):
    __slots__ = ("outputs", "speculation")
    OUTPUTS_FIELD_NUMBER: _ClassVar[int]
    SPECULATION_FIELD_NUMBER: _ClassVar[int]
    outputs: _containers.RepeatedCompositeFieldContainer[TensorMeta]
    speculation: SpeculationRunStats
    def __init__(self, outputs: _Optional[_Iterable[_Union[TensorMeta, _Mapping[_Any, _Any]]]] = ..., speculation: _Optional[_Union[SpeculationRunStats, _Mapping[_Any, _Any]]] = ...) -> None: ...

class LoadCompiledFunctionRequest(_message.Message):
    __slots__ = ("session_id", "name", "model", "package_key")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    PACKAGE_KEY_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    name: str
    model: str
    package_key: str
    def __init__(self, session_id: _Optional[str] = ..., name: _Optional[str] = ..., model: _Optional[str] = ..., package_key: _Optional[str] = ...) -> None: ...

class LoadCompiledFunctionResponse(_message.Message):
    __slots__ = ("handle", "name", "num_inputs", "num_outputs")
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    NUM_INPUTS_FIELD_NUMBER: _ClassVar[int]
    NUM_OUTPUTS_FIELD_NUMBER: _ClassVar[int]
    handle: int
    name: str
    num_inputs: int
    num_outputs: int
    def __init__(self, handle: _Optional[int] = ..., name: _Optional[str] = ..., num_inputs: _Optional[int] = ..., num_outputs: _Optional[int] = ...) -> None: ...

class FreeFunctionsRequest(_message.Message):
    __slots__ = ("session_id", "handles")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    HANDLES_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    handles: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, session_id: _Optional[str] = ..., handles: _Optional[_Iterable[int]] = ...) -> None: ...

class FreeFunctionsResponse(_message.Message):
    __slots__ = ("freed_count",)
    FREED_COUNT_FIELD_NUMBER: _ClassVar[int]
    freed_count: int
    def __init__(self, freed_count: _Optional[int] = ...) -> None: ...

class WeightBlob(_message.Message):
    __slots__ = ("sha256", "filename")
    SHA256_FIELD_NUMBER: _ClassVar[int]
    FILENAME_FIELD_NUMBER: _ClassVar[int]
    sha256: str
    filename: str
    def __init__(self, sha256: _Optional[str] = ..., filename: _Optional[str] = ...) -> None: ...

class NamedTensorMeta(_message.Message):
    __slots__ = ("name", "tensor")
    NAME_FIELD_NUMBER: _ClassVar[int]
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    name: str
    tensor: TensorMeta
    def __init__(self, name: _Optional[str] = ..., tensor: _Optional[_Union[TensorMeta, _Mapping[_Any, _Any]]] = ...) -> None: ...

class FunctionInfo(_message.Message):
    __slots__ = ("handle", "name", "num_inputs", "num_outputs")
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    NUM_INPUTS_FIELD_NUMBER: _ClassVar[int]
    NUM_OUTPUTS_FIELD_NUMBER: _ClassVar[int]
    handle: int
    name: str
    num_inputs: int
    num_outputs: int
    def __init__(self, handle: _Optional[int] = ..., name: _Optional[str] = ..., num_inputs: _Optional[int] = ..., num_outputs: _Optional[int] = ...) -> None: ...

class LoadModelWeightsRequest(_message.Message):
    __slots__ = ("session_id", "artifact", "tensor_names", "blobs")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    TENSOR_NAMES_FIELD_NUMBER: _ClassVar[int]
    BLOBS_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    artifact: str
    tensor_names: _containers.RepeatedScalarFieldContainer[str]
    blobs: _containers.RepeatedCompositeFieldContainer[WeightBlob]
    def __init__(self, session_id: _Optional[str] = ..., artifact: _Optional[str] = ..., tensor_names: _Optional[_Iterable[str]] = ..., blobs: _Optional[_Iterable[_Union[WeightBlob, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class LoadModelWeightsResponse(_message.Message):
    __slots__ = ("weights",)
    WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    weights: _containers.RepeatedCompositeFieldContainer[NamedTensorMeta]
    def __init__(self, weights: _Optional[_Iterable[_Union[NamedTensorMeta, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class GetSessionStatsRequest(_message.Message):
    __slots__ = ("session_id",)
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    def __init__(self, session_id: _Optional[str] = ...) -> None: ...

class FunctionStatsInfo(_message.Message):
    __slots__ = ("handle", "name", "call_count", "total_ms", "mean_ms", "last_ms", "freed", "compile_ms", "warm_call_count", "warm_total_ms", "warm_mean_ms", "compile_status", "compile_backend", "compile_error", "speculation", "plan_variant", "plan_backoff_reason")
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    CALL_COUNT_FIELD_NUMBER: _ClassVar[int]
    TOTAL_MS_FIELD_NUMBER: _ClassVar[int]
    MEAN_MS_FIELD_NUMBER: _ClassVar[int]
    LAST_MS_FIELD_NUMBER: _ClassVar[int]
    FREED_FIELD_NUMBER: _ClassVar[int]
    COMPILE_MS_FIELD_NUMBER: _ClassVar[int]
    WARM_CALL_COUNT_FIELD_NUMBER: _ClassVar[int]
    WARM_TOTAL_MS_FIELD_NUMBER: _ClassVar[int]
    WARM_MEAN_MS_FIELD_NUMBER: _ClassVar[int]
    COMPILE_STATUS_FIELD_NUMBER: _ClassVar[int]
    COMPILE_BACKEND_FIELD_NUMBER: _ClassVar[int]
    COMPILE_ERROR_FIELD_NUMBER: _ClassVar[int]
    SPECULATION_FIELD_NUMBER: _ClassVar[int]
    PLAN_VARIANT_FIELD_NUMBER: _ClassVar[int]
    PLAN_BACKOFF_REASON_FIELD_NUMBER: _ClassVar[int]
    handle: int
    name: str
    call_count: int
    total_ms: float
    mean_ms: float
    last_ms: float
    freed: bool
    compile_ms: float
    warm_call_count: int
    warm_total_ms: float
    warm_mean_ms: float
    compile_status: FunctionCompileStatus
    compile_backend: str
    compile_error: str
    speculation: SpeculationRunStats
    plan_variant: str
    plan_backoff_reason: str
    def __init__(self, handle: _Optional[int] = ..., name: _Optional[str] = ..., call_count: _Optional[int] = ..., total_ms: _Optional[float] = ..., mean_ms: _Optional[float] = ..., last_ms: _Optional[float] = ..., freed: _Optional[bool] = ..., compile_ms: _Optional[float] = ..., warm_call_count: _Optional[int] = ..., warm_total_ms: _Optional[float] = ..., warm_mean_ms: _Optional[float] = ..., compile_status: _Optional[_Union[FunctionCompileStatus, str]] = ..., compile_backend: _Optional[str] = ..., compile_error: _Optional[str] = ..., speculation: _Optional[_Union[SpeculationRunStats, _Mapping[_Any, _Any]]] = ..., plan_variant: _Optional[str] = ..., plan_backoff_reason: _Optional[str] = ...) -> None: ...

class TierOccupancyInfo(_message.Message):
    __slots__ = ("tier", "handle_count", "bytes")
    TIER_FIELD_NUMBER: _ClassVar[int]
    HANDLE_COUNT_FIELD_NUMBER: _ClassVar[int]
    BYTES_FIELD_NUMBER: _ClassVar[int]
    tier: str
    handle_count: int
    bytes: int
    def __init__(self, tier: _Optional[str] = ..., handle_count: _Optional[int] = ..., bytes: _Optional[int] = ...) -> None: ...

class GetSessionStatsResponse(_message.Message):
    __slots__ = ("session_id", "device", "live_tensors", "live_functions", "tiers", "functions")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    LIVE_TENSORS_FIELD_NUMBER: _ClassVar[int]
    LIVE_FUNCTIONS_FIELD_NUMBER: _ClassVar[int]
    TIERS_FIELD_NUMBER: _ClassVar[int]
    FUNCTIONS_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    device: str
    live_tensors: int
    live_functions: int
    tiers: _containers.RepeatedCompositeFieldContainer[TierOccupancyInfo]
    functions: _containers.RepeatedCompositeFieldContainer[FunctionStatsInfo]
    def __init__(self, session_id: _Optional[str] = ..., device: _Optional[str] = ..., live_tensors: _Optional[int] = ..., live_functions: _Optional[int] = ..., tiers: _Optional[_Iterable[_Union[TierOccupancyInfo, _Mapping[_Any, _Any]]]] = ..., functions: _Optional[_Iterable[_Union[FunctionStatsInfo, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class MemoryTierInfo(_message.Message):
    __slots__ = ("tier", "used_bytes", "budget_bytes", "handle_count", "evictions", "faults")
    TIER_FIELD_NUMBER: _ClassVar[int]
    USED_BYTES_FIELD_NUMBER: _ClassVar[int]
    BUDGET_BYTES_FIELD_NUMBER: _ClassVar[int]
    HANDLE_COUNT_FIELD_NUMBER: _ClassVar[int]
    EVICTIONS_FIELD_NUMBER: _ClassVar[int]
    FAULTS_FIELD_NUMBER: _ClassVar[int]
    tier: MemoryTier
    used_bytes: int
    budget_bytes: int
    handle_count: int
    evictions: int
    faults: int
    def __init__(self, tier: _Optional[_Union[MemoryTier, str]] = ..., used_bytes: _Optional[int] = ..., budget_bytes: _Optional[int] = ..., handle_count: _Optional[int] = ..., evictions: _Optional[int] = ..., faults: _Optional[int] = ...) -> None: ...

class GetWorkerStatusRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class GetWorkerStatusResponse(_message.Message):
    __slots__ = ("device", "active_sessions", "shared_device_weights", "tiers")
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_SESSIONS_FIELD_NUMBER: _ClassVar[int]
    SHARED_DEVICE_WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    TIERS_FIELD_NUMBER: _ClassVar[int]
    device: str
    active_sessions: int
    shared_device_weights: int
    tiers: _containers.RepeatedCompositeFieldContainer[MemoryTierInfo]
    def __init__(self, device: _Optional[str] = ..., active_sessions: _Optional[int] = ..., shared_device_weights: _Optional[int] = ..., tiers: _Optional[_Iterable[_Union[MemoryTierInfo, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class NamedTensorHandle(_message.Message):
    __slots__ = ("name", "handle")
    NAME_FIELD_NUMBER: _ClassVar[int]
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    name: str
    handle: int
    def __init__(self, name: _Optional[str] = ..., handle: _Optional[int] = ...) -> None: ...

class ArtifactFile(_message.Message):
    __slots__ = ("path", "data")
    PATH_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    path: str
    data: bytes
    def __init__(self, path: _Optional[str] = ..., data: _Optional[bytes] = ...) -> None: ...

class ArtifactAnnotation(_message.Message):
    __slots__ = ("key", "value")
    KEY_FIELD_NUMBER: _ClassVar[int]
    VALUE_FIELD_NUMBER: _ClassVar[int]
    key: str
    value: str
    def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...

class SaveModelWeightsRequest(_message.Message):
    __slots__ = ("session_id", "artifact", "tensors", "weights_filename", "files", "safetensors_metadata", "annotations", "base_artifact")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    TENSORS_FIELD_NUMBER: _ClassVar[int]
    WEIGHTS_FILENAME_FIELD_NUMBER: _ClassVar[int]
    FILES_FIELD_NUMBER: _ClassVar[int]
    SAFETENSORS_METADATA_FIELD_NUMBER: _ClassVar[int]
    ANNOTATIONS_FIELD_NUMBER: _ClassVar[int]
    BASE_ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    artifact: str
    tensors: _containers.RepeatedCompositeFieldContainer[NamedTensorHandle]
    weights_filename: str
    files: _containers.RepeatedCompositeFieldContainer[ArtifactFile]
    safetensors_metadata: _containers.RepeatedCompositeFieldContainer[ArtifactAnnotation]
    annotations: _containers.RepeatedCompositeFieldContainer[ArtifactAnnotation]
    base_artifact: str
    def __init__(self, session_id: _Optional[str] = ..., artifact: _Optional[str] = ..., tensors: _Optional[_Iterable[_Union[NamedTensorHandle, _Mapping[_Any, _Any]]]] = ..., weights_filename: _Optional[str] = ..., files: _Optional[_Iterable[_Union[ArtifactFile, _Mapping[_Any, _Any]]]] = ..., safetensors_metadata: _Optional[_Iterable[_Union[ArtifactAnnotation, _Mapping[_Any, _Any]]]] = ..., annotations: _Optional[_Iterable[_Union[ArtifactAnnotation, _Mapping[_Any, _Any]]]] = ..., base_artifact: _Optional[str] = ...) -> None: ...

class SaveModelWeightsResponse(_message.Message):
    __slots__ = ("artifact", "digest", "commit", "tensor_count", "total_bytes", "weights_digest", "weights_bytes")
    ARTIFACT_FIELD_NUMBER: _ClassVar[int]
    DIGEST_FIELD_NUMBER: _ClassVar[int]
    COMMIT_FIELD_NUMBER: _ClassVar[int]
    TENSOR_COUNT_FIELD_NUMBER: _ClassVar[int]
    TOTAL_BYTES_FIELD_NUMBER: _ClassVar[int]
    WEIGHTS_DIGEST_FIELD_NUMBER: _ClassVar[int]
    WEIGHTS_BYTES_FIELD_NUMBER: _ClassVar[int]
    artifact: str
    digest: str
    commit: str
    tensor_count: int
    total_bytes: int
    weights_digest: str
    weights_bytes: int
    def __init__(self, artifact: _Optional[str] = ..., digest: _Optional[str] = ..., commit: _Optional[str] = ..., tensor_count: _Optional[int] = ..., total_bytes: _Optional[int] = ..., weights_digest: _Optional[str] = ..., weights_bytes: _Optional[int] = ...) -> None: ...

class ShardTensorRequest(_message.Message):
    __slots__ = ("session_id", "handle", "partition_spec")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    PARTITION_SPEC_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    handle: int
    partition_spec: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, session_id: _Optional[str] = ..., handle: _Optional[int] = ..., partition_spec: _Optional[_Iterable[str]] = ...) -> None: ...

class ShardTensorResponse(_message.Message):
    __slots__ = ("tensor",)
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    tensor: TensorMeta
    def __init__(self, tensor: _Optional[_Union[TensorMeta, _Mapping[_Any, _Any]]] = ...) -> None: ...

class StreamOpen(_message.Message):
    __slots__ = ("session_id",)
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    def __init__(self, session_id: _Optional[str] = ...) -> None: ...

class StreamInternOp(_message.Message):
    __slots__ = ("op_id", "op_name")
    OP_ID_FIELD_NUMBER: _ClassVar[int]
    OP_NAME_FIELD_NUMBER: _ClassVar[int]
    op_id: int
    op_name: str
    def __init__(self, op_id: _Optional[int] = ..., op_name: _Optional[str] = ...) -> None: ...

class StreamPutTensor(_message.Message):
    __slots__ = ("handle", "shape", "dtype", "data", "partition_spec")
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    PARTITION_SPEC_FIELD_NUMBER: _ClassVar[int]
    handle: int
    shape: _containers.RepeatedScalarFieldContainer[int]
    dtype: str
    data: bytes
    partition_spec: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, handle: _Optional[int] = ..., shape: _Optional[_Iterable[int]] = ..., dtype: _Optional[str] = ..., data: _Optional[bytes] = ..., partition_spec: _Optional[_Iterable[str]] = ...) -> None: ...

class StreamRunOp(_message.Message):
    __slots__ = ("op_id", "op", "args", "kwargs", "output_handles", "free_handles")
    OP_ID_FIELD_NUMBER: _ClassVar[int]
    OP_FIELD_NUMBER: _ClassVar[int]
    ARGS_FIELD_NUMBER: _ClassVar[int]
    KWARGS_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_HANDLES_FIELD_NUMBER: _ClassVar[int]
    FREE_HANDLES_FIELD_NUMBER: _ClassVar[int]
    op_id: int
    op: str
    args: _containers.RepeatedCompositeFieldContainer[OpArg]
    kwargs: _containers.RepeatedCompositeFieldContainer[NamedOpArg]
    output_handles: _containers.RepeatedScalarFieldContainer[int]
    free_handles: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, op_id: _Optional[int] = ..., op: _Optional[str] = ..., args: _Optional[_Iterable[_Union[OpArg, _Mapping[_Any, _Any]]]] = ..., kwargs: _Optional[_Iterable[_Union[NamedOpArg, _Mapping[_Any, _Any]]]] = ..., output_handles: _Optional[_Iterable[int]] = ..., free_handles: _Optional[_Iterable[int]] = ...) -> None: ...

class StreamRunOpsBatch(_message.Message):
    __slots__ = ("ops", "free_handles")
    OPS_FIELD_NUMBER: _ClassVar[int]
    FREE_HANDLES_FIELD_NUMBER: _ClassVar[int]
    ops: _containers.RepeatedCompositeFieldContainer[StreamRunOp]
    free_handles: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, ops: _Optional[_Iterable[_Union[StreamRunOp, _Mapping[_Any, _Any]]]] = ..., free_handles: _Optional[_Iterable[int]] = ...) -> None: ...

class StreamFreeHandles(_message.Message):
    __slots__ = ("handles",)
    HANDLES_FIELD_NUMBER: _ClassVar[int]
    handles: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, handles: _Optional[_Iterable[int]] = ...) -> None: ...

class StreamCallFunction(_message.Message):
    __slots__ = ("function_handle", "input_handles", "output_handles", "free_handles", "speculation_depth", "speculation_drafter")
    FUNCTION_HANDLE_FIELD_NUMBER: _ClassVar[int]
    INPUT_HANDLES_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_HANDLES_FIELD_NUMBER: _ClassVar[int]
    FREE_HANDLES_FIELD_NUMBER: _ClassVar[int]
    SPECULATION_DEPTH_FIELD_NUMBER: _ClassVar[int]
    SPECULATION_DRAFTER_FIELD_NUMBER: _ClassVar[int]
    function_handle: int
    input_handles: _containers.RepeatedScalarFieldContainer[int]
    output_handles: _containers.RepeatedScalarFieldContainer[int]
    free_handles: _containers.RepeatedScalarFieldContainer[int]
    speculation_depth: int
    speculation_drafter: SpeculationDrafter
    def __init__(self, function_handle: _Optional[int] = ..., input_handles: _Optional[_Iterable[int]] = ..., output_handles: _Optional[_Iterable[int]] = ..., free_handles: _Optional[_Iterable[int]] = ..., speculation_depth: _Optional[int] = ..., speculation_drafter: _Optional[_Union[SpeculationDrafter, str]] = ...) -> None: ...

class StreamGetTensor(_message.Message):
    __slots__ = ("request_id", "handle")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    request_id: int
    handle: int
    def __init__(self, request_id: _Optional[int] = ..., handle: _Optional[int] = ...) -> None: ...

class StreamSync(_message.Message):
    __slots__ = ("request_id", "wait")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    WAIT_FIELD_NUMBER: _ClassVar[int]
    request_id: int
    wait: bool
    def __init__(self, request_id: _Optional[int] = ..., wait: _Optional[bool] = ...) -> None: ...

class StreamRequest(_message.Message):
    __slots__ = ("open_stream", "intern_op", "put_tensor", "run_op", "run_ops_batch", "free_handles", "call_function", "get_tensor", "sync")
    OPEN_STREAM_FIELD_NUMBER: _ClassVar[int]
    INTERN_OP_FIELD_NUMBER: _ClassVar[int]
    PUT_TENSOR_FIELD_NUMBER: _ClassVar[int]
    RUN_OP_FIELD_NUMBER: _ClassVar[int]
    RUN_OPS_BATCH_FIELD_NUMBER: _ClassVar[int]
    FREE_HANDLES_FIELD_NUMBER: _ClassVar[int]
    CALL_FUNCTION_FIELD_NUMBER: _ClassVar[int]
    GET_TENSOR_FIELD_NUMBER: _ClassVar[int]
    SYNC_FIELD_NUMBER: _ClassVar[int]
    open_stream: StreamOpen
    intern_op: StreamInternOp
    put_tensor: StreamPutTensor
    run_op: StreamRunOp
    run_ops_batch: StreamRunOpsBatch
    free_handles: StreamFreeHandles
    call_function: StreamCallFunction
    get_tensor: StreamGetTensor
    sync: StreamSync
    def __init__(self, open_stream: _Optional[_Union[StreamOpen, _Mapping[_Any, _Any]]] = ..., intern_op: _Optional[_Union[StreamInternOp, _Mapping[_Any, _Any]]] = ..., put_tensor: _Optional[_Union[StreamPutTensor, _Mapping[_Any, _Any]]] = ..., run_op: _Optional[_Union[StreamRunOp, _Mapping[_Any, _Any]]] = ..., run_ops_batch: _Optional[_Union[StreamRunOpsBatch, _Mapping[_Any, _Any]]] = ..., free_handles: _Optional[_Union[StreamFreeHandles, _Mapping[_Any, _Any]]] = ..., call_function: _Optional[_Union[StreamCallFunction, _Mapping[_Any, _Any]]] = ..., get_tensor: _Optional[_Union[StreamGetTensor, _Mapping[_Any, _Any]]] = ..., sync: _Optional[_Union[StreamSync, _Mapping[_Any, _Any]]] = ...) -> None: ...

class StreamOpened(_message.Message):
    __slots__ = ("session_id", "device")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    device: str
    def __init__(self, session_id: _Optional[str] = ..., device: _Optional[str] = ...) -> None: ...

class FunctionSpeculationUpdate(_message.Message):
    __slots__ = ("function_handle", "stats")
    FUNCTION_HANDLE_FIELD_NUMBER: _ClassVar[int]
    STATS_FIELD_NUMBER: _ClassVar[int]
    function_handle: int
    stats: SpeculationRunStats
    def __init__(self, function_handle: _Optional[int] = ..., stats: _Optional[_Union[SpeculationRunStats, _Mapping[_Any, _Any]]] = ...) -> None: ...

class StreamGetTensorReply(_message.Message):
    __slots__ = ("request_id", "tensor", "data", "speculation_updates")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    SPECULATION_UPDATES_FIELD_NUMBER: _ClassVar[int]
    request_id: int
    tensor: TensorMeta
    data: bytes
    speculation_updates: _containers.RepeatedCompositeFieldContainer[FunctionSpeculationUpdate]
    def __init__(self, request_id: _Optional[int] = ..., tensor: _Optional[_Union[TensorMeta, _Mapping[_Any, _Any]]] = ..., data: _Optional[bytes] = ..., speculation_updates: _Optional[_Iterable[_Union[FunctionSpeculationUpdate, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class StreamSyncReply(_message.Message):
    __slots__ = ("request_id", "speculation_updates")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    SPECULATION_UPDATES_FIELD_NUMBER: _ClassVar[int]
    request_id: int
    speculation_updates: _containers.RepeatedCompositeFieldContainer[FunctionSpeculationUpdate]
    def __init__(self, request_id: _Optional[int] = ..., speculation_updates: _Optional[_Iterable[_Union[FunctionSpeculationUpdate, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class StreamErrorReply(_message.Message):
    __slots__ = ("request_id", "frame_index", "code", "message")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    FRAME_INDEX_FIELD_NUMBER: _ClassVar[int]
    CODE_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    request_id: int
    frame_index: int
    code: int
    message: str
    def __init__(self, request_id: _Optional[int] = ..., frame_index: _Optional[int] = ..., code: _Optional[int] = ..., message: _Optional[str] = ...) -> None: ...

class StreamResponse(_message.Message):
    __slots__ = ("stream_opened", "get_tensor_reply", "sync_reply", "error_reply")
    STREAM_OPENED_FIELD_NUMBER: _ClassVar[int]
    GET_TENSOR_REPLY_FIELD_NUMBER: _ClassVar[int]
    SYNC_REPLY_FIELD_NUMBER: _ClassVar[int]
    ERROR_REPLY_FIELD_NUMBER: _ClassVar[int]
    stream_opened: StreamOpened
    get_tensor_reply: StreamGetTensorReply
    sync_reply: StreamSyncReply
    error_reply: StreamErrorReply
    def __init__(self, stream_opened: _Optional[_Union[StreamOpened, _Mapping[_Any, _Any]]] = ..., get_tensor_reply: _Optional[_Union[StreamGetTensorReply, _Mapping[_Any, _Any]]] = ..., sync_reply: _Optional[_Union[StreamSyncReply, _Mapping[_Any, _Any]]] = ..., error_reply: _Optional[_Union[StreamErrorReply, _Mapping[_Any, _Any]]] = ...) -> None: ...

class FunctionRewriteRuleInfo(_message.Message):
    __slots__ = ("rule", "applied_count")
    RULE_FIELD_NUMBER: _ClassVar[int]
    APPLIED_COUNT_FIELD_NUMBER: _ClassVar[int]
    rule: str
    applied_count: int
    def __init__(self, rule: _Optional[str] = ..., applied_count: _Optional[int] = ...) -> None: ...

class FunctionTraceArtifact(_message.Message):
    __slots__ = ("session_id", "function_handle", "name", "device", "hardware", "device_properties", "compile", "compile_mode", "pre_rewrite", "post_rewrite", "rewrites", "stats", "captured_at", "stats_updated_at")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    FUNCTION_HANDLE_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    HARDWARE_FIELD_NUMBER: _ClassVar[int]
    DEVICE_PROPERTIES_FIELD_NUMBER: _ClassVar[int]
    COMPILE_FIELD_NUMBER: _ClassVar[int]
    COMPILE_MODE_FIELD_NUMBER: _ClassVar[int]
    PRE_REWRITE_FIELD_NUMBER: _ClassVar[int]
    POST_REWRITE_FIELD_NUMBER: _ClassVar[int]
    REWRITES_FIELD_NUMBER: _ClassVar[int]
    STATS_FIELD_NUMBER: _ClassVar[int]
    CAPTURED_AT_FIELD_NUMBER: _ClassVar[int]
    STATS_UPDATED_AT_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    function_handle: int
    name: str
    device: str
    hardware: str
    device_properties: DeviceProperties
    compile: bool
    compile_mode: str
    pre_rewrite: DefineFunctionRequest
    post_rewrite: DefineFunctionRequest
    rewrites: _containers.RepeatedCompositeFieldContainer[FunctionRewriteRuleInfo]
    stats: FunctionStatsInfo
    captured_at: str
    stats_updated_at: str
    def __init__(self, session_id: _Optional[str] = ..., function_handle: _Optional[int] = ..., name: _Optional[str] = ..., device: _Optional[str] = ..., hardware: _Optional[str] = ..., device_properties: _Optional[_Union[DeviceProperties, _Mapping[_Any, _Any]]] = ..., compile: _Optional[bool] = ..., compile_mode: _Optional[str] = ..., pre_rewrite: _Optional[_Union[DefineFunctionRequest, _Mapping[_Any, _Any]]] = ..., post_rewrite: _Optional[_Union[DefineFunctionRequest, _Mapping[_Any, _Any]]] = ..., rewrites: _Optional[_Iterable[_Union[FunctionRewriteRuleInfo, _Mapping[_Any, _Any]]]] = ..., stats: _Optional[_Union[FunctionStatsInfo, _Mapping[_Any, _Any]]] = ..., captured_at: _Optional[str] = ..., stats_updated_at: _Optional[str] = ...) -> None: ...
