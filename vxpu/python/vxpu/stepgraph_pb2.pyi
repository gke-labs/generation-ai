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

class Answer(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ANSWER_UNSPECIFIED: _ClassVar[Answer]
    ANSWER_CPU: _ClassVar[Answer]
    ANSWER_GPU_POOL: _ClassVar[Answer]
    ANSWER_PEER_GPU: _ClassVar[Answer]
    ANSWER_REMOTE: _ClassVar[Answer]

class Execution(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    EXECUTION_UNSPECIFIED: _ClassVar[Execution]
    EXECUTION_GRAPH: _ClassVar[Execution]
    EXECUTION_EXCHANGE: _ClassVar[Execution]

class Stream(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    STREAM_UNSPECIFIED: _ClassVar[Stream]
    STREAM_MAIN: _ClassVar[Stream]
    STREAM_PARALLEL: _ClassVar[Stream]
ANSWER_UNSPECIFIED: Answer
ANSWER_CPU: Answer
ANSWER_GPU_POOL: Answer
ANSWER_PEER_GPU: Answer
ANSWER_REMOTE: Answer
EXECUTION_UNSPECIFIED: Execution
EXECUTION_GRAPH: Execution
EXECUTION_EXCHANGE: Execution
STREAM_UNSPECIFIED: Stream
STREAM_MAIN: Stream
STREAM_PARALLEL: Stream

class StepGraphDescription(_message.Message):
    __slots__ = ("nodes", "inputs", "outputs", "host_mappings")
    NODES_FIELD_NUMBER: _ClassVar[int]
    INPUTS_FIELD_NUMBER: _ClassVar[int]
    OUTPUTS_FIELD_NUMBER: _ClassVar[int]
    HOST_MAPPINGS_FIELD_NUMBER: _ClassVar[int]
    nodes: _containers.RepeatedCompositeFieldContainer[StepNode]
    inputs: _containers.RepeatedScalarFieldContainer[str]
    outputs: _containers.RepeatedCompositeFieldContainer[ValueRef]
    host_mappings: _containers.RepeatedCompositeFieldContainer[HostMapping]
    def __init__(self, nodes: _Optional[_Iterable[_Union[StepNode, _Mapping[_Any, _Any]]]] = ..., inputs: _Optional[_Iterable[str]] = ..., outputs: _Optional[_Iterable[_Union[ValueRef, _Mapping[_Any, _Any]]]] = ..., host_mappings: _Optional[_Iterable[_Union[HostMapping, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class HostMapping(_message.Message):
    __slots__ = ("name", "file_backed")
    NAME_FIELD_NUMBER: _ClassVar[int]
    FILE_BACKED_FIELD_NUMBER: _ClassVar[int]
    name: str
    file_backed: bool
    def __init__(self, name: _Optional[str] = ..., file_backed: _Optional[bool] = ...) -> None: ...

class StepNode(_message.Message):
    __slots__ = ("name", "kind", "layers", "reads", "writes", "host", "execution", "answer")
    NAME_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    LAYERS_FIELD_NUMBER: _ClassVar[int]
    READS_FIELD_NUMBER: _ClassVar[int]
    WRITES_FIELD_NUMBER: _ClassVar[int]
    HOST_FIELD_NUMBER: _ClassVar[int]
    EXECUTION_FIELD_NUMBER: _ClassVar[int]
    ANSWER_FIELD_NUMBER: _ClassVar[int]
    name: str
    kind: str
    layers: _containers.RepeatedScalarFieldContainer[int]
    reads: _containers.RepeatedCompositeFieldContainer[ValueRef]
    writes: _containers.RepeatedScalarFieldContainer[str]
    host: HostCall
    execution: Execution
    answer: Answer
    def __init__(self, name: _Optional[str] = ..., kind: _Optional[str] = ..., layers: _Optional[_Iterable[int]] = ..., reads: _Optional[_Iterable[_Union[ValueRef, _Mapping[_Any, _Any]]]] = ..., writes: _Optional[_Iterable[str]] = ..., host: _Optional[_Union[HostCall, _Mapping[_Any, _Any]]] = ..., execution: _Optional[_Union[Execution, str]] = ..., answer: _Optional[_Union[Answer, str]] = ...) -> None: ...

class HostCall(_message.Message):
    __slots__ = ("collection", "index")
    COLLECTION_FIELD_NUMBER: _ClassVar[int]
    INDEX_FIELD_NUMBER: _ClassVar[int]
    collection: str
    index: int
    def __init__(self, collection: _Optional[str] = ..., index: _Optional[int] = ...) -> None: ...

class EdgeRef(_message.Message):
    __slots__ = ("node", "index")
    NODE_FIELD_NUMBER: _ClassVar[int]
    INDEX_FIELD_NUMBER: _ClassVar[int]
    node: str
    index: int
    def __init__(self, node: _Optional[str] = ..., index: _Optional[int] = ...) -> None: ...

class ValueRef(_message.Message):
    __slots__ = ("input", "resident", "edge", "host_mapping")
    INPUT_FIELD_NUMBER: _ClassVar[int]
    RESIDENT_FIELD_NUMBER: _ClassVar[int]
    EDGE_FIELD_NUMBER: _ClassVar[int]
    HOST_MAPPING_FIELD_NUMBER: _ClassVar[int]
    input: str
    resident: str
    edge: EdgeRef
    host_mapping: str
    def __init__(self, input: _Optional[str] = ..., resident: _Optional[str] = ..., edge: _Optional[_Union[EdgeRef, _Mapping[_Any, _Any]]] = ..., host_mapping: _Optional[str] = ...) -> None: ...

class StepPlan(_message.Message):
    __slots__ = ("nodes", "release_host_mappings", "stats")
    NODES_FIELD_NUMBER: _ClassVar[int]
    RELEASE_HOST_MAPPINGS_FIELD_NUMBER: _ClassVar[int]
    STATS_FIELD_NUMBER: _ClassVar[int]
    nodes: _containers.RepeatedCompositeFieldContainer[NodePlan]
    release_host_mappings: _containers.RepeatedScalarFieldContainer[str]
    stats: StepPlanExecutionStats
    def __init__(self, nodes: _Optional[_Iterable[_Union[NodePlan, _Mapping[_Any, _Any]]]] = ..., release_host_mappings: _Optional[_Iterable[str]] = ..., stats: _Optional[_Union[StepPlanExecutionStats, _Mapping[_Any, _Any]]] = ...) -> None: ...

class HostMappingReleaseStats(_message.Message):
    __slots__ = ("mapping", "bytes_before", "bytes_after", "errno")
    MAPPING_FIELD_NUMBER: _ClassVar[int]
    BYTES_BEFORE_FIELD_NUMBER: _ClassVar[int]
    BYTES_AFTER_FIELD_NUMBER: _ClassVar[int]
    ERRNO_FIELD_NUMBER: _ClassVar[int]
    mapping: str
    bytes_before: int
    bytes_after: int
    errno: int
    def __init__(self, mapping: _Optional[str] = ..., bytes_before: _Optional[int] = ..., bytes_after: _Optional[int] = ..., errno: _Optional[int] = ...) -> None: ...

class StepPlanExecutionStats(_message.Message):
    __slots__ = ("host_mappings",)
    HOST_MAPPINGS_FIELD_NUMBER: _ClassVar[int]
    host_mappings: _containers.RepeatedCompositeFieldContainer[HostMappingReleaseStats]
    def __init__(self, host_mappings: _Optional[_Iterable[_Union[HostMappingReleaseStats, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class NodeExecutionStats(_message.Message):
    __slots__ = ("device_time_ms", "sample_count")
    DEVICE_TIME_MS_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_COUNT_FIELD_NUMBER: _ClassVar[int]
    device_time_ms: float
    sample_count: int
    def __init__(self, device_time_ms: _Optional[float] = ..., sample_count: _Optional[int] = ...) -> None: ...

class NodePlan(_message.Message):
    __slots__ = ("name", "stream", "waits", "stats")
    NAME_FIELD_NUMBER: _ClassVar[int]
    STREAM_FIELD_NUMBER: _ClassVar[int]
    WAITS_FIELD_NUMBER: _ClassVar[int]
    STATS_FIELD_NUMBER: _ClassVar[int]
    name: str
    stream: Stream
    waits: _containers.RepeatedScalarFieldContainer[str]
    stats: NodeExecutionStats
    def __init__(self, name: _Optional[str] = ..., stream: _Optional[_Union[Stream, str]] = ..., waits: _Optional[_Iterable[str]] = ..., stats: _Optional[_Union[NodeExecutionStats, _Mapping[_Any, _Any]]] = ...) -> None: ...

class StepGraphBox(_message.Message):
    __slots__ = ("x", "y", "width", "height")
    X_FIELD_NUMBER: _ClassVar[int]
    Y_FIELD_NUMBER: _ClassVar[int]
    WIDTH_FIELD_NUMBER: _ClassVar[int]
    HEIGHT_FIELD_NUMBER: _ClassVar[int]
    x: float
    y: float
    width: float
    height: float
    def __init__(self, x: _Optional[float] = ..., y: _Optional[float] = ..., width: _Optional[float] = ..., height: _Optional[float] = ...) -> None: ...

class StepGraphPoint(_message.Message):
    __slots__ = ("x", "y")
    X_FIELD_NUMBER: _ClassVar[int]
    Y_FIELD_NUMBER: _ClassVar[int]
    x: float
    y: float
    def __init__(self, x: _Optional[float] = ..., y: _Optional[float] = ...) -> None: ...

class StepGraphNode(_message.Message):
    __slots__ = ("name", "stream", "waits", "kind", "execution", "answer", "depth", "measured_time_ms", "box")
    NAME_FIELD_NUMBER: _ClassVar[int]
    STREAM_FIELD_NUMBER: _ClassVar[int]
    WAITS_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    EXECUTION_FIELD_NUMBER: _ClassVar[int]
    ANSWER_FIELD_NUMBER: _ClassVar[int]
    DEPTH_FIELD_NUMBER: _ClassVar[int]
    MEASURED_TIME_MS_FIELD_NUMBER: _ClassVar[int]
    BOX_FIELD_NUMBER: _ClassVar[int]
    name: str
    stream: Stream
    waits: _containers.RepeatedScalarFieldContainer[str]
    kind: str
    execution: Execution
    answer: Answer
    depth: int
    measured_time_ms: float
    box: StepGraphBox
    def __init__(self, name: _Optional[str] = ..., stream: _Optional[_Union[Stream, str]] = ..., waits: _Optional[_Iterable[str]] = ..., kind: _Optional[str] = ..., execution: _Optional[_Union[Execution, str]] = ..., answer: _Optional[_Union[Answer, str]] = ..., depth: _Optional[int] = ..., measured_time_ms: _Optional[float] = ..., box: _Optional[_Union[StepGraphBox, _Mapping[_Any, _Any]]] = ...) -> None: ...

class StepGraphEdge(_message.Message):
    __slots__ = ("to", "crosses_cards", "crosses_streams", "path", "points")
    FROM_FIELD_NUMBER: _ClassVar[int]
    TO_FIELD_NUMBER: _ClassVar[int]
    CROSSES_CARDS_FIELD_NUMBER: _ClassVar[int]
    CROSSES_STREAMS_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    POINTS_FIELD_NUMBER: _ClassVar[int]
    to: str
    crosses_cards: bool
    crosses_streams: bool
    path: str
    points: _containers.RepeatedCompositeFieldContainer[StepGraphPoint]
    def __init__(self, to: _Optional[str] = ..., crosses_cards: _Optional[bool] = ..., crosses_streams: _Optional[bool] = ..., path: _Optional[str] = ..., points: _Optional[_Iterable[_Union[StepGraphPoint, _Mapping[_Any, _Any]]]] = ..., **kwargs) -> None: ...

class StepGraphLayer(_message.Message):
    __slots__ = ("depth", "node_names", "y")
    DEPTH_FIELD_NUMBER: _ClassVar[int]
    NODE_NAMES_FIELD_NUMBER: _ClassVar[int]
    Y_FIELD_NUMBER: _ClassVar[int]
    depth: int
    node_names: _containers.RepeatedScalarFieldContainer[str]
    y: float
    def __init__(self, depth: _Optional[int] = ..., node_names: _Optional[_Iterable[str]] = ..., y: _Optional[float] = ...) -> None: ...

class StepStreamGroup(_message.Message):
    __slots__ = ("stream", "node_names", "x", "width")
    STREAM_FIELD_NUMBER: _ClassVar[int]
    NODE_NAMES_FIELD_NUMBER: _ClassVar[int]
    X_FIELD_NUMBER: _ClassVar[int]
    WIDTH_FIELD_NUMBER: _ClassVar[int]
    stream: Stream
    node_names: _containers.RepeatedScalarFieldContainer[str]
    x: float
    width: float
    def __init__(self, stream: _Optional[_Union[Stream, str]] = ..., node_names: _Optional[_Iterable[str]] = ..., x: _Optional[float] = ..., width: _Optional[float] = ...) -> None: ...

class UnmatchedWait(_message.Message):
    __slots__ = ("node", "target")
    NODE_FIELD_NUMBER: _ClassVar[int]
    TARGET_FIELD_NUMBER: _ClassVar[int]
    node: str
    target: str
    def __init__(self, node: _Optional[str] = ..., target: _Optional[str] = ...) -> None: ...

class StepPlanGraph(_message.Message):
    __slots__ = ("nodes", "layers", "streams", "edges", "total_waits", "total_crossings", "measured_nodes", "total_measured_time_ms", "unmatched_waits", "unmatched_nodes", "width", "height", "edge_crossings")
    NODES_FIELD_NUMBER: _ClassVar[int]
    LAYERS_FIELD_NUMBER: _ClassVar[int]
    STREAMS_FIELD_NUMBER: _ClassVar[int]
    EDGES_FIELD_NUMBER: _ClassVar[int]
    TOTAL_WAITS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_CROSSINGS_FIELD_NUMBER: _ClassVar[int]
    MEASURED_NODES_FIELD_NUMBER: _ClassVar[int]
    TOTAL_MEASURED_TIME_MS_FIELD_NUMBER: _ClassVar[int]
    UNMATCHED_WAITS_FIELD_NUMBER: _ClassVar[int]
    UNMATCHED_NODES_FIELD_NUMBER: _ClassVar[int]
    WIDTH_FIELD_NUMBER: _ClassVar[int]
    HEIGHT_FIELD_NUMBER: _ClassVar[int]
    EDGE_CROSSINGS_FIELD_NUMBER: _ClassVar[int]
    nodes: _containers.RepeatedCompositeFieldContainer[StepGraphNode]
    layers: _containers.RepeatedCompositeFieldContainer[StepGraphLayer]
    streams: _containers.RepeatedCompositeFieldContainer[StepStreamGroup]
    edges: _containers.RepeatedCompositeFieldContainer[StepGraphEdge]
    total_waits: int
    total_crossings: int
    measured_nodes: int
    total_measured_time_ms: float
    unmatched_waits: _containers.RepeatedCompositeFieldContainer[UnmatchedWait]
    unmatched_nodes: _containers.RepeatedScalarFieldContainer[str]
    width: float
    height: float
    edge_crossings: int
    def __init__(self, nodes: _Optional[_Iterable[_Union[StepGraphNode, _Mapping[_Any, _Any]]]] = ..., layers: _Optional[_Iterable[_Union[StepGraphLayer, _Mapping[_Any, _Any]]]] = ..., streams: _Optional[_Iterable[_Union[StepStreamGroup, _Mapping[_Any, _Any]]]] = ..., edges: _Optional[_Iterable[_Union[StepGraphEdge, _Mapping[_Any, _Any]]]] = ..., total_waits: _Optional[int] = ..., total_crossings: _Optional[int] = ..., measured_nodes: _Optional[int] = ..., total_measured_time_ms: _Optional[float] = ..., unmatched_waits: _Optional[_Iterable[_Union[UnmatchedWait, _Mapping[_Any, _Any]]]] = ..., unmatched_nodes: _Optional[_Iterable[str]] = ..., width: _Optional[float] = ..., height: _Optional[float] = ..., edge_crossings: _Optional[int] = ...) -> None: ...
