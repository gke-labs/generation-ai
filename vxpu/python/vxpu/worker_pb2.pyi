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
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class TensorMeta(_message.Message):
    __slots__ = ("handle", "shape", "dtype", "stride")
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    STRIDE_FIELD_NUMBER: _ClassVar[int]
    handle: int
    shape: _containers.RepeatedScalarFieldContainer[int]
    dtype: str
    stride: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, handle: _Optional[int] = ..., shape: _Optional[_Iterable[int]] = ..., dtype: _Optional[str] = ..., stride: _Optional[_Iterable[int]] = ...) -> None: ...

class CreateSessionRequest(_message.Message):
    __slots__ = ("device",)
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    device: str
    def __init__(self, device: _Optional[str] = ...) -> None: ...

class CreateSessionResponse(_message.Message):
    __slots__ = ("session_id", "device")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    device: str
    def __init__(self, session_id: _Optional[str] = ..., device: _Optional[str] = ...) -> None: ...

class CloseSessionRequest(_message.Message):
    __slots__ = ("session_id",)
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    def __init__(self, session_id: _Optional[str] = ...) -> None: ...

class CloseSessionResponse(_message.Message):
    __slots__ = ("freed_tensors",)
    FREED_TENSORS_FIELD_NUMBER: _ClassVar[int]
    freed_tensors: int
    def __init__(self, freed_tensors: _Optional[int] = ...) -> None: ...

class PutTensorRequest(_message.Message):
    __slots__ = ("session_id", "shape", "dtype", "data")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    shape: _containers.RepeatedScalarFieldContainer[int]
    dtype: str
    data: bytes
    def __init__(self, session_id: _Optional[str] = ..., shape: _Optional[_Iterable[int]] = ..., dtype: _Optional[str] = ..., data: _Optional[bytes] = ...) -> None: ...

class PutTensorResponse(_message.Message):
    __slots__ = ("tensor",)
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    tensor: TensorMeta
    def __init__(self, tensor: _Optional[_Union[TensorMeta, _Mapping]] = ...) -> None: ...

class GetTensorRequest(_message.Message):
    __slots__ = ("session_id", "handle")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    handle: int
    def __init__(self, session_id: _Optional[str] = ..., handle: _Optional[int] = ...) -> None: ...

class GetTensorResponse(_message.Message):
    __slots__ = ("tensor", "data")
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    tensor: TensorMeta
    data: bytes
    def __init__(self, tensor: _Optional[_Union[TensorMeta, _Mapping]] = ..., data: _Optional[bytes] = ...) -> None: ...

class OpArg(_message.Message):
    __slots__ = ("tensor_handle", "bool_val", "int_val", "float_val", "string_val", "none_val", "dtype_val", "device_val", "memory_format_val", "layout_val", "sequence_val")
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
    def __init__(self, tensor_handle: _Optional[int] = ..., bool_val: _Optional[bool] = ..., int_val: _Optional[int] = ..., float_val: _Optional[float] = ..., string_val: _Optional[str] = ..., none_val: _Optional[bool] = ..., dtype_val: _Optional[str] = ..., device_val: _Optional[str] = ..., memory_format_val: _Optional[str] = ..., layout_val: _Optional[str] = ..., sequence_val: _Optional[_Union[OpArgList, _Mapping]] = ...) -> None: ...

class OpArgList(_message.Message):
    __slots__ = ("items", "is_tuple")
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    IS_TUPLE_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[OpArg]
    is_tuple: bool
    def __init__(self, items: _Optional[_Iterable[_Union[OpArg, _Mapping]]] = ..., is_tuple: _Optional[bool] = ...) -> None: ...

class NamedOpArg(_message.Message):
    __slots__ = ("name", "value")
    NAME_FIELD_NUMBER: _ClassVar[int]
    VALUE_FIELD_NUMBER: _ClassVar[int]
    name: str
    value: OpArg
    def __init__(self, name: _Optional[str] = ..., value: _Optional[_Union[OpArg, _Mapping]] = ...) -> None: ...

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
    def __init__(self, session_id: _Optional[str] = ..., op: _Optional[str] = ..., args: _Optional[_Iterable[_Union[OpArg, _Mapping]]] = ..., kwargs: _Optional[_Iterable[_Union[NamedOpArg, _Mapping]]] = ..., free_handles: _Optional[_Iterable[int]] = ...) -> None: ...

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
    def __init__(self, tensor: _Optional[_Union[TensorMeta, _Mapping]] = ..., bool_val: _Optional[bool] = ..., int_val: _Optional[int] = ..., float_val: _Optional[float] = ..., string_val: _Optional[str] = ..., none_val: _Optional[bool] = ..., sequence_val: _Optional[_Union[OpResultList, _Mapping]] = ...) -> None: ...

class OpResultList(_message.Message):
    __slots__ = ("items", "is_tuple")
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    IS_TUPLE_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[OpResult]
    is_tuple: bool
    def __init__(self, items: _Optional[_Iterable[_Union[OpResult, _Mapping]]] = ..., is_tuple: _Optional[bool] = ...) -> None: ...

class RunOpResponse(_message.Message):
    __slots__ = ("result",)
    RESULT_FIELD_NUMBER: _ClassVar[int]
    result: OpResult
    def __init__(self, result: _Optional[_Union[OpResult, _Mapping]] = ...) -> None: ...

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
    __slots__ = ("session_id",)
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    def __init__(self, session_id: _Optional[str] = ...) -> None: ...

class SyncResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...
