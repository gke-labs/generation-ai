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

"""Type stubs for generated worker_pb2_grpc module."""

from collections.abc import Iterable, Iterator
from typing import Protocol
import grpc
from . import worker_pb2

class _UnaryFuture[Resp](Protocol):
    def result(self, timeout: float | None = None) -> Resp: ...
    def cancel(self) -> bool: ...

class _UnaryCall[Req, Resp](Protocol):
    def __call__(self, request: Req, timeout: float | None = None) -> Resp: ...
    def future(self, request: Req, timeout: float | None = None) -> _UnaryFuture[Resp]: ...

class _StreamResponse[Resp](Iterator[Resp], Protocol):
    def cancel(self) -> bool: ...

class _StreamStreamCall[Req, Resp](Protocol):
    def __call__(
        self,
        request_iterator: Iterable[Req],
        timeout: float | None = None,
    ) -> _StreamResponse[Resp]: ...

class TensorWorkerStub:
    def __init__(self, channel: grpc.Channel) -> None: ...
    CreateSession: _UnaryCall[
        worker_pb2.CreateSessionRequest, worker_pb2.CreateSessionResponse
    ]
    CloseSession: _UnaryCall[
        worker_pb2.CloseSessionRequest, worker_pb2.CloseSessionResponse
    ]
    PutTensor: _UnaryCall[
        worker_pb2.PutTensorRequest, worker_pb2.PutTensorResponse
    ]
    GetTensor: _UnaryCall[
        worker_pb2.GetTensorRequest, worker_pb2.GetTensorResponse
    ]
    RunOp: _UnaryCall[
        worker_pb2.RunOpRequest, worker_pb2.RunOpResponse
    ]
    RunOps: _UnaryCall[
        worker_pb2.RunOpsRequest, worker_pb2.RunOpsResponse
    ]
    FreeTensors: _UnaryCall[
        worker_pb2.FreeTensorsRequest, worker_pb2.FreeTensorsResponse
    ]
    Sync: _UnaryCall[
        worker_pb2.SyncRequest, worker_pb2.SyncResponse
    ]
    DefineFunction: _UnaryCall[
        worker_pb2.DefineFunctionRequest, worker_pb2.DefineFunctionResponse
    ]
    LoadCompiledFunction: _UnaryCall[
        worker_pb2.LoadCompiledFunctionRequest, worker_pb2.LoadCompiledFunctionResponse
    ]
    CallFunction: _UnaryCall[
        worker_pb2.CallFunctionRequest, worker_pb2.CallFunctionResponse
    ]
    CallFunctionLoop: _UnaryCall[
        worker_pb2.CallFunctionLoopRequest, worker_pb2.CallFunctionLoopResponse
    ]
    FreeFunctions: _UnaryCall[
        worker_pb2.FreeFunctionsRequest, worker_pb2.FreeFunctionsResponse
    ]
    LoadModelWeights: _UnaryCall[
        worker_pb2.LoadModelWeightsRequest, worker_pb2.LoadModelWeightsResponse
    ]
    GetSessionStats: _UnaryCall[
        worker_pb2.GetSessionStatsRequest, worker_pb2.GetSessionStatsResponse
    ]
    GetWorkerStatus: _UnaryCall[
        worker_pb2.GetWorkerStatusRequest, worker_pb2.GetWorkerStatusResponse
    ]
    SaveModelWeights: _UnaryCall[
        worker_pb2.SaveModelWeightsRequest, worker_pb2.SaveModelWeightsResponse
    ]
    ShardTensor: _UnaryCall[
        worker_pb2.ShardTensorRequest, worker_pb2.ShardTensorResponse
    ]
    TensorStream: _StreamStreamCall[
        worker_pb2.StreamRequest, worker_pb2.StreamResponse
    ]

class TensorWorkerServicer:
    def CreateSession(
        self,
        request: worker_pb2.CreateSessionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.CreateSessionResponse: ...
    def CloseSession(
        self,
        request: worker_pb2.CloseSessionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.CloseSessionResponse: ...
    def PutTensor(
        self,
        request: worker_pb2.PutTensorRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.PutTensorResponse: ...
    def GetTensor(
        self,
        request: worker_pb2.GetTensorRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.GetTensorResponse: ...
    def RunOp(
        self,
        request: worker_pb2.RunOpRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.RunOpResponse: ...
    def RunOps(
        self,
        request: worker_pb2.RunOpsRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.RunOpsResponse: ...
    def FreeTensors(
        self,
        request: worker_pb2.FreeTensorsRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.FreeTensorsResponse: ...
    def Sync(
        self,
        request: worker_pb2.SyncRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.SyncResponse: ...
    def DefineFunction(
        self,
        request: worker_pb2.DefineFunctionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.DefineFunctionResponse: ...
    def LoadCompiledFunction(
        self,
        request: worker_pb2.LoadCompiledFunctionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.LoadCompiledFunctionResponse: ...
    def CallFunction(
        self,
        request: worker_pb2.CallFunctionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.CallFunctionResponse: ...
    def CallFunctionLoop(
        self,
        request: worker_pb2.CallFunctionLoopRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.CallFunctionLoopResponse: ...
    def FreeFunctions(
        self,
        request: worker_pb2.FreeFunctionsRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.FreeFunctionsResponse: ...
    def LoadModelWeights(
        self,
        request: worker_pb2.LoadModelWeightsRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.LoadModelWeightsResponse: ...
    def GetSessionStats(
        self,
        request: worker_pb2.GetSessionStatsRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.GetSessionStatsResponse: ...
    def GetWorkerStatus(
        self,
        request: worker_pb2.GetWorkerStatusRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.GetWorkerStatusResponse: ...
    def SaveModelWeights(
        self,
        request: worker_pb2.SaveModelWeightsRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.SaveModelWeightsResponse: ...
    def ShardTensor(
        self,
        request: worker_pb2.ShardTensorRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.ShardTensorResponse: ...
    def TensorStream(
        self,
        request_iterator: Iterator[worker_pb2.StreamRequest],
        context: grpc.ServicerContext,
    ) -> Iterator[worker_pb2.StreamResponse]: ...

def add_TensorWorkerServicer_to_server(
    servicer: TensorWorkerServicer,
    server: grpc.Server,
) -> None: ...
