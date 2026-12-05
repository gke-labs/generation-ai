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

from collections.abc import Callable
import grpc
from . import worker_pb2

class TensorWorkerStub:
    def __init__(self, channel: grpc.Channel) -> None: ...
    CreateSession: Callable[
        [worker_pb2.CreateSessionRequest], worker_pb2.CreateSessionResponse
    ]
    CloseSession: Callable[
        [worker_pb2.CloseSessionRequest], worker_pb2.CloseSessionResponse
    ]
    PutTensor: Callable[[worker_pb2.PutTensorRequest], worker_pb2.PutTensorResponse]
    GetTensor: Callable[[worker_pb2.GetTensorRequest], worker_pb2.GetTensorResponse]
    RunOp: Callable[[worker_pb2.RunOpRequest], worker_pb2.RunOpResponse]
    FreeTensors: Callable[
        [worker_pb2.FreeTensorsRequest], worker_pb2.FreeTensorsResponse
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
    def FreeTensors(
        self,
        request: worker_pb2.FreeTensorsRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.FreeTensorsResponse: ...

def add_TensorWorkerServicer_to_server(
    servicer: TensorWorkerServicer,
    server: grpc.Server,
) -> None: ...
