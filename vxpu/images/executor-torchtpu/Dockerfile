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

FROM golang:1.27.5 AS builder

WORKDIR /app
COPY vxpu/go.mod vxpu/go.sum ./
RUN go mod download

COPY vxpu/ .
ARG TREE_COMMIT=""
RUN CGO_ENABLED=0 go build -ldflags "-X main.softwareVersion=${TREE_COMMIT}" -o vxpu-agent ./cmd/vxpu-agent

# Prototype TorchTPU executor image. torch_tpu==0.3.0 publishes cp313 manylinux
# wheels with bundled PyTorch 2.14 ABI glue, matching the executor's torch==2.14.1.
FROM python:3.13-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libc6-dev libtcmalloc-minimal4 procps \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch alongside torch_tpu so the image carries no CUDA
# binaries and stays aligned with the client PyTorch 2.14.1 release.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch==2.14.1+cpu" \
        "torch_tpu==0.3.0" \
        grpcio \
        grpcio-health-checking \
        "protobuf>=7.37.0" \
        requests \
        huggingface_hub \
        accelerate \
        sympy \
        pillow \
        transformers

COPY vxpu/python/vxpu/ /app/vxpu/
COPY vxpu/pkg/kernelplan/catalog/kernel_catalog.json /app/vxpu/kernel_catalog.json
ENV PYTHONPATH=/app
# Preload tcmalloc to avoid glibc ptmalloc contention in TorchTPU worker processes.
# vxpu-agent passes its environment through to supervised worker processes.
ENV LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4

# Verify libtcmalloc is present and TorchTPU, libtpu, and the server modules
# import cleanly without attached TPU hardware or a TcMalloc preload warning.
RUN test -f "${LD_PRELOAD}" \
    && python -c "import warnings; \
w_ctx = warnings.catch_warnings(record=True); \
caught = w_ctx.__enter__(); \
warnings.simplefilter('always'); \
import libtpu, torch, torch_tpu, vxpu.server, vxpu.torchtpu_runtime, vxpu.worker_server; \
w_ctx.__exit__(None, None, None); \
tcmalloc_warnings = [str(w.message) for w in caught if 'tcmalloc' in str(w.message).lower()]; \
assert not tcmalloc_warnings, tcmalloc_warnings; \
assert torch.__version__.startswith('2.14.1') and torch.version.cuda is None and vxpu.torchtpu_runtime.is_torch_tpu_available() and vxpu.server.default_device() == 'tpu', (torch.__version__, torch.version.cuda, vxpu.server.default_device())"

COPY --from=builder /app/vxpu-agent /usr/local/bin/vxpu-agent
RUN mkdir -p /mnt/ssd /mnt/vxpu-weights

ENTRYPOINT ["vxpu-agent"]
