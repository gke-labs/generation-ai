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

# torch_xla[tpu]==2.9.0 pins libtpu==0.0.21, which publishes manylinux wheels
# through Python 3.12 (matching vxpu's requires-python >= 3.12).
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libc6-dev procps \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first so this image carries no CUDA binaries, then
# install the matching torch_xla[tpu] release (which pulls libtpu and tpu-info)
# and the vxpu worker runtime dependencies.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.9.0 \
    && pip install --no-cache-dir \
        -f https://storage.googleapis.com/libtpu-releases/index.html \
        -f https://storage.googleapis.com/libtpu-wheels/index.html \
        "torch_xla[tpu]==2.9.0" \
        grpcio \
        grpcio-health-checking \
        "protobuf>=7.36.2" \
        requests \
        huggingface_hub \
        accelerate \
        sympy \
        pillow \
        transformers

COPY vxpu/python/vxpu/ /app/vxpu/
COPY vxpu/pkg/kernelplan/catalog/kernel_catalog.json /app/vxpu/kernel_catalog.json
ENV PYTHONPATH=/app

# Verify the TPU runtime packages and worker module import cleanly before
# enabling PJRT_DEVICE=TPU (which requires attached TPU hardware at runtime).
RUN python -c "import libtpu, torch, torch_xla, vxpu.worker_server; assert torch.__version__.startswith('2.9.0') and torch.version.cuda is None, (torch.__version__, torch.version.cuda)"

# Configure PyTorch/XLA PJRT for Cloud TPU execution. vxpu-agent passes its
# environment through to supervised worker processes.
ENV PJRT_DEVICE=TPU

COPY --from=builder /app/vxpu-agent /usr/local/bin/vxpu-agent
RUN mkdir -p /mnt/ssd /mnt/vxpu-weights

ENTRYPOINT ["vxpu-agent"]
