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

# Multi-stage executor build:
#   --target runtime  builds vxpu-runtime (Python, torch, CUDA toolkit, transformers, deepseek_v41)
#   --target agent    builds vxpu-agent (lightweight scratch overlay with /bin/vxpu-agent, /python/vxpu/, /python/torch_vxpu/, kernel_catalog.json)
#   default target    builds the combined single-image executor for dev and CI

FROM python:3.13-slim AS runtime

WORKDIR /app

# torch JIT-compiles some eager CUDA ops via Triton at runtime,
# which needs a C compiler even without torch.compile.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libc6-dev liburing-dev procps \
    && rm -rf /var/lib/apt/lists/*

# torch is pinned to the exporting torch version: serialized
# ExportedPrograms promise newer-loads-older, but same-version is the
# tested configuration. The default Linux wheels include CUDA, so one
# image serves CPU and GPU nodes. Installing cuda-toolkit[nvcc,cccl,nvml]
# alongside torch adds the CUDA compiler, headers, and libdevice needed
# by AOTInductor package builds while staying pinned to torch's CUDA version.
# transformers comes from the fork under third_party/ (a submodule), so the
# executor runs the same code the exporter traced; see docs/representation.md.
# When the build context has no submodule checkout (CI checks out without
# submodules), the same commit is cloned instead. TRANSFORMERS_COMMIT must
# equal the submodule's gitlink; TestTransformersPinMatchesSubmodule checks.
ARG TRANSFORMERS_REPO=https://github.com/justinsb/transformers
ARG TRANSFORMERS_COMMIT=4096273a3a5b59ca169b2b81afc889ab62478ab8
COPY vxpu/third_party/transformers/ /src/transformers/
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN if [ -f /src/transformers/pyproject.toml ]; then \
        TRANSFORMERS=/src/transformers; \
    else \
        TRANSFORMERS="git+${TRANSFORMERS_REPO}@${TRANSFORMERS_COMMIT}"; \
    fi \
    && pip install --no-cache-dir \
        torch==2.14.1 \
        "cuda-toolkit[nvcc,cccl,nvml]" \
        torchao==0.18.0 \
        "${TRANSFORMERS}" \
        kernels \
        grpcio \
        grpcio-health-checking \
        "protobuf>=7.37.0" \
        requests \
        huggingface_hub \
        accelerate \
        sympy \
        pillow \
        ninja

# Point PyTorch AOTInductor and Triton at the CUDA toolkit installed with
# torch, and expose GKE-mounted NVIDIA driver libraries to C++ linkers.
ENV CUDA_HOME=/usr/local/lib/python3.13/site-packages/nvidia/cu13
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/nvidia/lib"
RUN test -x "${CUDA_HOME}/bin/nvcc" \
    && test -x "${CUDA_HOME}/bin/fatbinary" \
    && test -f "${CUDA_HOME}/include/cuda.h" \
    && test -f "${CUDA_HOME}/include/cuda_runtime.h" \
    && test -f "${CUDA_HOME}/lib/libcudart_static.a" \
    && test -f "${CUDA_HOME}/nvvm/libdevice/libdevice.10.bc"

# DeepSeek-V4.1's reference module (no transformers implementation exists)
# comes from its fork under third_party/ the same way; the exporter and
# the executor import it from VXPU_DEEPSEEK_V41. DEEPSEEK_V41_COMMIT must
# equal the submodule's gitlink; TestDeepseekPinMatchesSubmodule checks.
ARG DEEPSEEK_V41_REPO=https://github.com/justinsb/deepseek-v41-flash
ARG DEEPSEEK_V41_COMMIT=b69e28966e7cc12be42947caaf66da2b9836184d
COPY vxpu/third_party/deepseek_v41/ /src/deepseek_v41/
RUN if [ ! -f /src/deepseek_v41/inference/model.py ]; then \
        rm -rf /src/deepseek_v41 \
        && git clone --quiet "${DEEPSEEK_V41_REPO}" /src/deepseek_v41 \
        && git -C /src/deepseek_v41 checkout --quiet "${DEEPSEEK_V41_COMMIT}" \
        && rm -rf /src/deepseek_v41/.git; \
    fi
ENV VXPU_DEEPSEEK_V41=/src/deepseek_v41/inference
ENV TORCH_EXTENSIONS_DIR=/tmp/vxpu/.torch_extensions
RUN mkdir -p /mnt/ssd /mnt/vxpu-weights /tmp/vxpu

FROM golang:1.27.5 AS agent-builder

WORKDIR /app
COPY vxpu/go.mod vxpu/go.sum ./
RUN go mod download

COPY vxpu/ .
ARG TREE_COMMIT=""
RUN CGO_ENABLED=0 go build -ldflags "-X main.softwareVersion=${TREE_COMMIT}" -o vxpu-agent ./cmd/vxpu-agent

FROM scratch AS agent
COPY --from=agent-builder /app/vxpu-agent /bin/vxpu-agent
COPY vxpu/python/vxpu/ /python/vxpu/
COPY vxpu/python/torch_vxpu/ /python/torch_vxpu/
COPY vxpu/pkg/kernelplan/catalog/kernel_catalog.json /python/vxpu/kernel_catalog.json
ENTRYPOINT ["/bin/vxpu-agent"]

FROM runtime AS executor
COPY --from=agent /python/vxpu/ /app/vxpu/
COPY --from=agent /python/torch_vxpu/ /app/torch_vxpu/
ENV PYTHONPATH=/app

# Pre-build the native C++ extensions (CPU kernels, stream executor, and
# torch_vxpu) into TORCH_EXTENSIONS_DIR so pods never invoke a compiler at
# runtime.
ENV TORCH_EXTENSIONS_DIR=/app/.torch_extensions
RUN cd /app && python -c "import vxpu.kernels as k; assert k.available(), k.why_not()"
RUN cd /app && python -c "import vxpu.stream_exec as se; assert se.available(), se.why_not()"
RUN cd /app && python -c "import torch_vxpu; torch_vxpu.ensure_registered()"

COPY --from=agent /bin/vxpu-agent /usr/local/bin/vxpu-agent

ENTRYPOINT ["vxpu-agent"]
