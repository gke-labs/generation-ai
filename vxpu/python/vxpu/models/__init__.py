# pyright: strict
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

"""Pure-PyTorch model implementations compatible with Hugging Face checkpoints."""

from .qwen4 import (
    FullAttention,
    GatedDeltaNet,
    GatedResidual,
    IndexerSelector,
    NGramEmbedding,
    PLELayer,
    QSAIndexer,
    Qwen4Cache,
    Qwen4Config,
    Qwen4ForCausalLM,
    Qwen4TextModel,
    RMSNorm,
    RMSNormGated,
    RotaryEmbedding,
    SparseMoE,
    load_qwen4_from_hf,
)

__all__ = [
    "FullAttention",
    "GatedDeltaNet",
    "GatedResidual",
    "IndexerSelector",
    "NGramEmbedding",
    "PLELayer",
    "QSAIndexer",
    "Qwen4Cache",
    "Qwen4Config",
    "Qwen4ForCausalLM",
    "Qwen4TextModel",
    "RMSNorm",
    "RMSNormGated",
    "RotaryEmbedding",
    "SparseMoE",
    "load_qwen4_from_hf",
]
