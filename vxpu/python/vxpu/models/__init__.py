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

from .deepseek_v2 import (
    DeepSeekV2Attention,
    DeepSeekV2Cache,
    DeepSeekV2Config,
    DeepSeekV2DecoderLayer,
    DeepSeekV2Experts,
    DeepSeekV2ForCausalLM,
    DeepSeekV2MoE,
    DeepSeekV2Model,
    DeepSeekV2RotaryEmbedding,
    load_deepseek_v2_from_hf,
)
from .gemma4 import (
    Gemma4Attention,
    Gemma4Cache,
    Gemma4Config,
    Gemma4DecoderLayer,
    Gemma4Experts,
    Gemma4ForCausalLM,
    Gemma4MLP,
    Gemma4Model,
    Gemma4RotaryEmbedding,
    Gemma4Router,
    load_gemma4_from_hf,
)
from .hf_loader import (
    DEFAULT_SCALE_ATTRS,
    FileTensorSource,
    HF_DTYPES,
    MappingTensorSource,
    TensorSource,
    cast_weight,
    load_direct_tensors,
    open_tensor_source,
    set_module_tensor,
    verify_no_meta_tensors,
)
from .layers import (
    Linear,
    RMSNorm,
    RotaryEmbedding,
    SwiGLUMLP,
    apply_rotary_pos_emb,
    dequantize_fp8,
    fp8_linear,
)
from .muse_glimmer import (
    MuseGlimmerAttention,
    MuseGlimmerCache,
    MuseGlimmerConfig,
    MuseGlimmerDecoderLayer,
    MuseGlimmerForCausalLM,
    MuseGlimmerModel,
    load_muse_glimmer_from_hf,
)
from .qwen2_5 import (
    Qwen2_5Attention,
    Qwen2_5Cache,
    Qwen2_5Config,
    Qwen2_5DecoderLayer,
    Qwen2_5ForCausalLM,
    Qwen2_5Model,
    load_qwen2_5_from_hf,
)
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
    RMSNormGated,
    SparseMoE,
    load_qwen4_from_hf,
)

__all__ = [
    "DEFAULT_SCALE_ATTRS",
    "DeepSeekV2Attention",
    "DeepSeekV2Cache",
    "DeepSeekV2Config",
    "DeepSeekV2DecoderLayer",
    "DeepSeekV2Experts",
    "DeepSeekV2ForCausalLM",
    "DeepSeekV2MoE",
    "DeepSeekV2Model",
    "DeepSeekV2RotaryEmbedding",
    "FileTensorSource",
    "FullAttention",
    "GatedDeltaNet",
    "GatedResidual",
    "Gemma4Attention",
    "Gemma4Cache",
    "Gemma4Config",
    "Gemma4DecoderLayer",
    "Gemma4Experts",
    "Gemma4ForCausalLM",
    "Gemma4MLP",
    "Gemma4Model",
    "Gemma4RotaryEmbedding",
    "Gemma4Router",
    "HF_DTYPES",
    "IndexerSelector",
    "Linear",
    "MappingTensorSource",
    "MuseGlimmerAttention",
    "MuseGlimmerCache",
    "MuseGlimmerConfig",
    "MuseGlimmerDecoderLayer",
    "MuseGlimmerForCausalLM",
    "MuseGlimmerModel",
    "NGramEmbedding",
    "PLELayer",
    "QSAIndexer",
    "Qwen2_5Attention",
    "Qwen2_5Cache",
    "Qwen2_5Config",
    "Qwen2_5DecoderLayer",
    "Qwen2_5ForCausalLM",
    "Qwen2_5Model",
    "Qwen4Cache",
    "Qwen4Config",
    "Qwen4ForCausalLM",
    "Qwen4TextModel",
    "RMSNorm",
    "RMSNormGated",
    "RotaryEmbedding",
    "SparseMoE",
    "SwiGLUMLP",
    "TensorSource",
    "apply_rotary_pos_emb",
    "cast_weight",
    "dequantize_fp8",
    "fp8_linear",
    "load_deepseek_v2_from_hf",
    "load_direct_tensors",
    "load_gemma4_from_hf",
    "load_muse_glimmer_from_hf",
    "load_qwen2_5_from_hf",
    "load_qwen4_from_hf",
    "open_tensor_source",
    "set_module_tensor",
    "verify_no_meta_tensors",
]
