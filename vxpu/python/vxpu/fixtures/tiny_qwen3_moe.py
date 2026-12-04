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

"""Synthetic tiny-config Qwen3-MoE checkpoint fixture for fast CI tests.

Generates a deterministic 2-layer, 8-expert (top-2) Qwen3-MoE safetensors
checkpoint using standard Hugging Face tensor naming in BF16, FP16, packed
INT4 AWQ, or packed INT4 GPTQ format without downloading any external weights.
"""

import argparse
from collections.abc import Mapping
import json
import os
from typing import Any

import safetensors.torch
import torch

VOCAB_SIZE: int = 256
HIDDEN_SIZE: int = 128
INTERMEDIATE_SIZE: int = 256
MOE_INTERMEDIATE_SIZE: int = 64
NUM_LAYERS: int = 2
NUM_ATTENTION_HEADS: int = 4
NUM_KEY_VALUE_HEADS: int = 2
HEAD_DIM: int = 32
NUM_EXPERTS: int = 8
NUM_EXPERTS_PER_TOK: int = 2
GROUP_SIZE: int = 32
_AWQ_PACK_ORDER: tuple[int, ...] = (0, 2, 4, 6, 1, 3, 5, 7)


def _dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    if dtype == torch.float32:
        return "float32"
    raise ValueError(f"unsupported fixture dtype {dtype}")


def pack_int4(
    weight_q: torch.Tensor,
    zero_q: torch.Tensor,
    layout: str,
    checkpoint_format: str = "gptq",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packs unsigned 4-bit weights [K, N] and zero points [n_groups, N] into AWQ or GPTQ int32 tensors.

    AWQ packs 8 columns along N per int32 in interleave order (0, 2, 4, 6, 1, 3, 5, 7)
    with raw zero points. GPTQ packs 8 rows along K into qweight [K // 8, N] and 8
    columns along N into qzeros [n_groups, N // 8] in little-endian nibble order,
    subtracting 1 from zero points for standard v1 format (checkpoint_format != "gptq_v2").
    """
    k_dim, n_dim, n_groups = int(weight_q.shape[0]), int(weight_q.shape[1]), int(zero_q.shape[0])
    if k_dim % 8 != 0 or n_dim % 8 != 0:
        raise ValueError(f"pack_int4 requires K ({k_dim}) and N ({n_dim}) divisible by 8")
    shifts = torch.arange(0, 32, 4, device=weight_q.device, dtype=torch.int32)
    w_i = weight_q.to(torch.int32) & 0xF
    z_src = zero_q.to(torch.int32)
    if layout == "gptq" and checkpoint_format != "gptq_v2":
        if bool((z_src < 1).any().item()):
            raise ValueError("pack_int4: GPTQ v1 zero points must be >= 1")
        z_src = z_src - 1
    z_i = z_src & 0xF
    if layout == "awq":
        order = torch.tensor(_AWQ_PACK_ORDER, device=weight_q.device, dtype=torch.long)
        qw = torch.sum(w_i.reshape(k_dim, n_dim // 8, 8).index_select(2, order) << shifts.view(1, 1, 8), dim=2, dtype=torch.int32)
        qz = torch.sum(z_i.reshape(n_groups, n_dim // 8, 8).index_select(2, order) << shifts.view(1, 1, 8), dim=2, dtype=torch.int32)
        return qw.contiguous(), qz.contiguous()
    if layout == "gptq":
        qw = torch.sum(w_i.reshape(k_dim // 8, 8, n_dim) << shifts.view(1, 8, 1), dim=1, dtype=torch.int32)
        qz = torch.sum(z_i.reshape(n_groups, n_dim // 8, 8) << shifts.view(1, 1, 8), dim=2, dtype=torch.int32)
        return qw.contiguous(), qz.contiguous()
    raise ValueError(f"pack_int4: unknown INT4 layout {layout!r}")


def _rand_weight(shape: tuple[int, ...], gen: torch.Generator, dtype: torch.dtype, std: float = 0.04) -> torch.Tensor:
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(dtype)


def _add_linear(
    state: dict[str, torch.Tensor],
    prefix: str,
    in_features: int,
    out_features: int,
    gen: torch.Generator,
    dtype: torch.dtype,
    quant_method: str | None,
    group_size: int,
    checkpoint_format: str,
    sym: bool = False,
    scales_dtype: torch.dtype | None = None,
    scale_range: tuple[float, float] = (0.005, 0.03),
) -> None:
    """Adds either a floating-point or packed INT4 linear projection to state."""
    if quant_method is None:
        state[f"{prefix}.weight"] = _rand_weight((out_features, in_features), gen, dtype)
        return
    n_groups = in_features // group_size
    w_q = torch.randint(0, 16, (in_features, out_features), generator=gen, dtype=torch.int32)
    z_q = (
        torch.full((n_groups, out_features), 8, dtype=torch.int32)
        if sym
        else torch.randint(4, 12, (n_groups, out_features), generator=gen, dtype=torch.int32)
    )
    qweight, qzeros = pack_int4(w_q, z_q, quant_method, checkpoint_format=checkpoint_format)
    sc_dtype = dtype if scales_dtype is None else scales_dtype
    scales = torch.empty((n_groups, out_features), dtype=torch.float32).uniform_(
        scale_range[0], scale_range[1], generator=gen
    ).to(sc_dtype)
    state[f"{prefix}.qweight"] = qweight
    state[f"{prefix}.qzeros"] = qzeros
    state[f"{prefix}.scales"] = scales
    if quant_method == "gptq":
        state[f"{prefix}.g_idx"] = torch.arange(in_features, dtype=torch.int32) // group_size


def _write_safetensors(out_dir: str, state: dict[str, torch.Tensor], num_shards: int) -> None:
    """Writes state as a single model.safetensors or sharded files with model.safetensors.index.json."""
    save_file_fn: Any = getattr(safetensors.torch, "save_file")
    if num_shards <= 1:
        save_file_fn(state, os.path.join(out_dir, "model.safetensors"))
        return
    keys = list(state.keys())
    shard_dicts: list[dict[str, torch.Tensor]] = [{} for _ in range(num_shards)]
    # Distribute keys in contiguous slices across shards so layers and experts cross shard boundaries.
    chunk = (len(keys) + num_shards - 1) // num_shards
    for i, key in enumerate(keys):
        shard_idx = min(i // chunk, num_shards - 1)
        shard_dicts[shard_idx][key] = state[key]
    weight_map: dict[str, str] = {}
    total_size = 0
    for idx, shard_state in enumerate(shard_dicts):
        if not shard_state:
            continue
        shard_name = f"model-{idx + 1:05d}-of-{num_shards:05d}.safetensors"
        save_file_fn(shard_state, os.path.join(out_dir, shard_name))
        for key, tensor in shard_state.items():
            weight_map[key] = shard_name
            total_size += int(tensor.numel() * tensor.element_size())
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map}, f, indent=2, sort_keys=True)


def write(
    out_dir: str,
    *,
    dtype: torch.dtype = torch.bfloat16,
    quant_method: str | None = None,
    checkpoint_format: str = "gptq",
    group_size: int = GROUP_SIZE,
    seed: int = 17,
    tie_word_embeddings: bool = False,
    mlp_only_layers: tuple[int, ...] = (),
    num_shards: int = 1,
    sym: bool = False,
    prestacked_experts: bool = False,
    prestacked_style: str = "hf",
) -> str:
    """Writes a tiny deterministic Qwen3-MoE checkpoint directory and returns its path."""
    if quant_method not in (None, "awq", "gptq"):
        raise ValueError(f"unsupported quant_method {quant_method!r}")
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if prestacked_experts and quant_method is None:
        raise ValueError("prestacked_experts requires quant_method='awq' or 'gptq'")
    os.makedirs(out_dir, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    config: dict[str, Any] = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "vocab_size": VOCAB_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": INTERMEDIATE_SIZE,
        "moe_intermediate_size": MOE_INTERMEDIATE_SIZE,
        "num_hidden_layers": NUM_LAYERS,
        "num_attention_heads": NUM_ATTENTION_HEADS,
        "num_key_value_heads": NUM_KEY_VALUE_HEADS,
        "head_dim": HEAD_DIM,
        "num_experts": NUM_EXPERTS,
        "num_experts_per_tok": NUM_EXPERTS_PER_TOK,
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
        "hidden_act": "silu",
        "attention_bias": False,
        "decoder_sparse_step": 1,
        "mlp_only_layers": list(mlp_only_layers),
        "tie_word_embeddings": tie_word_embeddings,
        "max_position_embeddings": 1024,
        "torch_dtype": _dtype_name(dtype),
        "dtype": _dtype_name(dtype),
    }
    if quant_method == "awq":
        config["quantization_config"] = {
            "quant_method": "awq",
            "bits": 4,
            "group_size": group_size,
            "zero_point": True,
            "version": "gemm",
            "modules_to_not_convert": ["lm_head", "mlp.gate"],
        }
    elif quant_method == "gptq":
        qc: dict[str, Any] = {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": group_size,
            "desc_act": False,
            "sym": sym,
            "modules_to_not_convert": ["lm_head", "mlp.gate"],
        }
        if checkpoint_format != "gptq":
            qc["checkpoint_format"] = checkpoint_format
        config["quantization_config"] = qc

    state: dict[str, torch.Tensor] = {}
    state["model.embed_tokens.weight"] = _rand_weight((VOCAB_SIZE, HIDDEN_SIZE), gen, dtype, std=0.1)
    q_dim = NUM_ATTENTION_HEADS * HEAD_DIM
    kv_dim = NUM_KEY_VALUE_HEADS * HEAD_DIM

    for layer in range(NUM_LAYERS):
        lp = f"model.layers.{layer}"
        state[f"{lp}.input_layernorm.weight"] = (1.0 + _rand_weight((HIDDEN_SIZE,), gen, dtype, std=0.05)).to(dtype)
        state[f"{lp}.post_attention_layernorm.weight"] = (1.0 + _rand_weight((HIDDEN_SIZE,), gen, dtype, std=0.05)).to(dtype)
        state[f"{lp}.self_attn.q_norm.weight"] = (1.0 + _rand_weight((HEAD_DIM,), gen, dtype, std=0.05)).to(dtype)
        state[f"{lp}.self_attn.k_norm.weight"] = (1.0 + _rand_weight((HEAD_DIM,), gen, dtype, std=0.05)).to(dtype)
        _add_linear(state, f"{lp}.self_attn.q_proj", HIDDEN_SIZE, q_dim, gen, dtype, quant_method, group_size, checkpoint_format, sym=sym)
        _add_linear(state, f"{lp}.self_attn.k_proj", HIDDEN_SIZE, kv_dim, gen, dtype, quant_method, group_size, checkpoint_format, sym=sym)
        _add_linear(state, f"{lp}.self_attn.v_proj", HIDDEN_SIZE, kv_dim, gen, dtype, quant_method, group_size, checkpoint_format, sym=sym)
        _add_linear(state, f"{lp}.self_attn.o_proj", q_dim, HIDDEN_SIZE, gen, dtype, quant_method, group_size, checkpoint_format, sym=sym)

        if layer in mlp_only_layers:
            _add_linear(state, f"{lp}.mlp.gate_proj", HIDDEN_SIZE, INTERMEDIATE_SIZE, gen, dtype, quant_method, group_size, checkpoint_format, sym=sym)
            _add_linear(state, f"{lp}.mlp.up_proj", HIDDEN_SIZE, INTERMEDIATE_SIZE, gen, dtype, quant_method, group_size, checkpoint_format, sym=sym)
            _add_linear(state, f"{lp}.mlp.down_proj", INTERMEDIATE_SIZE, HIDDEN_SIZE, gen, dtype, quant_method, group_size, checkpoint_format, sym=sym)
        else:
            # Keep router gates unquantized, matching real AWQ/GPTQ Qwen3-MoE checkpoints.
            state[f"{lp}.mlp.gate.weight"] = _rand_weight((NUM_EXPERTS, HIDDEN_SIZE), gen, dtype, std=0.1)
            expert_tmp: dict[str, torch.Tensor] = {} if prestacked_experts else state
            for expert in range(NUM_EXPERTS):
                ep = f"{lp}.mlp.experts.{expert}"
                _add_linear(expert_tmp, f"{ep}.gate_proj", HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, gen, dtype, quant_method, group_size, checkpoint_format, sym=sym)
                _add_linear(expert_tmp, f"{ep}.up_proj", HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, gen, dtype, quant_method, group_size, checkpoint_format, sym=sym)
                _add_linear(expert_tmp, f"{ep}.down_proj", MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE, gen, dtype, quant_method, group_size, checkpoint_format, sym=sym)
            if prestacked_experts:
                for proj, stem in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                    for kind in ("qweight", "qzeros", "scales"):
                        stacked = torch.stack(
                            [expert_tmp[f"{lp}.mlp.experts.{e}.{proj}.{kind}"] for e in range(NUM_EXPERTS)], dim=0
                        ).contiguous()
                        key = (
                            f"{lp}.mlp.experts.{proj}.{kind}"
                            if prestacked_style == "hf"
                            else f"{lp}.mlp.experts.{stem}_{kind}"
                        )
                        state[key] = stacked

    state["model.norm.weight"] = (1.0 + _rand_weight((HIDDEN_SIZE,), gen, dtype, std=0.05)).to(dtype)
    if not tie_word_embeddings:
        state["lm_head.weight"] = _rand_weight((VOCAB_SIZE, HIDDEN_SIZE), gen, dtype, std=0.1)

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)
    _write_safetensors(out_dir, state, num_shards)
    with open(os.path.join(out_dir, "generation_config.json"), "w", encoding="utf-8") as f:
        json.dump({"do_sample": False}, f)
    return out_dir


def write_draft(
    out_dir: str,
    *,
    vocab_size: int = VOCAB_SIZE,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 29,
    transitions: Mapping[int, int] | None = None,
    quant_method: str | None = None,
    checkpoint_format: str = "gptq",
    group_size: int = GROUP_SIZE,
    sym: bool = False,
    tie_word_embeddings: bool = False,
    scales_dtype: torch.dtype | None = None,
) -> str:
    """Writes a tiny deterministic dense Qwen3 draft checkpoint and returns its path.

    When transitions maps token IDs (src -> dst), embeds strong orthogonal
    residual features in embed_tokens and lm_head so the draft model proposes
    those transitions while still running real attention and KV cache layers.
    """
    if quant_method not in (None, "awq", "gptq"):
        raise ValueError(f"unsupported quant_method {quant_method!r}")
    if transitions and tie_word_embeddings:
        raise ValueError("write_draft: transitions requires untied lm_head (tie_word_embeddings=False)")
    os.makedirs(out_dir, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden = 64
    intermediate = 128
    heads = 2
    kv_heads = 1
    head_dim = 32
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim

    config: dict[str, Any] = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": 1,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": tie_word_embeddings,
        "max_position_embeddings": 1024,
        "torch_dtype": _dtype_name(dtype),
        "dtype": _dtype_name(dtype),
    }
    if quant_method == "awq":
        config["quantization_config"] = {
            "quant_method": "awq",
            "bits": 4,
            "group_size": group_size,
            "zero_point": True,
            "version": "gemm",
        }
    elif quant_method == "gptq":
        config["quantization_config"] = {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": group_size,
            "desc_act": False,
            "sym": sym,
            "checkpoint_format": checkpoint_format,
        }

    embed = _rand_weight((vocab_size, hidden), gen, dtype, std=0.04)
    lm_head = _rand_weight((vocab_size, hidden), gen, dtype, std=0.04)
    if transitions:
        embed_f = embed.float()
        head_f = lm_head.float()
        for slot, (src, dst) in enumerate(transitions.items()):
            if slot >= hidden or src < 0 or src >= vocab_size or dst < 0 or dst >= vocab_size:
                continue
            embed_f[src].zero_()
            embed_f[src, slot] = 2.5
            head_f[:, slot] = -2.0
            head_f[dst, slot] = 20.0
        embed = embed_f.to(dtype)
        lm_head = head_f.to(dtype)

    state: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": embed,
        "model.layers.0.input_layernorm.weight": torch.ones((hidden,), dtype=dtype),
        "model.layers.0.post_attention_layernorm.weight": torch.ones((hidden,), dtype=dtype),
        "model.layers.0.self_attn.q_norm.weight": torch.ones((head_dim,), dtype=dtype),
        "model.layers.0.self_attn.k_norm.weight": torch.ones((head_dim,), dtype=dtype),
        "model.norm.weight": torch.ones((hidden,), dtype=dtype),
    }
    if not tie_word_embeddings:
        state["lm_head.weight"] = lm_head

    if quant_method is None:
        state.update(
            {
                "model.layers.0.self_attn.q_proj.weight": _rand_weight((q_dim, hidden), gen, dtype, std=0.03),
                "model.layers.0.self_attn.k_proj.weight": _rand_weight((kv_dim, hidden), gen, dtype, std=0.03),
                "model.layers.0.self_attn.v_proj.weight": _rand_weight((kv_dim, hidden), gen, dtype, std=0.03),
                "model.layers.0.self_attn.o_proj.weight": _rand_weight((hidden, q_dim), gen, dtype, std=0.01),
                "model.layers.0.mlp.gate_proj.weight": _rand_weight((intermediate, hidden), gen, dtype, std=0.03),
                "model.layers.0.mlp.up_proj.weight": _rand_weight((intermediate, hidden), gen, dtype, std=0.03),
                "model.layers.0.mlp.down_proj.weight": _rand_weight((hidden, intermediate), gen, dtype, std=0.01),
            }
        )
    else:
        proj_scale = (0.002, 0.008) if transitions else (0.005, 0.03)
        out_scale = (0.001, 0.003) if transitions else (0.005, 0.03)
        for name, in_f, out_f, sr in (
            ("model.layers.0.self_attn.q_proj", hidden, q_dim, proj_scale),
            ("model.layers.0.self_attn.k_proj", hidden, kv_dim, proj_scale),
            ("model.layers.0.self_attn.v_proj", hidden, kv_dim, proj_scale),
            ("model.layers.0.self_attn.o_proj", q_dim, hidden, out_scale),
            ("model.layers.0.mlp.gate_proj", hidden, intermediate, proj_scale),
            ("model.layers.0.mlp.up_proj", hidden, intermediate, proj_scale),
            ("model.layers.0.mlp.down_proj", intermediate, hidden, out_scale),
        ):
            _add_linear(
                state,
                name,
                in_f,
                out_f,
                gen,
                dtype,
                quant_method,
                group_size,
                checkpoint_format,
                sym=sym,
                scales_dtype=scales_dtype,
                scale_range=sr,
            )

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, sort_keys=True)
    save_file_fn: Any = getattr(safetensors.torch, "save_file")
    save_file_fn(state, os.path.join(out_dir, "model.safetensors"))
    with open(os.path.join(out_dir, "generation_config.json"), "w") as f:
        json.dump({"do_sample": False}, f)
    return out_dir


def _main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic Qwen3-MoE safetensors checkpoint.")
    parser.add_argument("out_dir")
    parser.add_argument("quant", nargs="?", default=None, choices=("awq", "gptq"))
    parser.add_argument("--draft", action="store_true", help="Generate the dense Qwen3 draft fixture.")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--checkpoint-format", default="gptq")
    parser.add_argument("--sym", action="store_true")
    parser.add_argument("--prestacked", action="store_true")
    parser.add_argument("--prestacked-style", default="hf", choices=("hf", "canonical"))
    args = parser.parse_args()
    if args.draft:
        print(write_draft(args.out_dir))
        return
    print(
        write(
            args.out_dir,
            quant_method=args.quant,
            checkpoint_format=args.checkpoint_format,
            num_shards=args.shards,
            sym=args.sym,
            prestacked_experts=args.prestacked,
            prestacked_style=args.prestacked_style,
        )
    )


if __name__ == "__main__":
    _main()
