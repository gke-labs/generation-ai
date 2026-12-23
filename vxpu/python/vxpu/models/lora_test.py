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

"""Unit tests for vxpu.models.layers.Linear nn.Linear subclassing and LoRA helpers."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any, cast
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from vxpu.models.layers import Linear, dequantize_fp8
from vxpu.models.lora import LoRALinear, attach_lora, disable_lora, merge_lora
from vxpu.models.qwen2_5 import Qwen2_5Config, Qwen2_5DecoderLayer, Qwen2_5ForCausalLM
from vxpu.models.qwen4 import Qwen4Config, Qwen4ForCausalLM


def _backward(loss: torch.Tensor) -> None:
    fn: Callable[[], object] = getattr(loss, "backward")
    fn()


def _manual_seed(seed: int) -> None:
    fn = cast(Callable[[int], object], getattr(torch, "manual_seed"))
    fn(seed)


def _quantize_fp8_blocks(
    weight: torch.Tensor, block_size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes a 2D weight tensor (N, K) into float8_e4m3fn + [ceil(N/bn), ceil(K/bk)] scale_inv."""
    n, k = weight.shape
    bn, bk = block_size
    n_blocks = math.ceil(n / bn)
    k_blocks = math.ceil(k / bk)
    w = F.pad(weight.float(), (0, k_blocks * bk - k, 0, n_blocks * bn - n))
    blocks = w.view(n_blocks, bn, k_blocks, bk)
    max_fp8 = float(torch.finfo(torch.float8_e4m3fn).max)
    scale_inv = (blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6) / max_fp8).to(torch.float32)
    q = (blocks / scale_inv[:, None, :, None]).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn)
    return q.reshape(n_blocks * bn, k_blocks * bk)[:n, :k].contiguous(), scale_inv.contiguous()


class _DeviceOpRecorder(TorchDispatchMode):
    """Records ATen op names and output devices during module construction."""

    def __init__(self) -> None:
        init_fn = cast(Callable[[TorchDispatchMode], None], getattr(TorchDispatchMode, "__init__"))
        init_fn(self)
        self.ops: list[tuple[str, str]] = []

    def __torch_dispatch__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        out: Any = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor):
            self.ops.append((str(func), out.device.type))
        return out


class _ToyBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        mid_dim: int,
        out_dim: int,
        *,
        dtype: torch.dtype = torch.float32,
        block_size: tuple[int, int] = (32, 32),
    ) -> None:
        super().__init__()
        self.q_proj = Linear(in_dim, mid_dim, bias=True, dtype=dtype, block_size=block_size)
        self.o_proj = Linear(mid_dim, out_dim, bias=False, dtype=dtype, block_size=block_size)
        self.lm_head = Linear(out_dim, out_dim, bias=False, dtype=dtype, block_size=block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(F.silu(self.o_proj(self.q_proj(x))))


class LinearAndLoRATest(unittest.TestCase):
    def test_linear_subclasses_nn_linear_and_meta_init(self) -> None:
        lin_no_bias = Linear(16, 32)
        self.assertIsInstance(lin_no_bias, nn.Linear)
        self.assertEqual(lin_no_bias.in_features, 16)
        self.assertEqual(lin_no_bias.out_features, 32)
        self.assertIsNone(lin_no_bias.bias)
        self.assertIsNone(lin_no_bias.weight_scale_inv)
        self.assertIn("weight_scale_inv", lin_no_bias.__dict__)
        self.assertTrue(torch.isfinite(lin_no_bias.weight).all().item())

        lin_with_bias = Linear(16, 32, bias=True, dtype=torch.bfloat16)
        self.assertIsInstance(lin_with_bias, nn.Linear)
        self.assertIsNotNone(lin_with_bias.bias)
        self.assertEqual(lin_with_bias.weight.dtype, torch.bfloat16)
        assert lin_with_bias.bias is not None
        self.assertEqual(lin_with_bias.bias.dtype, torch.bfloat16)

        with _DeviceOpRecorder() as recorder:
            with torch.device("meta"):
                meta_lin = Linear(4096, 4096, bias=True)
                meta_qwen25 = Qwen2_5ForCausalLM(
                    Qwen2_5Config(
                        vocab_size=128,
                        hidden_size=32,
                        intermediate_size=64,
                        num_hidden_layers=1,
                        num_attention_heads=4,
                        num_key_value_heads=2,
                    )
                )
                meta_qwen4 = Qwen4ForCausalLM(
                    Qwen4Config(
                        vocab_size=128,
                        hidden_size=32,
                        num_hidden_layers=1,
                        num_attention_heads=4,
                        num_key_value_heads=2,
                        head_dim=8,
                        layer_types=("full_attention",),
                        linear_num_key_heads=2,
                        linear_num_value_heads=4,
                        linear_key_head_dim=8,
                        linear_value_head_dim=8,
                        linear_conv_kernel_dim=2,
                        num_experts=2,
                        num_experts_per_tok=1,
                        moe_intermediate_size=16,
                        shared_expert_intermediate_size=16,
                    )
                )
                meta_lora = LoRALinear(meta_lin, rank=4, alpha=8.0)

        self.assertTrue(all(dev == "meta" for _, dev in recorder.ops), f"Non-meta ops: {recorder.ops}")
        self.assertEqual(meta_lin.weight.device.type, "meta")
        assert meta_lin.bias is not None
        self.assertEqual(meta_lin.bias.device.type, "meta")
        self.assertEqual(meta_lora.lora_a.device.type, "meta")
        self.assertEqual(meta_lora.lora_b.device.type, "meta")

        qwen25_layer = cast(Qwen2_5DecoderLayer, meta_qwen25.model.layers[0])
        for proj in (
            qwen25_layer.self_attn.q_proj,
            qwen25_layer.self_attn.k_proj,
            qwen25_layer.self_attn.v_proj,
            qwen25_layer.self_attn.o_proj,
            qwen25_layer.mlp.gate_proj,
            qwen25_layer.mlp.up_proj,
            qwen25_layer.mlp.down_proj,
            meta_qwen25.lm_head,
            meta_qwen4.lm_head,
        ):
            self.assertIsInstance(proj, nn.Linear)
        self.assertGreater(sum(1 for m in meta_qwen4.modules() if isinstance(m, nn.Linear)), 5)

    def test_attach_forward_backward_disable_compile_and_merge_bf16(self) -> None:
        _manual_seed(13)
        cfg = Qwen2_5Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = Qwen2_5ForCausalLM(cfg).to(dtype=torch.bfloat16)
        input_ids = torch.tensor([[1, 7, 19, 4, 22, 9]], dtype=torch.long)
        targets = torch.tensor([[7, 19, 4, 22, 9, 3]], dtype=torch.long)

        with torch.no_grad():
            base_logits = model(input_ids).clone()

        with self.assertRaisesRegex(ValueError, "rank must be >= 1"):
            attach_lora(model, rank=0)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

        n_attached = attach_lora(model, rank=4, alpha=8.0, seed=42)
        self.assertEqual(n_attached, 8)
        # Repeated attachment with default freeze_base=True is idempotent and keeps adapters trainable.
        self.assertEqual(attach_lora(model, rank=4, alpha=8.0, seed=42), 0)

        trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        self.assertEqual(len(trainable), 16)
        for name, param in trainable:
            self.assertTrue(name.endswith((".lora_a", ".lora_b")), f"Unexpected trainable param: {name}")
            self.assertEqual(param.dtype, torch.float32)

        # Zero-initialized lora_b leaves initial outputs bit-identical to the base model.
        with torch.no_grad():
            init_logits = model(input_ids)
        self.assertEqual((init_logits - base_logits).abs().max().item(), 0.0)

        # Forward + backward updates only LoRA adapters while keeping base weights and biases frozen.
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(input_ids).float().reshape(-1, cfg.vocab_size), targets.reshape(-1))
        _backward(loss)
        for name, param in model.named_parameters():
            if name.endswith((".lora_a", ".lora_b")):
                assert param.grad is not None, f"Missing grad for {name}"
                self.assertTrue(torch.isfinite(param.grad).all().item())
            else:
                self.assertIsNone(param.grad, f"Unexpected grad on frozen param {name}")

        # Populate non-zero lora_b so adapters change logits.
        with torch.no_grad():
            for mod in model.modules():
                if isinstance(mod, LoRALinear):
                    mod.lora_b.copy_(torch.randn_like(mod.lora_b) * 0.05)

        with torch.no_grad():
            adapted_logits = model(input_ids).clone()
        self.assertGreater((adapted_logits.float() - base_logits.float()).abs().max().item(), 1e-2)

        # disable_lora matches frozen base outputs and restores state across nesting and exceptions.
        with torch.no_grad(), disable_lora(model):
            ref_logits = model(input_ids)
            with disable_lora(model):
                nested_ref = model(input_ids)
            self.assertTrue(all(not m.enabled for m in model.modules() if isinstance(m, LoRALinear)))
        self.assertEqual((ref_logits - base_logits).abs().max().item(), 0.0)
        self.assertEqual((nested_ref - base_logits).abs().max().item(), 0.0)
        self.assertTrue(all(m.enabled for m in model.modules() if isinstance(m, LoRALinear)))

        with self.assertRaises(RuntimeError):
            with disable_lora(model):
                raise RuntimeError("boom")
        self.assertTrue(all(m.enabled for m in model.modules() if isinstance(m, LoRALinear)))

        # torch.compile(fullgraph=True) parity for enabled forward, disabled reference forward, and backward.
        torch.compiler.reset()
        compiled_policy: Any = torch.compile(model, fullgraph=True)
        with torch.no_grad():
            comp_adapted = cast(torch.Tensor, compiled_policy(input_ids))
        self.assertLess((comp_adapted.float() - adapted_logits.float()).abs().max().item(), 2e-2)

        with torch.no_grad(), disable_lora(model):
            comp_ref = cast(torch.Tensor, compiled_policy(input_ids))
        self.assertLess((comp_ref.float() - base_logits.float()).abs().max().item(), 2e-2)

        model.zero_grad(set_to_none=True)
        eager_loss = F.cross_entropy(model(input_ids).float().reshape(-1, cfg.vocab_size), targets.reshape(-1))
        _backward(eager_loss)
        eager_grads = {name: p.grad.detach().clone() for name, p in trainable if p.grad is not None}

        model.zero_grad(set_to_none=True)
        comp_loss = F.cross_entropy(
            cast(torch.Tensor, compiled_policy(input_ids)).float().reshape(-1, cfg.vocab_size),
            targets.reshape(-1),
        )
        _backward(comp_loss)
        self.assertLess((eager_loss - comp_loss).abs().item(), 1e-2)
        for name, param in trainable:
            assert param.grad is not None
            self.assertLess((eager_grads[name] - param.grad).abs().max().item(), 5e-2)

        # merge_lora folds adapters into BF16 base weights and unwraps every LoRALinear.
        n_merged = merge_lora(model)
        self.assertEqual(n_merged, n_attached)
        self.assertEqual(merge_lora(model), 0)
        self.assertFalse(any(isinstance(m, LoRALinear) for m in model.modules()))
        for raw_layer in model.model.layers:
            layer = cast(Qwen2_5DecoderLayer, raw_layer)
            for proj in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.self_attn.o_proj,
            ):
                self.assertIsInstance(proj, Linear)
                self.assertEqual(proj.weight.dtype, torch.bfloat16)

        with torch.no_grad():
            merged_logits = model(input_ids)
        self.assertLess((merged_logits.float() - adapted_logits.float()).abs().max().item(), 2e-2)

    def test_fp8_base_layer_attach_compile_backward_and_merge_error(self) -> None:
        _manual_seed(29)
        in_dim, mid_dim, out_dim = 64, 128, 96
        block_size = (32, 32)
        model = _ToyBlock(in_dim, mid_dim, out_dim, dtype=torch.bfloat16, block_size=block_size)
        ref_model = _ToyBlock(in_dim, mid_dim, out_dim, dtype=torch.bfloat16, block_size=block_size)

        # Quantize q_proj to frozen block-scaled FP8 while keeping o_proj in BF16.
        q_w, q_scale = _quantize_fp8_blocks(model.q_proj.weight.detach(), block_size)
        deq_q_w = dequantize_fp8(q_w, q_scale, block_size, torch.bfloat16)
        model.q_proj.weight = nn.Parameter(q_w, requires_grad=False)
        model.q_proj.weight_scale_inv = nn.Parameter(q_scale, requires_grad=False)

        with torch.no_grad():
            ref_model.q_proj.weight.copy_(deq_q_w)
            assert model.q_proj.bias is not None and ref_model.q_proj.bias is not None
            ref_model.q_proj.bias.copy_(model.q_proj.bias)
            ref_model.o_proj.weight.copy_(model.o_proj.weight)
            ref_model.lm_head.weight.copy_(model.lm_head.weight)

        self.assertEqual(attach_lora(model, targets=("q_proj", "o_proj"), rank=4, alpha=8.0, seed=5), 2)
        self.assertEqual(attach_lora(ref_model, targets=("q_proj", "o_proj"), rank=4, alpha=8.0, seed=5), 2)
        with torch.no_grad():
            for m_a, m_b in zip(
                [m for m in model.modules() if isinstance(m, LoRALinear)],
                [m for m in ref_model.modules() if isinstance(m, LoRALinear)],
                strict=True,
            ):
                b_init = torch.randn_like(m_a.lora_b) * 0.05
                m_a.lora_b.copy_(b_init)
                m_b.lora_b.copy_(b_init)

        x = torch.randn(4, in_dim, dtype=torch.bfloat16)
        with torch.no_grad():
            fp8_out = model(x)
            ref_out = ref_model(x)
            with disable_lora(model), disable_lora(ref_model):
                fp8_base = model(x)
                ref_base = ref_model(x)
        self.assertLess((fp8_out.float() - ref_out.float()).abs().max().item(), 1e-3)
        self.assertLess((fp8_base.float() - ref_base.float()).abs().max().item(), 1e-3)

        # Eager and fullgraph=True backward match dequantized reference without saving dequantized FP8 weights.
        saved_tensors: list[tuple[tuple[int, ...], torch.dtype]] = []

        def record_pack(t: torch.Tensor) -> torch.Tensor:
            saved_tensors.append((tuple(t.shape), t.dtype))
            return t

        grad_mask = torch.randn_like(fp8_out)
        x_fp8 = x.detach().clone().requires_grad_(True)
        x_ref = x.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        ref_model.zero_grad(set_to_none=True)

        with torch.autograd.graph.saved_tensors_hooks(record_pack, lambda t: t):
            _backward((model(x_fp8) * grad_mask).sum())
        _backward((ref_model(x_ref) * grad_mask).sum())

        assert x_fp8.grad is not None and x_ref.grad is not None
        self.assertLess((x_fp8.grad.float() - x_ref.grad.float()).abs().max().item(), 2e-2)
        self.assertIn(((mid_dim, in_dim), torch.float8_e4m3fn), saved_tensors)
        self.assertNotIn(((mid_dim, in_dim), torch.bfloat16), saved_tensors)
        self.assertNotIn(((in_dim, mid_dim), torch.bfloat16), saved_tensors)
        q_lora = cast(LoRALinear, model.q_proj)
        ref_q_lora = cast(LoRALinear, ref_model.q_proj)
        assert q_lora.lora_a.grad is not None and ref_q_lora.lora_a.grad is not None
        assert q_lora.lora_b.grad is not None and ref_q_lora.lora_b.grad is not None
        self.assertLess((q_lora.lora_a.grad - ref_q_lora.lora_a.grad).abs().max().item(), 2e-2)
        self.assertLess((q_lora.lora_b.grad - ref_q_lora.lora_b.grad).abs().max().item(), 2e-2)
        self.assertIsNone(q_lora.base.weight.grad)
        assert q_lora.base.bias is not None
        self.assertIsNone(q_lora.base.bias.grad)

        torch.compiler.reset()
        compiled_fp8: Any = torch.compile(model, fullgraph=True)
        x_comp = x.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        _backward((cast(torch.Tensor, compiled_fp8(x_comp)) * grad_mask).sum())
        assert x_comp.grad is not None and q_lora.lora_a.grad is not None and q_lora.lora_b.grad is not None
        self.assertLess((x_comp.grad.float() - x_ref.grad.float()).abs().max().item(), 2e-2)
        self.assertLess((q_lora.lora_a.grad - ref_q_lora.lora_a.grad).abs().max().item(), 2e-2)
        self.assertLess((q_lora.lora_b.grad - ref_q_lora.lora_b.grad).abs().max().item(), 2e-2)

        # merge_lora refuses in-place merge into FP8 and leaves sibling BF16 adapters untouched.
        o_lora = cast(LoRALinear, model.o_proj)
        o_weight_before = o_lora.base.weight.detach().clone()
        with self.assertRaisesRegex(ValueError, "quantized or FP8"):
            merge_lora(model)
        self.assertIsInstance(model.q_proj, LoRALinear)
        self.assertIsInstance(model.o_proj, LoRALinear)
        self.assertEqual((o_lora.base.weight - o_weight_before).abs().max().item(), 0.0)

    def test_multipass_attach_ambient_meta_device_root_guard_and_aliases(self) -> None:
        _manual_seed(41)

        # 1. Multi-pass attach_lora with default freeze_base=True keeps earlier adapters trainable.
        block = _ToyBlock(16, 24, 16)
        self.assertEqual(attach_lora(block, targets=("q_proj",), rank=2, alpha=4.0, seed=1), 1)
        self.assertEqual(attach_lora(block, targets=("o_proj",), rank=4, alpha=8.0, seed=2), 1)
        q_lora = cast(LoRALinear, block.q_proj)
        o_lora = cast(LoRALinear, block.o_proj)
        self.assertEqual(q_lora.rank, 2)
        self.assertEqual(o_lora.rank, 4)
        self.assertTrue(q_lora.lora_a.requires_grad and q_lora.lora_b.requires_grad)
        self.assertTrue(o_lora.lora_a.requires_grad and o_lora.lora_b.requires_grad)
        self.assertFalse(q_lora.base.weight.requires_grad)
        self.assertFalse(o_lora.base.weight.requires_grad)
        self.assertFalse(block.lm_head.weight.requires_grad)

        # 2. CPU base layers work cleanly when a non-CPU ambient default device (meta) is active.
        cpu_lin = Linear(16, 16)
        cpu_lin_gen = Linear(16, 16)
        cpu_block = _ToyBlock(16, 24, 16)
        with torch.device("meta"):
            wrapped_cpu = LoRALinear(cpu_lin, rank=4, alpha=8.0)
            wrapped_cpu_gen = LoRALinear(
                cpu_lin_gen, rank=4, alpha=8.0, generator=torch.Generator(device="cpu").manual_seed(9)
            )
            self.assertEqual(attach_lora(cpu_block, targets=("q_proj", "o_proj"), rank=4, alpha=8.0), 2)
        for mod in (wrapped_cpu, wrapped_cpu_gen, cast(LoRALinear, cpu_block.q_proj)):
            self.assertEqual(mod.lora_a.device.type, "cpu")
            self.assertEqual(mod.lora_b.device.type, "cpu")
            self.assertTrue(torch.isfinite(mod.lora_a).all().item())
        self.assertEqual(cpu_block(torch.randn(2, 16)).device.type, "cpu")

        # 3. Root LoRALinear is not double-wrapped and rejects merge_lora directly.
        self.assertEqual(attach_lora(q_lora, targets=("base",), rank=2), 0)
        self.assertIsInstance(q_lora.base, Linear)
        self.assertTrue(q_lora.lora_a.requires_grad and q_lora.lora_b.requires_grad)
        with self.assertRaisesRegex(ValueError, "parent module"):
            merge_lora(q_lora)

        # 4. Non-target alias before target alias does not block attachment, and shared aliases
        # share one LoRALinear, merge weight exactly once, and unwrap every alias.
        class _Branch(nn.Module):
            def __init__(self, proj: Linear) -> None:
                super().__init__()
                self.o_proj: nn.Module = proj

        class _AliasedModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                shared_a = Linear(16, 16)
                shared_b = Linear(16, 16)
                self.other: nn.Module = shared_a
                self.q_proj: nn.Module = shared_a
                self.branch1 = _Branch(shared_b)
                self.branch2 = _Branch(shared_b)

        aliased = _AliasedModel()
        self.assertEqual(attach_lora(aliased, targets=("q_proj", "o_proj"), rank=4, alpha=8.0, seed=3), 2)
        self.assertIsInstance(aliased.other, Linear)
        self.assertIsInstance(aliased.q_proj, LoRALinear)
        b1_o = cast(LoRALinear, aliased.branch1.o_proj)
        b2_o = cast(LoRALinear, aliased.branch2.o_proj)
        self.assertIs(b1_o, b2_o)

        with torch.no_grad():
            b1_o.lora_b.copy_(torch.randn_like(b1_o.lora_b) * 0.1)
            cast(LoRALinear, aliased.q_proj).lora_b.copy_(torch.randn_like(b1_o.lora_b) * 0.1)
        x = torch.randn(3, 16)
        with torch.no_grad():
            want_q = cast(torch.Tensor, aliased.q_proj(x))
            want_o = b1_o(x)

        self.assertEqual(merge_lora(aliased), 2)
        self.assertFalse(any(isinstance(m, LoRALinear) for m in aliased.modules()))
        self.assertIsInstance(aliased.q_proj, Linear)
        self.assertIsInstance(aliased.branch1.o_proj, Linear)
        self.assertIs(aliased.branch1.o_proj, aliased.branch2.o_proj)
        with torch.no_grad():
            self.assertLess((cast(torch.Tensor, aliased.q_proj(x)) - want_q).abs().max().item(), 1e-5)
            self.assertLess((cast(torch.Tensor, aliased.branch2.o_proj(x)) - want_o).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
