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

"""Export entry point for DeepSeek-V4.1-Flash (model_type ``deepseek_v41``).

There is no transformers implementation of this model; the exporter
captures the model maker's own reference module, carried as a fork in
``third_party/deepseek_v41`` with plain-aten versions of its kernels and
static cache state (see that repository's vxpu branch). The flow is the
transformers one: build on the meta device, harvest the constant
buffers, export prefill and decode, put the constants back, and bind
every parameter to the checkpoint by its own name. Routed experts are
``stacked`` banks assembled from the per-expert checkpoint tensors.

The model's arguments come from ``model_args.json`` next to a local
checkpoint when present (test fixtures), else from the fork's
``inference/config.json``, which is the released model's.
"""

from collections.abc import Mapping, Sequence
import contextlib
import json
import os
import sys
import types
from typing import Any

import torch

from . import plan_pb2
from .plan import require_model_source
from .speculation import DrafterSpec, ProgramCallable

FORK = os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "deepseek_v41", "inference")
MODEL_TYPE = "deepseek_v41"


def _fork():
    """Import the fork's modules (they import each other by bare name)."""
    path = os.path.abspath(os.environ.get("VXPU_DEEPSEEK_V41", FORK))
    if not os.path.isfile(os.path.join(path, "model.py")):
        msg = (
            f"deepseek_v41 source not found at {path}; run "
            f"`git submodule update --init vxpu/third_party/deepseek_v41`."
        )
        if require_model_source():
            raise RuntimeError(msg)
        raise ImportError(msg)
    if path not in sys.path:
        sys.path.insert(0, path)
    os.environ.setdefault("DEEPSEEK_KERNELS", "aten")
    import model as ds_model  # noqa: F401
    return ds_model


@contextlib.contextmanager
def bf16_default():
    """The reference runner sets torch's default dtype to bf16 for the whole
    run and the kernels size their outputs from it; construction, eager
    runs and export must happen under the same setting."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def has_drafter(args: Any) -> bool:
    """Whether the checkpoint's ModelArgs configures a DSpark drafter."""
    return bool(args.n_mtp_layers and args.dspark_block_size)


def model_args(repo_or_dir: str, max_cache_len: int, model_type_args: Any = None, step_tokens: int = 1) -> Any:
    """ModelArgs for the checkpoint: ``model_args.json`` beside a local
    checkpoint, else the fork's released config."""
    ds = _fork()
    local = os.path.join(repo_or_dir, "model_args.json") if os.path.isdir(repo_or_dir) else None
    path = local if local and os.path.exists(local) else os.path.join(os.path.dirname(ds.__file__), "config.json")
    with open(path) as f:
        raw = json.load(f)
    raw = {k: v for k, v in raw.items() if k in ds.ModelArgs.__dataclass_fields__}
    raw.update(max_batch_size=1, max_seq_len=max_cache_len, temperature=0, window_slack=step_tokens - 1)
    return ds.ModelArgs(**raw)


class Prefill(torch.nn.Module):
    """input_ids [1, L], cache_position [L] (always 0..L-1: this model's prefill starts at 0)."""

    def __init__(self, model: Any, drafter: bool = False):
        super().__init__()
        self.model = model
        self.drafter = drafter

    def forward(self, input_ids: torch.Tensor, cache_position: torch.Tensor) -> torch.Tensor:
        _, logits, main_hidden = self.model(input_ids, 0)
        if self.drafter:
            self.model.spec_observe(main_hidden, 0)
        return logits.unsqueeze(1)  # [1, 1, vocab]: the last position's logits


class Decode(torch.nn.Module):
    """input_ids [1, S], cache_position [1]: S tokens per row (one, or a token and the drafts to
    verify), each row's from its own position. Returns every token's logits, [1, S, vocab]. With
    the drafter, it also writes the step's hidden states into the drafter's rings."""

    def __init__(self, model: Any, drafter: bool = False):
        super().__init__()
        self.model = model
        self.drafter = drafter

    def forward(self, input_ids: torch.Tensor, cache_position: torch.Tensor) -> torch.Tensor:
        _, logits, main_hidden = self.model(input_ids, cache_position)
        if self.drafter:
            self.model.spec_observe(main_hidden, cache_position)
        return logits if input_ids.size(1) > 1 else logits.unsqueeze(1)


class Draft(torch.nn.Module):
    """input_ids [1, 1], cache_position [1]: row's next token and its position.
    Returns the drafter's proposed tokens after it, [1, block]. Reads the
    drafter's rings and writes no state."""

    def __init__(self, model: Any):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, cache_position: torch.Tensor) -> torch.Tensor:
        tokens, _, _ = self.model.spec_draft(input_ids.view(-1), cache_position)
        return tokens[:, 1:]


def build(repo_or_dir: str, tokenizer: Any, max_cache_len: int, step_tokens: int = 1) -> tuple[Any, dict[str, torch.Tensor], Any]:
    """The model on the meta device with its constant buffers harvested.
    Returns (wrapper-less model, {buffer name: value})."""
    ds = _fork()
    args = model_args(repo_or_dir, max_cache_len, step_tokens=step_tokens)
    with torch.device("meta"), bf16_default():
        model = ds.Transformer(args, tokenizer).eval()
    # remove_duplicate=False: layers share one rotary table object (the fork
    # caches it), and every name needs its value
    constants = {name: buf.detach().clone()
                 for name, buf in model.named_buffers(remove_duplicate=False) if not buf.is_meta}
    model.to("meta")
    return model, constants, args


def set_routing(model, routing):
    for layer in list(model.layers) + list(model.mtp):
        layer.ffn.routing = routing


def checkpoint_view(model, manifest_tensors):
    """(direct, merged) as export.checkpoint_view returns them, for this
    model: every parameter is named as in the checkpoint, except the
    expert banks, which stack the per-expert tensors."""
    import re
    direct, merged = {}, {}
    names = set(manifest_tensors)
    for name in names:
        direct[name] = name
    bank = re.compile(r"^(?P<prefix>(?:layers|mtp)\.\d+\.ffn)\.experts\.(?P<i>\d+)\.(?P<proj>w[123])\.(?P<kind>weight|scale)$")
    groups = {}
    for name in names:
        m = bank.match(name)
        if m:
            key = f"{m['prefix']}.{m['proj']}" + ("" if m["kind"] == "weight" else "_scale")
            groups.setdefault(key, []).append((int(m["i"]), name))
            direct.pop(name, None)
    for key, parts in groups.items():
        merged[key] = {"parts": [[n] for _, n in sorted(parts)], "cat_dim": 0, "stack": True}
    return direct, merged


def _hc_sinkhorn_op(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """The fork's hc_split_sinkhorn signature, routed to vxpu::hc_sinkhorn."""
    return torch.ops.vxpu.hc_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)


def _rotary_op(x, freqs_cis, inverse=False):
    """The fork's apply_rotary_emb signature, routed to vxpu::rotary."""
    y = torch.ops.vxpu.rotary(x, freqs_cis, inverse)
    x.copy_(y)
    return x


def _head_forward(self, x, full_logits=False):
    """ParallelHead.forward (single process) with the linear as
    vxpu::head_linear over the bf16 weight."""
    if not full_logits:
        x = x[:, -1]
    return torch.ops.vxpu.head_linear(x, self.weight)


def _set_head(head, on):
    """The output head traced as vxpu::head_linear with its weight in the
    checkpoint's bf16 (the fork widens it to fp32 at construction, which
    the engine would then hold and read at twice the bytes)."""
    if on and not hasattr(head, "_vxpu_weight"):
        # kept outside the module's parameters, so the fp32 original is not
        # lifted into the exported graphs as a second, unused head
        head.__dict__["_vxpu_weight"] = head.weight
        w = head.weight
        head.weight = torch.nn.Parameter(torch.empty(w.shape, dtype=torch.bfloat16, device=w.device),
                                         requires_grad=False)
        head.forward = types.MethodType(_head_forward, head)
    elif not on and hasattr(head, "_vxpu_weight"):
        head.weight = head._vxpu_weight
        del head._vxpu_weight
        del head.forward


def set_external(model, on):
    """Route the expert evaluation and the n-gram lookups of every layer
    through the vxpu ops (see ops.py), or back to the module's own paths.
    The exporter traces with them on, so the graphs carry calls instead of
    the banks and tables; the engine answers the calls. The dense fp8
    linears, the hyper-connection mixing and the output head become ops
    too, for their device kernels."""
    from . import ops
    ds = _fork()
    ds.linear_fn = torch.ops.vxpu.fp8_linear if on else None  # every dense fp8 linear
    ds.grouped_linear_fn = torch.ops.vxpu.fp8_grouped_linear if on else None  # the attention's wo_a
    # the hyper-connection mixing: the fork calls it through a module-level
    # name, so it is swapped for the op while tracing and restored after
    if not hasattr(ds, "_vxpu_hc_split_sinkhorn"):
        ds._vxpu_hc_split_sinkhorn = ds.hc_split_sinkhorn
    ds.hc_split_sinkhorn = _hc_sinkhorn_op if on else ds._vxpu_hc_split_sinkhorn
    # rotary embeddings: swapped for vxpu::rotary while tracing and restored after
    if not hasattr(ds, "_vxpu_apply_rotary_emb"):
        ds._vxpu_apply_rotary_emb = ds.apply_rotary_emb
    ds.apply_rotary_emb = _rotary_op if on else ds._vxpu_apply_rotary_emb
    if getattr(ds, "world_size", 1) == 1:
        _set_head(model.head, on)
    for layer in list(model.layers) + list(model.mtp):
        layer.ffn.experts_fn = torch.ops.vxpu.moe_experts if on else None
    for layer in model.layers:
        if layer.engram is not None:
            layer.engram.embed.rows_fn = torch.ops.vxpu.engram_rows if on else None
            ops.ENGRAM_DIM[layer.layer_id] = layer.engram.embed.dim


def external_spec(model: Any, view: tuple[dict[str, str], dict[str, Any]], args: Any, drafter: bool = False) -> dict[str, dict[str, Any]]:
    """What the graphs call out for, from the checkpoint view: per layer,
    the expert banks (stacked specs) and the engram table (tensor names).
    With the drafter, its stages' banks too, by their layer ids (after the
    backbone's).
    Complete or an error: the graphs no longer reference these tensors,
    so the classifier's unbound check does not see a checkpoint that
    lacks them, and the failure would otherwise arrive on the executor
    after the whole fetch."""
    import re
    direct, merged = view
    experts, engram = {}, {}
    bank = re.compile(r"^(layers|mtp)\.(\d+)\.ffn\.(w[123](?:_scale)?)$")
    for key, spec in merged.items():
        m = bank.match(key)
        if m and (m.group(1) == "layers" or drafter):
            layer_id = int(m.group(2)) + (args.n_layers if m.group(1) == "mtp" else 0)
            experts.setdefault(str(layer_id), {})[m.group(3)] = spec
    problems = []
    for layer in list(model.layers) + (list(model.mtp) if drafter else []):
        want = {n for n, p in layer.ffn.named_parameters() if re.fullmatch(r"w[123](_scale)?", n)}
        got = experts.get(str(layer.layer_id), {})
        n_experts = args.get_moe_config(layer.layer_id)[0]
        for name in sorted(want - set(got)):
            problems.append(f"layers.{layer.layer_id}.ffn.{name}: no expert tensors in the checkpoint")
        for name, spec in got.items():
            if len(spec["parts"]) != n_experts:
                problems.append(f"layers.{layer.layer_id}.ffn.{name}: {len(spec['parts'])} of {n_experts} experts")
    for layer in model.layers:
        if layer.engram is not None:
            prefix = f"layers.{layer.layer_id}.engram.embed."
            if prefix + "weight" not in direct or prefix + "scale" not in direct:
                problems.append(f"{prefix}weight/scale: not in the checkpoint")
                continue
            engram[str(layer.layer_id)] = {"weight": direct[prefix + "weight"], "scale": direct[prefix + "scale"],
                                           "num_embeddings": layer.engram.embed.num_embeddings,
                                           "dim": layer.engram.embed.dim}
    if problems:
        raise RuntimeError(f"external tensors missing from the checkpoint (artifact would be incomplete): {problems[:5]}")
    return {"experts": experts, "engram": engram}


def ref_forward_batched(moe, x_in, weights, indices):
    """Reference batched expert routing using PyTorch ops when native CPU kernels are unavailable."""
    table = moe.expert_table
    n, topk = indices.shape
    sel = (indices - moe.experts_start_idx).flatten().tolist()
    deq_w1 = torch.stack([moe._dequant(table.tensor(e, "w1"), table.tensor(e, "w1_scale")) for e in sel])
    deq_w3 = torch.stack([moe._dequant(table.tensor(e, "w3"), table.tensor(e, "w3_scale")) for e in sel])
    deq_w2 = torch.stack([moe._dequant(table.tensor(e, "w2"), table.tensor(e, "w2_scale")) for e in sel])
    xi = x_in.repeat_interleave(topk, dim=0).unsqueeze(-1)
    gate = torch.bmm(deq_w1, xi).squeeze(-1)
    up = torch.bmm(deq_w3, xi).squeeze(-1)
    h = moe._ffn(gate, up, weights.flatten())
    d = torch.bmm(deq_w2, h.unsqueeze(-1)).squeeze(-1).float()
    y = torch.zeros(n, moe.dim, dtype=torch.float32, device=x_in.device)
    return y.index_add_(0, torch.arange(n, device=x_in.device).repeat_interleave(topk), d)


def ref_forward_grouped(moe, x_in, weights, indices):
    """Reference grouped expert routing using PyTorch ops when native CPU kernels are unavailable."""
    table = moe.expert_table
    n, topk = indices.shape
    flat = (indices - moe.experts_start_idx).flatten()
    order = flat.argsort(stable=True)
    token = order // topk
    wgt = weights.flatten()[order]
    E = moe.n_local_experts
    counts = torch.zeros(E, dtype=torch.int64, device=flat.device).scatter_add_(0, flat, torch.ones_like(flat))
    offs = counts.cumsum(0).tolist()
    x_sorted = x_in[token]
    y = torch.zeros(n, moe.dim, dtype=torch.float32, device=x_in.device)
    r0 = 0
    for e in range(E):
        r1 = offs[e]
        if r1 > r0:
            xe = x_sorted[r0:r1]
            we_1 = moe._dequant(table.tensor(e, "w1"), table.tensor(e, "w1_scale"))
            we_3 = moe._dequant(table.tensor(e, "w3"), table.tensor(e, "w3_scale"))
            we_2 = moe._dequant(table.tensor(e, "w2"), table.tensor(e, "w2_scale"))
            ge = torch.mm(xe, we_1.t())
            ue = torch.mm(xe, we_3.t())
            he = moe._ffn(ge, ue, wgt[r0:r1])
            de = torch.mm(he, we_2.t()).float()
            y.index_add_(0, token[r0:r1], de)
        r0 = r1
    return y


def host_experts(layer_id, args, table=None):
    """The fork's MoE module for `layer_id` holding an ExpertTable on the host
    and nothing else real; its own routings compute on them."""
    ds = _fork()
    with torch.device("meta"), bf16_default():
        moe = ds.MoE(layer_id, args)
    if table is None:
        return moe
    moe.expert_table = table
    moe.intermediate_size = table.intermediate_size
    w1_dtype = table.w1_dtype or torch.uint8
    w1_scale_dtype = table.w1_scale_dtype or torch.float8_e8m0fnu
    w2_scale_dtype = table.w2_scale_dtype or torch.float8_e8m0fnu
    w3_scale_dtype = table.w3_scale_dtype or torch.float8_e8m0fnu
    for name in ("w1", "w2", "w3"):
        setattr(moe, name, torch.nn.Parameter(torch.empty(0, dtype=w1_dtype, device="cpu"), requires_grad=False))
    setattr(moe, "w1_scale", torch.nn.Parameter(torch.empty(0, dtype=w1_scale_dtype, device="cpu"), requires_grad=False))
    setattr(moe, "w2_scale", torch.nn.Parameter(torch.empty(0, dtype=w2_scale_dtype, device="cpu"), requires_grad=False))
    setattr(moe, "w3_scale", torch.nn.Parameter(torch.empty(0, dtype=w3_scale_dtype, device="cpu"), requires_grad=False))
    moe.residents = lambda: list(table.kernel_args())
    moe._forward_batched = lambda x_in, weights, indices: ref_forward_batched(moe, x_in, weights, indices)
    moe._forward_grouped = lambda x_in, weights, indices: ref_forward_grouped(moe, x_in, weights, indices)
    return moe


def host_engram(layer_id, num_embeddings, dim, weight=None, scale=None):
    """The fork's n-gram table module for `layer_id` over host tensors."""
    ds = _fork()
    with torch.device("meta"), bf16_default():
        embed = ds.ParallelEngramEmbedding(num_embeddings, dim)
    if weight is None:
        weight = torch.empty((0, dim), dtype=torch.uint8, device="cpu")
    if scale is None:
        scale = torch.empty((0, dim // embed.block_size), dtype=torch.uint8, device="cpu")
    embed.weight = torch.nn.Parameter(weight, requires_grad=False)
    embed.scale = torch.nn.Parameter(scale, requires_grad=False)
    embed.table_id = layer_id
    return embed


def export_graphs(model: Any, max_cache_len: int, min_prefill_len: int, step_tokens: int = 1, drafter: bool = False) -> tuple[torch.export.ExportedProgram, torch.export.ExportedProgram, torch.export.ExportedProgram | None, torch.export.ExportedProgram | None]:
    """Prefill (symbolic length) and decode programs, and with the drafter
    the draft program and verify program (else None). The expert banks and the
    n-gram tables stay out of the graphs (set_external): the executor places
    them."""
    import torch.fx.experimental._config as fx_config
    fx_config.backed_size_oblivious = True
    if drafter:
        min_prefill_len = max(min_prefill_len, 4)
    seq = torch.export.Dim("seq", min=min_prefill_len, max=max_cache_len)
    set_external(model, True)
    try:
        return _export_graphs(model, seq, step_tokens, drafter)
    finally:
        set_external(model, False)


def _export_graphs(model: Any, seq: Any, step_tokens: int, drafter: bool) -> tuple[torch.export.ExportedProgram, torch.export.ExportedProgram, torch.export.ExportedProgram | None, torch.export.ExportedProgram | None]:
    with bf16_default():
        set_routing(model, "grouped")
        # keyword arguments, as the engine calls the graphs
        prefill = torch.export.export(
            Prefill(model, drafter), (),
            kwargs={"input_ids": torch.zeros(1, 8, dtype=torch.long, device="meta"),
                    "cache_position": torch.arange(8, device="meta")},
            dynamic_shapes={"input_ids": {1: seq}, "cache_position": {0: seq}},
            strict=False)
        set_routing(model, "batched")
        positions = {"cache_position": torch.zeros(1, dtype=torch.long, device="meta")}
        decode = torch.export.export(
            Decode(model, drafter), (),
            kwargs={"input_ids": torch.zeros(1, 1, dtype=torch.long, device="meta"), **positions},
            strict=False)
        draft = None
        verify = None
        if drafter:
            draft = torch.export.export(
                Draft(model), (),
                kwargs={"input_ids": torch.zeros(1, 1, dtype=torch.long, device="meta"), **positions},
                strict=False)
            verify = torch.export.export(
                Decode(model, drafter=True), (),
                kwargs={"input_ids": torch.zeros(1, step_tokens, dtype=torch.long, device="meta"), **positions},
                strict=False)
    return prefill, decode, draft, verify


def binding_extras(args: Any, step_tokens: int = 1, drafter: bool = False) -> dict[str, Any]:
    """What the engine must know beyond the tensor classes."""
    return {
        **({"step_tokens": step_tokens} if (drafter or step_tokens > 1) else {}),
        **({"draft": {"block": args.dspark_block_size}} if drafter else {}),
        "model_type": MODEL_TYPE,
        # The prefill graph starts at position 0: a changed prefix means a
        # fresh session, not a suffix prefill.
        "prefill_from_zero": True,
        "quantization": {"quant_method": "fp8", "block_size": [32, 32],
                         "expert_dtype": args.expert_dtype or "fp8", "scale_fmt": "ue8m0"},
    }


class DeepSeekDrafterAdapter:
    """Model-specific drafter contract for DeepSeek-V4.1 DSpark artifacts."""

    def drafter_spec(
        self,
        artifact_dir: str,
        binding: Mapping[str, object],
        manifest: Mapping[str, object] | None = None,
        draft_artifact: str = "",
        has_verify_graph: bool = False,
        has_draft_graph: bool = False,
    ) -> DrafterSpec | None:
        """Reads DSpark drafter and verify program facts from binding.json and artifact_dir."""
        del manifest
        if draft_artifact:
            raise ValueError(
                "deepseek_v41 uses its embedded DSpark drafter and does not accept draft_artifact"
            )
        draft_meta = binding.get("draft")
        step_tokens_raw = binding.get("step_tokens")
        draft_path = os.path.join(artifact_dir, "draft.pt2")
        verify_path = os.path.join(artifact_dir, "verify.pt2")
        draft_present = has_draft_graph or os.path.isfile(draft_path)
        verify_present = has_verify_graph or os.path.isfile(verify_path)
        if (
            draft_meta is None
            and not draft_present
            and not verify_present
        ):
            return None
        if not isinstance(draft_meta, Mapping):
            raise ValueError(
                f"artifact {artifact_dir!r} has malformed draft metadata in binding.json"
            )
        block = draft_meta.get("block")
        if not isinstance(block, int) or isinstance(block, bool) or block <= 0:
            raise ValueError(
                f"artifact {artifact_dir!r} has invalid draft.block={block!r} in binding.json"
            )
        if (
            not isinstance(step_tokens_raw, int)
            or isinstance(step_tokens_raw, bool)
            or step_tokens_raw <= 1
        ):
            raise ValueError(
                f"artifact {artifact_dir!r} has invalid step_tokens={step_tokens_raw!r} in binding.json"
            )
        if not draft_present:
            raise ValueError(f"artifact {artifact_dir!r} is missing draft.pt2")
        if not verify_present:
            raise ValueError(f"artifact {artifact_dir!r} is missing verify.pt2")
        return DrafterSpec(
            draft_program="draft.pt2",
            verify_program="verify.pt2",
            draft_block=block,
            verify_step_tokens=step_tokens_raw,
        )

    def load_draft_runtime(
        self,
        spec: DrafterSpec,
        device: str,
        *,
        cas_dir: str | None = None,
        draft_program: plan_pb2.Program | None = None,
        kv_page_pool: plan_pb2.KVPagePoolPlan | None = None,
        aoti_cache_dir: str | None = None,
        blob_dir: str | None = None,
    ) -> None:
        """Returns None because DeepSeek-V4.1 uses its embedded draft.pt2 program."""
        del spec, device, cas_dir, draft_program, kv_page_pool, aoti_cache_dir, blob_dir
        return None

    def draft_tokens(
        self,
        draft_module: ProgramCallable,
        token_id: int,
        position: int,
        depth: int,
        device: str,
    ) -> list[int]:
        """Runs draft.pt2 and returns the first depth proposed token IDs."""
        proposals = draft_module(
            input_ids=torch.tensor([[token_id]], dtype=torch.long, device=device),
            cache_position=torch.tensor([position], dtype=torch.long, device=device),
        )
        if proposals.ndim != 2 or proposals.shape[0] != 1 or proposals.shape[1] < depth:
            raise ValueError(
                f"draft.pt2 returned shape {tuple(proposals.shape)}, expected [1, >= {depth}]"
            )
        return [int(t) for t in proposals[0, :depth].tolist()]

    def verify_logits(
        self,
        verify_module: ProgramCallable,
        token_id: int,
        draft_ids: Sequence[int],
        position: int,
        step_tokens: int,
        device: str,
    ) -> torch.Tensor:
        """Runs verify.pt2 on [token_id, *draft_ids] padded to step_tokens rows."""
        row = [token_id, *draft_ids]
        if len(row) < step_tokens:
            row.extend([0] * (step_tokens - len(row)))
        return verify_module(
            input_ids=torch.tensor([row], dtype=torch.long, device=device),
            cache_position=torch.tensor([position], dtype=torch.long, device=device),
        )


def drafter_adapter() -> DeepSeekDrafterAdapter:
    """Returns the DeepSeek-V4.1 DSpark drafter adapter."""
    return DeepSeekDrafterAdapter()
