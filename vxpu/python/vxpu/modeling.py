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

"""A transformers-shaped front for a model running on vXPU.

    from transformers import AutoTokenizer
    from vxpu import AutoModelForCausalLM      # the only changed line

    model = AutoModelForCausalLM.from_pretrained("google/gemma-4-31B-it")
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-31B-it")
    inputs = tokenizer("What is your favorite condiment?", return_tensors="pt")
    out = model.generate(inputs.input_ids, max_new_tokens=30)
    tokenizer.batch_decode(out, skip_special_tokens=True)[0]

from_pretrained exports the weightless artifact (meta device, cached
under ~/.cache/vxpu), ships it to the router, and waits for the
executor; generate sends token ids and gets token ids back, with the
same torch loop and sampling rules transformers applies, run on
whatever hardware the router placed the model on. The tokenizer, the
chat template, tools, and streamers are the ordinary transformers
objects; this class only replaces the model.
"""

from collections.abc import Callable
import json
import os
import shutil
import tempfile
from typing import Any
import warnings

import torch

from . import client as vxpu_client, plan as vxpu_plan, plan_pb2, server_target, vxpu_pb2
from .client import ARTIFACT_FILES, Client, PortForward

DEFAULT_ROUTER_TARGET = "pod/vxpu-router"


def _export_into(repo_id, artifact_dir, max_cache_len, revision):
    """Export into a private scratch directory, then move only the four
    artifact files into artifact_dir.

    A failed or interrupted export is therefore retried next time
    instead of being shipped half-written, concurrent exports (two
    kernels) do not share a scratch path, and nothing but those four
    files is ever removed from a directory the caller named.
    """
    from .export import export_artifact

    os.makedirs(artifact_dir, exist_ok=True)
    scratch = tempfile.mkdtemp(prefix=".exporting-", dir=artifact_dir)
    try:
        export_artifact(repo_id, scratch, max_cache_len, revision)
        for name in ARTIFACT_FILES:
            os.replace(os.path.join(scratch, name),
                       os.path.join(artifact_dir, name))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


class VxpuModelForCausalLM:
    """Looks enough like a PreTrainedModel for generate()-based code."""

    def __init__(
        self,
        repo_id: str,
        client: Client,
        session: Any,
        config: Any,
        generation_config: Any,
        forward: PortForward | None = None,
        artifact_dir: str | None = None,
    ) -> None:
        self.name_or_path = repo_id
        self.client: Client = client
        self.session = session
        self.config = config
        self.generation_config = generation_config
        self.artifact_dir = artifact_dir
        self._forward: PortForward | None = forward
        # Inputs are plain token ids on the CPU; placement is the
        # router's concern, so code that does `.to(model.device)` works.
        self.device = torch.device("cpu")
        self.dtype = torch.bfloat16
        self.last = None  # statistics of the latest generate()
        # execution telemetry mode on each generate(): vxpu_pb2.TELEMETRY_NONE,
        # vxpu_pb2.TELEMETRY_SUMMARY, or vxpu_pb2.TELEMETRY_TRACE
        # (it arrives as self.last.telemetry)
        self.collect_telemetry = vxpu_pb2.TELEMETRY_NONE

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        *,
        router: str | None = None,
        router_admin: str | None = None,
        artifact_dir: str | None = None,
        plan: str | None = None,
        max_cache_len: int = 2048,
        revision: str = "main",
        timeout: int = 3600,
        progress: Callable[[str], Any] = print,
        **unused: Any,
    ) -> "VxpuModelForCausalLM":
        """Export (if needed), ship, and wait for the model.

        router: router target ("host:port", "grpc://host:port", or
        "k8s://[namespace/][svc|pod/]name[:port][?context=CTX]"), or None
        to read VXPU_SERVER (or VXPU_ROUTER) and otherwise port-forward to
        pod/vxpu-router with kubectl.
        router_admin: "host:port" of a vxpu-router admin port (VXPU_ROUTER_ADMIN overrides).
        artifact_dir: where the exported artifact lives/goes (default
        ~/.cache/vxpu/artifacts/<repo>/<revision>/<max_cache_len>). Only
        the four artifact files are ever written there.
        plan: optional path to a physical execution plan file (.pb or .json)
        that the executor runs instead of the router's default pass-through plan.
        max_cache_len: the session's token capacity, fixed at export.
        Placement keyword arguments (device_map, dtype,
        attn_implementation, ...) are accepted and ignored: the executor
        decides those. Hub authentication arguments are not accepted;
        log in with `huggingface-cli login` or set HF_TOKEN.
        """
        from transformers import GenerationConfig
        from transformers.models.auto.configuration_auto import (
            CONFIG_MAPPING)

        hub_kwargs = {"token", "use_auth_token", "cache_dir", "proxies",
                      "force_download", "local_files_only"}
        if hub_kwargs & set(unused):
            raise ValueError(
                f"vxpu: {sorted(hub_kwargs & set(unused))} are not "
                "supported here; authenticate with `huggingface-cli "
                "login` or HF_TOKEN, which the export and the executor "
                "both honour")
        if unused:
            progress(f"vxpu: ignoring from_pretrained arguments "
                     f"{sorted(unused)}; placement, dtype and attention "
                     "are the executor's decision")

        # Validate the router target before exporting so malformed URIs fail fast.
        router_spec = server_target.resolve_server_spec(router or "")
        parsed_target = (
            server_target.parse_server_target(router_spec)
            if router_spec
            else None
        )

        artifact_dir = artifact_dir or os.path.join(
            os.path.expanduser("~/.cache/vxpu/artifacts"),
            repo_id.replace("/", "--"), revision, str(max_cache_len))
        if not all(os.path.exists(os.path.join(artifact_dir, name))
                   for name in ARTIFACT_FILES):
            progress(f"vxpu: exporting {repo_id}@{revision} on the meta "
                     f"device (no weights) to {artifact_dir}")
            _export_into(repo_id, artifact_dir, max_cache_len, revision)

        # Everything that can fail without the cluster happens before
        # the tunnel is opened or the executor is asked to load. The
        # config comes from the artifact itself (the executor runs
        # exactly that); generation_config is still fetched from the
        # Hub until it is part of the manifest.
        plan_file: plan_pb2.PlanFile | None = None
        if plan is not None:
            from . import physplan
            plan_file = physplan.read_plan_file(plan)
        with open(os.path.join(artifact_dir, "manifest.json")) as f:
            manifest = json.load(f)
        config = CONFIG_MAPPING[
            manifest["config"]["model_type"]].from_dict(manifest["config"])
        try:
            generation_config = GenerationConfig.from_pretrained(
                repo_id, revision=manifest["source"].get(
                    "commit_sha", revision))
        except OSError:
            generation_config = GenerationConfig()

        forward: PortForward | None = None
        router_admin = (
            router_admin or vxpu_plan.env_text("VXPU_ROUTER_ADMIN", None)[0]
        )
        if parsed_target is not None:
            resolved_router, forward = vxpu_client.open_server_target(
                parsed_target
            )
        else:
            forward = vxpu_client.PortForward(DEFAULT_ROUTER_TARGET)
            try:
                resolved_router = forward.start()
            except RuntimeError as e:
                raise RuntimeError(
                    "no vxpu-router reachable: pass router='host:port', "
                    "set VXPU_SERVER, or run `vxpu up` first") from e
        client: Client | None = None
        try:
            client = Client(
                resolved_router, timeout=timeout, internal_address=router_admin
            )
            session = client.load_artifact(
                artifact_dir, progress=progress, plan_file=plan_file
            )
        except BaseException:
            try:
                if client is not None:
                    client.close()
            finally:
                if forward is not None:
                    forward.stop()
            raise
        return cls(repo_id, client, session, config, generation_config,
                   forward=forward, artifact_dir=artifact_dir)

    # --- the generate() surface --------------------------------------

    @torch.no_grad()
    def generate(self, input_ids=None, attention_mask=None,
                 max_new_tokens=None, max_length=None, do_sample=None,
                 temperature=None, top_k=None, top_p=None,
                 repetition_penalty=None, eos_token_id=None,
                 streamer=None, seed=None, generation_config=None,
                 inputs=None, **kwargs):
        """transformers.GenerationMixin.generate for batch size 1.

        Returns a LongTensor of shape [1, prompt + new], prompt first,
        exactly like transformers, so `out[0][input_len:]` and
        `tokenizer.batch_decode(out)` work unchanged. Sampling settings
        default to the model's generation_config, as in transformers.
        A `streamer` (e.g. transformers.TextStreamer) receives the
        prompt, then each new token, then end().
        """
        if input_ids is None:
            input_ids = inputs
        if input_ids is None:
            raise ValueError("generate() needs input_ids")
        ids = torch.as_tensor(input_ids)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        if ids.shape[0] != 1:
            raise NotImplementedError(
                "vxpu sessions generate one sequence at a time "
                f"(got batch size {ids.shape[0]})")
        if attention_mask is not None:
            mask = torch.as_tensor(attention_mask).reshape(-1)
            if mask.numel() == ids.shape[1] and not bool(mask.all()):
                # Left padding would shift positions; strip it.
                ids = ids[:, mask.bool()]
        # Processor outputs (token_type_ids, mm_token_type_ids) and
        # local-execution knobs that do not change the tokens are
        # accepted silently; anything else (min_new_tokens, ...) warns.
        unsupported = sorted(k for k in kwargs
                             if k not in ("cache_implementation",
                                          "pad_token_id", "use_cache",
                                          "num_beams", "token_type_ids",
                                          "mm_token_type_ids"))
        if unsupported:
            warnings.warn(f"vxpu: ignoring generate() arguments "
                          f"{unsupported}")
        if kwargs.get("num_beams", 1) not in (None, 1):
            raise NotImplementedError("vxpu generates greedy/sampled "
                                      "sequences; num_beams > 1 is not "
                                      "supported")

        # Length and sampling resolve as in transformers: explicit
        # kwargs, then the generation_config passed in, else the
        # model's own (which the user may have edited).
        gc = generation_config or self.generation_config
        prompt_len = ids.shape[1]
        if max_new_tokens is None:
            max_new_tokens = getattr(gc, "max_new_tokens", None)
        if max_new_tokens is None:
            if max_length is None:
                max_length = getattr(gc, "max_length", 20) or 20
            max_new_tokens = max_length - prompt_len
            if max_new_tokens <= 0:
                raise ValueError(
                    f"max_length ({max_length}) is not larger than the "
                    f"prompt ({prompt_len} tokens); pass max_new_tokens")
        do_sample = gc.do_sample if do_sample is None else do_sample
        temperature = (gc.temperature if temperature is None
                       else temperature)
        top_k = gc.top_k if top_k is None else top_k
        top_p = gc.top_p if top_p is None else top_p
        repetition_penalty = (gc.repetition_penalty
                              if repetition_penalty is None
                              else repetition_penalty)
        if eos_token_id is None:
            eos_token_id = getattr(gc, "eos_token_id", None)
        extra_eos = []
        if eos_token_id is not None:
            extra_eos = ([eos_token_id] if isinstance(eos_token_id, int)
                         else list(eos_token_id))

        prompt = ids[0].tolist()
        if streamer is not None:
            streamer.put(ids)
        new_ids = []
        if self.collect_telemetry not in (None, vxpu_pb2.TELEMETRY_NONE):
            stream = self.session.execute_ids(
                prompt, max_new_tokens=max_new_tokens, do_sample=do_sample,
                temperature=temperature, top_k=top_k, top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_token_id=extra_eos, seed=seed, telemetry=self.collect_telemetry)
        else:
            stream = self.session.generate_ids(
                prompt, max_new_tokens=max_new_tokens, do_sample=do_sample,
                temperature=temperature, top_k=top_k, top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_token_id=extra_eos, seed=seed)
        for token_id in stream:
            new_ids.append(token_id)
            if streamer is not None:
                streamer.put(torch.tensor([token_id]))
        if streamer is not None:
            streamer.end()
        self.last = self.session.last
        return torch.tensor([prompt + new_ids], dtype=torch.long)

    # --- small PreTrainedModel conveniences ---------------------------

    @property
    def plan_hash(self) -> str | None:
        """Identity of the plan the loaded engine reported, or None."""
        return self.session.plan_hash

    def can_generate(self):
        return True

    def eval(self):
        return self

    def to(self, *args, **kwargs):
        # Placement belongs to the router; `.to("cuda")` is a no-op.
        return self

    def new_session(self):
        """Start a fresh KV cache (e.g. a new, unrelated conversation).
        Not required: generate() reuses whatever prefix matches."""
        self.session = self.client.new_session()
        return self

    def __call__(self, *args, **kwargs):
        raise NotImplementedError(
            "vxpu exposes generate(), not forward(): the executor runs "
            "the exported prefill/decode graphs and does not return logits")

    def close(self) -> None:
        try:
            self.client.close()
        finally:
            if self._forward is not None:
                forward = self._forward
                self._forward = None
                forward.stop()

    def __repr__(self):
        return (f"VxpuModelForCausalLM({self.name_or_path!r}, "
                f"router={self.client.address!r}, "
                f"session={self.session.session_id!r})")


AutoModelForCausalLM = VxpuModelForCausalLM
