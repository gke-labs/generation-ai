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

"""vXPU executor server: receives artifacts, serves inference.

LoadModel is idempotent — the artifact's content digest identifies the
model, so a matching request reuses the loaded engine (sub-second)
instead of reloading. An idle reaper evicts the engine after
--keep-alive seconds so bursts amortize one load but idle accelerators
come back.

Usage:
    python -m vxpu.server --device cuda
"""

import argparse
import gc
import hashlib
import json
import os
import sys
import threading
import time
from concurrent import futures

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
import torch

from . import mtls, paged_kv, physplan, plan_pb2, segments, speculation, vxpu_pb2, vxpu_pb2_grpc, worker_memory, worker_pb2, worker_pb2_grpc, worker_server, xla_runtime
from .engine import Engine, SamplingParams
from .paged_kv import KVPoolExhaustedError
from .plan import ConfigError, Plan, env_text, probe_hardware

MAX_MESSAGE_BYTES = worker_server.MAX_MESSAGE_BYTES


class ExecutorServicer(vxpu_pb2_grpc.ExecutorServicer):
    def __init__(
        self,
        device: str = "cpu",
        keep_alive_s: int = 3600,
        work_dir: str = "/tmp/vxpu",
        modelstore_url: str = "",
        swap_config: worker_memory.SwapConfig | None = None,
        blob_dir: str = "",
        package_dir: str = "",
    ) -> None:
        self.device = device or default_device()
        self.work_dir = work_dir
        self.modelstore_url = modelstore_url.rstrip("/")
        self.blob_dir = blob_dir or env_text("VXPU_BLOB_DIR", "")[0]
        self.package_dir = package_dir or env_text("VXPU_AOTI_CACHE_DIR", "")[0]
        self.engine = None
        self.digest = None
        self.plan_hash: str = ""
        self.loading = None  # digest currently loading, if any
        self.load_error = None
        self.bytes_rehydrated = 0
        self.last_used = time.time()
        self.keep_alive_s = keep_alive_s
        self.lock = threading.Lock()
        self._stop_event = threading.Event()
        self.node_server = None  # ((artifact digest, nodes), the NodeServer) this executor serves (ServeNodes)
        self.serve_lock = threading.Lock()  # one ServeNodes at a time, start to finish
        self.range_server = None  # (the engine, its RangeServer): the loaded engine's range of layers (ServeRange)
        self.worker = worker_server.TensorWorkerServicer(
            default_device=device,
            keep_alive_s=keep_alive_s,
            swap_config=swap_config,
            blob_dir=self.blob_dir,
            package_dir=self.package_dir,
            modelstore_url=self.modelstore_url,
        )
        if self.keep_alive_s > 0:
            threading.Thread(target=self._reap_idle, daemon=True).start()

    def close(self) -> None:
        """Stops idle reaping, auxiliary servers, any loaded engine, and the shared TensorWorker."""
        self._stop_event.set()
        with self.lock:
            node_server = self.node_server
            self.node_server = None
            self._drop_engine()
        if node_server is not None:
            node_server[1].stop()
        self.worker.close()

    def _touch(self):
        self.last_used = time.time()

    def _load_state(self):
        """The current load state of the executor. The caller holds self.lock."""
        if self.engine is not None:
            return vxpu_pb2.LOAD_STATE_READY
        if self.loading:
            return vxpu_pb2.LOAD_STATE_LOADING
        if self.load_error:
            return vxpu_pb2.LOAD_STATE_FAILED
        return vxpu_pb2.LOAD_STATE_NONE

    def _drop_engine(self):
        """Drop the loaded engine, and stop the range server serving it
        (ServeRange), if any. The caller holds self.lock."""
        if self.range_server is not None:
            self.range_server[1].stop()
            self.range_server = None
        if self.engine is not None:
            self.engine.close()
        self.engine = None
        self.digest = None
        self.plan_hash = ""
        self.load_error = None
        self.bytes_rehydrated = 0

    def _reap_idle_once(
        self, range_messages: int, worker_activity: float
    ) -> tuple[int, float]:
        with self.lock:
            if self.range_server is not None:  # steps another engine sends this one's range count as use
                n = self.range_server[1].messages()
                if n != range_messages:
                    range_messages = n
                    self._touch()
            last_worker_activity, active_worker_rpc = self.worker.rpc_activity()
            if active_worker_rpc or last_worker_activity != worker_activity:
                worker_activity = last_worker_activity
                self._touch()
            idle = time.time() - self.last_used
            if (
                self.keep_alive_s > 0
                and self.engine is not None
                and not active_worker_rpc
                and idle > self.keep_alive_s
            ):
                print(f"[vxpu] evicting model after {idle:.0f}s idle",
                      flush=True)
                self._drop_engine()
                range_messages = 0
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return range_messages, worker_activity

    def _reap_idle(self) -> None:
        range_messages = 0
        worker_activity = 0.0
        while not self._stop_event.wait(5):
            range_messages, worker_activity = self._reap_idle_once(
                range_messages, worker_activity
            )

    def _load(self, digest: str, artifact_dir: str, total_bytes: int,
              plan_given: dict[str, str], plan_file: plan_pb2.PlanFile) -> None:
        try:
            print(f"[vxpu] loading {digest[:12]} "
                  f"({total_bytes / 1e9:.1f} GB of weights to rehydrate)",
                  flush=True)
            started = time.time()

            def on_progress(bytes_rehydrated):
                with self.lock:
                    if self.loading == digest:
                        self.bytes_rehydrated = bytes_rehydrated

            plan_hash = plan_file.plan_hash
            engine = Engine(artifact_dir, device=self.device,
                            plan_given=plan_given,
                            plan=plan_file,
                            progress_callback=on_progress,
                            worker=self.worker,
                            modelstore_url=self.modelstore_url,
                            aoti_cache_dir=self.package_dir or None,
                            blob_dir=self.blob_dir or None)
            adopted = False
            with self.lock:
                if self.loading == digest:
                    self.engine = engine
                    self.digest = digest
                    self.plan_hash = plan_hash
                    self.loading = None
                    self.bytes_rehydrated = engine.bytes_fetched
                    self._touch()  # idle clock starts after the work
                    adopted = True
            if not adopted:
                engine.close()
                return
            print(f"[vxpu] ready in {time.time() - started:.0f}s "
                  f"({engine.load_breakdown}; "
                  f"{engine.bytes_fetched / 1e9:.1f} GB downloaded)",
                  flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[vxpu] load failed: {e}", file=sys.stderr, flush=True)
            with self.lock:
                if self.loading == digest:
                    self.load_error = str(e)
                    self.loading = None

    def LoadModel(self, request, context):
        """Accepts the artifact and loads asynchronously. Callers check
        GetLoad or poll NewSession until the model is ready. No long-held RPC,
        so tunnels (port-forward) never sit idle."""
        try:
            if not request.HasField("plan_file"):
                context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                context.set_details("LoadModel requires plan_file; unplanned loads are not supported")
                return vxpu_pb2.LoadModelResponse(success=False)

            # the coordinator's plan is part of what is loaded: the same
            # artifact under another plan is another engine
            plan_given = dict(request.plan)
            plan_file = plan_pb2.PlanFile()
            plan_file.CopyFrom(request.plan_file)
            plan_hash = plan_file.plan_hash
            # the files are the artifact's alone; the engine is the artifact under its plan
            artifact_digest = hashlib.sha256(
                request.manifest_json.encode()
                + request.binding_json.encode()
                + request.prefill_graph
                + request.decode_graph
                + request.verify_graph
                + request.draft_graph).hexdigest()
            artifact_dir = os.path.join(self.work_dir, artifact_digest[:16])
            try:  # a plan this executor refuses fails the call, not the load behind it
                merged_given = dict(plan_given)
                for k, v in physplan.apply_env(plan_file).items():
                    if k in merged_given and merged_given[k] != v:
                        raise ConfigError(
                            f"plan switch {k}={v} conflicts with coordinator switch {k}={merged_given[k]}"
                        )
                    merged_given[k] = v
                plan_cfg = Plan(
                    self.device,
                    given=merged_given,
                    program=physplan.select_program(plan_file),
                    apply_process_knobs=False,
                    aoti_cache_dir=self.package_dir or None,
                    blob_dir=self.blob_dir or None,
                )
                speculation.check_plan_compatibility(plan_file, plan_cfg)
                if plan_file.programs:
                    segments.check_plan(plan_file, self.device, plan_cfg["aoti_cache_dir"])
                xla_runtime.check_sharding_plan(plan_file, self.device)
                binding_doc = None
                if request.binding_json and (
                    plan_file.HasField("kv_page_pool")
                    or speculation.validate_plan(plan_file) > 0
                ):
                    try:
                        binding_doc = json.loads(request.binding_json)
                    except json.JSONDecodeError as e:
                        raise ValueError(f"invalid binding_json: {e}") from e
                    if not isinstance(binding_doc, dict):
                        raise ValueError("binding_json must be a JSON object")
                if plan_file.HasField("kv_page_pool"):
                    paged_kv.resolve_plan_kv_pool(
                        plan_file,
                        binding_doc if binding_doc is not None else {},
                        int(plan_cfg["kv_pool_pages"]) or None,
                    )
                if speculation.validate_plan(plan_file) > 0:
                    try:
                        manifest_doc = (
                            json.loads(request.manifest_json)
                            if request.manifest_json
                            else {}
                        )
                    except json.JSONDecodeError as e:
                        raise ValueError(f"invalid manifest_json: {e}") from e
                    if not isinstance(manifest_doc, dict):
                        raise ValueError("manifest_json must be a JSON object")
                    speculation.resolve_speculation(
                        plan_file,
                        artifact_dir,
                        binding_doc if binding_doc is not None else {},
                        manifest=manifest_doc,
                        has_verify_graph=bool(request.verify_graph),
                        has_draft_graph=bool(request.draft_graph),
                    )
            except ValueError as e:  # ConfigError, and the plain ValueErrors of a switch's or plan's own checks
                context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                context.set_details(f"plan refused: {e}")
                return vxpu_pb2.LoadModelResponse(success=False)
            except FileNotFoundError as e:
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details(str(e))
                return vxpu_pb2.LoadModelResponse(success=False)
            plan_bytes = plan_file.SerializeToString()
            digest = hashlib.sha256(
                (artifact_digest + json.dumps(plan_given, sort_keys=True) + "\0" + plan_hash).encode()
                + b"\0"
                + plan_bytes
            ).hexdigest()
            with self.lock:
                self._touch()
                if self.engine is not None and digest == self.digest:
                    print(f"[vxpu] {digest[:12]} already loaded; reusing",
                          flush=True)
                    return vxpu_pb2.LoadModelResponse(success=True)
                if self.loading == digest:
                    return vxpu_pb2.LoadModelResponse(success=True)

                # Reset currently resident engine so NewSession will wait for this load.
                self._drop_engine()
                self.loading = digest
                self.load_error = None
                self.bytes_rehydrated = 0
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                os.makedirs(artifact_dir, exist_ok=True)
                artifact_files = [
                    ("manifest.json", request.manifest_json.encode()),
                    ("binding.json", request.binding_json.encode()),
                    ("prefill.pt2", request.prefill_graph),
                    ("decode.pt2", request.decode_graph),
                ]
                if request.verify_graph:
                    artifact_files.append(("verify.pt2", request.verify_graph))
                if request.draft_graph:
                    artifact_files.append(("draft.pt2", request.draft_graph))
                for name, data in artifact_files:
                    with open(os.path.join(artifact_dir, name), "wb") as f:
                        f.write(data)

                manifest = json.loads(request.manifest_json)
                total = sum(f["size"]
                            for f in manifest["files"].values())
                threading.Thread(
                    target=self._load,
                    args=(digest, artifact_dir, total, plan_given, plan_file),
                    daemon=True).start()
                return vxpu_pb2.LoadModelResponse(success=True)
        except Exception as e:  # noqa: BLE001
            print(f"[vxpu] LoadModel error: {e}", file=sys.stderr,
                  flush=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return vxpu_pb2.LoadModelResponse(success=False)

    def _artifact_dir(self, request):
        """The artifact a ServeNodes or DescribeNodes request carries, in
        the work directory (its manifest, binding and decode graph)."""
        digest = hashlib.sha256(request.manifest_json.encode() + request.binding_json.encode()
                                + request.decode_graph).hexdigest()
        artifact_dir = os.path.join(self.work_dir, "nodes-" + digest[:16])
        os.makedirs(artifact_dir, exist_ok=True)
        for name, data in (("manifest.json", request.manifest_json.encode()),
                           ("binding.json", request.binding_json.encode()), ("decode.pt2", request.decode_graph)):
            with open(os.path.join(artifact_dir, name), "wb") as f:
                f.write(data)
        return artifact_dir, digest

    def DescribeNodes(self, request, context):
        """Describe the artifact's decode step as nodes, for the coordinator
        (#394). If the request includes the prefill graph, also say where the
        step can be cut into ranges of whole layers (cuts.py, #387)."""
        from . import cuts, nodes
        try:
            artifact_dir, _ = self._artifact_dir(request)
            described = nodes.describe(nodes.decode_split(artifact_dir), json.loads(request.manifest_json),
                                       json.loads(request.binding_json))
            cuts_json = ""
            if request.prefill_graph:
                with open(os.path.join(artifact_dir, "prefill.pt2"), "wb") as f:
                    f.write(request.prefill_graph)
                cuts_json = json.dumps(cuts.describe(artifact_dir))
            return vxpu_pb2.DescribeNodesResponse(nodes_json=json.dumps(described), cuts_json=cuts_json)
        except Exception as e:  # noqa: BLE001
            print(f"[vxpu] DescribeNodes error: {e}", file=sys.stderr, flush=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return vxpu_pb2.DescribeNodesResponse()

    def ServeNodes(self, request, context):
        """Serve some of an artifact's decode-step nodes natively on a port
        of this machine (nodeserver.py): how the coordinator spreads a
        model over executors (#394). The nodes' residents are loaded and
        their packages built (or found cached) before it answers. One set
        at a time: a new one replaces the old, which stops first, so the
        two sets' residents never need to fit together. A second call for
        the same set waits for the first and gets its port. Like the
        executor itself, no authentication: the executors' network is
        private."""
        from . import nodeserver
        try:
            artifact_dir, digest = self._artifact_dir(request)
            key = (digest, tuple(request.nodes))
            with self.serve_lock:
                with self.lock:
                    current = self.node_server
                    if current is not None and current[0] == key:
                        return vxpu_pb2.ServeNodesResponse(port=current[1].port())
                    self.node_server = None
                if current is not None:
                    current[1].stop()
                server = nodeserver.start(
                    artifact_dir,
                    list(request.nodes),
                    cache_dir=self.package_dir or None,
                    blob_dir=self.blob_dir or None,
                )
                if not context.is_active():  # the caller gave up: no engine will be wired to these
                    server.stop()
                    context.set_code(grpc.StatusCode.CANCELLED)
                    context.set_details("the caller went away while the nodes loaded")
                    return vxpu_pb2.ServeNodesResponse()
                with self.lock:
                    self.node_server = (key, server)
            return vxpu_pb2.ServeNodesResponse(port=server.port())
        except ValueError as e:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(e))
            return vxpu_pb2.ServeNodesResponse()
        except Exception as e:  # noqa: BLE001
            print(f"[vxpu] ServeNodes error: {e}", file=sys.stderr, flush=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return vxpu_pb2.ServeNodesResponse()

    def ServeRange(self, request, context):
        """Serve the loaded engine's range of whole layers (set by its plan's
        VXPU_LAYER_RANGE) on a port of this machine, for the engine that runs
        the layers before it (rangeserver.py, #387). There is one server per
        loaded engine. Answers with the load state in its response while the
        engine is still loading."""
        from . import rangeserver
        with self.lock:
            state = self._load_state()
            if state == vxpu_pb2.LOAD_STATE_LOADING:
                return vxpu_pb2.ServeRangeResponse(state=vxpu_pb2.LOAD_STATE_LOADING)
            if state == vxpu_pb2.LOAD_STATE_FAILED:
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(f"model load failed: {self.load_error}")
                return vxpu_pb2.ServeRangeResponse()
            if state == vxpu_pb2.LOAD_STATE_NONE:
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details("call LoadModel first")
                return vxpu_pb2.ServeRangeResponse()
            engine = self.engine
            rng = engine.plan["layer_range"]
            if rng is None or rng[0] == 0:
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details("the loaded engine does not run a range after the first (VXPU_LAYER_RANGE=START:END, START > 0)")
                return vxpu_pb2.ServeRangeResponse()
            if self.range_server is None or self.range_server[0] is not engine:
                if self.range_server is not None:
                    self.range_server[1].stop()
                self.range_server = (engine, rangeserver.serve(engine))
            text = f"{rng[0]}:" + ("" if rng[1] is None else str(rng[1]))
            return vxpu_pb2.ServeRangeResponse(port=self.range_server[1].port(), layer_range=text,
                                                state=vxpu_pb2.LOAD_STATE_READY)

    def GetLoad(self, request, context):
        """Report the state of the model load on this executor: whether a
        model is loading, ready to serve, or failed to load."""
        with self.lock:
            state = self._load_state()
            return vxpu_pb2.GetLoadResponse(
                state=state,
                error=self.load_error or "",
                bytes_rehydrated=self.bytes_rehydrated,
                plan_hash=self.plan_hash if state == vxpu_pb2.LOAD_STATE_READY else "",
            )

    def Describe(self, request, context):
        """What this executor runs on, for the coordinator's machine
        database (#394): the same probe its plans record."""
        return vxpu_pb2.DescribeResponse(hardware_json=json.dumps(probe_hardware(self.device)))

    def NewSession(
        self,
        request: vxpu_pb2.NewSessionRequest,
        context: grpc.ServicerContext,
    ) -> vxpu_pb2.NewSessionResponse:
        with self.lock:
            state = self._load_state()
            if state == vxpu_pb2.LOAD_STATE_LOADING:
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details("model still loading")
                return vxpu_pb2.NewSessionResponse()
            if state == vxpu_pb2.LOAD_STATE_FAILED:
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(f"model load failed: {self.load_error}")
                return vxpu_pb2.NewSessionResponse()
            if state == vxpu_pb2.LOAD_STATE_NONE:
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details("call LoadModel first")
                return vxpu_pb2.NewSessionResponse()
            session_id = ""
            weights: list[worker_pb2.NamedTensorMeta] = []
            kv_cache: list[worker_pb2.NamedTensorMeta] = []
            functions: list[worker_pb2.FunctionInfo] = []
            try:
                self._touch()
                assert self.engine is not None
                session_id = self.engine.new_session()
                plan_hash = self.plan_hash
                worker_session_id = session_id if self.engine.worker is self.worker else ""
                if request.include_worker_handles and worker_session_id:
                    weights, kv_cache, functions = self.engine.describe_session_handles(
                        session_id
                    )
            except Exception as e:  # noqa: BLE001
                if session_id and self.engine is not None:
                    try:
                        self.engine.close_session(session_id)
                    except Exception:  # noqa: BLE001
                        pass
                print(f"[vxpu] NewSession error: {e}", file=sys.stderr,
                      flush=True)
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(str(e))
                return vxpu_pb2.NewSessionResponse()

        print(f"[vxpu] new session {session_id}", flush=True)
        return vxpu_pb2.NewSessionResponse(
            session_id=session_id,
            plan_hash=plan_hash,
            worker_session_id=worker_session_id,
            weights=weights,
            kv_cache=kv_cache,
            functions=functions,
        )

    def ExecuteChat(self, request, context):
        with self.lock:
            if self.engine is None:
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details("call LoadModel first")
                return vxpu_pb2.ExecuteChatResponse()
            self._touch()
            engine = self.engine

        if not request.HasField("request"):
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("missing request in ExecuteChatRequest")
            return vxpu_pb2.ExecuteChatResponse()
        req = request.request

        if req.max_new_tokens <= 0:
            max_new_tokens = 96
        elif req.max_new_tokens > 4096:
            max_new_tokens = 4096
        else:
            max_new_tokens = req.max_new_tokens

        try:
            reply = engine.chat(
                req.session_id, req.text,
                max_new_tokens=max_new_tokens,
                raw_prompt=req.raw_prompt,
                telemetry=request.telemetry)
            chat_resp = vxpu_pb2.ChatResponse(
                text=reply["text"],
                session_tokens=reply["session_tokens"],
                new_prompt_tokens=reply["new_prompt_tokens"],
                generated=reply["generated"],
                prefill_ms=float(reply["prefill_ms"]),
                ms_per_token=float(reply["ms_per_token"]),
                peak_gpu_bytes=int(reply.get("peak_gpu_bytes", 0)),
                finish_reason=reply.get("finish_reason", vxpu_pb2.FINISH_REASON_UNSPECIFIED))
            if reply.get("speculation") is not None:
                chat_resp.speculation.CopyFrom(reply["speculation"])
            return vxpu_pb2.ExecuteChatResponse(
                response=chat_resp,
                telemetry_json=json.dumps(reply["telemetry"]) if "telemetry" in reply else "")
        except KVPoolExhaustedError as e:
            context.set_code(grpc.StatusCode.RESOURCE_EXHAUSTED)
            context.set_details(str(e))
            return vxpu_pb2.ExecuteChatResponse()
        except ValueError as e:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(e))
            return vxpu_pb2.ExecuteChatResponse()
        except Exception as e:  # noqa: BLE001
            print(f"[vxpu] ExecuteChat error: {e}", file=sys.stderr, flush=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return vxpu_pb2.ExecuteChatResponse()

    def TokenizeChat(self, request, context):
        with self.lock:
            if self.engine is None:
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details("call LoadModel first")
                return vxpu_pb2.TokenizeChatResponse()
            self._touch()
            engine = self.engine

        if not request.messages:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("missing messages in TokenizeChatRequest")
            return vxpu_pb2.TokenizeChatResponse()

        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        add_gen_prompt = (request.add_generation_prompt
                          if request.HasField("add_generation_prompt") else True)
        kwargs = {}
        if request.chat_template_kwargs_json:
            try:
                parsed = json.loads(request.chat_template_kwargs_json)
                if isinstance(parsed, dict):
                    kwargs = parsed
            except Exception as e:  # noqa: BLE001
                context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                context.set_details(f"invalid chat_template_kwargs_json: {e}")
                return vxpu_pb2.TokenizeChatResponse()
        try:
            input_ids = engine.tokenize_chat(
                messages, add_generation_prompt=add_gen_prompt, **kwargs)
            return vxpu_pb2.TokenizeChatResponse(input_ids=input_ids)
        except ValueError as e:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(e))
            return vxpu_pb2.TokenizeChatResponse()
        except Exception as e:  # noqa: BLE001
            print(f"[vxpu] TokenizeChat error: {e}", file=sys.stderr, flush=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return vxpu_pb2.TokenizeChatResponse()

    def GetVocab(self, request, context):
        with self.lock:
            if self.engine is None:
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details("call LoadModel first")
                return vxpu_pb2.GetVocabResponse()
            self._touch()
            engine = self.engine

        try:
            pieces, special_ids = engine.get_vocab_pieces()
            return vxpu_pb2.GetVocabResponse(
                pieces=pieces,
                special_token_ids=sorted(special_ids))
        except ValueError as e:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(e))
            return vxpu_pb2.GetVocabResponse()
        except Exception as e:  # noqa: BLE001
            print(f"[vxpu] GetVocab error: {e}", file=sys.stderr, flush=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return vxpu_pb2.GetVocabResponse()

    def Execute(self, request, context):
        with self.lock:
            if self.engine is None:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION,
                              "call LoadModel first")
            self._touch()
            engine = self.engine

        if not request.HasField("request"):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT,
                          "missing request in ExecuteRequest")
        req = request.request

        if req.HasField("max_new_tokens"):
            max_new_tokens = max(0, req.max_new_tokens)
        else:
            max_new_tokens = 20  # transformers' max_length default
        max_new_tokens = min(max_new_tokens, 4096)
        params = SamplingParams(
            do_sample=(req.do_sample
                       if req.HasField("do_sample") else None),
            temperature=(req.temperature
                         if req.HasField("temperature") else None),
            top_k=req.top_k if req.HasField("top_k") else None,
            top_p=req.top_p if req.HasField("top_p") else None,
            repetition_penalty=(req.repetition_penalty
                                if req.HasField("repetition_penalty")
                                else None),
            seed=req.seed if req.HasField("seed") else None)
        ignore_eos = req.ignore_eos if req.HasField("ignore_eos") else False
        profile_decode_steps = max(0, int(request.profile_decode_steps))
        try:
            for chunk in engine.generate(
                    req.session_id, list(req.input_ids),
                    max_new_tokens, params, list(req.eos_token_id),
                    telemetry=request.telemetry,
                    ignore_eos=ignore_eos,
                    record_run=request.record_run,
                    profile_decode_steps=profile_decode_steps):
                if not context.is_active():
                    return
                self._touch()  # a long stream is not idle
                if chunk["done"]:
                    gen_resp = vxpu_pb2.GenerateResponse(
                        done=True,
                        finish_reason=chunk["finish_reason"],
                        prompt_tokens=chunk["prompt_tokens"],
                        prefilled_tokens=chunk["prefilled_tokens"],
                        generated=chunk["generated"],
                        prefill_ms=float(chunk["prefill_ms"]),
                        ms_per_token=float(chunk["ms_per_token"]),
                        peak_gpu_bytes=int(chunk.get("peak_gpu_bytes", 0)))
                    if chunk.get("speculation") is not None:
                        gen_resp.speculation.CopyFrom(chunk["speculation"])
                    exec_resp = vxpu_pb2.ExecuteResponse(
                        response=gen_resp,
                        telemetry_json=(json.dumps(chunk["telemetry"])
                                        if chunk.get("telemetry") else ""))
                    if chunk.get("run_record") is not None:
                        exec_resp.run_record.CopyFrom(chunk["run_record"])
                    if chunk.get("decode_profile") is not None:
                        exec_resp.decode_profile.CopyFrom(chunk["decode_profile"])
                    yield exec_resp
                else:
                    gen_resp = vxpu_pb2.GenerateResponse(
                        token_ids=chunk["token_ids"])
                    yield vxpu_pb2.ExecuteResponse(response=gen_resp)
        except KVPoolExhaustedError as e:
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(e))
        except ValueError as e:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        except Exception as e:  # noqa: BLE001
            print(f"[vxpu] Execute error: {e}", file=sys.stderr, flush=True)
            context.abort(grpc.StatusCode.INTERNAL, str(e))


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if xla_runtime.is_torch_xla_available():
        return "tpu"
    return "cpu"


def build_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for the unified Executor and TensorWorker server."""
    parser = argparse.ArgumentParser(description="vXPU unified Executor and TensorWorker server")
    parser.add_argument("--host", default="[::]", help="host address to bind")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument(
        "--device",
        default="",
        help="default PyTorch device (cuda, xla, tpu, or cpu); empty resolves lazily on first LoadModel or session",
    )
    parser.add_argument(
        "--keep-alive",
        type=int,
        default=3600,
        help="seconds to keep an idle model or TensorWorker session alive",
    )
    parser.add_argument(
        "--work-dir",
        default="/tmp/vxpu",
        help="directory where received artifacts are staged",
    )
    parser.add_argument(
        "--tls-dir",
        default="",
        help="directory containing ca.crt, tls.crt, and tls.key for coordinator mTLS; empty serves plaintext",
    )
    parser.add_argument(
        "--modelstore",
        default="",
        help="base URL of modelstore for fetching tokenizer and generation config files",
    )
    worker_server.add_worker_arguments(parser)
    return parser


def create_server(
    *,
    device: str = "",
    keep_alive_s: int = 3600,
    work_dir: str = "/tmp/vxpu",
    modelstore_url: str = "",
    server_mtls: mtls.ServerMTLS | None = None,
    swap_config: worker_memory.SwapConfig | None = None,
    blob_dir: str = "",
    package_dir: str = "",
    max_workers: int = 10,
) -> tuple[grpc.Server, ExecutorServicer]:
    """Creates one gRPC server hosting Executor, TensorWorker, and Health services."""
    options = [
        ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
        ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
        # Clients ping to keep port-forward tunnels alive through
        # long LoadModel calls; accept them.
        ("grpc.http2.min_recv_ping_interval_without_data_ms", 10000),
        ("grpc.keepalive_permit_without_calls", 1),
        ("grpc.http2.max_pings_without_data", 0),
    ]
    interceptors = [server_mtls.interceptor] if server_mtls is not None else None
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        interceptors=interceptors,
        options=options,
    )
    servicer = ExecutorServicer(
        device=device,
        keep_alive_s=keep_alive_s,
        work_dir=work_dir,
        modelstore_url=modelstore_url,
        swap_config=swap_config,
        blob_dir=blob_dir,
        package_dir=package_dir,
    )
    vxpu_pb2_grpc.add_ExecutorServicer_to_server(servicer, server)
    worker_pb2_grpc.add_TensorWorkerServicer_to_server(servicer.worker, server)
    health_servicer = health.HealthServicer()
    health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    return server, servicer


def main() -> None:
    args = build_parser().parse_args()
    swap_config = worker_server.swap_config_from_args(args)
    server_mtls: mtls.ServerMTLS | None = (
        mtls.load_server_mtls(args.tls_dir) if args.tls_dir else None
    )
    server, servicer = create_server(
        device=args.device,
        keep_alive_s=args.keep_alive,
        work_dir=args.work_dir,
        modelstore_url=args.modelstore,
        server_mtls=server_mtls,
        swap_config=swap_config,
        blob_dir=args.blob_dir,
        package_dir=args.package_dir,
    )
    print(f"[vxpu] executor on {args.host}:{args.port} (device={servicer.device}, "
          f"keep-alive={args.keep_alive}s, "
          f"threads={torch.get_num_threads()}, "
          f"mtls={server_mtls is not None})",
          flush=True)
    bind_addr = f"{args.host}:{args.port}"
    port = mtls.bind_port(server, bind_addr, server_mtls)
    if port == 0:
        bind_addr = f"[::]:{args.port}"
        port = mtls.bind_port(server, bind_addr, server_mtls)
    if port == 0:
        raise RuntimeError(f"failed to bind executor server on {bind_addr}")
    server.start()
    try:
        server.wait_for_termination()
    finally:
        servicer.close()


if __name__ == "__main__":
    main()
