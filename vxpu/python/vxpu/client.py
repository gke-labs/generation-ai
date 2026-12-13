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

"""Thin Python client for a vXPU router/executor.

No torch, no CUDA: ships an exported artifact directory over gRPC and
chats with the model wherever the router placed it. Mirrors the Go CLI
(``vxpu ask``) for use from notebooks and scripts.

    from vxpu.client import Client
    client = Client("localhost:50051")
    session = client.load_artifact("gemma-4-31b-it/")
    print(session.chat("Is the sky blue?").text)
"""

from collections.abc import Callable
import json
import os
import re
import subprocess
import threading
import time
from typing import Any, IO
import weakref

import grpc

from . import plan, plan_pb2, server_target, vxpu_pb2, vxpu_pb2_grpc

MAX_MESSAGE_BYTES = 128 * 1024 * 1024
ARTIFACT_FILES = ("manifest.json", "binding.json", "prefill.pt2",
                  "decode.pt2")

_FINISH_REASON_LABELS: dict[vxpu_pb2.FinishReason, str] = {
    vxpu_pb2.FINISH_REASON_UNSPECIFIED: "",
    vxpu_pb2.FINISH_REASON_EOS: "eos",
    vxpu_pb2.FINISH_REASON_LENGTH: "length",
    vxpu_pb2.FINISH_REASON_CACHE_LIMIT: "cache_limit",
}


def finish_reason_label(reason: vxpu_pb2.FinishReason) -> str:
    """Return the lowercase label for a FinishReason, or '' when unspecified."""
    label = _FINISH_REASON_LABELS.get(reason)
    if label is not None:
        return label
    return str(reason)


class Reply:
    """One turn's result: the text plus the executor's own timings."""

    def __init__(self, response: vxpu_pb2.ChatResponse) -> None:
        self.text: str = response.text
        self.session_tokens: int = response.session_tokens
        self.new_prompt_tokens: int = response.new_prompt_tokens
        self.generated: int = response.generated
        self.prefill_ms: float = response.prefill_ms
        self.ms_per_token: float = response.ms_per_token
        self.finish_reason: vxpu_pb2.FinishReason = response.finish_reason

    def __repr__(self) -> str:
        reason = finish_reason_label(self.finish_reason)
        return (f"Reply(generated={self.generated}, "
                f"finish_reason={reason!r}, "
                f"ms_per_token={self.ms_per_token:.1f}, "
                f"text={self.text!r})")

    def _repr_markdown_(self) -> str:  # notebooks render this
        label = finish_reason_label(self.finish_reason)
        reason = f", finish_reason={label}" if label else ""
        return (f"{self.text}\n\n*({self.generated} tokens{reason}, "
                f"{self.ms_per_token:.0f} ms/token on the executor, "
                f"prefill {self.prefill_ms:.0f} ms, "
                f"{self.session_tokens} tokens in session)*")


class Session:
    """A conversation: the executor keeps its KV cache between turns."""

    def __init__(self, client: "Client", session_id: str,
                 plan_hash: str | None = None) -> None:
        self.client = client
        self.session_id = session_id
        self.plan_hash: str | None = plan_hash
        self.last = None  # GenerateStats of the latest generate_ids

    def chat(self, text, max_new_tokens=96, raw_prompt=False, timeout=None):
        """Run one turn.

        With ``raw_prompt=False`` (default) ``text`` is the user's
        message; the executor applies the model's chat template and
        remembers the transcript. With ``raw_prompt=True`` ``text`` is
        the complete rendered prompt (you applied the chat template,
        perhaps with tools); send the whole rendered conversation each
        turn and the executor prefills only what is new.
        """
        try:
            response = self.client.stub.Chat(
                vxpu_pb2.ChatRequest(session_id=self.session_id, text=text,
                                     max_new_tokens=max_new_tokens,
                                     raw_prompt=raw_prompt),
                timeout=timeout or self.client.timeout)
        except grpc.RpcError as e:
            if e.code() == grpc.StatusCode.FAILED_PRECONDITION:
                raise RuntimeError(
                    "the executor no longer has the model loaded (idle "
                    "eviction or restart); call client.load_artifact(...) "
                    f"again for a fresh session: {e.details()}") from e
            raise
        return Reply(response)

    def generate(self, prompt, max_new_tokens=96, timeout=None):
        """Raw text in, text out: ``prompt`` is already templated."""
        return self.chat(prompt, max_new_tokens=max_new_tokens,
                         raw_prompt=True, timeout=timeout).text

    def generate_ids(self, input_ids, max_new_tokens=None, do_sample=None,
                     temperature=None, top_k=None, top_p=None,
                     repetition_penalty=None, eos_token_id=(), seed=None,
                     ignore_eos=None, timeout=None):
        """transformers' generate() over the wire, streamed.

        ``input_ids`` is the complete prompt as a list of ints (the
        client owns the tokenizer). Yields newly generated ids one at a
        time; after the stream ends, ``self.last`` holds the final
        statistics (finish_reason, prefilled_tokens, timings).
        Parameters left as None follow the model's generation_config,
        exactly as model.generate(input_ids) would.
        """
        for token_id in self._stream_ids(
                input_ids, max_new_tokens=max_new_tokens, do_sample=do_sample,
                temperature=temperature, top_k=top_k, top_p=top_p,
                repetition_penalty=repetition_penalty, eos_token_id=eos_token_id,
                seed=seed, ignore_eos=ignore_eos, timeout=timeout,
                telemetry=vxpu_pb2.TELEMETRY_NONE, admin=False):
            yield token_id

    def execute_ids(self, input_ids, max_new_tokens=None, do_sample=None,
                    temperature=None, top_k=None, top_p=None,
                    repetition_penalty=None, eos_token_id=(), seed=None,
                    ignore_eos=None, timeout=None, telemetry=vxpu_pb2.TELEMETRY_NONE):
        """Internal call to Executor.Execute on the router's admin port or executor.

        For internal tuning and test vectors (vectors_test record --telemetry).
        With ``telemetry=vxpu_pb2.TELEMETRY_SUMMARY``, the executor records execution
        telemetry, which arrives as ``self.last.telemetry`` (a dict, format
        vxpu-telemetry/1). ``telemetry=vxpu_pb2.TELEMETRY_TRACE`` also records each decode
        step's expert selections, in order.
        """
        if self.client.internal_stub is None:
            raise RuntimeError(
                "no router admin address configured; pass internal_address to "
                "Client (or set VXPU_ROUTER_ADMIN / pass --router-admin to vectors_test record)")
        for token_id in self._stream_ids(
                input_ids, max_new_tokens=max_new_tokens, do_sample=do_sample,
                temperature=temperature, top_k=top_k, top_p=top_p,
                repetition_penalty=repetition_penalty, eos_token_id=eos_token_id,
                seed=seed, ignore_eos=ignore_eos, timeout=timeout,
                telemetry=telemetry, admin=True):
            yield token_id

    def _stream_ids(self, input_ids, max_new_tokens=None, do_sample=None,
                    temperature=None, top_k=None, top_p=None,
                    repetition_penalty=None, eos_token_id=(), seed=None,
                    ignore_eos=None, timeout=None,
                    telemetry=vxpu_pb2.TELEMETRY_NONE, admin=False):
        request = vxpu_pb2.GenerateRequest(
            session_id=self.session_id,
            input_ids=[int(i) for i in input_ids],
            eos_token_id=[int(i) for i in eos_token_id])
        # Only set what the caller gave: unset fields follow the
        # model's generation_config on the executor (0 is a valid
        # max_new_tokens and a valid seed).
        for name, value in (("max_new_tokens", max_new_tokens),
                            ("do_sample", do_sample),
                            ("temperature", temperature),
                            ("top_k", top_k), ("top_p", top_p),
                            ("repetition_penalty", repetition_penalty),
                            ("seed", seed),
                            ("ignore_eos", ignore_eos)):
            if value is not None:
                setattr(request, name, value)
        self.last = None
        to = timeout or self.client.timeout
        try:
            if admin:
                exec_req = vxpu_pb2.ExecuteRequest(request=request, telemetry=telemetry)
                stream = self.client.internal_stub.Execute(exec_req, timeout=to)
            else:
                stream = self.client.stub.Generate(request, timeout=to)
            for msg in stream:
                resp = msg.response if admin else msg
                if resp.done:
                    self.last = GenerateStats(resp, telemetry_json=msg.telemetry_json if admin else "")
                else:
                    for token_id in resp.token_ids:
                        yield int(token_id)
        except grpc.RpcError as e:
            if e.code() == grpc.StatusCode.FAILED_PRECONDITION:
                raise RuntimeError(
                    "the executor no longer has the model loaded (idle "
                    "eviction or restart); call client.load_artifact(...) "
                    f"again for a fresh session: {e.details()}") from e
            if e.code() == grpc.StatusCode.UNIMPLEMENTED:
                name = "Execute" if admin else "Generate"
                raise RuntimeError(
                    f"the router or executor does not implement {name}; "
                    "rebuild both images from this version of vxpu") from e
            if e.code() == grpc.StatusCode.INVALID_ARGUMENT:
                # Bad sampling parameters or an over-long prompt: the
                # executor's message is the useful part.
                raise ValueError(e.details()) from e
            raise


class GenerateStats:
    """Statistics of one Generate or Execute call, from the final stream message."""

    def __init__(self, response: vxpu_pb2.GenerateResponse, telemetry_json: str = "") -> None:
        self.finish_reason: vxpu_pb2.FinishReason = response.finish_reason
        self.prompt_tokens: int = response.prompt_tokens
        self.prefilled_tokens: int = response.prefilled_tokens
        self.generated: int = response.generated
        self.prefill_ms: float = response.prefill_ms
        self.ms_per_token: float = response.ms_per_token
        # the executor's execution telemetry, when an internal call asked for it
        self.telemetry = json.loads(telemetry_json) if telemetry_json else None

    def __repr__(self) -> str:
        reason = finish_reason_label(self.finish_reason)
        return (f"GenerateStats(finish_reason={reason!r}, "
                f"prompt_tokens={self.prompt_tokens}, "
                f"prefilled_tokens={self.prefilled_tokens}, "
                f"generated={self.generated}, "
                f"prefill_ms={self.prefill_ms:.0f}, "
                f"ms_per_token={self.ms_per_token:.1f})")



def check_shippable(manifest):
    """An artifact exported from a local checkpoint directory binds its
    weights to file:// paths on the exporting machine; an executor
    elsewhere cannot read them. Such artifacts run in-process
    (``vxpu.engine.Engine``) and are refused here before anything is
    sent, rather than failing on the executor after it has evicted the
    model it was serving."""
    local = sorted({f["source"] for f in manifest.get("files", {}).values()
                    if f.get("source", "").startswith("file://")})
    if local:
        raise ValueError(
            "artifact binds weights to local files, which the executor "
            f"cannot read ({local[0]}{', ...' if len(local) > 1 else ''}); "
            "export from a Hub repo id to ship it, or run it in-process")

class Client:
    def __init__(
        self,
        address: str | None = None,
        timeout: float = 1800,
        internal_address: str | None = None,
    ) -> None:
        spec = server_target.resolve_server_spec(address or "")
        self._forward: PortForward | None = None
        if spec:
            resolved_address, self._forward = open_server_target(
                server_target.parse_server_target(spec)
            )
        else:
            resolved_address = "localhost:50051"
        self.address: str = resolved_address
        self.internal_address: str | None = (
            internal_address or plan.env_text("VXPU_ROUTER_ADMIN", None)[0]
        )
        self.timeout: float = timeout
        channel_options = [
            ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
            ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
            # Keep port-forward tunnels alive through long LoadModel
            # calls; both router and executor permit this cadence.
            ("grpc.keepalive_time_ms", 60000),
            ("grpc.keepalive_timeout_ms", 20000),
            ("grpc.keepalive_permit_without_calls", 1),
        ]
        channel: grpc.Channel | None = None
        internal_channel: grpc.Channel | None = None
        try:
            channel = grpc.insecure_channel(
                resolved_address, options=channel_options
            )
            self.channel = channel
            self.stub = vxpu_pb2_grpc.EngineStub(channel)
            if self.internal_address:
                internal_channel = grpc.insecure_channel(
                    self.internal_address, options=channel_options
                )
                self.internal_channel = internal_channel
                self.internal_stub = vxpu_pb2_grpc.ExecutorStub(
                    internal_channel
                )
            else:
                self.internal_channel = None
                self.internal_stub = None
        except BaseException:
            try:
                if internal_channel is not None:
                    internal_channel.close()
            finally:
                try:
                    if channel is not None:
                        channel.close()
                finally:
                    if self._forward is not None:
                        forward = self._forward
                        self._forward = None
                        forward.stop()
            raise

    def close(self) -> None:
        try:
            try:
                self.channel.close()
            finally:
                if self.internal_channel is not None:
                    self.internal_channel.close()
        finally:
            if self._forward is not None:
                forward = self._forward
                self._forward = None
                forward.stop()

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        self.close()

    def load_artifact(
        self,
        artifact_dir: str,
        poll_interval: int = 15,
        progress: Callable[[str], Any] = print,
        plan_file: plan_pb2.PlanFile | None = None,
    ) -> Session:
        """Ship an artifact and wait until the model is ready.

        LoadModel returns once the router has placed the executor and
        handed it the artifact; the executor then rehydrates weights
        asynchronously. NewSession is the readiness poll (it reports
        FAILED_PRECONDITION while loading). Returns a ready Session.
        """
        files = {}
        for name in ARTIFACT_FILES:
            with open(os.path.join(artifact_dir, name), "rb") as f:
                files[name] = f.read()
        check_shippable(json.loads(files["manifest.json"]))
        graph_mb = (len(files["prefill.pt2"]) + len(files["decode.pt2"])) / 1e6
        progress(f"shipping artifact {artifact_dir} ({graph_mb:.0f} MB of "
                 "graphs; weights stay remote)")
        started = time.time()
        req = vxpu_pb2.LoadModelRequest(
            manifest_json=files["manifest.json"].decode(),
            binding_json=files["binding.json"].decode(),
            prefill_graph=files["prefill.pt2"],
            decode_graph=files["decode.pt2"],
        )
        if plan_file is not None:
            req.plan_file.CopyFrom(plan_file)
        self.stub.LoadModel(req, timeout=self.timeout, wait_for_ready=True)
        progress(f"executor placed and artifact delivered "
                 f"({time.time() - started:.0f}s); rehydrating weights...")

        deadline = started + self.timeout
        while True:
            try:
                session = self.new_session()
                break
            except grpc.RpcError as e:
                if e.code() != grpc.StatusCode.FAILED_PRECONDITION:
                    raise
                if time.time() > deadline:
                    raise TimeoutError(
                        f"model not ready after {self.timeout}s: "
                        f"{e.details()}") from e
            progress(f"  loading... ({time.time() - started:.0f}s)")
            time.sleep(poll_interval)
        progress(f"model ready in {time.time() - started:.0f}s")
        return session

    def new_session(self) -> Session:
        response = self.stub.NewSession(vxpu_pb2.NewSessionRequest(),
                                        timeout=60)
        return Session(self, response.session_id,
                       plan_hash=response.plan_hash or None)

    def tokenize_chat(self, messages, model="", add_generation_prompt=True,
                      chat_template_kwargs=None, timeout=None):
        """Turns chat messages into prompt token ids using the model's chat template."""
        cms = [vxpu_pb2.ChatMessage(role=m.get("role", ""), content=m.get("content", ""))
               for m in messages]
        kwargs_json = json.dumps(chat_template_kwargs) if chat_template_kwargs else ""
        req = vxpu_pb2.TokenizeChatRequest(
            model=model,
            messages=cms,
            add_generation_prompt=add_generation_prompt,
            chat_template_kwargs_json=kwargs_json)
        resp = self.stub.TokenizeChat(req, timeout=timeout or self.timeout)
        return list(resp.input_ids)

    def get_vocab(self, model="", timeout=None):
        """Gets the vocabulary pieces and special token ids for the model."""
        req = vxpu_pb2.GetVocabRequest(model=model)
        resp = self.stub.GetVocab(req, timeout=timeout or self.timeout)
        return list(resp.pieces), set(resp.special_token_ids)


def _drain_stdout(stream: IO[str]) -> None:
    """Drains a child process pipe until EOF so kubectl never blocks on a full pipe."""
    try:
        for _ in stream:
            pass
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _terminate_process(
    proc: subprocess.Popen[str],
    drain_threads: list[threading.Thread] | None = None,
) -> None:
    """Kills and reaps a port-forward child process and closes its stdout pipe."""
    try:
        if proc.poll() is None:
            proc.kill()
    except OSError:
        pass
    try:
        proc.wait()
    except OSError:
        pass
    if drain_threads:
        drain_threads[0].join(timeout=1.0)
        if not drain_threads[0].is_alive():
            return
    if proc.stdout is not None:
        try:
            proc.stdout.close()
        except (OSError, ValueError):
            pass


class PortForward:
    """``kubectl port-forward`` to the router, as a context manager.

    For notebooks outside the cluster. Inside the cluster, connect to
    the router Service directly (``vxpu-router:50051``).
    """

    def __init__(
        self,
        target: str = "pod/vxpu-router",
        remote_port: int = 50051,
        namespace: str | None = None,
        context: str | None = None,
    ) -> None:
        self.target: str = target
        self.remote_port: int = remote_port
        self.namespace: str | None = namespace
        self.context: str | None = context
        self.process: subprocess.Popen[str] | None = None
        self.address: str | None = None
        self._finalizer: Any = None

    def start(self) -> str:
        if self.process is not None:
            self.stop()
        cmd = ["kubectl", "port-forward", self.target,
               f":{self.remote_port}"]
        if self.namespace:
            cmd += ["-n", self.namespace]
        if self.context:
            cmd.append(f"--context={self.context}")
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True)
        except OSError as e:
            raise RuntimeError(
                f"port-forward to {self.target} failed to launch kubectl: {e}"
            ) from e
        drain_threads: list[threading.Thread] = []
        self.process = proc
        self._finalizer = weakref.finalize(
            self, _terminate_process, proc, drain_threads
        )
        pattern = re.compile(
            r"Forwarding from (?:127\.0\.0\.1|\[::1\]):(\d+)")
        output_lines: list[str] = []
        try:
            stdout = proc.stdout
            assert stdout is not None
            for line in stdout:
                stripped = line.strip()
                if stripped:
                    output_lines.append(stripped)
                m = pattern.search(line)
                if m:
                    self.address = f"127.0.0.1:{m.group(1)}"
                    drain = threading.Thread(
                        target=_drain_stdout,
                        args=(stdout,),
                        name="vxpu-port-forward-drain",
                        daemon=True,
                    )
                    drain.start()
                    drain_threads.append(drain)
                    return self.address
                if proc.poll() is not None:
                    break
        except BaseException:
            self.stop()
            raise
        self.stop()
        detail = "; ".join(output_lines)
        if detail:
            raise RuntimeError(
                f"port-forward to {self.target} did not start: {detail}"
            )
        raise RuntimeError(f"port-forward to {self.target} did not start")

    def stop(self) -> None:
        finalizer = self._finalizer
        self._finalizer = None
        proc = self.process
        self.process = None
        if finalizer is not None:
            finalizer()
        elif proc is not None:
            _terminate_process(proc)

    def __enter__(self) -> "PortForward":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


def open_server_target(
    target: server_target.ServerTarget,
) -> tuple[str, PortForward | None]:
    """Resolves a parsed ServerTarget into a dialable host:port and optional PortForward.

    Direct targets return their normalized address without invoking kubectl.
    Kubernetes targets start a PortForward using the requested context,
    namespace, resource kind, name, and port.
    """
    if target.kind == "direct":
        return target.address, None
    return server_target.start_k8s_port_forward(target, PortForward)
