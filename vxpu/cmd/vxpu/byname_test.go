// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// scriptedRouter answers NewSession with errs in turn, then a session.
type scriptedRouter struct {
	pb.EngineClient
	errs     []error
	calls    int
	lastReq  *pb.NewSessionRequest
	chatResp *pb.ChatResponse
}

func (r *scriptedRouter) NewSession(_ context.Context, req *pb.NewSessionRequest, _ ...grpc.CallOption) (*pb.NewSessionResponse, error) {
	r.calls++
	r.lastReq = proto.CloneOf(req)
	if r.calls <= len(r.errs) {
		return nil, r.errs[r.calls-1]
	}
	return &pb.NewSessionResponse{SessionId: "k:s1"}, nil
}

func (r *scriptedRouter) Chat(context.Context, *pb.ChatRequest, ...grpc.CallOption) (*pb.ChatResponse, error) {
	if r.chatResp != nil {
		return proto.CloneOf(r.chatResp), nil
	}
	return &pb.ChatResponse{Text: "yes"}, nil
}

func TestAskByName_RetriesOnlyWhileLoading(t *testing.T) {
	loadPoll = time.Millisecond
	transient := []error{
		status.Error(codes.FailedPrecondition, "model org/M@main is still loading (compiling artifact for executor image registry/vxpu-executor:v42)"),
		status.Error(codes.FailedPrecondition, "model org/M is still loading (compiling AOTInductor packages for compiled plan)"),
		status.Error(codes.FailedPrecondition, "model still loading"),
		status.Error(codes.FailedPrecondition, "org/M is being reloaded (the executor no longer holds it)"),
		status.Error(codes.Unavailable, "org/M failed to load on its executor; the next request loads it again: boom"),
	}
	r := &scriptedRouter{errs: transient}
	if err := askByName(t.Context(), r, "org/M", "", "hi", 4, false, false, &bytes.Buffer{}, &bytes.Buffer{}); err != nil {
		t.Fatalf("transient states should be waited out: %v", err)
	}
	if r.calls != len(transient)+1 {
		t.Errorf("NewSession calls = %d, want %d", r.calls, len(transient)+1)
	}
	if r.lastReq.AllowFallback != nil {
		t.Errorf("default AllowFallback = %v, want nil", *r.lastReq.AllowFallback)
	}

	strict := &scriptedRouter{errs: []error{
		status.Error(codes.FailedPrecondition, "model org/M is still loading (compiling AOTInductor packages for compiled plan)"),
	}}
	if err := askByName(t.Context(), strict, "org/M", "", "hi", 4, true, false, &bytes.Buffer{}, &bytes.Buffer{}); err != nil {
		t.Fatalf("strict mode should retry while compiling packages: %v", err)
	}
	if strict.calls != 2 {
		t.Errorf("strict NewSession calls = %d, want 2", strict.calls)
	}
	if strict.lastReq.AllowFallback == nil || *strict.lastReq.AllowFallback {
		t.Errorf("strict AllowFallback = %v, want false", strict.lastReq.AllowFallback)
	}

	for _, final := range []error{
		status.Error(codes.FailedPrecondition, "models by name need modelstore"),
		status.Error(codes.FailedPrecondition, "model org/M@main is not registered: call RegisterModel"),
		status.Error(codes.FailedPrecondition, "compiling models requires a Kubernetes cluster; router is running in local agent mode"),
		status.Error(codes.FailedPrecondition, "compiling packages for org/M failed (job vxpu-pkg-123): triton assertion failed"),
		status.Error(codes.FailedPrecondition, "no executor for this model; call LoadModel"),
		status.Error(codes.ResourceExhausted, "compiling org/M: job vxpu-compile-0123456789's pod cannot be scheduled: 0/1 nodes are available"),
		status.Error(codes.Internal, "compiling org/M failed (job vxpu-compile-0123456789: BackoffLimitExceeded): OOMKilled"),
		status.Error(codes.Internal, "boom"),
	} {
		r := &scriptedRouter{errs: []error{final, final}}
		if err := askByName(t.Context(), r, "org/M", "", "hi", 4, false, false, &bytes.Buffer{}, &bytes.Buffer{}); err == nil || r.calls != 1 {
			t.Errorf("%v: should fail on the first answer (calls %d, err %v)", final, r.calls, err)
		}
	}
}

func TestAskByName_FinishReason(t *testing.T) {
	cases := []struct {
		reason         string
		wantNotice     string
		wantNoTruncate bool
	}{
		{reason: "eos", wantNoTruncate: true},
		{reason: "length", wantNotice: "[truncated: reached max_new_tokens limit]"},
		{reason: "cache_limit", wantNotice: "[truncated: reached session KV cache capacity (max_cache_len)]"},
	}
	for _, tc := range cases {
		t.Run(tc.reason, func(t *testing.T) {
			r := &scriptedRouter{
				chatResp: &pb.ChatResponse{
					Text:         "partial answer",
					Generated:    16,
					MsPerToken:   10.0,
					FinishReason: tc.reason,
				},
			}
			var proseOut, proseStatus bytes.Buffer
			if err := askByName(t.Context(), r, "org/M", "", "hi", 4096, false, false, &proseOut, &proseStatus); err != nil {
				t.Fatalf("askByName(prose): %v", err)
			}
			gotProse := proseOut.String()
			if !strings.Contains(gotProse, "finish="+tc.reason) {
				t.Errorf("prose output missing finish=%s:\n%s", tc.reason, gotProse)
			}
			if tc.wantNotice != "" && !strings.Contains(gotProse, tc.wantNotice) {
				t.Errorf("prose output missing notice %q:\n%s", tc.wantNotice, gotProse)
			}
			if tc.wantNoTruncate && strings.Contains(gotProse, "[truncated:") {
				t.Errorf("prose output unexpectedly contains truncation notice:\n%s", gotProse)
			}

			var jsonOut, jsonStatus bytes.Buffer
			if err := askByName(t.Context(), r, "org/M", "", "hi", 4096, false, true, &jsonOut, &jsonStatus); err != nil {
				t.Fatalf("askByName(json): %v", err)
			}
			var decoded askResult
			if err := json.Unmarshal(jsonOut.Bytes(), &decoded); err != nil {
				t.Fatalf("unmarshal askByName JSON: %v\nraw: %s", err, jsonOut.String())
			}
			if decoded.FinishReason != tc.reason {
				t.Errorf("JSON finish_reason = %q, want %q", decoded.FinishReason, tc.reason)
			}
			if !strings.Contains(jsonStatus.String(), "session on org/M ready") {
				t.Errorf("status output missing ready line: %q", jsonStatus.String())
			}
		})
	}
}

func TestImportAndModelsCLIParsing(t *testing.T) {
	var out, errOut bytes.Buffer

	if err := runImportCommand(t.Context(), "import", nil, &out, &errOut); err == nil || !strings.Contains(err.Error(), "usage: vxpu import") {
		t.Errorf("import with no args = %v, want usage error", err)
	}
	if err := runImportCommand(t.Context(), "import", []string{"--weights-only", "--plan", "VXPU_FUSED_EXPERTS=0", "org/M"}, &out, &errOut); err == nil || !strings.Contains(err.Error(), "--weights-only cannot be combined") {
		t.Errorf("import --weights-only --plan = %v, want conflict error", err)
	}
	if err := runImportCommand(t.Context(), "import", []string{"--weights-only", "--golden", "g.json", "org/M"}, &out, &errOut); err == nil || !strings.Contains(err.Error(), "--weights-only cannot be combined") {
		t.Errorf("import --weights-only --golden = %v, want conflict error", err)
	}
	if err := runModelsCommand(t.Context(), []string{"unexpected-arg"}, &out, &errOut); err == nil || !strings.Contains(err.Error(), "usage: vxpu models") {
		t.Errorf("models with positional arg = %v, want usage error", err)
	}
	if err := runMirrorCommand(t.Context(), []string{"--router", "127.0.0.1:50051", "--namespace", "custom", "org/M"}, &out, &errOut); err == nil || !strings.Contains(err.Error(), "cannot be combined with --namespace or --service") {
		t.Errorf("mirror --router --namespace = %v, want conflict error", err)
	}
	if err := runMirrorCommand(t.Context(), []string{"--pod", "custom-router", "--namespace", "custom", "org/M"}, &out, &errOut); err == nil || !strings.Contains(err.Error(), "cannot be combined with --namespace or --service") {
		t.Errorf("mirror --pod --namespace = %v, want conflict error", err)
	}
	if err := runMirrorCommand(t.Context(), []string{"--pod", "custom-router", "--service", "custom-ms", "org/M"}, &out, &errOut); err == nil || !strings.Contains(err.Error(), "cannot be combined with --namespace or --service") {
		t.Errorf("mirror --pod --service = %v, want conflict error", err)
	}
}

func TestWriteModelsOutput_TableAndJSON(t *testing.T) {
	resp := &pb.ListModelsResponse{
		Models: []*pb.ModelInfo{
			{
				Model:            "Qwen/Qwen3-8B-FP8",
				Revision:         "main",
				Commit:           "0123456789abcdef9999",
				WeightsImported:  true,
				ImportPhase:      "Ready",
				Compiled:         true,
				Artifact:         "vxpu-artifacts/qwen/qwen3-8b-fp8:tag1",
				WeightBytes:      8_500_000_000,
				Phase:            pb.InstancePhase_INSTANCE_PHASE_PASSED,
				ActiveExecutors:  2,
				ServingExecutors: 2,
			},
			{
				Model:           "google/gemma-4-e4b-it",
				Revision:        "main",
				Commit:          "fedcba987654",
				WeightsImported: true,
				ImportPhase:     "Ready",
				Compiled:        false,
				WeightBytes:     420_000_000,
				Phase:           pb.InstancePhase_INSTANCE_PHASE_NOT_LOADED,
			},
			{
				Model:           "org/importing",
				Revision:        "v2",
				WeightsImported: false,
				ImportPhase:     "Importing",
				Compiled:        false,
				Phase:           pb.InstancePhase_INSTANCE_PHASE_LOADING,
			},
		},
	}

	var tableBuf bytes.Buffer
	if err := writeModelsOutput(&tableBuf, resp, false); err != nil {
		t.Fatalf("writeModelsOutput(table): %v", err)
	}
	table := tableBuf.String()
	for _, want := range []string{
		"MODEL", "REVISION", "COMMIT", "WEIGHTS", "COMPILED", "STATUS",
		"Qwen/Qwen3-8B-FP8", "0123456789ab", "8.5 GB", "yes", "serving (2)",
		"google/gemma-4-e4b-it", "fedcba987654", "420.0 MB", "no", "idle",
		"org/importing", "v2", "importing", "loading",
	} {
		if !strings.Contains(table, want) {
			t.Errorf("table output missing %q:\n%s", want, table)
		}
	}

	var jsonBuf bytes.Buffer
	if err := writeModelsOutput(&jsonBuf, resp, true); err != nil {
		t.Fatalf("writeModelsOutput(json): %v", err)
	}
	var decoded pb.ListModelsResponse
	if err := protojson.Unmarshal(jsonBuf.Bytes(), &decoded); err != nil {
		t.Fatalf("protojson.Unmarshal models output: %v\n%s", err, jsonBuf.String())
	}
	if !proto.Equal(&decoded, resp) {
		t.Errorf("decoded JSON mismatch:\ngot:  %v\nwant: %v", &decoded, resp)
	}

	var emptyBuf bytes.Buffer
	if err := writeModelsOutput(&emptyBuf, &pb.ListModelsResponse{}, false); err != nil {
		t.Fatalf("writeModelsOutput(empty): %v", err)
	}
	if !strings.Contains(emptyBuf.String(), "No models found") {
		t.Errorf("empty output = %q, want No models found hint", emptyBuf.String())
	}
}
