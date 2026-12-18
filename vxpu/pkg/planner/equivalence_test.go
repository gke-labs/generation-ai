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

package planner

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/protobuf/proto"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

type fakePlanRun struct {
	planHash      string
	tokens        [][]int32
	msPerToken    float64
	prefillMs     float64
	telemetryJSON string
}

type fakeEquivalenceExecutor struct {
	pb.UnimplementedExecutorServer

	mu            sync.Mutex
	runs          []fakePlanRun
	loadIdx       int
	promptIdx     int
	loadedPlans   []*planpb.PlanFile
	loadedSwitchs []map[string]string
}

func (f *fakeEquivalenceExecutor) LoadModel(_ context.Context, req *pb.LoadModelRequest) (*pb.LoadModelResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.loadedPlans = append(f.loadedPlans, proto.CloneOf(req.GetPlanFile()))
	sw := make(map[string]string, len(req.GetPlan()))
	for k, v := range req.GetPlan() {
		sw[k] = v
	}
	f.loadedSwitchs = append(f.loadedSwitchs, sw)
	f.loadIdx++
	f.promptIdx = 0
	return &pb.LoadModelResponse{Success: true}, nil
}

func (f *fakeEquivalenceExecutor) GetLoad(_ context.Context, _ *pb.GetLoadRequest) (*pb.GetLoadResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	run := f.runs[f.loadIdx-1]
	return &pb.GetLoadResponse{
		State:    pb.LoadState_LOAD_STATE_READY,
		PlanHash: run.planHash,
	}, nil
}

func (f *fakeEquivalenceExecutor) NewSession(_ context.Context, _ *pb.NewSessionRequest) (*pb.NewSessionResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	run := f.runs[f.loadIdx-1]
	id := fmt.Sprintf("sess-%d-%d", f.loadIdx, f.promptIdx)
	return &pb.NewSessionResponse{SessionId: id, PlanHash: run.planHash}, nil
}

func (f *fakeEquivalenceExecutor) Execute(_ *pb.ExecuteRequest, stream grpc.ServerStreamingServer[pb.ExecuteResponse]) error {
	f.mu.Lock()
	run := f.runs[f.loadIdx-1]
	toks := run.tokens[f.promptIdx]
	f.promptIdx++
	f.mu.Unlock()

	for _, tok := range toks {
		if err := stream.Send(&pb.ExecuteResponse{
			Response: &pb.GenerateResponse{TokenIds: []int32{tok}},
		}); err != nil {
			return err
		}
	}
	return stream.Send(&pb.ExecuteResponse{
		Response: &pb.GenerateResponse{
			Done:         true,
			FinishReason: pb.FinishReason_FINISH_REASON_LENGTH,
			Generated:    int32(len(toks)),
			MsPerToken:   float32(run.msPerToken),
			PrefillMs:    float32(run.prefillMs),
		},
		TelemetryJson: run.telemetryJSON,
	})
}

func startFakeExecutor(t *testing.T, srv *fakeEquivalenceExecutor) pb.ExecutorClient {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	gs := grpc.NewServer()
	pb.RegisterExecutorServer(gs, srv)
	go func() { _ = gs.Serve(lis) }()
	t.Cleanup(gs.Stop)

	conn, err := grpc.NewClient(lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("dial fake executor: %v", err)
	}
	t.Cleanup(func() { _ = conn.Close() })
	return pb.NewExecutorClient(conn)
}

func writeFakeArtifactDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	files := map[string][]byte{
		"manifest.json": []byte(`{"tensors":{}}`),
		"binding.json":  []byte(`{"bound":{},"state":["kv"]}`),
		"prefill.pt2":   []byte("fake-prefill"),
		"decode.pt2":    []byte("fake-decode"),
	}
	for name, data := range files {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}
	return dir
}

func makeTestPlan(hash, op, node, body string) *planpb.PlanFile {
	return &planpb.PlanFile{
		PlanHash: hash,
		Goal:     planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH,
		Programs: []*planpb.Program{
			{
				Name: kernelplan.ProgramNameDecode,
				Sites: []*planpb.PlanSite{
					{Id: node, Kind: planpb.SiteKind_SITE_KIND_DENSE_GEMV, Body: body},
				},
				Segments: []*planpb.Segment{
					{
						Name: "submod_0",
						Run:  planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH,
						CallSites: []*planpb.CallSite{
							{Op: op, Node: node, Site: "model.proj", Body: body},
						},
					},
				},
			},
		},
	}
}

func telemetryJSONFor(op, impl string) string {
	doc := map[string]any{
		"plan": map[string]any{
			"selected": map[string][]string{
				op: {impl},
			},
		},
	}
	b, _ := json.Marshal(doc)
	return string(b)
}

func TestVerifyPlanEquivalence_EquivalentAndSpeedup(t *testing.T) {
	ctx := t.Context()
	artDir := writeFakeArtifactDir(t)
	refPlan := makeTestPlan("hash-ref", "vxpu::int4_linear", "int4_linear_0", "reference")
	optPlan := makeTestPlan("hash-opt", "vxpu::int4_linear", "int4_linear_0", "gpu_triton")

	fake := &fakeEquivalenceExecutor{
		runs: []fakePlanRun{
			{
				planHash:      "hash-ref",
				tokens:        [][]int32{{10, 20, 30}, {7, 8, 9}},
				msPerToken:    12.0,
				prefillMs:     4.0,
				telemetryJSON: telemetryJSONFor("vxpu::int4_linear", "reference"),
			},
			{
				planHash:      "hash-opt",
				tokens:        [][]int32{{10, 20, 30}, {7, 8, 9}},
				msPerToken:    3.0,
				prefillMs:     2.0,
				telemetryJSON: telemetryJSONFor("vxpu::int4_linear", "gpu_triton"),
			},
		},
	}
	client := startFakeExecutor(t, fake)

	report, err := VerifyPlanEquivalence(ctx, client, VerifyEquivalenceOptions{
		ArtifactDir:   artDir,
		ReferencePlan: refPlan,
		OptimizedPlan: optPlan,
		Prompts:       [][]int32{{1, 2}, {3, 4}},
		MaxNewTokens:  3,
		TargetOp:      "vxpu::int4_linear",
		ReferenceBody: "reference",
		OptimizedBody: "gpu_triton",
	})
	if err != nil {
		t.Fatalf("VerifyPlanEquivalence failed: %v", err)
	}
	if !report.Equivalent {
		t.Fatalf("expected equivalent report, got discrepancy %q", report.Discrepancy)
	}
	if report.GetTiming().GetSpeedup() != 4.0 {
		t.Errorf("speedup = %v, want 4.0", report.GetTiming().GetSpeedup())
	}
	if !slices.Equal(report.ReferenceObservedBodies, []string{"reference"}) {
		t.Errorf("reference observed bodies = %v, want [reference]", report.ReferenceObservedBodies)
	}
	if !slices.Equal(report.OptimizedObservedBodies, []string{"gpu_triton"}) {
		t.Errorf("optimized observed bodies = %v, want [gpu_triton]", report.OptimizedObservedBodies)
	}
	if len(fake.loadedSwitchs) != 2 {
		t.Fatalf("loaded %d plans, want 2", len(fake.loadedSwitchs))
	}
	if !strings.Contains(fake.loadedSwitchs[0]["VXPU_PLAN_TABLE"], `"reference"`) {
		t.Errorf("reference VXPU_PLAN_TABLE = %q, want reference", fake.loadedSwitchs[0]["VXPU_PLAN_TABLE"])
	}
	if !strings.Contains(fake.loadedSwitchs[1]["VXPU_PLAN_TABLE"], `"gpu_triton"`) {
		t.Errorf("optimized VXPU_PLAN_TABLE = %q, want gpu_triton", fake.loadedSwitchs[1]["VXPU_PLAN_TABLE"])
	}

	encoded, err := MarshalEquivalenceReportJSON(report)
	if err != nil {
		t.Fatalf("MarshalEquivalenceReportJSON: %v", err)
	}
	decoded, err := UnmarshalEquivalenceReportJSON(encoded)
	if err != nil {
		t.Fatalf("UnmarshalEquivalenceReportJSON: %v", err)
	}
	if !proto.Equal(report, decoded) {
		t.Errorf("protojson round-trip mismatch: got %v, want %v", decoded, report)
	}
}

func TestVerifyPlanEquivalence_NegativeMismatches(t *testing.T) {
	ctx := t.Context()
	artDir := writeFakeArtifactDir(t)
	refPlan := makeTestPlan("hash-ref", "vxpu::int4_moe", "int4_moe_0", "reference")
	optPlan := makeTestPlan("hash-opt", "vxpu::int4_moe", "int4_moe_0", "gpu_triton")

	cases := []struct {
		name            string
		refRun          fakePlanRun
		optRun          fakePlanRun
		wantDiscrepancy []string
	}{
		{
			name: "corrupted_token_output",
			refRun: fakePlanRun{
				planHash:      "hash-ref",
				tokens:        [][]int32{{10, 20, 30}},
				msPerToken:    10.0,
				telemetryJSON: telemetryJSONFor("vxpu::int4_moe", "reference"),
			},
			optRun: fakePlanRun{
				planHash:      "hash-opt",
				tokens:        [][]int32{{10, 99, 30}},
				msPerToken:    5.0,
				telemetryJSON: telemetryJSONFor("vxpu::int4_moe", "gpu_triton"),
			},
			wantDiscrepancy: []string{"prompt 0 token mismatch at position 1: reference=20, optimized=99"},
		},
		{
			name: "truncated_token_length",
			refRun: fakePlanRun{
				planHash:      "hash-ref",
				tokens:        [][]int32{{10, 20, 30}},
				msPerToken:    10.0,
				telemetryJSON: telemetryJSONFor("vxpu::int4_moe", "reference"),
			},
			optRun: fakePlanRun{
				planHash:      "hash-opt",
				tokens:        [][]int32{{10, 20}},
				msPerToken:    5.0,
				telemetryJSON: telemetryJSONFor("vxpu::int4_moe", "gpu_triton"),
			},
			wantDiscrepancy: []string{"prompt 0 length mismatch at position 2"},
		},
		{
			name: "empty_executor_plan_hash",
			refRun: fakePlanRun{
				planHash:      "hash-ref",
				tokens:        [][]int32{{10, 20, 30}},
				msPerToken:    10.0,
				telemetryJSON: telemetryJSONFor("vxpu::int4_moe", "reference"),
			},
			optRun: fakePlanRun{
				planHash:      "",
				tokens:        [][]int32{{10, 20, 30}},
				msPerToken:    5.0,
				telemetryJSON: telemetryJSONFor("vxpu::int4_moe", "gpu_triton"),
			},
			wantDiscrepancy: []string{`optimized plan_hash mismatch: executor reported "", want "hash-opt"`},
		},
		{
			name: "missing_observed_bodies_fails",
			refRun: fakePlanRun{
				planHash:      "hash-ref",
				tokens:        [][]int32{{10, 20, 30}},
				msPerToken:    10.0,
				telemetryJSON: telemetryJSONFor("vxpu::int4_moe", "reference"),
			},
			optRun: fakePlanRun{
				planHash:      "hash-opt",
				tokens:        [][]int32{{10, 20, 30}},
				msPerToken:    5.0,
				telemetryJSON: "",
			},
			wantDiscrepancy: []string{`optimized run for vxpu::int4_moe observed bodies [], expected "gpu_triton"`},
		},
		{
			name: "multiple_discrepancies_joined",
			refRun: fakePlanRun{
				planHash:      "hash-ref",
				tokens:        [][]int32{{10, 20, 30}},
				msPerToken:    10.0,
				telemetryJSON: telemetryJSONFor("vxpu::int4_moe", "reference"),
			},
			optRun: fakePlanRun{
				planHash:      "wrong-hash",
				tokens:        [][]int32{{10, 99, 30}},
				msPerToken:    5.0,
				telemetryJSON: telemetryJSONFor("vxpu::int4_moe", "reference"),
			},
			wantDiscrepancy: []string{
				"optimized plan_hash mismatch",
				`observed bodies [reference], expected "gpu_triton"`,
				"prompt 0 token mismatch at position 1",
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fake := &fakeEquivalenceExecutor{runs: []fakePlanRun{tc.refRun, tc.optRun}}
			client := startFakeExecutor(t, fake)

			report, err := VerifyPlanEquivalence(ctx, client, VerifyEquivalenceOptions{
				ArtifactDir:   artDir,
				ReferencePlan: refPlan,
				OptimizedPlan: optPlan,
				Prompts:       [][]int32{{1, 2}},
				MaxNewTokens:  3,
				TargetOp:      "vxpu::int4_moe",
				ReferenceBody: "reference",
				OptimizedBody: "gpu_triton",
			})
			if err != nil {
				t.Fatalf("VerifyPlanEquivalence returned unexpected error: %v", err)
			}
			if report.Equivalent {
				t.Fatalf("expected non-equivalent report for %s, got equivalent=true", tc.name)
			}
			for _, want := range tc.wantDiscrepancy {
				if !strings.Contains(report.Discrepancy, want) {
					t.Errorf("discrepancy = %q, want substring %q", report.Discrepancy, want)
				}
			}
		})
	}
}

func TestVerifyPlanEquivalence_MalformedTelemetryReturnsError(t *testing.T) {
	ctx := t.Context()
	artDir := writeFakeArtifactDir(t)
	refPlan := makeTestPlan("hash-ref", "vxpu::int4_linear", "int4_linear_0", "reference")
	optPlan := makeTestPlan("hash-opt", "vxpu::int4_linear", "int4_linear_0", "gpu_triton")

	fake := &fakeEquivalenceExecutor{
		runs: []fakePlanRun{
			{planHash: "hash-ref", tokens: [][]int32{{1, 2}}, msPerToken: 10, telemetryJSON: "{not-json"},
			{planHash: "hash-opt", tokens: [][]int32{{1, 2}}, msPerToken: 5, telemetryJSON: telemetryJSONFor("vxpu::int4_linear", "gpu_triton")},
		},
	}
	client := startFakeExecutor(t, fake)

	_, err := VerifyPlanEquivalence(ctx, client, VerifyEquivalenceOptions{
		ArtifactDir:   artDir,
		ReferencePlan: refPlan,
		OptimizedPlan: optPlan,
		Prompts:       [][]int32{{1, 2}},
		MaxNewTokens:  2,
	})
	if err == nil || !strings.Contains(err.Error(), "parse telemetry") {
		t.Fatalf("expected parse telemetry error, got %v", err)
	}
}

func TestVerifyPlanEquivalence_ValidationAndFullPlanChecks(t *testing.T) {
	ctx := t.Context()
	artDir := writeFakeArtifactDir(t)
	refPlan := makeTestPlan("hash-ref", "vxpu::int4_linear", "int4_linear_0", "reference")
	optPlan := makeTestPlan("hash-opt", "vxpu::int4_linear", "int4_linear_0", "gpu_triton")

	// Empty plan_hash on either plan is rejected by VerifyPlanEquivalence and CompareDecodeRuns.
	hashlessRef := makeTestPlan("", "vxpu::int4_linear", "int4_linear_0", "reference")
	fake := &fakeEquivalenceExecutor{}
	client := startFakeExecutor(t, fake)
	if _, err := VerifyPlanEquivalence(ctx, client, VerifyEquivalenceOptions{
		ArtifactDir:   artDir,
		ReferencePlan: hashlessRef,
		OptimizedPlan: optPlan,
		Prompts:       [][]int32{{1, 2}},
	}); err == nil || !strings.Contains(err.Error(), "plan_hash") {
		t.Fatalf("expected missing plan_hash error, got %v", err)
	}
	directHashless := CompareDecodeRuns(VerifyEquivalenceOptions{
		ReferencePlan: hashlessRef,
		OptimizedPlan: optPlan,
		Prompts:       [][]int32{{1, 2}},
	}, &DecodeRunResult{PromptTokens: [][]int32{{1}}}, &DecodeRunResult{PlanHash: "hash-opt", PromptTokens: [][]int32{{1}}})
	if directHashless.Equivalent || !strings.Contains(directHashless.Discrepancy, "reference plan has empty plan_hash") {
		t.Fatalf("expected empty plan_hash discrepancy, got (%v, %q)", directHashless.Equivalent, directHashless.Discrepancy)
	}

	// TargetOp without OptimizedBody is rejected.
	if _, err := VerifyPlanEquivalence(ctx, client, VerifyEquivalenceOptions{
		ArtifactDir:   artDir,
		ReferencePlan: refPlan,
		OptimizedPlan: optPlan,
		Prompts:       [][]int32{{1, 2}},
		TargetOp:      "vxpu::int4_linear",
	}); err == nil || !strings.Contains(err.Error(), "optimized body is required") {
		t.Fatalf("expected missing optimized body error, got %v", err)
	}

	// TargetOp with empty ReferenceBody defaults to "reference" and fails when reference body is missing.
	directDefaultRef := CompareDecodeRuns(VerifyEquivalenceOptions{
		ReferencePlan: refPlan,
		OptimizedPlan: optPlan,
		Prompts:       [][]int32{{1, 2}},
		TargetOp:      "vxpu::int4_linear",
		OptimizedBody: "gpu_triton",
	},
		&DecodeRunResult{PlanHash: "hash-ref", PromptTokens: [][]int32{{1}}, ObservedBodies: map[string][]string{}},
		&DecodeRunResult{PlanHash: "hash-opt", PromptTokens: [][]int32{{1}}, ObservedBodies: map[string][]string{"vxpu::int4_linear": {"gpu_triton"}}},
	)
	if directDefaultRef.Equivalent || !strings.Contains(directDefaultRef.Discrepancy, `expected "reference"`) {
		t.Fatalf("expected default reference body failure, got (%v, %q)", directDefaultRef.Equivalent, directDefaultRef.Discrepancy)
	}

	// Full-plan mode (TargetOp == "") verifies planned op bodies against telemetry.
	fullFallbackFake := &fakeEquivalenceExecutor{
		runs: []fakePlanRun{
			{planHash: "hash-ref", tokens: [][]int32{{1, 2}}, msPerToken: 10, telemetryJSON: telemetryJSONFor("vxpu::int4_linear", "reference")},
			{planHash: "hash-opt", tokens: [][]int32{{1, 2}}, msPerToken: 10, telemetryJSON: telemetryJSONFor("vxpu::int4_linear", "reference")},
		},
	}
	fullFallbackClient := startFakeExecutor(t, fullFallbackFake)
	fullRep, err := VerifyPlanEquivalence(ctx, fullFallbackClient, VerifyEquivalenceOptions{
		ArtifactDir:   artDir,
		ReferencePlan: refPlan,
		OptimizedPlan: optPlan,
		Prompts:       [][]int32{{1, 2}},
		MaxNewTokens:  2,
	})
	if err != nil {
		t.Fatalf("VerifyPlanEquivalence(full fallback): %v", err)
	}
	if fullRep.Equivalent || !strings.Contains(fullRep.Discrepancy, `optimized run for vxpu::int4_linear observed bodies [reference], expected "gpu_triton"`) {
		t.Fatalf("expected full-plan fallback discrepancy, got (%v, %q)", fullRep.Equivalent, fullRep.Discrepancy)
	}
}

func TestKernelTableFromPlan(t *testing.T) {
	uniformPlan := &planpb.PlanFile{
		Programs: []*planpb.Program{
			{
				Name: kernelplan.ProgramNameDecode,
				Sites: []*planpb.PlanSite{
					{Id: "n0", Body: "gpu_triton"},
					{Id: "n1", Body: "gpu_triton"},
				},
				Segments: []*planpb.Segment{
					{
						Name: "submod_0",
						Run:  planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH,
						CallSites: []*planpb.CallSite{
							{Op: "vxpu::int4_linear", Node: "n0", Site: "layer.0"},
							{Op: "vxpu::int4_linear", Node: "n1", Site: "layer.1"},
						},
					},
				},
			},
		},
	}
	kt, err := KernelTableFromPlan(uniformPlan)
	if err != nil {
		t.Fatalf("KernelTableFromPlan(uniform): %v", err)
	}
	if len(kt.Sites) != 1 || kt.Sites[0].Op != "vxpu::int4_linear" || kt.Sites[0].Impl != "gpu_triton" || kt.Sites[0].Site != nil {
		t.Fatalf("unexpected uniform table: %+v", kt.Sites)
	}

	mixedPackagedPlan := &planpb.PlanFile{
		Programs: []*planpb.Program{
			{
				Name: kernelplan.ProgramNameDecode,
				Sites: []*planpb.PlanSite{
					{Id: "n0", Body: "reference"},
					{Id: "n1", Body: "gpu_triton"},
				},
				Segments: []*planpb.Segment{
					{
						Name: "submod_0",
						Run:  planpb.SegmentRun_SEGMENT_RUN_PACKAGE,
						CallSites: []*planpb.CallSite{
							{Op: "vxpu::int4_linear", Node: "n0", Site: "layer.0"},
							{Op: "vxpu::int4_linear", Node: "n1", Site: "layer.1"},
						},
					},
				},
			},
		},
	}
	mixedKT, err := KernelTableFromPlan(mixedPackagedPlan)
	if err != nil {
		t.Fatalf("KernelTableFromPlan(mixed packaged): %v", err)
	}
	if len(mixedKT.Sites) != 2 || mixedKT.Sites[0].GetSite() != "layer.0" || mixedKT.Sites[1].GetSite() != "layer.1" {
		t.Fatalf("unexpected mixed table: %+v", mixedKT.Sites)
	}

	// Mixed bodies in a plain-torch segment must be rejected because plain-torch ignores site-scoped overrides.
	mixedPlainTorch := proto.CloneOf(mixedPackagedPlan)
	mixedPlainTorch.Programs[0].Segments[0].Run = planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH
	if _, err := KernelTableFromPlan(mixedPlainTorch); err == nil || !strings.Contains(err.Error(), "plain-torch") {
		t.Fatalf("expected plain-torch mixed-body error, got %v", err)
	}

	// Partial empty-body sites must not be widened into an op-wide override.
	partialPackaged := &planpb.PlanFile{
		Programs: []*planpb.Program{
			{
				Name: kernelplan.ProgramNameDecode,
				Sites: []*planpb.PlanSite{
					{Id: "n0", Body: "gpu_triton"},
				},
				Segments: []*planpb.Segment{
					{
						Name: "submod_0",
						Run:  planpb.SegmentRun_SEGMENT_RUN_PACKAGE,
						CallSites: []*planpb.CallSite{
							{Op: "vxpu::int4_linear", Node: "n0", Site: "layer.0"},
							{Op: "vxpu::int4_linear", Node: "n1", Site: "layer.1"},
						},
					},
				},
			},
		},
	}
	partialKT, err := KernelTableFromPlan(partialPackaged)
	if err != nil {
		t.Fatalf("KernelTableFromPlan(partial packaged): %v", err)
	}
	if len(partialKT.Sites) != 1 || partialKT.Sites[0].GetSite() != "layer.0" || partialKT.Sites[0].Impl != "gpu_triton" {
		t.Fatalf("partial site choice should stay site-scoped, got %+v", partialKT.Sites)
	}

	partialPlainTorch := proto.CloneOf(partialPackaged)
	partialPlainTorch.Programs[0].Segments[0].Run = planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH
	if _, err := KernelTableFromPlan(partialPlainTorch); err == nil || !strings.Contains(err.Error(), "plain-torch") {
		t.Fatalf("expected plain-torch partial-body error, got %v", err)
	}
}

// --- Real-executor full-stack tests (CPU & NVIDIA L4 GPU) ---

func findTestPython(t *testing.T) string {
	t.Helper()
	if py := os.Getenv("VXPU_PYTHON"); py != "" {
		return py
	}
	if venv := os.Getenv("VIRTUAL_ENV"); venv != "" {
		py := filepath.Join(venv, "bin", "python")
		if _, err := os.Stat(py); err == nil {
			return py
		}
	}
	if repoRoot, err := filepath.Abs(filepath.Join("..", "..", "..")); err == nil {
		venvPy := filepath.Join(repoRoot, ".venv", "bin", "python")
		if _, err := os.Stat(venvPy); err == nil {
			return venvPy
		}
	}
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not found")
	}
	return py
}

func requirePythonVxpu(t *testing.T, requireCUDA bool) (string, string) {
	t.Helper()
	py := findTestPython(t)
	cudaLit := "False"
	if requireCUDA {
		cudaLit = "True"
	}
	probe := `import torch, vxpu
if ` + cudaLit + `:
    assert torch.cuda.is_available(), "no cuda"
    print("gpu:" + torch.cuda.get_device_name(0).strip().lower())
else:
    print("cpu:generic:avx2")
`
	cmd := exec.Command(py, "-c", probe)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Skipf("python vxpu runtime unavailable (requireCUDA=%v): %v (%s)", requireCUDA, err, strings.TrimSpace(string(out)))
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	return py, strings.TrimSpace(lines[len(lines)-1])
}

// exportMultiOpFixtureScript exports a single compact model containing
// vxpu::int4_linear, vxpu::int4_moe, vxpu::int4_moe_swiglu,
// vxpu::fused_add_rmsnorm, vxpu::fused_qk_norm_rope, and vxpu::gqa_attention
// layers, reused across single-op isolation and full-plan equivalence tests.
const exportMultiOpFixtureScript = `
import json, os, sys
import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F
from vxpu import export as vxpu_export
from vxpu import ops as _ops  # noqa: F401
from vxpu.kernels.int4_linear import pack_int4
from vxpu.manifest import build_manifest

ckpt_dir, art_dir = sys.argv[1], sys.argv[2]
os.makedirs(ckpt_dir, exist_ok=True)
os.makedirs(art_dir, exist_ok=True)

vocab_size, hidden, inter = 64, 512, 512
num_heads, num_kv_heads, head_dim = 8, 2, 64
num_experts, top_k, num_layers = 8, 2, 2
max_cache_len, min_prefill_len, group_size = 128, 2, 128
dtype = torch.bfloat16
gen = torch.Generator(device="cpu").manual_seed(42)

def make_int4(k_dim, n_dim):
    n_groups = k_dim // group_size
    w_q = torch.randint(0, 16, (k_dim, n_dim), generator=gen, dtype=torch.int32)
    z_q = torch.randint(4, 12, (n_groups, n_dim), generator=gen, dtype=torch.int32)
    qw, qz = pack_int4(w_q, z_q)
    sc = torch.empty((n_groups, n_dim), dtype=torch.float32).uniform_(0.01, 0.03, generator=gen).to(dtype)
    return qw, sc, qz

state = {
    "embed.weight": (torch.randn((vocab_size, hidden), generator=gen) * 0.25).to(dtype),
    "lm_head.weight": (torch.randn((vocab_size, hidden), generator=gen) * 0.5).to(dtype),
}
v_gen = torch.Generator(device="cpu").manual_seed(101)
for i in range(num_layers):
    qw, sc, qz = make_int4(hidden, hidden)
    state[f"layers.{i}.proj_qweight"] = qw
    state[f"layers.{i}.proj_scales"] = sc
    state[f"layers.{i}.proj_qzeros"] = qz
    state[f"layers.{i}.norm_weight"] = (1.0 + 0.05 * torch.randn((hidden,), generator=gen)).to(dtype)
    state[f"layers.{i}.q_norm_weight"] = (1.0 + 0.05 * torch.randn((head_dim,), generator=gen)).to(dtype)
    state[f"layers.{i}.k_norm_weight"] = (1.0 + 0.05 * torch.randn((head_dim,), generator=gen)).to(dtype)
    state[f"layers.{i}.k_proj.weight"] = (torch.randn((num_kv_heads * head_dim, hidden), generator=gen) * 0.1).to(dtype)
    state[f"layers.{i}.v_proj.weight"] = (torch.randn((num_kv_heads * head_dim, hidden), generator=v_gen) * 0.1).to(dtype)
    state[f"layers.{i}.gate.weight"] = (torch.randn((num_experts, hidden), generator=gen) * 0.2).to(dtype)
    for name, k_d, n_d in (("gate", hidden, inter), ("up", hidden, inter), ("down", inter, hidden)):
        parts = [make_int4(k_d, n_d) for _ in range(num_experts)]
        state[f"layers.{i}.{name}_qweight"] = torch.stack([p[0] for p in parts])
        state[f"layers.{i}.{name}_scales"] = torch.stack([p[1] for p in parts])
        state[f"layers.{i}.{name}_qzeros"] = torch.stack([p[2] for p in parts])

class MultiOpInt4Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            m = nn.Module()
            m.register_buffer("proj_qweight", torch.empty((hidden // 8, hidden), dtype=torch.int32))
            m.register_buffer("proj_scales", torch.empty((hidden // group_size, hidden), dtype=dtype))
            m.register_buffer("proj_qzeros", torch.empty((hidden // group_size, hidden // 8), dtype=torch.int32))
            m.register_buffer("norm_weight", torch.empty((hidden,), dtype=dtype))
            m.register_buffer("q_norm_weight", torch.empty((head_dim,), dtype=dtype))
            m.register_buffer("k_norm_weight", torch.empty((head_dim,), dtype=dtype))
            m.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
            m.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
            m.register_buffer("k_cache", torch.zeros((1, num_kv_heads, max_cache_len, head_dim), dtype=dtype), persistent=False)
            m.register_buffer("v_cache", torch.zeros((1, num_kv_heads, max_cache_len, head_dim), dtype=dtype), persistent=False)
            m.gate = nn.Linear(hidden, num_experts, bias=False)
            for name, k_d, n_d in (("gate", hidden, inter), ("up", hidden, inter), ("down", inter, hidden)):
                m.register_buffer(f"{name}_qweight", torch.empty((num_experts, k_d // 8, n_d), dtype=torch.int32))
                m.register_buffer(f"{name}_scales", torch.empty((num_experts, k_d // group_size, n_d), dtype=dtype))
                m.register_buffer(f"{name}_qzeros", torch.empty((num_experts, k_d // group_size, n_d // 8), dtype=torch.int32))
            self.layers.append(m)
        self.register_buffer("inv_freq", 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)), persistent=False)

    def forward(self, input_ids: torch.Tensor, cache_position: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids).to(dtype)
        bsz, seq_len, _ = h.shape
        freqs = torch.outer(cache_position.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype).unsqueeze(0)
        sin = emb.sin().to(dtype).unsqueeze(0)
        for m in self.layers:
            q_raw = torch.ops.vxpu.int4_linear(h, m.proj_qweight, m.proj_scales, m.proj_qzeros).view(bsz, seq_len, num_heads, head_dim)
            k_raw = m.k_proj(h).view(bsz, seq_len, num_kv_heads, head_dim)
            v = m.v_proj(h).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
            q_rot, k_rot = torch.ops.vxpu.fused_qk_norm_rope(q_raw, k_raw, m.q_norm_weight, m.k_norm_weight, cos, sin, 1e-6)
            m.k_cache.index_copy_(2, cache_position, k_rot.transpose(1, 2))
            m.v_cache.index_copy_(2, cache_position, v)
            attn = torch.ops.vxpu.gqa_attention(q_rot.transpose(1, 2), m.k_cache, m.v_cache, cache_position, head_dim ** -0.5)
            attn_delta = 0.1 * attn.transpose(1, 2).contiguous().reshape(bsz, seq_len, hidden)
            normed, h = torch.ops.vxpu.fused_add_rmsnorm(attn_delta, h, m.norm_weight, 1e-6)
            topk_w, topk_i = torch.ops.vxpu.moe_topk_softmax(m.gate(normed), top_k, True)
            h = h + 0.1 * torch.ops.vxpu.int4_moe(
                normed, topk_i, topk_w,
                m.gate_qweight, m.gate_scales, m.gate_qzeros,
                m.up_qweight, m.up_scales, m.up_qzeros,
                m.down_qweight, m.down_scales, m.down_qzeros,
            )
            swiglu = torch.ops.vxpu.int4_moe_swiglu(
                h, topk_i,
                m.gate_qweight, m.gate_scales, m.gate_qzeros,
                m.up_qweight, m.up_scales, m.up_qzeros,
            )
            h = h + 0.05 * (swiglu * topk_w.unsqueeze(-1)).sum(dim=-2)
        return self.lm_head(h)

safetensors.torch.save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(ckpt_dir, "model.safetensors"))
with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
    json.dump({"model_type": "vxpu_op_fixture", "vocab_size": vocab_size, "hidden_size": hidden, "torch_dtype": "bfloat16"}, f)
with open(os.path.join(ckpt_dir, "generation_config.json"), "w") as f:
    json.dump({"do_sample": False}, f)

manifest = build_manifest(ckpt_dir)
with torch.device("meta"):
    model = MultiOpInt4Model().to(dtype=dtype)
model.eval()
for name, buf in list(model.named_buffers()):
    if name.endswith("qweight") or name.endswith("qzeros"):
        parts = name.split(".")
        mod = model
        for p in parts[:-1]:
            mod = getattr(mod, p)
        mod.register_buffer(parts[-1], torch.empty(buf.shape, dtype=torch.int32, device="meta"))

seq_dim = torch.export.Dim("seq_len", min=min_prefill_len, max=max_cache_len)
prefill = torch.export.export(
    model, args=(),
    kwargs={"input_ids": torch.zeros((1, 4), dtype=torch.long, device="meta"),
            "cache_position": torch.arange(4, dtype=torch.long, device="meta")},
    dynamic_shapes={"input_ids": {1: seq_dim}, "cache_position": {0: seq_dim}},
    strict=False,
)
decode = torch.export.export(
    model, args=(),
    kwargs={"input_ids": torch.zeros((1, 1), dtype=torch.long, device="meta"),
            "cache_position": torch.zeros((1,), dtype=torch.long, device="meta")},
    strict=False,
)
programs = (prefill, decode)
aliases = vxpu_export.constant_aliases(model, *programs)
state_fqns = set().union(*(vxpu_export.mutated_fqns(p) for p in programs))
for p in programs:
    vxpu_export.strip_state_values(p, state_fqns)
aliases = vxpu_export.deduplicate_constants(aliases, *programs)
torch.export.save(prefill, os.path.join(art_dir, "prefill.pt2"))
torch.export.save(decode, os.path.join(art_dir, "decode.pt2"))

view = ({k: k for k in manifest["tensors"]}, {})
bound, derived, state_list, stacked, unbound, unused, constant = vxpu_export.classify(
    decode, manifest, view, aliases=aliases, also_mutated=vxpu_export.mutated_fqns(prefill))
assert not unbound, f"unbound tensors: {unbound}"
binding = {
    "bound": bound, "derived": derived, "state": state_list, "stacked": stacked,
    "aliases": aliases, "unused": unused, "constant": constant,
    "max_cache_len": max_cache_len, "min_prefill_len": min_prefill_len,
}
with open(os.path.join(art_dir, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=1, sort_keys=True)
with open(os.path.join(art_dir, "binding.json"), "w") as f:
    json.dump(binding, f, indent=1, sort_keys=True)
`

func exportMultiOpFixtureArtifact(t *testing.T, py string) string {
	t.Helper()
	tmp := t.TempDir()
	ckptDir := filepath.Join(tmp, "ckpt")
	artDir := filepath.Join(tmp, "artifact")
	cmd := exec.Command(py, "-c", exportMultiOpFixtureScript, ckptDir, artDir)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("export multi-op fixture failed: %v\n%s", err, string(out))
	}
	return artDir
}

func startRealExecutor(t *testing.T, py, device string) pb.ExecutorClient {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("allocate port: %v", err)
	}
	port := lis.Addr().(*net.TCPAddr).Port
	_ = lis.Close()

	logFile := filepath.Join(t.TempDir(), "executor.log")
	f, err := os.Create(logFile)
	if err != nil {
		t.Fatalf("create executor log: %v", err)
	}
	cmd := exec.Command(py, "-m", "vxpu.server", "--port", fmt.Sprintf("%d", port), "--device", device)
	cmd.Stdout = f
	cmd.Stderr = f
	if err := cmd.Start(); err != nil {
		_ = f.Close()
		t.Fatalf("start vxpu.server: %v", err)
	}
	t.Cleanup(func() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		_ = f.Close()
		if t.Failed() {
			if data, rerr := os.ReadFile(logFile); rerr == nil {
				t.Logf("executor log:\n%s", string(data))
			}
		}
	})

	addr := fmt.Sprintf("127.0.0.1:%d", port)
	deadline := time.Now().Add(60 * time.Second)
	for {
		c, derr := net.DialTimeout("tcp", addr, 200*time.Millisecond)
		if derr == nil {
			_ = c.Close()
			break
		}
		if time.Now().After(deadline) {
			data, _ := os.ReadFile(logFile)
			t.Fatalf("vxpu.server failed to listen on %s: %s", addr, string(data))
		}
		time.Sleep(100 * time.Millisecond)
	}

	conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("dial real executor: %v", err)
	}
	t.Cleanup(func() { _ = conn.Close() })
	return pb.NewExecutorClient(conn)
}

type gpuEquivalenceTarget struct {
	op            string
	referenceBody string
	optimizedBody string
}

// discoverGPUEquivalenceTargets returns one equivalence target per unique custom
// op in callSites that has both a reference body and a lowerable CUDA body in cat.
func discoverGPUEquivalenceTargets(callSites []*planpb.CallSite, cat *planpb.KernelCatalog) []gpuEquivalenceTarget {
	opsSeen := make(map[string]struct{})
	for _, cs := range callSites {
		if cs != nil && cs.Op != "" {
			opsSeen[cs.Op] = struct{}{}
		}
	}
	ops := make([]string, 0, len(opsSeen))
	for op := range opsSeen {
		ops = append(ops, op)
	}
	slices.Sort(ops)

	var targets []gpuEquivalenceTarget
	for _, op := range ops {
		var refBody, optBody string
		for _, b := range cat.GetBodies() {
			if b.GetOp() != op {
				continue
			}
			if b.GetName() == "reference" && refBody == "" {
				refBody = b.GetName()
				continue
			}
			if optBody == "" && b.GetLowerable() && slices.Contains(b.GetDevices(), "cuda") {
				optBody = b.GetName()
			}
		}
		if refBody != "" && optBody != "" {
			targets = append(targets, gpuEquivalenceTarget{
				op:            op,
				referenceBody: refBody,
				optimizedBody: optBody,
			})
		}
	}
	return targets
}

func TestDiscoverGPUEquivalenceTargets(t *testing.T) {
	cat, err := kernelplan.DefaultKernelCatalog()
	if err != nil {
		t.Fatalf("DefaultKernelCatalog: %v", err)
	}
	sites := []*planpb.CallSite{
		{Op: "vxpu::moe_topk_softmax", Node: "router_0"},
		{Op: "vxpu::fused_qk_norm_rope", Node: "qk_0"},
		{Op: "vxpu::fused_add_rmsnorm", Node: "norm_0"},
		{Op: "vxpu::int4_moe_swiglu", Node: "swiglu_0"},
		{Op: "vxpu::int4_moe", Node: "moe_0"},
		{Op: "vxpu::int4_linear", Node: "lin_0"},
		{Op: "vxpu::int4_linear", Node: "lin_1"},
		{Op: "vxpu::read", Node: "read_0"},
	}
	got := discoverGPUEquivalenceTargets(sites, cat)
	want := []gpuEquivalenceTarget{
		{op: "vxpu::fused_add_rmsnorm", referenceBody: "reference", optimizedBody: "gpu_triton"},
		{op: "vxpu::fused_qk_norm_rope", referenceBody: "reference", optimizedBody: "gpu_triton"},
		{op: "vxpu::int4_linear", referenceBody: "reference", optimizedBody: "gpu_triton"},
		{op: "vxpu::int4_moe", referenceBody: "reference", optimizedBody: "gpu_triton"},
		{op: "vxpu::int4_moe_swiglu", referenceBody: "reference", optimizedBody: "gpu_triton"},
		{op: "vxpu::moe_topk_softmax", referenceBody: "reference", optimizedBody: "gpu_triton"},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("discoverGPUEquivalenceTargets = %+v, want %+v", got, want)
	}
}

func runRealGPUOpEquivalenceTest(t *testing.T, py, machineKind, artDir string, target gpuEquivalenceTarget) {
	t.Helper()
	ctx := t.Context()

	refPlan, optPlan, err := BuildEquivalencePlans(ctx, EquivalencePlanOptions{
		ArtifactDir:         artDir,
		MachineKind:         machineKind,
		TreeCommit:          "gpu-equivalence-test",
		TargetOp:            target.op,
		ReferenceBody:       target.referenceBody,
		OptimizedBody:       target.optimizedBody,
		ReferencePlainTorch: true,
		OptimizedPlainTorch: true,
	})
	if err != nil {
		t.Fatalf("BuildEquivalencePlans(%s): %v", target.op, err)
	}
	if refPlan.GetPlanHash() == optPlan.GetPlanHash() {
		t.Fatalf("expected distinct plan hashes for reference and optimized %s plans, both %q", target.op, refPlan.GetPlanHash())
	}

	client := startRealExecutor(t, py, "cuda")
	report, err := VerifyPlanEquivalence(ctx, client, VerifyEquivalenceOptions{
		ArtifactDir:   artDir,
		ReferencePlan: refPlan,
		OptimizedPlan: optPlan,
		Prompts:       [][]int32{{1, 2, 3, 4}, {5, 6, 7, 8}},
		MaxNewTokens:  16,
		TargetOp:      target.op,
		ReferenceBody: target.referenceBody,
		OptimizedBody: target.optimizedBody,
	})
	if err != nil {
		t.Fatalf("VerifyPlanEquivalence(%s): %v", target.op, err)
	}

	reportJSON, err := MarshalEquivalenceReportJSON(report)
	if err != nil {
		t.Fatalf("MarshalEquivalenceReportJSON: %v", err)
	}
	t.Logf("%s equivalence report on %s:\n%s", target.op, machineKind, string(reportJSON))

	if !report.Equivalent {
		t.Fatalf("%s plans were not equivalent: %s", target.op, report.Discrepancy)
	}
	if !slices.Contains(report.ReferenceObservedBodies, target.referenceBody) {
		t.Errorf("reference run did not observe body %q: got %v", target.referenceBody, report.ReferenceObservedBodies)
	}
	if !slices.Contains(report.OptimizedObservedBodies, target.optimizedBody) {
		t.Errorf("optimized run did not observe body %q: got %v", target.optimizedBody, report.OptimizedObservedBodies)
	}
	if report.Timing == nil {
		t.Errorf("%s report missing timing measurements", target.op)
	}
	if len(report.Prompts) != 2 {
		t.Fatalf("expected 2 prompt comparisons, got %d", len(report.Prompts))
	}
	for _, p := range report.Prompts {
		if len(p.ReferenceTokens) != 16 || len(p.OptimizedTokens) != 16 {
			t.Errorf("prompt %d generated (%d, %d) tokens, want (16, 16)", p.PromptIndex, len(p.ReferenceTokens), len(p.OptimizedTokens))
		}
	}
}

func TestVerifyPlanEquivalence_GPU_LowerableOps(t *testing.T) {
	py, machineKind := requirePythonVxpu(t, true)
	artDir := exportMultiOpFixtureArtifact(t, py)

	callSites, err := kernelplan.ReadCallSites(artDir)
	if err != nil {
		t.Fatalf("ReadCallSites: %v", err)
	}
	cat, err := kernelplan.DefaultKernelCatalog()
	if err != nil {
		t.Fatalf("DefaultKernelCatalog: %v", err)
	}
	targets := discoverGPUEquivalenceTargets(callSites, cat)
	if len(targets) == 0 {
		t.Fatal("no lowerable CUDA ops discovered in fixture artifact")
	}

	for _, target := range targets {
		t.Run(target.op, func(t *testing.T) {
			runRealGPUOpEquivalenceTest(t, py, machineKind, artDir, target)
		})
	}
}

func TestVerifyPlanEquivalence_GPU_PagedKV(t *testing.T) {
	py, machineKind := requirePythonVxpu(t, true)
	_, artDir := exportTinyQwen3MoeArtifact(t, t.Context(), py)

	callSites, err := kernelplan.ReadCallSites(artDir)
	if err != nil {
		t.Fatalf("ReadCallSites: %v", err)
	}
	cat, err := kernelplan.DefaultKernelCatalog()
	if err != nil {
		t.Fatalf("DefaultKernelCatalog: %v", err)
	}

	wantOps := []string{"vxpu::paged_kv_write", "vxpu::paged_gqa_attention"}
	var targets []gpuEquivalenceTarget
	for _, target := range discoverGPUEquivalenceTargets(callSites, cat) {
		if slices.Contains(wantOps, target.op) {
			targets = append(targets, target)
		}
	}
	if len(targets) != len(wantOps) {
		t.Fatalf("discovered paged KV targets %+v, want ops %v", targets, wantOps)
	}

	for _, target := range targets {
		t.Run(target.op, func(t *testing.T) {
			runRealGPUOpEquivalenceTest(t, py, machineKind, artDir, target)
		})
	}
}

func TestVerifyPlanEquivalence_GPU_FullPlan(t *testing.T) {
	py, machineKind := requirePythonVxpu(t, true)
	ctx := t.Context()

	artDir := exportMultiOpFixtureArtifact(t, py)
	refPlan, optPlan, err := BuildEquivalencePlans(ctx, EquivalencePlanOptions{
		ArtifactDir:         artDir,
		MachineKind:         machineKind,
		TreeCommit:          "gpu-full-plan-test",
		ReferencePlainTorch: true,
		OptimizedPlainTorch: true,
	})
	if err != nil {
		t.Fatalf("BuildEquivalencePlans(full): %v", err)
	}
	if refPlan.GetPlanHash() == optPlan.GetPlanHash() {
		t.Fatalf("expected distinct full-plan hashes, both %q", refPlan.GetPlanHash())
	}

	client := startRealExecutor(t, py, "cuda")
	report, err := VerifyPlanEquivalence(ctx, client, VerifyEquivalenceOptions{
		ArtifactDir:   artDir,
		ReferencePlan: refPlan,
		OptimizedPlan: optPlan,
		Prompts:       [][]int32{{1, 2, 3, 4}, {5, 6, 7, 8}},
		MaxNewTokens:  16,
	})
	if err != nil {
		t.Fatalf("VerifyPlanEquivalence(full): %v", err)
	}
	reportJSON, err := MarshalEquivalenceReportJSON(report)
	if err != nil {
		t.Fatalf("MarshalEquivalenceReportJSON: %v", err)
	}
	t.Logf("full-plan equivalence report on %s:\n%s", machineKind, string(reportJSON))
	if !report.Equivalent {
		t.Fatalf("full-plan equivalence failed: %s", report.Discrepancy)
	}
}

func TestVerifyPlanEquivalence_CPU_FullStackReference(t *testing.T) {
	py, machineKind := requirePythonVxpu(t, false)
	ctx := t.Context()

	artDir := exportMultiOpFixtureArtifact(t, py)
	refPlan, optPlan, err := BuildEquivalencePlans(ctx, EquivalencePlanOptions{
		ArtifactDir:         artDir,
		MachineKind:         machineKind,
		TreeCommit:          "cpu-equivalence-test",
		TargetOp:            "vxpu::int4_linear",
		ReferenceBody:       "reference",
		OptimizedBody:       "reference",
		ReferencePlainTorch: true,
		OptimizedPlainTorch: true,
	})
	if err != nil {
		t.Fatalf("BuildEquivalencePlans(cpu): %v", err)
	}

	client := startRealExecutor(t, py, "cpu")
	report, err := VerifyPlanEquivalence(ctx, client, VerifyEquivalenceOptions{
		ArtifactDir:   artDir,
		ReferencePlan: refPlan,
		OptimizedPlan: optPlan,
		Prompts:       [][]int32{{1, 2, 3, 4}},
		MaxNewTokens:  8,
		TargetOp:      "vxpu::int4_linear",
		ReferenceBody: "reference",
		OptimizedBody: "reference",
	})
	if err != nil {
		t.Fatalf("VerifyPlanEquivalence(cpu): %v", err)
	}
	if !report.Equivalent {
		t.Fatalf("expected CPU reference plans to be equivalent, got discrepancy %q", report.Discrepancy)
	}
	if !slices.Contains(report.ReferenceObservedBodies, "reference") || !slices.Contains(report.OptimizedObservedBodies, "reference") {
		t.Errorf("expected reference observed bodies on CPU, got ref=%v opt=%v", report.ReferenceObservedBodies, report.OptimizedObservedBodies)
	}
}
