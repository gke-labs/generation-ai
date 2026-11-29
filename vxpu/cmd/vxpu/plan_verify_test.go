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
	"context"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"google.golang.org/grpc"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
)

type cliVerifyFakeExecutor struct {
	pb.UnimplementedExecutorServer
	mu         sync.Mutex
	loadIdx    int
	planHashes []string
	tokens     [][]int32
}

func (f *cliVerifyFakeExecutor) LoadModel(_ context.Context, _ *pb.LoadModelRequest) (*pb.LoadModelResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.loadIdx++
	return &pb.LoadModelResponse{Success: true}, nil
}

func (f *cliVerifyFakeExecutor) GetLoad(_ context.Context, _ *pb.GetLoadRequest) (*pb.GetLoadResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return &pb.GetLoadResponse{
		State:    pb.LoadState_LOAD_STATE_READY,
		PlanHash: f.planHashes[f.loadIdx-1],
	}, nil
}

func (f *cliVerifyFakeExecutor) NewSession(_ context.Context, _ *pb.NewSessionRequest) (*pb.NewSessionResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return &pb.NewSessionResponse{SessionId: fmt.Sprintf("s-%d", f.loadIdx), PlanHash: f.planHashes[f.loadIdx-1]}, nil
}

func (f *cliVerifyFakeExecutor) Execute(_ *pb.ExecuteRequest, stream grpc.ServerStreamingServer[pb.ExecuteResponse]) error {
	f.mu.Lock()
	toks := f.tokens[f.loadIdx-1]
	f.mu.Unlock()
	if err := stream.Send(&pb.ExecuteResponse{Response: &pb.GenerateResponse{TokenIds: toks}}); err != nil {
		return err
	}
	return stream.Send(&pb.ExecuteResponse{
		Response: &pb.GenerateResponse{Done: true, FinishReason: "length", Generated: int32(len(toks)), MsPerToken: 2.0},
	})
}

func startCLIFakeExecutor(t *testing.T, srv *cliVerifyFakeExecutor) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	gs := grpc.NewServer()
	pb.RegisterExecutorServer(gs, srv)
	go func() { _ = gs.Serve(lis) }()
	t.Cleanup(gs.Stop)
	return lis.Addr().String()
}

func TestCmdPlanVerify(t *testing.T) {
	ctx := t.Context()
	tmp := t.TempDir()
	artDir := filepath.Join(tmp, "artifact")
	if err := os.MkdirAll(artDir, 0o755); err != nil {
		t.Fatalf("mkdir artifact: %v", err)
	}
	for name, content := range map[string]string{
		"manifest.json": `{"tensors":{}}`,
		"binding.json":  `{"bound":{},"state":["kv"]}`,
		"prefill.pt2":   "prefill",
		"decode.pt2":    "decode",
	} {
		if err := os.WriteFile(filepath.Join(artDir, name), []byte(content), 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}

	refPlan := &planpb.PlanFile{
		ArtifactMd5: "abc",
		TreeCommit:  "c1",
		Goal:        planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH,
	}
	if err := kernelplan.EnsurePlanIdentity(refPlan); err != nil {
		t.Fatalf("EnsurePlanIdentity(ref): %v", err)
	}
	optPlan := &planpb.PlanFile{
		ArtifactMd5: "abc",
		TreeCommit:  "c1",
		Goal:        planpb.PlanGoal_PLAN_GOAL_SPEED,
	}
	if err := kernelplan.EnsurePlanIdentity(optPlan); err != nil {
		t.Fatalf("EnsurePlanIdentity(opt): %v", err)
	}

	refPath := filepath.Join(tmp, "ref.json")
	optPath := filepath.Join(tmp, "opt.json")
	refBytes, err := kernelplan.MarshalAsJSON(refPlan)
	if err != nil {
		t.Fatalf("marshal ref plan: %v", err)
	}
	optBytes, err := kernelplan.MarshalAsJSON(optPlan)
	if err != nil {
		t.Fatalf("marshal opt plan: %v", err)
	}
	if err := os.WriteFile(refPath, refBytes, 0o644); err != nil {
		t.Fatalf("write ref plan: %v", err)
	}
	if err := os.WriteFile(optPath, optBytes, 0o644); err != nil {
		t.Fatalf("write opt plan: %v", err)
	}

	// Passing equivalence run.
	passAddr := startCLIFakeExecutor(t, &cliVerifyFakeExecutor{
		planHashes: []string{refPlan.PlanHash, optPlan.PlanHash},
		tokens:     [][]int32{{4, 5, 6}, {4, 5, 6}},
	})
	passOut := filepath.Join(tmp, "pass_report.json")
	if err := cmdPlan(ctx, []string{
		"verify",
		"--artifact", artDir,
		"--executor", passAddr,
		"--reference-plan", refPath,
		"--optimized-plan", optPath,
		"--prompts", "1,2,3",
		"--max-new-tokens", "3",
		"--out", passOut,
	}); err != nil {
		t.Fatalf("cmdPlan verify (pass) failed: %v", err)
	}
	raw, err := os.ReadFile(passOut)
	if err != nil {
		t.Fatalf("read pass report: %v", err)
	}
	rep, err := planner.UnmarshalEquivalenceReportJSON(raw)
	if err != nil {
		t.Fatalf("unmarshal pass report: %v", err)
	}
	if !rep.Equivalent {
		t.Fatalf("expected equivalent report, got %q", rep.Discrepancy)
	}

	// Failing equivalence run returns an error and writes the non-equivalent report.
	failAddr := startCLIFakeExecutor(t, &cliVerifyFakeExecutor{
		planHashes: []string{refPlan.PlanHash, optPlan.PlanHash},
		tokens:     [][]int32{{4, 5, 6}, {4, 99, 6}},
	})
	failOut := filepath.Join(tmp, "fail_report.json")
	err = cmdPlan(ctx, []string{
		"verify",
		"--artifact", artDir,
		"--executor", failAddr,
		"--reference-plan", refPath,
		"--optimized-plan", optPath,
		"--prompts", "1,2,3",
		"--max-new-tokens", "3",
		"--out", failOut,
	})
	if err == nil || !strings.Contains(err.Error(), "not equivalent") {
		t.Fatalf("expected non-equivalent error, got %v", err)
	}
	failRaw, err := os.ReadFile(failOut)
	if err != nil {
		t.Fatalf("read fail report: %v", err)
	}
	failRep, err := planner.UnmarshalEquivalenceReportJSON(failRaw)
	if err != nil {
		t.Fatalf("unmarshal fail report: %v", err)
	}
	if failRep.Equivalent {
		t.Fatal("expected fail report to record equivalent=false")
	}

	// Stray positional arguments and non-positive --max-new-tokens are rejected.
	if err := cmdPlan(ctx, []string{
		"verify",
		"--artifact", artDir,
		"--executor", passAddr,
		"--reference-plan", refPath,
		"--optimized-plan", optPath,
		"extra",
		"--out", passOut,
	}); err == nil || !strings.Contains(err.Error(), "unexpected positional arguments") {
		t.Fatalf("expected stray positional args error, got %v", err)
	}
	if err := cmdPlan(ctx, []string{
		"verify",
		"--artifact", artDir,
		"--executor", passAddr,
		"--reference-plan", refPath,
		"--optimized-plan", optPath,
		"--max-new-tokens", "0",
	}); err == nil || !strings.Contains(err.Error(), "--max-new-tokens must be positive") {
		t.Fatalf("expected non-positive --max-new-tokens error, got %v", err)
	}

	// Explicit plan files with --op but no --optimized-body are rejected.
	if err := cmdPlan(ctx, []string{
		"verify",
		"--artifact", artDir,
		"--executor", passAddr,
		"--reference-plan", refPath,
		"--optimized-plan", optPath,
		"--op", "vxpu::int4_linear",
	}); err == nil || !strings.Contains(err.Error(), "optimized body is required") {
		t.Fatalf("expected missing --optimized-body error, got %v", err)
	}

	// Explicit plan files with no pre-populated plan_hash get canonical identity ensured and verified.
	hashlessRef := &planpb.PlanFile{ArtifactMd5: "abc", TreeCommit: "c1", Goal: planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH}
	hashlessOpt := &planpb.PlanFile{ArtifactMd5: "abc", TreeCommit: "c1", Goal: planpb.PlanGoal_PLAN_GOAL_SPEED}
	hashlessRefBytes, _ := kernelplan.MarshalAsJSON(hashlessRef)
	hashlessOptBytes, _ := kernelplan.MarshalAsJSON(hashlessOpt)
	hashlessRefPath := filepath.Join(tmp, "hashless_ref.json")
	hashlessOptPath := filepath.Join(tmp, "hashless_opt.json")
	if err := os.WriteFile(hashlessRefPath, hashlessRefBytes, 0o644); err != nil {
		t.Fatalf("write hashless ref: %v", err)
	}
	if err := os.WriteFile(hashlessOptPath, hashlessOptBytes, 0o644); err != nil {
		t.Fatalf("write hashless opt: %v", err)
	}
	hashlessAddr := startCLIFakeExecutor(t, &cliVerifyFakeExecutor{
		planHashes: []string{refPlan.PlanHash, optPlan.PlanHash},
		tokens:     [][]int32{{4, 5, 6}, {4, 5, 6}},
	})
	hashlessOut := filepath.Join(tmp, "hashless_report.json")
	if err := cmdPlan(ctx, []string{
		"verify",
		"--artifact", artDir,
		"--executor", hashlessAddr,
		"--reference-plan", hashlessRefPath,
		"--optimized-plan", hashlessOptPath,
		"--prompts", "1,2,3",
		"--max-new-tokens", "3",
		"--out", hashlessOut,
	}); err != nil {
		t.Fatalf("cmdPlan verify (hashless plan files) failed: %v", err)
	}
}
