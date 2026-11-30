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

package kernelplan

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/protobuf/proto"
)

func almostEqual(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
}

func TestDeriveSpeculationMetrics(t *testing.T) {
	t.Run("partial acceptance across three positions", func(t *testing.T) {
		stats := &planpb.PlanExecutionStats{
			DecodeSteps:        proto.Int64(5),
			DraftedByPosition:  []int64{4, 4, 4},
			AcceptedByPosition: []int64{3, 2, 1},
		}
		m, err := DeriveSpeculationMetrics(stats)
		if err != nil {
			t.Fatalf("DeriveSpeculationMetrics: %v", err)
		}
		if !m.HasSpeculation {
			t.Fatal("HasSpeculation = false, want true")
		}
		if m.DecodeSteps != 5 || m.TotalDrafted != 12 || m.TotalAccepted != 6 {
			t.Fatalf("unexpected totals: %+v", m)
		}
		if !almostEqual(m.AcceptedDraftsAStep, 1.2, 1e-9) {
			t.Errorf("AcceptedDraftsAStep = %f, want 1.2", m.AcceptedDraftsAStep)
		}
		if !almostEqual(m.TokensAStreamAStep, 2.2, 1e-9) {
			t.Errorf("TokensAStreamAStep = %f, want 2.2", m.TokensAStreamAStep)
		}
		wantMarginal := []float64{0.75, 0.5, 0.25}
		for i, want := range wantMarginal {
			if !almostEqual(m.AcceptanceRateByPosition[i], want, 1e-9) {
				t.Errorf("AcceptanceRateByPosition[%d] = %f, want %f", i, m.AcceptanceRateByPosition[i], want)
			}
		}
		// Conditional trials: pos 0 has 4 trials (3 accepted), pos 1 has 3 (2 accepted), pos 2 has 2 (1 accepted).
		wantCond := []float64{0.75, 2.0 / 3.0, 0.5}
		for i, want := range wantCond {
			if !almostEqual(m.ConditionalRateByPosition[i], want, 1e-9) {
				t.Errorf("ConditionalRateByPosition[%d] = %f, want %f", i, m.ConditionalRateByPosition[i], want)
			}
		}
		// Geometric MLE alpha = (3+2+1) / (4+3+2) = 6/9 = 2/3.
		if !almostEqual(m.AcceptanceParam, 2.0/3.0, 1e-9) {
			t.Errorf("AcceptanceParam = %f, want %f", m.AcceptanceParam, 2.0/3.0)
		}
	})

	t.Run("undrafted run derives one token per step", func(t *testing.T) {
		stats := &planpb.PlanExecutionStats{
			DecodeSteps: proto.Int64(11),
		}
		m, err := DeriveSpeculationMetrics(stats)
		if err != nil {
			t.Fatalf("DeriveSpeculationMetrics: %v", err)
		}
		if m.HasSpeculation {
			t.Error("HasSpeculation = true, want false")
		}
		if !almostEqual(m.TokensAStreamAStep, 1.0, 1e-9) {
			t.Errorf("TokensAStreamAStep = %f, want 1.0", m.TokensAStreamAStep)
		}
		if m.AcceptedDraftsAStep != 0 || m.AcceptanceParam != 0 {
			t.Errorf("expected zero accepted/alpha for undrafted run, got %+v", m)
		}
	})

	t.Run("PopulateDerivedSpeculationStats and AttachPlan derive canonical fields", func(t *testing.T) {
		record := &planpb.PlanFile{
			Stats: &planpb.PlanExecutionStats{
				DecodeSteps:        proto.Int64(5),
				DraftedByPosition:  []int64{4, 4, 4},
				AcceptedByPosition: []int64{3, 2, 1},
			},
		}
		tree := &planpb.ModelTree{}
		if err := AttachPlan(tree, "", nil, record); err != nil {
			t.Fatalf("AttachPlan: %v", err)
		}
		if record.Stats.TokensAStreamAStep != nil {
			t.Error("AttachPlan mutated input record.Stats.TokensAStreamAStep")
		}
		if tree.GetStats().TokensAStreamAStep == nil || !almostEqual(tree.GetStats().GetTokensAStreamAStep(), 2.2, 1e-9) {
			t.Errorf("tree.Stats.TokensAStreamAStep = %v, want 2.2", tree.GetStats().TokensAStreamAStep)
		}
		if tree.GetStats().AcceptedDraftsAStep == nil || !almostEqual(tree.GetStats().GetAcceptedDraftsAStep(), 1.2, 1e-9) {
			t.Errorf("tree.Stats.AcceptedDraftsAStep = %v, want 1.2", tree.GetStats().AcceptedDraftsAStep)
		}
	})
}

func TestVerifySpeculativeRun_NegativeCases(t *testing.T) {
	validTokens := []int32{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21}
	makeRecord := func(depth int32, steps int64, drafted, accepted []int64) *planpb.PlanFile {
		return &planpb.PlanFile{
			Speculation: &planpb.SpeculationPlan{
				Policy: planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
				Depth:  depth,
			},
			Stats: &planpb.PlanExecutionStats{
				DecodeSteps:        proto.Int64(steps),
				DraftedByPosition:  drafted,
				AcceptedByPosition: accepted,
			},
		}
	}

	// Positive baseline sanity check: 1 prefill + 5 decode steps + (3+2+1) accepted = 12 tokens.
	if _, err := VerifySpeculativeRun(validTokens, validTokens, makeRecord(3, 5, []int64{4, 4, 4}, []int64{3, 2, 1})); err != nil {
		t.Fatalf("baseline VerifySpeculativeRun failed: %v", err)
	}

	t.Run("token mismatch returns TokenMismatchError", func(t *testing.T) {
		badTokens := append([]int32(nil), validTokens...)
		badTokens[4] = 999
		_, err := VerifySpeculativeRun(validTokens, badTokens, makeRecord(3, 5, []int64{4, 4, 4}, []int64{3, 2, 1}))
		if err == nil {
			t.Fatal("expected error for token mismatch, got nil")
		}
		var mismatch *TokenMismatchError
		if !errors.As(err, &mismatch) {
			t.Fatalf("expected *TokenMismatchError, got %T: %v", err, err)
		}
		if mismatch.Position != 4 || mismatch.Got != 999 || mismatch.Expected != 14 {
			t.Errorf("unexpected mismatch details: %+v", mismatch)
		}
	})

	t.Run("token length mismatch returns TokenMismatchError", func(t *testing.T) {
		_, err := VerifySpeculativeRun(validTokens, validTokens[:10], makeRecord(3, 4, []int64{3, 3, 3}, []int64{3, 2, 0}))
		var mismatch *TokenMismatchError
		if !errors.As(err, &mismatch) {
			t.Fatalf("expected *TokenMismatchError, got %T: %v", err, err)
		}
	})

	t.Run("empty tokens reject non-zero counts and accept zero counts", func(t *testing.T) {
		if _, err := VerifySpeculativeRun(nil, nil, makeRecord(3, 0, []int64{0, 0, 0}, []int64{0, 0, 0})); err != nil {
			t.Fatalf("expected empty run with zero counts to pass, got: %v", err)
		}
		_, err := VerifySpeculativeRun(nil, nil, makeRecord(3, 5, []int64{4, 3, 3}, []int64{3, 2, 1}))
		if err == nil {
			t.Fatal("expected error for empty tokens with non-zero counts, got nil")
		}
		if !strings.Contains(err.Error(), "speculative count mismatch") {
			t.Errorf("error = %q, want substring %q", err.Error(), "speculative count mismatch")
		}
	})

	badCountCases := []struct {
		name   string
		record *planpb.PlanFile
		want   string
	}{
		{
			name:   "inconsistent total decode tokens",
			record: makeRecord(3, 5, []int64{4, 4, 4}, []int64{3, 1, 1}),
			want:   "speculative count mismatch",
		},
		{
			name:   "accepted exceeds drafted at position",
			record: makeRecord(3, 5, []int64{4, 2, 2}, []int64{3, 3, 0}),
			want:   "exceeds drafted_by_position",
		},
		{
			name:   "non-monotonic accepted counts",
			record: makeRecord(3, 5, []int64{4, 4, 4}, []int64{2, 3, 1}),
			want:   "accepted_by_position must be non-increasing",
		},
		{
			name:   "non-monotonic drafted counts",
			record: makeRecord(3, 5, []int64{3, 4, 4}, []int64{3, 2, 1}),
			want:   "drafted_by_position must be non-increasing",
		},
		{
			name:   "drafted exceeds decode steps",
			record: makeRecord(3, 3, []int64{4, 4, 4}, []int64{3, 3, 2}),
			want:   "exceeds decode_steps",
		},
		{
			name:   "mismatched drafted and accepted lengths",
			record: makeRecord(3, 5, []int64{4, 4, 4}, []int64{3, 2}),
			want:   "does not match accepted_by_position length",
		},
		{
			name:   "position length differs from planned depth",
			record: makeRecord(2, 5, []int64{4, 4, 4}, []int64{3, 2, 1}),
			want:   "does not match planned depth",
		},
		{
			name: "missing decode_steps",
			record: &planpb.PlanFile{
				Speculation: &planpb.SpeculationPlan{
					Policy: planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
					Depth:  3,
				},
				Stats: &planpb.PlanExecutionStats{
					DraftedByPosition:  []int64{4, 4, 4},
					AcceptedByPosition: []int64{3, 2, 1},
				},
			},
			want: "missing decode_steps",
		},
		{
			name:   "negative accepted count",
			record: makeRecord(3, 5, []int64{4, 4, 4}, []int64{3, 2, -1}),
			want:   "must be non-negative",
		},
	}
	for _, tc := range badCountCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := VerifySpeculativeRun(validTokens, validTokens, tc.record)
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.want)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("error = %q, want substring %q", err.Error(), tc.want)
			}
		})
	}
}

func TestSpeculationExactnessThroughExecutor(t *testing.T) {
	root := findGitRoot()
	pyBin := findPythonBin(root)

	checkCmd := exec.Command(pyBin, "-c", "import grpc, torch, vxpu.server, vxpu.export, vxpu.fixtures.tiny_deepseek_v41; from vxpu.deepseek_v41 import _fork; _fork()")
	checkCmd.Env = pythonEnv(root)
	if out, err := checkCmd.CombinedOutput(); err != nil {
		if os.Getenv("VXPU_REQUIRE_MODEL_SOURCE") == "1" {
			t.Fatalf("python executor environment unavailable (%s): %v\n%s", pyBin, err, string(out))
		}
		t.Skipf("python executor environment unavailable (%s): %v", pyBin, err)
	}

	device := "cpu"
	if isCUDASupported(pyBin) {
		device = "cuda"
	}

	td := t.TempDir()
	artDir := exportConsistentDrafterArtifact(t, root, pyBin, td, device)
	diskRecordPath := filepath.Join(td, "executor_run_record.pb")
	workDir := filepath.Join(td, "executor_work")

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Minute)
	defer cancel()

	client := startExactnessExecutor(t, ctx, root, pyBin, device, workDir, diskRecordPath)

	baseLoadReq := buildLoadModelRequest(t, artDir)
	prompt := []int32{5, 12, 19, 26}
	const maxNewTokens = 12

	// 1. Undrafted run through gRPC.
	undraftedPlan := &planpb.PlanFile{}
	undraftedHash, err := PlanHash(undraftedPlan)
	if err != nil {
		t.Fatalf("PlanHash undrafted: %v", err)
	}
	undraftedPlan.PlanHash = undraftedHash

	undraftedReq := proto.Clone(baseLoadReq).(*pb.LoadModelRequest)
	undraftedReq.PlanFile = undraftedPlan

	undraftedTokens, undraftedRecord, err := ExecuteRun(ctx, client, undraftedReq, prompt, maxNewTokens)
	if err != nil {
		t.Fatalf("undrafted ExecuteRun: %v", err)
	}
	if len(undraftedTokens) != maxNewTokens {
		t.Fatalf("undrafted generated %d tokens, want %d", len(undraftedTokens), maxNewTokens)
	}
	if undraftedRecord.GetStats().TokensAStreamAStep != nil {
		t.Errorf("undrafted run record unexpectedly populated tokens_a_stream_a_step in Python: %v", undraftedRecord.GetStats().GetTokensAStreamAStep())
	}
	if undraftedRecord.GetStats().AcceptedDraftsAStep != nil {
		t.Errorf("undrafted run record unexpectedly populated accepted_drafts_a_step in Python: %v", undraftedRecord.GetStats().GetAcceptedDraftsAStep())
	}
	undraftedMetrics, err := DeriveSpeculationMetrics(undraftedRecord.GetStats())
	if err != nil {
		t.Fatalf("DeriveSpeculationMetrics undrafted: %v", err)
	}
	if undraftedMetrics.HasSpeculation {
		t.Errorf("undrafted run unexpectedly reported HasSpeculation=true: %+v", undraftedMetrics)
	}
	if !almostEqual(undraftedMetrics.TokensAStreamAStep, 1.0, 1e-9) {
		t.Errorf("undrafted TokensAStreamAStep = %f, want 1.0", undraftedMetrics.TokensAStreamAStep)
	}

	// 2. Fixed-depth speculative run (depth=3) through gRPC on the same executor.
	specPlan := &planpb.PlanFile{
		Speculation: &planpb.SpeculationPlan{
			Policy: planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
			Depth:  3,
		},
	}
	specHash, err := PlanHash(specPlan)
	if err != nil {
		t.Fatalf("PlanHash speculative: %v", err)
	}
	specPlan.PlanHash = specHash

	specReq := proto.Clone(baseLoadReq).(*pb.LoadModelRequest)
	specReq.PlanFile = specPlan

	specTokens, specRecord, err := ExecuteRun(ctx, client, specReq, prompt, maxNewTokens)
	if err != nil {
		t.Fatalf("speculative ExecuteRun: %v", err)
	}
	if specRecord.GetStats().TokensAStreamAStep != nil {
		t.Errorf("speculative run record unexpectedly populated tokens_a_stream_a_step in Python: %v", specRecord.GetStats().GetTokensAStreamAStep())
	}
	if specRecord.GetStats().AcceptedDraftsAStep != nil {
		t.Errorf("speculative run record unexpectedly populated accepted_drafts_a_step in Python: %v", specRecord.GetStats().GetAcceptedDraftsAStep())
	}

	metrics, err := VerifySpeculativeRun(undraftedTokens, specTokens, specRecord)
	if err != nil {
		t.Fatalf("VerifySpeculativeRun: %v", err)
	}
	if metrics.TokensAStreamAStep <= 1.0 {
		t.Fatalf("expected TokensAStreamAStep > 1.0, got %f (metrics=%+v)", metrics.TokensAStreamAStep, metrics)
	}
	if metrics.AcceptedDraftsAStep <= 0 || metrics.AcceptanceParam <= 0 {
		t.Fatalf("expected positive acceptance metrics, got %+v", metrics)
	}

	// 3. Verify Go reads the real Python-written on-disk run record and derives identical metrics.
	diskRecord, err := ReadPlan(diskRecordPath)
	if err != nil {
		t.Fatalf("ReadPlan(%s): %v", diskRecordPath, err)
	}
	diskMetrics, err := VerifySpeculativeRun(undraftedTokens, specTokens, diskRecord)
	if err != nil {
		t.Fatalf("VerifySpeculativeRun on disk record: %v", err)
	}
	if !almostEqual(diskMetrics.TokensAStreamAStep, metrics.TokensAStreamAStep, 1e-9) ||
		!almostEqual(diskMetrics.AcceptanceParam, metrics.AcceptanceParam, 1e-9) {
		t.Fatalf("disk record metrics %+v differ from gRPC record metrics %+v", diskMetrics, metrics)
	}

	// 4. Verify mid-prefix EOS and short max_new_tokens exactness and count consistency over gRPC.
	eosTarget := undraftedTokens[2]
	eosSpecTokens, eosSpecRecord, err := ExecuteRun(ctx, client, specReq, prompt, maxNewTokens, eosTarget)
	if err != nil {
		t.Fatalf("EOS speculative ExecuteRun: %v", err)
	}
	eosUndraftedTokens, _, err := ExecuteRun(ctx, client, undraftedReq, prompt, maxNewTokens, eosTarget)
	if err != nil {
		t.Fatalf("EOS undrafted ExecuteRun: %v", err)
	}
	if _, err := VerifySpeculativeRun(eosUndraftedTokens, eosSpecTokens, eosSpecRecord); err != nil {
		t.Fatalf("EOS VerifySpeculativeRun: %v", err)
	}

	shortSpecTokens, shortSpecRecord, err := ExecuteRun(ctx, client, specReq, prompt, 3)
	if err != nil {
		t.Fatalf("short speculative ExecuteRun: %v", err)
	}
	if _, err := VerifySpeculativeRun(undraftedTokens[:3], shortSpecTokens, shortSpecRecord); err != nil {
		t.Fatalf("short VerifySpeculativeRun: %v", err)
	}

	t.Logf(
		"Go-driven speculation exactness (%s, depth=3): tokens=%v decode_steps=%d drafted=%v accepted=%v tokens_a_stream_a_step=%.2f accepted_drafts_a_step=%.2f alpha=%.3f",
		device,
		specTokens,
		metrics.DecodeSteps,
		specRecord.GetStats().GetDraftedByPosition(),
		specRecord.GetStats().GetAcceptedByPosition(),
		metrics.TokensAStreamAStep,
		metrics.AcceptedDraftsAStep,
		metrics.AcceptanceParam,
	)
}

func pythonEnv(root string) []string {
	env := os.Environ()
	if root != "" {
		env = append(env, "PYTHONPATH="+filepath.Join(root, "vxpu/python"))
		venvBin := filepath.Join(root, ".venv/bin")
		if _, err := os.Stat(venvBin); err == nil {
			env = append(env, "PATH="+venvBin+":"+os.Getenv("PATH"))
		}
	}
	return env
}

func exportConsistentDrafterArtifact(t *testing.T, root, pyBin, baseDir, device string) string {
	t.Helper()
	pathFile := filepath.Join(baseDir, "art_dir.txt")
	script := `
import sys
from vxpu.fixtures import tiny_deepseek_v41
art_dir = tiny_deepseek_v41.export_consistent_drafter_artifact(
    sys.argv[1],
    max_cache_len=64,
    prompt_ids=(5, 12, 19, 26),
    max_new_tokens=12,
    device=sys.argv[2],
)
with open(sys.argv[3], "w", encoding="utf-8") as f:
    f.write(art_dir)
`
	cmd := exec.Command(pyBin, "-c", script, baseDir, device, pathFile)
	cmd.Env = pythonEnv(root)
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	if err := cmd.Run(); err != nil {
		t.Fatalf("export_consistent_drafter_artifact failed: %v\noutput:\n%s", err, out.String())
	}
	raw, err := os.ReadFile(pathFile)
	if err != nil {
		t.Fatalf("read exported artifact path: %v", err)
	}
	artDir := strings.TrimSpace(string(raw))
	if artDir == "" {
		t.Fatalf("export_consistent_drafter_artifact wrote empty path\noutput:\n%s", out.String())
	}
	return artDir
}

func buildLoadModelRequest(t *testing.T, artDir string) *pb.LoadModelRequest {
	t.Helper()
	readFile := func(name string) []byte {
		data, err := os.ReadFile(filepath.Join(artDir, name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		return data
	}
	return &pb.LoadModelRequest{
		ManifestJson: string(readFile("manifest.json")),
		BindingJson:  string(readFile("binding.json")),
		PrefillGraph: readFile("prefill.pt2"),
		DecodeGraph:  readFile("decode.pt2"),
		DraftGraph:   readFile("draft.pt2"),
		VerifyGraph:  readFile("verify.pt2"),
	}
}

func startExactnessExecutor(t *testing.T, ctx context.Context, root, pyBin, device, workDir, runRecordPath string) pb.ExecutorClient {
	t.Helper()

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen for free port: %v", err)
	}
	port := lis.Addr().(*net.TCPAddr).Port
	if err := lis.Close(); err != nil {
		t.Fatalf("close probe listener: %v", err)
	}

	addr := fmt.Sprintf("127.0.0.1:%d", port)
	cmd := exec.CommandContext(
		ctx,
		pyBin, "-u", "-m", "vxpu.server",
		"--host", "127.0.0.1",
		"--port", fmt.Sprintf("%d", port),
		"--device", device,
		"--work-dir", workDir,
	)
	cmd.Env = append(pythonEnv(root), "VXPU_RUN_RECORD="+runRecordPath)
	var logs bytes.Buffer
	cmd.Stdout = &logs
	cmd.Stderr = &logs
	if err := cmd.Start(); err != nil {
		t.Fatalf("start vxpu.server: %v", err)
	}
	t.Cleanup(func() {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
		}
		_ = cmd.Wait()
		if t.Failed() {
			t.Logf("vxpu.server logs:\n%s", logs.String())
		}
	})

	conn, err := grpc.NewClient(
		addr,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(256*1024*1024),
			grpc.MaxCallSendMsgSize(256*1024*1024),
		),
	)
	if err != nil {
		t.Fatalf("dial executor %s: %v", addr, err)
	}
	t.Cleanup(func() {
		_ = conn.Close()
	})
	client := pb.NewExecutorClient(conn)

	deadline := time.Now().Add(60 * time.Second)
	for time.Now().Before(deadline) {
		probeCtx, probeCancel := context.WithTimeout(ctx, time.Second)
		_, err := client.GetLoad(probeCtx, &pb.GetLoadRequest{})
		probeCancel()
		if err == nil {
			return client
		}
		time.Sleep(100 * time.Millisecond)
	}
	t.Fatalf("executor at %s did not become ready within 60s\nlogs:\n%s", addr, logs.String())
	return nil
}
