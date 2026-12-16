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
	"encoding/json"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"

	"github.com/gke-labs/generation-ai/vxpu/internal/testenv"
	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

type executorArtifact struct {
	manifestJSON string
	bindingJSON  string
	prefillGraph []byte
	decodeGraph  []byte
	verifyGraph  []byte
	md5          string
}

func readExecutorArtifact(t *testing.T, dir string) executorArtifact {
	t.Helper()
	read := func(name string) []byte {
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		return b
	}
	manifest := read("manifest.json")
	binding := read("binding.json")
	prefill := read("prefill.pt2")
	decode := read("decode.pt2")
	verify := read("verify.pt2")
	return executorArtifact{
		manifestJSON: string(manifest),
		bindingJSON:  string(binding),
		prefillGraph: prefill,
		decodeGraph:  decode,
		verifyGraph:  verify,
		md5:          ComputeArtifactMD5(manifest, binding),
	}
}

func startPythonExecutor(t *testing.T, root, pyBin, device, runRecordPath string) (pb.ExecutorClient, func()) {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("reserve free port: %v", err)
	}
	addr := lis.Addr().String()
	_, portStr, err := net.SplitHostPort(addr)
	if err != nil {
		_ = lis.Close()
		t.Fatalf("split host/port %q: %v", addr, err)
	}
	if err := lis.Close(); err != nil {
		t.Fatalf("release reserved port: %v", err)
	}

	var logs bytes.Buffer
	cmd := exec.Command(
		pyBin, "-u", "-m", "vxpu.server",
		"--host", "127.0.0.1",
		"--port", portStr,
		"--device", device,
		"--keep-alive", "300",
	)
	env := append(os.Environ(),
		"VXPU_RUN_RECORD="+runRecordPath,
		"PYTHONDONTWRITEBYTECODE=1",
		"PYTHONUNBUFFERED=1",
	)
	if root != "" {
		env = append(env, "PYTHONPATH="+filepath.Join(root, "vxpu/python"))
	}
	cmd.Env = env
	cmd.Stdout = &logs
	cmd.Stderr = &logs
	if err := cmd.Start(); err != nil {
		t.Fatalf("start vxpu.server: %v", err)
	}

	deadline := time.Now().Add(30 * time.Second)
	for time.Now().Before(deadline) {
		c, dialErr := net.DialTimeout("tcp", addr, 200*time.Millisecond)
		if dialErr == nil {
			_ = c.Close()
			break
		}
		if cmd.ProcessState != nil {
			t.Fatalf("vxpu.server exited early:\n%s", logs.String())
		}
		time.Sleep(150 * time.Millisecond)
	}

	conn, err := grpc.NewClient(
		addr,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(64<<20),
			grpc.MaxCallSendMsgSize(64<<20),
		),
	)
	if err != nil {
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
		t.Fatalf("dial vxpu.server %s: %v\nlogs:\n%s", addr, err, logs.String())
	}

	cleanup := func() {
		_ = conn.Close()
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
			_, _ = cmd.Process.Wait()
		}
		if t.Failed() {
			t.Logf("vxpu.server logs:\n%s", logs.String())
		}
	}
	return pb.NewExecutorClient(conn), cleanup
}

func waitExecutorReady(t *testing.T, ctx context.Context, execClient pb.ExecutorClient) *pb.GetLoadResponse {
	t.Helper()
	deadline := time.Now().Add(90 * time.Second)
	for time.Now().Before(deadline) {
		resp, err := execClient.GetLoad(ctx, &pb.GetLoadRequest{})
		if err != nil {
			t.Fatalf("GetLoad: %v", err)
		}
		switch resp.GetState() {
		case pb.LoadState_LOAD_STATE_READY:
			return resp
		case pb.LoadState_LOAD_STATE_FAILED:
			t.Fatalf("executor load failed: %s", resp.GetError())
		}
		time.Sleep(150 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for executor LOAD_STATE_READY")
	return nil
}

func executeGreedy(
	t *testing.T,
	ctx context.Context,
	execClient pb.ExecutorClient,
	sessionID string,
	inputIDs []int32,
	maxNewTokens int32,
) ([]int32, int) {
	t.Helper()
	doSample := false
	ignoreEOS := true
	stream, err := execClient.Execute(ctx, &pb.ExecuteRequest{
		Request: &pb.GenerateRequest{
			SessionId:    sessionID,
			InputIds:     inputIDs,
			MaxNewTokens: &maxNewTokens,
			DoSample:     &doSample,
			IgnoreEos:    &ignoreEOS,
		},
		Telemetry: pb.Telemetry_TELEMETRY_SUMMARY,
	})
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	var tokens []int32
	decodeSteps := 0
	for {
		chunk, err := stream.Recv()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatalf("Execute stream recv: %v", err)
		}
		resp := chunk.GetResponse()
		tokens = append(tokens, resp.GetTokenIds()...)
		if resp.GetDone() && chunk.GetTelemetryJson() != "" {
			var tel struct {
				DecodeSteps int `json:"decode_steps"`
			}
			if err := json.Unmarshal([]byte(chunk.GetTelemetryJson()), &tel); err != nil {
				t.Fatalf("unmarshal telemetry_json %q: %v", chunk.GetTelemetryJson(), err)
			}
			decodeSteps = tel.DecodeSteps
		}
	}
	return tokens, decodeSteps
}

// TestSeparateDraftSpeculationOverGRPC drives a tiny 4-bit Qwen3-MoE target and
// a tiny dense Qwen3 draft model from Go through the real executor gRPC stack.
// It verifies exact token identity between an undrafted PlanFile and a
// fixed-depth separate draft-model PlanFile, checks tokens_a_stream_a_step > 1,
// verifies KV rollback across partial and zero acceptance, and confirms
// synchronous refusal of incompatible draft models at LoadModel.
func TestSeparateDraftSpeculationOverGRPC(t *testing.T) {
	root := testenv.FindGitRoot()
	pyBin := testenv.FindPythonBin(root)

	checkCmd := exec.Command(pyBin, "-c", "import torch, transformers, vxpu.export, vxpu.server, vxpu.fixtures.tiny_qwen3_moe")
	if root != "" {
		checkCmd.Env = append(os.Environ(), "PYTHONPATH="+filepath.Join(root, "vxpu/python"))
	}
	if out, err := checkCmd.CombinedOutput(); err != nil {
		if os.Getenv("VXPU_REQUIRE_MODEL_SOURCE") == "1" {
			t.Fatalf("python vxpu runtime unavailable (%s): %v\n%s", pyBin, err, string(out))
		}
		t.Skipf("python vxpu runtime unavailable (%s): %v", pyBin, err)
	}

	device := os.Getenv("VXPU_TEST_DEVICE")
	if device == "" {
		if testenv.IsCUDASupported(pyBin) {
			device = "cuda"
		} else {
			device = "cpu"
		}
	}

	td := t.TempDir()
	targetArtDir := filepath.Join(td, "target_art")
	runPython := func(script string, args ...string) {
		t.Helper()
		cmdArgs := append([]string{"-c", script}, args...)
		cmd := exec.Command(pyBin, cmdArgs...)
		if root != "" {
			cmd.Env = append(os.Environ(), "PYTHONPATH="+filepath.Join(root, "vxpu/python"))
		}
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("python helper failed: %v\nOutput:\n%s", err, string(out))
		}
	}

	// Export tiny 4-bit INT4 (GPTQ) Qwen3-MoE target with multi-row verify.pt2 (step_tokens=4).
	runPython(`
import os, sys
from vxpu.fixtures import tiny_qwen3_moe
from vxpu.export import export_artifact

base, target_art = sys.argv[1], sys.argv[2]
model_dir = tiny_qwen3_moe.write(os.path.join(base, "target_model"), quant_method="gptq")
export_artifact(model_dir, target_art, max_cache_len=64, step_tokens=4)
`, td, targetArtDir)

	art := readExecutorArtifact(t, targetArtDir)
	runRecordPath := filepath.Join(td, "run_record.pb")
	execClient, cleanup := startPythonExecutor(t, root, pyBin, device, runRecordPath)
	defer cleanup()

	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Minute)
	defer cancel()

	// Step 1: Load undrafted PlanFile and capture exact greedy reference tokens.
	undraftedPlan := &planpb.PlanFile{
		ArtifactMd5: art.md5,
		TreeCommit:  "test-commit",
	}
	if err := EnsurePlanIdentity(undraftedPlan); err != nil {
		t.Fatalf("EnsurePlanIdentity(undrafted): %v", err)
	}
	if _, err := execClient.LoadModel(ctx, &pb.LoadModelRequest{
		ManifestJson: art.manifestJSON,
		BindingJson:  art.bindingJSON,
		PrefillGraph: art.prefillGraph,
		DecodeGraph:  art.decodeGraph,
		VerifyGraph:  art.verifyGraph,
		PlanFile:     undraftedPlan,
	}); err != nil {
		t.Fatalf("LoadModel(undrafted): %v", err)
	}
	loadResp := waitExecutorReady(t, ctx, execClient)
	if loadResp.GetPlanHash() != undraftedPlan.GetPlanHash() {
		t.Fatalf("undrafted GetLoad plan_hash = %q, want %q", loadResp.GetPlanHash(), undraftedPlan.GetPlanHash())
	}

	promptA := []int32{1, 2, 3, 4}
	promptB := []int32{7, 8, 9, 10}
	const maxNew = int32(14)

	sessA, err := execClient.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		t.Fatalf("NewSession(undrafted A): %v", err)
	}
	baseTokensA, baseStepsA := executeGreedy(t, ctx, execClient, sessA.GetSessionId(), promptA, maxNew)
	if len(baseTokensA) != int(maxNew) {
		t.Fatalf("undrafted A generated %d tokens, want %d", len(baseTokensA), maxNew)
	}
	undraftedRec, err := ReadPlan(runRecordPath)
	if err != nil {
		t.Fatalf("ReadPlan(undrafted): %v", err)
	}
	undraftedMetrics, err := DeriveSpeculationMetrics(undraftedRec.GetStats())
	if err != nil {
		t.Fatalf("DeriveSpeculationMetrics(undrafted): %v", err)
	}
	if undraftedMetrics.TokensAStreamAStep != 1.0 {
		t.Fatalf("undrafted tokens_a_stream_a_step = %.3f, want 1.0", undraftedMetrics.TokensAStreamAStep)
	}

	// Follow-up turn on session A and independent session B for multi-turn/rollback checks.
	followPromptA := append(append([]int32{}, promptA...), baseTokensA[0], baseTokensA[1], 42, 43)
	baseFollowA, _ := executeGreedy(t, ctx, execClient, sessA.GetSessionId(), followPromptA, 8)
	sessB, err := execClient.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		t.Fatalf("NewSession(undrafted B): %v", err)
	}
	baseTokensB, _ := executeGreedy(t, ctx, execClient, sessB.GetSessionId(), promptB, 10)

	// Step 2: Export a tiny dense Qwen3 draft artifact (matching vocab=256) with
	// selected transitions from baseTokensA so a single run exercises full (3/3),
	// partial (2/3, 1/3), and zero (0/3) draft acceptance with KV rollback,
	// plus an incompatible vocab-mismatched draft artifact (vocab=128).
	draftArtDir := filepath.Join(td, "draft_art")
	badVocabDraftDir := filepath.Join(td, "bad_vocab_draft_art")
	tokStrings := make([]string, len(baseTokensA))
	for i, tok := range baseTokensA {
		tokStrings[i] = strconv.Itoa(int(tok))
	}
	runPython(`
import os, sys
from vxpu.fixtures import tiny_qwen3_moe
from vxpu.export import export_artifact

base, draft_art, bad_art, traj_csv = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
traj = [int(x) for x in traj_csv.split(",") if x]
# Map 3-in-a-row (full accept), 2-in-a-row (partial accept + rollback), and 1 (partial + rollback);
# leave other positions unmapped to force 0/3 rejections and full KV rollback.
transitions = {}
for idx in (0, 1, 2, 4, 5, 7):
    if idx + 1 < len(traj) and traj[idx] not in transitions:
        transitions[traj[idx]] = traj[idx + 1]

draft_model = tiny_qwen3_moe.write_draft(
    os.path.join(base, "draft_model"),
    vocab_size=tiny_qwen3_moe.VOCAB_SIZE,
    transitions=transitions,
)
export_artifact(draft_model, draft_art, max_cache_len=64)

bad_model = tiny_qwen3_moe.write_draft(
    os.path.join(base, "bad_vocab_model"),
    vocab_size=128,
)
export_artifact(bad_model, bad_art, max_cache_len=64)
`, td, draftArtDir, badVocabDraftDir, strings.Join(tokStrings, ","))

	// Step 3: Verify incompatible plans are refused synchronously at LoadModel
	// without evicting the resident undrafted engine.
	refusalCases := []struct {
		name        string
		verifyGraph []byte
		spec        *planpb.SpeculationPlan
		programs    []*planpb.Program
		kvPool      *planpb.KVPagePoolPlan
		wantSubstr  string
	}{
		{
			name:        "kv page size mismatch",
			verifyGraph: art.verifyGraph,
			kvPool: &planpb.KVPagePoolPlan{
				NumPages: 8,
				PageSize: 32,
			},
			wantSubstr: "page_size",
		},
		{
			name:        "vocab mismatch",
			verifyGraph: art.verifyGraph,
			spec: &planpb.SpeculationPlan{
				Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
				Depth:         3,
				VerifyProgram: ProgramNameVerify,
				DraftProgram:  ProgramNameDraft,
			},
			programs: []*planpb.Program{
				{Name: ProgramNameVerify, Graph: "verify.pt2"},
				{Name: ProgramNameDraft, Graph: "decode.pt2", Artifact: badVocabDraftDir},
			},
			wantSubstr: "vocab_size",
		},
		{
			name:        "missing verify graph",
			verifyGraph: nil,
			spec: &planpb.SpeculationPlan{
				Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
				Depth:         3,
				VerifyProgram: ProgramNameVerify,
				DraftProgram:  ProgramNameDraft,
			},
			programs: []*planpb.Program{
				{Name: ProgramNameVerify, Graph: "verify.pt2"},
				{Name: ProgramNameDraft, Graph: "decode.pt2", Artifact: draftArtDir},
			},
			wantSubstr: "verify.pt2",
		},
		{
			name:        "depth exceeds step_tokens",
			verifyGraph: art.verifyGraph,
			spec: &planpb.SpeculationPlan{
				Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
				Depth:         4,
				VerifyProgram: ProgramNameVerify,
				DraftProgram:  ProgramNameDraft,
			},
			programs: []*planpb.Program{
				{Name: ProgramNameVerify, Graph: "verify.pt2"},
				{Name: ProgramNameDraft, Graph: "decode.pt2", Artifact: draftArtDir},
			},
			wantSubstr: "step_tokens",
		},
	}
	for _, tc := range refusalCases {
		t.Run("refuse_"+tc.name, func(t *testing.T) {
			badPlan := &planpb.PlanFile{
				ArtifactMd5: art.md5,
				Speculation: tc.spec,
				Programs:    tc.programs,
				KvPagePool:  tc.kvPool,
			}
			_, err := execClient.LoadModel(ctx, &pb.LoadModelRequest{
				ManifestJson: art.manifestJSON,
				BindingJson:  art.bindingJSON,
				PrefillGraph: art.prefillGraph,
				DecodeGraph:  art.decodeGraph,
				VerifyGraph:  tc.verifyGraph,
				PlanFile:     badPlan,
			})
			if status.Code(err) != codes.InvalidArgument {
				t.Fatalf("LoadModel(%s) code = %v, want InvalidArgument (err=%v)", tc.name, status.Code(err), err)
			}
			if !strings.Contains(err.Error(), tc.wantSubstr) {
				t.Fatalf("LoadModel(%s) error %q does not contain %q", tc.name, err.Error(), tc.wantSubstr)
			}
			gl, err := execClient.GetLoad(ctx, &pb.GetLoadRequest{})
			if err != nil {
				t.Fatalf("GetLoad after refusal: %v", err)
			}
			if gl.GetState() != pb.LoadState_LOAD_STATE_READY || gl.GetPlanHash() != undraftedPlan.GetPlanHash() {
				t.Fatalf("refused LoadModel(%s) disturbed resident engine: state=%v plan_hash=%q", tc.name, gl.GetState(), gl.GetPlanHash())
			}
		})
	}

	// Step 4: Emit separate draft-model PlanFile through PlanArtifact and verify
	// exact token identity, tokens_a_stream_a_step > 1, median draft/verify
	// timings, and KV rollback safety.
	machineKind := "cpu:unknown"
	if device == "cuda" {
		machineKind = "gpu:nvidia l4"
	}
	specPlan, err := PlanArtifact(ctx, EmitOptions{
		ManifestBytes: []byte(art.manifestJSON),
		BindingBytes:  []byte(art.bindingJSON),
		DecodeGraph:   art.decodeGraph,
		TreeCommit:    "test-commit",
		MachineKind:   machineKind,
		Speculation: &SpeculationOptions{
			DraftArtifact: draftArtDir,
		},
	})
	if err != nil {
		t.Fatalf("PlanArtifact(spec): %v", err)
	}
	if specPlan.GetSpeculation().GetDepth() != 3 ||
		specPlan.GetSpeculation().GetVerifyProgram() != ProgramNameVerify ||
		specPlan.GetSpeculation().GetDraftProgram() != ProgramNameDraft ||
		ProgramByName(specPlan, ProgramNameDraft).GetArtifact() != draftArtDir {
		t.Fatalf("planned speculation = %+v (draft=%+v), want depth=3 verify=%q draft=%q artifact=%q",
			specPlan.GetSpeculation(), ProgramByName(specPlan, ProgramNameDraft), ProgramNameVerify, ProgramNameDraft, draftArtDir)
	}
	if kv := specPlan.GetKvPagePool(); kv == nil || kv.GetNumPages() != 64 || kv.GetPageSize() != 16 {
		t.Fatalf("planned kv_page_pool = %+v, want num_pages=64 page_size=16", kv)
	}
	if len(ProgramByName(specPlan, ProgramNameVerify).GetSegments()) != 0 {
		t.Fatalf("speculative plan without verify graph must omit verify segments, got %d", len(ProgramByName(specPlan, ProgramNameVerify).GetSegments()))
	}
	if specPlan.GetPlanHash() == undraftedPlan.GetPlanHash() {
		t.Fatalf("speculative plan_hash matched undrafted plan_hash: %s", specPlan.GetPlanHash())
	}
	if _, err := execClient.LoadModel(ctx, &pb.LoadModelRequest{
		ManifestJson: art.manifestJSON,
		BindingJson:  art.bindingJSON,
		PrefillGraph: art.prefillGraph,
		DecodeGraph:  art.decodeGraph,
		VerifyGraph:  art.verifyGraph,
		PlanFile:     specPlan,
	}); err != nil {
		t.Fatalf("LoadModel(spec): %v", err)
	}
	specLoadResp := waitExecutorReady(t, ctx, execClient)
	if specLoadResp.GetPlanHash() != specPlan.GetPlanHash() {
		t.Fatalf("spec GetLoad plan_hash = %q, want %q", specLoadResp.GetPlanHash(), specPlan.GetPlanHash())
	}

	specSessA, err := execClient.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		t.Fatalf("NewSession(spec A): %v", err)
	}
	if specSessA.GetPlanHash() != specPlan.GetPlanHash() {
		t.Fatalf("NewSession plan_hash = %q, want %q", specSessA.GetPlanHash(), specPlan.GetPlanHash())
	}
	specTokensA, specStepsA := executeGreedy(t, ctx, execClient, specSessA.GetSessionId(), promptA, maxNew)
	if !slices.Equal(specTokensA, baseTokensA) {
		t.Fatalf("prompt A token mismatch:\n  undrafted: %v\n  spec:      %v", baseTokensA, specTokensA)
	}

	specRec, err := ReadPlan(runRecordPath)
	if err != nil {
		t.Fatalf("ReadPlan(spec): %v", err)
	}
	if specRec.GetSpeculation().GetDraftProgram() != ProgramNameDraft ||
		ProgramByName(specRec, ProgramNameDraft).GetArtifact() != draftArtDir ||
		specRec.GetSpeculation().GetDepth() != 3 {
		t.Fatalf("run record speculation = %+v (draft=%+v), want depth=3 draft=%q artifact=%q",
			specRec.GetSpeculation(), ProgramByName(specRec, ProgramNameDraft), ProgramNameDraft, draftArtDir)
	}
	specMetrics, err := VerifySpeculativeRun(baseTokensA, specTokensA, specRec)
	if err != nil {
		t.Fatalf("VerifySpeculativeRun(spec): %v", err)
	}
	toksPerStep := specMetrics.TokensAStreamAStep
	acceptedPerStep := specMetrics.AcceptedDraftsAStep
	if toksPerStep <= 1.0 {
		t.Fatalf("tokens_a_stream_a_step = %.3f, want > 1.0 (spec_steps=%d, undrafted_steps=%d)", toksPerStep, specStepsA, baseStepsA)
	}
	if acceptedPerStep <= 0.0 {
		t.Fatalf("accepted_drafts_a_step = %.3f, want > 0.0", acceptedPerStep)
	}
	if specStepsA >= baseStepsA {
		t.Fatalf("spec decode_steps = %d, want < undrafted decode_steps = %d", specStepsA, baseStepsA)
	}
	if specRec.GetStats().GetMedianDraftMs() <= 0 || specRec.GetStats().GetMedianVerifyMs() <= 0 {
		t.Fatalf("expected positive median_draft_ms (%.3f) and median_verify_ms (%.3f)",
			specRec.GetStats().GetMedianDraftMs(), specRec.GetStats().GetMedianVerifyMs())
	}

	// Step 5: Closed-loop planner depth selection from the executor's measured
	// run record (Move D). Clone specRec with target-dominated step latencies
	// while keeping the executor's raw drafted_by_position / accepted_by_position
	// counts intact.
	rePlanRec := proto.CloneOf(specRec)
	rePlanRec.Stats.MedianDraftMs = proto.Float64(3.0)
	rePlanRec.Stats.MedianVerifyMs = proto.Float64(13.0)
	rePlanned, err := PlanArtifact(ctx, EmitOptions{
		ManifestBytes: []byte(art.manifestJSON),
		BindingBytes:  []byte(art.bindingJSON),
		DecodeGraph:   art.decodeGraph,
		TreeCommit:    "test-commit",
		MachineKind:   machineKind,
		Speculation: &SpeculationOptions{
			DraftArtifact: draftArtDir,
			RunRecord:     rePlanRec,
		},
	})
	if err != nil {
		t.Fatalf("PlanArtifact(closed-loop from run record): %v", err)
	}
	if rePlanned.GetSpeculation().GetDepth() <= 0 {
		t.Fatalf("closed-loop planner disabled speculation despite drafted=%v accepted=%v",
			specRec.GetStats().GetDraftedByPosition(), specRec.GetStats().GetAcceptedByPosition())
	}

	// Verify multi-turn prefix rewrite and independent session B produce identical tokens.
	specFollowA, _ := executeGreedy(t, ctx, execClient, specSessA.GetSessionId(), followPromptA, 8)
	if !slices.Equal(specFollowA, baseFollowA) {
		t.Fatalf("follow-up turn token mismatch:\n  undrafted: %v\n  spec:      %v", baseFollowA, specFollowA)
	}
	specSessB, err := execClient.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		t.Fatalf("NewSession(spec B): %v", err)
	}
	specTokensB, _ := executeGreedy(t, ctx, execClient, specSessB.GetSessionId(), promptB, 10)
	if !slices.Equal(specTokensB, baseTokensB) {
		t.Fatalf("session B token mismatch:\n  undrafted: %v\n  spec:      %v", baseTokensB, specTokensB)
	}

	t.Logf("%s", fmt.Sprintf(
		"device=%s exact_match=true generated=%d undrafted_steps=%d spec_steps=%d tokens_a_stream_a_step=%.3f accepted_drafts_a_step=%.3f chosen_depth=%d",
		device, len(specTokensA), baseStepsA, specStepsA, toksPerStep, acceptedPerStep, rePlanned.GetSpeculation().GetDepth(),
	))
}
