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
	"archive/zip"
	"bytes"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	"google.golang.org/protobuf/proto"
)

func TestChooseSpeculationDepth_AcceptanceLevels(t *testing.T) {
	// Representative L4 separate-draft costs: 10 ms target decode, 2 ms per draft token, 1.5 ms per extra verify row.
	cost := SpeculationCost{
		BaseStepMs:       10.0,
		VerifyBaseMs:     10.0,
		VerifyPerTokenMs: 1.5,
		DraftPerTokenMs:  2.0,
	}

	t.Run("high acceptance picks higher k", func(t *testing.T) {
		acc := &SpeculationAcceptance{
			DraftedByPosition:  []int64{1000, 1000, 1000, 1000, 1000},
			AcceptedByPosition: []int64{900, 810, 729, 656, 590},
		}
		got := ChooseSpeculationDepth(5, acc, cost, false)
		if got.Depth != 4 {
			t.Fatalf("high acceptance depth = %d, want 4 (reason: %s)", got.Depth, got.Reason)
		}
		if math.Abs(got.Alpha-0.9) > 0.005 {
			t.Errorf("alpha = %.4f, want ~0.9", got.Alpha)
		}
		if got.PredictedMsPerToken >= got.BaselineMsPerToken {
			t.Errorf("predicted %.3f ms/tok should beat baseline %.3f ms/tok", got.PredictedMsPerToken, got.BaselineMsPerToken)
		}
	})

	t.Run("medium acceptance backs off to smaller k", func(t *testing.T) {
		alpha := 0.60
		acc := &SpeculationAcceptance{Alpha: &alpha}
		got := ChooseSpeculationDepth(5, acc, cost, false)
		if got.Depth != 1 {
			t.Fatalf("medium acceptance depth = %d, want 1 (reason: %s)", got.Depth, got.Reason)
		}
		if got.PredictedMsPerToken >= got.BaselineMsPerToken {
			t.Errorf("predicted %.3f ms/tok should beat baseline %.3f ms/tok", got.PredictedMsPerToken, got.BaselineMsPerToken)
		}
	})

	t.Run("low acceptance disables speculation", func(t *testing.T) {
		acc := &SpeculationAcceptance{
			DraftedByPosition:  []int64{100, 100, 100},
			AcceptedByPosition: []int64{20, 4, 1},
		}
		got := ChooseSpeculationDepth(5, acc, cost, true)
		if got.Depth != 0 {
			t.Fatalf("low acceptance depth = %d, want 0 (reason: %s)", got.Depth, got.Reason)
		}
		if got.PredictedMsPerToken != got.BaselineMsPerToken {
			t.Errorf("disabled predicted %.3f != baseline %.3f", got.PredictedMsPerToken, got.BaselineMsPerToken)
		}
	})

	t.Run("empirical cliff at position 1 stops at depth 1", func(t *testing.T) {
		acc := &SpeculationAcceptance{
			DraftedByPosition:  []int64{100, 100, 100},
			AcceptedByPosition: []int64{85, 0, 0},
		}
		got := ChooseSpeculationDepth(4, acc, cost, false)
		if got.Depth != 1 {
			t.Fatalf("cliff depth = %d, want 1 (reason: %s)", got.Depth, got.Reason)
		}
	})

	t.Run("extrapolates beyond measured depth when maxDepth is larger", func(t *testing.T) {
		cheapCost := SpeculationCost{
			BaseStepMs:       10.0,
			VerifyBaseMs:     10.0,
			VerifyPerTokenMs: 0.5,
			DraftPerTokenMs:  0.5,
		}
		acc := &SpeculationAcceptance{
			DraftedByPosition:  []int64{200, 200},
			AcceptedByPosition: []int64{190, 181},
		}
		got := ChooseSpeculationDepth(5, acc, cheapCost, false)
		if got.Depth < 4 {
			t.Fatalf("extrapolated depth = %d, want >= 4 (reason: %s)", got.Depth, got.Reason)
		}
	})

	t.Run("legacy accepted_drafts_a_step fallback recovers alpha", func(t *testing.T) {
		rec := &planpb.PlanFile{
			Speculation: &planpb.SpeculationPlan{
				Policy: planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
				Depth:  3,
			},
			Stats: &planpb.PlanExecutionStats{
				AcceptedDraftsAStep: proto.Float64(1.952),
			},
		}
		acc, ok := SpeculationAcceptanceFromRunRecord(rec)
		if !ok {
			t.Fatal("expected acceptance stats from legacy run record")
		}
		got := ChooseSpeculationDepth(5, &acc, cost, false)
		if math.Abs(got.Alpha-0.8) > 0.005 {
			t.Errorf("recovered alpha = %.4f, want ~0.8", got.Alpha)
		}
		if got.Depth < 2 {
			t.Errorf("depth = %d, want >= 2 (reason: %s)", got.Depth, got.Reason)
		}
	})
}

func TestChooseSpeculationDepth_MissingStats(t *testing.T) {
	cost := SpeculationCost{BaseStepMs: 10.0, DraftPerTokenMs: 2.0}

	t.Run("unrequested returns disabled", func(t *testing.T) {
		got := ChooseSpeculationDepth(5, nil, cost, false)
		if got.Depth != 0 {
			t.Fatalf("unrequested missing-stats depth = %d, want 0", got.Depth)
		}
	})

	t.Run("requested returns safe default clamped to maxDepth", func(t *testing.T) {
		got5 := ChooseSpeculationDepth(5, nil, cost, true)
		if got5.Depth != defaultRequestedSpeculationDepth {
			t.Fatalf("requested missing-stats (max=5) depth = %d, want %d", got5.Depth, defaultRequestedSpeculationDepth)
		}
		got2 := ChooseSpeculationDepth(2, nil, cost, true)
		if got2.Depth != 2 {
			t.Fatalf("requested missing-stats (max=2) depth = %d, want 2", got2.Depth)
		}
	})

	t.Run("zero maxDepth always disabled", func(t *testing.T) {
		alpha := 0.95
		got := ChooseSpeculationDepth(0, &SpeculationAcceptance{Alpha: &alpha}, cost, true)
		if got.Depth != 0 {
			t.Fatalf("maxDepth=0 returned depth = %d, want 0", got.Depth)
		}
	})
}

func TestSpeculationBoundsAndValidation(t *testing.T) {
	targetManifest := []byte(`{"config":{"model_type":"qwen3_moe","vocab_size":256},"tensors":{}}`)
	targetBinding := []byte(`{"model_type":"qwen3_moe","step_tokens":4,"max_cache_len":64}`)

	bounds, err := ReadSpeculationBounds(targetManifest, targetBinding)
	if err != nil {
		t.Fatalf("ReadSpeculationBounds: %v", err)
	}
	if got := bounds.MaxDepth(true); got != 3 {
		t.Errorf("separateDraft MaxDepth = %d, want 3", got)
	}
	if got := bounds.MaxDepth(false); got != 0 {
		t.Errorf("embedded MaxDepth (no draft block) = %d, want 0", got)
	}

	embeddedBinding := []byte(`{"model_type":"deepseek_v41","step_tokens":5,"draft":{"block":3},"max_cache_len":64}`)
	embeddedBounds, err := ReadSpeculationBounds(targetManifest, embeddedBinding)
	if err != nil {
		t.Fatalf("ReadSpeculationBounds(embedded): %v", err)
	}
	if got := embeddedBounds.MaxDepth(false); got != 3 {
		t.Errorf("embedded MaxDepth = %d, want 3", got)
	}

	okDraftManifest := []byte(`{"config":{"model_type":"qwen3","vocab_size":256},"tensors":{}}`)
	okDraftBinding := []byte(`{"model_type":"qwen3","max_cache_len":64}`)
	if err := ValidateSeparateDraftArtifact(bounds, okDraftManifest, okDraftBinding); err != nil {
		t.Fatalf("ValidateSeparateDraftArtifact(valid): %v", err)
	}

	badVocabManifest := []byte(`{"config":{"model_type":"qwen3","vocab_size":128},"tensors":{}}`)
	if err := ValidateSeparateDraftArtifact(bounds, badVocabManifest, okDraftBinding); err == nil || !strings.Contains(err.Error(), "vocab_size") {
		t.Fatalf("ValidateSeparateDraftArtifact(bad vocab) = %v, want vocab_size error", err)
	}

	shortCacheBinding := []byte(`{"model_type":"qwen3","max_cache_len":2}`)
	if err := ValidateSeparateDraftArtifact(bounds, okDraftManifest, shortCacheBinding); err == nil || !strings.Contains(err.Error(), "max_cache_len") {
		t.Fatalf("ValidateSeparateDraftArtifact(short cache) = %v, want max_cache_len error", err)
	}

	missingVocabManifest := []byte(`{"config":{"model_type":"qwen3"},"tensors":{}}`)
	if err := ValidateSeparateDraftArtifact(bounds, missingVocabManifest, okDraftBinding); err == nil || !strings.Contains(err.Error(), "vocab_size") {
		t.Fatalf("ValidateSeparateDraftArtifact(missing draft vocab) = %v, want vocab_size error", err)
	}
	missingTargetVocabBounds, err := ReadSpeculationBounds(missingVocabManifest, targetBinding)
	if err != nil {
		t.Fatalf("ReadSpeculationBounds(missing target vocab): %v", err)
	}
	if err := ValidateSeparateDraftArtifact(missingTargetVocabBounds, okDraftManifest, okDraftBinding); err == nil || !strings.Contains(err.Error(), "vocab_size") {
		t.Fatalf("ValidateSeparateDraftArtifact(missing target vocab) = %v, want vocab_size error", err)
	}
	missingCacheBinding := []byte(`{"model_type":"qwen3"}`)
	if err := ValidateSeparateDraftArtifact(bounds, okDraftManifest, missingCacheBinding); err == nil || !strings.Contains(err.Error(), "max_cache_len") {
		t.Fatalf("ValidateSeparateDraftArtifact(missing cache len) = %v, want max_cache_len error", err)
	}

	nestedTargetManifest := []byte(`{"config":{"text_config":{"model_type":"qwen3_moe","vocab_size":512}},"tensors":{}}`)
	nestedBounds, err := ReadSpeculationBounds(nestedTargetManifest, targetBinding)
	if err != nil {
		t.Fatalf("ReadSpeculationBounds(nested): %v", err)
	}
	if nestedBounds.VocabSize != 512 {
		t.Fatalf("nested VocabSize = %d, want 512", nestedBounds.VocabSize)
	}
	nestedDraftOK := []byte(`{"config":{"text_config":{"vocab_size":512}},"tensors":{}}`)
	if err := ValidateSeparateDraftArtifact(nestedBounds, nestedDraftOK, okDraftBinding); err != nil {
		t.Fatalf("ValidateSeparateDraftArtifact(nested matching): %v", err)
	}
	nestedDraftMismatch := []byte(`{"config":{"text_config":{"vocab_size":256}},"tensors":{}}`)
	if err := ValidateSeparateDraftArtifact(nestedBounds, nestedDraftMismatch, okDraftBinding); err == nil || !strings.Contains(err.Error(), "vocab_size") {
		t.Fatalf("ValidateSeparateDraftArtifact(nested mismatch) = %v, want vocab_size error", err)
	}

	if got := embeddedBounds.MaxDepth(true); got != 0 {
		t.Errorf("deepseek_v41 separateDraft MaxDepth = %d, want 0", got)
	}
	if err := ValidateSeparateDraftArtifact(embeddedBounds, okDraftManifest, okDraftBinding); err == nil || !strings.Contains(err.Error(), "deepseek_v41") {
		t.Fatalf("ValidateSeparateDraftArtifact(deepseek_v41) = %v, want deepseek_v41 error", err)
	}
}

func TestEstimateSpeculationCost(t *testing.T) {
	targetManifest := []byte(`{
		"config":{"model_type":"qwen3_moe","vocab_size":256,"num_experts":8,"num_experts_per_tok":2},
		"tensors":{
			"dense.weight":{"dtype":"BF16","shape":[1000,1000],"length":2000000},
			"e0.weight":{"dtype":"BF16","shape":[1000,1000],"length":8000000}
		}
	}`)
	targetBinding := []byte(`{
		"bound":{"dense.weight":{"shape":[1000,1000]}},
		"stacked":{"experts.gate":{"parts":[["e0.weight"]]}}
	}`)
	draftManifest := []byte(`{
		"config":{"model_type":"qwen3","vocab_size":256},
		"tensors":{"draft.weight":{"dtype":"BF16","shape":[200,1000],"length":400000}}
	}`)
	draftBinding := []byte(`{"bound":{"draft.weight":{"shape":[200,1000]}}}`)

	est := EstimateSpeculationCost(targetManifest, targetBinding, draftManifest, draftBinding, true, nil)
	if math.Abs(est.DraftPerTokenMs-0.10) > 1e-6 {
		t.Errorf("estimated DraftPerTokenMs = %.4f, want 0.10", est.DraftPerTokenMs)
	}
	if est.VerifyPerTokenMs <= 0.05 {
		t.Errorf("expected MoE VerifyPerTokenMs > 0.05, got %.4f", est.VerifyPerTokenMs)
	}

	prefixedTargetManifest := []byte(`{
		"config":{"text_config":{"vocab_size":256,"num_local_experts":8,"num_experts_per_tok":2}},
		"tensors":{
			"model.layers.0.q_proj.weight":{"dtype":"BF16","shape":[1000,1000],"length":2000000},
			"model.layers.0.experts.0.w.weight":{"dtype":"BF16","shape":[1000,1000],"length":8000000}
		}
	}`)
	prefixedTargetBinding := []byte(`{
		"bound":{"wrapped.model.layers.0.q_proj.weight":{"shape":[1000,1000]}},
		"stacked":{"experts.gate":{"parts":[["model.layers.0.experts.0.w.weight"]]}}
	}`)
	denseBytes, activeExpertBytes := artifactActiveWeightBytes(prefixedTargetManifest, prefixedTargetBinding)
	if denseBytes != 2000000 || activeExpertBytes != 2000000 {
		t.Errorf("prefixed/text_config active bytes = (dense=%d, expert=%d), want (2000000, 2000000)", denseBytes, activeExpertBytes)
	}
	prefixedEst := EstimateSpeculationCost(prefixedTargetManifest, prefixedTargetBinding, draftManifest, draftBinding, true, nil)
	if math.Abs(prefixedEst.DraftPerTokenMs-0.10) > 1e-6 {
		t.Errorf("prefixed DraftPerTokenMs = %.4f, want 0.10", prefixedEst.DraftPerTokenMs)
	}
	if math.Abs(prefixedEst.VerifyPerTokenMs-est.VerifyPerTokenMs) > 1e-6 {
		t.Errorf("prefixed VerifyPerTokenMs = %.4f, want %.4f", prefixedEst.VerifyPerTokenMs, est.VerifyPerTokenMs)
	}

	rec := &planpb.PlanFile{
		Speculation: &planpb.SpeculationPlan{
			Policy: planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
			Depth:  3,
		},
		Stats: &planpb.PlanExecutionStats{
			MedianDraftMs:  proto.Float64(6.0),
			MedianVerifyMs: proto.Float64(13.75),
		},
	}
	measured := EstimateSpeculationCost(targetManifest, targetBinding, draftManifest, draftBinding, true, rec)
	if math.Abs(measured.DraftPerTokenMs-2.0) > 1e-6 {
		t.Errorf("measured DraftPerTokenMs = %.4f, want 2.0", measured.DraftPerTokenMs)
	}
	if measured.BaseStepMs <= 0 || measured.VerifyBaseMs != measured.BaseStepMs {
		t.Errorf("unexpected measured BaseStepMs=%.4f VerifyBaseMs=%.4f", measured.BaseStepMs, measured.VerifyBaseMs)
	}
	reconstructedVerify := measured.VerifyBaseMs + 3*measured.VerifyPerTokenMs
	if math.Abs(reconstructedVerify-13.75) > 1e-6 {
		t.Errorf("reconstructed verify ms = %.4f, want 13.75", reconstructedVerify)
	}
}

func TestPlanArtifact_Speculation(t *testing.T) {
	td := t.TempDir()
	draftDir := filepath.Join(td, "draft")
	if err := os.MkdirAll(draftDir, 0o755); err != nil {
		t.Fatalf("mkdir draft: %v", err)
	}
	draftManifest := []byte(`{"config":{"model_type":"qwen3","vocab_size":256},"tensors":{"w":{"dtype":"BF16","shape":[16,16],"length":512}}}`)
	draftBinding := []byte(`{"model_type":"qwen3","max_cache_len":64,"bound":{"w":{"shape":[16,16]}}}`)
	if err := os.WriteFile(filepath.Join(draftDir, "manifest.json"), draftManifest, 0o644); err != nil {
		t.Fatalf("write draft manifest: %v", err)
	}
	if err := os.WriteFile(filepath.Join(draftDir, "binding.json"), draftBinding, 0o644); err != nil {
		t.Fatalf("write draft binding: %v", err)
	}

	targetManifest := []byte(`{"config":{"model_type":"qwen3_moe","vocab_size":256},"tensors":{"w":{"dtype":"BF16","shape":[256,256],"length":131072}}}`)
	targetBinding := []byte(`{"model_type":"qwen3_moe","step_tokens":5,"max_cache_len":64,"bound":{"w":{"shape":[256,256]}}}`)

	baseOpts := func(spec *SpeculationOptions) EmitOptions {
		return EmitOptions{
			ManifestBytes: targetManifest,
			BindingBytes:  targetBinding,
			TreeCommit:    "abc123",
			MachineKind:   "gpu:nvidia l4",
			Speculation:   spec,
		}
	}

	t.Run("missing stats with draft artifact uses safe default", func(t *testing.T) {
		p, err := PlanArtifact(t.Context(), baseOpts(&SpeculationOptions{
			DraftArtifact: draftDir,
		}))
		if err != nil {
			t.Fatalf("PlanArtifact: %v", err)
		}
		if p.GetSpeculation().GetPolicy() != planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED {
			t.Fatalf("policy = %v, want FIXED", p.GetSpeculation().GetPolicy())
		}
		if p.GetSpeculation().GetDepth() != defaultRequestedSpeculationDepth {
			t.Fatalf("depth = %d, want %d", p.GetSpeculation().GetDepth(), defaultRequestedSpeculationDepth)
		}
		if p.GetSpeculation().GetVerifyProgram() != ProgramNameVerify {
			t.Fatalf("verify_program = %q, want %q", p.GetSpeculation().GetVerifyProgram(), ProgramNameVerify)
		}
		if p.GetSpeculation().GetDraftProgram() != ProgramNameDraft {
			t.Fatalf("draft_program = %q, want %q", p.GetSpeculation().GetDraftProgram(), ProgramNameDraft)
		}
		draftProg := ProgramByName(p, ProgramNameDraft)
		if draftProg == nil || draftProg.GetArtifact() != draftDir {
			t.Fatalf("draft program = %+v, want artifact %q", draftProg, draftDir)
		}
		verifyProg := ProgramByName(p, ProgramNameVerify)
		if verifyProg == nil {
			t.Fatal("missing verify program")
		}
		if len(verifyProg.Segments) != 0 {
			t.Fatalf("speculative plan without verify graph should omit segments, got %d", len(verifyProg.Segments))
		}
	})

	t.Run("high acceptance run record picks max depth", func(t *testing.T) {
		rec := &planpb.PlanFile{
			Speculation: &planpb.SpeculationPlan{
				Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
				Depth:         4,
				VerifyProgram: ProgramNameVerify,
				DraftProgram:  ProgramNameDraft,
			},
			Programs: []*planpb.Program{
				{Name: ProgramNameVerify, Graph: "verify.pt2"},
				{Name: ProgramNameDraft, Graph: "decode.pt2", Artifact: draftDir},
			},
			Stats: &planpb.PlanExecutionStats{
				DraftedByPosition:  []int64{100, 100, 100, 100},
				AcceptedByPosition: []int64{95, 90, 86, 82},
				MedianDraftMs:      proto.Float64(0.8),
				MedianVerifyMs:     proto.Float64(10.0),
			},
		}
		p, err := PlanArtifact(t.Context(), baseOpts(&SpeculationOptions{
			DraftArtifact: draftDir,
			RunRecord:     rec,
		}))
		if err != nil {
			t.Fatalf("PlanArtifact(high acceptance): %v", err)
		}
		if p.GetSpeculation().GetDepth() != 4 {
			t.Fatalf("depth = %d, want 4", p.GetSpeculation().GetDepth())
		}
	})

	t.Run("low acceptance run record disables speculation", func(t *testing.T) {
		rec := &planpb.PlanFile{
			Speculation: &planpb.SpeculationPlan{
				Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
				Depth:         3,
				VerifyProgram: ProgramNameVerify,
				DraftProgram:  ProgramNameDraft,
			},
			Programs: []*planpb.Program{
				{Name: ProgramNameVerify, Graph: "verify.pt2"},
				{Name: ProgramNameDraft, Graph: "decode.pt2", Artifact: draftDir},
			},
			Stats: &planpb.PlanExecutionStats{
				DraftedByPosition:  []int64{100, 100, 100},
				AcceptedByPosition: []int64{5, 0, 0},
				MedianDraftMs:      proto.Float64(6.0),
				MedianVerifyMs:     proto.Float64(10.0),
			},
		}
		p, err := PlanArtifact(t.Context(), baseOpts(&SpeculationOptions{
			DraftArtifact: draftDir,
			RunRecord:     rec,
		}))
		if err != nil {
			t.Fatalf("PlanArtifact(low acceptance): %v", err)
		}
		if p.GetSpeculation() != nil {
			t.Fatalf("expected speculation disabled, got %+v", p.GetSpeculation())
		}
	})

	t.Run("fixed depth override validates bounds and disables at 0", func(t *testing.T) {
		d2 := int32(2)
		p2, err := PlanArtifact(t.Context(), baseOpts(&SpeculationOptions{
			DraftArtifact: draftDir,
			FixedDepth:    &d2,
		}))
		if err != nil {
			t.Fatalf("PlanArtifact(fixed=2): %v", err)
		}
		if p2.GetSpeculation().GetDepth() != 2 {
			t.Fatalf("depth = %d, want 2", p2.GetSpeculation().GetDepth())
		}

		d0 := int32(0)
		p0, err := PlanArtifact(t.Context(), baseOpts(&SpeculationOptions{
			DraftArtifact: draftDir,
			FixedDepth:    &d0,
		}))
		if err != nil {
			t.Fatalf("PlanArtifact(fixed=0): %v", err)
		}
		if p0.GetSpeculation() != nil {
			t.Fatalf("expected nil speculation for depth=0, got %+v", p0.GetSpeculation())
		}
		if p2.GetPlanHash() == p0.GetPlanHash() {
			t.Fatalf("expected distinct plan hashes for depth=2 and depth=0")
		}

		d5 := int32(5)
		if _, err := PlanArtifact(t.Context(), baseOpts(&SpeculationOptions{
			DraftArtifact: draftDir,
			FixedDepth:    &d5,
		})); err == nil || !strings.Contains(err.Error(), "exceeds artifact max depth") {
			t.Fatalf("PlanArtifact(fixed=5) = %v, want max depth error", err)
		}
	})

	t.Run("speed plan populates verify segments, draft plan, and distinct verify package keys", func(t *testing.T) {
		buildPT2 := func(modelJSON string) []byte {
			t.Helper()
			var buf bytes.Buffer
			zw := zip.NewWriter(&buf)
			for name, body := range map[string]string{
				"decode/archive_format":    "pt2",
				"decode/archive_version":   "0",
				"decode/models/model.json": modelJSON,
			} {
				w, err := zw.Create(name)
				if err != nil {
					t.Fatalf("create %s: %v", name, err)
				}
				if _, err := w.Write([]byte(body)); err != nil {
					t.Fatalf("write %s: %v", name, err)
				}
			}
			if err := zw.Close(); err != nil {
				t.Fatalf("close zip: %v", err)
			}
			return buf.Bytes()
		}

		verifyPT2 := buildPT2(`{
			"schema_version": {"major": 8, "minor": 20},
			"graph_module": {
				"signature": {
					"input_specs": [
						{"user_input": {"arg": {"as_tensor": {"name": "x_lin"}}}},
						{"user_input": {"arg": {"as_tensor": {"name": "sc_lin"}}}}
					],
					"output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "int4_0"}}}}]
				},
				"graph": {
					"tensor_values": {
						"x_lin": {"sizes": [{"as_int": 1}, {"as_int": 4}, {"as_int": 2048}]},
						"sc_lin": {"sizes": [{"as_int": 16}, {"as_int": 2048}]}
					},
					"nodes": [
						{
							"name": "int4_0",
							"target": "torch.ops.vxpu.int4_linear.default",
							"inputs": [
								{"name": "x", "arg": {"as_tensor": {"name": "x_lin"}}},
								{"name": "scales", "arg": {"as_tensor": {"name": "sc_lin"}}}
							],
							"outputs": [{"as_tensor": {"name": "int4_0"}}]
						}
					]
				}
			}
		}`)
		draftPT2 := buildPT2(`{
			"schema_version": {"major": 8, "minor": 20},
			"graph_module": {
				"signature": {
					"input_specs": [{"user_input": {"arg": {"as_tensor": {"name": "input_ids"}}}}],
					"output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "add_0"}}}}]
				},
				"graph": {
					"nodes": [
						{
							"name": "add_0",
							"target": "aten.add.Tensor",
							"inputs": [{"name": "self", "arg": {"as_tensor": {"name": "input_ids"}}}],
							"outputs": [{"as_tensor": {"name": "add_0"}}]
						}
					]
				}
			}
		}`)

		draftSpeedDir := t.TempDir()
		if err := os.WriteFile(filepath.Join(draftSpeedDir, "manifest.json"),
			[]byte(`{"source":{"repo":"Qwen/Qwen3-0.6B"},"config":{"model_type":"qwen3","vocab_size":256},"tensors":{"w":{"dtype":"BF16","shape":[16,16],"length":512}}}`), 0o644); err != nil {
			t.Fatalf("write draft manifest: %v", err)
		}
		if err := os.WriteFile(filepath.Join(draftSpeedDir, "binding.json"),
			[]byte(`{"model_type":"qwen3","max_cache_len":128}`), 0o644); err != nil {
			t.Fatalf("write draft binding: %v", err)
		}
		if err := os.WriteFile(filepath.Join(draftSpeedDir, "decode.pt2"), draftPT2, 0o644); err != nil {
			t.Fatalf("write draft decode.pt2: %v", err)
		}

		decodeOpts := baseOpts(nil)
		decodeOpts.Goal = planpb.PlanGoal_PLAN_GOAL_SPEED
		decodeOpts.DecodeGraph = verifyPT2
		decodePlan, err := PlanArtifact(t.Context(), decodeOpts)
		if err != nil {
			t.Fatalf("PlanArtifact(decode): %v", err)
		}

		specOpts := baseOpts(&SpeculationOptions{DraftArtifact: draftSpeedDir})
		specOpts.Goal = planpb.PlanGoal_PLAN_GOAL_SPEED
		specOpts.DecodeGraph = verifyPT2
		specOpts.VerifyGraph = verifyPT2
		specPlan, err := PlanArtifact(t.Context(), specOpts)
		if err != nil {
			t.Fatalf("PlanArtifact(spec): %v", err)
		}

		decodeProg := ProgramByName(decodePlan, ProgramNameDecode)
		if decodeProg == nil || len(decodeProg.Segments) != 1 {
			t.Fatalf("decode program segments = %+v, want 1 segment", decodeProg)
		}

		verifyProg := ProgramByName(specPlan, ProgramNameVerify)
		if verifyProg == nil || len(verifyProg.Segments) != 1 {
			t.Fatalf("verify program segments = %+v, want 1 segment", verifyProg)
		}
		if verifyProg.Segments[0].Run != planpb.SegmentRun_SEGMENT_RUN_CAPTURED {
			t.Errorf("spec segment run = %v, want SEGMENT_RUN_CAPTURED", verifyProg.Segments[0].Run)
		}
		if verifyProg.Segments[0].PackageKey == "" {
			t.Fatal("spec segment has empty PackageKey")
		}
		if verifyProg.Segments[0].PackageKey == decodeProg.Segments[0].PackageKey {
			t.Fatalf("verify PackageKey (%s) must differ from decode PackageKey", verifyProg.Segments[0].PackageKey)
		}
		var sawTriton bool
		for _, s := range verifyProg.Sites {
			if s.Id == "int4_0" && s.Body == "gpu_triton" {
				sawTriton = true
			}
		}
		if !sawTriton {
			t.Errorf("expected gpu_triton body on verify int4_0 site, got sites=%+v", verifyProg.Sites)
		}

		sp := specPlan.GetSpeculation()
		if sp.GetVerifyProgram() != ProgramNameVerify {
			t.Errorf("VerifyProgram = %q, want %q", sp.GetVerifyProgram(), ProgramNameVerify)
		}
		if sp.GetDraftProgram() != ProgramNameDraft {
			t.Errorf("DraftProgram = %q, want %q", sp.GetDraftProgram(), ProgramNameDraft)
		}
		dp := ProgramByName(specPlan, ProgramNameDraft)
		if dp == nil || len(dp.Segments) != 1 {
			t.Fatalf("draft program segments = %+v, want 1 segment", dp)
		}
		if dp.GetModel() != "Qwen/Qwen3-0.6B" {
			t.Errorf("draft program Model = %q, want %q", dp.GetModel(), "Qwen/Qwen3-0.6B")
		}
		if dp.GetArtifact() != draftSpeedDir {
			t.Errorf("draft program Artifact = %q, want %q", dp.GetArtifact(), draftSpeedDir)
		}
		if dp.Segments[0].Run != planpb.SegmentRun_SEGMENT_RUN_CAPTURED || dp.Segments[0].PackageKey == "" {
			t.Errorf("draft program segment = %+v, want SEGMENT_RUN_CAPTURED with PackageKey", dp.Segments[0])
		}

		// PlanHash must ignore TreeCommit and execution measurements across all programs.
		clone := proto.Clone(specPlan).(*planpb.PlanFile)
		clone.TreeCommit = "mutated-provenance"
		ProgramByName(clone, ProgramNameDraft).Segments[0].TotalMeasuredTimeUs = proto.Float64(42.0)
		h1, err := PlanHash(specPlan)
		if err != nil {
			t.Fatalf("PlanHash(specPlan): %v", err)
		}
		h2, err := PlanHash(clone)
		if err != nil {
			t.Fatalf("PlanHash(clone): %v", err)
		}
		if h1 != h2 {
			t.Errorf("PlanHash changed when only TreeCommit or measurements changed: %s vs %s", h1, h2)
		}

		// Without target graph bytes (for example client-side speculation
		// resolution), PlanArtifact must not emit draft segments or require a
		// software version even when draftDir/decode.pt2 exists.
		noGraphOpts := baseOpts(&SpeculationOptions{DraftArtifact: draftSpeedDir})
		noGraphOpts.TreeCommit = ""
		noGraphPlan, err := PlanArtifact(t.Context(), noGraphOpts)
		if err != nil {
			t.Fatalf("PlanArtifact(no graphs, empty tree commit): %v", err)
		}
		if len(ProgramByName(noGraphPlan, ProgramNameVerify).GetSegments()) != 0 {
			t.Errorf("no-graph verify segments = %d, want 0", len(ProgramByName(noGraphPlan, ProgramNameVerify).GetSegments()))
		}
		if len(ProgramByName(noGraphPlan, ProgramNameDraft).GetSegments()) != 0 {
			t.Errorf("no-graph draft segments = %d, want 0", len(ProgramByName(noGraphPlan, ProgramNameDraft).GetSegments()))
		}
	})
}
