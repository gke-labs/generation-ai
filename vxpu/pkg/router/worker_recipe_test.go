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

package router

import (
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func testRecipeReq(w1, w2 uint64) *pb.DefineFunctionRequest {
	s64, s32, wm := testSlotMeta("bfloat16", 2, 64), testSlotMeta("bfloat16", 2, 32), testSlotMeta("bfloat16", 64, 32)
	return &pb.DefineFunctionRequest{
		Name: "recipe_block", NumInputs: 3, BoundInputHandles: []uint64{w1, w2}, OutputSlots: []uint32{7, 8},
		SlotMeta: []*pb.SlotMeta{s64, s64, testSlotMeta("bfloat16", 64), wm, wm, s64, s64, s32, s32},
		Ops: []*pb.FunctionOp{
			{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
			{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(5), {Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{Items: []*pb.OpArg{{Kind: &pb.OpArg_IntVal{IntVal: 64}}}}}}, slotArg(2), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}}}},
			{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(6), slotArg(3)}},
			{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(6), slotArg(4)}},
		},
	}
}

func ruleNames(summary []*pb.FunctionRewriteRuleInfo) []string {
	out := make([]string, len(summary))
	for i, info := range summary {
		out[i] = info.GetRule()
	}
	return out
}

func TestOptimizationRecipe_RecordStoreAndReplay(t *testing.T) {
	req := testRecipeReq(101, 102)
	wantRewritten, defaultSummary := rewriteDefineFunctionForDevice(req, "cuda:0")
	withPostSSA := append(slices.Clone(defaultSummary), &pb.FunctionRewriteRuleInfo{Rule: whileLoopLICMRuleName, AppliedCount: 1})
	recipe := RecordOptimizationRecipe(req, "cuda:0", withPostSSA)
	if recipe.Device != "cuda" || recipe.GraphFingerprint == "" || len(recipe.Steps) != 2 {
		t.Fatalf("recorded recipe = %+v, want cuda with 2 registered steps", recipe)
	}
	recipe.Steps = append(recipe.Steps, OptimizationStep{Rule: gqaAttentionRuleName, Enabled: false, Params: map[string]string{"note": "disabled"}})
	recipe.TokensPerSec, recipe.MicrosPerStep = 120.5, 8300

	store, padded, path := NewOptimizationRecipeStore(), recipe, filepath.Join(t.TempDir(), "recipes.json")
	padded.GraphFingerprint = "  " + recipe.GraphFingerprint + "  "
	if err := store.Put(padded); err != nil {
		t.Fatalf("Put: %v", err)
	}
	if err := store.SaveJSON(path); err != nil {
		t.Fatalf("SaveJSON: %v", err)
	}
	loaded := NewOptimizationRecipeStore()
	if err := loaded.LoadJSON(path); err != nil {
		t.Fatalf("LoadJSON: %v", err)
	}
	if got, ok := loaded.Get(" "+recipe.GraphFingerprint+" ", "CUDA:1"); !ok || !reflect.DeepEqual(got, recipe) {
		t.Fatalf("round-trip = (%v, %+v), want (true, %+v)", ok, got, recipe)
	}
	replayed, summary, err := ApplyOptimizationRecipe(testRecipeReq(201, 202), "cuda:1", padded)
	if err != nil || !slices.Equal(ruleNames(summary), []string{fusedAddRMSNormRuleName, horizontalMMRuleName}) {
		t.Fatalf("ApplyOptimizationRecipe err=%v summary=%v", err, ruleNames(summary))
	}
	wantOther := proto.CloneOf(wantRewritten)
	wantOther.BoundInputHandles = []uint64{201, 202}
	if !proto.Equal(replayed, wantOther) {
		t.Fatalf("replayed graph mismatch")
	}
}

func TestOptimizationRecipe_CustomOrderAndFailClosed(t *testing.T) {
	req := testRecipeReq(101, 102)
	fp, badReq := functionGraphSignature(req), proto.CloneOf(req)
	badReq.OutputSlots = []uint32{999}
	rec := func(fp, dev string, steps ...OptimizationStep) OptimizationRecipe {
		return OptimizationRecipe{GraphFingerprint: fp, Device: dev, Steps: steps}
	}

	got, summary, err := ApplyOptimizationRecipe(req, "cuda:0", rec(fp, "cuda",
		OptimizationStep{Rule: fusedAddRMSNormRuleName, Enabled: true}, OptimizationStep{Rule: horizontalMMRuleName, Enabled: false}))
	if err != nil || !slices.Equal(ruleNames(summary), []string{fusedAddRMSNormRuleName}) || !hasOp(got, fusedAddRMSNormWorkerOp) || hasOp(got, "aten.split_with_sizes.default") {
		t.Fatalf("disable rule got err=%v summary=%v", err, ruleNames(summary))
	}
	got, summary, err = ApplyOptimizationRecipe(req, "cuda:0", rec(fp, "cuda",
		OptimizationStep{Rule: horizontalMMRuleName, Enabled: true}, OptimizationStep{Rule: fusedAddRMSNormRuleName, Enabled: true}))
	if err != nil || !slices.Equal(ruleNames(summary), []string{horizontalMMRuleName, fusedAddRMSNormRuleName}) || !hasOp(got, fusedAddRMSNormWorkerOp) || !hasOp(got, "aten.split_with_sizes.default") {
		t.Fatalf("reordered got err=%v summary=%v", err, ruleNames(summary))
	}

	failCases := []struct {
		name, dev string
		req       *pb.DefineFunctionRequest
		recipe    OptimizationRecipe
	}{
		{"unknown enabled", "cuda:0", req, rec(fp, "cuda", OptimizationStep{Rule: "unknown_rule", Enabled: true})},
		{"unknown disabled", "cuda:0", req, rec(fp, "cuda", OptimizationStep{Rule: "unknown_rule", Enabled: false})},
		{"enabled params", "cuda:0", req, rec(fp, "cuda", OptimizationStep{Rule: fusedAddRMSNormRuleName, Enabled: true, Params: map[string]string{"k": "v"}})},
		{"device mismatch", "cuda:0", req, rec(fp, "tpu", OptimizationStep{Rule: horizontalMMRuleName, Enabled: true})},
		{"unsupported device", "cpu", req, rec(fp, "cpu", OptimizationStep{Rule: horizontalMMRuleName, Enabled: true})},
		{"fingerprint mismatch", "cuda:0", req, rec("0000000000000000", "cuda", OptimizationStep{Rule: fusedAddRMSNormRuleName, Enabled: true})},
		{"invalid input SSA", "cuda:0", badReq, rec("", "cuda", OptimizationStep{Rule: fusedAddRMSNormRuleName, Enabled: true})},
	}
	for _, tc := range failCases {
		if _, _, err := ApplyOptimizationRecipe(tc.req, tc.dev, tc.recipe); err == nil {
			t.Fatalf("%s: ApplyOptimizationRecipe succeeded, want error", tc.name)
		}
	}
	badJSON := filepath.Join(t.TempDir(), "bad.json")
	if err := os.WriteFile(badJSON, []byte(`[{"graph_fingerprint":"abc","device":"cuda","steps":[{"rule_name":"fused_add_rmsnorm","enabled":true}]}]`), 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	if err := NewOptimizationRecipeStore().LoadJSON(badJSON); err == nil {
		t.Fatalf("LoadJSON accepted unknown JSON field, want error")
	}
}
