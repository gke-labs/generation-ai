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

func TestOptimizationRecipe_ExportAndParseUntrustedJSON(t *testing.T) {
	emptyStore := NewOptimizationRecipeStore()
	emptyData, err := emptyStore.ExportJSON()
	if err != nil || string(emptyData) != "[]\n" {
		t.Fatalf("empty ExportJSON = (%q, %v), want (%q, nil)", string(emptyData), err, "[]\n")
	}
	if got, err := ParseUntrustedRecipesJSON(emptyData); err != nil || len(got) != 0 {
		t.Fatalf("ParseUntrustedRecipesJSON(empty) = (%+v, %v), want empty", got, err)
	}

	req := testRecipeReq(101, 102)
	fp := functionGraphSignature(req)
	store := NewOptimizationRecipeStore()
	orig := OptimizationRecipe{
		GraphFingerprint: fp,
		Device:           "cuda",
		Steps: []OptimizationStep{
			{Rule: fusedAddRMSNormRuleName, Enabled: true},
			{Rule: horizontalMMRuleName, Enabled: false, Params: map[string]string{"note": "disabled"}},
		},
		TokensPerSec:  120.5,
		MicrosPerStep: 8300,
	}
	if err := store.Put(orig); err != nil {
		t.Fatalf("Put: %v", err)
	}
	exported, err := store.ExportJSON()
	if err != nil {
		t.Fatalf("ExportJSON: %v", err)
	}
	imported, err := ParseUntrustedRecipesJSON(exported)
	if err != nil {
		t.Fatalf("ParseUntrustedRecipesJSON: %v", err)
	}
	want := orig
	want.TokensPerSec, want.MicrosPerStep = 0, 0
	if len(imported) != 1 || !reflect.DeepEqual(imported[0], want) {
		t.Fatalf("imported = %+v, want [%+v]", imported, want)
	}
	if stored, ok := store.Get(fp, "cuda"); !ok || !reflect.DeepEqual(stored, orig) {
		t.Fatalf("store mutated after export/import: got (%v, %+v)", ok, stored)
	}

	portable, err := ParseUntrustedRecipesJSON([]byte(`[{"graph_fingerprint":" ","device":" CUDA:1 ","steps":[{"rule":" fused_add_rmsnorm ","enabled":true}],"tokens_per_sec":99999,"micros_per_step":0.1}]`))
	if err != nil || len(portable) != 1 || portable[0].GraphFingerprint != "" || portable[0].Device != "cuda" ||
		portable[0].Steps[0].Rule != fusedAddRMSNormRuleName || portable[0].TokensPerSec != 0 || portable[0].MicrosPerStep != 0 {
		t.Fatalf("portable ParseUntrustedRecipesJSON = (%+v, %v)", portable, err)
	}

	for _, bad := range []string{
		`[{"graph_fingerprint":"abc","device":"cuda","steps":[],"extra":1}]`,
		`[] {}`,
		`{}`,
	} {
		if _, err := ParseUntrustedRecipesJSON([]byte(bad)); err == nil {
			t.Fatalf("ParseUntrustedRecipesJSON(%s) succeeded, want error", bad)
		}
	}
}

func TestDefineFunction_OptimizationRecipeStore(t *testing.T) {
	ctx := t.Context()
	srv, worker, client, sid := newTestPlanFeedbackRouter(t)
	store := NewOptimizationRecipeStore()
	srv.UseOptimizationRecipeStore(store)

	makeReq := func(w1, w2 uint64) *pb.DefineFunctionRequest {
		req := testRecipeReq(w1, w2)
		req.SessionId = sid
		return req
	}
	fp := functionGraphSignature(makeReq(101, 102))

	// Cache miss preserves default rewrites (both fused_add_rmsnorm and horizontal_mm).
	if _, err := client.DefineFunction(ctx, makeReq(101, 102)); err != nil {
		t.Fatalf("DefineFunction(miss): %v", err)
	}
	if got := worker.definedReqs[0]; !hasOp(got, fusedAddRMSNormWorkerOp) || !hasOp(got, "aten.split_with_sizes.default") {
		t.Fatalf("cache miss did not apply default rewrites: fused=%v horiz=%v", hasOp(got, fusedAddRMSNormWorkerOp), hasOp(got, "aten.split_with_sizes.default"))
	}

	// Matching recipe replays its selected rules instead of the default rule set.
	if err := store.Put(OptimizationRecipe{
		GraphFingerprint: fp, Device: "cuda",
		Steps: []OptimizationStep{
			{Rule: fusedAddRMSNormRuleName, Enabled: true},
			{Rule: horizontalMMRuleName, Enabled: false},
		},
	}); err != nil {
		t.Fatalf("Put(subset): %v", err)
	}
	defHit, err := client.DefineFunction(ctx, makeReq(201, 202))
	if err != nil {
		t.Fatalf("DefineFunction(recipe): %v", err)
	}
	if got := worker.definedReqs[1]; !hasOp(got, fusedAddRMSNormWorkerOp) || hasOp(got, "aten.split_with_sizes.default") {
		t.Fatalf("matching recipe not replayed: fused=%v horiz=%v", hasOp(got, fusedAddRMSNormWorkerOp), hasOp(got, "aten.split_with_sizes.default"))
	}
	if plan, ok := srv.functionPlans.Get(functionPlanKey{sessionID: sid, handle: defHit.GetHandle()}); !ok || !slices.Equal(ruleNames(plan.Rewrites), []string{fusedAddRMSNormRuleName}) {
		t.Fatalf("recorded recipe plan summary = (%v, %v), want [%s]", ok, ruleNames(plan.Rewrites), fusedAddRMSNormRuleName)
	}

	// Matching recipe with all steps disabled keeps baseline ops without falling back.
	if err := store.Put(OptimizationRecipe{
		GraphFingerprint: fp, Device: "cuda",
		Steps: []OptimizationStep{{Rule: fusedAddRMSNormRuleName, Enabled: false}},
	}); err != nil {
		t.Fatalf("Put(disabled): %v", err)
	}
	if _, err := client.DefineFunction(ctx, makeReq(301, 302)); err != nil {
		t.Fatalf("DefineFunction(disabled recipe): %v", err)
	}
	if got := worker.definedReqs[2]; hasOp(got, fusedAddRMSNormWorkerOp) || hasOp(got, "aten.split_with_sizes.default") {
		t.Fatalf("disabled recipe unexpectedly ran default rewrites: fused=%v horiz=%v", hasOp(got, fusedAddRMSNormWorkerOp), hasOp(got, "aten.split_with_sizes.default"))
	}

	// Invalid recipe fails closed back to default rewrites without failing DefineFunction.
	if err := store.Put(OptimizationRecipe{
		GraphFingerprint: fp, Device: "cuda",
		Steps: []OptimizationStep{{Rule: "unknown_rule", Enabled: true}},
	}); err != nil {
		t.Fatalf("Put(invalid): %v", err)
	}
	if _, err := client.DefineFunction(ctx, makeReq(401, 402)); err != nil {
		t.Fatalf("DefineFunction(invalid recipe): %v", err)
	}
	if got := worker.definedReqs[3]; !hasOp(got, fusedAddRMSNormWorkerOp) || !hasOp(got, "aten.split_with_sizes.default") {
		t.Fatalf("invalid recipe did not fall back to default rewrites: fused=%v horiz=%v", hasOp(got, fusedAddRMSNormWorkerOp), hasOp(got, "aten.split_with_sizes.default"))
	}
}

func TestTPSessionDefineFunction_OptimizationRecipeStore(t *testing.T) {
	ctx := t.Context()
	r0, r1 := newMockTPRank("r0-sess", 100), newMockTPRank("r1-sess", 200)
	group, err := NewTPSessionGroup("tp-recipe", []TPRankSession{
		{Client: r0, SessionID: r0.sid},
		{Client: r1, SessionID: r1.sid},
	}, "cuda:0", false)
	if err != nil {
		t.Fatalf("NewTPSessionGroup: %v", err)
	}
	srv := NewServer(nil, "", "", "nvidia-l4")
	if err := srv.RegisterTPSession(group); err != nil {
		t.Fatalf("RegisterTPSession: %v", err)
	}
	store := NewOptimizationRecipeStore()
	srv.UseOptimizationRecipeStore(store)

	putWeight := func(shape []int64) uint64 {
		resp, err := srv.PutTensor(ctx, &pb.PutTensorRequest{SessionId: group.SessionID(), Shape: shape, Dtype: "bfloat16"})
		if err != nil {
			t.Fatalf("PutTensor: %v", err)
		}
		return resp.GetTensor().GetHandle()
	}
	w1, w2 := putWeight([]int64{64, 32}), putWeight([]int64{64, 32})
	makeReq := func() *pb.DefineFunctionRequest {
		req := testRecipeReq(w1, w2)
		req.SessionId = group.SessionID()
		return req
	}
	fp := functionGraphSignature(makeReq())
	checkRanks := func(step string, handle uint64, wantFused, wantHoriz bool) {
		t.Helper()
		for i, rank := range []*mockTPRank{r0, r1} {
			got := rank.funcs[handle]
			if i == 1 {
				got = rank.funcs[group.functions[handle].rankHandles[1]]
			}
			if hasOp(got, fusedAddRMSNormWorkerOp) != wantFused || hasOp(got, "aten.split_with_sizes.default") != wantHoriz {
				t.Fatalf("%s rank %d: fused=%v horiz=%v, want (%v, %v)", step, i, hasOp(got, fusedAddRMSNormWorkerOp), hasOp(got, "aten.split_with_sizes.default"), wantFused, wantHoriz)
			}
		}
	}

	// Cache miss applies default rewrites on all ranks.
	missResp, err := srv.DefineFunction(ctx, makeReq())
	if err != nil {
		t.Fatalf("TP DefineFunction(miss): %v", err)
	}
	checkRanks("miss", missResp.GetHandle(), true, true)

	// Matching recipe replays selected rules on all ranks.
	if err := store.Put(OptimizationRecipe{
		GraphFingerprint: fp, Device: "cuda",
		Steps: []OptimizationStep{
			{Rule: fusedAddRMSNormRuleName, Enabled: true},
			{Rule: horizontalMMRuleName, Enabled: false},
		},
	}); err != nil {
		t.Fatalf("Put(subset): %v", err)
	}
	hitResp, err := srv.DefineFunction(ctx, makeReq())
	if err != nil {
		t.Fatalf("TP DefineFunction(recipe): %v", err)
	}
	checkRanks("recipe", hitResp.GetHandle(), true, false)

	// Invalid recipe fails closed back to default rewrites on all ranks.
	if err := store.Put(OptimizationRecipe{
		GraphFingerprint: fp, Device: "cuda",
		Steps: []OptimizationStep{{Rule: "unknown_rule", Enabled: true}},
	}); err != nil {
		t.Fatalf("Put(invalid): %v", err)
	}
	fbResp, err := srv.DefineFunction(ctx, makeReq())
	if err != nil {
		t.Fatalf("TP DefineFunction(invalid recipe): %v", err)
	}
	checkRanks("fallback", fbResp.GetHandle(), true, true)
}

func TestDefineFunction_OptimizationRecipePreservesNonSSAPasses(t *testing.T) {
	ctx := t.Context()

	// Single-GPU: matching recipe must still run paged KV and register the paged plan.
	srv, worker, client, sid := newTestPlanFeedbackRouter(t)
	srv.UsePagedKVPageSize(16)
	store := NewOptimizationRecipeStore()
	srv.UseOptimizationRecipeStore(store)

	req := parseATenGraph(t, `%q: bf16[2, 8, 1, 64]
%k: bf16[2, 2, 1, 64]
%v: bf16[2, 2, 1, 64]
%kc: bf16[2, 2, 64, 64]
%vc: bf16[2, 2, 64, 64]
%pos: i64[1]
%x: bf16[2, 64]
%y: bf16[2, 64]
%nw: bf16[64]
bound %w1: bf16[64, 32]
bound %w2: bf16[64, 32]
%kc1: bf16[2, 2, 64, 64] = aten.index_copy.default(%kc, 2, %pos, %k)
%vc1: bf16[2, 2, 64, 64] = aten.index_copy.default(%vc, 2, %pos, %v)
%a: bf16[2, 8, 1, 64] = vxpu.gqa_attention.default(%q, %kc1, %vc1, %pos, 0.125)
%h: bf16[2, 64] = aten.add.Tensor(%x, %y)
%n: bf16[2, 64] = aten.rms_norm.default(%h, [64], %nw, 1e-6)
%o1: bf16[2, 32] = aten.mm.default(%n, %w1)
%o2: bf16[2, 32] = aten.mm.default(%n, %w2)
return %a, %o1, %o2`)
	req.SessionId = sid
	if err := store.Put(OptimizationRecipe{
		GraphFingerprint: functionGraphSignature(req), Device: "cuda",
		Steps: []OptimizationStep{
			{Rule: fusedAddRMSNormRuleName, Enabled: true},
			{Rule: horizontalMMRuleName, Enabled: false},
		},
	}); err != nil {
		t.Fatalf("Put(paged recipe): %v", err)
	}
	defResp, err := client.DefineFunction(ctx, req)
	if err != nil {
		t.Fatalf("DefineFunction(paged recipe): %v", err)
	}
	got := worker.definedReqs[0]
	if !hasOp(got, fusedAddRMSNormWorkerOp) || hasOp(got, "aten.split_with_sizes.default") || !hasOp(got, pagedGQAAttentionWorkerOp) {
		t.Fatalf("single-GPU recipe+non-SSA mismatch: fused=%v horiz=%v paged=%v",
			hasOp(got, fusedAddRMSNormWorkerOp), hasOp(got, "aten.split_with_sizes.default"), hasOp(got, pagedGQAAttentionWorkerOp))
	}
	if pagedSess := srv.pagedKV.getSession(sid); pagedSess == nil || pagedSess.functions[defResp.GetHandle()] == nil {
		t.Fatalf("paged KV function plan was not registered on recipe hit")
	}
	if plan, ok := srv.functionPlans.Get(functionPlanKey{sessionID: sid, handle: defResp.GetHandle()}); !ok ||
		!slices.Equal(ruleNames(plan.Rewrites), []string{fusedAddRMSNormRuleName, pagedKVRuleName}) {
		t.Fatalf("recorded merged summary = (%v, %v), want [%s %s]", ok, ruleNames(plan.Rewrites), fusedAddRMSNormRuleName, pagedKVRuleName)
	}

	// TP: matching recipe must still run non-SSA TP all-reduce coalescing on every rank.
	r0, r1 := newMockTPRank("r0-nonssa", 100), newMockTPRank("r1-nonssa", 200)
	group, err := NewTPSessionGroup("tp-recipe-nonssa", []TPRankSession{
		{Client: r0, SessionID: r0.sid},
		{Client: r1, SessionID: r1.sid},
	}, "cuda:0", false)
	if err != nil {
		t.Fatalf("NewTPSessionGroup: %v", err)
	}
	tpSrv := NewServer(nil, "", "", "nvidia-l4")
	if err := tpSrv.RegisterTPSession(group); err != nil {
		t.Fatalf("RegisterTPSession: %v", err)
	}
	tpStore := NewOptimizationRecipeStore()
	tpSrv.UseOptimizationRecipeStore(tpStore)

	putW := func() uint64 {
		resp, err := tpSrv.PutTensor(ctx, &pb.PutTensorRequest{SessionId: group.SessionID(), Shape: []int64{64, 32}, Dtype: "bfloat16"})
		if err != nil {
			t.Fatalf("PutTensor: %v", err)
		}
		return resp.GetTensor().GetHandle()
	}
	tpReq := parseATenGraph(t, `%a: bf16[2, 64]
%b: bf16[2, 64]
%res: bf16[2, 64]
%nw: bf16[64]
bound %w1: bf16[64, 32]
bound %w2: bf16[64, 32]
%ar1: bf16[2, 64] = vxpu.tp_all_reduce_sum.default(%a)
%ar2: bf16[2, 64] = vxpu.tp_all_reduce_sum.default(%b)
%sum: bf16[2, 64] = aten.add.Tensor(%ar1, %ar2)
%h: bf16[2, 64] = aten.add.Tensor(%sum, %res)
%n: bf16[2, 64] = aten.rms_norm.default(%h, [64], %nw, 1e-6)
%o1: bf16[2, 32] = aten.mm.default(%n, %w1)
%o2: bf16[2, 32] = aten.mm.default(%n, %w2)
return %o1, %o2`)
	tpReq.SessionId = group.SessionID()
	tpReq.BoundInputHandles = []uint64{putW(), putW()}
	if err := tpStore.Put(OptimizationRecipe{
		GraphFingerprint: functionGraphSignature(tpReq), Device: "cuda",
		Steps: []OptimizationStep{
			{Rule: fusedAddRMSNormRuleName, Enabled: true},
			{Rule: horizontalMMRuleName, Enabled: false},
		},
	}); err != nil {
		t.Fatalf("Put(tp recipe): %v", err)
	}
	tpDef, err := tpSrv.DefineFunction(ctx, tpReq)
	if err != nil {
		t.Fatalf("TP DefineFunction(non-SSA recipe): %v", err)
	}
	for i, rank := range []*mockTPRank{r0, r1} {
		h := tpDef.GetHandle()
		if i == 1 {
			h = group.functions[h].rankHandles[1]
		}
		gotRank := rank.funcs[h]
		arCount := 0
		for _, op := range gotRank.GetOps() {
			if op.GetOp() == TPAllReduceSumOp {
				arCount++
			}
		}
		if !hasOp(gotRank, fusedAddRMSNormWorkerOp) || hasOp(gotRank, "aten.split_with_sizes.default") || arCount != 1 {
			t.Fatalf("TP rank %d recipe+non-SSA mismatch: fused=%v horiz=%v all_reduce_count=%d",
				i, hasOp(gotRank, fusedAddRMSNormWorkerOp), hasOp(gotRank, "aten.split_with_sizes.default"), arCount)
		}
	}
}
