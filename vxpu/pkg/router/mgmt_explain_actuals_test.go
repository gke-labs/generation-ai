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
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
)

func assertExplainTreeActualsInvariant(t *testing.T, tree *pb.ExplainTree, wantTotalActualMs float64) {
	t.Helper()
	if tree == nil || tree.GetRoot() == nil {
		t.Fatalf("expected non-nil ExplainTree with Root")
	}
	if !tree.GetHasActuals() {
		t.Fatalf("expected ExplainTree.HasActuals = true")
	}
	if math.Abs(tree.GetTotalActualMs()-wantTotalActualMs) > 1e-4 {
		t.Errorf("ExplainTree.TotalActualMs = %.6f, want %.6f", tree.GetTotalActualMs(), wantTotalActualMs)
	}
	if math.Abs(tree.GetRoot().GetActualMs()-wantTotalActualMs) > 1e-4 {
		t.Errorf("root ActualMs = %.6f, want %.6f", tree.GetRoot().GetActualMs(), wantTotalActualMs)
	}
	if math.Abs(tree.GetRoot().GetActualPercentOfStep()-100.0) > 1e-3 {
		t.Errorf("root ActualPercentOfStep = %.4f, want 100.0", tree.GetRoot().GetActualPercentOfStep())
	}

	var walk func(n *pb.ExplainNode)
	walk = func(n *pb.ExplainNode) {
		if n.ActualMs != nil && n.GetActualMs() < 0 {
			t.Errorf("node %q has negative ActualMs = %.6f", n.GetLabel(), n.GetActualMs())
		}
		if len(n.GetChildren()) > 0 && n.ActualMs != nil {
			var sumMs, sumPct float64
			anyChildActual := false
			for _, c := range n.GetChildren() {
				walk(c)
				if c.ActualMs != nil {
					anyChildActual = true
					sumMs += c.GetActualMs()
					sumPct += c.GetActualPercentOfStep()
				}
			}
			if anyChildActual {
				if math.Abs(n.GetActualMs()-sumMs) > 1e-3 {
					t.Errorf("node %q (%v) ActualMs = %.6f, sum(children with actuals) = %.6f", n.GetLabel(), n.GetKind(), n.GetActualMs(), sumMs)
				}
				if math.Abs(n.GetActualPercentOfStep()-sumPct) > 0.05 {
					t.Errorf("node %q ActualPercentOfStep = %.4f, sum(children) = %.4f", n.GetLabel(), n.GetActualPercentOfStep(), sumPct)
				}
			}
		} else {
			for _, c := range n.GetChildren() {
				walk(c)
			}
		}
		if n.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER_GROUP && n.ActualMs != nil {
			var memberSum float64
			for _, m := range n.GetMemberLayers() {
				walk(m)
				if m.ActualMs != nil {
					memberSum += m.GetActualMs()
				}
			}
			if math.Abs(n.GetActualMs()-memberSum) > 1e-3 {
				t.Errorf("group %q ActualMs = %.6f, sum(MemberLayers) = %.6f", n.GetLabel(), n.GetActualMs(), memberSum)
			}
			if n.GetRepeatCount() > 1 {
				wantPerLayer := n.GetActualMs() / float64(n.GetRepeatCount())
				if math.Abs(n.GetActualPerLayerMs()-wantPerLayer) > 1e-4 {
					t.Errorf("group %q ActualPerLayerMs = %.6f, want %.6f", n.GetLabel(), n.GetActualPerLayerMs(), wantPerLayer)
				}
			}
		}
	}
	walk(tree.GetRoot())
}

// buildSyntheticQwen3DecodeProfile builds a realistic multi-step CUPTI trace
// matching a 48-layer Qwen3-30B-A3B-GPTQ-Int4 CUDA-graph decode replay, including
// multi-kernel custom ops, unlowered BF16 ops, per-layer fused kernels, and outer overhead.
func buildSyntheticQwen3DecodeProfile(numLayers int, scaleFactors []float64) *pb.DecodeKernelProfile {
	steps := make([]*pb.DecodeStepTrace, 0, len(scaleFactors))
	for stepIdx, scale := range scaleFactors {
		var events []*pb.DecodeKernelEvent
		var order int32
		var startUs float64
		add := func(name string, durUs float64) {
			d := durUs * scale
			events = append(events, &pb.DecodeKernelEvent{
				Name:       name,
				Segment:    "submod_0",
				StartUs:    startUs,
				DurationUs: d,
				Order:      order,
			})
			startUs += d + 1.0
			order++
		}

		// Pre-layer embedding lookup.
		add("triton_poi_fused_embedding_0", 12.0)

		for range numLayers {
			add("fused_add_rmsnorm_kernel", 8.0)
			add("int4_gemv_m1_kernel", 22.0) // q_proj
			add("int4_gemv_m1_kernel", 14.0) // k_proj
			add("int4_gemv_m1_kernel", 14.0) // v_proj
			add("fused_qk_norm_rope_kernel", 10.0)
			// Split-KV GQA attention launches 2 consecutive kernels for 1 lowered call site.
			add("gqa_decode_split_kv_stage1_kernel", 18.0)
			add("gqa_decode_split_kv_reduce_kernel", 6.0)
			add("int4_gemv_m1_kernel", 20.0)        // o_proj
			add("fused_add_rmsnorm_kernel", 8.0)    // post-attn norm
			add("ampere_bf16_s16816gemm_64x64", 15) // unlowered mlp.gate
			add("triton_poi_fused_add_0", 5.0)      // extra fused Inductor kernel inside layer
			add("moe_topk_softmax_kernel", 9.0)
			add("int4_moe_swiglu_kernel", 140.0)
			// int4_moe launches 2 consecutive kernels (down_proj + reduce).
			add("int4_moe_down_proj_kernel", 95.0)
			add("int4_moe_reduce_kernel", 16.0)
		}

		// Post-layer norm, lm_head, and one unmatched trailing memcpy kernel.
		add("triton_red_fused_rmsnorm_final", 10.0)
		add("nvjet_tst_bf16_lm_head_gemv", 2400.0)
		add("Memcpy DtoD (Device -> Device)", 30.0)

		var sumUs float64
		for _, ev := range events {
			sumUs += ev.GetDurationUs()
		}
		steps = append(steps, &pb.DecodeStepTrace{
			StepIndex:   int32(stepIdx),
			WallMs:      sumUs/1000.0 + 1.8,
			CudaEventMs: sumUs/1000.0 + 1.2,
			KernelSumUs: sumUs,
			Events:      events,
		})
	}
	return &pb.DecodeKernelProfile{
		PlanHash:       "qwen3-opt-hash",
		Device:         "NVIDIA L4",
		Backend:        "torch.profiler.cupti",
		MeasuredStepMs: 23.5,
		Steps:          steps,
	}
}

func TestExplainActuals_Qwen3ExactAndUnattributedRollup(t *testing.T) {
	manifestJSON, bindingJSON, modelTree := buildQwen3Fixture(
		t,
		planpb.SegmentRun_SEGMENT_RUN_CAPTURED,
		"gpu_triton_m1",
		"gpu_triton_grouped",
		"gpu_triton_split_kv",
	)
	m, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	art, err := planner.ReadArtifact([]byte(manifestJSON), []byte(bindingJSON))
	if err != nil {
		t.Fatalf("planner.ReadArtifact: %v", err)
	}
	est, pPlan := planner.EstimateMachineWithPlan(art, m, nil, true)
	tree := buildExplainTree(explainTreeInput{
		Model:        "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
		Machine:      m.Name,
		Estimate:     est,
		TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
		Tree:         modelTree,
		ManifestJSON: manifestJSON,
		BindingJSON:  bindingJSON,
		CostModel:    pPlan.CostModel,
		HasCostModel: true,
	})

	// Three profiled steps with jitter (0.95x, 1.00x, 1.05x) -> median equals 1.00x.
	profile := buildSyntheticQwen3DecodeProfile(48, []float64{0.95, 1.0, 1.05})
	const measuredStepMs = 24.0
	applyExplainActuals(tree, profile, measuredStepMs)

	// Predicted rollup invariant must remain completely preserved.
	_, _, activeBytes := planner.ArtifactWeightSummary(art)
	assertExplainTreeRollupInvariant(t, tree, est.GetMsPerToken(), activeBytes)
	// Actual rollup invariant must hold at every parent node and collapsed layer group.
	assertExplainTreeActualsInvariant(t, tree, measuredStepMs)

	if tree.GetProfiledSteps() != 3 {
		t.Errorf("ProfiledSteps = %d, want 3", tree.GetProfiledSteps())
	}
	if tree.GetProfileDevice() != "NVIDIA L4" {
		t.Errorf("ProfileDevice = %q, want NVIDIA L4", tree.GetProfileDevice())
	}
	if tree.GetUnattributedMs() <= 0 {
		t.Errorf("expected positive UnattributedMs for fused kernels + launch/gap overhead, got %.6f", tree.GetUnattributedMs())
	}

	root := tree.GetRoot()
	var segNode, rootUnattr *pb.ExplainNode
	for _, c := range root.GetChildren() {
		if c.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_SEGMENT {
			segNode = c
		}
		if c.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED {
			rootUnattr = c
		}
	}
	if segNode == nil {
		t.Fatalf("expected segment node under root")
	}
	if rootUnattr == nil || rootUnattr.GetActualMs() <= 0 {
		t.Fatalf("expected explicit root unattributed/launch overhead row, got %+v", rootUnattr)
	}

	var layerGroup, finalStage, segUnattr *pb.ExplainNode
	for _, c := range segNode.GetChildren() {
		switch c.GetKind() {
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER_GROUP:
			layerGroup = c
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_STAGE:
			if strings.Contains(strings.ToLower(c.GetLabel()), "lm head") {
				finalStage = c
			}
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED:
			segUnattr = c
		}
	}
	if layerGroup == nil {
		t.Fatalf("expected collapsed LayerGroup under submod_0")
	}
	// Each layer has 400 us of traced GPU kernels (395 attributed + 5 fused unattributed) -> 0.400 ms/layer * 48 = 19.2 ms.
	wantLayerGroupMs := 48.0 * 0.400
	if math.Abs(layerGroup.GetActualMs()-wantLayerGroupMs) > 0.01 {
		t.Errorf("layerGroup ActualMs = %.4f, want %.4f", layerGroup.GetActualMs(), wantLayerGroupMs)
	}
	if math.Abs(layerGroup.GetActualPerLayerMs()-0.400) > 0.001 {
		t.Errorf("layerGroup ActualPerLayerMs = %.4f, want 0.400", layerGroup.GetActualPerLayerMs())
	}

	// Verify multi-kernel ops (gqa_attention = 2 kernels/layer, int4_moe = 2 kernels/layer) and unlowered gate matched cleanly.
	var foundGQA, foundMoE, foundGate, foundLayerUnattr bool
	for _, sub := range layerGroup.GetChildren() {
		if sub.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED {
			foundLayerUnattr = true
			if math.Abs(sub.GetActualPerLayerMs()-0.005) > 0.0005 {
				t.Errorf("per-layer unattributed ActualPerLayerMs = %.6f, want 0.005", sub.GetActualPerLayerMs())
			}
		}
		for _, op := range sub.GetChildren() {
			switch op.GetOp() {
			case "vxpu::gqa_attention":
				foundGQA = true
				if op.GetActualKernelCount() != 48*2 {
					t.Errorf("gqa_attention ActualKernelCount = %d, want %d", op.GetActualKernelCount(), 48*2)
				}
				if math.Abs(op.GetActualPerLayerMs()-0.024) > 0.0005 {
					t.Errorf("gqa_attention ActualPerLayerMs = %.6f, want 0.024", op.GetActualPerLayerMs())
				}
				if op.GetAttributionMethod() != pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_EXACT_KERNEL {
					t.Errorf("gqa_attention AttributionMethod = %v, want EXACT_KERNEL", op.GetAttributionMethod())
				}
			case "vxpu::int4_moe":
				foundMoE = true
				// buildQwen3Fixture models the MoE block as a single vxpu::int4_moe site,
				// so swiglu (140 us) + down_proj (95 us) + reduce (16 us) = 251 us, 3 kernels/layer.
				if op.GetActualKernelCount() != 48*3 {
					t.Errorf("int4_moe ActualKernelCount = %d, want %d", op.GetActualKernelCount(), 48*3)
				}
				if math.Abs(op.GetActualPerLayerMs()-0.251) > 0.001 {
					t.Errorf("int4_moe ActualPerLayerMs = %.6f, want 0.251", op.GetActualPerLayerMs())
				}
			}
			if strings.Contains(strings.ToLower(op.GetLabel()), "gate") && !strings.HasPrefix(op.GetOp(), "vxpu::") {
				foundGate = true
				if op.GetAttributionMethod() != pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_ORDER_MATCHED {
					t.Errorf("mlp.gate AttributionMethod = %v, want ORDER_MATCHED", op.GetAttributionMethod())
				}
				if math.Abs(op.GetActualPerLayerMs()-0.015) > 0.0005 {
					t.Errorf("mlp.gate ActualPerLayerMs = %.6f, want 0.015", op.GetActualPerLayerMs())
				}
			}
		}
	}
	if !foundGQA || !foundMoE || !foundGate || !foundLayerUnattr {
		t.Errorf("expected gqa=%v moe=%v gate=%v layerUnattr=%v to all be attributed", foundGQA, foundMoE, foundGate, foundLayerUnattr)
	}
	if finalStage == nil || math.Abs(finalStage.GetActualMs()-2.410) > 0.005 {
		t.Errorf("expected Final Norm / LM Head actual ~2.410 ms, got %+v", finalStage)
	}
	if segUnattr == nil || math.Abs(segUnattr.GetActualMs()-0.030) > 0.002 {
		t.Errorf("expected segment unattributed remainder ~0.030 ms for trailing Memcpy, got %+v", segUnattr)
	}
}

func TestExplainActuals_Gemma4MonolithicSegmentFallback(t *testing.T) {
	manifestJSON, bindingJSON, modelTree := buildGemma4Fixture(t)
	m, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	art, err := planner.ReadArtifact([]byte(manifestJSON), []byte(bindingJSON))
	if err != nil {
		t.Fatalf("planner.ReadArtifact: %v", err)
	}
	est, pPlan := planner.EstimateMachineWithPlan(art, m, nil, true)
	tree := buildExplainTree(explainTreeInput{
		Model:        "google/gemma-4-E4B-it",
		Machine:      m.Name,
		Estimate:     est,
		TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
		Tree:         modelTree,
		ManifestJSON: manifestJSON,
		BindingJSON:  bindingJSON,
		CostModel:    pPlan.CostModel,
		HasCostModel: true,
	})

	profile := &pb.DecodeKernelProfile{
		PlanHash:       "gemma4-opt-hash",
		Device:         "NVIDIA L4",
		Backend:        "torch.profiler.cupti",
		MeasuredStepMs: 19.5,
		Steps: []*pb.DecodeStepTrace{
			{
				StepIndex:   0,
				WallMs:      19.8,
				CudaEventMs: 18.9,
				KernelSumUs: 17_500.0,
				Events: []*pb.DecodeKernelEvent{
					{Name: "nvjet_bf16_gemv_qkv", Segment: "submod_0", StartUs: 0, DurationUs: 9_000.0, Order: 0},
					{Name: "triton_red_fused_rmsnorm_gelu", Segment: "submod_0", StartUs: 9_005, DurationUs: 5_500.0, Order: 1},
					{Name: "flash_fwd_splitkv_kernel", Segment: "submod_0", StartUs: 14_510, DurationUs: 3_000.0, Order: 2},
				},
			},
		},
	}

	applyExplainActuals(tree, profile, 19.5)

	_, _, activeBytes := planner.ArtifactWeightSummary(art)
	assertExplainTreeRollupInvariant(t, tree, est.GetMsPerToken(), activeBytes)
	assertExplainTreeActualsInvariant(t, tree, 19.5)

	var segNode *pb.ExplainNode
	for _, c := range tree.GetRoot().GetChildren() {
		if c.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_SEGMENT {
			segNode = c
		}
	}
	if segNode == nil {
		t.Fatalf("expected segment node under Gemma 4 root")
	}
	if segNode.GetAttributionMethod() != pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_SEGMENT_LEVEL {
		t.Errorf("Gemma 4 segment AttributionMethod = %v, want SEGMENT_LEVEL", segNode.GetAttributionMethod())
	}
	if math.Abs(segNode.GetActualMs()-17.5) > 1e-3 {
		t.Errorf("Gemma 4 segment ActualMs = %.4f, want 17.5", segNode.GetActualMs())
	}
	// Manifest-derived layers must remain unattributed (ActualMs == nil), not fabricated.
	var foundUnattributedChild bool
	for _, c := range segNode.GetChildren() {
		if c.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED {
			foundUnattributedChild = true
			if math.Abs(c.GetActualMs()-17.5) > 1e-3 {
				t.Errorf("Gemma 4 unattributed compiled child ActualMs = %.4f, want 17.5", c.GetActualMs())
			}
		} else if c.ActualMs != nil {
			t.Errorf("expected manifest-derived child %q to leave ActualMs unset in monolithic segment, got %.4f", c.GetLabel(), c.GetActualMs())
		}
	}
	if !foundUnattributedChild {
		t.Errorf("expected explicit Unattributed / Compiled Kernels child under monolithic segment")
	}
}

func TestExplainActuals_KernelSumExceedingMeasuredDoesNotEmitNegativeRemainder(t *testing.T) {
	manifestJSON, bindingJSON, modelTree := buildGemma4Fixture(t)
	m, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	art, err := planner.ReadArtifact([]byte(manifestJSON), []byte(bindingJSON))
	if err != nil {
		t.Fatalf("planner.ReadArtifact: %v", err)
	}
	est, pPlan := planner.EstimateMachineWithPlan(art, m, nil, true)
	tree := buildExplainTree(explainTreeInput{
		Model:        "google/gemma-4-E4B-it",
		Machine:      m.Name,
		Estimate:     est,
		TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
		Tree:         modelTree,
		ManifestJSON: manifestJSON,
		BindingJSON:  bindingJSON,
		CostModel:    pPlan.CostModel,
		HasCostModel: true,
	})

	// Kernel sum (22.0 ms) exceeds unprofiled measuredStepMs (20.0 ms).
	profile := &pb.DecodeKernelProfile{
		Device:  "NVIDIA L4",
		Backend: "torch.profiler.cupti",
		Steps: []*pb.DecodeStepTrace{
			{
				StepIndex:   0,
				KernelSumUs: 22_000.0,
				Events: []*pb.DecodeKernelEvent{
					{Name: "nvjet_bf16_gemv", Segment: "submod_0", StartUs: 0, DurationUs: 22_000.0, Order: 0},
				},
			},
		},
	}
	applyExplainActuals(tree, profile, 20.0)
	assertExplainTreeActualsInvariant(t, tree, 22.0)
}

func TestExplainActuals_HTMLJSONAndMergeSitePreservation(t *testing.T) {
	manifestJSON, bindingJSON, modelTree := buildQwen3Fixture(
		t,
		planpb.SegmentRun_SEGMENT_RUN_CAPTURED,
		"gpu_triton_m1",
		"gpu_triton_grouped",
		"gpu_triton_split_kv",
	)
	m, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	art, err := planner.ReadArtifact([]byte(manifestJSON), []byte(bindingJSON))
	if err != nil {
		t.Fatalf("planner.ReadArtifact: %v", err)
	}
	est, pPlan := planner.EstimateMachineWithPlan(art, m, nil, true)
	tree := buildExplainTree(explainTreeInput{
		Model:        "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
		Machine:      m.Name,
		Estimate:     est,
		TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
		Tree:         modelTree,
		ManifestJSON: manifestJSON,
		BindingJSON:  bindingJSON,
		CostModel:    pPlan.CostModel,
		HasCostModel: true,
	})
	// Use a high measured step time so hotspot highlighting triggers visibly.
	profile := buildSyntheticQwen3DecodeProfile(48, []float64{2.0, 2.0, 2.0})
	applyExplainActuals(tree, profile, 48.0)

	hwPlan := &pb.ModelHardwarePlan{
		Model:       "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
		Slug:        "qwen-qwen3-30b-a3b-gptq-int4",
		Machine:     m.Name,
		MachineKind: "gpu:nvidia l4",
		Source:      pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MEASURED,
		InstanceKey: "inst-qwen3",
		PlanHash:    "qwen3-opt-hash",
		Estimate:    est,
		Tree:        modelTree,
		ExplainTree: tree,
	}

	// Verify HTML rendering contains EXPLAIN ANALYZE, Predicted vs Actual, Ratio/Delta, hotspot class, and zero JS.
	htmlBytes, err := RenderModelHardwarePlanHTML(hwPlan, nil)
	if err != nil {
		t.Fatalf("RenderModelHardwarePlanHTML: %v", err)
	}
	html := string(htmlBytes)
	for _, want := range []string{
		"EXPLAIN ANALYZE",
		"NVIDIA L4",
		"torch.profiler.cupti",
	} {
		if !strings.Contains(html, want) {
			t.Errorf("rendered HTML missing %q", want)
		}
	}
	if strings.Contains(strings.ToLower(html), "<script") {
		t.Errorf("expected zero-JS EXPLAIN ANALYZE HTML, found <script> tag")
	}

	// Verify protojson round-trip preserves all actual-timing fields.
	rawJSON, err := protojson.Marshal(hwPlan)
	if err != nil {
		t.Fatalf("protojson.Marshal: %v", err)
	}
	var decoded pb.ModelHardwarePlan
	if err := protojson.Unmarshal(rawJSON, &decoded); err != nil {
		t.Fatalf("protojson.Unmarshal: %v", err)
	}
	assertExplainTreeActualsInvariant(t, decoded.GetExplainTree(), 48.0)

	// Verify MergeStaticSiteDirs prefers and preserves plans carrying live EXPLAIN ANALYZE actuals.
	tmp := t.TempDir()
	snapWithActuals := filepath.Join(tmp, "snap-actuals")
	snapModeledOnly := filepath.Join(tmp, "snap-modeled")
	mergedDir := filepath.Join(tmp, "merged")

	modeledPlan := proto.CloneOf(hwPlan)
	modeledPlan.ExplainTree = buildExplainTree(explainTreeInput{
		Model:        "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
		Machine:      m.Name,
		Estimate:     est,
		TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
		Tree:         modelTree,
		ManifestJSON: manifestJSON,
		BindingJSON:  bindingJSON,
		CostModel:    pPlan.CostModel,
		HasCostModel: true,
	})

	status := &pb.RouterStatus{
		Models: []*pb.FleetModel{{Model: hwPlan.GetModel(), Slug: hwPlan.GetSlug()}},
		Instances: []*pb.FleetInstance{{
			Key:          hwPlan.GetInstanceKey(),
			Model:        hwPlan.GetModel(),
			ModelSlug:    hwPlan.GetSlug(),
			Machine:      m.Name,
			HasEstimates: true,
			HasPlan:      true,
		}},
	}
	estimates := map[string]*pb.InstanceEstimates{
		hwPlan.GetInstanceKey(): {
			Key:            hwPlan.GetInstanceKey(),
			Model:          hwPlan.GetModel(),
			CurrentMachine: m.Name,
			Estimates:      []*pb.HardwareEstimate{est},
		},
	}
	if err := WriteStaticSite(snapModeledOnly, &StaticSiteSnapshot{
		Metadata:  &pb.StaticSnapshotMetadata{Source: "modeled"},
		Status:    status,
		Estimates: estimates,
		HardwarePlans: map[string]map[string]*pb.ModelHardwarePlan{
			hwPlan.GetModel(): {m.Name: modeledPlan},
		},
	}); err != nil {
		t.Fatalf("WriteStaticSite(modeled): %v", err)
	}
	if err := WriteStaticSite(snapWithActuals, &StaticSiteSnapshot{
		Metadata:  &pb.StaticSnapshotMetadata{Source: "actuals"},
		Status:    status,
		Estimates: estimates,
		HardwarePlans: map[string]map[string]*pb.ModelHardwarePlan{
			hwPlan.GetModel(): {m.Name: hwPlan},
		},
	}); err != nil {
		t.Fatalf("WriteStaticSite(actuals): %v", err)
	}
	if err := MergeStaticSiteDirs(mergedDir, snapModeledOnly, snapWithActuals); err != nil {
		t.Fatalf("MergeStaticSiteDirs: %v", err)
	}

	mergedPlanJSON, err := os.ReadFile(filepath.Join(mergedDir, "models", hwPlan.GetSlug(), "plans", m.Name, "plan.json"))
	if err != nil {
		t.Fatalf("reading merged plan.json: %v", err)
	}
	var mergedPlan pb.ModelHardwarePlan
	if err := protojson.Unmarshal(mergedPlanJSON, &mergedPlan); err != nil {
		t.Fatalf("unmarshaling merged plan.json: %v", err)
	}
	assertExplainTreeActualsInvariant(t, mergedPlan.GetExplainTree(), 48.0)

	mergedHTML, err := os.ReadFile(filepath.Join(mergedDir, "models", hwPlan.GetSlug(), "plans", m.Name, "index.html"))
	if err != nil {
		t.Fatalf("reading merged plan index.html: %v", err)
	}
	if !strings.Contains(string(mergedHTML), "EXPLAIN ANALYZE") {
		t.Errorf("expected merged static HTML to render EXPLAIN ANALYZE actuals")
	}
}

func TestRouterInstanceProfileCachingPreservesAcrossPlanSwitch(t *testing.T) {
	srv := &Server{
		instanceMetrics: make(map[string]instanceLiveMetrics),
	}
	// Simulate unprofiled timed run (64 tokens at 22.5 ms/tok).
	srv.recordInstanceMetrics("model-key", 64, 22.5)
	// Record post-warmup GPU kernel profile.
	srv.recordInstanceProfile("model-key", &pb.DecodeKernelProfile{
		PlanHash: "opt-hash",
		Device:   "NVIDIA L4",
		Backend:  "torch.profiler.cupti",
		Steps: []*pb.DecodeStepTrace{
			{StepIndex: 0, KernelSumUs: 20_000, Events: []*pb.DecodeKernelEvent{{Name: "int4_gemv_m1_kernel", DurationUs: 20_000}}},
		},
	})
	// Simulate SetDesired switching to speculative plan: latency counters reset,
	// but the captured single-token decode profile must remain available.
	srv.resetInstanceLatencyMetrics("model-key")

	prof, planHash, measuredMs, _ := srv.instanceDecodeProfile("model-key")
	if prof == nil {
		t.Fatalf("expected DecodeKernelProfile to survive resetInstanceLatencyMetrics")
	}
	if planHash != "opt-hash" {
		t.Errorf("planHash = %q, want opt-hash", planHash)
	}
	if math.Abs(measuredMs-22.5) > 1e-6 {
		t.Errorf("measuredMs = %.4f, want 22.5 (from unprofiled averageLatency)", measuredMs)
	}
	// Latency counters should have reset cleanly.
	srv.mu.RLock()
	m := srv.instanceMetrics["model-key"]
	srv.mu.RUnlock()
	if m.requests != 0 || m.weightedTokens != 0 {
		t.Errorf("expected latency counters reset to 0, got requests=%d weightedTokens=%d", m.requests, m.weightedTokens)
	}

	// Switching to a different non-speculative plan must clear the stale profile.
	srv.resetInstanceMetrics("model-key")
	if cleared, _, _, _ := srv.instanceDecodeProfile("model-key"); cleared != nil {
		t.Errorf("expected non-speculative plan switch to clear cached DecodeKernelProfile")
	}
}

func TestIsSpeculativeLoadRequest(t *testing.T) {
	if isSpeculativeLoadRequest(nil) {
		t.Errorf("nil LoadModelRequest should not be speculative")
	}
	if isSpeculativeLoadRequest(&pb.LoadModelRequest{PlanFile: &planpb.PlanFile{PlanHash: "plain"}}) {
		t.Errorf("plain LoadModelRequest should not be speculative")
	}
	if !isSpeculativeLoadRequest(&pb.LoadModelRequest{
		PlanFile: &planpb.PlanFile{
			Speculation: &planpb.SpeculationPlan{Depth: 3},
		},
	}) {
		t.Errorf("LoadModelRequest with PlanFile.Speculation should be speculative")
	}
	if !isSpeculativeLoadRequest(&pb.LoadModelRequest{VerifyGraph: []byte("pt2")}) {
		t.Errorf("LoadModelRequest with VerifyGraph should be speculative")
	}
}

func TestExplainActuals_ZeroKernelProfileIgnored(t *testing.T) {
	manifestJSON, bindingJSON, modelTree := buildGemma4Fixture(t)
	m, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	art, err := planner.ReadArtifact([]byte(manifestJSON), []byte(bindingJSON))
	if err != nil {
		t.Fatalf("planner.ReadArtifact: %v", err)
	}
	est, pPlan := planner.EstimateMachineWithPlan(art, m, nil, true)
	tree := buildExplainTree(explainTreeInput{
		Model:        "google/gemma-4-E4B-it",
		Machine:      m.Name,
		Estimate:     est,
		TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
		Tree:         modelTree,
		ManifestJSON: manifestJSON,
		BindingJSON:  bindingJSON,
		CostModel:    pPlan.CostModel,
		HasCostModel: true,
	})

	emptyProfile := &pb.DecodeKernelProfile{
		Device:  "cpu",
		Backend: "torch.profiler.cupti",
		Steps: []*pb.DecodeStepTrace{
			{StepIndex: 0, WallMs: 12.0, Events: nil},
		},
	}
	applyExplainActuals(tree, emptyProfile, 12.0)
	if tree.GetHasActuals() {
		t.Errorf("expected zero-kernel profile to leave ExplainTree.HasActuals = false")
	}

	srv := &Server{instanceMetrics: make(map[string]instanceLiveMetrics)}
	srv.recordInstanceProfile("cpu-key", emptyProfile)
	if prof, _, _, _ := srv.instanceDecodeProfile("cpu-key"); prof != nil {
		t.Errorf("expected recordInstanceProfile to ignore zero-kernel profile")
	}
}

func TestExplainActuals_DirectOpChildrenUnderLayerGroup(t *testing.T) {
	makeDirectLayer := func(idx int32) *pb.ExplainNode {
		return &pb.ExplainNode{
			Id:          "seg-0/layer-" + string(rune('0'+idx)),
			Label:       "Layer",
			Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER,
			LayerIndex:  idx,
			RepeatCount: 1,
			PredictedMs: 0.2,
			Children: []*pb.ExplainNode{
				{
					Id:          "seg-0/layer-" + string(rune('0'+idx)) + "/q_proj",
					Label:       "q_proj",
					Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OP,
					Op:          "vxpu::int4_linear",
					LayerIndex:  idx,
					RepeatCount: 1,
					PredictedMs: 0.2,
				},
			},
		}
	}
	layer0 := makeDirectLayer(0)
	layer1 := makeDirectLayer(1)
	group := &pb.ExplainNode{
		Id:           "seg-0/group-0-1",
		Label:        "Layers 0–1 (×2 identical)",
		Kind:         pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER_GROUP,
		LayerStart:   0,
		LayerEnd:     1,
		RepeatCount:  2,
		PredictedMs:  0.4,
		PerLayerMs:   0.2,
		MemberLayers: []*pb.ExplainNode{layer0, layer1},
		Children: []*pb.ExplainNode{
			{
				Id:          "seg-0/group-0-1/q_proj",
				Label:       "q_proj",
				Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OP,
				Op:          "vxpu::int4_linear",
				RepeatCount: 2,
				PredictedMs: 0.4,
				PerLayerMs:  0.2,
			},
		},
	}
	tree := &pb.ExplainTree{
		TotalPredictedMs: 0.4,
		LayerCount:       2,
		Root: &pb.ExplainNode{
			Id:          "root",
			Label:       "Decode Step",
			Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_MODEL_STEP,
			PredictedMs: 0.4,
			Children: []*pb.ExplainNode{
				{
					Id:          "seg-0",
					Label:       "submod_0",
					Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_SEGMENT,
					PredictedMs: 0.4,
					Children:    []*pb.ExplainNode{group},
				},
			},
		},
	}
	profile := &pb.DecodeKernelProfile{
		Device:  "NVIDIA L4",
		Backend: "torch.profiler.cupti",
		Steps: []*pb.DecodeStepTrace{
			{
				StepIndex:   0,
				KernelSumUs: 500.0,
				Events: []*pb.DecodeKernelEvent{
					{Name: "int4_gemv_m1_kernel", Segment: "submod_0", DurationUs: 240.0, Order: 0},
					{Name: "int4_gemv_m1_kernel", Segment: "submod_0", DurationUs: 260.0, Order: 1},
				},
			},
		},
	}

	applyExplainActuals(tree, profile, 0.6)
	assertExplainTreeActualsInvariant(t, tree, 0.6)
	tmplOp := group.GetChildren()[0]
	if tmplOp.ActualMs == nil || math.Abs(tmplOp.GetActualMs()-0.5) > 1e-4 {
		t.Fatalf("expected direct OP template child ActualMs = 0.5, got %v", tmplOp.ActualMs)
	}
	if math.Abs(tmplOp.GetActualPerLayerMs()-0.25) > 1e-4 {
		t.Errorf("expected direct OP template child ActualPerLayerMs = 0.25, got %.6f", tmplOp.GetActualPerLayerMs())
	}
}

func TestExplainActuals_NonFiniteInputsSafelyIgnored(t *testing.T) {
	manifestJSON, bindingJSON, modelTree := buildGemma4Fixture(t)
	m, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	art, err := planner.ReadArtifact([]byte(manifestJSON), []byte(bindingJSON))
	if err != nil {
		t.Fatalf("planner.ReadArtifact: %v", err)
	}
	est, pPlan := planner.EstimateMachineWithPlan(art, m, nil, true)
	tree := buildExplainTree(explainTreeInput{
		Model:        "google/gemma-4-E4B-it",
		Machine:      m.Name,
		Estimate:     est,
		TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
		Tree:         modelTree,
		ManifestJSON: manifestJSON,
		BindingJSON:  bindingJSON,
		CostModel:    pPlan.CostModel,
		HasCostModel: true,
	})

	profile := &pb.DecodeKernelProfile{
		Device:         "NVIDIA L4",
		Backend:        "torch.profiler.cupti",
		MeasuredStepMs: math.Inf(1),
		Steps: []*pb.DecodeStepTrace{
			{
				StepIndex:   0,
				WallMs:      math.NaN(),
				CudaEventMs: math.Inf(-1),
				KernelSumUs: math.NaN(),
				Events: []*pb.DecodeKernelEvent{
					{Name: "bad_nan", Segment: "submod_0", DurationUs: math.NaN(), Order: 0},
					{Name: "bad_inf", Segment: "submod_0", DurationUs: math.Inf(1), Order: 1},
					{Name: "nvjet_bf16_gemv", Segment: "submod_0", DurationUs: 10_000.0, Order: 2},
				},
			},
		},
	}

	applyExplainActuals(tree, profile, math.NaN())
	assertExplainTreeActualsInvariant(t, tree, 10.0)
	if _, err := protojson.Marshal(tree); err != nil {
		t.Fatalf("protojson.Marshal after non-finite filtering failed: %v", err)
	}
}

func TestExplainFunctionStats_AndMgmtStatus(t *testing.T) {
	// 1. applyExplainFunctionStats preserves DecodeKernelProfile actuals, sanitizes
	//    non-finite values, and renders HTML and protojson cleanly.
	manifestJSON, bindingJSON, modelTree := buildGemma4Fixture(t)
	m, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	art, err := planner.ReadArtifact([]byte(manifestJSON), []byte(bindingJSON))
	if err != nil {
		t.Fatalf("planner.ReadArtifact: %v", err)
	}
	est, pPlan := planner.EstimateMachineWithPlan(art, m, nil, true)
	tree := buildExplainTree(explainTreeInput{
		Model:        "google/gemma-4-E4B-it",
		Machine:      m.Name,
		Estimate:     est,
		TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
		Tree:         modelTree,
		ManifestJSON: manifestJSON,
		BindingJSON:  bindingJSON,
		CostModel:    pPlan.CostModel,
		HasCostModel: true,
	})
	profile := &pb.DecodeKernelProfile{
		Device:         "NVIDIA L4",
		Backend:        "torch.profiler.cupti",
		MeasuredStepMs: 10.0,
		Steps: []*pb.DecodeStepTrace{{
			StepIndex: 0,
			WallMs:    10.0,
			Events:    []*pb.DecodeKernelEvent{{Name: "nvjet_bf16_gemv", Segment: "submod_0", DurationUs: 10_000.0, Order: 0}},
		}},
	}
	applyExplainActuals(tree, profile, 10.0)
	applyExplainFunctionStats(tree, &pb.SessionFunctionStats{
		SessionId:     "inst-1:sess-serving",
		Workload:      "serving",
		Model:         "google/gemma-4-E4B-it",
		InstanceKey:   "inst-1",
		Device:        "cuda:0",
		LiveTensors:   24,
		LiveFunctions: 2,
		Tiers:         []*pb.TierOccupancyInfo{{Tier: "device", HandleCount: 24, Bytes: 128 << 20}},
		Functions: []*pb.FunctionStatsInfo{
			{Handle: 1, Name: "prefill", CallCount: 2, TotalMs: 1218.5, MeanMs: 609.25, LastMs: 18.5, CompileMs: 1200.0, WarmCallCount: 1, WarmTotalMs: 18.5, WarmMeanMs: 18.5},
			{Handle: 2, Name: "decode", CallCount: 16, TotalMs: 64.0, MeanMs: math.NaN(), LastMs: -1.0, CompileMs: math.Inf(1), WarmCallCount: 15, WarmTotalMs: -2.0, WarmMeanMs: math.NaN()},
		},
	})
	assertExplainTreeActualsInvariant(t, tree, 10.0)
	sanitizedFns := tree.GetFunctionStats().GetFunctions()
	if !explainHasFunctionStats(tree) ||
		sanitizedFns[0].GetCompileMs() != 1200.0 ||
		sanitizedFns[0].GetWarmMeanMs() != 18.5 ||
		sanitizedFns[1].GetMeanMs() != 0 ||
		sanitizedFns[1].GetCompileMs() != 0 ||
		sanitizedFns[1].GetWarmTotalMs() != 0 ||
		sanitizedFns[1].GetWarmMeanMs() != 0 {
		t.Fatalf("unexpected sanitized ExplainTree.FunctionStats: %+v", tree.GetFunctionStats())
	}
	if summary := formatSessionFunctionsSummary(sanitizedFns[:1]); !strings.Contains(summary, "warm mean") || !strings.Contains(summary, "compile") {
		t.Fatalf("formatSessionFunctionsSummary(%+v) = %q, want warm mean and compile", sanitizedFns[:1], summary)
	}
	if _, err := protojson.Marshal(tree); err != nil {
		t.Fatalf("protojson.Marshal(tree): %v", err)
	}
	if _, err := renderModelHardwarePlanHTML(&pb.ModelHardwarePlan{
		Model:       "google/gemma-4-E4B-it",
		Slug:        "google-gemma-4-e4b-it",
		Machine:     m.Name,
		MachineKind: "gpu:nvidia l4",
		Estimate:    est,
		ExplainTree: tree,
	}, modelPlanRenderOptions{HomeHref: "/", ModelHref: "/models/google-gemma-4-e4b-it"}); err != nil {
		t.Fatalf("renderModelHardwarePlanHTML: %v", err)
	}

	// Verify compile status, fallback error truncation, summary formatting, and UI rendering.
	longErr := "RuntimeError: inductor stride mismatch\n" + strings.Repeat("trace ", 60)
	fallbackTree := proto.CloneOf(tree)
	applyExplainFunctionStats(fallbackTree, &pb.SessionFunctionStats{
		SessionId:     "inst-1:sess-fallback",
		Workload:      "serving",
		Model:         "google/gemma-4-E4B-it",
		InstanceKey:   "inst-1",
		Device:        "cuda:0",
		LiveTensors:   16,
		LiveFunctions: 3,
		Functions: []*pb.FunctionStatsInfo{
			{
				Handle:         1,
				Name:           "prefill",
				CallCount:      2,
				TotalMs:        1218.5,
				MeanMs:         609.25,
				LastMs:         18.5,
				CompileMs:      1200.0,
				WarmCallCount:  1,
				WarmTotalMs:    18.5,
				WarmMeanMs:     18.5,
				CompileStatus:  pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED,
				CompileBackend: "inductor",
			},
			{
				Handle:         2,
				Name:           "decode",
				CallCount:      5,
				TotalMs:        560.0,
				MeanMs:         112.0,
				LastMs:         15.0,
				CompileMs:      500.0,
				WarmCallCount:  4,
				WarmTotalMs:    60.0,
				WarmMeanMs:     15.0,
				CompileStatus:  pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK,
				CompileBackend: " inductor ",
				CompileError:   longErr,
			},
			{
				Handle:         3,
				Name:           "xla_init",
				CallCount:      0,
				CompileStatus:  pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK,
				CompileBackend: "openxla",
				CompileError:   "RuntimeError: openxla failed",
			},
		},
	})
	fbFns := fallbackTree.GetFunctionStats().GetFunctions()
	if got := fbFns[1].GetCompileBackend(); got != "inductor" {
		t.Fatalf("sanitized CompileBackend = %q, want inductor", got)
	}
	if got := fbFns[1].GetCompileError(); strings.Contains(got, "\n") || !strings.HasSuffix(got, "...") || len([]rune(got)) > maxCompileErrorRunes {
		t.Fatalf("sanitized CompileError = %q (runes=%d), want bounded single-line truncated error", got, len([]rune(got)))
	}
	if got := truncateCompileError("err", 0); got != "" {
		t.Fatalf("truncateCompileError(err, 0) = %q, want empty", got)
	}
	if got := truncateCompileError("err", -5); got != "" {
		t.Fatalf("truncateCompileError(err, -5) = %q, want empty", got)
	}
	fbSummary := formatSessionFunctionsSummary(fbFns)
	for _, want := range []string{
		"prefill (2x, 18.50 ms warm mean, 1200.0 ms compile)",
		"decode [eager fallback: inductor] (5x, 15.00 ms eager mean, 500.0 ms failed compile: RuntimeError: inductor stride mismatch",
		"xla_init [eager fallback: openxla] (0 calls: RuntimeError: openxla failed)",
	} {
		if !strings.Contains(fbSummary, want) {
			t.Errorf("formatSessionFunctionsSummary = %q, want substring %q", fbSummary, want)
		}
	}
	renderedFallback, err := renderModelHardwarePlanHTML(&pb.ModelHardwarePlan{
		Model:       "google/gemma-4-E4B-it",
		Slug:        "google-gemma-4-e4b-it",
		Machine:     m.Name,
		MachineKind: "gpu:nvidia l4",
		Estimate:    est,
		ExplainTree: fallbackTree,
	}, modelPlanRenderOptions{HomeHref: "/", ModelHref: "/models/google-gemma-4-e4b-it"})
	if err != nil {
		t.Fatalf("renderModelHardwarePlanHTML(fallback): %v", err)
	}
	renderedFallbackHTML := string(renderedFallback)
	for _, want := range []string{
		"2 eager fallbacks",
		"eager fallback",
		"compiled",
		"inductor",
		"RuntimeError: inductor stride mismatch",
	} {
		if !strings.Contains(renderedFallbackHTML, want) {
			t.Errorf("rendered model_plan.html missing %q", want)
		}
	}

	// 2. RouterStatus surfaces serving + interactive sessions, fleetStatus makes no
	//    RPCs, Server.mu is never held across probes (deterministic channel sync),
	//    and DeadlineExceeded degrades to StatsUnavailable.
	servingWorker := newFakeTensorWorker()
	servingWorker.statsStarted = make(chan struct{}, 1)
	unblockServing := make(chan struct{})
	servingWorker.statsBlock = unblockServing
	servingWorker.statsResp["serve-sid"] = &pb.GetSessionStatsResponse{
		SessionId:     "serve-sid",
		Device:        "cuda:0",
		LiveTensors:   12,
		LiveFunctions: 2,
		Tiers:         []*pb.TierOccupancyInfo{{Tier: "device", HandleCount: 12, Bytes: 64 << 20}},
		Functions: []*pb.FunctionStatsInfo{
			{Handle: 1, Name: "prefill", CallCount: 1, TotalMs: 12.0, MeanMs: 12.0, LastMs: 12.0},
			{Handle: 2, Name: "decode", CallCount: 8, TotalMs: 32.0, MeanMs: 4.0, LastMs: 3.9},
		},
	}
	servingAddr := startFakeWorkerServer(t, servingWorker)

	interactiveWorker := newFakeTensorWorker()
	interactiveWorker.statsResp["interactive-sid"] = &pb.GetSessionStatsResponse{
		SessionId:     "interactive-sid",
		Device:        "cpu",
		LiveTensors:   3,
		LiveFunctions: 1,
		Functions:     []*pb.FunctionStatsInfo{{Handle: 1, Name: "quantize_block", CallCount: 4, TotalMs: 20.0, MeanMs: 5.0, LastMs: 4.8}},
	}
	interactiveAddr := startFakeWorkerServer(t, interactiveWorker)

	timeoutWorker := newFakeTensorWorker()
	timeoutWorker.setNextError("GetSessionStats", status.Error(codes.DeadlineExceeded, "deadline exceeded"))
	timeoutAddr := startFakeWorkerServer(t, timeoutWorker)

	srv := NewServer(nil, "", "", "")
	t.Cleanup(func() { _ = srv.Close() })
	srv.mu.Lock()
	srv.modelEndpoint["serve-key"] = servingAddr
	srv.models["serve-key"] = modelState{standing: standingPassed}
	srv.keyModel["serve-key"] = modelRef{Model: "google/gemma-4-E4B-it"}
	srv.mu.Unlock()
	srv.recordInstanceSession("serve-key", "serve-sid")
	srv.workerSessions.Put("interactive-sid", &workerSession{endpoint: interactiveAddr, device: "cpu"})
	srv.workerSessions.Put("timeout-sid", &workerSession{endpoint: timeoutAddr, device: "cuda:0"})

	// fleetStatus must remain strictly in-memory without calling GetSessionStats.
	if fs := srv.fleetStatus(t.Context()); len(fs.GetSessions()) != 0 {
		t.Fatalf("fleetStatus unexpectedly queried sessions: %+v", fs.GetSessions())
	}
	if servingWorker.callCount("GetSessionStats") != 0 || interactiveWorker.callCount("GetSessionStats") != 0 {
		t.Fatalf("fleetStatus triggered unexpected GetSessionStats RPCs")
	}

	// Deterministic lock-freedom check: wait until GetSessionStats is in flight,
	// acquire and release srv.mu, then unblock the worker.
	statusDone := make(chan *pb.RouterStatus, 1)
	go func() {
		statusDone <- srv.RouterStatus()
	}()
	<-servingWorker.statsStarted
	srv.mu.Lock()
	srv.mu.Unlock()
	close(unblockServing)

	st := <-statusDone
	byID := make(map[string]*pb.SessionFunctionStats, len(st.GetSessions()))
	for _, s := range st.GetSessions() {
		byID[s.GetSessionId()] = s
	}
	if s := byID["serve-key:serve-sid"]; s == nil || s.GetWorkload() != "serving" || s.GetStatsUnavailable() || len(s.GetFunctions()) != 2 {
		t.Errorf("unexpected serving session stats: %+v", s)
	}
	if s := byID["interactive-sid"]; s == nil || s.GetWorkload() != "interactive" || s.GetStatsUnavailable() || len(s.GetFunctions()) != 1 {
		t.Errorf("unexpected interactive session stats: %+v", s)
	}
	if s := byID["timeout-sid"]; s == nil || s.GetWorkload() != "interactive" || !s.GetStatsUnavailable() {
		t.Errorf("expected DeadlineExceeded session to degrade with StatsUnavailable=true, got %+v", s)
	}

	// Management HTTP "/" renders HTML cleanly and serves protojson with Sessions.
	mux := srv.ManagementHandler()
	timeoutWorker.setNextError("GetSessionStats", status.Error(codes.DeadlineExceeded, "deadline exceeded"))
	recHTML := httptest.NewRecorder()
	mux.ServeHTTP(recHTML, httptest.NewRequest(http.MethodGet, "/", nil))
	if recHTML.Code != http.StatusOK {
		t.Fatalf("GET / HTML status = %d, want 200", recHTML.Code)
	}
	timeoutWorker.setNextError("GetSessionStats", status.Error(codes.DeadlineExceeded, "deadline exceeded"))
	reqJSON := httptest.NewRequest(http.MethodGet, "/", nil)
	reqJSON.Header.Set("Accept", "application/json")
	recJSON := httptest.NewRecorder()
	mux.ServeHTTP(recJSON, reqJSON)
	if recJSON.Code != http.StatusOK {
		t.Fatalf("GET / JSON status = %d, want 200", recJSON.Code)
	}
	var decoded pb.RouterStatus
	if err := protojson.Unmarshal(recJSON.Body.Bytes(), &decoded); err != nil {
		t.Fatalf("protojson.Unmarshal(RouterStatus): %v", err)
	}
	if len(decoded.GetSessions()) != 3 {
		t.Errorf("decoded RouterStatus.Sessions len = %d, want 3", len(decoded.GetSessions()))
	}

	// 3. MergeStaticSites remaps ExplainTree.FunctionStats keys on colliding instance
	//    keys and preserves distinct cross-cluster interactive sessions sharing a session_id.
	snap1 := &StaticSiteSnapshot{
		Status: &pb.RouterStatus{
			Instances: []*pb.FleetInstance{{Key: "inst-1", Model: "org/m", Machine: "g2-standard-8", Executor: "10.0.0.1:50051"}},
			Sessions: []*pb.SessionFunctionStats{
				{SessionId: "inst-1:s1", Workload: "serving", Model: "org/m", InstanceKey: "inst-1", Endpoint: "10.0.0.1:50051"},
				{SessionId: "shared-sid", Workload: "interactive", Endpoint: "10.0.0.1:50052"},
			},
		},
		HardwarePlans: map[string]map[string]*pb.ModelHardwarePlan{
			"org/m": {"g2-standard-8": {
				Model: "org/m", Machine: "g2-standard-8", InstanceKey: "inst-1",
				Source:      pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_OBSERVED,
				ExplainTree: &pb.ExplainTree{Root: &pb.ExplainNode{Id: "root"}, FunctionStats: &pb.SessionFunctionStats{SessionId: "inst-1:s1", InstanceKey: "inst-1"}},
			}},
		},
	}
	snap2 := &StaticSiteSnapshot{
		Status: &pb.RouterStatus{
			Instances: []*pb.FleetInstance{{Key: "inst-1", Model: "org/m", Machine: "a3-highgpu-1g", Executor: "10.0.1.1:50051"}},
			Sessions: []*pb.SessionFunctionStats{
				{SessionId: "inst-1:s2", Workload: "serving", Model: "org/m", InstanceKey: "inst-1", Endpoint: "10.0.1.1:50051"},
				{SessionId: "shared-sid", Workload: "interactive", Endpoint: "10.0.1.1:50052"},
			},
		},
		HardwarePlans: map[string]map[string]*pb.ModelHardwarePlan{
			"org/m": {"a3-highgpu-1g": {
				Model: "org/m", Machine: "a3-highgpu-1g", InstanceKey: "inst-1",
				Source:      pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_OBSERVED,
				ExplainTree: &pb.ExplainTree{Root: &pb.ExplainNode{Id: "root"}, FunctionStats: &pb.SessionFunctionStats{SessionId: "inst-1:s2", InstanceKey: "inst-1"}},
			}},
		},
	}
	merged, err := MergeStaticSites(snap1, snap2)
	if err != nil {
		t.Fatalf("MergeStaticSites: %v", err)
	}
	plan2 := merged.HardwarePlans["org/m"]["a3-highgpu-1g"]
	if got := plan2.GetExplainTree().GetFunctionStats(); got.GetInstanceKey() != "inst-1-2" || got.GetSessionId() != "inst-1-2:s2" {
		t.Errorf("remapped hardware plan FunctionStats = (%q, %q), want (inst-1-2, inst-1-2:s2)", got.GetInstanceKey(), got.GetSessionId())
	}
	if len(merged.Status.GetSessions()) != 4 {
		t.Errorf("merged RouterStatus.Sessions len = %d, want 4 (both serving + both distinct interactive endpoints): %+v", len(merged.Status.GetSessions()), merged.Status.GetSessions())
	}

	// 4. shortSessionID preserves both shortened halves of 32-hex routed serving
	//    session IDs and falls back to shortHash for interactive IDs.
	routedFull := "0123456789abcdef0123456789abcdef:fedcba9876543210fedcba9876543210"
	if got := shortSessionID(routedFull); got != "0123456789ab:fedcba987654" {
		t.Errorf("shortSessionID(routed) = %q, want 0123456789ab:fedcba987654", got)
	}
	if got := shortSessionID("fedcba9876543210fedcba9876543210"); got != "fedcba987654" {
		t.Errorf("shortSessionID(interactive) = %q, want fedcba987654", got)
	}

	// 5. Overlapping serving sessions on one instance: both appear in
	//    RouterStatus.Sessions, ExplainTree prefers the session with recorded
	//    calls over a newer zero-call session, and closing the newer session
	//    keeps the earlier session live.
	servingWorker.mu.Lock()
	servingWorker.statsResp["serve-sid-2"] = &pb.GetSessionStatsResponse{
		SessionId:     "serve-sid-2",
		Device:        "cuda:0",
		LiveTensors:   4,
		LiveFunctions: 2,
		Functions:     []*pb.FunctionStatsInfo{{Handle: 1, Name: "prefill", CallCount: 0}},
	}
	servingWorker.mu.Unlock()
	srv.recordInstanceSession("serve-key", "serve-sid-2")

	inst := &pb.FleetInstance{Key: "serve-key", Model: "google/gemma-4-E4B-it", Executor: servingAddr, Phase: pb.InstancePhase_INSTANCE_PHASE_PASSED}
	if picked := srv.fetchInstanceSessionStats(t.Context(), inst); picked == nil || picked.GetSessionId() != "serve-key:serve-sid" {
		t.Fatalf("fetchInstanceSessionStats picked %+v, want earlier session with recorded calls serve-key:serve-sid", picked)
	}
	timeoutWorker.setNextError("GetSessionStats", status.Error(codes.DeadlineExceeded, "deadline exceeded"))
	stOverlap := srv.RouterStatus()
	var servingIDs []string
	for _, s := range stOverlap.GetSessions() {
		if s.GetInstanceKey() == "serve-key" {
			servingIDs = append(servingIDs, s.GetSessionId())
		}
	}
	if len(servingIDs) != 2 {
		t.Fatalf("expected 2 concurrent serving sessions in RouterStatus.Sessions, got %v", servingIDs)
	}
	if picked := findSessionStatsForInstance(stOverlap, "serve-key", srv.instanceSessionIDs("serve-key")); picked == nil || picked.GetSessionId() != "serve-key:serve-sid" {
		t.Fatalf("findSessionStatsForInstance picked %+v, want serve-key:serve-sid", picked)
	}

	// Closing the newer serving session (NotFound) evicts only serve-sid-2 and
	// keeps serve-sid reported in both RouterStatus and ExplainTree.
	servingWorker.mu.Lock()
	delete(servingWorker.statsResp, "serve-sid-2")
	servingWorker.mu.Unlock()
	if picked := srv.fetchInstanceSessionStats(t.Context(), inst); picked == nil || picked.GetSessionId() != "serve-key:serve-sid" {
		t.Fatalf("fetchInstanceSessionStats after newer session closed = %+v, want serve-key:serve-sid", picked)
	}
	if got := srv.instanceSessionIDs("serve-key"); len(got) != 1 || got[0] != "serve-sid" {
		t.Errorf("instanceSessionIDs after newer session closed = %v, want [serve-sid]", got)
	}
}
