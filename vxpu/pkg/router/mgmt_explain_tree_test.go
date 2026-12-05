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
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"google.golang.org/protobuf/encoding/protojson"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
)

func assertExplainTreeRollupInvariant(t *testing.T, tree *pb.ExplainTree, wantMs float64, wantActiveBytes int64) {
	t.Helper()
	if tree == nil || tree.GetRoot() == nil {
		t.Fatalf("expected non-nil ExplainTree with Root")
	}
	var walk func(n *pb.ExplainNode)
	walk = func(n *pb.ExplainNode) {
		if len(n.GetChildren()) > 0 {
			var sumMs, sumPct float64
			var sumActive, sumTotal int64
			for _, c := range n.GetChildren() {
				walk(c)
				sumMs += c.GetPredictedMs()
				sumPct += c.GetPercentOfStep()
				sumActive += c.GetActiveBytes()
				sumTotal += c.GetTotalBytes()
			}
			if math.Abs(n.GetPredictedMs()-sumMs) > 1e-6 {
				t.Errorf("node %q (%v) PredictedMs = %.6f, sum(children) = %.6f", n.GetLabel(), n.GetKind(), n.GetPredictedMs(), sumMs)
			}
			if n.GetActiveBytes() != sumActive {
				t.Errorf("node %q ActiveBytes = %d, sum(children) = %d", n.GetLabel(), n.GetActiveBytes(), sumActive)
			}
			if n.GetTotalBytes() != sumTotal {
				t.Errorf("node %q TotalBytes = %d, sum(children) = %d", n.GetLabel(), n.GetTotalBytes(), sumTotal)
			}
			if wantMs > 0 && math.Abs(n.GetPercentOfStep()-sumPct) > 1e-4 {
				t.Errorf("node %q PercentOfStep = %.4f, sum(children) = %.4f", n.GetLabel(), n.GetPercentOfStep(), sumPct)
			}
		}
		if n.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER_GROUP {
			if int(n.GetRepeatCount()) != len(n.GetMemberLayers()) {
				t.Errorf("group %q RepeatCount = %d, len(MemberLayers) = %d", n.GetLabel(), n.GetRepeatCount(), len(n.GetMemberLayers()))
			}
			var memberMs float64
			var memberActive, memberTotal int64
			for _, m := range n.GetMemberLayers() {
				walk(m)
				memberMs += m.GetPredictedMs()
				memberActive += m.GetActiveBytes()
				memberTotal += m.GetTotalBytes()
			}
			if math.Abs(n.GetPredictedMs()-memberMs) > 1e-6 {
				t.Errorf("group %q PredictedMs = %.6f, sum(MemberLayers) = %.6f", n.GetLabel(), n.GetPredictedMs(), memberMs)
			}
			if n.GetActiveBytes() != memberActive {
				t.Errorf("group %q ActiveBytes = %d, sum(MemberLayers) = %d", n.GetLabel(), n.GetActiveBytes(), memberActive)
			}
			if n.GetTotalBytes() != memberTotal {
				t.Errorf("group %q TotalBytes = %d, sum(MemberLayers) = %d", n.GetLabel(), n.GetTotalBytes(), memberTotal)
			}
		}
	}
	walk(tree.GetRoot())

	if wantMs > 0 {
		if math.Abs(tree.GetTotalPredictedMs()-wantMs) > 1e-6 {
			t.Errorf("ExplainTree.TotalPredictedMs = %.6f, want %.6f", tree.GetTotalPredictedMs(), wantMs)
		}
		if math.Abs(tree.GetRoot().GetPercentOfStep()-100.0) > 1e-4 {
			t.Errorf("root PercentOfStep = %.4f, want 100.0", tree.GetRoot().GetPercentOfStep())
		}
	}
	if wantActiveBytes >= 0 && tree.GetTotalActiveBytes() != wantActiveBytes {
		t.Errorf("ExplainTree.TotalActiveBytes = %d, want %d", tree.GetTotalActiveBytes(), wantActiveBytes)
	}
}

// buildQwen3Fixture constructs a realistic 48-layer Qwen3-30B-A3B-GPTQ-Int4
// manifest, binding, and lowered ModelTree with 480 lowered call sites (10 per layer).
func buildQwen3Fixture(t *testing.T, segRun planpb.SegmentRun, linearBody, moeBody, attnBody string) (string, string, *planpb.ModelTree) {
	t.Helper()
	const numLayers = 48
	const numExperts = 128
	const topK = 8

	tensors := map[string]any{}
	bound := map[string]any{
		"model.embed_tokens.weight": map[string]any{"length": 622_329_856, "dtype": "BF16", "shape": []int{151936, 2048}},
		"model.norm.weight":         map[string]any{"length": 4_096, "dtype": "BF16", "shape": []int{2048}},
		"lm_head.weight":            map[string]any{"length": 622_329_856, "dtype": "BF16", "shape": []int{151936, 2048}},
	}
	stacked := map[string]any{}

	var sites []*planpb.CallSite
	for l := range numLayers {
		prefix := fmt.Sprintf("model.layers.%d", l)
		bound[prefix+".input_layernorm.weight"] = map[string]any{"length": 4_096, "dtype": "BF16", "shape": []int{2048}}
		bound[prefix+".post_attention_layernorm.weight"] = map[string]any{"length": 4_096, "dtype": "BF16", "shape": []int{2048}}
		bound[prefix+".self_attn.q_proj.qweight"] = map[string]any{"length": 4_194_304, "dtype": "I32", "shape": []int{256, 4096}}
		bound[prefix+".self_attn.q_proj.scales"] = map[string]any{"length": 131_072, "dtype": "F16", "shape": []int{16, 4096}}
		bound[prefix+".self_attn.q_proj.qzeros"] = map[string]any{"length": 32_768, "dtype": "I32", "shape": []int{16, 512}}
		bound[prefix+".self_attn.k_proj.qweight"] = map[string]any{"length": 524_288, "dtype": "I32", "shape": []int{256, 512}}
		bound[prefix+".self_attn.v_proj.qweight"] = map[string]any{"length": 524_288, "dtype": "I32", "shape": []int{256, 512}}
		bound[prefix+".self_attn.q_norm.weight"] = map[string]any{"length": 256, "dtype": "BF16", "shape": []int{128}}
		bound[prefix+".self_attn.k_norm.weight"] = map[string]any{"length": 256, "dtype": "BF16", "shape": []int{128}}
		bound[prefix+".self_attn.o_proj.qweight"] = map[string]any{"length": 4_194_304, "dtype": "I32", "shape": []int{512, 2048}}
		bound[prefix+".mlp.gate.weight"] = map[string]any{"length": 524_288, "dtype": "BF16", "shape": []int{128, 2048}}

		// Stacked 128-expert bank for this layer (3M bytes per expert -> 384 MB resident, 24 MB active for top-8).
		parts := make([][]string, numExperts)
		for e := range numExperts {
			tName := fmt.Sprintf("l%d_e%d_w", l, e)
			tensors[tName] = map[string]any{"length": 2_400_000, "dtype": "I32"}
			parts[e] = []string{tName}
		}
		stacked[prefix+".mlp.experts.gate_qweight"] = map[string]any{"parts": parts, "stack": true}

		// 10 lowered call sites per layer -> 480 total.
		layerSites := []*planpb.CallSite{
			{Node: fmt.Sprintf("q_proj_%d", l), Op: "vxpu::int4_linear", Site: prefix + ".self_attn.q_proj", Body: linearBody, Shapes: "2048->4096"},
			{Node: fmt.Sprintf("k_proj_%d", l), Op: "vxpu::int4_linear", Site: prefix + ".self_attn.k_proj", Body: linearBody, Shapes: "2048->512"},
			{Node: fmt.Sprintf("v_proj_%d", l), Op: "vxpu::int4_linear", Site: prefix + ".self_attn.v_proj", Body: linearBody, Shapes: "2048->512"},
			{Node: fmt.Sprintf("qk_norm_%d", l), Op: "vxpu::fused_qk_norm_rope", Site: prefix + ".self_attn", Body: attnBody},
			{Node: fmt.Sprintf("gqa_%d", l), Op: "vxpu::gqa_attention", Site: prefix + ".self_attn", Body: attnBody},
			{Node: fmt.Sprintf("o_proj_%d", l), Op: "vxpu::int4_linear", Site: prefix + ".self_attn.o_proj", Body: linearBody, Shapes: "4096->2048"},
			{Node: fmt.Sprintf("in_norm_%d", l), Op: "vxpu::rms_norm", Site: prefix + ".input_layernorm", Body: attnBody},
			{Node: fmt.Sprintf("post_norm_%d", l), Op: "vxpu::rms_norm", Site: prefix + ".post_attention_layernorm", Body: attnBody},
			{Node: fmt.Sprintf("topk_%d", l), Op: "vxpu::moe_topk_softmax", Site: prefix + ".mlp", Body: moeBody},
			{Node: fmt.Sprintf("moe_%d", l), Op: "vxpu::int4_moe", Site: prefix + ".mlp.experts", Body: moeBody},
		}
		sites = append(sites, layerSites...)
	}

	manifestBytes, err := json.Marshal(map[string]any{
		"config": map[string]any{
			"model_type":          "qwen3_moe",
			"num_hidden_layers":   numLayers,
			"num_experts":         numExperts,
			"num_experts_per_tok": topK,
		},
		"tensors": tensors,
	})
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	bindingBytes, err := json.Marshal(map[string]any{
		"bound":   bound,
		"stacked": stacked,
	})
	if err != nil {
		t.Fatalf("marshal binding: %v", err)
	}
	tree := &planpb.ModelTree{
		Model:            "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
		TotalCallSites:   int32(len(sites)),
		PlannedCallSites: int32(len(sites)),
		Segments: []*planpb.Segment{{
			Name:      "submod_0",
			Run:       segRun,
			CallSites: sites,
		}},
	}
	return string(manifestBytes), string(bindingBytes), tree
}

// buildGemma4Fixture constructs a realistic Gemma 4 E4B artifact with a
// monolithic SEGMENT_RUN_CAPTURED segment (0 custom lowered call sites),
// interleaved sliding-window and full-attention layers, KV-shared double-wide
// MLP layers, and Per-Layer Embeddings (PLE).
func buildGemma4Fixture(t *testing.T) (string, string, *planpb.ModelTree) {
	t.Helper()
	const numLayers = 15
	const numKVShared = 5
	layerTypes := make([]string, numLayers)
	for i := range numLayers {
		if (i+1)%5 == 0 {
			layerTypes[i] = "full_attention"
		} else {
			layerTypes[i] = "sliding_attention"
		}
	}

	bound := map[string]any{
		"model.model.language_model.embed_tokens.weight":               map[string]any{"length": 1_342_177_280, "dtype": "BF16", "shape": []int{262144, 2560}},
		"model.model.language_model.embed_tokens_per_layer.weight":     map[string]any{"length": 1_073_741_824, "dtype": "BF16", "shape": []int{262144, 2048}},
		"model.model.language_model.per_layer_model_projection.weight": map[string]any{"length": 50_000_000, "dtype": "BF16", "shape": []int{10240, 2560}},
		"model.model.language_model.per_layer_projection_norm.weight":  map[string]any{"length": 512, "dtype": "BF16", "shape": []int{256}},
		"model.model.language_model.norm.weight":                       map[string]any{"length": 5_120, "dtype": "BF16", "shape": []int{2560}},
		"model.lm_head.weight":                                         map[string]any{"length": 400_000_000, "dtype": "BF16", "shape": []int{262144, 2560}},
	}

	for l := range numLayers {
		p := fmt.Sprintf("model.model.language_model.layers.%d", l)
		isFull := layerTypes[l] == "full_attention"
		isKVShared := l >= numLayers-numKVShared

		qSize := 10_485_760
		oSize := 10_485_760
		if isFull {
			qSize = 20_971_520
			oSize = 20_971_520
		}
		bound[p+".self_attn.q_proj.weight"] = map[string]any{"length": qSize, "dtype": "BF16", "shape": []int{2048, 2560}}
		if !isKVShared {
			kvSize := 2_621_440
			if isFull {
				kvSize = 5_242_880
			}
			bound[p+".self_attn.k_proj.weight"] = map[string]any{"length": kvSize, "dtype": "BF16", "shape": []int{512, 2560}}
			bound[p+".self_attn.v_proj.weight"] = map[string]any{"length": kvSize, "dtype": "BF16", "shape": []int{512, 2560}}
		}
		bound[p+".self_attn.o_proj.weight"] = map[string]any{"length": oSize, "dtype": "BF16", "shape": []int{2560, 2048}}
		bound[p+".input_layernorm.weight"] = map[string]any{"length": 5_120, "dtype": "BF16", "shape": []int{2560}}
		bound[p+".post_attention_layernorm.weight"] = map[string]any{"length": 5_120, "dtype": "BF16", "shape": []int{2560}}
		bound[p+".pre_feedforward_layernorm.weight"] = map[string]any{"length": 5_120, "dtype": "BF16", "shape": []int{2560}}
		bound[p+".post_feedforward_layernorm.weight"] = map[string]any{"length": 5_120, "dtype": "BF16", "shape": []int{2560}}

		mlpSize := 52_428_800
		if isKVShared {
			mlpSize = 104_857_600 // double-wide MLP on KV-shared layers
		}
		bound[p+".mlp.gate_proj.weight"] = map[string]any{"length": mlpSize, "dtype": "BF16", "shape": []int{10240, 2560}}
		bound[p+".mlp.up_proj.weight"] = map[string]any{"length": mlpSize, "dtype": "BF16", "shape": []int{10240, 2560}}
		bound[p+".mlp.down_proj.weight"] = map[string]any{"length": mlpSize, "dtype": "BF16", "shape": []int{2560, 10240}}

		bound[p+".per_layer_input_gate.weight"] = map[string]any{"length": 1_310_720, "dtype": "BF16", "shape": []int{256, 2560}}
		bound[p+".per_layer_projection.weight"] = map[string]any{"length": 1_310_720, "dtype": "BF16", "shape": []int{2560, 256}}
		bound[p+".post_per_layer_input_norm.weight"] = map[string]any{"length": 5_120, "dtype": "BF16", "shape": []int{2560}}
	}

	manifestBytes, err := json.Marshal(map[string]any{
		"config": map[string]any{
			"model_type": "gemma4",
			"text_config": map[string]any{
				"num_hidden_layers":    numLayers,
				"layer_types":          layerTypes,
				"num_kv_shared_layers": numKVShared,
				"use_double_wide_mlp":  true,
				"sliding_window":       512,
			},
		},
		"tensors": map[string]any{},
	})
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	bindingBytes, err := json.Marshal(map[string]any{"bound": bound})
	if err != nil {
		t.Fatalf("marshal binding: %v", err)
	}
	tree := &planpb.ModelTree{
		Model:            "google/gemma-4-E4B-it",
		TotalCallSites:   0,
		PlannedCallSites: 0,
		Segments: []*planpb.Segment{{
			Name: "submod_0",
			Run:  planpb.SegmentRun_SEGMENT_RUN_CAPTURED,
		}},
	}
	return string(manifestBytes), string(bindingBytes), tree
}

func TestExplainTree_Qwen3_48Layers_CollapseAndRollup(t *testing.T) {
	for _, tc := range []struct {
		name         string
		machineName  string
		segRun       planpb.SegmentRun
		linearBody   string
		moeBody      string
		attnBody     string
		wantOverhead bool
		wantBN       pb.ExplainBottleneck
	}{
		{
			name:         "GPU L4 step graph",
			machineName:  "g2-standard-8",
			segRun:       planpb.SegmentRun_SEGMENT_RUN_CAPTURED,
			linearBody:   "triton_int4_gemv",
			moeBody:      "triton_int4_moe",
			attnBody:     "triton_gqa_decode",
			wantOverhead: false,
			wantBN:       pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH,
		},
		{
			name:         "CPU c3d-standard-60 package",
			machineName:  "c3d-standard-60",
			segRun:       planpb.SegmentRun_SEGMENT_RUN_PACKAGE,
			linearBody:   "reference",
			moeBody:      "reference",
			attnBody:     "reference",
			wantOverhead: true,
			wantBN:       pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_COMPUTE,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			manifestJSON, bindingJSON, modelTree := buildQwen3Fixture(t, tc.segRun, tc.linearBody, tc.moeBody, tc.attnBody)
			art, err := planner.ReadArtifact([]byte(manifestJSON), []byte(bindingJSON))
			if err != nil {
				t.Fatalf("ReadArtifact: %v", err)
			}
			_, _, activeBytes := planner.ArtifactWeightSummary(art)
			m, err := machines.Lookup(tc.machineName)
			if err != nil {
				t.Fatalf("machines.Lookup(%s): %v", tc.machineName, err)
			}
			est, pPlan := planner.EstimateMachineWithPlan(art, m, nil, false)
			if !est.GetFits() {
				t.Fatalf("expected Qwen3 fixture to fit on %s, infeasible=%q", tc.machineName, est.GetInfeasibleReason())
			}

			explain := buildExplainTree(explainTreeInput{
				Model:        "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
				Machine:      tc.machineName,
				Estimate:     est,
				TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
				Tree:         modelTree,
				ManifestJSON: manifestJSON,
				BindingJSON:  bindingJSON,
				CostModel:    pPlan.CostModel,
				HasCostModel: true,
			})
			assertExplainTreeRollupInvariant(t, explain, est.GetMsPerToken(), activeBytes)

			if explain.GetDerivation() != pb.ExplainDerivation_EXPLAIN_DERIVATION_HYBRID {
				t.Errorf("Derivation = %v, want HYBRID", explain.GetDerivation())
			}
			if explain.GetLayerCount() != 48 {
				t.Errorf("LayerCount = %d, want 48", explain.GetLayerCount())
			}
			if explain.GetCollapsedGroupCount() != 1 {
				t.Errorf("CollapsedGroupCount = %d, want 1", explain.GetCollapsedGroupCount())
			}

			seg := explain.GetRoot().GetChildren()[0]
			var group *pb.ExplainNode
			var hasEmbeddings, hasFinalHead, hasLaunchOverhead bool
			for _, child := range seg.GetChildren() {
				switch child.GetKind() {
				case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER_GROUP:
					group = child
				case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_STAGE:
					if child.GetLabel() == "Embeddings" {
						hasEmbeddings = true
					}
					if child.GetLabel() == "Final Norm / LM Head" {
						hasFinalHead = true
					}
				case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OVERHEAD:
					hasLaunchOverhead = true
				}
			}
			if !hasEmbeddings || !hasFinalHead {
				t.Errorf("expected Embeddings (%v) and Final Norm / LM Head (%v) stages", hasEmbeddings, hasFinalHead)
			}
			if hasLaunchOverhead != tc.wantOverhead {
				t.Errorf("hasLaunchOverhead = %v, want %v", hasLaunchOverhead, tc.wantOverhead)
			}
			if group == nil {
				t.Fatalf("expected collapsed LAYER_GROUP child in segment")
			}
			if group.GetLabel() != "Layers 0–47 (×48 identical)" {
				t.Errorf("group.Label = %q, want %q", group.GetLabel(), "Layers 0–47 (×48 identical)")
			}
			if group.GetLayerStart() != 0 || group.GetLayerEnd() != 47 || group.GetRepeatCount() != 48 {
				t.Errorf("group range = %d..%d (×%d), want 0..47 (×48)", group.GetLayerStart(), group.GetLayerEnd(), group.GetRepeatCount())
			}
			if group.GetBottleneck() != tc.wantBN {
				t.Errorf("group.Bottleneck = %v, want %v", group.GetBottleneck(), tc.wantBN)
			}
			if len(group.GetChildren()) != 3 {
				t.Fatalf("expected 3 template sub-blocks (Self-Attention, Norm / Residual, MLP / MoE), got %d", len(group.GetChildren()))
			}
			wantSBs := []string{"Self-Attention", "Norm / Residual", "MLP / MoE"}
			for i, want := range wantSBs {
				if got := group.GetChildren()[i].GetLabel(); got != want {
					t.Errorf("template sub-block[%d] = %q, want %q", i, got, want)
				}
			}

			// Render zero-JS HTML and verify collapsed-by-default group, template breakdown, individual layer drill-down, and cost bars.
			hwPlan := &pb.ModelHardwarePlan{
				Model:       "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
				Slug:        ModelSlug("Qwen/Qwen3-30B-A3B-GPTQ-Int4"),
				Machine:     tc.machineName,
				Estimate:    est,
				TimingParts: buildTimingParts(pPlan.Prediction.Parts),
				Tree:        modelTree,
				ExplainTree: explain,
			}
			htmlBytes, err := renderModelHardwarePlanHTML(hwPlan, modelPlanRenderOptions{HomeHref: "/", ModelHref: "/models/qwen"})
			if err != nil {
				t.Fatalf("renderModelHardwarePlanHTML: %v", err)
			}
			html := string(htmlBytes)
			if strings.Contains(strings.ToLower(html), "<script") {
				t.Errorf("rendered HTML must not contain <script> tags (zero-JS requirement)")
			}
			for _, want := range []string{
				`<details class="explain-node explain-kind-group">`, // collapsed by default (no "open")
				"Layers 0–47 (×48 identical)",
				"Self-Attention",
				"Norm / Residual",
				"MLP / MoE",
				"Inspect all 48 individual layers (Layers 0&ndash;47)",
				tc.linearBody,
				tc.moeBody,
				"explain-bar-fill",
				"/layer &times;48",
			} {
				if !strings.Contains(html, want) {
					t.Errorf("Qwen3 plan HTML missing %q", want)
				}
			}
		})
	}
}

func TestExplainTree_Gemma4_MonolithicCompiledSegment(t *testing.T) {
	manifestJSON, bindingJSON, modelTree := buildGemma4Fixture(t)
	art, err := planner.ReadArtifact([]byte(manifestJSON), []byte(bindingJSON))
	if err != nil {
		t.Fatalf("ReadArtifact: %v", err)
	}
	_, _, activeBytes := planner.ArtifactWeightSummary(art)
	m, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup(g2-standard-8): %v", err)
	}
	est, pPlan := planner.EstimateMachineWithPlan(art, m, nil, false)
	if !est.GetFits() {
		t.Fatalf("expected Gemma 4 fixture to fit on g2-standard-8, infeasible=%q", est.GetInfeasibleReason())
	}

	explain := buildExplainTree(explainTreeInput{
		Model:        "google/gemma-4-E4B-it",
		Machine:      "g2-standard-8",
		Estimate:     est,
		TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
		Tree:         modelTree,
		ManifestJSON: manifestJSON,
		BindingJSON:  bindingJSON,
		CostModel:    pPlan.CostModel,
		HasCostModel: true,
	})
	assertExplainTreeRollupInvariant(t, explain, est.GetMsPerToken(), activeBytes)

	if explain.GetDerivation() != pb.ExplainDerivation_EXPLAIN_DERIVATION_MANIFEST_WEIGHTS {
		t.Errorf("Derivation = %v, want MANIFEST_WEIGHTS", explain.GetDerivation())
	}
	if explain.GetLayerCount() != 15 {
		t.Errorf("LayerCount = %d, want 15", explain.GetLayerCount())
	}
	// Pattern of 4 sliding + 1 full across 15 layers with last 5 kv-shared produces 6 distinct entries:
	// [0-3 sliding], [4 full], [5-8 sliding], [9 full], [10-13 sliding+kv-shared], [14 full+kv-shared].
	if explain.GetCollapsedGroupCount() != 6 {
		t.Errorf("CollapsedGroupCount = %d, want 6", explain.GetCollapsedGroupCount())
	}

	seg := explain.GetRoot().GetChildren()[0]
	var labels []string
	var hasPLEStage bool
	var hasPLESubBlock bool
	for _, c := range seg.GetChildren() {
		labels = append(labels, c.GetLabel())
		if c.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_STAGE && c.GetLabel() == "Per-Layer Embeddings (PLE)" {
			hasPLEStage = true
		}
		if c.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER_GROUP || c.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER {
			for _, sb := range c.GetChildren() {
				if sb.GetLabel() == "Per-Layer Embedding (PLE)" {
					hasPLESubBlock = true
				}
			}
		}
	}
	wantLabels := []string{
		"Embeddings",
		"Per-Layer Embeddings (PLE)",
		"Layers 0–3 (×4 identical · sliding-window)",
		"Layer 4 (full-attention)",
		"Layers 5–8 (×4 identical · sliding-window)",
		"Layer 9 (full-attention)",
		"Layers 10–13 (×4 identical · sliding-window · kv-shared)",
		"Layer 14 (full-attention · kv-shared)",
		"Final Norm / LM Head",
	}
	if strings.Join(labels, " | ") != strings.Join(wantLabels, " | ") {
		t.Errorf("Gemma 4 segment children = %v, want %v", labels, wantLabels)
	}
	if !hasPLEStage || !hasPLESubBlock {
		t.Errorf("expected both PLE stage (%v) and per-layer PLE sub-block (%v)", hasPLEStage, hasPLESubBlock)
	}

	hwPlan := &pb.ModelHardwarePlan{
		Model:       "google/gemma-4-E4B-it",
		Slug:        ModelSlug("google/gemma-4-E4B-it"),
		Machine:     "g2-standard-8",
		Estimate:    est,
		TimingParts: buildTimingParts(pPlan.Prediction.Parts),
		Tree:        modelTree,
		ExplainTree: explain,
	}
	htmlBytes, err := renderModelHardwarePlanHTML(hwPlan, modelPlanRenderOptions{HomeHref: "/", ModelHref: "/models/gemma4"})
	if err != nil {
		t.Fatalf("renderModelHardwarePlanHTML: %v", err)
	}
	html := string(htmlBytes)
	if strings.Contains(strings.ToLower(html), "<script") {
		t.Errorf("Gemma 4 HTML must not contain <script> tags")
	}
	if strings.Contains(html, "No custom kernel call sites in this segment") {
		t.Errorf("Gemma 4 HTML must render manifest-derived layer tree instead of empty call-sites message")
	}
	for _, want := range []string{
		"Manifest Weight Hierarchy (compiled segment)",
		"Layers 0–3 (×4 identical · sliding-window)",
		"Layer 4 (full-attention)",
		"Layers 10–13 (×4 identical · sliding-window · kv-shared)",
		"Per-Layer Embeddings (PLE)",
		"Per-Layer Embedding (PLE)",
		"compiled (captured)",
		"explain-bar-fill",
	} {
		if !strings.Contains(html, want) {
			t.Errorf("Gemma 4 plan HTML missing %q", want)
		}
	}
}

func TestExplainTree_MultiSegmentExternalExpertsAndEngramRollup(t *testing.T) {
	tensors := map[string]any{}
	extExperts := map[string]any{}
	for l := 1; l <= 3; l++ {
		parts := make([][]string, 16)
		for e := range 16 {
			name := fmt.Sprintf("l%d_exp_%d", l, e)
			tensors[name] = map[string]any{"length": 1_000_000, "dtype": "BF16"}
			parts[e] = []string{name}
		}
		extExperts[fmt.Sprintf("%d", l)] = map[string]any{
			"w1": map[string]any{"parts": parts},
		}
	}
	bound := map[string]any{
		"model.embed_tokens.weight":       map[string]any{"length": 50_000_000, "dtype": "BF16"},
		"model.layers.0.attn.wq_a.weight": map[string]any{"length": 20_000_000, "dtype": "F8_E4M3"},
		"model.layers.0.mlp.w1.weight":    map[string]any{"length": 40_000_000, "dtype": "F8_E4M3"},
		"model.layers.1.attn.wq_a.weight": map[string]any{"length": 20_000_000, "dtype": "F8_E4M3"},
		"model.layers.2.attn.wq_a.weight": map[string]any{"length": 20_000_000, "dtype": "F8_E4M3"},
		"model.layers.3.attn.wq_a.weight": map[string]any{"length": 20_000_000, "dtype": "F8_E4M3"},
		"model.lm_head.weight":            map[string]any{"length": 60_000_000, "dtype": "BF16"},
	}
	manifestBytes, err := json.Marshal(map[string]any{
		"config":  map[string]any{"num_experts_per_tok": 4, "num_hidden_layers": 4},
		"tensors": tensors,
	})
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	bindingBytes, err := json.Marshal(map[string]any{
		"bound": bound,
		"external": map[string]any{
			"experts": extExperts,
			"engram":  map[string]any{"1": map[string]any{"num_embeddings": 1024, "dim": 128}},
		},
	})
	if err != nil {
		t.Fatalf("marshal binding: %v", err)
	}

	art, err := planner.ReadArtifact(manifestBytes, bindingBytes)
	if err != nil {
		t.Fatalf("ReadArtifact: %v", err)
	}
	_, _, activeBytes := planner.ArtifactWeightSummary(art)

	modelTree := &planpb.ModelTree{
		Model: "deepseek-ai/test-v41",
		Segments: []*planpb.Segment{
			{
				Name: "submod_0",
				Run:  planpb.SegmentRun_SEGMENT_RUN_CAPTURED,
				CallSites: []*planpb.CallSite{
					{Node: "wq0", Op: "vxpu::fp8_linear", Site: "model.layers.0.attn.wq_a", Body: "triton_fp8"},
					{Node: "wq1", Op: "vxpu::fp8_linear", Site: "model.layers.1.attn.wq_a", Body: "triton_fp8"},
				},
			},
			{
				Name: "submod_1",
				Host: true,
				CallSites: []*planpb.CallSite{
					{Node: "eng1", Op: "vxpu::engram_rows", Site: "model.layers.1.engram", Body: "host_engram"},
				},
			},
			{
				Name: "submod_2",
				Host: true,
				CallSites: []*planpb.CallSite{
					{Node: "exp1", Op: "vxpu::moe_experts", Site: "model.layers.1.mlp.experts", Body: "cpu_experts"},
				},
			},
			{
				Name: "submod_3",
				Run:  planpb.SegmentRun_SEGMENT_RUN_CAPTURED,
				CallSites: []*planpb.CallSite{
					{Node: "wq2", Op: "vxpu::fp8_linear", Site: "model.layers.2.attn.wq_a", Body: "triton_fp8"},
					{Node: "wq3", Op: "vxpu::fp8_linear", Site: "model.layers.3.attn.wq_a", Body: "triton_fp8"},
				},
			},
			{
				Name: "submod_4",
				Host: true,
				CallSites: []*planpb.CallSite{
					{Node: "exp2", Op: "vxpu::moe_experts", Site: "model.layers.2.mlp.experts", Body: "cpu_experts"},
				},
			},
			{
				Name: "submod_5",
				Host: true,
				CallSites: []*planpb.CallSite{
					{Node: "exp3", Op: "vxpu::moe_experts", Site: "model.layers.3.mlp.experts", Body: "cpu_experts"},
				},
			},
		},
	}

	for _, machineName := range []string{"g4-standard-96", "c3d-standard-60"} {
		t.Run(machineName, func(t *testing.T) {
			m, err := machines.Lookup(machineName)
			if err != nil {
				t.Fatalf("machines.Lookup(%s): %v", machineName, err)
			}
			est, pPlan := planner.EstimateMachineWithPlan(art, m, nil, false)
			if !est.GetFits() {
				t.Fatalf("expected artifact to fit on %s", machineName)
			}
			explain := buildExplainTree(explainTreeInput{
				Model:        "deepseek-ai/test-v41",
				Machine:      machineName,
				Estimate:     est,
				TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
				Tree:         modelTree,
				ManifestJSON: string(manifestBytes),
				BindingJSON:  string(bindingBytes),
				CostModel:    pPlan.CostModel,
				HasCostModel: true,
			})
			assertExplainTreeRollupInvariant(t, explain, est.GetMsPerToken(), activeBytes)
			if explain.GetLayerCount() != 4 {
				t.Errorf("LayerCount = %d, want 4 distinct layers", explain.GetLayerCount())
			}
		})
	}
}

func TestExplainTree_LiveStaticExportAndMergePreservation(t *testing.T) {
	s, _ := newTestMgmtServer(t)
	handler := s.ManagementHandler()
	plan, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	l4, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup(g2-standard-8): %v", err)
	}
	s.executors["10.0.0.1:8080"] = executorInfo{
		Endpoint: "10.0.0.1:8080",
		Probe:    machines.ProbeOf(l4),
		Machine:  l4,
	}
	s.registeredModels["org/model"] = modelRef{
		Model:    "org/model",
		Commit:   "abc1234567890def",
		Artifact: "vxpu-org-model:latest",
	}
	s.keyModel["inst-l4"] = s.registeredModels["org/model"]
	s.reconciler.instances.Store("inst-l4", &instanceState{
		desired: &InstanceDesired{
			Key:        "inst-l4",
			Model:      "org/model",
			Generation: 1,
			Request: &pb.LoadModelRequest{
				ManifestJson: manifestJSON,
				BindingJson:  bindingJSON,
				DecodeGraph:  decodeGraph,
			},
		},
		status: InstanceStatus{
			Phase:              InstancePhasePassed,
			ObservedGeneration: 1,
			PlanHash:           plan.PlanHash,
		},
		endpoint: "10.0.0.1:8080",
		plan:     plan,
	})

	// 1. Live JSON endpoint populates ExplainTree with exact rollup to Estimate.MsPerToken.
	req := httptest.NewRequest(http.MethodGet, "/models/org-model/plans/g2-standard-8", nil)
	req.Header.Set("Accept", "application/json")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET JSON status = %d: %s", rec.Code, rec.Body.String())
	}
	var got pb.ModelHardwarePlan
	if err := protojson.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatalf("protojson.Unmarshal: %v", err)
	}
	assertExplainTreeRollupInvariant(t, got.GetExplainTree(), got.GetEstimate().GetMsPerToken(), got.GetActiveDecodeBytes())

	// 2. Static export and merge preserve ExplainTree and render zero-JS nested HTML.
	siteA := filepath.Join(t.TempDir(), "site-a")
	merged := filepath.Join(t.TempDir(), "merged")
	if err := s.ExportStaticSite(siteA, &pb.StaticSnapshotMetadata{
		CapturedAtRfc3339: "2026-12-05T10:00:00Z",
		Source:            "vxpu-bench",
		Hardware:          "gpu:nvidia l4",
	}); err != nil {
		t.Fatalf("ExportStaticSite: %v", err)
	}
	if err := MergeStaticSiteDirs(merged, siteA); err != nil {
		t.Fatalf("MergeStaticSiteDirs: %v", err)
	}

	mergedPlan := readProtoJSONFile[pb.ModelHardwarePlan](t, filepath.Join(merged, "models", "org-model", "plans", "g2-standard-8", "plan.json"))
	assertExplainTreeRollupInvariant(t, mergedPlan.GetExplainTree(), mergedPlan.GetEstimate().GetMsPerToken(), mergedPlan.GetActiveDecodeBytes())

	mergedHTML := readStringFile(t, filepath.Join(merged, "models", "org-model", "plans", "g2-standard-8", "index.html"))
	if strings.Contains(strings.ToLower(mergedHTML), "<script") {
		t.Errorf("static hardware plan HTML must not contain <script> tags")
	}
	for _, want := range []string{"explain-tree", "explain-bar-fill", "Layer 0", "triton_fp8"} {
		if !strings.Contains(mergedHTML, want) {
			t.Errorf("static merged hardware plan HTML missing %q", want)
		}
	}
}

func TestExplainTree_LogicalModulePathAndFP8StackedExperts(t *testing.T) {
	cases := []struct {
		raw  string
		want string
	}{
		{"model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.mlp.experts"},
		{"model.layers.0.mlp.experts.down_proj", "model.layers.0.mlp.experts"},
		{"model.layers.0.mlp.experts.gate_up_proj_scale_inv", "model.layers.0.mlp.experts"},
		{"model.layers.0.mlp.experts.down_proj_scale_inv", "model.layers.0.mlp.experts"},
		{"model.layers.0.attn.wo_a.weight", "model.layers.0.attn.wo_a"},
		{"model.layers.0.attn.wo_a.scale", "model.layers.0.attn.wo_a"},
	}
	for _, tc := range cases {
		if got := logicalModulePath(tc.raw); got != tc.want {
			t.Errorf("logicalModulePath(%q) = %q, want %q", tc.raw, got, tc.want)
		}
	}

	// Build a fixture with DeepSeek FP8 block-scale (.scale) and dense/FP8 stacked MoE banks
	// (.gate_up_proj, .down_proj, .gate_up_proj_scale_inv, .down_proj_scale_inv).
	tensors := map[string]any{}
	var gateParts, downParts, gateScaleParts, downScaleParts [][]string
	for e := range 8 {
		g, d := fmt.Sprintf("e%d_gu", e), fmt.Sprintf("e%d_dn", e)
		gs, ds := fmt.Sprintf("e%d_gus", e), fmt.Sprintf("e%d_dns", e)
		tensors[g] = map[string]any{"length": 1_000_000, "dtype": "F8_E4M3"}
		tensors[d] = map[string]any{"length": 500_000, "dtype": "F8_E4M3"}
		tensors[gs] = map[string]any{"length": 10_000, "dtype": "F32"}
		tensors[ds] = map[string]any{"length": 5_000, "dtype": "F32"}
		gateParts = append(gateParts, []string{g})
		downParts = append(downParts, []string{d})
		gateScaleParts = append(gateScaleParts, []string{gs})
		downScaleParts = append(downScaleParts, []string{ds})
	}
	manifestBytes, err := json.Marshal(map[string]any{
		"config":  map[string]any{"num_experts_per_tok": 2, "num_hidden_layers": 1},
		"tensors": tensors,
	})
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	bindingBytes, err := json.Marshal(map[string]any{
		"bound": map[string]any{
			"model.layers.0.attn.wo_a.weight": map[string]any{"length": 2_000_000, "dtype": "F8_E4M3"},
			"model.layers.0.attn.wo_a.scale":  map[string]any{"length": 16_000, "dtype": "F32"},
		},
		"stacked": map[string]any{
			"model.layers.0.mlp.experts.gate_up_proj":           map[string]any{"parts": gateParts, "stack": true},
			"model.layers.0.mlp.experts.down_proj":              map[string]any{"parts": downParts, "stack": true},
			"model.layers.0.mlp.experts.gate_up_proj_scale_inv": map[string]any{"parts": gateScaleParts, "stack": true},
			"model.layers.0.mlp.experts.down_proj_scale_inv":    map[string]any{"parts": downScaleParts, "stack": true},
		},
	})
	if err != nil {
		t.Fatalf("marshal binding: %v", err)
	}

	art, err := planner.ReadArtifact(manifestBytes, bindingBytes)
	if err != nil {
		t.Fatalf("ReadArtifact: %v", err)
	}
	_, _, activeBytes := planner.ArtifactWeightSummary(art)
	m, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	est, pPlan := planner.EstimateMachineWithPlan(art, m, nil, false)

	// When both wo_a and experts are lowered call sites, all weights & scales are claimed cleanly.
	loweredTree := &planpb.ModelTree{
		Model: "test/fp8-moe",
		Segments: []*planpb.Segment{{
			Name: "submod_0",
			Run:  planpb.SegmentRun_SEGMENT_RUN_CAPTURED,
			CallSites: []*planpb.CallSite{
				{Node: "wo_a_0", Op: "vxpu::fp8_linear", Site: "model.layers.0.attn.wo_a", Body: "triton_fp8"},
				{Node: "experts_0", Op: "vxpu::int4_moe", Site: "model.layers.0.mlp.experts", Body: "triton_moe"},
			},
		}},
	}
	explain := buildExplainTree(explainTreeInput{
		Model:        "test/fp8-moe",
		Machine:      "g2-standard-8",
		Estimate:     est,
		TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
		Tree:         loweredTree,
		ManifestJSON: string(manifestBytes),
		BindingJSON:  string(bindingBytes),
		CostModel:    pPlan.CostModel,
		HasCostModel: true,
	})
	assertExplainTreeRollupInvariant(t, explain, est.GetMsPerToken(), activeBytes)
	if explain.GetDerivation() != pb.ExplainDerivation_EXPLAIN_DERIVATION_LOWERED_CALL_SITES {
		t.Errorf("Derivation = %v, want LOWERED_CALL_SITES (all weights and scales must be claimed)", explain.GetDerivation())
	}

	// When derived purely from manifest (0 call sites), the four stacked expert entries fold into 1 op leaf.
	manifestOnlyTree := &planpb.ModelTree{
		Model:    "test/fp8-moe",
		Segments: []*planpb.Segment{{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED}},
	}
	manifestExplain := buildExplainTree(explainTreeInput{
		Model:        "test/fp8-moe",
		Machine:      "g2-standard-8",
		Estimate:     est,
		TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
		Tree:         manifestOnlyTree,
		ManifestJSON: string(manifestBytes),
		BindingJSON:  string(bindingBytes),
		CostModel:    pPlan.CostModel,
		HasCostModel: true,
	})
	assertExplainTreeRollupInvariant(t, manifestExplain, est.GetMsPerToken(), activeBytes)
	layer0 := manifestExplain.GetRoot().GetChildren()[0].GetChildren()[0]
	for _, sb := range layer0.GetChildren() {
		if sb.GetLabel() == "MLP / MoE" {
			if len(sb.GetChildren()) != 1 || sb.GetChildren()[0].GetLabel() != "experts" {
				t.Errorf("expected 1 collapsed experts op in MLP / MoE, got %d ops (%+v)", len(sb.GetChildren()), sb.GetChildren())
			}
		}
		if sb.GetLabel() == "Self-Attention" {
			if len(sb.GetChildren()) != 1 || sb.GetChildren()[0].GetLabel() != "wo_a" {
				t.Errorf("expected 1 collapsed wo_a op in Self-Attention, got %d ops (%+v)", len(sb.GetChildren()), sb.GetChildren())
			}
		}
	}
}

func TestExplainTree_LayerScopedFusedNormAndSinkhorn(t *testing.T) {
	bound := map[string]any{}
	for l := range 2 {
		p := fmt.Sprintf("model.layers.%d", l)
		bound[p+".input_layernorm.weight"] = map[string]any{"length": 4_096, "dtype": "BF16"}
		bound[p+".post_attention_layernorm.weight"] = map[string]any{"length": 4_096, "dtype": "BF16"}
		bound[p+".self_attn.q_proj.weight"] = map[string]any{"length": 1_000_000, "dtype": "BF16"}
	}
	manifestBytes, err := json.Marshal(map[string]any{
		"config":  map[string]any{"num_hidden_layers": 2},
		"tensors": map[string]any{},
	})
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	bindingBytes, err := json.Marshal(map[string]any{"bound": bound})
	if err != nil {
		t.Fatalf("marshal binding: %v", err)
	}

	art, err := planner.ReadArtifact(manifestBytes, bindingBytes)
	if err != nil {
		t.Fatalf("ReadArtifact: %v", err)
	}
	_, _, activeBytes := planner.ArtifactWeightSummary(art)
	m, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	est, pPlan := planner.EstimateMachineWithPlan(art, m, nil, false)

	// Layer 0 uses module-scoped rmsnorm for input_layernorm and layer-scoped fused_add_rmsnorm for post_attention_layernorm.
	// Layer 1 uses two layer-scoped fused_add_rmsnorm calls plus a layer-scoped hc_sinkhorn call.
	modelTree := &planpb.ModelTree{
		Model: "test/layer-scoped-norms",
		Segments: []*planpb.Segment{{
			Name: "submod_0",
			Run:  planpb.SegmentRun_SEGMENT_RUN_CAPTURED,
			CallSites: []*planpb.CallSite{
				{Node: "rmsnorm_0", Op: "vxpu::rmsnorm", Site: "model.layers.0.input_layernorm", Body: "triton_norm"},
				{Node: "q_0", Op: "vxpu::int4_linear", Site: "model.layers.0.self_attn.q_proj", Body: "triton_gemv"},
				{Node: "fused_norm_0", Op: "vxpu::fused_add_rmsnorm", Site: "model.layers.0", Body: "gpu_triton"},
				{Node: "fused_norm_1a", Op: "vxpu::fused_add_rmsnorm", Site: "model.layers.1", Body: "gpu_triton"},
				{Node: "sinkhorn_1", Op: "vxpu::hc_sinkhorn", Site: "model.layers.1", Body: "gpu-triton"},
				{Node: "q_1", Op: "vxpu::int4_linear", Site: "model.layers.1.self_attn.q_proj", Body: "triton_gemv"},
				{Node: "fused_norm_1b", Op: "vxpu::fused_add_rmsnorm", Site: "model.layers.1", Body: "gpu_triton"},
			},
		}},
	}

	explain := buildExplainTree(explainTreeInput{
		Model:        "test/layer-scoped-norms",
		Machine:      "g2-standard-8",
		Estimate:     est,
		TimingParts:  buildTimingParts(pPlan.Prediction.Parts),
		Tree:         modelTree,
		ManifestJSON: string(manifestBytes),
		BindingJSON:  string(bindingBytes),
		CostModel:    pPlan.CostModel,
		HasCostModel: true,
	})
	assertExplainTreeRollupInvariant(t, explain, est.GetMsPerToken(), activeBytes)
	if explain.GetDerivation() != pb.ExplainDerivation_EXPLAIN_DERIVATION_LOWERED_CALL_SITES {
		t.Errorf("Derivation = %v, want LOWERED_CALL_SITES (all layer norm weights must be claimed)", explain.GetDerivation())
	}

	seg := explain.GetRoot().GetChildren()[0]
	for _, layer := range seg.GetChildren() {
		for _, sb := range layer.GetChildren() {
			if sb.GetLabel() == "Other" {
				t.Errorf("layer %q has unexpected Other sub-block: %+v", layer.GetLabel(), sb.GetChildren())
			}
			if sb.GetLabel() == "Norm / Residual" {
				for _, op := range sb.GetChildren() {
					if op.GetOp() == "vxpu::fused_add_rmsnorm" && op.GetActiveBytes() != 4_096 {
						t.Errorf("layer %q fused_add_rmsnorm (%s) ActiveBytes = %d, want 4096", layer.GetLabel(), op.GetDetail(), op.GetActiveBytes())
					}
				}
			}
		}
	}
}

func TestExplainTree_StaticMergePreservesManifestExplainTree(t *testing.T) {
	manifestJSON, bindingJSON, gemmaTree := buildGemma4Fixture(t)
	gemmaPlan := &planpb.PlanFile{
		Goal:     planpb.PlanGoal_PLAN_GOAL_SPEED,
		PlanHash: "gemma4-observed-h100-hash",
		Programs: []*planpb.Program{{
			Name:     "decode",
			Segments: gemmaTree.GetSegments(),
		}},
	}

	// Snapshot A: L4 export containing manifest-derived ExplainTrees for every catalog machine (including a3-highgpu-8g).
	siteL4 := filepath.Join(t.TempDir(), "site-l4")
	sL4, _ := newTestMgmtServer(t)
	l4, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup(g2-standard-8): %v", err)
	}
	sL4.executors["10.0.0.1:8080"] = executorInfo{Endpoint: "10.0.0.1:8080", Probe: machines.ProbeOf(l4), Machine: l4}
	sL4.registeredModels["google/gemma-4-E4B-it"] = modelRef{Model: "google/gemma-4-E4B-it", Commit: "11112222", Artifact: "vxpu-gemma4:bench"}
	sL4.keyModel["inst-gemma-l4"] = sL4.registeredModels["google/gemma-4-E4B-it"]
	sL4.reconciler.instances.Store("inst-gemma-l4", &instanceState{
		desired: &InstanceDesired{
			Key: "inst-gemma-l4", Model: "google/gemma-4-E4B-it", Generation: 1,
			Request: &pb.LoadModelRequest{ManifestJson: manifestJSON, BindingJson: bindingJSON},
		},
		status:   InstanceStatus{Phase: InstancePhasePassed, ObservedGeneration: 1, PlanHash: "gemma4-l4-hash"},
		endpoint: "10.0.0.1:8080",
		plan:     gemmaPlan,
	})
	if err := sL4.ExportStaticSite(siteL4, &pb.StaticSnapshotMetadata{
		CapturedAtRfc3339: "2026-12-05T11:00:00Z", Source: "vxpu-bench", Hardware: "gpu:nvidia l4",
	}); err != nil {
		t.Fatalf("ExportStaticSite(L4): %v", err)
	}

	// Snapshot B: Legacy H100 snapshot with an observed Gemma 4 instance (0 call sites) and no models/*/plans directory.
	siteLegacyH100 := filepath.Join(t.TempDir(), "site-h100-legacy")
	sH100, _ := newTestMgmtServer(t)
	h100, err := machines.Lookup("a3-highgpu-8g")
	if err != nil {
		t.Fatalf("machines.Lookup(a3-highgpu-8g): %v", err)
	}
	sH100.executors["10.0.0.2:8080"] = executorInfo{Endpoint: "10.0.0.2:8080", Probe: machines.ProbeOf(h100), Machine: h100}
	sH100.registeredModels["google/gemma-4-E4B-it"] = modelRef{Model: "google/gemma-4-E4B-it", Commit: "11112222", Artifact: "vxpu-gemma4:bench"}
	sH100.keyModel["inst-gemma-h100"] = sH100.registeredModels["google/gemma-4-E4B-it"]
	sH100.reconciler.instances.Store("inst-gemma-h100", &instanceState{
		desired: &InstanceDesired{
			Key: "inst-gemma-h100", Model: "google/gemma-4-E4B-it", Generation: 1,
			Request: &pb.LoadModelRequest{ManifestJson: manifestJSON, BindingJson: bindingJSON},
		},
		status:   InstanceStatus{Phase: InstancePhasePassed, ObservedGeneration: 1, PlanHash: gemmaPlan.PlanHash},
		endpoint: "10.0.0.2:8080",
		plan:     gemmaPlan,
	})
	if err := sH100.ExportStaticSite(siteLegacyH100, &pb.StaticSnapshotMetadata{
		CapturedAtRfc3339: "2026-12-05T12:00:00Z", Source: "vxpu-bench", Hardware: "gpu:nvidia h100 80gb",
	}); err != nil {
		t.Fatalf("ExportStaticSite(H100): %v", err)
	}
	slug := ModelSlug("google/gemma-4-E4B-it")
	if err := os.RemoveAll(filepath.Join(siteLegacyH100, "models", slug, "plans")); err != nil {
		t.Fatalf("RemoveAll legacy plans dir: %v", err)
	}

	mergedDir := filepath.Join(t.TempDir(), "merged")
	if err := MergeStaticSiteDirs(mergedDir, siteL4, siteLegacyH100); err != nil {
		t.Fatalf("MergeStaticSiteDirs: %v", err)
	}

	h100Plan := readProtoJSONFile[pb.ModelHardwarePlan](t, filepath.Join(mergedDir, "models", slug, "plans", "a3-highgpu-8g", "plan.json"))
	if h100Plan.GetInstanceKey() != "inst-gemma-h100" {
		t.Fatalf("merged H100 InstanceKey = %q, want inst-gemma-h100", h100Plan.GetInstanceKey())
	}
	et := h100Plan.GetExplainTree()
	if et == nil || et.GetLayerCount() != 15 || et.GetCollapsedGroupCount() != 6 {
		t.Fatalf("expected manifest-derived Gemma 4 ExplainTree to be preserved across legacy merge, got %+v", et)
	}
	if et.GetDerivation() != pb.ExplainDerivation_EXPLAIN_DERIVATION_MANIFEST_WEIGHTS {
		t.Errorf("Derivation = %v, want MANIFEST_WEIGHTS", et.GetDerivation())
	}
	assertExplainTreeRollupInvariant(t, et, h100Plan.GetEstimate().GetMsPerToken(), h100Plan.GetActiveDecodeBytes())
}
