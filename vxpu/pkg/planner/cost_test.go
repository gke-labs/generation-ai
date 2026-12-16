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
	"encoding/json"
	"math"
	"strings"
	"testing"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

// heldPlacement holds the first n[g] experts of every layer on GPU g;
// with flat counts, that is n[g]/384 of each layer's selections.
func heldPlacement(n ...int) string {
	var gpus []map[string]any
	start := 0
	for _, k := range n {
		layers := map[string][]int{}
		for layer := range 40 {
			for e := start; e < start+k; e++ {
				layers[itoa(layer)] = append(layers[itoa(layer)], e)
			}
		}
		gpus = append(gpus, map[string]any{"layers": layers})
		start += k
	}
	data, _ := json.Marshal(map[string]any{"gpus": gpus})
	return string(data)
}

func itoa(i int) string { b, _ := json.Marshal(i); return string(b) }

func flatCounts() map[int]map[int]int64 {
	counts := map[int]map[int]int64{}
	for layer := range 40 {
		counts[layer] = map[int]int64{}
		for e := range 384 {
			counts[layer][e] = 1
		}
	}
	return counts
}

// TestPredict_HeroRun: the model against what the hero run measured
// (DeepSeek-V4.1-Flash on a g4-standard-96, #377-#381): the step graph
// with every expert on the CPU, with 68 GB of experts on GPU0 (71% of the
// selections), with 163 GB on both GPUs (71% + 21%), and node by node.
func TestPredict_HeroRun(t *testing.T) {
	a := deepseek()
	a.DecodeFP8Bytes, a.DecodeOtherBytes, a.TopK, a.EngramLayers = 6_836_715_520, 1_686_144_448, 6, 2
	g4 := &pb.Probe{Device: "cuda", Gpu: "NVIDIA RTX PRO 6000", GpuMemoryBytes: 102_005_473_280, GpuCount: 2}
	graph := map[string]string{"VXPU_STEP_GRAPH": "1"}
	for _, c := range []struct {
		name     string
		switches map[string]string
		measured float64
	}{
		{"step graph, experts on the CPU", graph, 35.9},
		{"node by node, experts on the CPU", map[string]string{}, 47.3},
		{"step graph, 68 GB on GPU0", map[string]string{"VXPU_STEP_GRAPH": "1", "VXPU_GPU_EXPERTS": heldPlacement(273)}, 26.4},
		{"step graph, 163 GB on both GPUs", map[string]string{"VXPU_STEP_GRAPH": "1", "VXPU_GPU_EXPERTS": heldPlacement(273, 81)}, 26.6},
		{"node by node, 163 GB on both GPUs", map[string]string{"VXPU_GPU_EXPERTS": heldPlacement(273, 81)}, 33.45},
	} {
		pr := Predict(a, Plan{Switches: c.switches}, g4, nil, flatCounts())
		t.Logf("%s: predicted %.1f ms/token, measured %.1f", c.name, pr.MsPerToken, c.measured)
		if off := math.Abs(pr.MsPerToken-c.measured) / c.measured; off > 0.10 {
			t.Errorf("%s: predicted %.1f ms/token (%v), measured %.1f: off by %.0f%%", c.name, pr.MsPerToken, pr.Parts, c.measured, 100*off)
		}
	}
}

// TestPredict_L4Run: the model against the L4 run (#409): DeepSeek on a
// g2-standard-24 (two L4s) in the step graph, its own layers 0-8 with
// their hottest experts on the L4s (a ~75% share of their selections,
// most on the second GPU), layers 9-35 and 36-39 on two c3d-standard-60
// node servers. Measured 119.9 ms/token over 10 prompts.
func TestPredict_L4Run(t *testing.T) {
	a := deepseek()
	a.DecodeFP8Bytes, a.DecodeOtherBytes, a.TopK, a.EngramLayers = 6_836_715_520, 1_686_144_448, 6, 2
	g2 := &pb.Probe{Device: "cuda", Gpu: "NVIDIA L4", GpuMemoryBytes: 23_659_151_360, GpuCount: 2, RamBytes: 101e9}
	c3d := pb.Probe{Device: "cpu", Cpu: "AMD EPYC 9B14", CpuThreads: 60, RamBytes: 253e9}
	gpus := []map[string]any{{"layers": map[string][]int{}}, {"layers": map[string][]int{}}}
	counts := map[int]map[int]int64{}
	for layer := range 9 {
		counts[layer] = map[int]int64{}
		for e := range 384 {
			counts[layer][e] = 1
		}
		for e := range 91 { // held: 10x the traffic of the rest, 91 x 10 / (91 x 10 + 293) = 76%
			counts[layer][e] = 10
			g := 1
			if e < 2 {
				g = 0
			}
			gpus[g]["layers"].(map[string][]int)[itoa(layer)] = append(gpus[g]["layers"].(map[string][]int)[itoa(layer)], e)
		}
	}
	placement, err := json.Marshal(map[string]any{"gpus": gpus})
	if err != nil {
		t.Fatal(err)
	}
	remote := map[string][]int{"10.0.0.2:50051": {}, "10.0.0.3:50051": {}}
	for layer := 9; layer < 40; layer++ {
		addr := "10.0.0.2:50051"
		if layer >= 36 {
			addr = "10.0.0.3:50051"
		}
		remote[addr] = append(remote[addr], layer)
	}
	plan := Plan{Switches: map[string]string{"VXPU_STEP_GRAPH": "1", "VXPU_GPU_EXPERTS": string(placement)}, ExpertExecutors: remote}
	pr := Predict(a, plan, g2, map[string]*pb.Probe{"10.0.0.2:50051": &c3d, "10.0.0.3:50051": &c3d}, counts)
	t.Logf("predicted %.1f ms/token (%v), measured 119.9", pr.MsPerToken, pr.Parts)
	if off := math.Abs(pr.MsPerToken-119.9) / 119.9; off > 0.10 {
		t.Errorf("predicted %.1f ms/token (%v), measured 119.9: off by %.0f%%", pr.MsPerToken, pr.Parts, 100*off)
	}
}

func TestPredict_NotInTheCatalog(t *testing.T) {
	pr := Predict(deepseek(), Plan{}, &pb.Probe{Cpu: "Intel Xeon Platinum 8281"}, nil, nil)
	if pr.MsPerToken != 0 || len(pr.Basis) != 1 {
		t.Errorf("an unknown machine should not be predicted: %+v", pr)
	}
}

// TestPredict_ExecutorWithoutAGPU: an executor that sees no GPU runs
// everything on its CPU, even on a machine the catalog lists with GPUs,
// and a placement of GPU experts (a registered plan's) does not apply.
// The placement on a CPU machine panicked the router.
func TestPredict_ExecutorWithoutAGPU(t *testing.T) {
	g4cpu := pb.Probe{Device: "cpu", Cpu: "AMD EPYC 9B45 (Turin)", CpuThreads: 96, RamBytes: 360 << 30}
	c3d := pb.Probe{Device: "cpu", Cpu: "AMD EPYC 9B14", CpuThreads: 60, RamBytes: 240 << 30}
	held := Plan{Switches: map[string]string{"VXPU_STEP_GRAPH": "1", "VXPU_GPU_EXPERTS": heldPlacement(100)}}
	a := deepseek()
	a.TopK, a.DecodeFP8Bytes = 6, 6_836_715_520
	for _, probe := range []*pb.Probe{&g4cpu, &c3d} {
		pr := Predict(a, held, probe, nil, flatCounts())
		if !strings.Contains(strings.Join(pr.Basis, "\n"), "on the CPU") {
			t.Errorf("%s: dense priced off the CPU: %v", probe.Cpu, pr.Basis)
		}
		if pr.Parts["experts local"] == 0 {
			t.Errorf("%s: no expert time: %v", probe.Cpu, pr.Basis)
		}
	}
}

// TestPredict_DenseModel: a model with no routed experts is predicted too.
func TestPredict_DenseModel(t *testing.T) {
	probe := pb.Probe{Device: "cuda", Gpu: "NVIDIA L4", GpuMemoryBytes: 23_580_000_000, GpuCount: 2, RamBytes: 96e9}
	p := Choose(Artifact{DenseBytes: 16e9, DecodeOtherBytes: 16e9, Experts: map[int]Layer{}}, &probe, nil, nil, nil)
	if p.Prediction.MsPerToken <= 0 {
		t.Errorf("no prediction for a dense model: %+v", p.Prediction)
	}
	basis := strings.Join(p.Prediction.Basis, "\n")
	if strings.Contains(basis, "fp8") {
		t.Errorf("non-fp8 model basis should not mention fp8: %v", p.Prediction.Basis)
	}
	if strings.Contains(basis, "experts:") {
		t.Errorf("model without external experts should not emit external expert basis: %v", p.Prediction.Basis)
	}

	fp8Plan := Choose(Artifact{DenseBytes: 16e9, DecodeFP8Bytes: 8e9, DecodeOtherBytes: 8e9, Experts: map[int]Layer{}}, &probe, nil, nil, nil)
	if !strings.Contains(strings.Join(fp8Plan.Prediction.Basis, "\n"), "fp8 weights read as they are") {
		t.Errorf("fp8 model basis should mention fp8 weights: %v", fp8Plan.Prediction.Basis)
	}
}

func TestPredictWithCostModel_HybridGPUCPUDeviceLabel(t *testing.T) {
	probe := &pb.Probe{
		Device:         "cuda",
		Gpu:            "NVIDIA RTX PRO 6000",
		GpuMemoryBytes: 102_005_473_280,
		GpuCount:       2,
	}
	p := Plan{Switches: map[string]string{"VXPU_STEP_GRAPH": "1", "VXPU_GPU_EXPERTS": heldPlacement(100)}}
	a := deepseek()
	a.TopK, a.DecodeFP8Bytes = 6, 6_836_715_520
	_, cm := PredictWithCostModel(a, p, probe, nil, flatCounts())
	cost, ok := cm.LayerExperts[1]
	if !ok || !cost.OnGPU {
		t.Fatalf("expected layer 1 to have GPU-held expert cost, got %+v (ok=%v)", cost, ok)
	}
	if strings.Contains(cost.Device, "+ CPU (") {
		t.Errorf("hybrid device label %q should not nest CPU (...)", cost.Device)
	}
	if !strings.HasPrefix(cost.Device, "GPU+CPU (") {
		t.Errorf("hybrid device label = %q, want GPU+CPU (...) prefix", cost.Device)
	}
}

func TestPredict_TPUHBMAndBF16Roofline(t *testing.T) {
	v5e, err := machines.Lookup("ct5lp-hightpu-1t")
	if err != nil {
		t.Fatalf("Lookup(ct5lp-hightpu-1t): %v", err)
	}
	v6e, err := machines.Lookup("ct6e-standard-1t")
	if err != nil {
		t.Fatalf("Lookup(ct6e-standard-1t): %v", err)
	}
	// 10 GB BF16 dense model.
	model := Artifact{
		DenseBytes:       10e9,
		DecodeOtherBytes: 10e9,
		Experts:          map[int]Layer{},
	}

	v5eProbe := machines.ProbeOf(v5e)
	v6eProbe := machines.ProbeOf(v6e)
	v5ePlan := Choose(model, v5eProbe, nil, nil, nil)
	v6ePlan := Choose(model, v6eProbe, nil, nil, nil)
	v5ePred, v5eCM := PredictWithCostModel(model, v5ePlan, v5eProbe, nil, nil)
	v6ePred, v6eCM := PredictWithCostModel(model, v6ePlan, v6eProbe, nil, nil)

	if !v5eCM.IsTPU || !v6eCM.IsTPU {
		t.Fatalf("expected IsTPU=true for TPU machines, got v5e=%v v6e=%v", v5eCM.IsTPU, v6eCM.IsTPU)
	}
	if v5eCM.DenseBF16FLOPS <= 0 || v6eCM.DenseBF16FLOPS <= v5eCM.DenseBF16FLOPS {
		t.Errorf("DenseBF16FLOPS v5e=%g v6e=%g: expected 0 < v5e < v6e", v5eCM.DenseBF16FLOPS, v6eCM.DenseBF16FLOPS)
	}
	if v5ePred.Parts["segments"] != 0 || v6ePred.Parts["segments"] != 0 {
		t.Errorf("TPU compiled decode must not add CUDA segment launch overhead: v5e=%v v6e=%v",
			v5ePred.Parts["segments"], v6ePred.Parts["segments"])
	}
	if v6ePred.MsPerToken <= 0 || v6ePred.MsPerToken >= v5ePred.MsPerToken {
		t.Errorf("expected 0 < v6e (%.3f ms) < v5e (%.3f ms)", v6ePred.MsPerToken, v5ePred.MsPerToken)
	}
	if !strings.Contains(strings.Join(v6ePred.Basis, "\n"), "BF16 peak") {
		t.Errorf("v6e decode basis should cite HBM and BF16 peak: %v", v6ePred.Basis)
	}

	// Indexed TPU/XLA device strings (such as "xla:0" from vxpu.server) must
	// never emit CUDA-only VXPU_GPU_EXPERTS even when expert counts exist.
	moeModel := Artifact{
		DenseBytes:       4e9,
		DecodeOtherBytes: 4e9,
		TopK:             2,
		Experts:          map[int]Layer{0: {Experts: 8, BytesPerExpert: 100e6}},
	}
	xlaProbe := machines.ProbeOf(v6e)
	xlaProbe.Device = "xla:0"
	counts := map[int]map[int]int64{0: {0: 100, 1: 50}}
	xlaPlan := Choose(moeModel, xlaProbe, nil, counts, nil)
	if _, ok := xlaPlan.Switches["VXPU_GPU_EXPERTS"]; ok {
		t.Errorf("xla:0 TPU probe must not emit VXPU_GPU_EXPERTS: %v", xlaPlan.Switches)
	}
}

func TestPredict_MultiChipTPUICICollectiveCost(t *testing.T) {
	v5e4, err := machines.Lookup("ct5lp-hightpu-4t")
	if err != nil {
		t.Fatalf("Lookup(ct5lp-hightpu-4t): %v", err)
	}
	v6e4, err := machines.Lookup("ct6e-standard-4t")
	if err != nil {
		t.Fatalf("Lookup(ct6e-standard-4t): %v", err)
	}
	v6e8, err := machines.Lookup("ct6e-standard-8t")
	if err != nil {
		t.Fatalf("Lookup(ct6e-standard-8t): %v", err)
	}

	// Verify ring collective ordering: all_reduce > all_gather, 2x ICI bandwidth on v6e beats v5e, 8-way > 4-way latency.
	arV5 := iciAllReduceMs(1<<20, 4, v5e4.Interconnect)
	agV5 := iciAllGatherMs(1<<20, 4, v5e4.Interconnect)
	arV6 := iciAllReduceMs(1<<20, 4, v6e4.Interconnect)
	arV6_8 := iciAllReduceMs(1<<20, 8, v6e8.Interconnect)
	if !(arV5 > agV5 && arV5 > arV6 && arV6_8 > arV6) {
		t.Errorf("unexpected ICI collective ordering: arV5=%.4f agV5=%.4f arV6=%.4f arV6_8=%.4f", arV5, agV5, arV6, arV6_8)
	}

	// 32 GB dense model (exceeds 1-chip v5e 16 GiB and 1-chip v6e 32 GiB budgets).
	model30B := Artifact{
		DenseBytes:       32e9,
		DecodeOtherBytes: 32e9,
		NumLayers:        48,
		HiddenSize:       4096,
		VocabSize:        151936,
		Experts:          map[int]Layer{},
	}

	pV5_4 := Choose(model30B, machines.ProbeOf(v5e4), nil, nil, nil)
	pV6_4 := Choose(model30B, machines.ProbeOf(v6e4), nil, nil, nil)
	pV6_8 := Choose(model30B, machines.ProbeOf(v6e8), nil, nil, nil)

	for _, tc := range []struct {
		name string
		plan Plan
		tp   int32
		topo string
	}{
		{"ct5lp-hightpu-4t", pV5_4, 4, "2x2"},
		{"ct6e-standard-4t", pV6_4, 4, "2x2"},
		{"ct6e-standard-8t", pV6_8, 8, "2x4"},
	} {
		sp := tc.plan.Sharding
		if sp == nil || sp.Strategy != planpb.ShardingStrategy_SHARDING_STRATEGY_TENSOR_PARALLEL {
			t.Fatalf("%s: expected tensor-parallel ShardingPlan, got %+v", tc.name, sp)
		}
		if sp.ChipCount != tc.tp || sp.TensorParallelDegree != tc.tp || sp.Topology != tc.topo || len(sp.TensorRules) == 0 {
			t.Errorf("%s: unexpected ShardingPlan: %+v", tc.name, sp)
		}
		var sawStaticKV, sawPagedKV bool
		for _, r := range sp.TensorRules {
			if r.Pattern == "key_cache_*" {
				sawStaticKV = true
			}
			if r.Pattern == "k_pool" {
				sawPagedKV = true
			}
		}
		if !sawStaticKV || !sawPagedKV {
			t.Errorf("%s: expected static and paged KV cache sharding rules, got %+v", tc.name, sp.TensorRules)
		}
		if tc.plan.Prediction.Parts["ici"] <= 0 || tc.plan.CostModel.ICICollectiveMs != tc.plan.Prediction.Parts["ici"] {
			t.Errorf("%s: expected positive ICI cost matching CostModel, parts=%v cm=%+v", tc.name, tc.plan.Prediction.Parts, tc.plan.CostModel)
		}
		if tc.plan.CostModel.TensorParallelDegree != int(tc.tp) {
			t.Errorf("%s: CostModel.TensorParallelDegree = %d, want %d", tc.name, tc.plan.CostModel.TensorParallelDegree, tc.tp)
		}
	}

	if !(pV6_8.Prediction.MsPerToken < pV6_4.Prediction.MsPerToken && pV6_4.Prediction.MsPerToken < pV5_4.Prediction.MsPerToken) {
		t.Errorf("expected 8x v6e (%.2f ms) < 4x v6e (%.2f ms) < 4x v5e (%.2f ms)",
			pV6_8.Prediction.MsPerToken, pV6_4.Prediction.MsPerToken, pV5_4.Prediction.MsPerToken)
	}

	// Tiny model where ICI collective latency outweighs 4x HBM speedup stays unsharded.
	tiny := Artifact{
		DenseBytes:       50e6,
		DecodeOtherBytes: 50e6,
		NumLayers:        32,
		HiddenSize:       4096,
		Experts:          map[int]Layer{},
	}
	if sp := PlanTPUSharding(tiny, v6e4); sp != nil {
		t.Errorf("tiny model should stay unsharded on ct6e-standard-4t, got %+v", sp)
	}

	// KV head divisibility: 4 KV heads cannot split 8-way, so 8-chip host picks 4-way TP with [2, 4] data/model mesh.
	gqa4 := model30B
	gqa4.NumAttentionHeads = 32
	gqa4.NumKeyValueHeads = 4
	spGQA := PlanTPUSharding(gqa4, v6e8)
	if spGQA == nil || spGQA.TensorParallelDegree != 4 || len(spGQA.MeshShape) != 2 || spGQA.MeshShape[0] != 2 || spGQA.MeshShape[1] != 4 {
		t.Errorf("expected 4-way TP with [2,4] mesh for 4 KV heads on 8x v6e, got %+v", spGQA)
	}

	// When weights exceed 4 chips' HBM and 8-way TP violates KV head divisibility, host must be marked infeasible.
	gqa4Huge := gqa4
	gqa4Huge.DenseBytes, gqa4Huge.DecodeOtherBytes = 150e9, 150e9
	if est := EstimateMachine(gqa4Huge, v6e8, nil, false); est.Fits {
		t.Errorf("expected 150 GB model with 4 KV heads to be infeasible on 8x v6e: %+v", est)
	}

	// PredictWithCostModel must clamp TensorParallelDegree to m.GPUCount.
	oversized := Plan{Sharding: &planpb.ShardingPlan{
		Strategy:             planpb.ShardingStrategy_SHARDING_STRATEGY_TENSOR_PARALLEL,
		ChipCount:            16,
		TensorParallelDegree: 16,
	}}
	_, clampedCM := PredictWithCostModel(model30B, oversized, machines.ProbeOf(v6e4), nil, nil)
	if clampedCM.TensorParallelDegree != v6e4.GPUCount {
		t.Errorf("TensorParallelDegree = %d, want clamped to %d", clampedCM.TensorParallelDegree, v6e4.GPUCount)
	}

	// Non-zero StepTokens (from --draft verify artifacts) must not inflate per-token ICI cost.
	draftModel := model30B
	draftModel.StepTokens = 8
	pDraft := Choose(draftModel, machines.ProbeOf(v6e4), nil, nil, nil)
	if pDraft.CostModel.ICICollectiveMs != pV6_4.CostModel.ICICollectiveMs {
		t.Errorf("StepTokens=8 changed ICICollectiveMs: got %.6f, want %.6f",
			pDraft.CostModel.ICICollectiveMs, pV6_4.CostModel.ICICollectiveMs)
	}
}
