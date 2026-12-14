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
	"fmt"
	"strings"
	"testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

func TestEstimateCatalog_StackedMoEModel(t *testing.T) {
	// Representative ~16.5 GB stacked MoE model (similar to Qwen3-30B-A3B-GPTQ-Int4):
	// 1.5 GB dense bound weights (plus 0.5 GB embed), 14.5 GB stacked across 16 expert parts
	// with top-2 active, plus a 1 GB concatenated dense tensor (stack: false) that must not
	// be divided by the expert count.
	var tensors, parts []string
	const numExperts = 16
	const expertBytes = 900_000_000
	for i := range numExperts {
		tensors = append(tensors, fmt.Sprintf(`"e%d":{"length":%d}`, i, expertBytes))
		parts = append(parts, fmt.Sprintf(`["e%d"]`, i))
	}
	tensors = append(tensors, `"q_shard0":{"length":300000000}`, `"q_shard1":{"length":300000000}`)
	manifest := []byte(fmt.Sprintf(`{"config":{"num_experts_per_tok":2},"tensors":{%s}}`, strings.Join(tensors, ",")))
	binding := []byte(fmt.Sprintf(`{
		"bound": {
			"model.embed_tokens.weight": {"length": 500000000, "dtype": "BF16"},
			"model.layers.0.self_attn.weight": {"length": 1000000000, "dtype": "BF16"}
		},
		"stacked": {
			"model.layers.0.mlp.experts": {"parts": [%s], "stack": true},
			"model.layers.0.self_attn.q_proj": {"parts": [["q_shard0", "q_shard1"]], "stack": false}
		}
	}`, strings.Join(parts, ",")))

	a, err := ReadArtifact(manifest, binding)
	if err != nil {
		t.Fatalf("ReadArtifact: %v", err)
	}
	dense, experts, active := ArtifactWeightSummary(a)
	wantDense := int64(500_000_000 + 1_000_000_000 + numExperts*expertBytes + 600_000_000)
	if dense != wantDense {
		t.Fatalf("dense = %d, want %d", dense, wantDense)
	}
	if experts != 0 {
		t.Fatalf("experts = %d, want 0", experts)
	}
	// Concatenated dense tensor (stack: false) is read whole; stacked experts scale by 2/16.
	wantActive := int64(1_000_000_000) + int64(600_000_000) + int64(numExperts*expertBytes)*2/numExperts
	if active != wantActive {
		t.Fatalf("active = %d, want %d", active, wantActive)
	}

	ests := EstimateCatalog(a, "g2-standard-8", nil)
	if len(ests) != len(machines.Names()) {
		t.Fatalf("len(estimates) = %d, want %d", len(ests), len(machines.Names()))
	}

	byName := make(map[string]*pb.HardwareEstimate, len(ests))
	var gpuCount, cpuCount, currentCount int
	for _, e := range ests {
		byName[e.Machine] = e
		if e.IsGpu {
			gpuCount++
		} else {
			cpuCount++
		}
		if e.IsCurrent {
			currentCount++
		}
	}
	if gpuCount == 0 || cpuCount == 0 {
		t.Fatalf("expected both GPU and pure-CPU estimates, got gpu=%d cpu=%d", gpuCount, cpuCount)
	}
	if currentCount != 1 {
		t.Fatalf("expected exactly 1 current machine, got %d", currentCount)
	}

	// Single-L4 benchmark shape must fit, apply the step-graph hint (no segmentMs penalty),
	// be highlighted as current, and have pricing.
	l4 := byName["g2-standard-8"]
	if l4 == nil || !l4.Fits || !l4.IsCurrent || !l4.IsGpu {
		t.Fatalf("unexpected g2-standard-8 estimate: %+v", l4)
	}
	wantL4Ms := 1e3 * float64(wantActive) / 203e9
	if diff := l4.MsPerToken - wantL4Ms; diff < -1e-6 || diff > 1e-6 {
		t.Errorf("g2-standard-8 MsPerToken = %.4f, want %.4f (step-graph hint must omit segmentMs)", l4.MsPerToken, wantL4Ms)
	}
	if l4.OnDemandUsdPerHour <= 0 || l4.OnDemandUsdPerMillionTokens <= 0 {
		t.Errorf("g2-standard-8 missing pricing: %+v", l4)
	}
	if l4.PriceBasis != "" {
		t.Errorf("g2-standard-8 PriceBasis = %q, want empty for cloud pricing", l4.PriceBasis)
	}

	// Owned hardware (mac-m4-pro) must produce a non-zero effective hourly price,
	// $/1M tokens estimate, and owned price basis using the 3y + $0.20/kWh defaults.
	mac := byName["mac-m4-pro"]
	if mac == nil || !mac.Fits {
		t.Fatalf("expected mac-m4-pro to fit: %+v", mac)
	}
	if mac.OnDemandUsdPerHour <= 0 || mac.OnDemandUsdPerMillionTokens <= 0 {
		t.Errorf("mac-m4-pro missing effective pricing: %+v", mac)
	}
	if mac.SpotUsdPerHour != 0 || mac.SpotUsdPerMillionTokens != 0 {
		t.Errorf("mac-m4-pro should not have spot pricing: %+v", mac)
	}
	if !strings.Contains(mac.PriceBasis, "owned (3y") {
		t.Errorf("mac-m4-pro PriceBasis = %q, want owned basis", mac.PriceBasis)
	}

	// Custom pricing options update owned hardware while leaving cloud machines unchanged.
	customEsts := EstimateCatalog(a, "g2-standard-8", nil, machines.PricingOptions{
		LifetimeYears:        5,
		ElectricityUSDPerKWh: 0.10,
	})
	var customL4, customMac *pb.HardwareEstimate
	for _, e := range customEsts {
		switch e.Machine {
		case "g2-standard-8":
			customL4 = e
		case "mac-m4-pro":
			customMac = e
		}
	}
	if customL4 == nil || customL4.OnDemandUsdPerHour != l4.OnDemandUsdPerHour {
		t.Errorf("cloud g2-standard-8 price changed under custom options: got %+v, want %.4f", customL4, l4.OnDemandUsdPerHour)
	}
	if customMac == nil || customMac.OnDemandUsdPerHour >= mac.OnDemandUsdPerHour {
		t.Errorf("expected custom 5y/$0.10/kWh options to lower mac-m4-pro hourly cost: got %.4f, default %.4f",
			customMac.GetOnDemandUsdPerHour(), mac.OnDemandUsdPerHour)
	}
	if customMac.OnDemandUsdPerMillionTokens >= mac.OnDemandUsdPerMillionTokens {
		t.Errorf("expected custom options to lower mac-m4-pro $/1M tok: got %.4f, default %.4f",
			customMac.OnDemandUsdPerMillionTokens, mac.OnDemandUsdPerMillionTokens)
	}

	// T4 (15 GiB usable VRAM) cannot fit 16.5 GB of weights.
	t4 := byName["n1-standard-8-t4"]
	if t4 == nil || t4.Fits || t4.InfeasibleReason == "" {
		t.Fatalf("expected n1-standard-8-t4 to be infeasible with reason, got %+v", t4)
	}

	// Pure-CPU shapes must scale with core count: c3d-standard-180 > c3d-standard-60 > c3d-standard-16.
	c16, c60, c180 := byName["c3d-standard-16"], byName["c3d-standard-60"], byName["c3d-standard-180"]
	for _, cpu := range []*pb.HardwareEstimate{c16, c60, c180} {
		if cpu == nil || !cpu.Fits || cpu.IsGpu {
			t.Fatalf("expected pure-CPU machine to fit: %+v", cpu)
		}
		if cpu.TokensPerSec >= l4.TokensPerSec {
			t.Errorf("%s throughput (%.2f tok/s) should be lower than L4 (%.2f tok/s)", cpu.Machine, cpu.TokensPerSec, l4.TokensPerSec)
		}
	}
	if !(c180.TokensPerSec > c60.TokensPerSec && c60.TokensPerSec > c16.TokensPerSec) {
		t.Errorf("expected pure-CPU throughput to scale with cores: c180=%.2f c60=%.2f c16=%.2f",
			c180.TokensPerSec, c60.TokensPerSec, c16.TokensPerSec)
	}

	// Verify ordering: feasible fastest-first, infeasible last.
	seenInfeasible := false
	prevTok := 1e18
	for _, e := range ests {
		if !e.Fits {
			seenInfeasible = true
			continue
		}
		if seenInfeasible {
			t.Fatalf("feasible machine %s appeared after infeasible machine", e.Machine)
		}
		if e.TokensPerSec > prevTok+1e-6 {
			t.Errorf("estimates not sorted fastest-first: %s (%.2f) > prev (%.2f)", e.Machine, e.TokensPerSec, prevTok)
		}
		prevTok = e.TokensPerSec
	}
}

func TestEstimateCatalog_LargeMoERAMInfeasibility(t *testing.T) {
	// External-expert MoE model (~290 GB experts + 10 GB dense) fits only high-RAM machines.
	a := Artifact{
		DenseBytes:       10_000_000_000,
		DecodeFP8Bytes:   7_000_000_000,
		DecodeOtherBytes: 1_500_000_000,
		TopK:             6,
		Experts:          map[int]Layer{},
	}
	for i := range 40 {
		a.Experts[i] = Layer{Experts: 384, BytesPerExpert: 18_800_000}
	}

	ests := EstimateCatalog(a, "g4-standard-96", nil)
	byName := make(map[string]*pb.HardwareEstimate, len(ests))
	for _, e := range ests {
		byName[e.Machine] = e
	}
	if !byName["g4-standard-96"].Fits || !byName["g4-standard-96"].IsCurrent {
		t.Errorf("expected g4-standard-96 to fit and be current: %+v", byName["g4-standard-96"])
	}
	if !byName["c3d-standard-180"].Fits {
		t.Errorf("expected c3d-standard-180 (720 GiB RAM) to fit: %+v", byName["c3d-standard-180"])
	}
	if byName["g2-standard-8"].Fits || byName["g2-standard-8"].InfeasibleReason == "" {
		t.Errorf("expected g2-standard-8 to be infeasible due to RAM: %+v", byName["g2-standard-8"])
	}
	// On c3d-standard-16 (64 GiB RAM, 41.2 GB RAM budget), 10 GB dense fits so experts fail
	// against the remaining 31.2 GB budget, not the gross 41.2 GB budget.
	c16 := byName["c3d-standard-16"]
	if c16.Fits || !strings.Contains(c16.InfeasibleReason, "remaining RAM budget after 10.0 GB dense weights") {
		t.Errorf("unexpected c3d-standard-16 infeasible reason: %+v", c16)
	}

	// When dense weights alone overflow CPU RAM on an external-expert MoE model,
	// the reason must blame dense weights rather than experts.
	denseOverflow := Artifact{
		DenseBytes:       50_000_000_000,
		DecodeOtherBytes: 50_000_000_000,
		TopK:             2,
		Experts:          map[int]Layer{0: {Experts: 8, BytesPerExpert: 100_000_000}},
	}
	c16Machine, err := machines.Lookup("c3d-standard-16")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	est := EstimateMachine(denseOverflow, c16Machine, nil, false)
	if est.Fits || !strings.Contains(est.InfeasibleReason, "dense weights exceed") {
		t.Errorf("expected dense-weight overflow reason on c3d-standard-16, got %+v", est)
	}
}

func TestEstimateCatalog_TPUMachines(t *testing.T) {
	// 16 GB dense model exceeds TPU v5e's 16 GiB HBM * 0.85 budget (13.6 GiB)
	// but fits TPU v6e's 32 GiB HBM * 0.85 budget (27.2 GiB).
	mid := Artifact{
		DenseBytes:       16_000_000_000,
		DecodeOtherBytes: 16_000_000_000,
		Experts:          map[int]Layer{},
	}
	v5e, err := machines.Lookup("ct5lp-hightpu-1t")
	if err != nil {
		t.Fatalf("Lookup(ct5lp-hightpu-1t): %v", err)
	}
	v6e, err := machines.Lookup("ct6e-standard-1t")
	if err != nil {
		t.Fatalf("Lookup(ct6e-standard-1t): %v", err)
	}
	v5eEst, _ := EstimateMachineWithPlan(mid, v5e, nil, false)
	if v5eEst.Fits || !strings.Contains(v5eEst.InfeasibleReason, "per-TPU budget") {
		t.Errorf("expected ct5lp-hightpu-1t infeasible due to TPU HBM budget, got %+v", v5eEst)
	}
	v6eEst, v6ePlan := EstimateMachineWithPlan(mid, v6e, nil, false)
	if !v6eEst.Fits || v6eEst.TokensPerSec <= 0 {
		t.Fatalf("expected ct6e-standard-1t to fit 16 GB model, got %+v", v6eEst)
	}
	if _, hasCUDA := v6ePlan.Switches["VXPU_STEP_GRAPH"]; hasCUDA {
		t.Errorf("TPU plan must not emit CUDA-only VXPU_STEP_GRAPH switch: %v", v6ePlan.Switches)
	}
	if _, hasCUDA := v6ePlan.Switches["VXPU_GPU_EXPERTS"]; hasCUDA {
		t.Errorf("TPU plan must not emit CUDA-only VXPU_GPU_EXPERTS switch: %v", v6ePlan.Switches)
	}

	// An 8 GB dense model fits both v5e and v6e, with v6e faster due to higher HBM bandwidth.
	small := Artifact{
		DenseBytes:       8_000_000_000,
		DecodeOtherBytes: 8_000_000_000,
		Experts:          map[int]Layer{},
	}
	v5eSmall := EstimateMachine(small, v5e, nil, false)
	v6eSmall := EstimateMachine(small, v6e, nil, false)
	if !v5eSmall.Fits || !v6eSmall.Fits {
		t.Fatalf("expected both TPUs to fit 8 GB model: v5e=%+v v6e=%+v", v5eSmall, v6eSmall)
	}
	if v6eSmall.TokensPerSec <= v5eSmall.TokensPerSec {
		t.Errorf("expected ct6e-standard-1t (%.1f tok/s) > ct5lp-hightpu-1t (%.1f tok/s)",
			v6eSmall.TokensPerSec, v5eSmall.TokensPerSec)
	}

	// 32 GB dense model exceeds both 1-chip v5e (16 GiB) and 1-chip v6e (32 GiB * 0.85),
	// but fits 4-chip and 8-chip TPU hosts via multi-chip tensor sharding.
	large30B := Artifact{
		DenseBytes:       32_000_000_000,
		DecodeOtherBytes: 32_000_000_000,
		NumLayers:        48,
		HiddenSize:       4096,
		Experts:          map[int]Layer{},
	}
	ests := EstimateCatalog(large30B, "", nil)
	byName := make(map[string]*pb.HardwareEstimate, len(ests))
	for _, e := range ests {
		byName[e.Machine] = e
	}
	for _, single := range []string{"ct5lp-hightpu-1t", "ct6e-standard-1t"} {
		if byName[single].Fits || !strings.Contains(byName[single].InfeasibleReason, "per-TPU budget") {
			t.Errorf("%s should be infeasible for 32 GB model: %+v", single, byName[single])
		}
	}
	for _, multi := range []string{"ct5lp-hightpu-4t", "ct5lp-hightpu-8t", "ct6e-standard-4t", "ct6e-standard-8t"} {
		if !byName[multi].Fits || byName[multi].TokensPerSec <= 0 {
			t.Errorf("%s should fit 32 GB model via multi-chip TPU sharding: %+v", multi, byName[multi])
		}
	}
	if byName["ct6e-standard-8t"].TokensPerSec <= byName["ct6e-standard-4t"].TokensPerSec {
		t.Errorf("expected ct6e-standard-8t (%.1f tok/s) > ct6e-standard-4t (%.1f tok/s)",
			byName["ct6e-standard-8t"].TokensPerSec, byName["ct6e-standard-4t"].TokensPerSec)
	}

	// 150 GB model exceeds 4x v6e aggregate HBM (108.8 GiB) but fits 8x v6e (217.6 GiB).
	huge := Artifact{
		DenseBytes:       150_000_000_000,
		DecodeOtherBytes: 150_000_000_000,
		NumLayers:        64,
		HiddenSize:       8192,
		Experts:          map[int]Layer{},
	}
	v6e4, _ := machines.Lookup("ct6e-standard-4t")
	v6e8, _ := machines.Lookup("ct6e-standard-8t")
	est4 := EstimateMachine(huge, v6e4, nil, false)
	est8, plan8 := EstimateMachineWithPlan(huge, v6e8, nil, false)
	if est4.Fits || !strings.Contains(est4.InfeasibleReason, "aggregate TPU budget") {
		t.Errorf("ct6e-standard-4t should fail aggregate TPU budget for 150 GB model: %+v", est4)
	}
	if !est8.Fits || plan8.Sharding == nil || plan8.Sharding.TensorParallelDegree != 8 {
		t.Errorf("ct6e-standard-8t should fit 150 GB model with 8-way TP: est=%+v sharding=%+v", est8, plan8.Sharding)
	}

	// Candidates on a mixed 1-chip + 4-chip TPU fleet selects the 4-chip sharded layout.
	v5e4, _ := machines.Lookup("ct5lp-hightpu-4t")
	cands := Candidates(large30B, []Node{
		{Name: "tpu-1", Probe: machines.ProbeOf(v5e)},
		{Name: "tpu-4", Probe: machines.ProbeOf(v5e4)},
	}, nil)
	if len(cands) != 2 || cands[0].Infeasible != "" || cands[0].Placements[0].Machine != "ct5lp-hightpu-4t" {
		t.Fatalf("expected ct5lp-hightpu-4t feasible first, got %+v", cands)
	}
	if cands[0].Plan == nil || cands[0].Plan.Sharding == nil || cands[0].Plan.Sharding.TensorParallelDegree != 4 {
		t.Errorf("expected 4-way TPU sharding plan on winner: %+v", cands[0].Plan)
	}
	if _, hasCUDA := cands[0].Plan.Switches["VXPU_STEP_GRAPH"]; hasCUDA {
		t.Errorf("TPU candidate must not emit CUDA switches: %v", cands[0].Plan.Switches)
	}
	if cands[1].Infeasible == "" {
		t.Errorf("expected 1-chip TPU candidate to be infeasible for 32 GB model: %+v", cands[1])
	}
}
