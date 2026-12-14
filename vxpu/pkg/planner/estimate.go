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
	"math"
	"sort"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

// singleGPUFitFraction is the share of one GPU's memory that bound or stacked
// weights may occupy on a single machine, leaving the rest for KV cache,
// activations, and CUDA graph pools.
const singleGPUFitFraction = 0.85

// ArtifactWeightSummary returns the total dense bytes, total external expert
// bytes, and estimated active bytes read during one single-token decode step.
func ArtifactWeightSummary(a Artifact) (int64, int64, int64) {
	denseBytes := a.DenseBytes
	activeDecodeBytes := a.DecodeFP8Bytes + a.DecodeOtherBytes
	var expertBytes int64
	for _, l := range a.Experts {
		expertBytes += int64(l.Experts) * l.BytesPerExpert
		activeDecodeBytes += int64(a.TopK) * l.BytesPerExpert
	}
	return denseBytes, expertBytes, activeDecodeBytes
}

// EstimateCatalog evaluates artifact a on every machine in the machine catalog
// and returns the estimates ordered from fastest feasible machine to slowest,
// followed by infeasible machines. Optional pricing options override the
// default assumptions for owned or leased hardware.
func EstimateCatalog(a Artifact, currentMachine string, counts map[int]map[int]int64, opts ...machines.PricingOptions) []*pb.HardwareEstimate {
	names := machines.Names()
	out := make([]*pb.HardwareEstimate, 0, len(names))
	for _, name := range names {
		m, err := machines.Lookup(name)
		if err != nil {
			continue
		}
		out = append(out, EstimateMachine(a, m, counts, currentMachine != "" && m.Name == currentMachine, opts...))
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Fits != out[j].Fits {
			return out[i].Fits
		}
		if out[i].Fits {
			if math.Abs(out[i].TokensPerSec-out[j].TokensPerSec) > 1e-6 {
				return out[i].TokensPerSec > out[j].TokensPerSec
			}
			pi, pj := out[i].OnDemandUsdPerHour, out[j].OnDemandUsdPerHour
			if (pi > 0) != (pj > 0) {
				return pi > 0
			}
			if pi != pj {
				return pi < pj
			}
			return out[i].Machine < out[j].Machine
		}
		if out[i].IsGpu != out[j].IsGpu {
			return out[i].IsGpu
		}
		return out[i].Machine < out[j].Machine
	})
	return out
}

// EstimateMachine evaluates artifact a on one catalog machine using the
// planner's placement and decode cost model. Optional pricing options override
// the default assumptions for owned or leased hardware.
func EstimateMachine(a Artifact, m *machines.Machine, counts map[int]map[int]int64, isCurrent bool, opts ...machines.PricingOptions) *pb.HardwareEstimate {
	est, _ := EstimateMachineWithPlan(a, m, counts, isCurrent, opts...)
	return est
}

// EstimateMachineWithPlan evaluates artifact a on one catalog machine and
// returns both the HardwareEstimate summary and the underlying planner Plan
// (placement reasons, paged layers, switches, and per-part latency prediction).
// Optional pricing options override the default assumptions for owned or leased
// hardware.
func EstimateMachineWithPlan(a Artifact, m *machines.Machine, counts map[int]map[int]int64, isCurrent bool, opts ...machines.PricingOptions) (*pb.HardwareEstimate, Plan) {
	est := &pb.HardwareEstimate{
		Machine:           m.Name,
		Description:       m.Description,
		IsGpu:             m.GPU != nil && m.GPUCount > 0,
		AcceleratorDevice: m.AcceleratorDevice(),
		CpuThreads:        int32(m.CPU.Threads),
		RamBytes:          m.RAMBytes,
		IsCurrent:         isCurrent,
	}
	if est.IsGpu {
		est.GpuCount = int32(m.GPUCount)
		est.GpuMemoryBytes = m.GPU.MemoryBytes
		est.Accelerator = fmt.Sprintf("%dx %s", m.GPUCount, m.GPU.Name)
	}
	if m.Price != nil {
		est.OnDemandUsdPerHour = m.Price.EffectiveUSDPerHour(opts...)
		est.SpotUsdPerHour = m.Price.SpotUSDPerHour
		est.PriceBasis = m.Price.PriceBasis(opts...)
	}

	if a.DenseBytes == 0 && len(a.Experts) == 0 {
		est.InfeasibleReason = "artifact has no weight inventory to estimate"
		return est, Plan{}
	}

	var hints map[string]string
	if est.IsGpu && !m.IsTPU() {
		hints = map[string]string{"VXPU_STEP_GRAPH": "1"}
	}
	plan := Choose(a, machines.ProbeOf(m), nil, counts, hints)
	est.Basis = append([]string(nil), plan.Prediction.Basis...)

	if reason := singleMachineInfeasibleReason(a, m, plan, est.IsGpu); reason != "" {
		est.InfeasibleReason = reason
		return est, plan
	}
	if plan.Prediction.MsPerToken <= 0 {
		est.InfeasibleReason = "decode latency could not be estimated from the artifact weights"
		return est, plan
	}

	est.Fits = true
	est.MsPerToken = plan.Prediction.MsPerToken
	est.TokensPerSec = 1000.0 / plan.Prediction.MsPerToken
	if est.OnDemandUsdPerHour > 0 {
		est.OnDemandUsdPerMillionTokens = usdPerMillionTokens(est.OnDemandUsdPerHour, est.TokensPerSec)
	}
	if est.SpotUsdPerHour > 0 {
		est.SpotUsdPerMillionTokens = usdPerMillionTokens(est.SpotUsdPerHour, est.TokensPerSec)
	}
	return est, plan
}

func singleMachineInfeasibleReason(a Artifact, m *machines.Machine, plan Plan, isGPU bool) string {
	if isGPU {
		if m.IsTPU() {
			if reason := tpuDenseInfeasibleReason(a, m, plan.Sharding); reason != "" {
				return reason
			}
		} else {
			gpuBudget := int64(singleGPUFitFraction * float64(m.GPU.MemoryBytes))
			if a.DenseBytes > gpuBudget {
				return fmt.Sprintf("%.1f GB of dense weights exceed %.1f GB per-GPU budget (%.1f GB GPU)",
					gb(a.DenseBytes), gb(gpuBudget), gb(m.GPU.MemoryBytes))
			}
		}
		if len(plan.Paged) > 0 {
			return fmt.Sprintf("experts of %d of %d layers exceed %.1f GB RAM budget (%.1f GB RAM)",
				len(plan.Paged), len(a.Experts), gb(ramBudget(m.RAMBytes)), gb(m.RAMBytes))
		}
		return ""
	}
	budget := ramBudget(m.RAMBytes)
	if a.DenseBytes > budget {
		kind := "weights"
		if len(a.Experts) > 0 {
			kind = "dense weights"
		}
		return fmt.Sprintf("%.1f GB of %s exceed %.1f GB RAM budget (%.1f GB RAM)",
			gb(a.DenseBytes), kind, gb(budget), gb(m.RAMBytes))
	}
	if len(plan.Paged) > 0 {
		remaining := max(int64(0), budget-a.DenseBytes)
		return fmt.Sprintf("experts of %d of %d layers exceed %.1f GB remaining RAM budget after %.1f GB dense weights (%.1f GB RAM)",
			len(plan.Paged), len(a.Experts), gb(remaining), gb(a.DenseBytes), gb(m.RAMBytes))
	}
	return ""
}

func tpuDenseInfeasibleReason(a Artifact, m *machines.Machine, sharding *planpb.ShardingPlan) string {
	if m == nil || !m.IsTPU() || m.GPU == nil {
		return ""
	}
	budget := tpuHBMWeightBudget(m)
	if a.DenseBytes > budget {
		if m.HasTPUInterconnect() {
			return fmt.Sprintf("%.1f GB of dense weights exceed %.1f GB aggregate TPU budget (%dx %.1f GB TPU HBM)",
				gb(a.DenseBytes), gb(budget), m.GPUCount, gb(m.GPU.MemoryBytes))
		}
		return fmt.Sprintf("%.1f GB of dense weights exceed %.1f GB per-TPU budget (%.1f GB TPU HBM)",
			gb(a.DenseBytes), gb(budget), gb(m.GPU.MemoryBytes))
	}
	if m.HasTPUInterconnect() && a.DenseBytes > tpuPerChipWeightBudget(m) && sharding == nil {
		return fmt.Sprintf("%.1f GB of dense weights exceed %.1f GB per-TPU budget and no valid tensor-parallel sharding fits %dx %.1f GB TPU HBM",
			gb(a.DenseBytes), gb(tpuPerChipWeightBudget(m)), m.GPUCount, gb(m.GPU.MemoryBytes))
	}
	return ""
}

func usdPerMillionTokens(usdPerHour, tokensPerSec float64) float64 {
	if usdPerHour <= 0 || tokensPerSec <= 0 {
		return 0
	}
	return usdPerHour * 1e6 / (tokensPerSec * 3600.0)
}
