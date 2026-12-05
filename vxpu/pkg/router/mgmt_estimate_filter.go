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
	"cmp"
	"fmt"
	"slices"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

// dominanceThroughputTolerance is the relative throughput margin a more
// expensive or larger sibling in the same instance family must exceed to avoid
// being hidden as Pareto-dominated.
const dominanceThroughputTolerance = 0.01

// estimateHideKind classifies why a catalog machine is hidden by default.
type estimateHideKind string

const (
	estimateHideInfeasible estimateHideKind = "infeasible"
	estimateHideDominated  estimateHideKind = "dominated"
)

// estimatePriceTier identifies which pricing tier backs an estimate's hourly cost.
type estimatePriceTier int

const (
	priceTierNone estimatePriceTier = iota
	priceTierOnDemand
	priceTierSpot
)

// hiddenEstimate records one catalog machine omitted from the default view
// along with its instance family and the reason it was hidden.
type hiddenEstimate struct {
	// Estimate is the hidden catalog hardware estimate.
	Estimate *pb.HardwareEstimate
	// Family is the catalog instance family identifier for Estimate.
	Family string
	// Kind classifies whether Estimate is infeasible or intra-family dominated.
	Kind estimateHideKind
	// DominatedBy is the dominating sibling machine name when Kind is estimateHideDominated.
	DominatedBy string
	// Reason explains why Estimate is hidden from the default comparison.
	Reason string
}

// filteredEstimates partitions catalog hardware estimates into the default
// visible set and the collapsible hidden set.
type filteredEstimates struct {
	// Visible lists feasible non-dominated machines plus any active or measured feasible machines, preserving input order.
	Visible []*pb.HardwareEstimate
	// Hidden lists infeasible and intra-family dominated machines, preserving input order.
	Hidden []hiddenEstimate
	// InfeasibleCount is the number of hidden machines that do not fit the model.
	InfeasibleCount int
	// DominatedCount is the number of hidden machines dominated by a cheaper or smaller sibling in the same family.
	DominatedCount int
}

type indexedEstimate struct {
	// index is the estimate's position in the original estimates slice.
	index int
	// est is the hardware estimate at index.
	est *pb.HardwareEstimate
}

// filterHardwareEstimates partitions estimates into visible and hidden sets.
// It hides infeasible machines by default. Within each instance family, it
// keeps the non-dominated Pareto front over same-tier hourly cost and decode
// throughput, falling back to hardware resource size when pricing is absent.
// Every feasible family stays represented, and active (IsCurrent or healthy
// INSTANCE_PHASE_PASSED executor) or measured feasible machines remain visible
// so live status and benchmark overlays appear in charts and tables.
func filterHardwareEstimates(estimates []*pb.HardwareEstimate, measured []*pb.MeasuredHardwarePoint, instances []*pb.FleetInstance) filteredEstimates {
	exemptMachines := make(map[string]bool)
	for _, pt := range measured {
		if pt.GetMachine() != "" && pt.GetTokPerSec() > 0 {
			exemptMachines[pt.GetMachine()] = true
		}
	}
	for _, inst := range instances {
		if inst.GetPhase() != pb.InstancePhase_INSTANCE_PHASE_PASSED {
			continue
		}
		machine := inst.GetMachine()
		if machine == "" {
			machine = matchCatalogMachineByKind(inst.GetMachineKind(), estimates)
		}
		if machine != "" {
			exemptMachines[machine] = true
		}
	}

	dominatedBy := findFamilyDominators(estimates)

	var out filteredEstimates
	out.Visible = make([]*pb.HardwareEstimate, 0, len(estimates))
	for i, e := range estimates {
		fam := machines.Family(e.GetMachine())
		if !e.GetFits() {
			reason := e.GetInfeasibleReason()
			if reason == "" {
				reason = "Model exceeds single-machine memory budget."
			}
			out.Hidden = append(out.Hidden, hiddenEstimate{
				Estimate: e,
				Family:   fam,
				Kind:     estimateHideInfeasible,
				Reason:   reason,
			})
			out.InfeasibleCount++
			continue
		}
		if dom, ok := dominatedBy[i]; ok && !e.GetIsCurrent() && !exemptMachines[e.GetMachine()] {
			out.Hidden = append(out.Hidden, hiddenEstimate{
				Estimate:    e,
				Family:      fam,
				Kind:        estimateHideDominated,
				DominatedBy: dom.GetMachine(),
				Reason:      formatDominatedReason(fam, dom, e),
			})
			out.DominatedCount++
			continue
		}
		out.Visible = append(out.Visible, e)
	}
	return out
}

func findFamilyDominators(estimates []*pb.HardwareEstimate) map[int]*pb.HardwareEstimate {
	byFamily := make(map[string][]indexedEstimate)
	for i, e := range estimates {
		if !e.GetFits() || e.GetTokensPerSec() <= 0 {
			continue
		}
		fam := machines.Family(e.GetMachine())
		if fam == "" {
			continue
		}
		byFamily[fam] = append(byFamily[fam], indexedEstimate{index: i, est: e})
	}

	dominatedBy := make(map[int]*pb.HardwareEstimate)
	for _, members := range byFamily {
		if len(members) <= 1 {
			continue
		}
		slices.SortFunc(members, func(a, b indexedEstimate) int {
			return compareFamilyCandidates(a.est, b.est)
		})
		front := make([]indexedEstimate, 0, len(members))
		for _, cand := range members {
			var dominator *pb.HardwareEstimate
			for _, keeper := range front {
				if dominatesInFamily(keeper.est, cand.est) {
					dominator = keeper.est
					break
				}
			}
			if dominator != nil {
				dominatedBy[cand.index] = dominator
				continue
			}
			front = append(front, cand)
		}
	}
	return dominatedBy
}

func estimateHourlyCost(e *pb.HardwareEstimate) (float64, estimatePriceTier) {
	if e.GetOnDemandUsdPerHour() > 0 {
		return e.GetOnDemandUsdPerHour(), priceTierOnDemand
	}
	if e.GetSpotUsdPerHour() > 0 {
		return e.GetSpotUsdPerHour(), priceTierSpot
	}
	return 0, priceTierNone
}

func compareFamilyCandidates(a, b *pb.HardwareEstimate) int {
	costA, tierA := estimateHourlyCost(a)
	costB, tierB := estimateHourlyCost(b)
	if tierA != tierB {
		return cmp.Compare(tierA, tierB)
	}
	if tierA != priceTierNone {
		if c := cmp.Compare(costA, costB); c != 0 {
			return c
		}
		if c := cmp.Compare(b.GetTokensPerSec(), a.GetTokensPerSec()); c != 0 {
			return c
		}
		if c := compareMachineSize(a, b); c != 0 {
			return c
		}
		return cmp.Compare(a.GetMachine(), b.GetMachine())
	}
	if c := compareMachineSize(a, b); c != 0 {
		return c
	}
	if c := cmp.Compare(b.GetTokensPerSec(), a.GetTokensPerSec()); c != 0 {
		return c
	}
	return cmp.Compare(a.GetMachine(), b.GetMachine())
}

func compareMachineSize(a, b *pb.HardwareEstimate) int {
	if c := cmp.Compare(a.GetGpuCount(), b.GetGpuCount()); c != 0 {
		return c
	}
	if c := cmp.Compare(a.GetGpuMemoryBytes(), b.GetGpuMemoryBytes()); c != 0 {
		return c
	}
	if c := cmp.Compare(a.GetRamBytes(), b.GetRamBytes()); c != 0 {
		return c
	}
	return cmp.Compare(a.GetCpuThreads(), b.GetCpuThreads())
}

func isSmallerOrEqualSize(a, b *pb.HardwareEstimate) bool {
	return a.GetGpuCount() <= b.GetGpuCount() &&
		a.GetGpuMemoryBytes() <= b.GetGpuMemoryBytes() &&
		a.GetRamBytes() <= b.GetRamBytes() &&
		a.GetCpuThreads() <= b.GetCpuThreads()
}

func dominatesInFamily(a, b *pb.HardwareEstimate) bool {
	if !a.GetFits() || !b.GetFits() || a.GetTokensPerSec() <= 0 || b.GetTokensPerSec() <= 0 {
		return false
	}
	costA, tierA := estimateHourlyCost(a)
	costB, tierB := estimateHourlyCost(b)
	if tierA != tierB {
		return false
	}
	if tierA != priceTierNone {
		if costA > costB {
			return false
		}
		return b.GetTokensPerSec() <= a.GetTokensPerSec()*(1+dominanceThroughputTolerance)
	}
	if !isSmallerOrEqualSize(a, b) {
		return false
	}
	return b.GetTokensPerSec() <= a.GetTokensPerSec()*(1+dominanceThroughputTolerance)
}

func formatDominatedReason(family string, dom, cand *pb.HardwareEstimate) string {
	domCost, domTier := estimateHourlyCost(dom)
	candCost, candTier := estimateHourlyCost(cand)
	if domTier == candTier && domTier != priceTierNone {
		suffix := ""
		if domTier == priceTierSpot {
			suffix = " spot"
		}
		return fmt.Sprintf(
			"Dominated by %s in the %s family at %s/hr%s vs. %s/hr%s and %s vs. %s tok/s.",
			dom.GetMachine(),
			family,
			formatUSD(domCost),
			suffix,
			formatUSD(candCost),
			suffix,
			formatCompactFloat(dom.GetTokensPerSec()),
			formatCompactFloat(cand.GetTokensPerSec()),
		)
	}
	return fmt.Sprintf(
		"Dominated by smaller %s sibling %s at %s vs. %s tok/s.",
		family,
		dom.GetMachine(),
		formatCompactFloat(dom.GetTokensPerSec()),
		formatCompactFloat(cand.GetTokensPerSec()),
	)
}
