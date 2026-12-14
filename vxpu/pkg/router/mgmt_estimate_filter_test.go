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
	"path/filepath"
	"slices"
	"strings"
	"testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

func testPricedEstimate(machine string, tokPerSec, onDemandUSD float64) *pb.HardwareEstimate {
	isGPU := !strings.HasPrefix(machine, "c3d-")
	return &pb.HardwareEstimate{
		Machine:            machine,
		IsGpu:              isGPU,
		Fits:               true,
		TokensPerSec:       tokPerSec,
		MsPerToken:         1000.0 / tokPerSec,
		OnDemandUsdPerHour: onDemandUSD,
	}
}

func testSpotEstimate(machine string, tokPerSec, spotUSD float64) *pb.HardwareEstimate {
	return &pb.HardwareEstimate{
		Machine:        machine,
		IsGpu:          true,
		Fits:           true,
		TokensPerSec:   tokPerSec,
		MsPerToken:     1000.0 / tokPerSec,
		SpotUsdPerHour: spotUSD,
	}
}

func testUnpricedEstimate(machine string, tokPerSec float64, gpus int32, gpuMemGB, ramGB int64, threads int32) *pb.HardwareEstimate {
	return &pb.HardwareEstimate{
		Machine:        machine,
		IsGpu:          gpus > 0,
		GpuCount:       gpus,
		GpuMemoryBytes: gpuMemGB * 1e9,
		RamBytes:       ramGB * 1e9,
		CpuThreads:     threads,
		Fits:           true,
		TokensPerSec:   tokPerSec,
		MsPerToken:     1000.0 / tokPerSec,
	}
}

func testInfeasibleEstimate(machine, reason string) *pb.HardwareEstimate {
	return &pb.HardwareEstimate{
		Machine:          machine,
		IsGpu:            true,
		Fits:             false,
		InfeasibleReason: reason,
	}
}

func visibleMachineNames(f filteredEstimates) []string {
	out := make([]string, 0, len(f.Visible))
	for _, e := range f.Visible {
		out = append(out, e.GetMachine())
	}
	return out
}

func TestFilterHardwareEstimates_IntraFamilyDominanceAndCrossFamilyPreservation(t *testing.T) {
	estimates := []*pb.HardwareEstimate{
		// g4 family: g4-standard-96 costs twice as much for the same throughput -> dominated.
		testPricedEstimate("g4-standard-48", 200.0, 4.50),
		testPricedEstimate("g4-standard-96", 200.0, 9.00),
		// a2 family: slower and pricier than g2-standard-24, but a different family -> preserved.
		testPricedEstimate("a2-highgpu-1g", 55.0, 3.67),
		// g2 family: g2-standard-8 infeasible; g2-standard-48 only +0.67% faster (within 1% tolerance) -> dominated by g2-standard-24.
		testPricedEstimate("g2-standard-24", 60.0, 2.26),
		testPricedEstimate("g2-standard-48", 60.4, 4.52),
		// c3d family: 16 < 60 < 180 form a non-dominated Pareto front; highmem-180 matches 180 at higher cost -> dominated.
		testPricedEstimate("c3d-standard-180", 45.0, 8.17),
		testPricedEstimate("c3d-highmem-180", 45.0, 11.02),
		testPricedEstimate("c3d-standard-60", 15.0, 2.72),
		testPricedEstimate("c3d-standard-16", 4.0, 0.73),
		// Unpriced family (mac): larger RAM or larger per-GPU VRAM with identical speed -> dominated.
		testUnpricedEstimate("mac-m4-pro", 30.0, 1, 48, 48, 14),
		testUnpricedEstimate("mac-m4-pro-large", 30.0, 1, 48, 64, 14),
		testUnpricedEstimate("mac-m4-pro-vram", 30.0, 1, 64, 48, 14),
		// Infeasible members: one sibling in a feasible family and one all-infeasible family.
		testInfeasibleEstimate("g2-standard-8", "needs 30 GB RAM, host has 32 GB"),
		testInfeasibleEstimate("n1-standard-8-t4", "needs 20 GB GPU memory, card holds 15 GB"),
	}

	got := filterHardwareEstimates(estimates, nil, nil)

	wantVisible := []string{
		"g4-standard-48",
		"a2-highgpu-1g",
		"g2-standard-24",
		"c3d-standard-180",
		"c3d-standard-60",
		"c3d-standard-16",
		"mac-m4-pro",
	}
	if gotVisible := visibleMachineNames(got); !slices.Equal(gotVisible, wantVisible) {
		t.Fatalf("Visible = %v, want %v", gotVisible, wantVisible)
	}
	if got.InfeasibleCount != 2 || got.DominatedCount != 5 {
		t.Fatalf("counts = (infeasible=%d, dominated=%d), want (2, 5)", got.InfeasibleCount, got.DominatedCount)
	}

	hiddenByMachine := make(map[string]hiddenEstimate, len(got.Hidden))
	for _, h := range got.Hidden {
		hiddenByMachine[h.Estimate.GetMachine()] = h
	}
	for _, tc := range []struct {
		machine, family, dominatedBy string
		kind                         estimateHideKind
	}{
		{"g4-standard-96", "g4", "g4-standard-48", estimateHideDominated},
		{"g2-standard-48", "g2", "g2-standard-24", estimateHideDominated},
		{"c3d-highmem-180", "c3d", "c3d-standard-180", estimateHideDominated},
		{"mac-m4-pro-large", "mac", "mac-m4-pro", estimateHideDominated},
		{"mac-m4-pro-vram", "mac", "mac-m4-pro", estimateHideDominated},
		{"g2-standard-8", "g2", "", estimateHideInfeasible},
		{"n1-standard-8-t4", "n1", "", estimateHideInfeasible},
	} {
		h, ok := hiddenByMachine[tc.machine]
		if !ok {
			t.Fatalf("expected %q in Hidden, got %+v", tc.machine, got.Hidden)
		}
		if h.Family != tc.family || h.Kind != tc.kind || h.DominatedBy != tc.dominatedBy || h.Reason == "" {
			t.Errorf("Hidden[%s] = {family:%q kind:%q dom:%q reason:%q}, want {family:%q kind:%q dom:%q}",
				tc.machine, h.Family, h.Kind, h.DominatedBy, h.Reason, tc.family, tc.kind, tc.dominatedBy)
		}
	}
}

func TestFilterHardwareEstimates_PriceTiersAndUnpricedGPUMemory(t *testing.T) {
	estimates := []*pb.HardwareEstimate{
		// Mixed price tiers in one family: spot-only must never be compared against on-demand.
		testSpotEstimate("g2-standard-24", 60.0, 0.70),
		testPricedEstimate("g2-standard-48", 60.0, 4.52),
		// Same spot-only tier in another family: cheaper spot dominates pricier spot and labels spot in Reason.
		testSpotEstimate("g4-standard-48", 200.0, 1.50),
		testSpotEstimate("g4-standard-96", 200.0, 3.00),
		// Unpriced siblings trading off GPU memory vs host RAM: incomparable sizes stay visible.
		testUnpricedEstimate("custom-highvram", 50.0, 1, 80, 64, 16),
		testUnpricedEstimate("custom-highram", 50.0, 1, 40, 128, 16),
	}

	got := filterHardwareEstimates(estimates, nil, nil)
	wantVisible := []string{
		"g2-standard-24",
		"g2-standard-48",
		"g4-standard-48",
		"custom-highvram",
		"custom-highram",
	}
	if gotVisible := visibleMachineNames(got); !slices.Equal(gotVisible, wantVisible) {
		t.Fatalf("Visible = %v, want %v", gotVisible, wantVisible)
	}
	if len(got.Hidden) != 1 || got.Hidden[0].Estimate.GetMachine() != "g4-standard-96" {
		t.Fatalf("Hidden = %+v, want only g4-standard-96", got.Hidden)
	}
	if !strings.Contains(got.Hidden[0].Reason, "$1.50/hr spot vs. $3.00/hr spot") {
		t.Errorf("spot dominance reason = %q, want explicit spot pricing labels", got.Hidden[0].Reason)
	}
}

func TestFilterHardwareEstimates_AllInfeasibleFamilyOmission(t *testing.T) {
	estimates := []*pb.HardwareEstimate{
		testPricedEstimate("g4-standard-48", 120.0, 4.50),
		testInfeasibleEstimate("g2-standard-8", "dense weights (40 GB) exceed GPU memory"),
		testInfeasibleEstimate("g2-standard-24", "dense weights (40 GB) exceed GPU memory"),
		testInfeasibleEstimate("g2-standard-48", "dense weights (40 GB) exceed GPU memory"),
	}

	got := filterHardwareEstimates(estimates, nil, nil)
	if gotVisible := visibleMachineNames(got); !slices.Equal(gotVisible, []string{"g4-standard-48"}) {
		t.Fatalf("Visible = %v, want [g4-standard-48]", gotVisible)
	}
	if got.InfeasibleCount != 3 || got.DominatedCount != 0 {
		t.Fatalf("counts = (infeasible=%d, dominated=%d), want (3, 0)", got.InfeasibleCount, got.DominatedCount)
	}
	for _, h := range got.Hidden {
		if h.Family != "g2" || h.Kind != estimateHideInfeasible {
			t.Errorf("unexpected hidden entry: %+v", h)
		}
	}
}

func TestFilterHardwareEstimates_PreservesCurrentAndMeasuredMachines(t *testing.T) {
	currentG2 := testPricedEstimate("g2-standard-24", 95.0, 2.26)
	currentG2.IsCurrent = true
	estimates := []*pb.HardwareEstimate{
		testPricedEstimate("g2-standard-8", 95.0, 0.85),
		currentG2,
		testPricedEstimate("g2-standard-48", 95.0, 4.52),
		testPricedEstimate("g4-standard-48", 200.0, 4.50),
		testPricedEstimate("g4-standard-96", 200.0, 9.00),
		testPricedEstimate("c3d-standard-180", 45.0, 8.17),
		testPricedEstimate("c3d-highmem-180", 45.0, 11.02),
	}
	measured := []*pb.MeasuredHardwarePoint{{Machine: "g4-standard-96", TokPerSec: 185.0}}
	instances := []*pb.FleetInstance{
		// Secondary healthy executor on a dominated sibling stays visible.
		{Key: "inst-passed-c3d", Machine: "c3d-highmem-180", Phase: pb.InstancePhase_INSTANCE_PHASE_PASSED},
		// Failed or refused executors must not pin dominated siblings into the default view.
		{Key: "inst-failed-g2", Machine: "g2-standard-48", Phase: pb.InstancePhase_INSTANCE_PHASE_FAILED},
		{Key: "inst-refused-g2", Machine: "g2-standard-48", Phase: pb.InstancePhase_INSTANCE_PHASE_REFUSED},
	}

	got := filterHardwareEstimates(estimates, measured, instances)
	wantVisible := []string{"g2-standard-8", "g2-standard-24", "g4-standard-48", "g4-standard-96", "c3d-standard-180", "c3d-highmem-180"}
	if gotVisible := visibleMachineNames(got); !slices.Equal(gotVisible, wantVisible) {
		t.Fatalf("Visible = %v, want %v", gotVisible, wantVisible)
	}
	if len(got.Hidden) != 1 || got.Hidden[0].Estimate.GetMachine() != "g2-standard-48" || got.Hidden[0].DominatedBy != "g2-standard-8" {
		t.Fatalf("Hidden = %+v, want only g2-standard-48 dominated by g2-standard-8", got.Hidden)
	}
}

func TestModelAndEstimatesHTML_HiddenInstancesDisclosure(t *testing.T) {
	currentG2 := testPricedEstimate("g2-standard-24", 60.0, 2.26)
	currentG2.IsCurrent = true
	infeasibleT4 := testInfeasibleEstimate("n1-standard-8-t4", "dense weights (18 GB) exceed GPU memory (15 GB)")

	detail := &pb.ModelDetail{
		Model: "org/demo-model",
		Slug:  "org-demo-model",
		ActiveHardware: []*pb.ModelHardwareSummary{
			{Machine: "g2-standard-24", Device: "cuda", ExecutorCount: 1},
		},
		Estimates: []*pb.HardwareEstimate{
			testPricedEstimate("g4-standard-48", 210.0, 4.50),
			testPricedEstimate("g4-standard-96", 210.0, 9.00),
			currentG2,
			testPricedEstimate("g2-standard-48", 60.0, 4.52),
			infeasibleT4,
		},
	}

	modelHTMLBytes, err := RenderModelDetailHTML(detail)
	if err != nil {
		t.Fatalf("RenderModelDetailHTML: %v", err)
	}
	modelHTML := string(modelHTMLBytes)
	if strings.Contains(modelHTML, "<script") {
		t.Errorf("model detail HTML must not use JavaScript for the hidden-instances toggle")
	}

	beforeHidden, hiddenSection, found := strings.Cut(modelHTML, `<details class="hidden-estimates">`)
	if !found {
		t.Fatalf(`model detail HTML missing collapsed <details class="hidden-estimates"> section`)
	}
	for _, want := range []string{"g4-standard-48", "g2-standard-24"} {
		if !strings.Contains(beforeHidden, want) {
			t.Errorf("visible model HTML section missing %q", want)
		}
	}
	for _, hiddenMachine := range []string{"g4-standard-96", "g2-standard-48", "n1-standard-8-t4"} {
		if strings.Contains(beforeHidden, hiddenMachine) {
			t.Errorf("visible model HTML section should not include hidden machine %q", hiddenMachine)
		}
		if !strings.Contains(hiddenSection, hiddenMachine) {
			t.Errorf("collapsible hidden section missing hidden machine %q", hiddenMachine)
		}
	}
	for _, want := range []string{
		"Show 3 hidden instances",
		"1 infeasible",
		"2 dominated in family",
		"Dominated by g4-standard-48 in the g4 family",
		"Dominated by g2-standard-24 in the g2 family",
		"dense weights (18 GB) exceed GPU memory (15 GB)",
		`href="/models/org-demo-model/plans/g2-standard-48">Execution plan</a>`,
		`href="/models/org-demo-model/plans/n1-standard-8-t4">Placement &amp; fit</a>`,
	} {
		if !strings.Contains(hiddenSection, want) {
			t.Errorf("collapsible hidden section missing %q", want)
		}
	}

	// Verify RenderEstimatesHTML applies the same default filtering and collapsible toggle.
	estHTMLBytes, err := RenderEstimatesHTML(&pb.InstanceEstimates{
		Key:            "inst-demo-1",
		Model:          "org/demo-model",
		CurrentMachine: "g2-standard-24",
		Estimates:      detail.Estimates,
	}, true)
	if err != nil {
		t.Fatalf("RenderEstimatesHTML: %v", err)
	}
	estBefore, estHidden, estFound := strings.Cut(string(estHTMLBytes), `<details class="hidden-estimates">`)
	if !estFound {
		t.Fatalf(`estimates HTML missing collapsed <details class="hidden-estimates"> section`)
	}
	if strings.Contains(estBefore, "g2-standard-48") || strings.Contains(estBefore, "n1-standard-8-t4") {
		t.Errorf("estimates HTML visible section leaked hidden machines")
	}
	for _, want := range []string{
		"Show 3 hidden instances",
		"g4-standard-96",
		"g2-standard-48",
		"n1-standard-8-t4",
		"Dominated by g2-standard-24 in the g2 family",
	} {
		if !strings.Contains(estHidden, want) {
			t.Errorf("estimates HTML hidden section missing %q", want)
		}
	}

	// Verify all-infeasible renders empty state plus collapsible disclosure; zero-hidden omits disclosure.
	infeasibleHTML, err := RenderModelDetailHTML(&pb.ModelDetail{
		Model:     "org/too-big",
		Slug:      "org-too-big",
		Estimates: []*pb.HardwareEstimate{infeasibleT4},
	})
	if err != nil {
		t.Fatalf("RenderModelDetailHTML (all infeasible): %v", err)
	}
	for _, want := range []string{"No catalog machines fit this model", `<details class="hidden-estimates">`, "Show 1 hidden instance", "n1-standard-8-t4"} {
		if !strings.Contains(string(infeasibleHTML), want) {
			t.Errorf("all-infeasible model HTML missing %q", want)
		}
	}
	cleanHTML, err := RenderModelDetailHTML(&pb.ModelDetail{
		Model:     "org/clean",
		Slug:      "org-clean",
		Estimates: []*pb.HardwareEstimate{detail.Estimates[0], detail.Estimates[2]},
	})
	if err != nil {
		t.Fatalf("RenderModelDetailHTML (no hidden): %v", err)
	}
	if strings.Contains(string(cleanHTML), `<details class="hidden-estimates">`) {
		t.Errorf("unexpected hidden-estimates toggle when all machines are visible")
	}

	// Verify static snapshot export keeps full model.json while rendering filtered HTML and valid links.
	plan, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	l4, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	s, _ := newTestMgmtServer(t)
	s.registeredModels["org/model"] = modelRef{Model: "org/model", Artifact: "vxpu-org-model:v1"}
	s.keyModel["inst-l4"] = s.registeredModels["org/model"]
	s.executors["10.0.0.1:8080"] = executorInfo{Endpoint: "10.0.0.1:8080", Probe: machines.ProbeOf(l4), Machine: l4}
	s.reconciler.instances.Store("inst-l4", &instanceState{
		desired: &InstanceDesired{
			Key: "inst-l4", Model: "org/model", Generation: 1,
			Request: &pb.LoadModelRequest{ManifestJson: manifestJSON, BindingJson: bindingJSON, DecodeGraph: decodeGraph},
		},
		status:   InstanceStatus{Phase: InstancePhasePassed, ObservedGeneration: 1, PlanHash: plan.PlanHash},
		endpoint: "10.0.0.1:8080",
		plan:     plan,
	})
	outDir := filepath.Join(t.TempDir(), "static-site")
	if err := s.ExportStaticSite(outDir, &pb.StaticSnapshotMetadata{Source: "test"}); err != nil {
		t.Fatalf("ExportStaticSite: %v", err)
	}
	staticDetail := readProtoJSONFile[pb.ModelDetail](t, filepath.Join(outDir, "models", "org-model", "model.json"))
	if len(staticDetail.GetEstimates()) != len(machines.Names()) {
		t.Errorf("static model.json estimates = %d, want full catalog %d", len(staticDetail.GetEstimates()), len(machines.Names()))
	}
	staticBefore, staticHidden, staticFound := strings.Cut(readStringFile(t, filepath.Join(outDir, "models", "org-model", "index.html")), `<details class="hidden-estimates">`)
	if !staticFound {
		t.Fatalf(`static models/org-model/index.html missing <details class="hidden-estimates">`)
	}
	if strings.Contains(staticBefore, "g2-standard-48") || strings.Contains(staticBefore, "g4-standard-96") || strings.Contains(staticBefore, "n1-standard-8-t4") {
		t.Errorf("static model page visible section should hide g2-standard-48, g4-standard-96, and n1-standard-8-t4")
	}
	for _, want := range []string{"g2-standard-48", "g4-standard-96", "c3d-highmem-180", "n1-standard-8-t4"} {
		if !strings.Contains(staticHidden, want) {
			t.Errorf("static model page hidden section missing %q", want)
		}
	}
	assertStaticSiteIntegrity(t, outDir, nil)
}
