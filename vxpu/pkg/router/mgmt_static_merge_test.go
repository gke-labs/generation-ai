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
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

func exportModelSnapshotForMergeTest(t *testing.T, outDir, instKey, modelName, artifact, capturedAt string, tokPerSec float64) {
	t.Helper()
	plan, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	l4Machine, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}

	s, _ := newTestMgmtServer(t)
	s.registeredModels[modelName] = modelRef{
		Model:    modelName,
		Commit:   "cafebabe12345678",
		Artifact: artifact,
	}
	s.keyModel[instKey] = modelRef{
		Model:    modelName,
		Commit:   "cafebabe12345678",
		Artifact: artifact,
	}
	s.executors["10.0.0.10:35001"] = executorInfo{
		Endpoint: "10.0.0.10:35001",
		Probe:    machines.ProbeOf(l4Machine),
		Machine:  l4Machine,
	}
	s.reconciler.instances.Store(instKey, &instanceState{
		desired: &InstanceDesired{
			Key:        instKey,
			Model:      modelName,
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
		endpoint: "10.0.0.10:35001",
		plan:     plan,
	})

	meta := &pb.StaticSnapshotMetadata{
		Commit:            "deadbeef1234567890abcdef",
		CapturedAtRfc3339: capturedAt,
		Source:            "vxpu-bench",
		Hardware:          "gpu:nvidia l4",
		Benchmarks: []*pb.BenchmarkSummary{{
			Model:               modelName,
			MachineKind:         "gpu:nvidia l4",
			BandwidthGbs:        300,
			ActiveBytesPerToken: 64 * 1024 * 1024,
			FloorMsPerToken:     0.22,
			FloorTokPerSec:      4500,
			TokensMatch:         true,
			Modes: []*pb.BenchmarkModeResult{{
				Name:           "Optimized (--goal=speed)",
				PlanHash:       plan.PlanHash,
				MsPerToken:     1000.0 / tokPerSec,
				TokPerSec:      tokPerSec,
				Speedup:        2.5,
				PercentOfFloor: 50.0,
				PeakGpuBytes:   1024 * 1024 * 1024,
			}},
		}},
	}
	if err := s.ExportStaticSite(outDir, meta); err != nil {
		t.Fatalf("ExportStaticSite(%s): %v", modelName, err)
	}
}

func TestMergeStaticSiteDirs(t *testing.T) {
	qwenDir := filepath.Join(t.TempDir(), "qwen-site")
	gemmaDir := filepath.Join(t.TempDir(), "gemma-site")
	mergedDir := filepath.Join(t.TempDir(), "merged-site")

	exportModelSnapshotForMergeTest(
		t, qwenDir,
		"inst-qwen3-30b-aaaa1111",
		"Qwen/Qwen3-30B-A3B-GPTQ-Int4",
		"vxpu-qwen3-30b:bench",
		"2026-12-04T07:15:00Z",
		48.5,
	)
	exportModelSnapshotForMergeTest(
		t, gemmaDir,
		"inst-gemma4-e4b-bbbb2222",
		"google/gemma-4-E4B-it",
		"vxpu-gemma4-e4b:bench",
		"2026-12-04T07:25:00Z",
		24.3,
	)

	if err := MergeStaticSiteDirs(mergedDir, qwenDir, gemmaDir); err != nil {
		t.Fatalf("MergeStaticSiteDirs: %v", err)
	}

	status := readProtoJSONFile[pb.RouterStatus](t, filepath.Join(mergedDir, "status.json"))
	if len(status.GetModels()) != 2 {
		t.Fatalf("merged status.json models = %d, want 2", len(status.GetModels()))
	}
	if len(status.GetInstances()) != 2 {
		t.Fatalf("merged status.json instances = %d, want 2", len(status.GetInstances()))
	}
	if status.GetModels()[0].GetModel() != "Qwen/Qwen3-30B-A3B-GPTQ-Int4" || status.GetModels()[1].GetModel() != "google/gemma-4-E4B-it" {
		t.Errorf("unexpected sorted models: %v", status.GetModels())
	}

	meta := readProtoJSONFile[pb.StaticSnapshotMetadata](t, filepath.Join(mergedDir, "snapshot.json"))
	if meta.GetCommit() != "deadbeef1234567890abcdef" {
		t.Errorf("merged commit = %q, want deadbeef1234567890abcdef", meta.GetCommit())
	}
	if meta.GetCapturedAtRfc3339() != "2026-12-04T07:25:00Z" {
		t.Errorf("merged captured_at = %q, want latest 2026-12-04T07:25:00Z", meta.GetCapturedAtRfc3339())
	}
	if meta.GetSource() != "vxpu-bench" {
		t.Errorf("merged source = %q, want vxpu-bench", meta.GetSource())
	}
	if meta.GetHardware() != "gpu:nvidia l4" {
		t.Errorf("merged hardware = %q, want gpu:nvidia l4", meta.GetHardware())
	}
	if len(meta.GetBenchmarks()) != 2 {
		t.Fatalf("merged benchmarks = %d, want 2", len(meta.GetBenchmarks()))
	}

	// Verify each instance's plan.json and estimates.json match the source snapshots.
	for _, tc := range []struct {
		srcDir string
		key    string
	}{
		{srcDir: qwenDir, key: "inst-qwen3-30b-aaaa1111"},
		{srcDir: gemmaDir, key: "inst-gemma4-e4b-bbbb2222"},
	} {
		dirName := StaticInstanceDir(tc.key)
		srcPlan := readProtoJSONFile[planpb.ModelTree](t, filepath.Join(tc.srcDir, "instances", dirName, "plan.json"))
		gotPlan := readProtoJSONFile[planpb.ModelTree](t, filepath.Join(mergedDir, "instances", dirName, "plan.json"))
		if !proto.Equal(srcPlan, gotPlan) {
			t.Errorf("merged plan.json for %s differs from source", tc.key)
		}
		srcEst := readProtoJSONFile[pb.InstanceEstimates](t, filepath.Join(tc.srcDir, "instances", dirName, "estimates.json"))
		gotEst := readProtoJSONFile[pb.InstanceEstimates](t, filepath.Join(mergedDir, "instances", dirName, "estimates.json"))
		if !proto.Equal(srcEst, gotEst) {
			t.Errorf("merged estimates.json for %s differs from source", tc.key)
		}
	}

	indexHTML := readStringFile(t, filepath.Join(mergedDir, "index.html"))
	for _, want := range []string{
		"Read-only snapshot",
		"2 models",
		"2 active executors",
		"2026-12-04T07:25:00Z",
		"Qwen/Qwen3-30B-A3B-GPTQ-Int4",
		"google/gemma-4-E4B-it",
		"models/qwen-qwen3-30b-a3b-gptq-int4/index.html",
		"models/google-gemma-4-e4b-it/index.html",
		"48.50",
		"24.30",
		"instances/inst-qwen3-30b-aaaa1111/plan.html",
		"instances/inst-qwen3-30b-aaaa1111/estimates.html",
		"instances/inst-gemma4-e4b-bbbb2222/plan.html",
		"instances/inst-gemma4-e4b-bbbb2222/estimates.html",
		"status.json",
		"snapshot.json",
	} {
		if !strings.Contains(indexHTML, want) {
			t.Errorf("merged index.html missing %q", want)
		}
	}

	// Verify both models received their own merged model detail pages with their own benchmarks and executors.
	for _, wantModel := range []struct {
		model     string
		slug      string
		instKey   string
		tokPerSec string
		otherName string
	}{
		{
			model:     "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
			slug:      "qwen-qwen3-30b-a3b-gptq-int4",
			instKey:   "inst-qwen3-30b-aaaa1111",
			tokPerSec: "48.50",
			otherName: "google/gemma-4-E4B-it",
		},
		{
			model:     "google/gemma-4-E4B-it",
			slug:      "google-gemma-4-e4b-it",
			instKey:   "inst-gemma4-e4b-bbbb2222",
			tokPerSec: "24.30",
			otherName: "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
		},
	} {
		detail := readProtoJSONFile[pb.ModelDetail](t, filepath.Join(mergedDir, "models", wantModel.slug, "model.json"))
		if detail.GetModel() != wantModel.model || detail.GetSlug() != wantModel.slug {
			t.Errorf("merged model.json for %s got model=%q slug=%q", wantModel.slug, detail.GetModel(), detail.GetSlug())
		}
		if len(detail.GetInstances()) != 1 || detail.GetInstances()[0].GetKey() != wantModel.instKey {
			t.Errorf("merged model.json for %s instances = %+v, want only %s", wantModel.slug, detail.GetInstances(), wantModel.instKey)
		}
		if len(detail.GetBenchmarks()) != 1 || len(detail.GetMeasured()) == 0 {
			t.Errorf("merged model.json for %s missing benchmarks/measured: benchmarks=%d measured=%d", wantModel.slug, len(detail.GetBenchmarks()), len(detail.GetMeasured()))
		}
		modelHTML := readStringFile(t, filepath.Join(mergedDir, "models", wantModel.slug, "index.html"))
		if !strings.Contains(modelHTML, wantModel.tokPerSec) || !strings.Contains(modelHTML, "g2-standard-8") {
			t.Errorf("merged models/%s/index.html missing expected benchmark %q or g2-standard-8", wantModel.slug, wantModel.tokPerSec)
		}
		if strings.Contains(modelHTML, wantModel.otherName) {
			t.Errorf("merged models/%s/index.html leaked unrelated model %q", wantModel.slug, wantModel.otherName)
		}
	}

	assertStaticSiteIntegrity(t, mergedDir, nil)
}

func TestMergeStaticSiteDirsDisambiguatesCollidingKeys(t *testing.T) {
	dirA := filepath.Join(t.TempDir(), "site-a")
	dirB := filepath.Join(t.TempDir(), "site-b")
	mergedDir := filepath.Join(t.TempDir(), "merged")

	exportModelSnapshotForMergeTest(
		t, dirA,
		"shared-inst-key",
		"org/model-a",
		"vxpu-a:bench",
		"2026-12-04T07:00:00Z",
		30.0,
	)
	exportModelSnapshotForMergeTest(
		t, dirB,
		"shared-inst-key",
		"org/model-b",
		"vxpu-b:bench",
		"2026-12-04T07:10:00Z",
		60.0,
	)

	if err := MergeStaticSiteDirs(mergedDir, dirA, dirB); err != nil {
		t.Fatalf("MergeStaticSiteDirs: %v", err)
	}

	status := readProtoJSONFile[pb.RouterStatus](t, filepath.Join(mergedDir, "status.json"))
	if len(status.GetInstances()) != 2 {
		t.Fatalf("merged instances = %d, want 2", len(status.GetInstances()))
	}
	if status.GetInstances()[0].GetKey() != "shared-inst-key" || status.GetInstances()[1].GetKey() != "shared-inst-key-2" {
		t.Errorf("unexpected disambiguated keys: %q, %q", status.GetInstances()[0].GetKey(), status.GetInstances()[1].GetKey())
	}
	est2 := readProtoJSONFile[pb.InstanceEstimates](t, filepath.Join(mergedDir, "instances", "shared-inst-key-2", "estimates.json"))
	if est2.GetKey() != "shared-inst-key-2" {
		t.Errorf("disambiguated estimates.json key = %q, want shared-inst-key-2", est2.GetKey())
	}
	assertStaticSiteIntegrity(t, mergedDir, nil)
}

func TestMergeStaticSiteDirsPreservesGenuineSuffixedKey(t *testing.T) {
	dirA := filepath.Join(t.TempDir(), "site-a")
	dirB := filepath.Join(t.TempDir(), "site-b")
	dirC := filepath.Join(t.TempDir(), "site-c")
	mergedDir := filepath.Join(t.TempDir(), "merged")

	// Snapshot A has "shared-inst-key" for model-a.
	// Snapshot B collides on "shared-inst-key" for model-b.
	// Snapshot C has a genuine "shared-inst-key-2" for model-b with identical MachineKind and PlanHash.
	// Renaming snapshot B's instance must skip the reserved "shared-inst-key-2" and pick "shared-inst-key-3"
	// so snapshot C keeps its genuine key without overwriting or dropping either instance.
	exportModelSnapshotForMergeTest(
		t, dirA,
		"shared-inst-key",
		"org/model-a",
		"vxpu-a:bench",
		"2026-12-04T07:00:00Z",
		30.0,
	)
	exportModelSnapshotForMergeTest(
		t, dirB,
		"shared-inst-key",
		"org/model-b",
		"vxpu-b1:bench",
		"2026-12-04T07:10:00Z",
		60.0,
	)
	exportModelSnapshotForMergeTest(
		t, dirC,
		"shared-inst-key-2",
		"org/model-b",
		"vxpu-b2:bench",
		"2026-12-04T07:20:00Z",
		65.0,
	)

	if err := MergeStaticSiteDirs(mergedDir, dirA, dirB, dirC); err != nil {
		t.Fatalf("MergeStaticSiteDirs: %v", err)
	}

	status := readProtoJSONFile[pb.RouterStatus](t, filepath.Join(mergedDir, "status.json"))
	if len(status.GetInstances()) != 3 {
		t.Fatalf("merged instances = %d, want 3", len(status.GetInstances()))
	}

	want := []struct {
		key      string
		model    string
		artifact string
	}{
		{key: "shared-inst-key", model: "org/model-a", artifact: "vxpu-a:bench"},
		{key: "shared-inst-key-2", model: "org/model-b", artifact: "vxpu-b2:bench"},
		{key: "shared-inst-key-3", model: "org/model-b", artifact: "vxpu-b1:bench"},
	}
	for i, w := range want {
		got := status.GetInstances()[i]
		if got.GetKey() != w.key || got.GetModel() != w.model || got.GetArtifact() != w.artifact {
			t.Errorf("instance[%d] = (%q, %q, %q), want (%q, %q, %q)",
				i, got.GetKey(), got.GetModel(), got.GetArtifact(), w.key, w.model, w.artifact)
		}
		est := readProtoJSONFile[pb.InstanceEstimates](t, filepath.Join(mergedDir, "instances", w.key, "estimates.json"))
		if est.GetKey() != w.key {
			t.Errorf("estimates.json key for %s = %q, want %q", w.key, est.GetKey(), w.key)
		}
	}
	assertStaticSiteIntegrity(t, mergedDir, nil)
}

func TestStaticAndMergeSlugConsistencyWithBenchmarkCollision(t *testing.T) {
	// Snapshot A has FleetModel "org/foo-bar"; Snapshot B has a benchmark-only entry
	// "org/foo_bar" whose normalized base slug collides with "org/foo-bar".
	snapA := &StaticSiteSnapshot{
		Status: &pb.RouterStatus{
			Models: []*pb.FleetModel{{Model: "org/foo-bar"}},
			Instances: []*pb.FleetInstance{{
				Key:   "inst-a",
				Model: "org/foo-bar",
				Phase: pb.InstancePhase_INSTANCE_PHASE_PASSED,
			}},
		},
		Metadata: &pb.StaticSnapshotMetadata{CapturedAtRfc3339: "2026-12-05T00:00:00Z"},
	}
	snapB := &StaticSiteSnapshot{
		Status: &pb.RouterStatus{},
		Metadata: &pb.StaticSnapshotMetadata{
			CapturedAtRfc3339: "2026-12-05T00:01:00Z",
			Benchmarks: []*pb.BenchmarkSummary{{
				Model:       "org/foo_bar",
				MachineKind: "gpu:nvidia l4",
				TokensMatch: true,
				Modes:       []*pb.BenchmarkModeResult{{Name: "Optimized (--goal=speed)", TokPerSec: 50.0, MsPerToken: 20.0}},
			}},
		},
	}

	merged, err := MergeStaticSites(snapA, snapB)
	if err != nil {
		t.Fatalf("MergeStaticSites: %v", err)
	}
	outDir := t.TempDir()
	if err := WriteStaticSite(outDir, merged); err != nil {
		t.Fatalf("WriteStaticSite: %v", err)
	}

	status := readProtoJSONFile[pb.RouterStatus](t, filepath.Join(outDir, "status.json"))
	if len(status.GetModels()) != 1 || len(status.GetInstances()) != 1 {
		t.Fatalf("unexpected merged status: %+v", status)
	}
	modelSlug := status.GetModels()[0].GetSlug()
	instSlug := status.GetInstances()[0].GetModelSlug()
	if modelSlug == "" || modelSlug == "org-foo-bar" {
		t.Fatalf("expected collision-disambiguated slug in status.json, got %q", modelSlug)
	}
	if instSlug != modelSlug {
		t.Errorf("status.json instance ModelSlug = %q, want %q", instSlug, modelSlug)
	}
	if _, err := os.Stat(filepath.Join(outDir, "models", modelSlug, "index.html")); err != nil {
		t.Errorf("expected models/%s/index.html matching status.json slug: %v", modelSlug, err)
	}
	assertStaticSiteIntegrity(t, outDir, nil)
}

func TestMergeStaticSiteDirsPreservesAndPrefersObservedHardwarePlans(t *testing.T) {
	l4Dir := filepath.Join(t.TempDir(), "site-l4")
	h100Dir := filepath.Join(t.TempDir(), "site-h100")
	mergedDir := filepath.Join(t.TempDir(), "merged")

	exportOnMachine := func(outDir, instKey, machineName, machineKind, observedBody, capturedAt string, tokPerSec float64) {
		t.Helper()
		s, _ := newTestMgmtServer(t)
		plan, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
		plan.PlanHash = "plan-" + machineName
		plan.Programs[0].Sites[0].Body = observedBody

		m, err := machines.Lookup(machineName)
		if err != nil {
			t.Fatalf("machines.Lookup(%s): %v", machineName, err)
		}
		endpoint := "10.0.0.1:8080"
		s.executors[endpoint] = executorInfo{
			Endpoint: endpoint,
			Probe:    machines.ProbeOf(m),
			Machine:  m,
		}
		s.registeredModels["Qwen/Qwen3-30B-A3B-GPTQ-Int4"] = modelRef{
			Model:    "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
			Commit:   "1234567890abcdef",
			Artifact: "vxpu-qwen3-30b:bench",
		}
		s.keyModel[instKey] = s.registeredModels["Qwen/Qwen3-30B-A3B-GPTQ-Int4"]
		s.reconciler.instances.Store(instKey, &instanceState{
			desired: &InstanceDesired{
				Key:        instKey,
				Model:      "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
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
			endpoint: endpoint,
			plan:     plan,
		})
		meta := &pb.StaticSnapshotMetadata{
			Commit:            "deadbeef1234567890abcdef",
			CapturedAtRfc3339: capturedAt,
			Source:            "vxpu-bench",
			Hardware:          machineKind,
			Benchmarks: []*pb.BenchmarkSummary{
				{
					Model:       "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
					Machine:     machineName,
					MachineKind: machineKind,
					TokensMatch: true,
					Modes: []*pb.BenchmarkModeResult{
						{Name: "Optimized (--goal=speed)", TokPerSec: tokPerSec, MsPerToken: 1000.0 / tokPerSec},
					},
				},
			},
		}
		if err := s.ExportStaticSite(outDir, meta); err != nil {
			t.Fatalf("ExportStaticSite(%s): %v", machineName, err)
		}
	}

	// Snapshot A was benchmarked on L4 (g2-standard-8) with a custom observed body "l4_observed_fp8";
	// Snapshot B was benchmarked on H100 (a3-highgpu-8g) with a custom observed body "h100_observed_fp8".
	// Both snapshots use the same raw instance key to also verify key remapping inside HardwarePlans.
	exportOnMachine(l4Dir, "shared-key", "g2-standard-8", "gpu:nvidia l4", "l4_observed_fp8", "2026-12-05T01:00:00Z", 76.8)
	exportOnMachine(h100Dir, "shared-key", "a3-highgpu-8g", "gpu:nvidia h100 80gb", "h100_observed_fp8", "2026-12-05T02:00:00Z", 320.0)

	if err := MergeStaticSiteDirs(mergedDir, l4Dir, h100Dir); err != nil {
		t.Fatalf("MergeStaticSiteDirs: %v", err)
	}

	slug := ModelSlug("Qwen/Qwen3-30B-A3B-GPTQ-Int4")
	l4Plan := readProtoJSONFile[pb.ModelHardwarePlan](t, filepath.Join(mergedDir, "models", slug, "plans", "g2-standard-8", "plan.json"))
	if l4Plan.GetSource() != pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MEASURED {
		t.Errorf("merged L4 plan source = %v, want MEASURED", l4Plan.GetSource())
	}
	if l4Plan.GetInstanceKey() != "shared-key" {
		t.Errorf("merged L4 plan InstanceKey = %q, want shared-key", l4Plan.GetInstanceKey())
	}
	if got := l4Plan.GetTree().GetSegments()[0].GetCallSites()[0].GetBody(); got != "l4_observed_fp8" {
		t.Errorf("merged L4 plan body = %q, want l4_observed_fp8", got)
	}

	h100Plan := readProtoJSONFile[pb.ModelHardwarePlan](t, filepath.Join(mergedDir, "models", slug, "plans", "a3-highgpu-8g", "plan.json"))
	if h100Plan.GetSource() != pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MEASURED {
		t.Errorf("merged H100 plan source = %v, want MEASURED", h100Plan.GetSource())
	}
	if h100Plan.GetInstanceKey() != "shared-key-2" {
		t.Errorf("merged H100 plan InstanceKey = %q, want remapped shared-key-2", h100Plan.GetInstanceKey())
	}
	if got := h100Plan.GetTree().GetSegments()[0].GetCallSites()[0].GetBody(); got != "h100_observed_fp8" {
		t.Errorf("merged H100 plan body = %q, want h100_observed_fp8", got)
	}

	cpuPlan := readProtoJSONFile[pb.ModelHardwarePlan](t, filepath.Join(mergedDir, "models", slug, "plans", "c3d-standard-60", "plan.json"))
	if cpuPlan.GetSource() != pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MODELED {
		t.Errorf("merged CPU plan source = %v, want MODELED", cpuPlan.GetSource())
	}
	if got := cpuPlan.GetTree().GetSegments()[0].GetCallSites()[0].GetBody(); got != "reference" {
		t.Errorf("merged CPU plan body = %q, want reference", got)
	}

	assertStaticSiteIntegrity(t, mergedDir, nil)
}

func TestMergeStaticSiteDirsReplacesModeledTreeWhenLegacySnapshotHasObservedInstance(t *testing.T) {
	l4Dir := filepath.Join(t.TempDir(), "site-l4")
	legacyH100Dir := filepath.Join(t.TempDir(), "site-h100-legacy")
	mergedDir := filepath.Join(t.TempDir(), "merged")

	// Export a full snapshot on L4 (contains modeled plans for every other machine, including a3-highgpu-8g).
	exportModelSnapshotForMergeTest(
		t, l4Dir,
		"inst-l4",
		"Qwen/Qwen3-30B-A3B-GPTQ-Int4",
		"vxpu-qwen3-30b:bench",
		"2026-12-05T01:00:00Z",
		76.8,
	)

	// Export a second snapshot on H100 with a distinct observed body and plan hash,
	// then remove its models/*/plans directory to simulate a snapshot exported before per-machine plans existed.
	s, _ := newTestMgmtServer(t)
	plan, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	plan.PlanHash = "h100-legacy-observed-hash"
	plan.Programs[0].Sites[0].Body = "h100_legacy_observed_body"
	h100, err := machines.Lookup("a3-highgpu-8g")
	if err != nil {
		t.Fatalf("machines.Lookup(a3-highgpu-8g): %v", err)
	}
	s.executors["10.0.0.9:8080"] = executorInfo{
		Endpoint: "10.0.0.9:8080",
		Probe:    machines.ProbeOf(h100),
		Machine:  h100,
	}
	s.registeredModels["Qwen/Qwen3-30B-A3B-GPTQ-Int4"] = modelRef{
		Model:    "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
		Commit:   "cafebabe12345678",
		Artifact: "vxpu-qwen3-30b:bench",
	}
	s.keyModel["inst-h100"] = s.registeredModels["Qwen/Qwen3-30B-A3B-GPTQ-Int4"]
	s.reconciler.instances.Store("inst-h100", &instanceState{
		desired: &InstanceDesired{
			Key:        "inst-h100",
			Model:      "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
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
		endpoint: "10.0.0.9:8080",
		plan:     plan,
	})
	if err := s.ExportStaticSite(legacyH100Dir, &pb.StaticSnapshotMetadata{
		CapturedAtRfc3339: "2026-12-05T02:00:00Z",
		Source:            "vxpu-bench",
		Hardware:          "gpu:nvidia h100 80gb",
	}); err != nil {
		t.Fatalf("ExportStaticSite(legacyH100): %v", err)
	}
	slug := ModelSlug("Qwen/Qwen3-30B-A3B-GPTQ-Int4")
	if err := os.RemoveAll(filepath.Join(legacyH100Dir, "models", slug, "plans")); err != nil {
		t.Fatalf("RemoveAll legacy plans dir: %v", err)
	}

	if err := MergeStaticSiteDirs(mergedDir, l4Dir, legacyH100Dir); err != nil {
		t.Fatalf("MergeStaticSiteDirs: %v", err)
	}

	h100Plan := readProtoJSONFile[pb.ModelHardwarePlan](t, filepath.Join(mergedDir, "models", slug, "plans", "a3-highgpu-8g", "plan.json"))
	if h100Plan.GetSource() != pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_OBSERVED {
		t.Errorf("merged H100 plan source = %v, want OBSERVED", h100Plan.GetSource())
	}
	if h100Plan.GetInstanceKey() != "inst-h100" {
		t.Errorf("merged H100 InstanceKey = %q, want inst-h100", h100Plan.GetInstanceKey())
	}
	if h100Plan.GetPlanHash() != "h100-legacy-observed-hash" {
		t.Errorf("merged H100 PlanHash = %q, want h100-legacy-observed-hash", h100Plan.GetPlanHash())
	}
	if gotBody := h100Plan.GetTree().GetSegments()[0].GetCallSites()[0].GetBody(); gotBody != "h100_legacy_observed_body" {
		t.Errorf("merged H100 Tree body = %q, want h100_legacy_observed_body (must overwrite modeled tree)", gotBody)
	}

	// Verify same-source tie-breaking prefers a plan backed by an InstanceKey.
	benchOnly := &pb.ModelHardwarePlan{
		Source: pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MEASURED,
		Tree:   &planpb.ModelTree{Model: "m"},
	}
	backed := &pb.ModelHardwarePlan{
		Source:      pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MEASURED,
		InstanceKey: "inst-h100",
		Tree:        &planpb.ModelTree{Model: "m"},
	}
	if !isPreferredMergedHardwarePlan(backed, benchOnly) {
		t.Errorf("expected same-source plan with InstanceKey to be preferred over unbacked plan")
	}
	if isPreferredMergedHardwarePlan(benchOnly, backed) {
		t.Errorf("expected unbacked same-source plan not to replace plan with InstanceKey")
	}

	assertStaticSiteIntegrity(t, mergedDir, nil)
}

func TestMergeStaticSiteDirsHeterogeneousAccelerators(t *testing.T) {
	tmp := t.TempDir()
	gpuDir := filepath.Join(tmp, "gpu-l4")
	tpuDir := filepath.Join(tmp, "tpu-v6e")
	mergedDir := filepath.Join(tmp, "merged")

	_, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	l4, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup(g2-standard-8): %v", err)
	}
	tpu, err := machines.Lookup("ct6e-standard-1t")
	if err != nil {
		t.Fatalf("machines.Lookup(ct6e-standard-1t): %v", err)
	}

	const (
		modelName = "org/hetero-model"
		sharedKey = "inst-shared-artifact-key"
	)

	exportOne := func(outDir string, m *machines.Machine, planHash string, msPerTok, benchTok float64, ts string) {
		t.Helper()
		s, _ := newTestMgmtServer(t)
		ref := modelRef{Model: modelName, Commit: "abcdef0123456789", Artifact: "vxpu-org-hetero:test"}
		s.registeredModels[modelName] = ref
		s.keyModel[sharedKey] = ref
		s.executors["10.0.0.1:35001"] = executorInfo{
			Endpoint: "10.0.0.1:35001",
			Probe:    machines.ProbeOf(m),
			Machine:  m,
		}
		s.reconciler.instances.Store(sharedKey, &instanceState{
			desired: &InstanceDesired{
				Key:        sharedKey,
				Model:      modelName,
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
				PlanHash:           planHash,
			},
			endpoint: "10.0.0.1:35001",
		})
		s.recordInstanceMetrics(sharedKey, 20, msPerTok)
		mk, err := executorMachineKind(&executorInfo{Probe: machines.ProbeOf(m), Machine: m})
		if err != nil {
			t.Fatalf("executorMachineKind(%s): %v", m.Name, err)
		}
		meta := &pb.StaticSnapshotMetadata{
			Commit:            "abcdef0123456789",
			CapturedAtRfc3339: ts,
			Source:            "vxpu-bench",
			Hardware:          mk,
			Benchmarks: []*pb.BenchmarkSummary{{
				Model:       modelName,
				Machine:     m.Name,
				MachineKind: mk,
				TokensMatch: true,
				Modes: []*pb.BenchmarkModeResult{{
					Name:       "Optimized (--goal=speed)",
					TokPerSec:  benchTok,
					MsPerToken: 1000.0 / benchTok,
					PlanHash:   planHash + "-bench",
				}},
			}},
		}
		if err := s.ExportStaticSite(outDir, meta); err != nil {
			t.Fatalf("ExportStaticSite(%s): %v", m.Name, err)
		}
	}

	exportOne(gpuDir, l4, "plan-gpu", 19.0, 54.0, "2026-12-14T10:00:00Z")
	exportOne(tpuDir, tpu, "plan-tpu", 7.0, 148.0, "2026-12-14T10:05:00Z")

	if err := MergeStaticSiteDirs(mergedDir, gpuDir, tpuDir); err != nil {
		t.Fatalf("MergeStaticSiteDirs: %v", err)
	}

	status := readProtoJSONFile[pb.RouterStatus](t, filepath.Join(mergedDir, "status.json"))
	if len(status.GetInstances()) != 2 {
		t.Fatalf("merged len(Instances) = %d, want 2 (GPU + TPU must not collide)", len(status.GetInstances()))
	}
	if len(status.GetModels()) != 1 {
		t.Fatalf("merged len(Models) = %d, want 1", len(status.GetModels()))
	}
	fm := status.GetModels()[0]
	if fm.GetActiveExecutorCount() != 2 {
		t.Errorf("merged FleetModel.ActiveExecutorCount = %d, want 2", fm.GetActiveExecutorCount())
	}
	if len(fm.GetActiveHardware()) != 2 {
		t.Fatalf("merged FleetModel.ActiveHardware = %v, want 2 entries (GPU + TPU)", fm.GetActiveHardware())
	}

	slug := ModelSlug(modelName)
	detail := readProtoJSONFile[pb.ModelDetail](t, filepath.Join(mergedDir, "models", slug, "model.json"))
	if len(detail.GetActiveHardware()) != 2 {
		t.Fatalf("merged ModelDetail.ActiveHardware = %v, want 2", detail.GetActiveHardware())
	}
	estByMachine := make(map[string]*pb.HardwareEstimate, len(detail.GetEstimates()))
	for _, e := range detail.GetEstimates() {
		estByMachine[e.GetMachine()] = e
	}
	if !estByMachine["g2-standard-8"].GetIsCurrent() || !estByMachine["ct6e-standard-1t"].GetIsCurrent() {
		t.Errorf("expected both g2-standard-8 and ct6e-standard-1t marked IsCurrent in merged model.json")
	}
	measuredMachines := make(map[string]int)
	for _, pt := range detail.GetMeasured() {
		measuredMachines[pt.GetMachine()]++
	}
	if measuredMachines["g2-standard-8"] < 2 || measuredMachines["ct6e-standard-1t"] < 2 {
		t.Errorf("merged measured overlays by machine = %v, want both GPU and TPU benchmark+live points", measuredMachines)
	}

	modelHTML, err := os.ReadFile(filepath.Join(mergedDir, "models", slug, "index.html"))
	if err != nil {
		t.Fatalf("ReadFile merged model index.html: %v", err)
	}
	for _, want := range []string{"g2-standard-8", "ct6e-standard-1t", "badge-gpu", "badge-tpu", "Predicted (TPU)"} {
		if !strings.Contains(string(modelHTML), want) {
			t.Errorf("merged model index.html missing %q", want)
		}
	}

	assertStaticSiteIntegrity(t, mergedDir, nil)
}

func TestMergeStaticSitesPreservesWorkers(t *testing.T) {
	snapA := &StaticSiteSnapshot{
		Metadata: &pb.StaticSnapshotMetadata{Source: "cluster-a"},
		Status: &pb.RouterStatus{
			Workers: []*pb.WorkerPodInfo{
				{
					PodName:        "vxpu-executor-worker",
					Endpoint:       "10.0.0.1:50052",
					Device:         "cuda:0",
					ActiveSessions: 1,
				},
			},
		},
	}
	snapAUpdated := &StaticSiteSnapshot{
		Metadata: &pb.StaticSnapshotMetadata{Source: "cluster-a"},
		Status: &pb.RouterStatus{
			Workers: []*pb.WorkerPodInfo{
				{
					PodName:        "vxpu-executor-worker",
					Endpoint:       "10.0.0.1:50052",
					Device:         "cuda:0",
					ActiveSessions: 3,
					Tiers: []*pb.MemoryTierInfo{
						{Tier: pb.MemoryTier_MEMORY_TIER_DEVICE, UsedBytes: 128 * 1024 * 1024, HandleCount: 5},
					},
				},
			},
		},
	}
	snapB := &StaticSiteSnapshot{
		Metadata: &pb.StaticSnapshotMetadata{Source: "cluster-b"},
		Status: &pb.RouterStatus{
			Workers: []*pb.WorkerPodInfo{
				{
					PodName:        "vxpu-executor-worker",
					Endpoint:       "10.1.0.2:50052",
					Device:         "cuda:0",
					ActiveSessions: 2,
				},
			},
		},
	}

	merged, err := MergeStaticSites(snapA, snapB, snapAUpdated)
	if err != nil {
		t.Fatalf("MergeStaticSites: %v", err)
	}
	workers := merged.Status.GetWorkers()
	if len(workers) != 2 {
		t.Fatalf("len(merged.Status.Workers) = %d, want 2: %+v", len(workers), workers)
	}
	if workers[0].GetEndpoint() != "10.0.0.1:50052" || workers[0].GetActiveSessions() != 3 {
		t.Fatalf("workers[0] = (%q, sessions=%d), want (10.0.0.1:50052, sessions=3)", workers[0].GetEndpoint(), workers[0].GetActiveSessions())
	}
	if workers[1].GetEndpoint() != "10.1.0.2:50052" || workers[1].GetActiveSessions() != 2 {
		t.Fatalf("workers[1] = (%q, sessions=%d), want (10.1.0.2:50052, sessions=2)", workers[1].GetEndpoint(), workers[1].GetActiveSessions())
	}
	// Mutating the source snapshot must not mutate the merged copy.
	snapAUpdated.Status.Workers[0].ActiveSessions = 99
	if workers[0].GetActiveSessions() != 3 {
		t.Fatalf("merged worker aliased source snapshot: active_sessions = %d, want 3", workers[0].GetActiveSessions())
	}

	outDir := filepath.Join(t.TempDir(), "merged")
	if err := WriteStaticSite(outDir, merged); err != nil {
		t.Fatalf("WriteStaticSite: %v", err)
	}
	written := readProtoJSONFile[pb.RouterStatus](t, filepath.Join(outDir, "status.json"))
	if len(written.GetWorkers()) != 2 {
		t.Fatalf("written status.json workers = %d, want 2", len(written.GetWorkers()))
	}
	indexHTML, err := os.ReadFile(filepath.Join(outDir, "index.html"))
	if err != nil {
		t.Fatalf("ReadFile index.html: %v", err)
	}
	for _, want := range []string{"10.0.0.1:50052", "10.1.0.2:50052", "128.0 MiB"} {
		if !strings.Contains(string(indexHTML), want) {
			t.Errorf("merged index.html missing %q", want)
		}
	}
}
