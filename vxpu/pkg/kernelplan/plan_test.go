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

package kernelplan

import (
	"archive/zip"
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"

	"github.com/gke-labs/generation-ai/vxpu/internal/testenv"
	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

const testTreeCommit = "0123456789abcdef0123456789abcdef01234567"

// The testdata fixture is modelled on the exporter's output: the names, dtypes,
// ranks and expert-bank structure as export_deepseek_v41 writes them; the wo_a,
// wo_b, scale and expert shapes are the real artifact's, the other shapes are
// illustrative.
func TestEmitGolden(t *testing.T) {
	fixtureDir := filepath.Join("testdata")
	plan, err := Emit(fixtureDir, testTreeCommit, nil)
	if err != nil {
		t.Fatalf("Emit failed: %v", err)
	}

	binData, err := Marshal(plan)
	if err != nil {
		t.Fatalf("Marshal failed: %v", err)
	}
	var parsedBin planpb.PlanFile
	if err := proto.Unmarshal(binData, &parsedBin); err != nil {
		t.Fatalf("Unmarshal failed: %v", err)
	}
	if len(parsedBin.Programs) != len(plan.Programs) {
		t.Fatalf("len(parsedBin.Programs) = %d, want %d", len(parsedBin.Programs), len(plan.Programs))
	}
	if len(PrimaryProgram(&parsedBin).Sites) != len(PrimaryProgram(plan).Sites) {
		t.Errorf("len(parsedBin sites) = %d, want %d", len(PrimaryProgram(&parsedBin).Sites), len(PrimaryProgram(plan).Sites))
	}

	data, err := MarshalAsJSON(plan)
	if err != nil {
		t.Fatalf("MarshalAsJSON failed: %v", err)
	}

	goldenPath := filepath.Join(fixtureDir, "golden_plan.json")
	goldenBytes, err := os.ReadFile(goldenPath)
	if err != nil {
		if os.IsNotExist(err) {
			if err := os.WriteFile(goldenPath, data, 0644); err != nil {
				t.Fatalf("WriteFile golden failed: %v", err)
			}
			goldenBytes = data
		} else {
			t.Fatalf("ReadFile golden failed: %v", err)
		}
	}

	if !bytes.Equal(data, goldenBytes) {
		t.Errorf("emitted plan does not match golden file %s\ngot:\n%s\nwant:\n%s", goldenPath, string(data), string(goldenBytes))
	}
}

func TestLinearGEMVFiltering(t *testing.T) {
	fixtureDir := filepath.Join("testdata")
	plan, err := Emit(fixtureDir, testTreeCommit, nil)
	if err != nil {
		t.Fatalf("Emit failed: %v", err)
	}

	prog := PrimaryProgram(plan)
	var gemvSites []string
	for _, s := range prog.Sites {
		if s.Kind == planpb.SiteKind_SITE_KIND_DENSE_GEMV {
			gemvSites = append(gemvSites, s.Id)
		}
	}

	wantGEMV := []string{
		"model.head.weight",
		"model.layers.0.attn.wkv.weight",
		"model.layers.0.attn.wo_a.weight",
		"model.layers.0.attn.wo_b.weight",
		"model.layers.0.attn.wq_a.weight",
		"model.layers.0.attn.wq_b.weight",
		"model.layers.0.ffn.gate.weight",
		"model.layers.0.ffn.shared_experts.w1.weight",
		"model.layers.1.attn.wo_a.weight",
		"model.layers.1.attn.wo_b.weight",
		"model.layers.1.attn.wq_a.weight",
		"model.layers.1.ffn.gate.weight",
	}
	if !slices.Equal(gemvSites, wantGEMV) {
		t.Errorf("gemvSites = %v, want %v", gemvSites, wantGEMV)
	}

	for _, s := range prog.Sites {
		if s.Id == "model.embed.weight" || s.Id == "model.layers.0.attn.wo_a.scale" || s.Id == "model.layers.0.hc_attn_scale" {
			t.Errorf("non-linear or scale tensor %q should not be emitted as a site", s.Id)
		}
	}
}

func TestStackedMoEExpertSites(t *testing.T) {
	manifest := []byte(`{
		"tensors": {
			"model.layers.0.mlp.experts.0.down_proj.weight": {"shape": [2048, 768]},
			"model.layers.0.mlp.experts.0.gate_proj.weight": {"shape": [768, 2048]}
		}
	}`)
	binding := []byte(`{
		"bound": {},
		"stacked": {
			"model.layers.0.mlp.experts.gate_up_proj": {
				"parts": [
					["model.layers.0.mlp.experts.0.gate_proj.weight"],
					["model.layers.0.mlp.experts.0.gate_proj.weight"]
				]
			},
			"model.layers.0.mlp.experts.down_proj": {
				"parts": [
					["model.layers.0.mlp.experts.0.down_proj.weight"],
					["model.layers.0.mlp.experts.0.down_proj.weight"]
				]
			}
		}
	}`)

	// Run multiple times to verify deterministic selection (down_proj sorts before gate_up_proj)
	for range 50 {
		plan, err := EmitFromArtifact(manifest, binding, testTreeCommit, nil)
		if err != nil {
			t.Fatalf("EmitFromArtifact failed: %v", err)
		}

		var expertSites []*planpb.PlanSite
		for _, s := range PrimaryProgram(plan).Sites {
			if s.Kind == planpb.SiteKind_SITE_KIND_EXPERT_OP {
				expertSites = append(expertSites, s)
			}
		}
		if len(expertSites) != 1 {
			t.Fatalf("expected 1 expert site, got %d", len(expertSites))
		}
		site := expertSites[0]
		if site.Id != "layers.0.experts" {
			t.Errorf("site.Id = %q, want layers.0.experts", site.Id)
		}
		wantShape := []int32{2, 2048, 768}
		if !slices.Equal(site.Shape, wantShape) {
			t.Fatalf("site.Shape = %v, want %v", site.Shape, wantShape)
		}
	}
}

func TestUnknownVersionRefused(t *testing.T) {
	tmpDir := t.TempDir()
	invalidJSON := []byte(`{
		"format": "vxpu-plan/unknown",
		"artifact_md5": "abc123",
		"tree_commit": "commit456",
		"programs": []
	}`)
	invFile := filepath.Join(tmpDir, "invalid.json")
	if err := os.WriteFile(invFile, invalidJSON, 0644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	if _, err := ReadPlan(invFile); err == nil {
		t.Error("expected error for unknown plan format, got nil")
	}

	unversionedJSON := []byte(`{
		"unknown_field": "foo",
		"artifact_md5": "abc123",
		"tree_commit": "commit456",
		"programs": []
	}`)
	unvFile := filepath.Join(tmpDir, "unversioned.json")
	if err := os.WriteFile(unvFile, unversionedJSON, 0644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	if _, err := ReadPlan(unvFile); err == nil {
		t.Error("expected error for unversioned plan format with unknown field, got nil")
	}
}

func TestRefuseUnknownTreeCommit(t *testing.T) {
	manifest := []byte(`{"tensors": {}}`)
	binding := []byte(`{"bound": {}}`)

	if _, err := EmitFromArtifact(manifest, binding, "unknown", nil); err == nil {
		t.Error("expected error refusing unknown tree_commit, got nil")
	}
	if _, err := EmitFromArtifact(manifest, binding, "", nil); err == nil {
		t.Error("expected error refusing empty tree_commit, got nil")
	}
}

func TestKernelTableRoundTrip(t *testing.T) {
	gpu := "NVIDIA H100"
	gemvRows := int32(16)
	fp4Native := false
	kt := &planpb.KernelTable{
		Gpu: &gpu,
		Knobs: &planpb.Knobs{
			GEMV_ROWS_MAX: &gemvRows,
			FP4_NATIVE:    &fp4Native,
		},
		Sites: []*planpb.SiteEntry{
			{Op: "vxpu::fp8_linear", Site: ptr("model.layers.1.engram.wkv"), Impl: "reference"},
			{Op: "vxpu::fp8_linear", Shapes: ptr("1x8->16"), Impl: "reference"},
			{Op: "vxpu::rotary", Impl: "reference"},
		},
	}

	data, err := MarshalKernelTableAsJSON(kt)
	if err != nil {
		t.Fatalf("MarshalKernelTableAsJSON failed: %v", err)
	}

	parsed, err := ParseKernelTable(data)
	if err != nil {
		t.Fatalf("ParseKernelTable failed: %v", err)
	}
	if parsed.GetGpu() != gpu {
		t.Errorf("parsed gpu = %q, want %q", parsed.GetGpu(), gpu)
	}
	if parsed.GetKnobs().GetGEMV_ROWS_MAX() != 16 {
		t.Errorf("parsed GEMV_ROWS_MAX = %d, want 16", parsed.GetKnobs().GetGEMV_ROWS_MAX())
	}
	if parsed.GetKnobs().GetFP4_NATIVE() != false {
		t.Errorf("parsed FP4_NATIVE = %v, want false", parsed.GetKnobs().GetFP4_NATIVE())
	}
	if len(parsed.Sites) != 3 {
		t.Fatalf("parsed sites length = %d, want 3", len(parsed.Sites))
	}
}

func TestKnobTypes(t *testing.T) {
	types := KnobTypes()
	if len(types) != 53 {
		t.Fatalf("KnobTypes count = %d, want 53", len(types))
	}
	if types["GEMV_ROWS_MAX"] != protoreflect.Int32Kind {
		t.Errorf("GEMV_ROWS_MAX kind = %v, want Int32Kind", types["GEMV_ROWS_MAX"])
	}
	if types["FP4_NATIVE"] != protoreflect.BoolKind {
		t.Errorf("FP4_NATIVE kind = %v, want BoolKind", types["FP4_NATIVE"])
	}
}

func TestRunRecordHasPlanStructureAndMeasurements(t *testing.T) {
	var rec planpb.PlanFile
	if err := ReadJSON(filepath.Join("testdata", "run_record.json"), &rec); err != nil {
		t.Fatalf("ReadJSON run_record.json failed: %v", err)
	}

	binData, err := Marshal(&rec)
	if err != nil {
		t.Fatalf("Marshal failed: %v", err)
	}

	var parsedRec planpb.PlanFile
	if err := proto.Unmarshal(binData, &parsedRec); err != nil {
		t.Fatalf("proto.Unmarshal failed: %v", err)
	}

	if parsedRec.GetArtifactMd5() != "artifact123" {
		t.Errorf("artifact_md5 = %q, want artifact123", parsedRec.GetArtifactMd5())
	}
	if parsedRec.GetTreeCommit() != "commit456" {
		t.Errorf("tree_commit = %q, want commit456", parsedRec.GetTreeCommit())
	}
	parsedProg := PrimaryProgram(&parsedRec)
	if parsedProg == nil {
		t.Fatal("parsedRec has no primary program")
	}
	if len(parsedProg.Sites) != 2 {
		t.Fatalf("sites length = %d, want 2", len(parsedProg.Sites))
	}

	// For each call site of the plan: what was chosen and what was measured,
	// in one place, with no join by name.
	recProg := PrimaryProgram(&rec)
	site0 := recProg.Sites[0]
	if site0.Id != "layers.0.experts" {
		t.Errorf("site0.Id = %q, want layers.0.experts", site0.Id)
	}
	if site0.Strategy != "fused" {
		t.Errorf("site0.Strategy = %q, want fused", site0.Strategy)
	}
	if site0.Stats == nil {
		t.Fatal("site0.Stats is nil, want non-nil")
	}
	if site0.Stats.MeasuredUs == nil {
		t.Fatal("site0.Stats.MeasuredUs is nil, want non-nil")
	}
	if *site0.Stats.MeasuredUs != 42.5 {
		t.Errorf("*site0.Stats.MeasuredUs = %f, want 42.5", *site0.Stats.MeasuredUs)
	}

	site1 := recProg.Sites[1]
	if site1.Id != "model.layers.0.attn.wo_a.weight" {
		t.Errorf("site1.Id = %q, want model.layers.0.attn.wo_a.weight", site1.Id)
	}
	if site1.Strategy != "default" {
		t.Errorf("site1.Strategy = %q, want default", site1.Strategy)
	}
	// An unmeasured site reads back with no measurement field set.
	if site1.Stats != nil {
		t.Errorf("site1.Stats = %v, want nil (not measured)", site1.Stats)
	}

	// Plan-level measurements:
	if rec.Stats == nil {
		t.Fatal("rec.Stats is nil, want non-nil")
	}
	if rec.Stats.PlanHash == nil || *rec.Stats.PlanHash != "hash789" {
		t.Errorf("PlanHash = %v, want hash789", rec.Stats.PlanHash)
	}
	if rec.Stats.MedianStepMs == nil || *rec.Stats.MedianStepMs != 15.5 {
		t.Errorf("MedianStepMs = %v, want 15.5", rec.Stats.MedianStepMs)
	}
	if rec.Stats.TokensAStreamAStep == nil || *rec.Stats.TokensAStreamAStep != 1.0 {
		t.Errorf("TokensAStreamAStep = %v, want 1.0", rec.Stats.TokensAStreamAStep)
	}
	if rec.Stats.AcceptedDraftsAStep == nil || *rec.Stats.AcceptedDraftsAStep != 0.75 {
		t.Errorf("AcceptedDraftsAStep = %v, want 0.75", rec.Stats.AcceptedDraftsAStep)
	}
	if rec.Stats.GetKnobs().GetGEMV_ROWS_MAX() != 32 {
		t.Errorf("GEMV_ROWS_MAX = %d, want 32", rec.Stats.GetKnobs().GetGEMV_ROWS_MAX())
	}
	if !rec.Stats.GetChecks()["exactness"] || rec.Stats.GetChecks()["bounds"] {
		t.Errorf("Checks = %v, want exactness:true, bounds:false", rec.Stats.GetChecks())
	}
	if len(rec.Stats.PerCardPeakMemory) != 1 || rec.Stats.PerCardPeakMemory[0] != 524288000 {
		t.Errorf("PerCardPeakMemory = %v, want [524288000]", rec.Stats.PerCardPeakMemory)
	}
	if rec.Stats.PerClassDeviceTimes["dense"] != 12.3 {
		t.Errorf("PerClassDeviceTimes[dense] = %v, want 12.3", rec.Stats.PerClassDeviceTimes["dense"])
	}

	// Round-trip marshal
	marshaled, err := Marshal(&rec)
	if err != nil {
		t.Fatalf("Marshal failed: %v", err)
	}
	var reparsed planpb.PlanFile
	if err := proto.Unmarshal(marshaled, &reparsed); err != nil {
		t.Fatalf("proto.Unmarshal failed: %v", err)
	}
	if PrimaryProgram(&reparsed).Sites[0].GetStats().GetMeasuredUs() != 42.5 {
		t.Errorf("reparsed site0 measured_us = %f, want 42.5", PrimaryProgram(&reparsed).Sites[0].GetStats().GetMeasuredUs())
	}
}

func TestPlanWithoutRunHasNoMeasurements(t *testing.T) {
	fixtureDir := filepath.Join("testdata")
	plan, err := Emit(fixtureDir, testTreeCommit, nil)
	if err != nil {
		t.Fatalf("Emit failed: %v", err)
	}

	// Top-level run measurements must be nil
	if plan.Stats != nil {
		t.Errorf("plan.Stats = %v, want nil", plan.Stats)
	}

	// Every site's Stats must be nil (not measured != 0)
	for _, prog := range plan.Programs {
		for _, site := range prog.Sites {
			if site.Stats != nil {
				t.Errorf("site %q has Stats = %v, want nil", site.Id, site.Stats)
			}
		}
	}
}

// TestReadKernelRecord verifies that Go can read a lowering KernelRecord document in JSON and binary format.
func TestReadKernelRecord(t *testing.T) {
	tmpDir := t.TempDir()
	rec := &planpb.KernelRecord{
		Device: "cpu",
		Sites: []*planpb.SiteRecord{
			{
				Op:                "vxpu::hc_sinkhorn",
				Node:              "hc_sinkhorn",
				Site:              ptr("model.layers.0"),
				Shapes:            ptr("tokens=1 hc=4"),
				Layer:             ptr(int32(0)),
				SinkhornSupported: ptr(true),
				Bytes: &planpb.SiteBytes{
					Weights:     108,
					Activations: 192,
				},
			},
		},
	}
	jsonData, err := MarshalAsJSON(rec)
	if err != nil {
		t.Fatalf("MarshalAsJSON: %v", err)
	}
	jsonPath := filepath.Join(tmpDir, "record.json")
	if err := os.WriteFile(jsonPath, jsonData, 0644); err != nil {
		t.Fatalf("WriteFile record.json: %v", err)
	}
	kr, err := ReadKernelRecord(jsonPath)
	if err != nil {
		t.Fatalf("ReadKernelRecord failed: %v", err)
	}

	binData, err := proto.Marshal(kr)
	if err != nil {
		t.Fatalf("proto.Marshal failed: %v", err)
	}
	tmpFile := filepath.Join(tmpDir, "record.pb")
	if err := os.WriteFile(tmpFile, binData, 0644); err != nil {
		t.Fatalf("WriteFile failed: %v", err)
	}
	parsedKR, err := ReadKernelRecord(tmpFile)
	if err != nil {
		t.Fatalf("ReadKernelRecord binary failed: %v", err)
	}

	if len(parsedKR.Sites) != 1 {
		t.Fatalf("len(parsedKR.Sites) = %d, want 1", len(parsedKR.Sites))
	}

	s0 := parsedKR.Sites[0]
	if s0.Op != "vxpu::hc_sinkhorn" {
		t.Errorf("s0.Op = %q, want vxpu::hc_sinkhorn", s0.Op)
	}
	if s0.GetSite() != "model.layers.0" {
		t.Errorf("s0.Site = %q, want model.layers.0", s0.GetSite())
	}
	if s0.Node != "hc_sinkhorn" {
		t.Errorf("s0.Node = %q, want hc_sinkhorn", s0.Node)
	}
	if s0.GetShapes() != "tokens=1 hc=4" {
		t.Errorf("s0.Shapes = %q, want tokens=1 hc=4", s0.GetShapes())
	}
	if s0.GetLayer() != 0 {
		t.Errorf("s0.Layer = %d, want 0", s0.GetLayer())
	}
	if s0.Bytes == nil || s0.Bytes.Weights != 108 || s0.Bytes.Activations != 192 {
		t.Errorf("s0.Bytes = %+v, want weights:108, activations:192", s0.Bytes)
	}
	if !s0.GetSinkhornSupported() {
		t.Errorf("s0.SinkhornSupported = %v, want true", s0.GetSinkhornSupported())
	}
}

func TestReadKernelCatalogFixture(t *testing.T) {
	cat, err := ReadKernelCatalog("catalog")
	if err != nil {
		t.Fatalf("ReadKernelCatalog(catalog) failed: %v", err)
	}
	if len(cat.Bodies) == 0 {
		t.Fatalf("len(cat.Bodies) = 0, want > 0")
	}

	defCat, err := DefaultKernelCatalog()
	if err != nil {
		t.Fatalf("DefaultKernelCatalog failed: %v", err)
	}
	if !proto.Equal(cat, defCat) {
		t.Fatalf("DefaultKernelCatalog differs from ReadKernelCatalog(catalog)")
	}

	entries, err := os.ReadDir("catalog")
	if err != nil {
		t.Fatalf("ReadDir(catalog) failed: %v", err)
	}
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		wantOp := "vxpu::" + strings.TrimSuffix(entry.Name(), ".json")
		fileCat, err := ReadKernelCatalog(filepath.Join("catalog", entry.Name()))
		if err != nil {
			t.Fatalf("ReadKernelCatalog(%s) failed: %v", entry.Name(), err)
		}
		if len(fileCat.Bodies) == 0 {
			t.Errorf("catalog/%s has no bodies", entry.Name())
		}
		for _, b := range fileCat.Bodies {
			if b.Op != wantOp {
				t.Errorf("catalog/%s has body for op %q, want %q", entry.Name(), b.Op, wantOp)
			}
		}
	}

	jsonData, err := MarshalAsJSON(cat)
	if err != nil {
		t.Fatalf("MarshalAsJSON failed: %v", err)
	}
	tmpJSON := filepath.Join(t.TempDir(), "catalog.json")
	if err := os.WriteFile(tmpJSON, jsonData, 0644); err != nil {
		t.Fatalf("WriteFile json failed: %v", err)
	}
	jsonCat, err := ReadKernelCatalog(tmpJSON)
	if err != nil {
		t.Fatalf("ReadKernelCatalog single JSON failed: %v", err)
	}
	if !proto.Equal(jsonCat, cat) {
		t.Fatalf("single JSON catalog differs from directory catalog")
	}

	binData, err := proto.Marshal(cat)
	if err != nil {
		t.Fatalf("proto.Marshal failed: %v", err)
	}
	tmpFile := filepath.Join(t.TempDir(), "catalog.pb")
	if err := os.WriteFile(tmpFile, binData, 0644); err != nil {
		t.Fatalf("WriteFile failed: %v", err)
	}
	binCat, err := ReadKernelCatalog(tmpFile)
	if err != nil {
		t.Fatalf("ReadKernelCatalog binary failed: %v", err)
	}
	if len(binCat.Bodies) != len(cat.Bodies) {
		t.Fatalf("binary bodies len = %d, want %d", len(binCat.Bodies), len(cat.Bodies))
	}

	findBody := func(op, name string) *planpb.KernelBody {
		for _, b := range cat.Bodies {
			if b.Op == op && b.Name == name {
				return b
			}
		}
		return nil
	}

	mailboxes := findBody("vxpu::moe_experts", "mailboxes")
	if mailboxes == nil || mailboxes.Kind != planpb.SiteKind_SITE_KIND_EXPERT_OP {
		t.Fatalf("mailboxes body = %+v, want EXPERT_OP", mailboxes)
	}
	if !mailboxes.Host {
		t.Errorf("mailboxes.Host = false, want true")
	}
	if mailboxes.Condition == nil || mailboxes.Condition.GetMaxRows() != 8 {
		t.Errorf("mailboxes condition = %+v, want max_rows: 8", mailboxes.Condition)
	}

	gemv := findBody("vxpu::fp8_linear", "gpu-fp8-gemv")
	if gemv == nil || gemv.Kind != planpb.SiteKind_SITE_KIND_DENSE_GEMV {
		t.Fatalf("gemv body = %+v, want DENSE_GEMV", gemv)
	}
	if gemv.Condition == nil || gemv.Condition.GetMaxRows() != 4 {
		t.Errorf("gemv condition = %+v, want max_rows: 4", gemv.Condition)
	}

	sinkhorn := findBody("vxpu::hc_sinkhorn", "gpu-triton")
	if sinkhorn == nil || sinkhorn.Kind != planpb.SiteKind_SITE_KIND_ATTENTION {
		t.Fatalf("sinkhorn body = %+v, want ATTENTION", sinkhorn)
	}
	if sinkhorn.Condition == nil || !sinkhorn.Condition.GetRequireSinkhornSupported() {
		t.Errorf("sinkhorn condition = %+v, want require_sinkhorn_supported: true", sinkhorn.Condition)
	}
}

func TestReadKernelCatalogValidation(t *testing.T) {
	t.Run("duplicate_body_across_files", func(t *testing.T) {
		dir := t.TempDir()
		content := `{"bodies":[{"op":"vxpu::read","name":"reference","devices":["cpu"],"numerics":"bit-identical"}]}`
		if err := os.WriteFile(filepath.Join(dir, "a.json"), []byte(content), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "b.json"), []byte(content), 0644); err != nil {
			t.Fatal(err)
		}
		_, err := ReadKernelCatalog(dir)
		if err == nil || !strings.Contains(err.Error(), "duplicate body") {
			t.Fatalf("ReadKernelCatalog error = %v, want duplicate body error", err)
		}
	})

	t.Run("conflicting_site_kind", func(t *testing.T) {
		dir := t.TempDir()
		a := `{"bodies":[{"op":"vxpu::rotary","name":"gpu","devices":["cuda"],"numerics":"rounding","kind":"SITE_KIND_ATTENTION"}]}`
		b := `{"bodies":[{"op":"vxpu::rotary","name":"reference","devices":["cpu"],"numerics":"bit-identical","kind":"SITE_KIND_DENSE_GEMV"}]}`
		if err := os.WriteFile(filepath.Join(dir, "a.json"), []byte(a), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "b.json"), []byte(b), 0644); err != nil {
			t.Fatal(err)
		}
		_, err := ReadKernelCatalog(dir)
		if err == nil || !strings.Contains(err.Error(), "conflicting SiteKind") {
			t.Fatalf("ReadKernelCatalog error = %v, want conflicting SiteKind error", err)
		}
	})

	t.Run("empty_dir", func(t *testing.T) {
		_, err := ReadKernelCatalog(t.TempDir())
		if err == nil || !strings.Contains(err.Error(), "no .json files") {
			t.Fatalf("ReadKernelCatalog(empty) error = %v, want no .json files error", err)
		}
	})
}

func TestKernelBodySelectionPrecedence(t *testing.T) {
	catalog := &planpb.KernelCatalog{
		Bodies: []*planpb.KernelBody{
			{Op: "vxpu::fp8_linear", Name: "candidate-a", Devices: []string{"cpu", "cuda"}, Kind: planpb.SiteKind_SITE_KIND_DENSE_GEMV},
			{Op: "vxpu::fp8_linear", Name: "site-impl", Devices: []string{"cpu", "cuda"}, Kind: planpb.SiteKind_SITE_KIND_DENSE_GEMV},
			{Op: "vxpu::fp8_linear", Name: "shapes-impl", Devices: []string{"cpu", "cuda"}, Kind: planpb.SiteKind_SITE_KIND_DENSE_GEMV},
			{Op: "vxpu::fp8_linear", Name: "op-impl", Devices: []string{"cpu", "cuda"}, Kind: planpb.SiteKind_SITE_KIND_DENSE_GEMV},
			{Op: "vxpu::rotary", Name: "rotary-impl", Devices: []string{"cpu", "cuda"}, Kind: planpb.SiteKind_SITE_KIND_ATTENTION},
			{
				Op:      "vxpu::moe_experts",
				Name:    "cpu-fused",
				Devices: []string{"cpu"},
				Kind:    planpb.SiteKind_SITE_KIND_EXPERT_OP,
				Host:    true,
			},
			{
				Op:        "vxpu::moe_experts",
				Name:      "cpu-grouped",
				Devices:   []string{"cpu"},
				Kind:      planpb.SiteKind_SITE_KIND_EXPERT_OP,
				Condition: &planpb.KernelCondition{MinRows: ptr(int32(2))},
				Host:      true,
			},
		},
	}

	table := &planpb.KernelTable{
		Sites: []*planpb.SiteEntry{
			{
				Op:   "vxpu::fp8_linear",
				Site: ptr("model.layers.1.engram.wkv"),
				Impl: "site-impl",
			},
			{
				Op:     "vxpu::fp8_linear",
				Shapes: ptr("8->16"),
				Impl:   "shapes-impl",
			},
			{
				Op:   "vxpu::fp8_linear",
				Impl: "op-impl",
			},
			{
				Op:   "vxpu::rotary",
				Impl: "rotary-impl",
			},
		},
	}

	t.Run("table precedence: site beats shapes beats op", func(t *testing.T) {
		sites := []*planpb.CallSite{
			{
				Op:     "vxpu::fp8_linear",
				Site:   "model.layers.1.engram.wkv",
				Shapes: "8->16",
				Node:   "fp8_linear_0",
			},
			{
				Op:     "vxpu::fp8_linear",
				Site:   "model.layers.2.other",
				Shapes: "8->16",
				Node:   "fp8_linear_1",
			},
			{
				Op:   "vxpu::fp8_linear",
				Site: "model.layers.3.attn.wo",
				Node: "fp8_linear_2",
			},
			{
				Op:   "vxpu::rotary",
				Site: "anywhere",
				Node: "rotary_0",
			},
		}
		res, err := PlanSites(t.Context(), sites, catalog, table, "cpu", PlanOptions{})
		if err != nil {
			t.Fatalf("PlanSites() unexpected error: %v", err)
		}
		if res[0].Body != "site-impl" {
			t.Errorf("site 0 body = %q, want site-impl", res[0].Body)
		}
		if res[1].Body != "shapes-impl" {
			t.Errorf("site 1 body = %q, want shapes-impl", res[1].Body)
		}
		if res[2].Body != "op-impl" {
			t.Errorf("site 2 body = %q, want op-impl", res[2].Body)
		}
		if res[3].Body != "rotary-impl" {
			t.Errorf("site 3 body = %q, want rotary-impl", res[3].Body)
		}
	})

	tests := []struct {
		name       string
		table      *planpb.KernelTable
		site       *planpb.CallSite
		device     string
		wantBody   string
		wantKind   planpb.SiteKind
		wantErrMsg string
	}{
		{
			name: "no table at all falls back to first applicable candidate in catalog",
			site: &planpb.CallSite{
				Op:   "vxpu::fp8_linear",
				Site: "model.layers.1.engram.wkv",
				Node: "fp8_linear_3",
			},
			device:   "cpu",
			wantBody: "candidate-a",
			wantKind: planpb.SiteKind_SITE_KIND_DENSE_GEMV,
		},
		{
			name:  "empty table falls back to first applicable candidate in catalog",
			table: &planpb.KernelTable{},
			site: &planpb.CallSite{
				Op:   "vxpu::fp8_linear",
				Site: "model.layers.1.engram.wkv",
				Node: "fp8_linear_4",
			},
			device:   "cpu",
			wantBody: "candidate-a",
			wantKind: planpb.SiteKind_SITE_KIND_DENSE_GEMV,
		},
		{
			name: "host body applies on cuda device",
			table: &planpb.KernelTable{
				Sites: []*planpb.SiteEntry{
					{Op: "vxpu::moe_experts", Impl: "cpu-fused"},
				},
			},
			site: &planpb.CallSite{
				Op:   "vxpu::moe_experts",
				Node: "moe_experts_cuda",
			},
			device:   "cuda",
			wantBody: "cpu-fused",
			wantKind: planpb.SiteKind_SITE_KIND_EXPERT_OP,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			sites, err := PlanSites(t.Context(), []*planpb.CallSite{tc.site}, catalog, tc.table, tc.device, PlanOptions{})
			if tc.wantErrMsg != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErrMsg) {
					t.Fatalf("PlanSites() error = %v, want substring %q", err, tc.wantErrMsg)
				}
				return
			}
			if err != nil {
				t.Fatalf("PlanSites() unexpected error: %v", err)
			}
			if len(sites) != 1 {
				t.Fatalf("PlanSites() len = %d, want 1", len(sites))
			}
			if sites[0].Body != tc.wantBody {
				t.Errorf("PlanSites() body = %q, want %q", sites[0].Body, tc.wantBody)
			}
			if sites[0].Kind != tc.wantKind {
				t.Errorf("PlanSites() kind = %v, want %v", sites[0].Kind, tc.wantKind)
			}
		})
	}
}

func TestKernelBodySelectionRefusals(t *testing.T) {
	catalog := &planpb.KernelCatalog{
		Bodies: []*planpb.KernelBody{
			{Op: "vxpu::fp8_linear", Name: "reference", Devices: []string{"cpu", "cuda"}, Kind: planpb.SiteKind_SITE_KIND_DENSE_GEMV},
			{Op: "vxpu::fp8_linear", Name: "gpu-fp8-gemv", Devices: []string{"cuda"}, Kind: planpb.SiteKind_SITE_KIND_DENSE_GEMV},
			{
				Op:        "vxpu::fp8_linear",
				Name:      "small-rows-only",
				Devices:   []string{"cpu"},
				Kind:      planpb.SiteKind_SITE_KIND_DENSE_GEMV,
				Condition: &planpb.KernelCondition{MaxRows: ptr(int32(4))},
			},
		},
	}

	tests := []struct {
		name       string
		table      *planpb.KernelTable
		site       *planpb.CallSite
		device     string
		wantErrSub []string
	}{
		{
			name: "table names body not in catalog",
			table: &planpb.KernelTable{
				Sites: []*planpb.SiteEntry{
					{Op: "vxpu::fp8_linear", Impl: "nonexistent-body"},
				},
			},
			site: &planpb.CallSite{
				Op:   "vxpu::fp8_linear",
				Site: "model.layers.1.engram.wkv",
				Node: "fp8_linear_0",
			},
			device:     "cpu",
			wantErrSub: []string{"fp8_linear_0", "nonexistent-body", "does not apply"},
		},
		{
			name: "table names body not available for device",
			table: &planpb.KernelTable{
				Sites: []*planpb.SiteEntry{
					{Op: "vxpu::fp8_linear", Impl: "gpu-fp8-gemv"},
				},
			},
			site: &planpb.CallSite{
				Op:   "vxpu::fp8_linear",
				Site: "model.layers.1.engram.wkv",
				Node: "fp8_linear_0",
			},
			device:     "cpu",
			wantErrSub: []string{"fp8_linear_0", "gpu-fp8-gemv", "does not apply"},
		},
		{
			name: "table names body whose condition does not hold",
			table: &planpb.KernelTable{
				Sites: []*planpb.SiteEntry{
					{Op: "vxpu::fp8_linear", Impl: "small-rows-only"},
				},
			},
			site: &planpb.CallSite{
				Op:   "vxpu::fp8_linear",
				Site: "model.layers.1.engram.wkv",
				Node: "fp8_linear_0",
			},
			device:     "cpu",
			wantErrSub: []string{"fp8_linear_0", "small-rows-only", "does not apply"},
		},
		{
			name: "conflicting table entries for same site",
			table: &planpb.KernelTable{
				Sites: []*planpb.SiteEntry{
					{Op: "vxpu::fp8_linear", Site: ptr("model.layers.1"), Impl: "impl-a"},
					{Op: "vxpu::fp8_linear", Site: ptr("model.layers.1"), Impl: "impl-b"},
				},
			},
			site: &planpb.CallSite{
				Op:   "vxpu::fp8_linear",
				Site: "model.layers.1",
				Node: "fp8_linear_0",
			},
			device:     "cpu",
			wantErrSub: []string{"conflicting impl"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := PlanSites(t.Context(), []*planpb.CallSite{tc.site}, catalog, tc.table, tc.device, PlanOptions{})
			if err == nil {
				t.Fatalf("PlanSites() expected error, got nil")
			}
			for _, sub := range tc.wantErrSub {
				if !strings.Contains(err.Error(), sub) {
					t.Errorf("PlanSites() error = %q, want substring %q", err.Error(), sub)
				}
			}
		})
	}

	// Stated rule: ops not in catalog execute their default implementation without planner substitution (body left unset).
	t.Run("uncataloged op emitted without body", func(t *testing.T) {
		site := &planpb.CallSite{
			Op:   "vxpu::hc_front",
			Node: "hc_front_0",
		}
		sites, err := PlanSites(t.Context(), []*planpb.CallSite{site}, catalog, nil, "cpu", PlanOptions{})
		if err != nil {
			t.Fatalf("PlanSites() unexpected error: %v", err)
		}
		if len(sites) != 1 {
			t.Fatalf("len(sites) = %d, want 1", len(sites))
		}
		if sites[0].Body != "" {
			t.Errorf("site body = %q, want empty", sites[0].Body)
		}
		if sites[0].Kind != planpb.SiteKind_SITE_KIND_UNSPECIFIED {
			t.Errorf("site kind = %v, want SITE_KIND_UNSPECIFIED", sites[0].Kind)
		}
	})

	t.Run("table_entry_matches_no_call_site", func(t *testing.T) {
		site := &planpb.CallSite{
			Op:     "vxpu::fp8_linear",
			Site:   "model.layers.1.engram.wkv",
			Node:   "fp8_linear_0",
			Shapes: "128->64",
		}
		table := &planpb.KernelTable{
			Sites: []*planpb.SiteEntry{
				{
					Op:     "vxpu::fp8_linear",
					Shapes: ptr("NOPE"),
					Impl:   "reference",
				},
			},
		}
		_, err := PlanSites(t.Context(), []*planpb.CallSite{site}, catalog, table, "cpu", PlanOptions{})
		if err == nil {
			t.Fatal("PlanSites() expected error for unmatched table entry, got nil")
		}
		if !strings.Contains(err.Error(), "NOPE") || !strings.Contains(err.Error(), "applies to no call site") {
			t.Errorf("PlanSites() error = %q, want substrings NOPE and applies to no call site", err.Error())
		}
	})
}

func loadTinyDeepSeekCallSites(t *testing.T) []*planpb.CallSite {
	t.Helper()
	artDir := testenv.TinyDeepSeekArtifactDir(t)
	sites, err := ReadCallSites(artDir)
	if err != nil {
		t.Fatalf("ReadCallSites failed: %v", err)
	}
	for _, cs := range sites {
		cs.Rows = 1
		cs.RowCounts = []int32{1}
	}
	return sites
}

func TestTinyDeepSeekPlanSitesGolden(t *testing.T) {
	fixtureDir := filepath.Join("testdata")
	callSites := loadTinyDeepSeekCallSites(t)
	for _, cs := range callSites {
		cs.Rows = 1
		cs.RowCounts = []int32{1}
	}

	cat, err := ReadKernelCatalog("catalog")
	if err != nil {
		t.Fatalf("ReadKernelCatalog: %v", err)
	}

	var kt planpb.KernelTable
	if err := ReadJSON(filepath.Join(fixtureDir, "kernel_table.json"), &kt); err != nil {
		t.Fatalf("ReadJSON kernel_table.json: %v", err)
	}

	sites, err := PlanSites(t.Context(), callSites, cat, &kt, "cpu", PlanOptions{})
	if err != nil {
		t.Fatalf("PlanSites: %v", err)
	}

	if len(sites) != 67 {
		t.Fatalf("len(sites) = %d, want 67", len(sites))
	}

	for i, s := range sites {
		if s.Body == "" {
			t.Errorf("site[%d] %q has empty body", i, s.Id)
		}
		if s.Strategy != "" {
			t.Errorf("site[%d] %q has strategy = %q, want unset", i, s.Id, s.Strategy)
		}
		if s.Kind == planpb.SiteKind_SITE_KIND_UNSPECIFIED {
			t.Errorf("site[%d] %q has unspecified kind", i, s.Id)
		}
	}

	plan := &planpb.PlanFile{
		ArtifactMd5: "cc56a287aa327e84649b8737b964449e",
		TreeCommit:  testTreeCommit,
		Programs: []*planpb.Program{{
			Name:        ProgramNameDecode,
			Graph:       "decode.pt2",
			ArtifactMd5: "cc56a287aa327e84649b8737b964449e",
			Sites:       sites,
		}},
	}

	binData, err := Marshal(plan)
	if err != nil {
		t.Fatalf("Marshal plan: %v", err)
	}
	var parsedBin planpb.PlanFile
	if err := proto.Unmarshal(binData, &parsedBin); err != nil {
		t.Fatalf("proto.Unmarshal failed: %v", err)
	}
	if len(PrimaryProgram(&parsedBin).Sites) != len(PrimaryProgram(plan).Sites) {
		t.Errorf("len(parsedBin sites) = %d, want %d", len(PrimaryProgram(&parsedBin).Sites), len(PrimaryProgram(plan).Sites))
	}

	goldenPath := filepath.Join(fixtureDir, "golden_call_sites_plan.json")
	var goldenPlan planpb.PlanFile
	if err := ReadJSON(goldenPath, &goldenPlan); err != nil {
		t.Fatalf("ReadJSON golden failed: %v", err)
	}
	goldenSites := PrimaryProgram(&goldenPlan).Sites
	if len(sites) != len(goldenSites) {
		t.Fatalf("sites count = %d, golden sites count = %d", len(sites), len(goldenSites))
	}
	for i, s := range sites {
		if s.Id != goldenSites[i].Id {
			t.Errorf("site[%d] id = %q, want %q", i, s.Id, goldenSites[i].Id)
		}
		if s.Body != goldenSites[i].Body {
			t.Errorf("site[%d] %q body = %q, want %q", i, s.Id, s.Body, goldenSites[i].Body)
		}
		if s.Kind != goldenSites[i].Kind {
			t.Errorf("site[%d] %q kind = %v, want %v", i, s.Id, s.Kind, goldenSites[i].Kind)
		}
	}

	// Verify JoinPlan populates body on every call site and checks node matching.
	segments := []*planpb.Segment{
		{Name: "submod_0", CallSites: callSites},
	}
	if err := JoinPlan(segments, plan); err != nil {
		t.Fatalf("JoinPlan failed: %v", err)
	}
	for i, cs := range callSites {
		if cs.Body != sites[i].Body {
			t.Errorf("call site %q body = %q, want %q", cs.Node, cs.Body, sites[i].Body)
		}
	}

	// Unmatched on either side must be refused by name
	missingInPlan := &planpb.PlanFile{
		ArtifactMd5: plan.ArtifactMd5,
		TreeCommit:  plan.TreeCommit,
		Programs: []*planpb.Program{{
			Name:        ProgramNameDecode,
			Graph:       "decode.pt2",
			ArtifactMd5: plan.ArtifactMd5,
			Sites:       sites[1:],
		}},
	}
	if err := JoinPlan(segments, missingInPlan); err == nil || !strings.Contains(err.Error(), callSites[0].Node) {
		t.Errorf("JoinPlan with missing site in plan error = %v, want substring %q", err, callSites[0].Node)
	}

	missingInGraph := &planpb.PlanFile{
		ArtifactMd5: plan.ArtifactMd5,
		TreeCommit:  plan.TreeCommit,
		Programs: []*planpb.Program{{
			Name:        ProgramNameDecode,
			Graph:       "decode.pt2",
			ArtifactMd5: plan.ArtifactMd5,
			Sites:       append(slices.Clone(sites), &planpb.PlanSite{Id: "extra_site", Body: "ref"}),
		}},
	}
	if err := JoinPlan(segments, missingInGraph); err == nil || !strings.Contains(err.Error(), "extra_site") {
		t.Errorf("JoinPlan with extra site in plan error = %v, want substring %q", err, "extra_site")
	}
}

func TestTinyDeepSeekPlanSitesNoTable(t *testing.T) {
	callSites := loadTinyDeepSeekCallSites(t)
	for _, cs := range callSites {
		cs.Rows = 1
		cs.RowCounts = []int32{1}
	}

	cat, err := ReadKernelCatalog("catalog")
	if err != nil {
		t.Fatalf("ReadKernelCatalog: %v", err)
	}

	sites, err := PlanSites(t.Context(), callSites, cat, nil, "cpu", PlanOptions{})
	if err != nil {
		t.Fatalf("PlanSites with nil table: %v", err)
	}
	if len(sites) != 67 {
		t.Fatalf("len(sites) = %d, want 67", len(sites))
	}
	for _, s := range sites {
		if s.Body == "" {
			t.Errorf("site %q has empty body", s.Id)
		}
		wantBody := "reference"
		if s.Id == "head_linear" {
			wantBody = "f32-copy"
		} else if strings.HasPrefix(s.Id, "engram_rows") {
			wantBody = "host-lookup"
		}
		if s.Body != wantBody {
			t.Errorf("site %q body = %q, want %q", s.Id, s.Body, wantBody)
		}
	}
}

func TestTinyDeepSeekPlanSitesGPU(t *testing.T) {
	callSites := loadTinyDeepSeekCallSites(t)
	for _, cs := range callSites {
		cs.Rows = 1
		cs.RowCounts = []int32{1}
	}

	cat, err := ReadKernelCatalog("catalog")
	if err != nil {
		t.Fatalf("ReadKernelCatalog: %v", err)
	}

	// 1. Single row decode on CUDA: conditions on rows (<=4, <=8), dtype (bfloat16),
	// and sinkhorn_supported match the GPU variants. Compare against checked-in golden GPU plan.
	sites, err := PlanSites(t.Context(), callSites, cat, nil, "cuda", PlanOptions{})
	if err != nil {
		t.Fatalf("PlanSites on cuda: %v", err)
	}
	if len(sites) != 67 {
		t.Fatalf("len(sites) = %d, want 67", len(sites))
	}

	gpuGoldenPath := filepath.Join("testdata", "golden_call_sites_plan_gpu.json")
	var gpuGolden planpb.PlanFile
	if err := ReadJSON(gpuGoldenPath, &gpuGolden); err != nil {
		t.Fatalf("ReadJSON golden_call_sites_plan_gpu.json: %v", err)
	}
	gpuGoldenSites := PrimaryProgram(&gpuGolden).Sites
	if len(sites) != len(gpuGoldenSites) {
		t.Fatalf("len(sites) = %d, want %d", len(sites), len(gpuGoldenSites))
	}
	for i, s := range sites {
		if s.Id != gpuGoldenSites[i].Id {
			t.Errorf("site[%d] id = %q, want %q", i, s.Id, gpuGoldenSites[i].Id)
		}
		if s.Body != gpuGoldenSites[i].Body {
			t.Errorf("site[%d] %q body = %q, want golden body %q", i, s.Id, s.Body, gpuGoldenSites[i].Body)
		}
		if s.Kind != gpuGoldenSites[i].Kind {
			t.Errorf("site[%d] %q kind = %v, want golden kind %v", i, s.Id, s.Kind, gpuGoldenSites[i].Kind)
		}
	}

	// 2. Wide row count (rows=16) on CUDA: rows > max_rows(4) falls back from gpu-fp8-gemv
	wideSites := make([]*planpb.CallSite, len(callSites))
	for i, cs := range callSites {
		clone := proto.CloneOf(cs)
		clone.Rows = 16
		clone.RowCounts = []int32{16}
		wideSites[i] = clone
	}
	sitesWide, err := PlanSites(t.Context(), wideSites, cat, nil, "cuda", PlanOptions{})
	if err != nil {
		t.Fatalf("PlanSites on cuda (rows=16): %v", err)
	}
	for _, s := range sitesWide {
		if strings.HasPrefix(s.Id, "fp8_linear") {
			// At rows=16, gpu-fp8-gemv (max_rows: 4) does not apply. It falls back to gpu-bf16-copy.
			if s.Body != "gpu-bf16-copy" {
				t.Errorf("wide site %q body = %q, want gpu-bf16-copy fallback", s.Id, s.Body)
			}
		}
		if s.Id == "head_linear" {
			// At rows=16, gpu-triton-bf16 (max_rows: 8) does not apply. It falls back to f32-copy.
			if s.Body != "f32-copy" {
				t.Errorf("wide site %q body = %q, want f32-copy fallback", s.Id, s.Body)
			}
		}
	}
}

func TestReadKernelCatalog123ByteBody(t *testing.T) {
	// A catalog whose first body encodes to 123 bytes has field 1 tag 0x0a (newline)
	// followed by length 123 (0x7b, '{'). Verify that ReadKernelCatalog reads this as
	// binary protobuf according to the file extension, rather than misinterpreting as JSON.
	var cat *planpb.KernelCatalog
	var binData []byte
	for pad := 1; pad < 200; pad++ {
		c := &planpb.KernelCatalog{
			Bodies: []*planpb.KernelBody{
				{
					Name:    strings.Repeat("a", pad),
					Op:      "vxpu::fp8_linear",
					Devices: []string{"cpu"},
				},
			},
		}
		d, err := proto.Marshal(c)
		if err != nil {
			t.Fatalf("proto.Marshal: %v", err)
		}
		if len(d) > 1 && d[0] == 0x0a && d[1] == byte(123) {
			cat = c
			binData = d
			break
		}
	}
	if binData == nil {
		t.Fatalf("could not construct 123-byte body")
	}
	if binData[1] != '{' {
		t.Fatalf("expected second byte to be '{' (0x7b), got %#x", binData[1])
	}
	tmpFile := filepath.Join(t.TempDir(), "catalog.pb")
	if err := os.WriteFile(tmpFile, binData, 0644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	readCat, err := ReadKernelCatalog(tmpFile)
	if err != nil {
		t.Fatalf("ReadKernelCatalog failed on 123-byte body: %v", err)
	}
	if len(readCat.Bodies) != 1 || readCat.Bodies[0].Name != cat.Bodies[0].Name {
		t.Errorf("read catalog body mismatch, got %v, want %v", readCat, cat)
	}
}

func TestReadDocumentUnknownFieldsRefused(t *testing.T) {
	tmpDir := t.TempDir()

	// Write a binary KernelRecord
	rec := &planpb.KernelRecord{
		Device: "cpu",
		Sites: []*planpb.SiteRecord{
			{Op: "vxpu::fp8_linear", Node: "fp8_0"},
		},
	}
	recData, err := proto.Marshal(rec)
	if err != nil {
		t.Fatalf("proto.Marshal: %v", err)
	}
	recPath := filepath.Join(tmpDir, "record.pb")
	if err := os.WriteFile(recPath, recData, 0644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	// Handing a KernelRecord to ReadKernelCatalog must be refused because of unknown fields
	if _, err := ReadKernelCatalog(recPath); err == nil {
		t.Error("expected error reading KernelRecord as KernelCatalog, got nil")
	}

	// Handing a KernelCatalog to ReadKernelRecord must be refused because of unknown fields
	cat := &planpb.KernelCatalog{
		Bodies: []*planpb.KernelBody{
			{Name: "ref_linear", Op: "vxpu::fp8_linear"},
		},
	}
	catData, err := proto.Marshal(cat)
	if err != nil {
		t.Fatalf("proto.Marshal: %v", err)
	}
	catPath := filepath.Join(tmpDir, "catalog.pb")
	if err := os.WriteFile(catPath, catData, 0644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	if _, err := ReadKernelRecord(catPath); err == nil {
		t.Error("expected error reading KernelCatalog as KernelRecord, got nil")
	}
}

func ptr[T any](v T) *T {
	return &v
}

func TestPlanHash_ComputesDeterministicIdentity(t *testing.T) {
	plan := &planpb.PlanFile{
		ArtifactMd5: "0123456789abcdef0123456789abcdef",
		TreeCommit:  "commit123",
		Programs: []*planpb.Program{{
			Name:        ProgramNameDecode,
			Graph:       "decode.pt2",
			ArtifactMd5: "0123456789abcdef0123456789abcdef",
			Sites: []*planpb.PlanSite{
				{
					Id:        "model.layers.0.attn.wq.weight",
					Kind:      planpb.SiteKind_SITE_KIND_DENSE_GEMV,
					Shape:     []int32{128, 256},
					RowCounts: []int32{1, 8},
					Strategy:  "gpu-fp8-gemv",
					Body:      "gemv_body",
				},
			},
			Knobs: &planpb.Knobs{
				GEMV_ROWS_MAX: proto.Int32(32),
			},
		}},
	}

	h1, err := PlanHash(plan)
	if err != nil {
		t.Fatalf("PlanHash: %v", err)
	}
	if len(h1) != 64 {
		t.Errorf("PlanHash len = %d, want 64", len(h1))
	}

	h2, err := PlanHash(plan)
	if err != nil {
		t.Fatalf("PlanHash repeat: %v", err)
	}
	if h1 != h2 {
		t.Errorf("PlanHash is not deterministic: %s != %s", h1, h2)
	}

	// Execution measurements (Stats on PlanFile and on PlanSite) must not affect PlanHash.
	withStats := proto.CloneOf(plan)
	withStats.Stats = &planpb.PlanExecutionStats{
		MedianStepMs:       proto.Float64(12.5),
		TokensAStreamAStep: proto.Float64(2.0),
	}
	withStats.Programs[0].Sites[0].Stats = &planpb.SiteExecutionStats{
		MeasuredUs: proto.Float64(42.5),
	}
	hWithStats, err := PlanHash(withStats)
	if err != nil {
		t.Fatalf("PlanHash with stats: %v", err)
	}
	if hWithStats != h1 {
		t.Errorf("PlanHash with stats = %s, want %s (measurements must not alter plan identity)", hWithStats, h1)
	}

	// An existing PlanHash field must not affect PlanHash computation.
	withHash := proto.CloneOf(plan)
	withHash.PlanHash = "existing_different_hash"
	hWithHash, err := PlanHash(withHash)
	if err != nil {
		t.Fatalf("PlanHash with existing hash: %v", err)
	}
	if hWithHash != h1 {
		t.Errorf("PlanHash with existing hash = %s, want %s", hWithHash, h1)
	}

	// Build provenance (TreeCommit) must not affect PlanHash computation.
	withOtherCommit := proto.CloneOf(plan)
	withOtherCommit.TreeCommit = "different_build_commit_sha"
	hOtherCommit, err := PlanHash(withOtherCommit)
	if err != nil {
		t.Fatalf("PlanHash with different TreeCommit: %v", err)
	}
	if hOtherCommit != h1 {
		t.Errorf("PlanHash with different TreeCommit = %s, want %s (build provenance must not alter plan identity)", hOtherCommit, h1)
	}

	// Changing knobs must produce a different hash.
	diffKnobs := proto.CloneOf(plan)
	diffKnobs.Programs[0].Knobs.GEMV_ROWS_MAX = proto.Int32(64)
	hDiffKnobs, err := PlanHash(diffKnobs)
	if err != nil {
		t.Fatalf("PlanHash with different knobs: %v", err)
	}
	if hDiffKnobs == h1 {
		t.Errorf("different knobs produced the same hash: %s", hDiffKnobs)
	}

	// Changing sites must produce a different hash.
	diffSites := proto.CloneOf(plan)
	diffSites.Programs[0].Sites[0].Strategy = "reference"
	hDiffSites, err := PlanHash(diffSites)
	if err != nil {
		t.Fatalf("PlanHash with different sites: %v", err)
	}
	if hDiffSites == h1 {
		t.Errorf("different sites produced the same hash: %s", hDiffSites)
	}

	// Changing a segment's package key must change the plan's identity, while
	// changing only segment measurements must not.
	withPkg := proto.CloneOf(plan)
	withPkg.Programs[0].Segments = []*planpb.Segment{
		{
			Name:       "submod_0",
			Run:        planpb.SegmentRun_SEGMENT_RUN_PACKAGE,
			PackageKey: "00112233445566778899aabbccddeeff",
		},
	}
	hPkg1, err := PlanHash(withPkg)
	if err != nil {
		t.Fatalf("PlanHash with package key: %v", err)
	}
	if hPkg1 == h1 {
		t.Errorf("adding segment package key produced the same hash: %s", hPkg1)
	}

	withPkgMeasured := proto.CloneOf(withPkg)
	withPkgMeasured.Programs[0].Segments[0].TotalMeasuredTimeUs = proto.Float64(123.4)
	withPkgMeasured.Programs[0].Sites[0].Measured = true
	withPkgMeasured.Programs[0].Sites[0].ExecutedBodies = []*planpb.ExecutedBody{{Body: "cpu-fused", RowCounts: []int32{1}}}
	hPkgMeasured, err := PlanHash(withPkgMeasured)
	if err != nil {
		t.Fatalf("PlanHash with segment measurement: %v", err)
	}
	if hPkgMeasured != hPkg1 {
		t.Errorf("PlanHash with segment measurement = %s, want %s", hPkgMeasured, hPkg1)
	}

	withDiffPkg := proto.CloneOf(withPkg)
	withDiffPkg.Programs[0].Segments[0].PackageKey = "ffeeddccbbaa99887766554433221100"
	hPkg2, err := PlanHash(withDiffPkg)
	if err != nil {
		t.Fatalf("PlanHash with different package key: %v", err)
	}
	if hPkg2 == hPkg1 {
		t.Errorf("different segment package keys produced the same hash: %s", hPkg2)
	}

	// Setting Speculation must alter PlanHash, and different depths must hash differently.
	withSpec2 := proto.CloneOf(plan)
	withSpec2.Speculation = &planpb.SpeculationPlan{
		Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
		Depth:         2,
		VerifyProgram: ProgramNameVerify,
	}
	withSpec2.Programs[0].Name = ProgramNameVerify
	withSpec2.Programs[0].Graph = "verify.pt2"
	hSpec2, err := PlanHash(withSpec2)
	if err != nil {
		t.Fatalf("PlanHash with speculation depth=2: %v", err)
	}
	if hSpec2 == h1 {
		t.Errorf("adding speculation produced the same hash: %s", hSpec2)
	}

	withSpec3 := proto.CloneOf(withSpec2)
	withSpec3.Speculation.Depth = 3
	hSpec3, err := PlanHash(withSpec3)
	if err != nil {
		t.Fatalf("PlanHash with speculation depth=3: %v", err)
	}
	if hSpec3 == hSpec2 {
		t.Errorf("different speculation depths produced the same hash: %s", hSpec3)
	}

	withDraftA := proto.CloneOf(withSpec3)
	withDraftA.Speculation.DraftProgram = ProgramNameDraft
	withDraftA.Programs = append(withDraftA.Programs, &planpb.Program{
		Name:     ProgramNameDraft,
		Graph:    "decode.pt2",
		Artifact: "/artifacts/qwen3-0.6b",
	})
	hDraftA, err := PlanHash(withDraftA)
	if err != nil {
		t.Fatalf("PlanHash with draft artifact A: %v", err)
	}
	if hDraftA == hSpec3 {
		t.Errorf("adding draft program produced the same hash: %s", hDraftA)
	}

	withDraftB := proto.CloneOf(withDraftA)
	withDraftB.Programs[1].Artifact = "/artifacts/qwen3-1.7b"
	hDraftB, err := PlanHash(withDraftB)
	if err != nil {
		t.Fatalf("PlanHash with draft artifact B: %v", err)
	}
	if hDraftB == hDraftA {
		t.Errorf("different draft program artifacts produced the same hash: %s", hDraftB)
	}
}

func TestEnsurePlanIdentity(t *testing.T) {
	plan := &planpb.PlanFile{
		ArtifactMd5: "0123456789abcdef0123456789abcdef",
		TreeCommit:  "commit123",
	}
	if err := EnsurePlanIdentity(plan); err != nil {
		t.Fatalf("EnsurePlanIdentity: %v", err)
	}
	if plan.PlanHash == "" {
		t.Fatal("EnsurePlanIdentity did not set PlanHash")
	}

	expected, err := PlanHash(plan)
	if err != nil {
		t.Fatalf("PlanHash: %v", err)
	}
	if plan.PlanHash != expected {
		t.Errorf("PlanHash = %s, want %s", plan.PlanHash, expected)
	}

	// EnsurePlanIdentity accepts a matching PlanHash.
	customPlan := &planpb.PlanFile{
		ArtifactMd5: "abc",
	}
	correctHash, err := PlanHash(customPlan)
	if err != nil {
		t.Fatalf("PlanHash: %v", err)
	}
	customPlan.PlanHash = correctHash
	if err := EnsurePlanIdentity(customPlan); err != nil {
		t.Fatalf("EnsurePlanIdentity with correct hash: %v", err)
	}
	if customPlan.PlanHash != correctHash {
		t.Errorf("PlanHash changed: got %s, want %s", customPlan.PlanHash, correctHash)
	}

	// EnsurePlanIdentity refuses a bogus or mismatched PlanHash.
	bogusPlan := &planpb.PlanFile{
		ArtifactMd5: "abc",
		PlanHash:    "bogus",
	}
	if err := EnsurePlanIdentity(bogusPlan); err == nil {
		t.Fatal("EnsurePlanIdentity accepted bogus plan_hash, want error")
	}
}

func TestPlanSites_OutcomeSemantics(t *testing.T) {
	cat, err := DefaultKernelCatalog()
	if err != nil {
		t.Fatalf("DefaultKernelCatalog: %v", err)
	}
	site := &planpb.CallSite{
		Op:   "vxpu::fp8_linear",
		Node: "fp8_linear_0",
		Site: "layers.0.mlp.gate_proj",
	}
	mk := "cpu:amd epyc 9b14:avx512"

	baseline, err := PlanSites(t.Context(), []*planpb.CallSite{site}, cat, nil, "cpu", PlanOptions{})
	if err != nil {
		t.Fatalf("baseline PlanSites: %v", err)
	}

	// 1. Recorded as not compiling -> takes catalog's next body and sets body_reason, one store read.
	failStore := NewMemoryPackageStore(&planpb.BodyCompileOutcome{
		Op:              "vxpu::fp8_linear",
		Body:            "reference",
		MachineKind:     mk,
		SoftwareVersion: "v1",
		Compiled:        false,
		Reason:          "compiler cast error",
	})
	planned, err := PlanSites(t.Context(), []*planpb.CallSite{site}, cat, nil, "cpu", PlanOptions{
		Store:           failStore,
		MachineKind:     mk,
		SoftwareVersion: "v1",
	})
	if err != nil {
		t.Fatalf("PlanSites with failure outcome: %v", err)
	}
	if failStore.ListCalls() != 1 {
		t.Errorf("ListBodyCompileOutcomes calls = %d, want 1", failStore.ListCalls())
	}
	if planned[0].Body != "bf16_dequant" {
		t.Errorf("planned Body = %q, want bf16_dequant", planned[0].Body)
	}
	wantReason := `chosen because preferred body "reference" is recorded as not compiling: compiler cast error`
	if planned[0].BodyReason == nil || *planned[0].BodyReason != wantReason {
		t.Errorf("BodyReason = %v, want %q", planned[0].BodyReason, wantReason)
	}

	// 2. Recorded as compiling -> treated identically to not known.
	okStore := NewMemoryPackageStore(&planpb.BodyCompileOutcome{
		Op:              "vxpu::fp8_linear",
		Body:            "reference",
		MachineKind:     mk,
		SoftwareVersion: "v1",
		Compiled:        true,
	})
	compiledPlanned, err := PlanSites(t.Context(), []*planpb.CallSite{site}, cat, nil, "cpu", PlanOptions{
		Store:           okStore,
		MachineKind:     mk,
		SoftwareVersion: "v1",
	})
	if err != nil {
		t.Fatalf("PlanSites with compiled outcome: %v", err)
	}
	b1, _ := proto.Marshal(baseline[0])
	b2, _ := proto.Marshal(compiledPlanned[0])
	if !bytes.Equal(b1, b2) {
		t.Errorf("compiled outcome changed plan: baseline=%v, got=%v", baseline[0], compiledPlanned[0])
	}

	// 3. Different software version does not match (and empty version in record does not match).
	otherVersionStore := NewMemoryPackageStore(
		&planpb.BodyCompileOutcome{
			Op:              "vxpu::fp8_linear",
			Body:            "reference",
			MachineKind:     mk,
			SoftwareVersion: "v0",
			Compiled:        false,
			Reason:          "old compiler error",
		},
		&planpb.BodyCompileOutcome{
			Op:              "vxpu::fp8_linear",
			Body:            "reference",
			MachineKind:     mk,
			SoftwareVersion: "",
			Compiled:        false,
			Reason:          "empty version",
		},
	)
	otherVerPlanned, err := PlanSites(t.Context(), []*planpb.CallSite{site}, cat, nil, "cpu", PlanOptions{
		Store:           otherVersionStore,
		MachineKind:     mk,
		SoftwareVersion: "v1",
	})
	if err != nil {
		t.Fatalf("PlanSites with other version outcome: %v", err)
	}
	if otherVerPlanned[0].Body != "reference" || otherVerPlanned[0].BodyReason != nil {
		t.Errorf("got body=%q reason=%v, want reference and nil reason", otherVerPlanned[0].Body, otherVerPlanned[0].BodyReason)
	}

	// 4. Store with missing machine kind or software version is refused.
	if _, err := PlanSites(t.Context(), []*planpb.CallSite{site}, cat, nil, "cpu", PlanOptions{
		Store:           failStore,
		SoftwareVersion: "v1",
	}); err == nil {
		t.Error("expected error when store provided without machine kind")
	}
	if _, err := PlanSites(t.Context(), []*planpb.CallSite{site}, cat, nil, "cpu", PlanOptions{
		Store:       failStore,
		MachineKind: mk,
	}); err == nil {
		t.Error("expected error when store provided without software version")
	}
}

func TestPlanSites_RefuseWhenNoAlternative(t *testing.T) {
	cat, err := DefaultKernelCatalog()
	if err != nil {
		t.Fatalf("DefaultKernelCatalog: %v", err)
	}
	site := &planpb.CallSite{
		Op:   "vxpu::rotary",
		Node: "rotary_1",
		Site: "layers.0.attn",
	}
	mk := "cpu:amd epyc 9b14:avx512"

	store := NewMemoryPackageStore(&planpb.BodyCompileOutcome{
		Op:              "vxpu::rotary",
		Body:            "reference",
		MachineKind:     mk,
		SoftwareVersion: "v1",
		Compiled:        false,
		Reason:          "toolchain internal failure",
	})

	_, err = PlanSites(t.Context(), []*planpb.CallSite{site}, cat, nil, "cpu", PlanOptions{
		Store:           store,
		MachineKind:     mk,
		SoftwareVersion: "v1",
	})
	if err == nil {
		t.Fatal("PlanSites expected error when no alternative available, got nil")
	}
	wantSubstr := `site "rotary_1 (layers.0.attn)": preferred body "reference" is recorded as not compiling on "cpu:amd epyc 9b14:avx512" at "v1" (toolchain internal failure); no alternative body available`
	if !strings.Contains(err.Error(), wantSubstr) {
		t.Errorf("error = %q, want substring %q", err.Error(), wantSubstr)
	}
}

func TestAttachPlan_BodyAndBodyReason(t *testing.T) {
	tmpDir := t.TempDir()
	manifestBytes := []byte(`{"tensors": {}}`)
	bindingBytes := []byte(`{"bound": {}}`)
	if err := os.WriteFile(filepath.Join(tmpDir, "manifest.json"), manifestBytes, 0644); err != nil {
		t.Fatalf("WriteFile manifest: %v", err)
	}
	if err := os.WriteFile(filepath.Join(tmpDir, "binding.json"), bindingBytes, 0644); err != nil {
		t.Fatalf("WriteFile binding: %v", err)
	}
	md5Hash := ComputeArtifactMD5(manifestBytes, bindingBytes)

	reason := "chosen because preferred body is recorded as not compiling"
	tree := &planpb.ModelTree{
		Segments: []*planpb.Segment{
			{
				Name: "submod_0",
				CallSites: []*planpb.CallSite{
					{Node: "node1"},
				},
			},
		},
	}
	plan := &planpb.PlanFile{
		ArtifactMd5: md5Hash,
		TreeCommit:  "commit1",
		Programs: []*planpb.Program{{
			Name:        ProgramNameDecode,
			Graph:       "decode.pt2",
			ArtifactMd5: md5Hash,
			Sites: []*planpb.PlanSite{
				{
					Id:         "node1",
					Body:       "alt_body",
					BodyReason: &reason,
				},
			},
		}},
	}

	if err := AttachPlan(tree, tmpDir, plan, nil); err != nil {
		t.Fatalf("AttachPlan failed: %v", err)
	}

	cs := tree.Segments[0].CallSites[0]
	if cs.Body != "alt_body" {
		t.Errorf("cs.Body = %q, want alt_body", cs.Body)
	}
	if cs.BodyReason == nil || *cs.BodyReason != reason {
		t.Errorf("cs.BodyReason = %v, want %q", cs.BodyReason, reason)
	}
}

func syntheticDecodeArchive(t *testing.T) []byte {
	t.Helper()
	modelJSON := `{
		"schema_version": {"major": 8, "minor": 20},
		"graph_module": {
			"graph": {
				"tensor_values": {
					"x_lin": {"sizes": [{"as_int": 1}, {"as_int": 1}, {"as_int": 2048}]},
					"sc_lin": {"sizes": [{"as_int": 16}, {"as_int": 2048}]},
					"q_attn": {"sizes": [{"as_int": 1}, {"as_int": 32}, {"as_int": 1}, {"as_int": 128}]},
					"k_attn": {"sizes": [{"as_int": 1}, {"as_int": 4}, {"as_int": 2048}, {"as_int": 128}]},
					"x_moe": {"sizes": [{"as_int": 1}, {"as_int": 2048}]},
					"logits_moe": {"sizes": [{"as_int": 1}, {"as_int": 128}]},
					"ids_moe": {"sizes": [{"as_int": 1}, {"as_int": 8}]},
					"sc_moe": {"sizes": [{"as_int": 128}, {"as_int": 16}, {"as_int": 768}]}
				},
				"nodes": [
					{
						"name": "int4_linear",
						"target": "torch.ops.vxpu.int4_linear.default",
						"inputs": [
							{"name": "x", "arg": {"as_tensor": {"name": "x_lin"}}},
							{"name": "scales", "arg": {"as_tensor": {"name": "sc_lin"}}}
						],
						"outputs": [{"as_tensor": {"name": "int4_linear"}}],
						"metadata": {"nn_module_stack": "L['self'].model.layers[0].self_attn.q_proj,model.layers.0.self_attn.q_proj"}
					},
					{
						"name": "moe_topk_softmax",
						"target": "torch.ops.vxpu.moe_topk_softmax.default",
						"inputs": [
							{"name": "logits", "arg": {"as_tensor": {"name": "logits_moe"}}},
							{"name": "top_k", "arg": {"as_int": 8}},
							{"name": "renormalize", "arg": {"as_bool": true}}
						],
						"outputs": [{"as_tensor": {"name": "moe_topk_softmax"}}],
						"metadata": {"nn_module_stack": "L['self'].model.layers[0].mlp,model.layers.0.mlp"}
					},
					{
						"name": "int4_moe",
						"target": "torch.ops.vxpu.int4_moe.default",
						"inputs": [
							{"name": "x", "arg": {"as_tensor": {"name": "x_moe"}}},
							{"name": "topk_ids", "arg": {"as_tensor": {"name": "ids_moe"}}},
							{"name": "gate_scales", "arg": {"as_tensor": {"name": "sc_moe"}}}
						],
						"outputs": [{"as_tensor": {"name": "int4_moe"}}],
						"metadata": {"nn_module_stack": "L['self'].model.layers[0].mlp.experts,model.layers.0.mlp.experts"}
					},
					{
						"name": "int4_moe_swiglu",
						"target": "torch.ops.vxpu.int4_moe_swiglu.default",
						"inputs": [
							{"name": "x", "arg": {"as_tensor": {"name": "x_moe"}}},
							{"name": "topk_ids", "arg": {"as_tensor": {"name": "ids_moe"}}},
							{"name": "gate_scales", "arg": {"as_tensor": {"name": "sc_moe"}}}
						],
						"outputs": [{"as_tensor": {"name": "int4_moe_swiglu"}}],
						"metadata": {"nn_module_stack": "L['self'].model.layers[0].mlp,model.layers.0.mlp"}
					},
					{
						"name": "gqa_attention",
						"target": "torch.ops.vxpu.gqa_attention.default",
						"inputs": [
							{"name": "q", "arg": {"as_tensor": {"name": "q_attn"}}},
							{"name": "k_cache", "arg": {"as_tensor": {"name": "k_attn"}}}
						],
						"outputs": [{"as_tensor": {"name": "gqa_attention"}}],
						"metadata": {"nn_module_stack": "L['self'].model.layers[0].self_attn,model.layers.0.self_attn"}
					}
				]
			},
			"signature": {
				"input_specs": [
					{"user_input": {"arg": {"as_tensor": {"name": "x_lin"}}}},
					{"parameter": {"arg": {"name": "sc_lin"}, "parameter_name": "model.layers.0.self_attn.q_proj.scales"}},
					{"user_input": {"arg": {"as_tensor": {"name": "q_attn"}}}},
					{"user_input": {"arg": {"as_tensor": {"name": "k_attn"}}}},
					{"user_input": {"arg": {"as_tensor": {"name": "x_moe"}}}},
					{"user_input": {"arg": {"as_tensor": {"name": "logits_moe"}}}},
					{"user_input": {"arg": {"as_tensor": {"name": "ids_moe"}}}},
					{"parameter": {"arg": {"name": "sc_moe"}, "parameter_name": "model.layers.0.mlp.experts.gate_scales"}}
				],
				"output_specs": [
					{"user_output": {"arg": {"as_tensor": {"name": "int4_linear"}}}},
					{"user_output": {"arg": {"as_tensor": {"name": "moe_topk_softmax"}}}},
					{"user_output": {"arg": {"as_tensor": {"name": "int4_moe"}}}},
					{"user_output": {"arg": {"as_tensor": {"name": "int4_moe_swiglu"}}}},
					{"user_output": {"arg": {"as_tensor": {"name": "gqa_attention"}}}}
				]
			}
		}
	}`
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, content := range map[string]string{
		"archive_format":    ExpectedArchiveFormat,
		"archive_version":   ExpectedArchiveVersion,
		"models/model.json": modelJSON,
	} {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatalf("zip create %s: %v", name, err)
		}
		if _, err := w.Write([]byte(content)); err != nil {
			t.Fatalf("zip write %s: %v", name, err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zip close: %v", err)
	}
	return buf.Bytes()
}

func TestPlanArtifact_Int4LinearAndMoeSelectsGpuTriton(t *testing.T) {
	manifestBytes := []byte(`{"tensors": {}}`)
	bindingBytes := []byte(`{"bound": {}, "stacked": {}}`)
	archive := syntheticDecodeArchive(t)

	plan, err := PlanArtifact(t.Context(), EmitOptions{
		ManifestBytes: manifestBytes,
		BindingBytes:  bindingBytes,
		DecodeGraph:   archive,
		MachineKind:   "gpu:nvidia l4",
		TreeCommit:    testTreeCommit,
		Goal:          planpb.PlanGoal_PLAN_GOAL_SPEED,
	})
	if err != nil {
		t.Fatalf("PlanArtifact speed L4 failed: %v", err)
	}

	if plan.Goal != planpb.PlanGoal_PLAN_GOAL_SPEED {
		t.Errorf("plan.Goal = %v, want PLAN_GOAL_SPEED", plan.Goal)
	}
	prog := PrimaryProgram(plan)
	if prog == nil {
		t.Fatal("plan has no primary program")
	}
	if len(prog.Segments) != 1 || prog.Segments[0].Run != planpb.SegmentRun_SEGMENT_RUN_CAPTURED {
		t.Fatalf("prog.Segments = %v, want 1 SEGMENT_RUN_CAPTURED segment", prog.Segments)
	}
	if prog.Segments[0].PackageKey == "" {
		t.Error("expected non-empty PackageKey on captured segment")
	}

	byID := make(map[string]*planpb.PlanSite, len(prog.Sites))
	for _, s := range prog.Sites {
		byID[s.Id] = s
	}
	for _, id := range []string{"int4_linear", "moe_topk_softmax", "int4_moe", "int4_moe_swiglu", "gqa_attention"} {
		ps, ok := byID[id]
		if !ok {
			t.Fatalf("missing PlanSite %q", id)
		}
		if ps.Body != "gpu_triton" {
			t.Errorf("site %q body = %q, want gpu_triton", id, ps.Body)
		}
	}

	// RowCounts exceeding max_rows=8 must fall back to reference.
	prefillPlan, err := PlanArtifact(t.Context(), EmitOptions{
		ManifestBytes: manifestBytes,
		BindingBytes:  bindingBytes,
		DecodeGraph:   archive,
		MachineKind:   "gpu:nvidia l4",
		TreeCommit:    testTreeCommit,
		Goal:          planpb.PlanGoal_PLAN_GOAL_SPEED,
		RowCounts:     []int{16},
	})
	if err != nil {
		t.Fatalf("PlanArtifact rows=16 failed: %v", err)
	}
	for _, s := range PrimaryProgram(prefillPlan).Sites {
		if (s.Id == "int4_linear" || s.Id == "moe_topk_softmax" || s.Id == "int4_moe" || s.Id == "int4_moe_swiglu" || s.Id == "gqa_attention") && s.Body != "reference" {
			t.Errorf("rows=16 site %q body = %q, want reference", s.Id, s.Body)
		}
	}
}

func TestEagerFallbackPlan(t *testing.T) {
	if got, err := EagerFallbackPlan(nil); err != nil || got != nil {
		t.Fatalf("EagerFallbackPlan(nil) = (%v, %v), want (nil, nil)", got, err)
	}

	compiled := &planpb.PlanFile{
		TreeCommit: testTreeCommit,
		Goal:       planpb.PlanGoal_PLAN_GOAL_SPEED,
		Programs: []*planpb.Program{
			{
				Name: ProgramNameDecode,
				Segments: []*planpb.Segment{
					{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED, PackageKey: "aaaa"},
					{Name: "submod_1", Run: planpb.SegmentRun_SEGMENT_RUN_PACKAGE, PackageKey: "bbbb"},
					{Name: "submod_2", Run: planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH},
				},
			},
		},
	}
	if err := EnsurePlanIdentity(compiled); err != nil {
		t.Fatalf("EnsurePlanIdentity(compiled): %v", err)
	}
	origHash := compiled.PlanHash

	fallback, err := EagerFallbackPlan(compiled)
	if err != nil {
		t.Fatalf("EagerFallbackPlan: %v", err)
	}
	if fallback.PlanHash == "" || fallback.PlanHash == origHash {
		t.Errorf("fallback PlanHash = %q, want non-empty hash different from compiled %q", fallback.PlanHash, origHash)
	}
	if err := EnsurePlanIdentity(fallback); err != nil {
		t.Errorf("EnsurePlanIdentity(fallback): %v", err)
	}
	for _, seg := range fallback.Programs[0].Segments {
		if seg.Run != planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH {
			t.Errorf("fallback segment %q run = %v, want PLAIN_TORCH", seg.Name, seg.Run)
		}
		if seg.PackageKey != "" {
			t.Errorf("fallback segment %q package_key = %q, want empty", seg.Name, seg.PackageKey)
		}
	}
	// Original plan must remain untouched.
	if compiled.PlanHash != origHash || compiled.Programs[0].Segments[0].PackageKey != "aaaa" {
		t.Errorf("EagerFallbackPlan mutated input plan")
	}
}

func TestPlanSites_TPUAndXLATargets(t *testing.T) {
	cat, err := DefaultKernelCatalog()
	if err != nil {
		t.Fatalf("DefaultKernelCatalog: %v", err)
	}
	sites := []*planpb.CallSite{
		{Node: "int4_lin", Op: "vxpu::int4_linear", Rows: 1, Dtype: "bfloat16"},
		{Node: "fp8_lin", Op: "vxpu::fp8_linear", Rows: 1, Dtype: "bfloat16"},
		{Node: "rmsnorm", Op: "vxpu::fused_add_rmsnorm", Rows: 1, Dtype: "bfloat16"},
		{Node: "qk_rope", Op: "vxpu::fused_qk_norm_rope", Rows: 1, Dtype: "bfloat16"},
		{Node: "rotary", Op: "vxpu::rotary", Rows: 1, Dtype: "bfloat16"},
		{Node: "gqa", Op: "vxpu::gqa_attention", Rows: 1, Dtype: "bfloat16"},
		{Node: "kv_write", Op: "vxpu::paged_kv_write", Rows: 1, Dtype: "bfloat16"},
		{Node: "paged_attn", Op: "vxpu::paged_gqa_attention", Rows: 1, Dtype: "bfloat16"},
		{Node: "topk", Op: "vxpu::moe_topk_softmax", Rows: 1, Dtype: "bfloat16"},
		{Node: "moe", Op: "vxpu::int4_moe", Rows: 1, Dtype: "bfloat16"},
		{Node: "moe_swiglu", Op: "vxpu::int4_moe_swiglu", Rows: 1, Dtype: "bfloat16"},
		{Node: "head", Op: "vxpu::head_linear", Rows: 1, Dtype: "bfloat16"},
	}
	wantBodies := map[string]string{
		"int4_lin":   "reference",
		"fp8_lin":    "reference",
		"rmsnorm":    "reference",
		"qk_rope":    "reference",
		"rotary":     "reference",
		"gqa":        "reference",
		"kv_write":   "reference",
		"paged_attn": "reference",
		"topk":       "reference",
		"moe":        "reference",
		"moe_swiglu": "reference",
		"head":       "f32-copy",
	}

	for _, dev := range []string{"tpu", "tpu:0", "xla", "xla:0"} {
		t.Run(dev, func(t *testing.T) {
			planned, err := PlanSites(t.Context(), sites, cat, nil, dev, PlanOptions{})
			if err != nil {
				t.Fatalf("PlanSites(%q): %v", dev, err)
			}
			for _, ps := range planned {
				if want := wantBodies[ps.Id]; ps.Body != want {
					t.Errorf("site %q body = %q, want %q", ps.Id, ps.Body, want)
				}
			}
		})
	}

	// CUDA-only Triton bodies must be refused on TPU/XLA targets.
	tritonTable := &planpb.KernelTable{
		Sites: []*planpb.SiteEntry{
			{Op: "vxpu::int4_linear", Impl: "gpu_triton"},
		},
	}
	if _, err := PlanSites(t.Context(), sites[:1], cat, tritonTable, "xla:0", PlanOptions{}); err == nil {
		t.Errorf("PlanSites(xla:0) accepted CUDA-only gpu_triton body; want error")
	}
}

func TestPlanArtifact_TPUMachineUsesXLAWithoutPackages(t *testing.T) {
	tpu, err := machines.Lookup("ct6e-standard-1t")
	if err != nil {
		t.Fatalf("machines.Lookup(ct6e-standard-1t): %v", err)
	}
	mk, err := MachineKind(tpu)
	if err != nil {
		t.Fatalf("MachineKind(ct6e-standard-1t): %v", err)
	}

	plan, err := PlanArtifact(t.Context(), EmitOptions{
		ManifestBytes: []byte(`{"tensors": {}}`),
		BindingBytes:  []byte(`{"bound": {}, "stacked": {}}`),
		DecodeGraph:   syntheticDecodeArchive(t),
		MachineKind:   mk,
		TreeCommit:    testTreeCommit,
		Goal:          planpb.PlanGoal_PLAN_GOAL_SPEED,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(tpu): %v", err)
	}
	prog := PrimaryProgram(plan)
	if prog == nil || len(prog.Segments) != 1 {
		t.Fatalf("PrimaryProgram(plan) = %+v, want 1 segment", prog)
	}
	seg := prog.Segments[0]
	if seg.Run != planpb.SegmentRun_SEGMENT_RUN_XLA {
		t.Errorf("TPU segment run = %v, want SEGMENT_RUN_XLA", seg.Run)
	}
	if seg.PackageKey != "" {
		t.Errorf("TPU SEGMENT_RUN_XLA package_key = %q, want empty", seg.PackageKey)
	}
	byID := make(map[string]*planpb.PlanSite, len(prog.Sites))
	for _, s := range prog.Sites {
		byID[s.Id] = s
	}
	for _, id := range []string{"int4_linear", "moe_topk_softmax", "int4_moe", "int4_moe_swiglu", "gqa_attention"} {
		if ps := byID[id]; ps == nil || ps.Body != "reference" {
			t.Errorf("site %q = %+v, want body \"reference\"", id, ps)
		}
	}
	pkgs, err := RequiredPackages(plan, prog.Segments, mk)
	if err != nil {
		t.Fatalf("RequiredPackages(tpu): %v", err)
	}
	if len(pkgs) != 0 {
		t.Errorf("RequiredPackages(tpu) = %+v, want none", pkgs)
	}
}

func TestPlanArtifact_MultiChipTPUSharding(t *testing.T) {
	tpu4, err := machines.Lookup("ct6e-standard-4t")
	if err != nil {
		t.Fatalf("machines.Lookup(ct6e-standard-4t): %v", err)
	}
	mk, err := MachineKind(tpu4)
	if err != nil {
		t.Fatalf("MachineKind(ct6e-standard-4t): %v", err)
	}

	sharding := &planpb.ShardingPlan{
		Strategy:             planpb.ShardingStrategy_SHARDING_STRATEGY_TENSOR_PARALLEL,
		ChipCount:            4,
		Topology:             "2x2",
		MeshShape:            []int32{4},
		MeshAxes:             []string{"model"},
		TensorParallelDegree: 4,
		TensorRules: []*planpb.TensorShardingRule{
			{Pattern: "*.q_proj.weight", PartitionSpec: []string{"model", ""}},
			{Pattern: "*.o_proj.weight", PartitionSpec: []string{"", "model"}},
		},
	}

	unsharded, err := PlanArtifact(t.Context(), EmitOptions{
		ManifestBytes: []byte(`{"tensors": {}}`),
		BindingBytes:  []byte(`{"bound": {}, "stacked": {}}`),
		DecodeGraph:   syntheticDecodeArchive(t),
		MachineKind:   mk,
		TreeCommit:    testTreeCommit,
		Goal:          planpb.PlanGoal_PLAN_GOAL_SPEED,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(unsharded): %v", err)
	}

	sharded, err := PlanArtifact(t.Context(), EmitOptions{
		ManifestBytes: []byte(`{"tensors": {}}`),
		BindingBytes:  []byte(`{"bound": {}, "stacked": {}}`),
		DecodeGraph:   syntheticDecodeArchive(t),
		MachineKind:   mk,
		TreeCommit:    testTreeCommit,
		Goal:          planpb.PlanGoal_PLAN_GOAL_SPEED,
		Sharding:      sharding,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(sharded): %v", err)
	}
	if sharded.Sharding == nil || sharded.Sharding.TensorParallelDegree != 4 || sharded.Sharding.Topology != "2x2" {
		t.Fatalf("unexpected emitted ShardingPlan: %+v", sharded.Sharding)
	}
	if sharded.PlanHash == "" || sharded.PlanHash == unsharded.PlanHash {
		t.Errorf("sharded PlanHash %q should be non-empty and differ from unsharded %q", sharded.PlanHash, unsharded.PlanHash)
	}

	// Invalid sharding plans must be rejected by ValidatePrograms.
	invalid := []struct {
		name string
		sp   *planpb.ShardingPlan
	}{
		{
			name: "unknown strategy",
			sp: &planpb.ShardingPlan{
				Strategy:             planpb.ShardingStrategy(99),
				ChipCount:            4,
				MeshShape:            []int32{4},
				MeshAxes:             []string{"model"},
				TensorParallelDegree: 4,
			},
		},
		{
			name: "mismatched mesh product",
			sp: &planpb.ShardingPlan{
				Strategy:             planpb.ShardingStrategy_SHARDING_STRATEGY_TENSOR_PARALLEL,
				ChipCount:            4,
				MeshShape:            []int32{2},
				MeshAxes:             []string{"model"},
				TensorParallelDegree: 2,
			},
		},
		{
			name: "mesh_shape int32 overflow",
			sp: &planpb.ShardingPlan{
				Strategy:             planpb.ShardingStrategy_SHARDING_STRATEGY_TENSOR_PARALLEL,
				ChipCount:            4,
				MeshShape:            []int32{1073741825, 4},
				MeshAxes:             []string{"data", "model"},
				TensorParallelDegree: 4,
			},
		},
		{
			name: "duplicate mesh axis",
			sp: &planpb.ShardingPlan{
				Strategy:             planpb.ShardingStrategy_SHARDING_STRATEGY_TENSOR_PARALLEL,
				ChipCount:            4,
				MeshShape:            []int32{2, 2},
				MeshAxes:             []string{"model", "model"},
				TensorParallelDegree: 2,
			},
		},
		{
			name: "untrimmed mesh axis",
			sp: &planpb.ShardingPlan{
				Strategy:             planpb.ShardingStrategy_SHARDING_STRATEGY_TENSOR_PARALLEL,
				ChipCount:            4,
				MeshShape:            []int32{4},
				MeshAxes:             []string{" model "},
				TensorParallelDegree: 4,
			},
		},
		{
			name: "model axis dim disagrees with tensor_parallel_degree",
			sp: &planpb.ShardingPlan{
				Strategy:             planpb.ShardingStrategy_SHARDING_STRATEGY_TENSOR_PARALLEL,
				ChipCount:            4,
				MeshShape:            []int32{2, 2},
				MeshAxes:             []string{"data", "model"},
				TensorParallelDegree: 4,
			},
		},
		{
			name: "empty partition_spec",
			sp: &planpb.ShardingPlan{
				Strategy:             planpb.ShardingStrategy_SHARDING_STRATEGY_TENSOR_PARALLEL,
				ChipCount:            4,
				MeshShape:            []int32{4},
				MeshAxes:             []string{"model"},
				TensorParallelDegree: 4,
				TensorRules:          []*planpb.TensorShardingRule{{Pattern: "*.q_proj.weight"}},
			},
		},
		{
			name: "unknown mesh axis in rule",
			sp: &planpb.ShardingPlan{
				Strategy:             planpb.ShardingStrategy_SHARDING_STRATEGY_TENSOR_PARALLEL,
				ChipCount:            4,
				MeshShape:            []int32{4},
				MeshAxes:             []string{"model"},
				TensorParallelDegree: 4,
				TensorRules: []*planpb.TensorShardingRule{
					{Pattern: "*.q_proj.weight", PartitionSpec: []string{"unknown", ""}},
				},
			},
		},
		{
			name: "duplicate mesh axis in rule",
			sp: &planpb.ShardingPlan{
				Strategy:             planpb.ShardingStrategy_SHARDING_STRATEGY_TENSOR_PARALLEL,
				ChipCount:            4,
				MeshShape:            []int32{4},
				MeshAxes:             []string{"model"},
				TensorParallelDegree: 4,
				TensorRules: []*planpb.TensorShardingRule{
					{Pattern: "*.q_proj.weight", PartitionSpec: []string{"model", "model"}},
				},
			},
		},
	}
	for _, tc := range invalid {
		if err := ValidatePrograms(&planpb.PlanFile{Sharding: tc.sp}); err == nil {
			t.Errorf("ValidatePrograms(%s): accepted invalid sharding plan", tc.name)
		}
	}
}

func TestPlanArtifact_PagedKVDenseCPUvsGPU(t *testing.T) {
	ctx := t.Context()

	// Build a minimal decode.pt2 archive representing a uniform-GQA dense model
	// exported with paged KV (only vxpu::paged_kv_write and vxpu::paged_gqa_attention).
	const graphJSON = `{
		"schema_version": {"major": 8, "minor": 20},
		"graph_module": {
			"graph": {
				"inputs": [{"as_tensor": {"name": "x"}}],
				"outputs": [{"as_tensor": {"name": "paged_attn_0"}}],
				"nodes": [
					{
						"name": "kv_write_0",
						"target": "torch.ops.vxpu.paged_kv_write.default",
						"inputs": [],
						"outputs": [],
						"metadata": {"nn_module_stack": "L['self'].model.layers[0].self_attn,model.layers.0.self_attn"}
					},
					{
						"name": "paged_attn_0",
						"target": "torch.ops.vxpu.paged_gqa_attention.default",
						"inputs": [],
						"outputs": [{"as_tensor": {"name": "paged_attn_0"}}],
						"metadata": {"nn_module_stack": "L['self'].model.layers[0].self_attn,model.layers.0.self_attn"}
					}
				],
				"tensor_values": {
					"x": {"dtype": 15, "sizes": [{"as_int": 1}, {"as_int": 1}, {"as_int": 32}]},
					"paged_attn_0": {"dtype": 15, "sizes": [{"as_int": 1}, {"as_int": 4}, {"as_int": 1}, {"as_int": 8}]}
				}
			},
			"signature": {
				"input_specs": [
					{"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
				],
				"output_specs": [
					{"user_output": {"arg": {"as_tensor": {"name": "paged_attn_0"}}}}
				]
			}
		}
	}`
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, content := range map[string]string{
		"archive_format":    ExpectedArchiveFormat,
		"archive_version":   ExpectedArchiveVersion,
		"models/model.json": graphJSON,
	} {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatalf("zip create %s: %v", name, err)
		}
		if _, err := w.Write([]byte(content)); err != nil {
			t.Fatalf("zip write %s: %v", name, err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zip close: %v", err)
	}

	manifestBytes := []byte(`{"source":{"repo":"org/tiny-llama"},"tensors":{"w":{"dtype":"BF16","shape":[32,32],"length":2048}}}`)
	bindingBytes := []byte(`{
		"bound": {"w": {"shape": [32, 32], "dtype": "bfloat16"}},
		"max_cache_len": 16384,
		"max_position_embeddings": 16384,
		"paged_kv": {
			"page_size": 16,
			"num_layers": 2,
			"num_kv_heads": 2,
			"head_dim": 8,
			"dtype": "bfloat16",
			"max_blocks": 1024
		}
	}`)

	cpuKind, err := MachineKindFromName("c3d-standard-60")
	if err != nil {
		t.Fatalf("MachineKindFromName(cpu): %v", err)
	}
	gpuKind, err := MachineKindFromName("g2-standard-48")
	if err != nil {
		t.Fatalf("MachineKindFromName(gpu): %v", err)
	}

	// CPU pass-through: paged KV ops have only reference bodies on CPU, so
	// segments run as plain torch with no compiled packages (and no TreeCommit
	// required, matching external CPU executors).
	cpuPass, err := PlanArtifact(ctx, EmitOptions{
		ManifestBytes: manifestBytes,
		BindingBytes:  bindingBytes,
		DecodeGraph:   buf.Bytes(),
		MachineKind:   cpuKind,
		Goal:          planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(cpu pass-through): %v", err)
	}
	if cpuPass.GetKvPagePool().GetNumPages() <= 0 {
		t.Fatalf("cpu pass-through KvPagePool = %+v, want positive num_pages", cpuPass.GetKvPagePool())
	}
	cpuProg := PrimaryProgram(cpuPass)
	if len(cpuProg.GetSegments()) != 1 {
		t.Fatalf("cpu pass-through segments = %d, want 1", len(cpuProg.GetSegments()))
	}
	if got := cpuProg.Segments[0].GetRun(); got != planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH {
		t.Errorf("cpu pass-through segment run = %v, want SEGMENT_RUN_PLAIN_TORCH", got)
	}
	if got := cpuProg.Segments[0].GetPackageKey(); got != "" {
		t.Errorf("cpu pass-through segment package_key = %q, want empty", got)
	}
	if pkgs, err := RequiredPackages(cpuPass, cpuProg.Segments, cpuKind); err != nil || len(pkgs) != 0 {
		t.Errorf("cpu pass-through RequiredPackages = (%v, %v), want empty", pkgs, err)
	}

	// CPU speed: explicitly compiles packages on CPU.
	cpuSpeed, err := PlanArtifact(ctx, EmitOptions{
		ManifestBytes: manifestBytes,
		BindingBytes:  bindingBytes,
		DecodeGraph:   buf.Bytes(),
		MachineKind:   cpuKind,
		TreeCommit:    testTreeCommit,
		Goal:          planpb.PlanGoal_PLAN_GOAL_SPEED,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(cpu speed): %v", err)
	}
	if got := PrimaryProgram(cpuSpeed).Segments[0].GetRun(); got != planpb.SegmentRun_SEGMENT_RUN_PACKAGE {
		t.Errorf("cpu speed segment run = %v, want SEGMENT_RUN_PACKAGE", got)
	}

	// GPU pass-through: catalog provides gpu_triton kernels for paged KV ops,
	// so segments compile and capture into CUDA graphs.
	gpuPass, err := PlanArtifact(ctx, EmitOptions{
		ManifestBytes: manifestBytes,
		BindingBytes:  bindingBytes,
		DecodeGraph:   buf.Bytes(),
		MachineKind:   gpuKind,
		TreeCommit:    testTreeCommit,
		Goal:          planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(gpu pass-through): %v", err)
	}
	if gpuPass.GetKvPagePool().GetNumPages() <= 0 {
		t.Fatalf("gpu pass-through KvPagePool = %+v, want positive num_pages", gpuPass.GetKvPagePool())
	}
	gpuProg := PrimaryProgram(gpuPass)
	if got := gpuProg.Segments[0].GetRun(); got != planpb.SegmentRun_SEGMENT_RUN_CAPTURED {
		t.Errorf("gpu pass-through segment run = %v, want SEGMENT_RUN_CAPTURED", got)
	}
	if gpuProg.Segments[0].GetPackageKey() == "" {
		t.Errorf("gpu pass-through segment package_key is empty, want non-empty")
	}
	siteByID := make(map[string]string, len(gpuProg.Sites))
	for _, s := range gpuProg.Sites {
		siteByID[s.Id] = s.Body
	}
	for _, id := range []string{"kv_write_0", "paged_attn_0"} {
		if siteByID[id] != "gpu_triton" {
			t.Errorf("gpu pass-through site %q body = %q, want gpu_triton", id, siteByID[id])
		}
	}
}
