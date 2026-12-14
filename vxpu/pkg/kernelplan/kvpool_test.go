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
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

func pagedKVFixture(t *testing.T, denseWeightBytes int64, pageSize, numLayers, numKVHeads, maxPos int, extraConfig bool) (manifestBytes, bindingBytes []byte) {
	t.Helper()
	manifest := map[string]any{
		"tensors": map[string]any{
			"model.embed_tokens.weight": map[string]any{
				"dtype":  "BF16",
				"shape":  []int{151936, 2048},
				"length": denseWeightBytes,
			},
		},
	}
	binding := map[string]any{
		"bound": map[string]any{
			"model.embed_tokens.weight": map[string]any{
				"dtype": "BF16",
				"shape": []int{151936, 2048},
			},
		},
		"max_cache_len":           maxPos,
		"max_position_embeddings": maxPos,
		"paged_kv": map[string]any{
			"page_size":    pageSize,
			"num_layers":   numLayers,
			"num_kv_heads": numKVHeads,
			"head_dim":     128,
			"dtype":        "bfloat16",
			"max_blocks":   (maxPos + pageSize - 1) / pageSize,
		},
	}
	if extraConfig {
		manifest["config"] = map[string]any{"vocab_size": 256}
		binding["step_tokens"] = 4
	}
	var err error
	if manifestBytes, err = json.Marshal(manifest); err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	if bindingBytes, err = json.Marshal(binding); err != nil {
		t.Fatalf("marshal binding: %v", err)
	}
	return manifestBytes, bindingBytes
}

func TestPlanArtifact_KVPagePoolSizing(t *testing.T) {
	ctx := t.Context()
	// Qwen3-30B-A3B geometry: 48 layers, 4 KV heads, head_dim=128, bf16, page_size=16, 40960 context (2560 pages).
	qwen30BManifest, qwen30BBinding := pagedKVFixture(t, 16_500_000_000, 16, 48, 4, 40960, false)
	smallManifest, smallBinding := pagedKVFixture(t, 4_000_000_000, 16, 48, 4, 40960, false)

	cases := []struct {
		name        string
		machine     string
		manifest    []byte
		binding     []byte
		concurrency int
		wantNil     bool
		wantExact   int32
		wantMin     int32
		wantMax     int32
		wantErr     string
	}{
		{name: "a100_40gb_full_context", machine: "a2-highgpu-1g", manifest: qwen30BManifest, binding: qwen30BBinding, wantExact: 2560},
		{name: "h100_80gb_full_context", machine: "a3-highgpu-8g", manifest: qwen30BManifest, binding: qwen30BBinding, wantExact: 2560},
		{name: "rtx_pro_6000_full_context", machine: "g4-standard-48", manifest: qwen30BManifest, binding: qwen30BBinding, wantExact: 2560},
		{name: "rtx_pro_6000_concurrency_4", machine: "g4-standard-48", manifest: qwen30BManifest, binding: qwen30BBinding, concurrency: 4, wantExact: 10240},
		{name: "a100_concurrency_8_vram_capped", machine: "a2-highgpu-1g", manifest: qwen30BManifest, binding: qwen30BBinding, concurrency: 8, wantMin: 2561, wantMax: 20479},
		{name: "l4_scales_down_safely", machine: "g2-standard-8", manifest: qwen30BManifest, binding: qwen30BBinding, wantMin: MinKVPoolPages, wantMax: 2559},
		{name: "l4_small_model_full_context", machine: "g2-standard-8", manifest: smallManifest, binding: smallBinding, wantExact: 2560},
		{name: "t4_insufficient_vram", machine: "n1-standard-8-t4", manifest: qwen30BManifest, binding: qwen30BBinding, wantErr: "insufficient accelerator memory"},
		{name: "non_paged_leaves_pool_nil", machine: "g2-standard-8", manifest: []byte(`{"tensors":{}}`), binding: []byte(`{"bound":{},"max_cache_len":8192}`), wantNil: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mk, err := MachineKindFromName(tc.machine)
			if err != nil {
				t.Fatalf("MachineKindFromName(%q): %v", tc.machine, err)
			}
			plan, err := PlanArtifact(ctx, EmitOptions{
				ManifestBytes:     tc.manifest,
				BindingBytes:      tc.binding,
				TreeCommit:        "abc1234",
				MachineKind:       mk,
				KVPoolConcurrency: tc.concurrency,
			})
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("err = %v, want substring %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("PlanArtifact: %v", err)
			}
			kv := plan.GetKvPagePool()
			if tc.wantNil {
				if kv != nil {
					t.Fatalf("KvPagePool = %+v, want nil", kv)
				}
				return
			}
			if kv == nil {
				t.Fatal("expected KvPagePool to be set")
			}
			if kv.GetPageSize() != 16 {
				t.Errorf("page_size = %d, want 16", kv.GetPageSize())
			}
			if tc.wantExact > 0 && kv.GetNumPages() != tc.wantExact {
				t.Errorf("num_pages = %d, want %d", kv.GetNumPages(), tc.wantExact)
			}
			if tc.wantMin > 0 && (kv.GetNumPages() < tc.wantMin || kv.GetNumPages() > tc.wantMax) {
				t.Errorf("num_pages = %d, want in [%d, %d]", kv.GetNumPages(), tc.wantMin, tc.wantMax)
			}
		})
	}
}

func TestPlanArtifact_KVPagePoolIdentityAndPackageInvariance(t *testing.T) {
	ctx := t.Context()
	manifestBytes, bindingBytes := pagedKVFixture(t, 16_500_000_000, 16, 48, 4, 40960, false)
	rtx, err := machines.Lookup("g4-standard-48")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	rtxKind, err := MachineKind(rtx)
	if err != nil {
		t.Fatalf("MachineKind: %v", err)
	}

	plan1, err := PlanArtifact(ctx, EmitOptions{
		ManifestBytes: manifestBytes, BindingBytes: bindingBytes, TreeCommit: "abc1234", MachineKind: rtxKind,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(concurrency=1): %v", err)
	}
	plan1Explicit, err := PlanArtifact(ctx, EmitOptions{
		ManifestBytes: manifestBytes, BindingBytes: bindingBytes, TreeCommit: "abc1234", MachineKind: rtxKind, GPUMemoryBytes: rtx.GPU.MemoryBytes,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(explicit VRAM): %v", err)
	}
	if plan1.GetPlanHash() != plan1Explicit.GetPlanHash() {
		t.Fatalf("explicit VRAM plan_hash = %q, want %q", plan1Explicit.GetPlanHash(), plan1.GetPlanHash())
	}

	plan4, err := PlanArtifact(ctx, EmitOptions{
		ManifestBytes: manifestBytes, BindingBytes: bindingBytes, TreeCommit: "abc1234", MachineKind: rtxKind, KVPoolConcurrency: 4,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(concurrency=4): %v", err)
	}
	if plan1.GetPlanHash() == plan4.GetPlanHash() {
		t.Fatal("expected PlanHash to differ when KvPagePool changes")
	}

	segs := []*planpb.Segment{{Name: "seg_0", Run: planpb.SegmentRun_SEGMENT_RUN_CAPTURED}}
	plan1.Programs[0].Segments = segs
	plan4.Programs[0].Segments = segs
	pkgs1, err := RequiredPackages(plan1, segs, rtxKind)
	if err != nil {
		t.Fatalf("RequiredPackages(plan1): %v", err)
	}
	pkgs4, err := RequiredPackages(plan4, segs, rtxKind)
	if err != nil {
		t.Fatalf("RequiredPackages(plan4): %v", err)
	}
	if len(pkgs1) != 1 || len(pkgs4) != 1 || pkgs1[0].Key != pkgs4[0].Key {
		t.Fatalf("expected identical package key across KV pool sizes, got %+v vs %+v", pkgs1, pkgs4)
	}
}

func TestPlanArtifact_KVPagePoolSeparateDraft(t *testing.T) {
	ctx := t.Context()
	targetManifest, targetBinding := pagedKVFixture(t, 16_500_000_000, 16, 48, 4, 40960, true)
	l4Kind, err := MachineKindFromName("g2-standard-8")
	if err != nil {
		t.Fatalf("MachineKindFromName: %v", err)
	}
	basePlan, err := PlanArtifact(ctx, EmitOptions{
		ManifestBytes: targetManifest, BindingBytes: targetBinding, TreeCommit: "abc1234", MachineKind: l4Kind,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(base): %v", err)
	}

	writeDraft := func(pageSize int) string {
		dir := t.TempDir()
		m, b := pagedKVFixture(t, 1_000_000_000, pageSize, 8, 2, 40960, true)
		if err := os.WriteFile(filepath.Join(dir, "manifest.json"), m, 0644); err != nil {
			t.Fatalf("write draft manifest: %v", err)
		}
		if err := os.WriteFile(filepath.Join(dir, "binding.json"), b, 0644); err != nil {
			t.Fatalf("write draft binding: %v", err)
		}
		return dir
	}

	depth := int32(2)
	specPlan, err := PlanArtifact(ctx, EmitOptions{
		ManifestBytes: targetManifest, BindingBytes: targetBinding, TreeCommit: "abc1234", MachineKind: l4Kind,
		Speculation: &SpeculationOptions{DraftArtifact: writeDraft(16), FixedDepth: &depth},
	})
	if err != nil {
		t.Fatalf("PlanArtifact(speculative): %v", err)
	}
	if specPlan.GetKvPagePool().GetNumPages() >= basePlan.GetKvPagePool().GetNumPages() {
		t.Fatalf("expected co-resident draft weights+KV to reduce L4 num_pages: spec=%d base=%d",
			specPlan.GetKvPagePool().GetNumPages(), basePlan.GetKvPagePool().GetNumPages())
	}

	if _, err := PlanArtifact(ctx, EmitOptions{
		ManifestBytes: targetManifest, BindingBytes: targetBinding, TreeCommit: "abc1234", MachineKind: l4Kind,
		Speculation: &SpeculationOptions{DraftArtifact: writeDraft(32), FixedDepth: &depth},
	}); err == nil || !strings.Contains(err.Error(), "page_size") {
		t.Fatalf("PlanArtifact(mismatched draft page_size) err = %v, want page_size mismatch error", err)
	}
}
