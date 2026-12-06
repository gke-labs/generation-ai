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
	stderrors "errors"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

var htmlAttrLinkRe = regexp.MustCompile(`(?i)\b(?:href|src)="([^"]*)"`)

func TestExportStaticSite(t *testing.T) {
	plan, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	l4Machine, err := machines.Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}

	s, _ := newTestMgmtServer(t)
	s.registeredModels["org/model"] = modelRef{
		Model:    "org/model",
		Commit:   "aaaa1111bbbb2222",
		Artifact: "vxpu-org-model:aaaa1111-test",
	}
	s.keyModel["inst-gpu-key-111111"] = modelRef{
		Model:    "org/model",
		Commit:   "aaaa1111bbbb2222",
		Artifact: "vxpu-org-model:aaaa1111-test",
	}
	s.executors["10.0.0.10:35001"] = executorInfo{
		Endpoint: "10.0.0.10:35001",
		Probe:    machines.ProbeOf(l4Machine),
		Machine:  l4Machine,
	}
	s.reconciler.instances.Store("inst-gpu-key-111111", &instanceState{
		desired: &InstanceDesired{
			Key:        "inst-gpu-key-111111",
			Model:      "org/model",
			Generation: 2,
			Request: &pb.LoadModelRequest{
				ManifestJson: manifestJSON,
				BindingJson:  bindingJSON,
				DecodeGraph:  decodeGraph,
				Plan:         map[string]string{"VXPU_SECRET_TOKEN": "must-never-leak"},
			},
		},
		status: InstanceStatus{
			Phase:              InstancePhasePassed,
			ObservedGeneration: 2,
			PlanHash:           plan.PlanHash,
		},
		endpoint: "10.0.0.10:35001",
		plan:     plan,
	})
	s.reconciler.instances.Store("inst/unsafe:key..2", &instanceState{
		desired: &InstanceDesired{
			Key:        "inst/unsafe:key..2",
			Model:      "org/plan-only",
			Generation: 1,
			Request: &pb.LoadModelRequest{
				PlanFile: &planpb.PlanFile{
					Goal: planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH,
					Programs: []*planpb.Program{{
						Name: kernelplan.ProgramNameDecode,
						Segments: []*planpb.Segment{
							{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH},
						},
					}},
				},
			},
		},
		status: InstanceStatus{
			Phase:              InstancePhaseRefused,
			ObservedGeneration: 1,
			LastError:          stderrors.New("golden mismatch"),
		},
		endpoint: "10.0.0.12:35003",
	})

	metaIn := &pb.StaticSnapshotMetadata{
		Commit:            "deadbeef1234567890abcdef",
		CapturedAtRfc3339: "2026-12-04T10:20:30Z",
		Source:            "vxpu-bench",
		Hardware:          "gpu:nvidia l4",
		Benchmarks: []*pb.BenchmarkSummary{{
			Model:               "org/model",
			MachineKind:         "gpu:nvidia l4",
			BandwidthGbs:        300,
			ActiveBytesPerToken: 64 * 1024 * 1024,
			FloorMsPerToken:     0.22,
			FloorTokPerSec:      4500,
			TokensMatch:         true,
			Modes: []*pb.BenchmarkModeResult{
				{
					Name:           "Baseline (--plain-torch)",
					PlanHash:       "basehash11112222",
					MsPerToken:     12.5,
					TokPerSec:      80.0,
					Speedup:        1.0,
					PercentOfFloor: 1.8,
					PeakGpuBytes:   512 * 1024 * 1024,
				},
				{
					Name:           "Optimized (--goal=speed)",
					PlanHash:       plan.PlanHash,
					MsPerToken:     5.0,
					TokPerSec:      200.0,
					Speedup:        2.5,
					PercentOfFloor: 4.4,
					PeakGpuBytes:   600 * 1024 * 1024,
				},
			},
		}},
	}

	httpServer := httptest.NewServer(s.ManagementHandler())
	defer httpServer.Close()

	exports := []struct {
		name string
		run  func(t *testing.T, outDir string)
	}{
		{
			name: "in-memory ExportStaticSite",
			run: func(t *testing.T, outDir string) {
				if err := s.ExportStaticSite(outDir, metaIn); err != nil {
					t.Fatalf("ExportStaticSite: %v", err)
				}
			},
		},
		{
			name: "live HTTP ExportStaticSiteFromURL",
			run: func(t *testing.T, outDir string) {
				if err := ExportStaticSiteFromURL(t.Context(), httpServer.Client(), httpServer.URL, outDir, metaIn); err != nil {
					t.Fatalf("ExportStaticSiteFromURL: %v", err)
				}
			},
		},
	}

	for _, tc := range exports {
		t.Run(tc.name, func(t *testing.T) {
			outDir := t.TempDir()
			// Seed stale instance and model directories to verify re-export clears orphaned entries.
			staleDir := filepath.Join(outDir, "instances", "stale-old-instance")
			if err := os.MkdirAll(staleDir, 0o755); err != nil {
				t.Fatalf("MkdirAll stale dir: %v", err)
			}
			if err := os.WriteFile(filepath.Join(staleDir, "plan.html"), []byte("stale"), 0o644); err != nil {
				t.Fatalf("WriteFile stale plan: %v", err)
			}
			staleModelDir := filepath.Join(outDir, "models", "stale-old-model")
			if err := os.MkdirAll(staleModelDir, 0o755); err != nil {
				t.Fatalf("MkdirAll stale model dir: %v", err)
			}
			if err := os.WriteFile(filepath.Join(staleModelDir, "index.html"), []byte("stale"), 0o644); err != nil {
				t.Fatalf("WriteFile stale model index: %v", err)
			}

			tc.run(t, outDir)

			if _, err := os.Stat(staleDir); !os.IsNotExist(err) {
				t.Errorf("expected stale instance directory to be removed on export, err=%v", err)
			}
			if _, err := os.Stat(staleModelDir); !os.IsNotExist(err) {
				t.Errorf("expected stale model directory to be removed on export, err=%v", err)
			}

			// Verify landing page and JSON snapshots exist and match live router JSON.
			liveStatus := getLiveProtoJSON[pb.RouterStatus](t, s, "/")
			staticStatus := readProtoJSONFile[pb.RouterStatus](t, filepath.Join(outDir, "status.json"))
			if !proto.Equal(liveStatus, staticStatus) {
				t.Errorf("status.json differs from live GET / JSON\ngot:  %v\nwant: %v", staticStatus, liveStatus)
			}

			meta := readProtoJSONFile[pb.StaticSnapshotMetadata](t, filepath.Join(outDir, "snapshot.json"))
			if !proto.Equal(metaIn, meta) {
				t.Errorf("snapshot.json differs from input metadata\ngot:  %v\nwant: %v", meta, metaIn)
			}

			// Verify GPU instance plan and estimates HTML + JSON match live router.
			gpuDir := StaticInstanceDir("inst-gpu-key-111111")
			if gpuDir != "inst-gpu-key-111111" {
				t.Fatalf("expected safe key preserved verbatim, got %q", gpuDir)
			}
			livePlan := getLiveProtoJSON[planpb.ModelTree](t, s, "/instances/inst-gpu-key-111111/plan")
			staticPlan := readProtoJSONFile[planpb.ModelTree](t, filepath.Join(outDir, "instances", gpuDir, "plan.json"))
			if !proto.Equal(livePlan, staticPlan) {
				t.Errorf("plan.json differs from live GET /instances/.../plan JSON")
			}
			liveEst := getLiveProtoJSON[pb.InstanceEstimates](t, s, "/instances/inst-gpu-key-111111/estimates")
			staticEst := readProtoJSONFile[pb.InstanceEstimates](t, filepath.Join(outDir, "instances", gpuDir, "estimates.json"))
			if !proto.Equal(liveEst, staticEst) {
				t.Errorf("estimates.json differs from live GET /instances/.../estimates JSON")
			}

			// Verify sanitized key stays inside instances/ with no path traversal.
			unsafeDir := StaticInstanceDir("inst/unsafe:key..2")
			if strings.ContainsAny(unsafeDir, "/:") || strings.Contains(unsafeDir, "..") {
				t.Fatalf("unsafe directory name %q", unsafeDir)
			}
			if _, err := os.Stat(filepath.Join(outDir, "instances", unsafeDir, "plan.html")); err != nil {
				t.Fatalf("missing sanitized instance plan.html: %v", err)
			}
			if _, err := os.Stat(filepath.Join(outDir, "instances", unsafeDir, "estimates.html")); !os.IsNotExist(err) {
				t.Fatalf("expected no estimates.html for plan-only instance, got err=%v", err)
			}

			// Verify HTML content matches live management UI content + read-only banner + benchmark section.
			indexHTML := readStringFile(t, filepath.Join(outDir, "index.html"))
			for _, want := range []string{
				"Read-only snapshot",
				"Live API disabled",
				"deadbeef1234",
				"2026-12-04T10:20:30Z",
				"gpu:nvidia l4",
				"vxpu-bench",
				"org/model",
				"vxpu-org-model:aaaa1111-test",
				"passed",
				"refused",
				"Measured Benchmarks",
				"Optimized (--goal=speed)",
				"200.00",
				"greedy match",
				"models/org-model/index.html",
				"models/org-model/model.json",
				"instances/inst-gpu-key-111111/plan.html",
				"instances/inst-gpu-key-111111/estimates.html",
				"status.json",
				"snapshot.json",
			} {
				if !strings.Contains(indexHTML, want) {
					t.Errorf("index.html missing %q", want)
				}
			}

			modelDetail := readProtoJSONFile[pb.ModelDetail](t, filepath.Join(outDir, "models", "org-model", "model.json"))
			if modelDetail.GetModel() != "org/model" || modelDetail.GetSlug() != "org-model" {
				t.Errorf("model.json got model=%q slug=%q, want org/model / org-model", modelDetail.GetModel(), modelDetail.GetSlug())
			}
			if len(modelDetail.GetEstimates()) == 0 {
				t.Errorf("model.json missing catalog hardware estimates")
			}
			if len(modelDetail.GetBenchmarks()) != 1 || len(modelDetail.GetMeasured()) == 0 {
				t.Errorf("model.json missing benchmark/measured comparisons: benchmarks=%d measured=%d", len(modelDetail.GetBenchmarks()), len(modelDetail.GetMeasured()))
			}
			if modelDetail.GetMeasured()[0].GetMachine() != "g2-standard-8" {
				t.Errorf("model.json measured machine = %q, want g2-standard-8", modelDetail.GetMeasured()[0].GetMachine())
			}

			modelHTML := readStringFile(t, filepath.Join(outDir, "models", "org-model", "index.html"))
			for _, want := range []string{
				"Read-only snapshot",
				"org/model",
				"Predicted Benchmarks across Hardware",
				"Measured Overlay",
				`svg class="estimates-chart"`,
				`<a class="chart-bar-link" href="plans/g2-standard-8/index.html">`,
				`<a class="chart-bar-link" href="plans/a3-highgpu-8g/index.html">`,
				`<a class="chart-bar-link" href="plans/c3d-standard-60/index.html">`,
				`href="plans/g2-standard-8/index.html"><code>g2-standard-8</code></a>`,
				"g2-standard-8",
				"Optimized (--goal=speed)",
				"200 tok/s",
				"of predicted",
				"greedy match",
				"Active Executors",
				"../../index.html",
				"../../instances/inst-gpu-key-111111/plan.html",
				"../../instances/inst-gpu-key-111111/estimates.html",
				"model.json",
			} {
				if !strings.Contains(modelHTML, want) {
					t.Errorf("models/org-model/index.html missing %q", want)
				}
			}

			// Verify per-machine static plan.json and index.html across observed/measured GPU, modeled GPU, and modeled CPU profiles.
			l4Plan := readProtoJSONFile[pb.ModelHardwarePlan](t, filepath.Join(outDir, "models", "org-model", "plans", "g2-standard-8", "plan.json"))
			if l4Plan.GetSource() != pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MEASURED {
				t.Errorf("static g2-standard-8 plan source = %v, want MEASURED", l4Plan.GetSource())
			}
			if l4Plan.GetInstanceKey() != "inst-gpu-key-111111" {
				t.Errorf("static g2-standard-8 plan InstanceKey = %q, want inst-gpu-key-111111", l4Plan.GetInstanceKey())
			}
			if len(l4Plan.GetMeasured()) == 0 {
				t.Errorf("static g2-standard-8 plan missing measured benchmark overlays")
			}
			if l4Plan.GetTree() == nil || l4Plan.GetTree().GetSegments()[0].GetCallSites()[0].GetBody() != "triton_fp8" {
				t.Errorf("static g2-standard-8 plan missing observed triton_fp8 tree")
			}
			l4PlanHTML := readStringFile(t, filepath.Join(outDir, "models", "org-model", "plans", "g2-standard-8", "index.html"))
			for _, want := range []string{
				"Read-only snapshot",
				"Observed &amp; Measured",
				"Compare Hardware Profiles",
				`href="../a3-highgpu-8g/index.html"`,
				`href="../c3d-standard-60/index.html"`,
				`href="../../index.html"`,
				`href="../../../../index.html"`,
				`href="../../../../instances/inst-gpu-key-111111/plan.html"`,
				`href="plan.json"`,
			} {
				if !strings.Contains(l4PlanHTML, want) {
					t.Errorf("static g2-standard-8 plan index.html missing %q", want)
				}
			}

			h100Plan := readProtoJSONFile[pb.ModelHardwarePlan](t, filepath.Join(outDir, "models", "org-model", "plans", "a3-highgpu-8g", "plan.json"))
			if h100Plan.GetSource() != pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MODELED {
				t.Errorf("static a3-highgpu-8g plan source = %v, want MODELED", h100Plan.GetSource())
			}
			if h100Plan.GetTree() == nil || h100Plan.GetTree().GetSegments()[0].GetRun() != planpb.SegmentRun_SEGMENT_RUN_CAPTURED || h100Plan.GetTree().GetSegments()[0].GetCallSites()[0].GetBody() != "gpu-bf16-copy" {
				t.Errorf("static a3-highgpu-8g plan expected captured gpu-bf16-copy, got %+v", h100Plan.GetTree())
			}

			cpuPlan := readProtoJSONFile[pb.ModelHardwarePlan](t, filepath.Join(outDir, "models", "org-model", "plans", "c3d-standard-60", "plan.json"))
			if cpuPlan.GetSource() != pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MODELED {
				t.Errorf("static c3d-standard-60 plan source = %v, want MODELED", cpuPlan.GetSource())
			}
			if cpuPlan.GetTree() == nil || cpuPlan.GetTree().GetSegments()[0].GetRun() != planpb.SegmentRun_SEGMENT_RUN_PACKAGE || cpuPlan.GetTree().GetSegments()[0].GetCallSites()[0].GetBody() != "reference" {
				t.Errorf("static c3d-standard-60 plan expected package reference, got %+v", cpuPlan.GetTree())
			}

			planHTML := readStringFile(t, filepath.Join(outDir, "instances", gpuDir, "plan.html"))
			for _, want := range []string{
				"Read-only snapshot",
				"Live API disabled",
				"MODEL PLAN (EXPLAIN)",
				"org/model",
				"fp8_linear_0",
				"triton_fp8",
				"pkgkey0123456789",
				"../../index.html",
				"../../models/org-model/index.html",
				"estimates.html",
				"plan.json",
			} {
				if !strings.Contains(planHTML, want) {
					t.Errorf("plan.html missing %q", want)
				}
			}

			estHTML := readStringFile(t, filepath.Join(outDir, "instances", gpuDir, "estimates.html"))
			for _, want := range []string{
				"Read-only snapshot",
				"Live API disabled",
				"Hardware Estimates",
				`svg class="estimates-chart"`,
				"g2-standard-8",
				"c3d-standard-60",
				"mac-m4-pro",
				"owned (3y &#43; 155W @ $0.20/kWh)",
				"../../index.html",
				"../../models/org-model/index.html",
				"plan.html",
				"estimates.json",
			} {
				if !strings.Contains(estHTML, want) {
					t.Errorf("estimates.html missing %q", want)
				}
			}

			macPlan := readProtoJSONFile[pb.ModelHardwarePlan](t, filepath.Join(outDir, "models", "org-model", "plans", "mac-m4-pro", "plan.json"))
			if macPlan.GetEstimate() == nil || macPlan.GetEstimate().GetOnDemandUsdPerHour() <= 0 || macPlan.GetEstimate().GetOnDemandUsdPerMillionTokens() <= 0 {
				t.Errorf("static mac-m4-pro plan missing effective hourly and $/1M tok pricing: %+v", macPlan.GetEstimate())
			}
			if got := macPlan.GetEstimate().GetPriceBasis(); got != "owned (3y + 155W @ $0.20/kWh)" {
				t.Errorf("static mac-m4-pro plan price_basis = %q, want %q", got, "owned (3y + 155W @ $0.20/kWh)")
			}

			// Walk every exported file to assert relative-only, non-broken links and zero secret leakage.
			assertStaticSiteIntegrity(t, outDir, []string{"must-never-leak", "VXPU_SECRET_TOKEN"})
		})
	}
}

func getLiveProtoJSON[T any, PT interface {
	*T
	proto.Message
}](t *testing.T, s *Server, path string) PT {
	t.Helper()
	req := httptest.NewRequest(http.MethodGet, path, nil)
	req.Header.Set("Accept", "application/json")
	rec := httptest.NewRecorder()
	s.ManagementHandler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("live GET %s status = %d, want 200; body=%s", path, rec.Code, rec.Body.String())
	}
	var msg T
	ptr := PT(&msg)
	if err := protojson.Unmarshal(rec.Body.Bytes(), ptr); err != nil {
		t.Fatalf("protojson.Unmarshal live %s: %v", path, err)
	}
	return ptr
}

func readProtoJSONFile[T any, PT interface {
	*T
	proto.Message
}](t *testing.T, path string) PT {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile(%s): %v", path, err)
	}
	var msg T
	ptr := PT(&msg)
	if err := protojson.Unmarshal(raw, ptr); err != nil {
		t.Fatalf("protojson.Unmarshal(%s): %v", path, err)
	}
	return ptr
}

func readStringFile(t *testing.T, path string) string {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile(%s): %v", path, err)
	}
	return string(raw)
}

func assertStaticSiteIntegrity(t *testing.T, rootDir string, forbidden []string) {
	t.Helper()
	absRoot, err := filepath.Abs(rootDir)
	if err != nil {
		t.Fatalf("filepath.Abs: %v", err)
	}
	htmlCount := 0
	err = filepath.WalkDir(absRoot, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			return nil
		}
		content := readStringFile(t, path)
		for _, secret := range forbidden {
			if strings.Contains(content, secret) {
				t.Errorf("file %s leaked forbidden string %q", path, secret)
			}
		}
		if !strings.HasSuffix(path, ".html") {
			return nil
		}
		htmlCount++
		if !strings.Contains(content, "Read-only snapshot") {
			t.Errorf("HTML file %s missing read-only snapshot banner", path)
		}
		for _, match := range htmlAttrLinkRe.FindAllStringSubmatch(content, -1) {
			target := match[1]
			if target == "" || strings.HasPrefix(target, "#") {
				continue
			}
			if strings.HasPrefix(target, "/") || strings.Contains(target, "://") {
				t.Errorf("HTML file %s contains non-relative link %q", path, target)
				continue
			}
			resolved := filepath.Clean(filepath.Join(filepath.Dir(path), target))
			rel, err := filepath.Rel(absRoot, resolved)
			if err != nil || strings.HasPrefix(rel, "..") {
				t.Errorf("HTML file %s link %q escapes static root (%s)", path, target, resolved)
				continue
			}
			info, err := os.Stat(resolved)
			if err != nil || info.IsDir() {
				t.Errorf("HTML file %s has broken link %q (resolved %s): err=%v", path, target, resolved, err)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("WalkDir(%s): %v", rootDir, err)
	}
	if htmlCount < 3 {
		t.Errorf("expected at least 3 exported HTML pages, got %d", htmlCount)
	}
}

func TestStaticInstanceDirAndDefaultTimestamp(t *testing.T) {
	for _, key := range []string{".hidden", "_drafts", strings.Repeat("a", maxSafeSegmentLen+10), "../escape", "___"} {
		dir := StaticInstanceDir(key)
		if dir == key {
			t.Errorf("StaticInstanceDir(%q) should hash unsafe key, got verbatim", key)
		}
		if dir == "" || dir[0] == '.' || dir[0] == '_' || len(dir) > maxSafeSegmentLen || strings.Contains(dir, "..") || strings.ContainsAny(dir, "/:\\") {
			t.Errorf("StaticInstanceDir(%q) = %q is not GitHub Pages-safe", key, dir)
		}
	}

	outDir := t.TempDir()
	if err := WriteStaticSite(outDir, &StaticSiteSnapshot{}); err != nil {
		t.Fatalf("WriteStaticSite with empty metadata: %v", err)
	}
	meta := readProtoJSONFile[pb.StaticSnapshotMetadata](t, filepath.Join(outDir, "snapshot.json"))
	if _, err := time.Parse(time.RFC3339, meta.GetCapturedAtRfc3339()); err != nil {
		t.Errorf("expected default RFC3339 CapturedAtRfc3339, got %q (%v)", meta.GetCapturedAtRfc3339(), err)
	}
}
