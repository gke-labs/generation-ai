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
	"context"
	stderrors "errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/protobuf/encoding/protojson"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	ktesting "k8s.io/client-go/testing"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

func newTestMgmtServer(t *testing.T) (*Server, *fake.Clientset) {
	t.Helper()
	cs := fake.NewSimpleClientset()
	s := &Server{
		clientset:        cs,
		namespace:        "default",
		imageName:        "vxpu-executor:test",
		peerToModel:      make(map[string]string),
		conns:            make(map[string]*grpc.ClientConn),
		externalModel:    make(map[string]string),
		modelEndpoint:    make(map[string]string),
		loadedTags:       make(map[string]string),
		keyModel:         make(map[string]modelRef),
		registeredModels: make(map[string]modelRef),
		executors:        make(map[string]executorInfo),
		models:           make(map[string]modelState),
		vocabs:           make(map[string]*pb.GetVocabResponse),
		liveStats:        newLiveStatsStore(),
	}
	s.reconciler = NewModelReconciler(s)
	return s, cs
}

func testMgmtPlan(t *testing.T) (*planpb.PlanFile, []byte, string, string) {
	t.Helper()
	nodesJSON := `[
		{"target": "torch.ops.vxpu.fp8_linear.default", "name": "fp8_linear_0",
		 "inputs": [{"name": "x", "arg": {"as_tensor": {"name": "input_ids"}}}],
		 "outputs": [{"as_tensor": {"name": "out"}}],
		 "metadata": {"nn_module_stack": "L['self'],model.layers.0.mlp"}}
	]`
	decodeGraph := makePT2DecodeGraph(t, nodesJSON, "out")
	manifestJSON := `{"source":{"repo":"org/model"},"tensors":{}}`
	bindingJSON := `{"bound":{}}`
	plan := &planpb.PlanFile{
		ArtifactMd5: "deadbeef0123456789abcdef01234567",
		TreeCommit:  "abc1234",
		Goal:        planpb.PlanGoal_PLAN_GOAL_SPEED,
		Segments: []*planpb.Segment{
			{
				Name:       "submod_0",
				Run:        planpb.SegmentRun_SEGMENT_RUN_PACKAGE,
				PackageKey: "pkgkey0123456789",
			},
		},
		Sites: []*planpb.PlanSite{
			{
				Id:   "fp8_linear_0",
				Body: "triton_fp8",
			},
		},
	}
	hash, err := kernelplan.PlanHash(plan)
	if err != nil {
		t.Fatalf("PlanHash: %v", err)
	}
	plan.PlanHash = hash
	return plan, decodeGraph, manifestJSON, bindingJSON
}

func TestManagementHandler(t *testing.T) {
	plan, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	nextRetry := time.Date(2026, 11, 28, 12, 34, 56, 0, time.UTC)

	l4Machine, err := machines.Lookup("g2-standard-24")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}

	populateFleet := func(t *testing.T, s *Server) {
		t.Helper()
		s.registeredModels["org/registered-only"] = modelRef{
			Model:    "org/registered-only",
			Commit:   "1111222233334444",
			Artifact: "vxpu-org-registered-only:11112222-test",
		}
		s.registeredModels["org/model"] = modelRef{
			Model:    "org/model",
			Commit:   "aaaa1111bbbb2222",
			Artifact: "vxpu-org-model:aaaa1111-test",
		}

		// Two distinct physical instances of the same model on different machines and phases:
		// they must never be aggregated into one model-level status.
		s.keyModel["inst-gpu-key-111111"] = modelRef{
			Model:    "org/model",
			Commit:   "aaaa1111bbbb2222",
			Artifact: "vxpu-org-model:aaaa1111-test",
		}
		s.keyModel["inst-cpu-key-222222"] = modelRef{
			Model:    "org/model",
			Commit:   "aaaa1111bbbb2222",
			Artifact: "vxpu-org-model:aaaa1111-test",
		}
		s.executors["10.0.0.10:35001"] = executorInfo{
			Endpoint: "10.0.0.10:35001",
			Probe:    machines.ProbeOf(l4Machine),
			Machine:  l4Machine,
		}
		s.executors["10.0.0.11:35002"] = executorInfo{
			Endpoint: "10.0.0.11:35002",
			Probe:    &pb.Probe{Cpu: "Intel Xeon AVX512", CpuThreads: 16},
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
					Plan:         map[string]string{"VXPU_SECRET_SWITCH": "must-not-leak"},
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
		s.reconciler.instances.Store("inst-cpu-key-222222", &instanceState{
			desired: &InstanceDesired{
				Key:        "inst-cpu-key-222222",
				Model:      "org/model",
				Generation: 3,
				Request:    &pb.LoadModelRequest{ManifestJson: manifestJSON},
			},
			status: InstanceStatus{
				Phase:              InstancePhaseFailed,
				ObservedGeneration: 3,
				LastError:          stderrors.New("runtime exited with status 137"),
				NextAttempt:        nextRetry,
			},
			endpoint: "10.0.0.11:35002",
		})
		s.reconciler.instances.Store("inst-refused-333333", &instanceState{
			desired: &InstanceDesired{
				Key:        "inst-refused-333333",
				Model:      "org/bad-model",
				Generation: 1,
				Request: &pb.LoadModelRequest{
					PlanFile: &planpb.PlanFile{
						Goal: planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH,
						Segments: []*planpb.Segment{
							{Name: "submod_0", Run: planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH},
						},
					},
				},
			},
			status: InstanceStatus{
				Phase:              InstancePhaseRefused,
				ObservedGeneration: 1,
				LastError:          stderrors.New("golden token mismatch at step 0"),
			},
			endpoint: "10.0.0.12:35003",
		})
	}

	tests := []struct {
		name            string
		populate        bool
		method          string
		path            string
		accept          string
		wantStatus      int
		wantContentType string
		wantContains    []string
		wantNotContains []string
		checkJSON       func(t *testing.T, body []byte)
	}{
		{
			name:            "empty router landing HTML",
			method:          http.MethodGet,
			path:            "/",
			wantStatus:      http.StatusOK,
			wantContentType: "text/html",
			wantContains: []string{
				"vXPU Router",
				"No registered or active models.",
				"No physical instances tracked by the reconciler.",
			},
		},
		{
			name:            "empty router landing JSON",
			method:          http.MethodGet,
			path:            "/",
			accept:          "application/json",
			wantStatus:      http.StatusOK,
			wantContentType: "application/json",
			checkJSON: func(t *testing.T, body []byte) {
				var st pb.RouterStatus
				if err := protojson.Unmarshal(body, &st); err != nil {
					t.Fatalf("protojson.Unmarshal RouterStatus: %v\n%s", err, body)
				}
				if len(st.Models) != 0 || len(st.Instances) != 0 {
					t.Errorf("got %d models and %d instances, want 0", len(st.Models), len(st.Instances))
				}
			},
		},
		{
			name:            "populated fleet landing HTML shows models and separate physical instances",
			populate:        true,
			method:          http.MethodGet,
			path:            "/",
			wantStatus:      http.StatusOK,
			wantContentType: "text/html",
			wantContains: []string{
				"org/registered-only",
				"org/model",
				"org/bad-model",
				"10.0.0.10:35001",
				"gpu:nvidia l4",
				"10.0.0.11:35002",
				"cpu:intel xeon avx512:",
				"runtime exited with status 137",
				"2026-11-28T12:34:56Z",
				"golden token mismatch at step 0",
				"2 / 2",
				"3 / 3",
				"/instances/inst-gpu-key-111111/plan",
				"/instances/inst-refused-333333/plan",
				plan.PlanHash[:12],
			},
			wantNotContains: []string{
				"VXPU_SECRET_SWITCH",
				"must-not-leak",
			},
		},
		{
			name:            "populated fleet landing JSON returns RouterStatus per physical instance",
			populate:        true,
			method:          http.MethodGet,
			path:            "/",
			accept:          "application/json",
			wantStatus:      http.StatusOK,
			wantContentType: "application/json",
			wantNotContains: []string{
				"VXPU_SECRET_SWITCH",
				"must-not-leak",
			},
			checkJSON: func(t *testing.T, body []byte) {
				var st pb.RouterStatus
				if err := protojson.Unmarshal(body, &st); err != nil {
					t.Fatalf("protojson.Unmarshal RouterStatus: %v\n%s", err, body)
				}
				if len(st.Models) != 3 {
					t.Fatalf("len(Models) = %d, want 3: %+v", len(st.Models), st.Models)
				}
				if len(st.Instances) != 3 {
					t.Fatalf("len(Instances) = %d, want 3: %+v", len(st.Instances), st.Instances)
				}
				byKey := make(map[string]*pb.FleetInstance, len(st.Instances))
				for _, inst := range st.Instances {
					byKey[inst.Key] = inst
				}
				gpuInst := byKey["inst-gpu-key-111111"]
				if gpuInst == nil {
					t.Fatal("missing inst-gpu-key-111111")
				}
				if gpuInst.Phase != pb.InstancePhase_INSTANCE_PHASE_PASSED {
					t.Errorf("gpuInst.Phase = %v, want PASSED", gpuInst.Phase)
				}
				if gpuInst.MachineKind != "gpu:nvidia l4" {
					t.Errorf("gpuInst.MachineKind = %q, want gpu:nvidia l4", gpuInst.MachineKind)
				}
				if gpuInst.PlanHash != plan.PlanHash {
					t.Errorf("gpuInst.PlanHash = %q, want %q", gpuInst.PlanHash, plan.PlanHash)
				}
				if !gpuInst.HasPlan {
					t.Errorf("gpuInst.HasPlan = false, want true")
				}
				if gpuInst.Generation != 2 || gpuInst.ObservedGeneration != 2 {
					t.Errorf("gpuInst gen = %d/%d, want 2/2", gpuInst.ObservedGeneration, gpuInst.Generation)
				}

				cpuInst := byKey["inst-cpu-key-222222"]
				if cpuInst == nil {
					t.Fatal("missing inst-cpu-key-222222")
				}
				if cpuInst.Phase != pb.InstancePhase_INSTANCE_PHASE_FAILED {
					t.Errorf("cpuInst.Phase = %v, want FAILED", cpuInst.Phase)
				}
				if cpuInst.MachineKind != "cpu:intel xeon avx512:" {
					t.Errorf("cpuInst.MachineKind = %q, want cpu:intel xeon avx512:", cpuInst.MachineKind)
				}
				if cpuInst.PlanHash != "" {
					t.Errorf("cpuInst.PlanHash = %q, want empty", cpuInst.PlanHash)
				}
				if cpuInst.HasPlan {
					t.Errorf("cpuInst.HasPlan = true, want false")
				}
				if cpuInst.LastError != "runtime exited with status 137" {
					t.Errorf("cpuInst.LastError = %q, want runtime error", cpuInst.LastError)
				}
				if cpuInst.NextAttemptRfc3339 != "2026-11-28T12:34:56Z" {
					t.Errorf("cpuInst.NextAttemptRfc3339 = %q", cpuInst.NextAttemptRfc3339)
				}
			},
		},
		{
			name:            "instance plan EXPLAIN HTML from decode graph and emitted plan",
			populate:        true,
			method:          http.MethodGet,
			path:            "/instances/inst-gpu-key-111111/plan",
			wantStatus:      http.StatusOK,
			wantContentType: "text/html",
			wantContains: []string{
				"org/model",
				"submod_0",
				"fp8_linear_0",
				"triton_fp8",
				"pkgkey0123456789",
			},
		},
		{
			name:            "instance plan EXPLAIN JSON returns ModelTree",
			populate:        true,
			method:          http.MethodGet,
			path:            "/instances/inst-gpu-key-111111/plan",
			accept:          "application/json",
			wantStatus:      http.StatusOK,
			wantContentType: "application/json",
			checkJSON: func(t *testing.T, body []byte) {
				var tree planpb.ModelTree
				if err := protojson.Unmarshal(body, &tree); err != nil {
					t.Fatalf("protojson.Unmarshal ModelTree: %v\n%s", err, body)
				}
				if tree.Model != "org/model" {
					t.Errorf("tree.Model = %q, want org/model", tree.Model)
				}
				if !tree.HasPlan {
					t.Errorf("tree.HasPlan = false, want true")
				}
				if len(tree.Segments) != 1 || tree.Segments[0].Name != "submod_0" {
					t.Fatalf("unexpected segments: %+v", tree.Segments)
				}
				if len(tree.Segments[0].CallSites) != 1 || tree.Segments[0].CallSites[0].Body != "triton_fp8" {
					t.Errorf("unexpected call sites: %+v", tree.Segments[0].CallSites)
				}
			},
		},
		{
			name:            "instance plan EXPLAIN HTML without decode graph falls back to plan segments",
			populate:        true,
			method:          http.MethodGet,
			path:            "/instances/inst-refused-333333/plan",
			wantStatus:      http.StatusOK,
			wantContentType: "text/html",
			wantContains: []string{
				"org/bad-model",
				"submod_0",
				"plain torch",
			},
		},
		{
			name:       "instance without plan returns 404",
			populate:   true,
			method:     http.MethodGet,
			path:       "/instances/inst-cpu-key-222222/plan",
			wantStatus: http.StatusNotFound,
		},
		{
			name:       "unknown instance returns 404",
			populate:   true,
			method:     http.MethodGet,
			path:       "/instances/does-not-exist/plan",
			wantStatus: http.StatusNotFound,
		},
		{
			name:       "unknown path returns 404",
			populate:   true,
			method:     http.MethodGet,
			path:       "/unknown",
			wantStatus: http.StatusNotFound,
		},
		{
			name:       "POST to landing page returns 405",
			populate:   true,
			method:     http.MethodPost,
			path:       "/",
			wantStatus: http.StatusMethodNotAllowed,
		},
		{
			name:       "DELETE to instance plan returns 405",
			populate:   true,
			method:     http.MethodDelete,
			path:       "/instances/inst-gpu-key-111111/plan",
			wantStatus: http.StatusMethodNotAllowed,
		},
		{
			name:       "POST to model page returns 405",
			populate:   true,
			method:     http.MethodPost,
			path:       "/models/org/model",
			wantStatus: http.StatusMethodNotAllowed,
		},
		{
			name:            "model page HTML shows plan-independent summary, separate instances, and logical plan",
			populate:        true,
			method:          http.MethodGet,
			path:            "/models/org/model",
			wantStatus:      http.StatusOK,
			wantContentType: "text/html",
			wantContains: []string{
				"org/model",
				"1 / 2 serving",
				"gpu:nvidia l4",
				"cpu:intel xeon avx512:",
				"Logical Plan",
				"submod_0",
				"fp8_linear_0",
				"/instances/inst-gpu-key-111111/plan",
			},
			wantNotContains: []string{
				"VXPU_SECRET_SWITCH",
				"must-not-leak",
				"triton_fp8",
			},
		},
		{
			name:            "model page JSON returns ModelStatus with logical plan and separate physical instances",
			populate:        true,
			method:          http.MethodGet,
			path:            "/models/org/model",
			accept:          "application/json",
			wantStatus:      http.StatusOK,
			wantContentType: "application/json",
			checkJSON: func(t *testing.T, body []byte) {
				var ms pb.ModelStatus
				if err := protojson.Unmarshal(body, &ms); err != nil {
					t.Fatalf("protojson.Unmarshal ModelStatus: %v\n%s", err, body)
				}
				if ms.Model == nil || ms.Model.Model != "org/model" {
					t.Fatalf("unexpected model: %+v", ms.Model)
				}
				if ms.Model.InstanceCount != 2 || ms.Model.ServingInstances != 1 {
					t.Errorf("model counts = %d/%d, want 1/2", ms.Model.ServingInstances, ms.Model.InstanceCount)
				}
				if len(ms.Model.MachineKinds) != 2 {
					t.Errorf("MachineKinds = %v, want 2 distinct kinds", ms.Model.MachineKinds)
				}
				if ms.LogicalPlan == nil || ms.LogicalPlan.HasPlan || ms.LogicalPlan.HasMeasurements {
					t.Fatalf("LogicalPlan must be purely logical (HasPlan=false, HasMeasurements=false), got: %+v", ms.LogicalPlan)
				}
				if len(ms.LogicalPlan.Segments) != 1 || len(ms.LogicalPlan.Segments[0].CallSites) != 1 {
					t.Fatalf("unexpected LogicalPlan segments: %+v", ms.LogicalPlan.Segments)
				}
				if len(ms.Instances) != 2 {
					t.Fatalf("len(Instances) = %d, want 2", len(ms.Instances))
				}
			},
		},
		{
			name:            "model page supports percent-encoded slash in model name",
			populate:        true,
			method:          http.MethodGet,
			path:            "/models/org%2Fmodel",
			accept:          "application/json",
			wantStatus:      http.StatusOK,
			wantContentType: "application/json",
			checkJSON: func(t *testing.T, body []byte) {
				var ms pb.ModelStatus
				if err := protojson.Unmarshal(body, &ms); err != nil {
					t.Fatalf("protojson.Unmarshal ModelStatus: %v", err)
				}
				if ms.Model == nil || ms.Model.Model != "org/model" {
					t.Errorf("Model = %+v, want org/model", ms.Model)
				}
			},
		},
		{
			name:            "registered-only model page renders without instances or logical plan",
			populate:        true,
			method:          http.MethodGet,
			path:            "/models/org/registered-only",
			wantStatus:      http.StatusOK,
			wantContentType: "text/html",
			wantContains: []string{
				"org/registered-only",
				"0 / 0 serving",
				"No physical instances currently tracked for this model.",
			},
		},
		{
			name:       "unknown model returns 404",
			populate:   true,
			method:     http.MethodGet,
			path:       "/models/org/does-not-exist",
			wantStatus: http.StatusNotFound,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s, cs := newTestMgmtServer(t)
			if tc.populate {
				populateFleet(t, s)
			}

			// Assert the management UI never makes Kubernetes API calls under locks or at all.
			cs.PrependReactor("*", "*", func(action ktesting.Action) (bool, runtime.Object, error) {
				t.Errorf("unexpected Kubernetes API call during management request: %s %s", action.GetVerb(), action.GetResource().Resource)
				return true, nil, stderrors.New("unexpected k8s call")
			})

			req := httptest.NewRequest(tc.method, tc.path, nil)
			if tc.accept != "" {
				req.Header.Set("Accept", tc.accept)
			}
			rec := httptest.NewRecorder()
			s.ManagementHandler().ServeHTTP(rec, req)

			if rec.Code != tc.wantStatus {
				t.Fatalf("status = %d, want %d; body:\n%s", rec.Code, tc.wantStatus, rec.Body.String())
			}
			if tc.wantContentType != "" {
				gotCT := rec.Header().Get("Content-Type")
				if !strings.Contains(gotCT, tc.wantContentType) {
					t.Errorf("Content-Type = %q, want substring %q", gotCT, tc.wantContentType)
				}
			}
			body := rec.Body.String()
			for _, sub := range tc.wantContains {
				if !strings.Contains(body, sub) {
					t.Errorf("response missing %q;\nbody:\n%s", sub, body)
				}
			}
			for _, sub := range tc.wantNotContains {
				if strings.Contains(body, sub) {
					t.Errorf("response must not contain %q;\nbody:\n%s", sub, body)
				}
			}
			if tc.checkJSON != nil {
				tc.checkJSON(t, rec.Body.Bytes())
			}
		})
	}
}

func TestManagementHandler_LiveReconcilerPlan(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	f := newReconcilerFixture(t, nil)
	f.agent.softwareVersion = "abc1234"
	f.server.reconciler.Stop()
	f.server.reconciler = f.reconciler
	f.reconciler.Start(ctx)
	defer f.reconciler.Stop()

	_, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	f.desired.Model = "org/live-model"
	f.desired.Request = &pb.LoadModelRequest{
		ManifestJson: manifestJSON,
		BindingJson:  bindingJSON,
		DecodeGraph:  decodeGraph,
		Goal:         planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH,
	}

	gen := f.reconciler.SetDesired(f.desired)
	st, err := f.reconciler.Wait(ctx, f.instanceKey, gen)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if st.Phase != InstancePhasePassed {
		t.Fatalf("phase = %v, want passed (err=%v)", st.Phase, st.LastError)
	}

	// Verify GET / JSON reports the live reconciled instance with emitted plan.
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	req.Header.Set("Accept", "application/json")
	rec := httptest.NewRecorder()
	f.server.ManagementHandler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET / status = %d, want 200; body:\n%s", rec.Code, rec.Body.String())
	}
	var rs pb.RouterStatus
	if err := protojson.Unmarshal(rec.Body.Bytes(), &rs); err != nil {
		t.Fatalf("protojson.Unmarshal RouterStatus: %v", err)
	}
	if len(rs.Instances) != 1 {
		t.Fatalf("len(Instances) = %d, want 1", len(rs.Instances))
	}
	inst := rs.Instances[0]
	if inst.Phase != pb.InstancePhase_INSTANCE_PHASE_PASSED {
		t.Errorf("inst.Phase = %v, want PASSED", inst.Phase)
	}
	if inst.PlanHash == "" || !inst.HasPlan {
		t.Errorf("expected non-empty PlanHash and HasPlan=true, got PlanHash=%q HasPlan=%v", inst.PlanHash, inst.HasPlan)
	}
	if inst.Executor != f.execAddr {
		t.Errorf("inst.Executor = %q, want %q", inst.Executor, f.execAddr)
	}

	// Verify GET /instances/{key}/plan renders EXPLAIN HTML from the emitted plan.
	planReq := httptest.NewRequest(http.MethodGet, "/instances/"+f.instanceKey+"/plan", nil)
	planRec := httptest.NewRecorder()
	f.server.ManagementHandler().ServeHTTP(planRec, planReq)
	if planRec.Code != http.StatusOK {
		t.Fatalf("GET plan status = %d, want 200; body:\n%s", planRec.Code, planRec.Body.String())
	}
	if !strings.Contains(planRec.Body.String(), "org/live-model") || !strings.Contains(planRec.Body.String(), "fp8_linear_0") {
		t.Errorf("EXPLAIN HTML missing expected model/site content")
	}
}

func TestLiveStatsStore_HighRateNoSaturation(t *testing.T) {
	st := newLiveStatsStore()
	now := time.Date(2026, 11, 29, 10, 0, 0, 0, time.UTC)
	st.now = func() time.Time { return now }

	// Record 600 requests (well above liveStatsMaxSamples=256) in the same 60s window.
	for range 600 {
		st.Record("inst-fast", "plan-a", 10, 5.0, 2.0, "")
	}

	snap := st.Snapshot("inst-fast", "plan-a")
	if snap == nil {
		t.Fatal("expected non-nil snapshot")
	}
	if snap.TotalRequests != 600 || snap.TotalTokens != 6000 {
		t.Errorf("totals = %d/%d, want 600/6000", snap.TotalRequests, snap.TotalTokens)
	}
	if snap.RequestsPerSecond != 10.0 {
		t.Errorf("RequestsPerSecond = %v, want 10.0 (600/60s, must not cap at 256/60s)", snap.RequestsPerSecond)
	}
	if snap.TokensPerSecond != 100.0 {
		t.Errorf("TokensPerSecond = %v, want 100.0 (6000/60s)", snap.TokensPerSecond)
	}
}

func TestLiveStatsStore_PlanHashIsolationAndStaleRecord(t *testing.T) {
	st := newLiveStatsStore()
	now := time.Date(2026, 11, 29, 10, 0, 0, 0, time.UTC)
	st.now = func() time.Time { return now }

	// Start an in-flight request under plan-a, then reload to plan-b and serve under plan-b.
	doneA := st.Begin("inst-1", "plan-a")
	st.Record("inst-1", "plan-a", 50, 10.0, 5.0, `{"step_ms":{"p50":5.0}}`)

	doneB := st.Begin("inst-1", "plan-b")
	st.Record("inst-1", "plan-b", 20, 4.0, 2.0, `{"step_ms":{"p50":2.0}}`)
	doneB()

	// Late completion from the superseded plan-a must not clobber plan-b's counters or timings.
	st.Record("inst-1", "plan-a", 999, 99.0, 99.0, `{"step_ms":{"p50":99.0}}`)
	doneA()

	snapB := st.Snapshot("inst-1", "plan-b")
	if snapB == nil {
		t.Fatal("expected non-nil snapshot for plan-b")
	}
	if snapB.PlanHash != "plan-b" || snapB.TotalRequests != 1 || snapB.TotalTokens != 20 {
		t.Errorf("plan-b stats clobbered by stale plan-a completion: %+v", snapB)
	}
	if snapB.MedianStepMs == nil || *snapB.MedianStepMs != 2.0 {
		t.Errorf("plan-b MedianStepMs = %v, want 2.0", snapB.MedianStepMs)
	}
	if snapC := st.Snapshot("inst-1", "plan-c"); snapC != nil {
		t.Errorf("expected nil snapshot for unseen plan-c, got %+v", snapC)
	}
}

func TestLiveStatsStore_WindowExpiry(t *testing.T) {
	st := newLiveStatsStore()
	now := time.Date(2026, 11, 29, 10, 0, 0, 0, time.UTC)
	st.now = func() time.Time { return now }

	st.Record("inst-1", "plan-a", 60, 12.0, 4.0, `{"step_ms":{"p50":4.2},"segments":[{"name":"submod_0","ms_per_step":3.5}]}`)
	now = now.Add(61 * time.Second)

	expired := st.Snapshot("inst-1", "plan-a")
	if expired == nil {
		t.Fatal("expected snapshot with historical totals after window expiry")
	}
	if expired.RequestsPerSecond != 0 || expired.TokensPerSecond != 0 || expired.MedianStepMs != nil || len(expired.SegmentTimes) != 0 {
		t.Errorf("expected zeroed rates and cleared window timings after 61s, got %+v", expired)
	}
	if expired.TotalRequests != 1 || expired.TotalTokens != 60 {
		t.Errorf("expected preserved totals (1/60), got %d/%d", expired.TotalRequests, expired.TotalTokens)
	}
}

func TestManagementHandler_ModelCountsAcrossArtifacts(t *testing.T) {
	s, _ := newTestMgmtServer(t)
	s.keyModel["inst-v1"] = modelRef{Model: "org/multi", Commit: "1111", Artifact: "vxpu-org-multi:v1"}
	s.keyModel["inst-v2"] = modelRef{Model: "org/multi", Commit: "2222", Artifact: "vxpu-org-multi:v2"}
	s.reconciler.instances.Store("inst-v1", &instanceState{
		desired: &InstanceDesired{Key: "inst-v1", Model: "org/multi", Generation: 1, Request: &pb.LoadModelRequest{}},
		status:  InstanceStatus{Phase: InstancePhasePassed, ObservedGeneration: 1},
	})
	s.reconciler.instances.Store("inst-v2", &instanceState{
		desired: &InstanceDesired{Key: "inst-v2", Model: "org/multi", Generation: 1, Request: &pb.LoadModelRequest{}},
		status:  InstanceStatus{Phase: InstancePhasePassed, ObservedGeneration: 1},
	})

	req := httptest.NewRequest(http.MethodGet, "/models/org/multi", nil)
	req.Header.Set("Accept", "application/json")
	rec := httptest.NewRecorder()
	s.ManagementHandler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200; body:\n%s", rec.Code, rec.Body.String())
	}
	var ms pb.ModelStatus
	if err := protojson.Unmarshal(rec.Body.Bytes(), &ms); err != nil {
		t.Fatalf("protojson.Unmarshal ModelStatus: %v", err)
	}
	if len(ms.Instances) != 2 {
		t.Fatalf("len(Instances) = %d, want 2", len(ms.Instances))
	}
	if ms.Model.InstanceCount != 2 || ms.Model.ServingInstances != 2 {
		t.Errorf("Model counts = %d/%d, want 2/2 matching len(Instances)", ms.Model.ServingInstances, ms.Model.InstanceCount)
	}
}

func TestManagementHandler_LiveStatsModelAndPlanView(t *testing.T) {
	s, _ := newTestMgmtServer(t)
	now := time.Date(2026, 11, 29, 10, 0, 0, 0, time.UTC)
	s.liveStats.now = func() time.Time { return now }

	plan, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	gpuKey := "inst-gpu-live"
	cpuKey := "inst-cpu-idle"

	s.reconciler.instances.Store(gpuKey, &instanceState{
		desired: &InstanceDesired{
			Key: gpuKey, Model: "org/model", Generation: 1,
			Request: &pb.LoadModelRequest{ManifestJson: manifestJSON, BindingJson: bindingJSON, DecodeGraph: decodeGraph},
		},
		status:   InstanceStatus{Phase: InstancePhasePassed, ObservedGeneration: 1, PlanHash: plan.PlanHash},
		endpoint: "10.0.0.10:35001",
		plan:     plan,
	})
	s.reconciler.instances.Store(cpuKey, &instanceState{
		desired:  &InstanceDesired{Key: cpuKey, Model: "org/model", Generation: 1, Request: &pb.LoadModelRequest{ManifestJson: manifestJSON}},
		status:   InstanceStatus{Phase: InstancePhasePassed, ObservedGeneration: 1, PlanHash: "different-plan-hash"},
		endpoint: "10.0.0.11:35002",
	})

	done1 := s.liveStats.Begin(gpuKey, plan.PlanHash)
	done2 := s.liveStats.Begin(gpuKey, plan.PlanHash)
	defer done1()
	defer done2()

	s.liveStats.Record(gpuKey, plan.PlanHash, 30, 12.0, 4.3, `{"format":"vxpu-telemetry/1","step_ms":{"p50":4.2},"segments":[{"name":"submod_0","ms_per_step":3.5}]}`)
	s.liveStats.Record(gpuKey, plan.PlanHash, 30, 16.0, 4.7, `{"format":"vxpu-telemetry/1","step_ms":{"p50":4.6},"segments":[{"name":"submod_0","ms_per_step":4.1}]}`)

	// Model JSON keeps live stats strictly on gpuKey and nil on cpuKey.
	req := httptest.NewRequest(http.MethodGet, "/models/org/model", nil)
	req.Header.Set("Accept", "application/json")
	rec := httptest.NewRecorder()
	s.ManagementHandler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /models/org/model JSON status = %d", rec.Code)
	}
	var ms pb.ModelStatus
	if err := protojson.Unmarshal(rec.Body.Bytes(), &ms); err != nil {
		t.Fatalf("protojson.Unmarshal ModelStatus: %v", err)
	}
	byKey := make(map[string]*pb.FleetInstance, len(ms.Instances))
	for _, inst := range ms.Instances {
		byKey[inst.Key] = inst
	}
	gpu := byKey[gpuKey]
	if gpu == nil || gpu.LiveStats == nil || gpu.LiveStats.Queued != 1 || !gpu.HasLiveMeasurements {
		t.Fatalf("unexpected gpu live stats: %+v", gpu)
	}
	if gpu.LiveStats.MedianStepMs == nil || *gpu.LiveStats.MedianStepMs != 4.4 || len(gpu.LiveStats.SegmentTimes) != 1 || gpu.LiveStats.SegmentTimes[0].MsPerStep != 3.8 {
		t.Errorf("unexpected gpu timings: %+v", gpu.LiveStats)
	}
	if cpu := byKey[cpuKey]; cpu == nil || cpu.LiveStats != nil {
		t.Errorf("expected nil LiveStats on idle instance, got %+v", cpu)
	}

	// Model HTML renders queue badge and segment timing bar.
	htmlRec := httptest.NewRecorder()
	s.ManagementHandler().ServeHTTP(htmlRec, httptest.NewRequest(http.MethodGet, "/models/org/model", nil))
	for _, want := range []string{"1 queued", "EXPLAIN ANALYZE", "3.800 ms [measured]", "100.0%"} {
		if !strings.Contains(htmlRec.Body.String(), want) {
			t.Errorf("model HTML missing %q", want)
		}
	}

	// Instance plan page attaches live measurements as EXPLAIN ANALYZE with zero false unmatched plan sites.
	planReq := httptest.NewRequest(http.MethodGet, "/instances/"+gpuKey+"/plan", nil)
	planReq.Header.Set("Accept", "application/json")
	planRec := httptest.NewRecorder()
	s.ManagementHandler().ServeHTTP(planRec, planReq)
	var tree planpb.ModelTree
	if err := protojson.Unmarshal(planRec.Body.Bytes(), &tree); err != nil {
		t.Fatalf("protojson.Unmarshal ModelTree: %v", err)
	}
	if !tree.HasPlan || !tree.HasMeasurements || len(tree.UnmatchedPlanSites) != 0 {
		t.Errorf("HasPlan=%v HasMeasurements=%v Unmatched=%d", tree.HasPlan, tree.HasMeasurements, len(tree.UnmatchedPlanSites))
	}
	if tree.Segments[0].TotalMeasuredTimeUs == nil || *tree.Segments[0].TotalMeasuredTimeUs != 3800.0 {
		t.Errorf("segment TotalMeasuredTimeUs = %+v, want 3800.0", tree.Segments[0].TotalMeasuredTimeUs)
	}

	planHTMLRec := httptest.NewRecorder()
	s.ManagementHandler().ServeHTTP(planHTMLRec, httptest.NewRequest(http.MethodGet, "/instances/"+gpuKey+"/plan", nil))
	for _, want := range []string{"MODEL PLAN (EXPLAIN ANALYZE)", `href="/models/org/model"`} {
		if !strings.Contains(planHTMLRec.Body.String(), want) {
			t.Errorf("plan HTML missing %q", want)
		}
	}

	// Reloading to a new plan_hash reverts the plan view to EXPLAIN without stale measurements.
	s.reconciler.mu.Lock()
	if inst := s.reconciler.get(gpuKey); inst != nil {
		inst.status.PlanHash = "new-physical-plan-hash"
	}
	s.reconciler.mu.Unlock()
	reloadedTree, err := s.InstanceModelTree(gpuKey)
	if err != nil {
		t.Fatalf("InstanceModelTree after reload: %v", err)
	}
	if reloadedTree.HasMeasurements {
		t.Errorf("expected HasMeasurements=false after plan_hash change")
	}
}

type liveTelemetryExecutor struct {
	pb.UnimplementedExecutorServer
	gotTelemetry pb.Telemetry
	telemetry    string
}

func (e *liveTelemetryExecutor) ExecuteChat(_ context.Context, req *pb.ExecuteChatRequest) (*pb.ExecuteChatResponse, error) {
	e.gotTelemetry = req.GetTelemetry()
	resp := &pb.ExecuteChatResponse{
		Response: &pb.ChatResponse{
			Text:       "ok",
			Generated:  12,
			PrefillMs:  8.5,
			MsPerToken: 2.5,
		},
	}
	if req.GetTelemetry() != pb.Telemetry_TELEMETRY_NONE {
		resp.TelemetryJson = e.telemetry
	}
	return resp, nil
}

func TestManagementHandler_ProxyTrafficRecordsLiveStats(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	exec := &liveTelemetryExecutor{
		telemetry: `{"format":"vxpu-telemetry/1","step_ms":{"p50":2.4},"segments":[{"name":"submod_0","ms_per_step":1.9}]}`,
	}
	grpcSrv := grpc.NewServer()
	pb.RegisterExecutorServer(grpcSrv, exec)
	go func() { _ = grpcSrv.Serve(lis) }()
	defer grpcSrv.Stop()

	s, _ := newTestMgmtServer(t)
	s.UseStats(1)

	plan, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	key := "inst-proxy-live"
	s.modelEndpoint[key] = lis.Addr().String()
	s.models[key] = modelState{standing: standingPassed}
	s.reconciler.instances.Store(key, &instanceState{
		desired: &InstanceDesired{
			Key:        key,
			Model:      "org/live-stats-model",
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
		endpoint: lis.Addr().String(),
		plan:     plan,
	})

	chatResp, err := s.Chat(ctx, &pb.ChatRequest{
		SessionId: key + ":s0",
		Text:      "hello",
	})
	if err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if chatResp.Generated != 12 {
		t.Fatalf("Chat Generated = %d, want 12", chatResp.Generated)
	}
	if exec.gotTelemetry != pb.Telemetry_TELEMETRY_SUMMARY {
		t.Errorf("executor Telemetry = %v, want TELEMETRY_SUMMARY when UseStats(1) is active", exec.gotTelemetry)
	}

	req := httptest.NewRequest(http.MethodGet, "/models/org/live-stats-model", nil)
	req.Header.Set("Accept", "application/json")
	rec := httptest.NewRecorder()
	s.ManagementHandler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET model JSON status = %d; body:\n%s", rec.Code, rec.Body.String())
	}
	var ms pb.ModelStatus
	if err := protojson.Unmarshal(rec.Body.Bytes(), &ms); err != nil {
		t.Fatalf("protojson.Unmarshal ModelStatus: %v", err)
	}
	if len(ms.Instances) != 1 || ms.Instances[0].LiveStats == nil {
		t.Fatalf("expected 1 instance with LiveStats, got %+v", ms.Instances)
	}
	ls := ms.Instances[0].LiveStats
	if ls.TotalRequests != 1 || ls.TotalTokens != 12 {
		t.Errorf("totals = %d/%d, want 1/12", ls.TotalRequests, ls.TotalTokens)
	}
	if ls.MedianStepMs == nil || *ls.MedianStepMs != 2.4 {
		t.Errorf("MedianStepMs = %v, want 2.4", ls.MedianStepMs)
	}
	if len(ls.SegmentTimes) != 1 || ls.SegmentTimes[0].Name != "submod_0" || ls.SegmentTimes[0].MsPerStep != 1.9 {
		t.Errorf("SegmentTimes = %+v, want submod_0 1.9", ls.SegmentTimes)
	}

	planReq := httptest.NewRequest(http.MethodGet, "/instances/"+key+"/plan", nil)
	planReq.Header.Set("Accept", "application/json")
	planRec := httptest.NewRecorder()
	s.ManagementHandler().ServeHTTP(planRec, planReq)
	if planRec.Code != http.StatusOK {
		t.Fatalf("GET plan JSON status = %d", planRec.Code)
	}
	var tree planpb.ModelTree
	if err := protojson.Unmarshal(planRec.Body.Bytes(), &tree); err != nil {
		t.Fatalf("protojson.Unmarshal ModelTree: %v", err)
	}
	if !tree.HasPlan || !tree.HasMeasurements {
		t.Errorf("HasPlan=%v HasMeasurements=%v, want true/true", tree.HasPlan, tree.HasMeasurements)
	}
}
