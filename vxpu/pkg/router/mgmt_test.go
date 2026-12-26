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
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"google.golang.org/grpc"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"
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
	manifestJSON := `{"source":{"repo":"org/model"},"config":{"num_experts_per_tok":1},"tensors":{"e0":{"length":3625000000},"e1":{"length":3625000000},"e2":{"length":3625000000},"e3":{"length":3625000000}}}`
	bindingJSON := `{"bound":{"model.embed_tokens.weight":{"length":500000000,"dtype":"BF16"},"model.layers.0.self_attn.weight":{"length":1500000000,"dtype":"BF16"}},"stacked":{"model.layers.0.mlp.experts":{"parts":[["e0"],["e1"],["e2"],["e3"]],"stack":true}}}`
	plan := &planpb.PlanFile{
		ArtifactMd5: "deadbeef0123456789abcdef01234567",
		TreeCommit:  "abc1234",
		Goal:        planpb.PlanGoal_PLAN_GOAL_SPEED,
		Programs: []*planpb.Program{{
			Name: kernelplan.ProgramNameDecode,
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
		}},
	}
	hash, err := kernelplan.PlanHash(plan)
	if err != nil {
		t.Fatalf("PlanHash: %v", err)
	}
	plan.PlanHash = hash
	return plan, decodeGraph, manifestJSON, bindingJSON
}

func testMgmtLoadReq(manifestJSON, bindingJSON string, decodeGraph []byte) *pb.LoadModelRequest {
	return &pb.LoadModelRequest{
		ManifestJson: manifestJSON,
		BindingJson:  bindingJSON,
		DecodeGraph:  decodeGraph,
	}
}

type mgmtInstanceSeed struct {
	key          string
	model        string
	commit       string
	artifact     string
	unregistered bool
	endpoint     string
	machine      string
	probe        *pb.Probe
	generation   int64
	phase        InstancePhase
	request      *pb.LoadModelRequest
	plan         *planpb.PlanFile
	planHash     string
	lastError    error
	nextAttempt  time.Time
}

func seedMgmtInstance(t *testing.T, s *Server, spec mgmtInstanceSeed) {
	t.Helper()
	if !spec.unregistered && spec.model != "" {
		ref, exists := s.registeredModels[spec.model]
		if !exists || spec.commit != "" || spec.artifact != "" {
			ref = modelRef{
				Model:    spec.model,
				Commit:   spec.commit,
				Artifact: spec.artifact,
			}
			s.registeredModels[spec.model] = ref
		}
		s.keyModel[spec.key] = ref
	}

	endpoint := spec.endpoint
	if endpoint == "" && (spec.machine != "" || spec.probe != nil) {
		endpoint = "10.0.0.1:8080"
	}
	if spec.machine != "" {
		m, err := machines.Lookup(spec.machine)
		if err != nil {
			t.Fatalf("machines.Lookup(%s): %v", spec.machine, err)
		}
		s.executors[endpoint] = executorInfo{
			Endpoint: endpoint,
			Probe:    machines.ProbeOf(m),
			Machine:  m,
		}
	} else if spec.probe != nil {
		s.executors[endpoint] = executorInfo{
			Endpoint: endpoint,
			Probe:    spec.probe,
		}
	}

	gen := spec.generation
	if gen == 0 {
		gen = 1
	}
	phase := spec.phase
	if phase == "" {
		phase = InstancePhasePassed
	}
	planHash := spec.planHash
	if planHash == "" && spec.plan != nil {
		planHash = spec.plan.GetPlanHash()
	}
	var req *pb.LoadModelRequest
	if spec.request != nil {
		req = proto.CloneOf(spec.request)
	}
	s.reconciler.instances.Store(spec.key, &instanceState{
		desired: &InstanceDesired{
			Key:        spec.key,
			Model:      spec.model,
			Generation: gen,
			Request:    req,
		},
		status: InstanceStatus{
			Phase:              phase,
			ObservedGeneration: gen,
			PlanHash:           planHash,
			LastError:          spec.lastError,
			NextAttempt:        spec.nextAttempt,
		},
		endpoint: endpoint,
		plan:     spec.plan,
	})
}

func seedMgmtFleet(t *testing.T, s *Server, specs ...mgmtInstanceSeed) {
	t.Helper()
	for _, spec := range specs {
		seedMgmtInstance(t, s, spec)
	}
}

func TestManagementHandler(t *testing.T) {
	plan, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	nextRetry := time.Date(2026, 11, 28, 12, 34, 56, 0, time.UTC)

	populateFleet := func(t *testing.T, s *Server) {
		t.Helper()
		s.registeredModels["org/registered-only"] = modelRef{
			Model:    "org/registered-only",
			Commit:   "1111222233334444",
			Artifact: "vxpu-org-registered-only:11112222-test",
		}
		gpuReq := testMgmtLoadReq(manifestJSON, bindingJSON, decodeGraph)
		gpuReq.Plan = map[string]string{"VXPU_SECRET_SWITCH": "must-not-leak"}

		// Two distinct physical instances of the same model on different machines and phases:
		// they must never be aggregated into one model-level status.
		seedMgmtFleet(t, s,
			mgmtInstanceSeed{
				key:        "inst-gpu-key-111111",
				model:      "org/model",
				commit:     "aaaa1111bbbb2222",
				artifact:   "vxpu-org-model:aaaa1111-test",
				endpoint:   "10.0.0.10:35001",
				machine:    "g2-standard-24",
				generation: 2,
				request:    gpuReq,
				plan:       plan,
			},
			mgmtInstanceSeed{
				key:         "inst-cpu-key-222222",
				model:       "org/model",
				endpoint:    "10.0.0.11:35002",
				probe:       &pb.Probe{Cpu: "Intel Xeon AVX512", CpuThreads: 16},
				generation:  3,
				phase:       InstancePhaseFailed,
				request:     &pb.LoadModelRequest{ManifestJson: manifestJSON},
				lastError:   stderrors.New("runtime exited with status 137"),
				nextAttempt: nextRetry,
			},
			mgmtInstanceSeed{
				key:          "inst-refused-333333",
				model:        "org/bad-model",
				unregistered: true,
				endpoint:     "10.0.0.12:35003",
				phase:        InstancePhaseRefused,
				request: &pb.LoadModelRequest{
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
				lastError: stderrors.New("golden token mismatch at step 0"),
			},
		)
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
			wantContains:    []string{"vXPU Router"},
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
				"/models/org-model",
				"/models/org-registered-only",
				"/instances/inst-gpu-key-111111/plan",
				"/instances/inst-gpu-key-111111/estimates",
				"/instances/inst-refused-333333/plan",
			},
			wantNotContains: []string{
				"VXPU_SECRET_SWITCH",
				"must-not-leak",
			},
		},
		{
			name:            "model detail HTML renders predicted hardware, chart, and active executors",
			populate:        true,
			method:          http.MethodGet,
			path:            "/models/org-model",
			wantStatus:      http.StatusOK,
			wantContentType: "text/html",
			wantContains: []string{
				"org/model",
				"/instances/inst-gpu-key-111111/plan",
				"/instances/inst-gpu-key-111111/estimates",
			},
			wantNotContains: []string{
				"VXPU_SECRET_SWITCH",
				"must-not-leak",
				"org/bad-model",
			},
		},
		{
			name:            "model detail JSON returns ModelDetail proto",
			populate:        true,
			method:          http.MethodGet,
			path:            "/models/org-model",
			accept:          "application/json",
			wantStatus:      http.StatusOK,
			wantContentType: "application/json",
			checkJSON: func(t *testing.T, body []byte) {
				var detail pb.ModelDetail
				if err := protojson.Unmarshal(body, &detail); err != nil {
					t.Fatalf("protojson.Unmarshal ModelDetail: %v\n%s", err, body)
				}
				if detail.GetModel() != "org/model" || detail.GetSlug() != "org-model" {
					t.Errorf("got model=%q slug=%q, want org/model / org-model", detail.GetModel(), detail.GetSlug())
				}
				if len(detail.GetActiveHardware()) == 0 || detail.GetActiveHardware()[0].GetMachine() != "g2-standard-24" {
					t.Errorf("ActiveHardware = %v, want g2-standard-24", detail.GetActiveHardware())
				}
				if len(detail.GetEstimates()) == 0 {
					t.Errorf("expected catalog hardware estimates on ModelDetail")
				}
				if len(detail.GetInstances()) != 2 {
					t.Errorf("len(Instances) = %d, want 2 (filtered to org/model)", len(detail.GetInstances()))
				}
			},
		},
		{
			name:       "unknown model slug returns 404",
			populate:   true,
			method:     http.MethodGet,
			path:       "/models/does-not-exist",
			wantStatus: http.StatusNotFound,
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
				if !gpuInst.HasEstimates {
					t.Errorf("gpuInst.HasEstimates = false, want true")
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
				if cpuInst.HasEstimates {
					t.Errorf("cpuInst.HasEstimates = true, want false")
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
			name:            "instance hardware estimates HTML smoke check and secret non-leakage",
			populate:        true,
			method:          http.MethodGet,
			path:            "/instances/inst-gpu-key-111111/estimates",
			wantStatus:      http.StatusOK,
			wantContentType: "text/html",
			wantContains: []string{
				"org/model",
				"g2-standard-24",
			},
			wantNotContains: []string{
				"VXPU_SECRET_SWITCH",
				"must-not-leak",
			},
		},
		{
			name:            "instance hardware estimates JSON returns InstanceEstimates protojson",
			populate:        true,
			method:          http.MethodGet,
			path:            "/instances/inst-gpu-key-111111/estimates",
			accept:          "application/json",
			wantStatus:      http.StatusOK,
			wantContentType: "application/json",
			wantNotContains: []string{
				"VXPU_SECRET_SWITCH",
				"must-not-leak",
			},
			checkJSON: func(t *testing.T, body []byte) {
				var est pb.InstanceEstimates
				if err := protojson.Unmarshal(body, &est); err != nil {
					t.Fatalf("protojson.Unmarshal InstanceEstimates: %v\n%s", err, body)
				}
				if est.Key != "inst-gpu-key-111111" || est.Model != "org/model" {
					t.Errorf("unexpected header: key=%q model=%q", est.Key, est.Model)
				}
				if est.CurrentMachine != "g2-standard-24" {
					t.Errorf("CurrentMachine = %q, want g2-standard-24", est.CurrentMachine)
				}
				if est.DenseBytes != 16_500_000_000 {
					t.Errorf("DenseBytes = %d, want 16500000000", est.DenseBytes)
				}
				byMachine := make(map[string]*pb.HardwareEstimate, len(est.Estimates))
				var hasGPU, hasCPU, hasCurrent bool
				for _, e := range est.Estimates {
					byMachine[e.Machine] = e
					if e.IsGpu {
						hasGPU = true
					} else {
						hasCPU = true
					}
					if e.IsCurrent {
						if e.Machine != "g2-standard-24" {
							t.Errorf("unexpected IsCurrent on %q", e.Machine)
						}
						hasCurrent = true
					}
				}
				if !hasGPU || !hasCPU {
					t.Errorf("expected both GPU and pure-CPU estimates: hasGPU=%v hasCPU=%v", hasGPU, hasCPU)
				}
				if !hasCurrent {
					t.Errorf("expected g2-standard-24 to have IsCurrent=true")
				}
				if l4 := byMachine["g2-standard-8"]; l4 == nil || !l4.Fits || l4.TokensPerSec <= 0 {
					t.Errorf("expected feasible g2-standard-8 estimate, got %+v", l4)
				}
				if t4 := byMachine["n1-standard-8-t4"]; t4 == nil || t4.Fits || t4.InfeasibleReason == "" {
					t.Errorf("expected infeasible n1-standard-8-t4 estimate, got %+v", t4)
				}
				if cpu := byMachine["c3d-standard-60"]; cpu == nil || !cpu.Fits || cpu.IsGpu || cpu.TokensPerSec <= 0 {
					t.Errorf("expected feasible pure-CPU c3d-standard-60 estimate, got %+v", cpu)
				}
			},
		},
		{
			name:       "instance without binding metadata returns 404 for estimates",
			populate:   true,
			method:     http.MethodGet,
			path:       "/instances/inst-cpu-key-222222/estimates",
			wantStatus: http.StatusNotFound,
		},
		{
			name:       "unknown instance returns 404 for estimates",
			populate:   true,
			method:     http.MethodGet,
			path:       "/instances/does-not-exist/estimates",
			wantStatus: http.StatusNotFound,
		},
		{
			name:       "POST to instance estimates returns 405",
			populate:   true,
			method:     http.MethodPost,
			path:       "/instances/inst-gpu-key-111111/estimates",
			wantStatus: http.StatusMethodNotAllowed,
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
				"triton_fp8",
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

func TestInstanceModelTree_SpeculativeUsesVerifyGraph(t *testing.T) {
	s, _ := newTestMgmtServer(t)

	decodeNodes := `[
		{"target": "torch.ops.vxpu.fp8_linear.default", "name": "decode_only_node",
		 "inputs": [{"name": "x", "arg": {"as_tensor": {"name": "input_ids"}}}],
		 "outputs": [{"as_tensor": {"name": "out"}}],
		 "metadata": {"nn_module_stack": "L['self'],model.layers.0.mlp"}}
	]`
	verifyNodes := `[
		{"target": "torch.ops.vxpu.fp8_linear.default", "name": "verify_only_node",
		 "inputs": [{"name": "x", "arg": {"as_tensor": {"name": "input_ids"}}}],
		 "outputs": [{"as_tensor": {"name": "out"}}],
		 "metadata": {"nn_module_stack": "L['self'],model.layers.0.mlp"}}
	]`
	decodeGraph := makePT2DecodeGraph(t, decodeNodes, "out")
	verifyGraph := makePT2DecodeGraph(t, verifyNodes, "out")
	manifestJSON := `{"source":{"repo":"org/spec-model"},"tensors":{}}`
	bindingJSON := `{"bound":{}}`

	specPlan := &planpb.PlanFile{
		ArtifactMd5: "deadbeef0123456789abcdef01234567",
		TreeCommit:  "abc1234",
		Goal:        planpb.PlanGoal_PLAN_GOAL_SPEED,
		Speculation: &planpb.SpeculationPlan{
			Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
			Depth:         3,
			VerifyProgram: kernelplan.ProgramNameVerify,
		},
		Programs: []*planpb.Program{{
			Name:  kernelplan.ProgramNameVerify,
			Graph: "verify.pt2",
			Segments: []*planpb.Segment{{
				Name:       "submod_0",
				Run:        planpb.SegmentRun_SEGMENT_RUN_CAPTURED,
				PackageKey: "verifypkgkey0123456789abcdef0123",
			}},
			Sites: []*planpb.PlanSite{{
				Id:   "verify_only_node",
				Body: "gpu_triton",
			}},
		}},
	}
	if err := kernelplan.EnsurePlanIdentity(specPlan); err != nil {
		t.Fatalf("EnsurePlanIdentity: %v", err)
	}

	key := "spec-instance"
	s.reconciler.SetDesired(InstanceDesired{
		Key:   key,
		Model: "org/spec-model",
		Request: &pb.LoadModelRequest{
			ManifestJson: manifestJSON,
			BindingJson:  bindingJSON,
			DecodeGraph:  decodeGraph,
			VerifyGraph:  verifyGraph,
			PlanFile:     specPlan,
		},
	})

	tree, err := s.InstanceModelTree(key)
	if err != nil {
		t.Fatalf("InstanceModelTree: %v", err)
	}
	if len(tree.GetUnmatchedPlanSites()) != 0 {
		t.Fatalf("UnmatchedPlanSites = %+v, want 0 (expected verify.pt2 graph to be used)", tree.GetUnmatchedPlanSites())
	}
	var foundVerifySite bool
	for _, seg := range tree.GetSegments() {
		for _, cs := range seg.GetCallSites() {
			if cs.GetNode() == "verify_only_node" {
				foundVerifySite = true
			}
			if cs.GetNode() == "decode_only_node" {
				t.Errorf("InstanceModelTree matched decode_only_node instead of verify.pt2")
			}
		}
	}
	if !foundVerifySite {
		t.Fatalf("InstanceModelTree missing verify_only_node from verify.pt2: %+v", tree)
	}
}

func TestEstimatesChartFormatting_SubOne(t *testing.T) {
	if got := formatChartTick(0.01); got != "0.01" {
		t.Errorf("formatChartTick(0.01) = %q, want 0.01", got)
	}
	if got := formatCompactFloat(0.04); got != "0.04" {
		t.Errorf("formatCompactFloat(0.04) = %q, want 0.04", got)
	}
	chart := buildEstimatesChart([]*pb.HardwareEstimate{
		{Machine: "fast-gpu", IsGpu: true, Fits: true, TokensPerSec: 25000, MsPerToken: 0.04},
		{Machine: "slow-cpu", IsGpu: false, Fits: true, TokensPerSec: 0.02, MsPerToken: 50000},
	})
	if chart == nil {
		t.Fatal("buildEstimatesChart returned nil")
	}
	if strings.Contains(chart.Bars[0].Label, "0.0 ms") || strings.Contains(chart.Bars[1].Label, "0.0 tok/s") {
		t.Errorf("sub-0.1 bar labels collapsed to zero: %+v", chart.Bars)
	}
	var sawSubTenthTick bool
	for _, tick := range chart.Ticks {
		if tick.Label == "0.01" {
			sawSubTenthTick = true
		}
		if tick.Label == "0.0" {
			t.Errorf("sub-1 tick collapsed to 0.0: %+v", chart.Ticks)
		}
	}
	if !sawSubTenthTick {
		t.Errorf("expected 0.01 tick in log chart, got %+v", chart.Ticks)
	}
}

func TestModelSlugAndCollisionDisambiguation(t *testing.T) {
	cases := []struct {
		model string
		want  string
	}{
		{"Qwen/Qwen3-30B-A3B-GPTQ-Int4", "qwen-qwen3-30b-a3b-gptq-int4"},
		{"google/gemma-4-E4B-it", "google-gemma-4-e4b-it"},
		{".hidden/model", "hidden-model"},
		{"_drafts/test", "drafts-test"},
	}
	for _, tc := range cases {
		if got := ModelSlug(tc.model); got != tc.want {
			t.Errorf("ModelSlug(%q) = %q, want %q", tc.model, got, tc.want)
		}
	}

	for _, unsafe := range []string{"", "...", "___", "../escape", strings.Repeat("a", maxSafeSegmentLen+20)} {
		slug := ModelSlug(unsafe)
		if slug == "" || slug[0] == '.' || slug[0] == '_' || slug[0] == '-' || len(slug) > maxSafeSegmentLen || strings.Contains(slug, "..") || strings.ContainsAny(slug, "/:\\") {
			t.Errorf("ModelSlug(%q) = %q is not static-site-safe", unsafe, slug)
		}
	}

	// Colliding normalized names get deterministic disambiguated slugs regardless of input order.
	slugsA := assignModelSlugs([]string{"org/foo-bar", "org/foo_bar", "org/unique"})
	slugsB := assignModelSlugs([]string{"org/unique", "org/foo_bar", "org/foo-bar"})
	if slugsA["org/foo-bar"] == slugsA["org/foo_bar"] {
		t.Fatalf("expected colliding model names to receive distinct slugs: %v", slugsA)
	}
	if slugsA["org/unique"] != "org-unique" {
		t.Errorf("non-colliding slug changed unexpectedly: %q", slugsA["org/unique"])
	}
	for k, v := range slugsA {
		if slugsB[k] != v {
			t.Errorf("slug assignment not deterministic across orders for %q: %q vs %q", k, v, slugsB[k])
		}
	}
}

func TestMeasuredVsPredictedOverlayAndLiveMetrics(t *testing.T) {
	detail := &pb.ModelDetail{
		Model: "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
		Slug:  "qwen-qwen3-30b-a3b-gptq-int4",
		ActiveHardware: []*pb.ModelHardwareSummary{
			{Machine: "g2-standard-8", Accelerator: "1x NVIDIA L4", Device: "cuda", ExecutorCount: 1},
		},
		Estimates: []*pb.HardwareEstimate{
			{
				Machine:        "g2-standard-8",
				Description:    "1x L4",
				Accelerator:    "1x NVIDIA L4",
				IsGpu:          true,
				GpuCount:       1,
				GpuMemoryBytes: 24e9,
				CpuThreads:     8,
				RamBytes:       32e9,
				Fits:           true,
				IsCurrent:      true,
				TokensPerSec:   98.5,
				MsPerToken:     10.15,
			},
			{
				Machine:      "c3d-standard-60",
				Description:  "60 vCPU",
				IsGpu:        false,
				CpuThreads:   60,
				RamBytes:     240e9,
				Fits:         true,
				TokensPerSec: 12.0,
				MsPerToken:   83.3,
			},
		},
		Benchmarks: []*pb.BenchmarkSummary{
			{
				Model:               "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
				MachineKind:         "gpu:nvidia l4",
				BandwidthGbs:        300,
				ActiveBytesPerToken: 2_500_000_000,
				FloorMsPerToken:     8.33,
				FloorTokPerSec:      120.0,
				TokensMatch:         true,
				Modes: []*pb.BenchmarkModeResult{
					{Name: "Baseline (--plain-torch)", TokPerSec: 18.0, MsPerToken: 55.56, Speedup: 1.0, PercentOfFloor: 15.0},
					{Name: "Optimized (--goal=speed)", TokPerSec: 76.8, MsPerToken: 13.02, Speedup: 4.27, PercentOfFloor: 64.0},
					{Name: "Speculative (--goal=speed + draft)", TokPerSec: 112.0, MsPerToken: 8.93, Speedup: 6.22, PercentOfFloor: 93.3, SpeculationDepth: 4, AcceptedDraftsAStep: 2.1, TokensAStreamAStep: 3.1},
				},
			},
		},
		Instances: []*pb.FleetInstance{
			{
				Key:                "inst-l4-live",
				Model:              "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
				Machine:            "g2-standard-8",
				Accelerator:        "1x NVIDIA L4",
				MachineKind:        "gpu:nvidia l4",
				Phase:              pb.InstancePhase_INSTANCE_PHASE_PASSED,
				MeasuredTokPerSec:  74.5,
				MeasuredMsPerToken: 13.42,
				RequestsServed:     5,
			},
		},
	}
	detail.Measured = buildMeasuredHardwarePoints(detail)
	if len(detail.Measured) != 3 {
		t.Fatalf("expected 3 measured hardware points (optimized, speculative, live), got %d: %+v", len(detail.Measured), detail.Measured)
	}
	for _, pt := range detail.Measured {
		if pt.GetMachine() != "g2-standard-8" {
			t.Errorf("measured point %q resolved machine = %q, want g2-standard-8", pt.GetLabel(), pt.GetMachine())
		}
		if pt.GetPercentOfPredicted() <= 0 {
			t.Errorf("measured point %q missing PercentOfPredicted: %+v", pt.GetLabel(), pt)
		}
	}

	chart := buildEstimatesChartWithLinks(detail.Estimates, detail.Measured, nil)
	if chart == nil || !chart.HasMeasured || !chart.HasSpeculative {
		t.Fatalf("expected measured & speculative overlay chart, got %+v", chart)
	}
	// Speculative throughput (112 tok/s) exceeds g2-standard-8 predicted (98.5 tok/s); bars must stay within plot width.
	maxPlotW := float64(chartPlotRight - chartPlotLeft)
	for _, bar := range chart.Bars {
		if bar.BarWidth > maxPlotW+0.01 {
			t.Errorf("bar %q width %.1f exceeds plot width %.1f", bar.Machine, bar.BarWidth, maxPlotW)
		}
	}

	htmlBytes, err := RenderModelDetailHTML(detail)
	if err != nil {
		t.Fatalf("RenderModelDetailHTML: %v", err)
	}
	html := string(htmlBytes)
	for _, want := range []string{"76.8", "112", "74.5"} {
		if !strings.Contains(html, want) {
			t.Errorf("model detail HTML missing measured throughput %q", want)
		}
	}

	// Verify a live instance whose PlanHash matches a benchmark mode is deduplicated.
	detailDup := proto.CloneOf(detail)
	detailDup.Benchmarks[0].Modes[1].PlanHash = "plan-opt-1111"
	detailDup.Instances[0].PlanHash = "plan-opt-1111"
	dedupPoints := buildMeasuredHardwarePoints(detailDup)
	if len(dedupPoints) != 2 {
		t.Fatalf("expected live instance with benchmarked PlanHash to be deduplicated (2 points), got %d: %+v", len(dedupPoints), dedupPoints)
	}
	for _, pt := range dedupPoints {
		if pt.GetSource() == "live" {
			t.Errorf("unexpected duplicate live point for benchmarked PlanHash: %+v", pt)
		}
	}

	// Verify live Server.recordInstanceMetrics flows into RouterStatus.
	s, _ := newTestMgmtServer(t)
	s.recordInstanceMetrics("inst-live-1", 10, 12.5)
	s.recordInstanceMetrics("inst-live-1", 10, 12.5)
	s.mu.Lock()
	s.keyModel["inst-live-1"] = modelRef{Model: "org/live-m"}
	s.modelEndpoint["inst-live-1"] = "10.0.0.5:35001"
	s.models["inst-live-1"] = modelState{standing: standingPassed}
	s.mu.Unlock()

	st := s.RouterStatus()
	if len(st.Models) != 1 || st.Models[0].GetBestMeasuredTokPerSec() < 79.9 || st.Models[0].GetBestMeasuredTokPerSec() > 80.1 {
		t.Fatalf("expected live BestMeasuredTokPerSec ~80.0 on FleetModel, got %+v", st.Models)
	}
	if len(st.Instances) != 1 || st.Instances[0].GetRequestsServed() != 2 || st.Instances[0].GetMeasuredMsPerToken() != 12.5 {
		t.Fatalf("expected live metrics on FleetInstance, got %+v", st.Instances)
	}
}

func TestInstanceMetricsResetAndSingleTokenGuard(t *testing.T) {
	s, _ := newTestMgmtServer(t)
	key := "inst-reload-key"
	s.mu.Lock()
	s.keyModel[key] = modelRef{Model: "org/m"}
	s.modelEndpoint[key] = "10.0.0.5:35001"
	s.models[key] = modelState{standing: standingPassed}
	s.mu.Unlock()

	// Single-token (first-token EOS) response counts as a request but must not distort decode latency.
	s.recordInstanceMetrics(key, 1, 0.05)
	s.recordInstanceMetrics(key, 0, 0.01)
	st := s.RouterStatus()
	if len(st.Instances) != 1 || st.Instances[0].GetRequestsServed() != 2 {
		t.Fatalf("expected RequestsServed=2 after single-token calls, got %+v", st.Instances)
	}
	if st.Instances[0].GetMeasuredMsPerToken() != 0 || st.Instances[0].GetMeasuredTokPerSec() != 0 {
		t.Fatalf("expected 0 decode latency for Generated<=1 responses, got ms=%v tok/s=%v", st.Instances[0].GetMeasuredMsPerToken(), st.Instances[0].GetMeasuredTokPerSec())
	}

	// Multi-token response populates decode metrics cleanly.
	s.recordInstanceMetrics(key, 20, 10.0)
	st = s.RouterStatus()
	if st.Instances[0].GetMeasuredMsPerToken() != 10.0 || st.Instances[0].GetMeasuredTokPerSec() != 100.0 {
		t.Fatalf("expected 10.0 ms / 100.0 tok/s, got ms=%v tok/s=%v", st.Instances[0].GetMeasuredMsPerToken(), st.Instances[0].GetMeasuredTokPerSec())
	}

	// Reloading desired state with a new plan/generation resets accumulated metrics.
	s.reconciler.SetDesired(InstanceDesired{Key: key, Model: "org/m", Request: &pb.LoadModelRequest{ManifestJson: `{"a":1}`}})
	s.recordInstanceMetrics(key, 20, 50.0)
	s.reconciler.SetDesired(InstanceDesired{Key: key, Model: "org/m", Request: &pb.LoadModelRequest{ManifestJson: `{"a":1}`, PlanFile: &planpb.PlanFile{PlanHash: "new-plan"}}})
	st = s.RouterStatus()
	if st.Instances[0].GetRequestsServed() != 0 || st.Instances[0].GetMeasuredTokPerSec() != 0 {
		t.Fatalf("expected SetDesired reload to reset instanceMetrics, got %+v", st.Instances[0])
	}

	// External executor reload and eviction also clear metrics.
	s.recordInstanceMetrics(key, 20, 10.0)
	s.placedExternally(key, "10.0.0.5:35001")
	s.mu.RLock()
	_, exists := s.instanceMetrics[key]
	s.mu.RUnlock()
	if exists {
		t.Errorf("expected placedExternally reload to clear instanceMetrics for %q", key)
	}

	s.recordInstanceMetrics(key, 20, 10.0)
	s.placedExternally("other-model-key", "10.0.0.5:35001")
	s.mu.RLock()
	_, exists = s.instanceMetrics[key]
	s.mu.RUnlock()
	if exists {
		t.Errorf("expected placedExternally eviction to clear instanceMetrics for evicted key %q", key)
	}
}

func TestLiveEstimatesModelHrefResolution(t *testing.T) {
	s, _ := newTestMgmtServer(t)
	plan, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	handler := s.ManagementHandler()

	// Seed two models whose normalized slugs collide ("org/foo-bar" and "org/foo_bar"),
	// plus an instance loaded with no model name at all.
	s.reconciler.SetDesired(InstanceDesired{
		Key:   "inst-hyphen",
		Model: "org/foo-bar",
		Request: &pb.LoadModelRequest{
			ManifestJson: manifestJSON,
			BindingJson:  bindingJSON,
			DecodeGraph:  decodeGraph,
			PlanFile:     plan,
		},
	})
	s.reconciler.SetDesired(InstanceDesired{
		Key:   "inst-underscore",
		Model: "org/foo_bar",
		Request: &pb.LoadModelRequest{
			ManifestJson: manifestJSON,
			BindingJson:  bindingJSON,
			DecodeGraph:  decodeGraph,
			PlanFile:     plan,
		},
	})
	s.reconciler.SetDesired(InstanceDesired{
		Key: "inst-nameless-key",
		Request: &pb.LoadModelRequest{
			ManifestJson: manifestJSON,
			BindingJson:  bindingJSON,
			DecodeGraph:  decodeGraph,
			PlanFile:     plan,
		},
	})

	wantSlug := s.liveModelSlug(t.Context(), "org/foo-bar")
	if wantSlug == "org-foo-bar" {
		t.Fatalf("expected collision-disambiguated slug, got bare %q", wantSlug)
	}

	// Estimates page for colliding model must link to its disambiguated slug and that link must return 200.
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/instances/inst-hyphen/estimates", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /instances/inst-hyphen/estimates status = %d", rec.Code)
	}
	wantHref := `href="/models/` + wantSlug + `"`
	if !strings.Contains(rec.Body.String(), wantHref) {
		t.Errorf("estimates HTML missing disambiguated %s", wantHref)
	}
	modelRec := httptest.NewRecorder()
	handler.ServeHTTP(modelRec, httptest.NewRequest(http.MethodGet, "/models/"+wantSlug, nil))
	if modelRec.Code != http.StatusOK {
		t.Errorf("GET /models/%s status = %d, want 200", wantSlug, modelRec.Code)
	}

	// Estimates page for an instance without a model name must omit the Model Details link.
	namelessRec := httptest.NewRecorder()
	handler.ServeHTTP(namelessRec, httptest.NewRequest(http.MethodGet, "/instances/inst-nameless-key/estimates", nil))
	if namelessRec.Code != http.StatusOK {
		t.Fatalf("GET /instances/inst-nameless-key/estimates status = %d", namelessRec.Code)
	}
	if strings.Contains(namelessRec.Body.String(), "Model Details") || strings.Contains(namelessRec.Body.String(), "/models/") {
		t.Errorf("nameless instance estimates page should not emit a Model Details link")
	}
}

func TestMatchCatalogMachineByKind(t *testing.T) {
	estimates := []*pb.HardwareEstimate{
		{Machine: "g2-standard-8", Accelerator: "1x NVIDIA L4", IsGpu: true, GpuCount: 1, Fits: false},
		{Machine: "g2-standard-24", Accelerator: "2x NVIDIA L4", IsGpu: true, GpuCount: 2, Fits: true, TokensPerSec: 60.0},
		{Machine: "g4-standard-48", Accelerator: "1x NVIDIA RTX PRO 6000", IsGpu: true, GpuCount: 1, Fits: true, TokensPerSec: 180.0},
	}

	// Empty GPU name after "gpu:" must not match any machine.
	if got := matchCatalogMachineByKind("gpu:", estimates); got != "" {
		t.Errorf("matchCatalogMachineByKind(\"gpu:\") = %q, want empty", got)
	}
	if got := matchCatalogMachineByKind("gpu:   ", estimates); got != "" {
		t.Errorf("matchCatalogMachineByKind(\"gpu:   \") = %q, want empty", got)
	}

	// Driver GPU name alias must resolve to the catalog accelerator.
	if got := matchCatalogMachineByKind("gpu:nvidia rtx pro 6000 blackwell server edition", estimates); got != "g4-standard-48" {
		t.Errorf("Blackwell driver name matched %q, want g4-standard-48", got)
	}

	// Fallback must prefer feasible multi-GPU row over infeasible 1-GPU row.
	if got := matchCatalogMachineByKind("gpu:nvidia l4", estimates); got != "g2-standard-24" {
		t.Errorf("matchCatalogMachineByKind(\"gpu:nvidia l4\") = %q, want feasible g2-standard-24", got)
	}

	// Ambiguous same-card active machines must leave a Machine-less benchmark unresolved
	// rather than silently attaching it to the smaller catalog machine.
	ambiguousEstimates := []*pb.HardwareEstimate{
		{Machine: "g2-standard-8", Accelerator: "1x NVIDIA L4", IsGpu: true, AcceleratorDevice: "cuda", GpuCount: 1, Fits: true, IsCurrent: true, TokensPerSec: 45.0},
		{Machine: "g2-standard-24", Accelerator: "2x NVIDIA L4", IsGpu: true, AcceleratorDevice: "cuda", GpuCount: 2, Fits: true, IsCurrent: true, TokensPerSec: 80.0},
		{Machine: "ct6e-standard-1t", Accelerator: "1x Cloud TPU v6e", IsGpu: true, AcceleratorDevice: "tpu", GpuCount: 1, Fits: true, IsCurrent: true, TokensPerSec: 150.0},
	}
	ambiguousInstances := []*pb.FleetInstance{
		{Key: "inst-l4-1x", Machine: "g2-standard-8", MachineKind: "gpu:nvidia l4", Phase: pb.InstancePhase_INSTANCE_PHASE_PASSED},
		{Key: "inst-l4-2x", Machine: "g2-standard-24", MachineKind: "gpu:nvidia l4", Phase: pb.InstancePhase_INSTANCE_PHASE_PASSED},
		{Key: "inst-tpu-1x", Machine: "ct6e-standard-1t", MachineKind: "tpu:cloud tpu v6e", Phase: pb.InstancePhase_INSTANCE_PHASE_PASSED},
	}
	if got := matchCatalogMachineByKind("gpu:nvidia l4", ambiguousEstimates); got != "" {
		t.Errorf("matchCatalogMachineByKind(ambiguous L4) = %q, want empty", got)
	}
	if got := resolveBenchmarkMachine(&pb.BenchmarkSummary{MachineKind: "gpu:nvidia l4"}, ambiguousEstimates, ambiguousInstances); got != "" {
		t.Errorf("resolveBenchmarkMachine(ambiguous L4) = %q, want empty", got)
	}
	// A distinct non-ambiguous card (TPU) and an explicit Machine must still resolve cleanly.
	if got := resolveBenchmarkMachine(&pb.BenchmarkSummary{MachineKind: "tpu:cloud tpu v6e"}, ambiguousEstimates, ambiguousInstances); got != "ct6e-standard-1t" {
		t.Errorf("resolveBenchmarkMachine(unambiguous TPU) = %q, want ct6e-standard-1t", got)
	}
	if got := resolveBenchmarkMachine(&pb.BenchmarkSummary{Machine: "g2-standard-24", MachineKind: "gpu:nvidia l4"}, ambiguousEstimates, ambiguousInstances); got != "g2-standard-24" {
		t.Errorf("resolveBenchmarkMachine(explicit L4 machine) = %q, want g2-standard-24", got)
	}
}

func TestShortMeasuredChartLabelAndModeSelection(t *testing.T) {
	modes := []*pb.BenchmarkModeResult{
		{Name: "Unoptimized baseline", TokPerSec: 20.0, MsPerToken: 50.0},
		{Name: "Optimized (--goal=speed)", TokPerSec: 80.0, MsPerToken: 12.5},
	}
	selected := selectOverlayBenchmarkModes(modes)
	if len(selected) != 1 || selected[0].GetName() != "Optimized (--goal=speed)" {
		t.Fatalf("selectOverlayBenchmarkModes should not treat Unoptimized as optimized: %+v", selected)
	}

	if got := shortMeasuredChartLabel(&pb.MeasuredHardwarePoint{Label: "Unoptimized baseline"}); got != "baseline" {
		t.Errorf("shortMeasuredChartLabel(Unoptimized baseline) = %q, want baseline", got)
	}
	if got := shortMeasuredChartLabel(&pb.MeasuredHardwarePoint{Label: "Optimized (--goal=speed)"}); got != "optimized" {
		t.Errorf("shortMeasuredChartLabel(Optimized) = %q, want optimized", got)
	}

	// Multi-byte UTF-8 characters around byte 18 must be truncated on rune boundaries.
	utf8Label := "Custom mode 12345·—×extra"
	got := shortMeasuredChartLabel(&pb.MeasuredHardwarePoint{Label: utf8Label})
	if !utf8.ValidString(got) {
		t.Errorf("shortMeasuredChartLabel produced invalid UTF-8: %q", got)
	}
	if utf8.RuneCountInString(got) != 18 {
		t.Errorf("shortMeasuredChartLabel rune count = %d, want 18 (%q)", utf8.RuneCountInString(got), got)
	}
}

func TestModelHardwarePlanLiveRoutes(t *testing.T) {
	s, _ := newTestMgmtServer(t)
	handler := s.ManagementHandler()

	plan, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	s.registeredModels["org/registered-only"] = modelRef{
		Model:    "org/registered-only",
		Commit:   "1111222233334444",
		Artifact: "vxpu-org-registered-only:11112222-test",
	}
	// Seed a fitting L4 model plus a 40GB dense model that does not fit on 1x L4 (24 GB VRAM)
	// so we can verify infeasible hardware rows link to the placement explanation page.
	bigManifest := `{"source":{"repo":"org/huge"},"tensors":{}}`
	bigBinding := `{"bound":{"model.layers.0.self_attn.weight":{"length":40000000000,"dtype":"BF16"}}}`
	seedMgmtFleet(t, s,
		mgmtInstanceSeed{
			key:      "inst-l4-key",
			model:    "org/model",
			commit:   "aaaa1111bbbb2222",
			artifact: "vxpu-org-model:aaaa1111-test",
			machine:  "g2-standard-8",
			request:  testMgmtLoadReq(manifestJSON, bindingJSON, decodeGraph),
			plan:     plan,
		},
		mgmtInstanceSeed{
			key:      "inst-huge-key",
			model:    "org/huge",
			artifact: "vxpu-org-huge:v1",
			request:  testMgmtLoadReq(bigManifest, bigBinding, decodeGraph),
			planHash: "hugeplanhash",
		},
	)

	// 1. /models/org-model HTML must link to /models/org-model/plans/{machine}.
	t.Run("model detail links to per-machine plans", func(t *testing.T) {
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/models/org-model", nil))
		if rec.Code != http.StatusOK {
			t.Fatalf("GET /models/org-model status = %d", rec.Code)
		}
		body := rec.Body.String()
		for _, want := range []string{
			`href="/models/org-model/plans/g2-standard-8"`,
			`href="/models/org-model/plans/a3-highgpu-8g"`,
			`href="/models/org-model/plans/c3d-standard-60"`,
		} {
			if !strings.Contains(body, want) {
				t.Errorf("/models/org-model HTML missing %q", want)
			}
		}
	})

	// 2. Observed L4 plan returns live executor's observed tree, source=OBSERVED, and instance link.
	t.Run("observed live executor machine plan HTML and JSON", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/models/org-model/plans/g2-standard-8", nil)
		req.Header.Set("Accept", "application/json")
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("GET JSON /models/org-model/plans/g2-standard-8 status = %d: %s", rec.Code, rec.Body.String())
		}
		var got pb.ModelHardwarePlan
		if err := protojson.Unmarshal(rec.Body.Bytes(), &got); err != nil {
			t.Fatalf("protojson.Unmarshal: %v", err)
		}
		if got.GetSource() != pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_OBSERVED {
			t.Errorf("Source = %v, want OBSERVED", got.GetSource())
		}
		if got.GetInstanceKey() != "inst-l4-key" {
			t.Errorf("InstanceKey = %q, want inst-l4-key", got.GetInstanceKey())
		}
		if !got.GetEstimate().GetFits() || !got.GetEstimate().GetIsCurrent() {
			t.Errorf("expected fitting current estimate on g2-standard-8, got %+v", got.GetEstimate())
		}
		if len(got.GetPlacementReasons()) == 0 || len(got.GetTimingParts()) == 0 {
			t.Errorf("expected placement reasons and timing parts, got reasons=%d parts=%d", len(got.GetPlacementReasons()), len(got.GetTimingParts()))
		}
		if got.GetTree() == nil || len(got.GetTree().GetSegments()) == 0 {
			t.Fatalf("expected observed ModelTree on g2-standard-8")
		}
		if gotBody := got.GetTree().GetSegments()[0].GetCallSites()[0].GetBody(); gotBody != "triton_fp8" {
			t.Errorf("observed L4 call site body = %q, want triton_fp8", gotBody)
		}

		// HTML view (including trailing slash route) must render machine switcher links and instance link.
		htmlRec := httptest.NewRecorder()
		handler.ServeHTTP(htmlRec, httptest.NewRequest(http.MethodGet, "/models/org-model/plans/g2-standard-8/", nil))
		if htmlRec.Code != http.StatusOK {
			t.Fatalf("GET HTML /models/org-model/plans/g2-standard-8/ status = %d", htmlRec.Code)
		}
		htmlBody := htmlRec.Body.String()
		for _, want := range []string{
			`href="/models/org-model/plans/a3-highgpu-8g"`,
			`href="/models/org-model/plans/c3d-standard-60"`,
			`href="/instances/inst-l4-key/plan"`,
			"triton_fp8",
		} {
			if !strings.Contains(htmlBody, want) {
				t.Errorf("observed plan HTML missing %q", want)
			}
		}
	})

	// 3. Modeled GPU (H100) vs Modeled CPU (c3d-standard-60) reflect hardware-specific planner decisions.
	t.Run("modeled GPU and CPU plans choose distinct kernels and segment run modes", func(t *testing.T) {
		getPlan := func(machine string) *pb.ModelHardwarePlan {
			t.Helper()
			req := httptest.NewRequest(http.MethodGet, "/models/org-model/plans/"+machine, nil)
			req.Header.Set("Accept", "application/json")
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Fatalf("GET /models/org-model/plans/%s status = %d: %s", machine, rec.Code, rec.Body.String())
			}
			var p pb.ModelHardwarePlan
			if err := protojson.Unmarshal(rec.Body.Bytes(), &p); err != nil {
				t.Fatalf("protojson.Unmarshal(%s): %v", machine, err)
			}
			return &p
		}

		h100 := getPlan("a3-highgpu-8g")
		if h100.GetSource() != pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MODELED {
			t.Errorf("H100 Source = %v, want MODELED", h100.GetSource())
		}
		if h100.GetInstanceKey() != "" {
			t.Errorf("H100 InstanceKey = %q, want empty", h100.GetInstanceKey())
		}
		if h100.GetTree() == nil || len(h100.GetTree().GetSegments()) == 0 {
			t.Fatalf("expected modeled tree on a3-highgpu-8g")
		}
		h100Seg := h100.GetTree().GetSegments()[0]
		if h100Seg.GetRun() != planpb.SegmentRun_SEGMENT_RUN_CAPTURED {
			t.Errorf("H100 segment run = %v, want SEGMENT_RUN_CAPTURED", h100Seg.GetRun())
		}
		h100Body := h100Seg.GetCallSites()[0].GetBody()
		if h100Body != "gpu-bf16-copy" {
			t.Errorf("H100 fp8_linear body = %q, want gpu-bf16-copy", h100Body)
		}

		cpu := getPlan("c3d-standard-60")
		if cpu.GetSource() != pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MODELED {
			t.Errorf("CPU Source = %v, want MODELED", cpu.GetSource())
		}
		if cpu.GetEstimate().GetIsGpu() {
			t.Errorf("expected IsGpu=false on c3d-standard-60")
		}
		if cpu.GetTree() == nil || len(cpu.GetTree().GetSegments()) == 0 {
			t.Fatalf("expected modeled tree on c3d-standard-60")
		}
		cpuSeg := cpu.GetTree().GetSegments()[0]
		if cpuSeg.GetRun() != planpb.SegmentRun_SEGMENT_RUN_PACKAGE {
			t.Errorf("CPU segment run = %v, want SEGMENT_RUN_PACKAGE", cpuSeg.GetRun())
		}
		cpuBody := cpuSeg.GetCallSites()[0].GetBody()
		if cpuBody != "reference" {
			t.Errorf("CPU fp8_linear body = %q, want reference", cpuBody)
		}
		if cpuBody == h100Body {
			t.Errorf("expected CPU kernel body (%q) to differ from GPU kernel body (%q)", cpuBody, h100Body)
		}

		// Verify HTML on c3d-standard-60 renders cleanly with the modeled CPU kernel.
		cpuRec := httptest.NewRecorder()
		handler.ServeHTTP(cpuRec, httptest.NewRequest(http.MethodGet, "/models/org-model/plans/c3d-standard-60", nil))
		if cpuRec.Code != http.StatusOK {
			t.Fatalf("GET HTML /models/org-model/plans/c3d-standard-60 status = %d", cpuRec.Code)
		}
		if !strings.Contains(cpuRec.Body.String(), "reference") {
			t.Errorf("CPU plan HTML missing %q", "reference")
		}
	})

	// 4. Infeasible machine links from /models/org-huge and renders infeasibility & placement explanation.
	t.Run("infeasible machine links to placement and infeasibility explanation", func(t *testing.T) {
		modelRec := httptest.NewRecorder()
		handler.ServeHTTP(modelRec, httptest.NewRequest(http.MethodGet, "/models/org-huge", nil))
		if modelRec.Code != http.StatusOK {
			t.Fatalf("GET /models/org-huge status = %d", modelRec.Code)
		}
		if !strings.Contains(modelRec.Body.String(), `href="/models/org-huge/plans/g2-standard-8"`) {
			t.Errorf("/models/org-huge missing link to infeasible g2-standard-8 plan")
		}

		req := httptest.NewRequest(http.MethodGet, "/models/org-huge/plans/g2-standard-8", nil)
		req.Header.Set("Accept", "application/json")
		jsonRec := httptest.NewRecorder()
		handler.ServeHTTP(jsonRec, req)
		if jsonRec.Code != http.StatusOK {
			t.Fatalf("GET JSON infeasible plan status = %d: %s", jsonRec.Code, jsonRec.Body.String())
		}
		var got pb.ModelHardwarePlan
		if err := protojson.Unmarshal(jsonRec.Body.Bytes(), &got); err != nil {
			t.Fatalf("protojson.Unmarshal: %v", err)
		}
		if got.GetEstimate().GetFits() {
			t.Errorf("expected g2-standard-8 to be infeasible for 40GB dense model")
		}
		if got.GetEstimate().GetInfeasibleReason() == "" {
			t.Errorf("expected non-empty InfeasibleReason on g2-standard-8")
		}
		if got.GetTree() != nil {
			t.Errorf("expected nil Tree for infeasible machine, got %+v", got.GetTree())
		}

		htmlRec := httptest.NewRecorder()
		handler.ServeHTTP(htmlRec, httptest.NewRequest(http.MethodGet, "/models/org-huge/plans/g2-standard-8", nil))
		if htmlRec.Code != http.StatusOK {
			t.Fatalf("GET HTML infeasible plan status = %d", htmlRec.Code)
		}
		if !strings.Contains(htmlRec.Body.String(), got.GetEstimate().GetInfeasibleReason()) {
			t.Errorf("infeasible plan HTML missing %q", got.GetEstimate().GetInfeasibleReason())
		}
	})

	// 5. Error status codes: unknown model, unknown machine, deeper subpath, registered-only model without metadata, POST method.
	t.Run("error responses for invalid model, machine, subpath, and HTTP method", func(t *testing.T) {
		for _, tc := range []struct {
			method string
			path   string
			want   int
		}{
			{http.MethodGet, "/models/does-not-exist/plans/g2-standard-8", http.StatusNotFound},
			{http.MethodGet, "/models/org-model/plans/not-a-machine", http.StatusNotFound},
			{http.MethodGet, "/models/org-model/plans/g2-standard-8/foo/bar", http.StatusNotFound},
			{http.MethodGet, "/models/org-registered-only/plans/g2-standard-8", http.StatusNotFound},
			{http.MethodPost, "/models/org-model/plans/g2-standard-8", http.StatusMethodNotAllowed},
		} {
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, httptest.NewRequest(tc.method, tc.path, nil))
			if rec.Code != tc.want {
				t.Errorf("%s %s status = %d, want %d", tc.method, tc.path, rec.Code, tc.want)
			}
		}
	})

	// 6. Refused instance with HasPlan=true must not be selected as an observed active executor,
	// and must not beat a healthy PASSED executor without a plan on the same machine.
	t.Run("refused instance with plan is ignored and does not beat passed executor", func(t *testing.T) {
		refusedPlan := proto.CloneOf(plan)
		refusedPlan.PlanHash = "refused-plan-hash"
		seedMgmtInstance(t, s, mgmtInstanceSeed{
			key:       "inst-a100-refused",
			model:     "org/model",
			endpoint:  "10.0.0.2:8080",
			machine:   "a2-highgpu-1g",
			phase:     InstancePhaseRefused,
			request:   testMgmtLoadReq(manifestJSON, bindingJSON, decodeGraph),
			plan:      refusedPlan,
			lastError: stderrors.New("golden token mismatch"),
		})

		req := httptest.NewRequest(http.MethodGet, "/models/org-model/plans/a2-highgpu-1g", nil)
		req.Header.Set("Accept", "application/json")
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("GET /models/org-model/plans/a2-highgpu-1g status = %d", rec.Code)
		}
		var got pb.ModelHardwarePlan
		if err := protojson.Unmarshal(rec.Body.Bytes(), &got); err != nil {
			t.Fatalf("protojson.Unmarshal: %v", err)
		}
		if got.GetSource() != pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MODELED {
			t.Errorf("refused-only machine Source = %v, want MODELED", got.GetSource())
		}
		if got.GetInstanceKey() != "" {
			t.Errorf("refused-only machine InstanceKey = %q, want empty", got.GetInstanceKey())
		}
		if got.GetEstimate().GetIsCurrent() {
			t.Errorf("refused-only machine IsCurrent = true, want false")
		}

		// Adding a healthy PASSED instance without a plan on the same machine must pick it over the refused instance.
		seedMgmtInstance(t, s, mgmtInstanceSeed{
			key:      "inst-a100-passed",
			model:    "org/model",
			endpoint: "10.0.0.2:8080",
			request:  testMgmtLoadReq(manifestJSON, bindingJSON, nil),
		})

		req2 := httptest.NewRequest(http.MethodGet, "/models/org-model/plans/a2-highgpu-1g", nil)
		req2.Header.Set("Accept", "application/json")
		rec2 := httptest.NewRecorder()
		handler.ServeHTTP(rec2, req2)
		if rec2.Code != http.StatusOK {
			t.Fatalf("GET /models/org-model/plans/a2-highgpu-1g status = %d", rec2.Code)
		}
		var got2 pb.ModelHardwarePlan
		if err := protojson.Unmarshal(rec2.Body.Bytes(), &got2); err != nil {
			t.Fatalf("protojson.Unmarshal: %v", err)
		}
		if got2.GetInstanceKey() != "inst-a100-passed" {
			t.Errorf("InstanceKey = %q, want inst-a100-passed", got2.GetInstanceKey())
		}
		if got2.GetSource() != pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_OBSERVED {
			t.Errorf("Source = %v, want OBSERVED", got2.GetSource())
		}
	})

	// 7. Observed plan with default PLAN_GOAL_PASS_THROUGH (enum value 0) still displays its goal in HTML.
	t.Run("pass-through goal renders in model_plan.html subtitle", func(t *testing.T) {
		ptPlan := proto.CloneOf(plan)
		ptPlan.Goal = planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH
		ptPlan.PlanHash = "passthrough-hash"
		seedMgmtInstance(t, s, mgmtInstanceSeed{
			key:      "inst-g4-pt",
			model:    "org/model",
			endpoint: "10.0.0.3:8080",
			machine:  "g4-standard-48",
			request:  testMgmtLoadReq(manifestJSON, bindingJSON, decodeGraph),
			plan:     ptPlan,
		})

		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/models/org-model/plans/g4-standard-48", nil))
		if rec.Code != http.StatusOK {
			t.Fatalf("GET /models/org-model/plans/g4-standard-48 status = %d", rec.Code)
		}
		if !strings.Contains(rec.Body.String(), "pass-through") {
			t.Errorf("pass-through plan HTML missing %q", "pass-through")
		}
	})
}

func TestMgmtUIMultiAcceleratorModel(t *testing.T) {
	s, _ := newTestMgmtServer(t)
	handler := s.ManagementHandler()
	_, decodeGraph, manifestJSON, bindingJSON := testMgmtPlan(t)
	loadReq := testMgmtLoadReq(manifestJSON, bindingJSON, decodeGraph)

	const modelName = "org/multi-accel"
	execSpecs := []struct {
		key      string
		endpoint string
		machine  string
		planHash string
		msPerTok float64
	}{
		{key: "inst-l4-aaaa1111", endpoint: "10.0.1.1:35001", machine: "g2-standard-8", planHash: "plan-l4-a", msPerTok: 20.0},
		{key: "inst-l4-bbbb2222", endpoint: "10.0.1.2:35001", machine: "g2-standard-8", planHash: "plan-l4-b", msPerTok: 18.0},
		{key: "inst-h100-cccc3333", endpoint: "10.0.1.3:35001", machine: "a3-highgpu-8g", planHash: "plan-h100", msPerTok: 5.0},
		{key: "inst-tpu-dddd4444", endpoint: "10.0.1.4:35001", machine: "ct6e-standard-1t", planHash: "plan-tpu", msPerTok: 7.0},
	}
	for _, spec := range execSpecs {
		seedMgmtInstance(t, s, mgmtInstanceSeed{
			key:      spec.key,
			model:    modelName,
			commit:   "1234567890abcdef",
			artifact: "vxpu-org-multi-accel:12345678-test",
			endpoint: spec.endpoint,
			machine:  spec.machine,
			request:  loadReq,
			planHash: spec.planHash,
		})
		s.recordInstanceMetrics(spec.key, 20, spec.msPerTok)
	}

	// 1. RouterStatus JSON preserves per-hardware ActiveHardware on FleetModel.
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	req.Header.Set("Accept", "application/json")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET / JSON status = %d", rec.Code)
	}
	var st pb.RouterStatus
	if err := protojson.Unmarshal(rec.Body.Bytes(), &st); err != nil {
		t.Fatalf("protojson.Unmarshal RouterStatus: %v", err)
	}
	if len(st.GetModels()) != 1 {
		t.Fatalf("len(Models) = %d, want 1", len(st.GetModels()))
	}
	fm := st.GetModels()[0]
	if fm.GetActiveExecutorCount() != 4 {
		t.Errorf("ActiveExecutorCount = %d, want 4", fm.GetActiveExecutorCount())
	}
	hwByMachine := make(map[string]*pb.ModelHardwareSummary, len(fm.GetActiveHardware()))
	for _, hw := range fm.GetActiveHardware() {
		hwByMachine[hw.GetMachine()] = hw
	}
	if len(hwByMachine) != 3 {
		t.Fatalf("len(FleetModel.ActiveHardware) = %d, want 3 (g2-standard-8, a3-highgpu-8g, ct6e-standard-1t)", len(hwByMachine))
	}
	if hw := hwByMachine["g2-standard-8"]; hw == nil || hw.GetExecutorCount() != 2 || hw.GetDevice() != "cuda" || hw.GetBestMeasuredTokPerSec() < 55.0 {
		t.Errorf("g2-standard-8 summary = %+v, want count=2 device=cuda bestTok>=55", hw)
	}
	if hw := hwByMachine["a3-highgpu-8g"]; hw == nil || hw.GetExecutorCount() != 1 || hw.GetDevice() != "cuda" || hw.GetBestMeasuredTokPerSec() < 199.0 {
		t.Errorf("a3-highgpu-8g summary = %+v, want count=1 device=cuda bestTok>=199", hw)
	}
	if hw := hwByMachine["ct6e-standard-1t"]; hw == nil || hw.GetExecutorCount() != 1 || hw.GetDevice() != "tpu" || hw.GetBestMeasuredTokPerSec() < 142.0 {
		t.Errorf("ct6e-standard-1t summary = %+v, want count=1 device=tpu bestTok>=142", hw)
	}

	// 2. /models/{slug} JSON marks all three active machines IsCurrent and attaches per-machine measured overlays.
	req = httptest.NewRequest(http.MethodGet, "/models/org-multi-accel", nil)
	req.Header.Set("Accept", "application/json")
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /models/org-multi-accel JSON status = %d", rec.Code)
	}
	var detail pb.ModelDetail
	if err := protojson.Unmarshal(rec.Body.Bytes(), &detail); err != nil {
		t.Fatalf("protojson.Unmarshal ModelDetail: %v", err)
	}
	if len(detail.GetActiveHardware()) != 3 {
		t.Fatalf("len(ModelDetail.ActiveHardware) = %d, want 3", len(detail.GetActiveHardware()))
	}
	estByMachine := make(map[string]*pb.HardwareEstimate, len(detail.GetEstimates()))
	for _, e := range detail.GetEstimates() {
		estByMachine[e.GetMachine()] = e
	}
	for _, wantCurrent := range []struct {
		machine string
		device  string
	}{
		{"g2-standard-8", "cuda"},
		{"a3-highgpu-8g", "cuda"},
		{"ct6e-standard-1t", "tpu"},
	} {
		e := estByMachine[wantCurrent.machine]
		if e == nil {
			t.Fatalf("missing estimate for %s", wantCurrent.machine)
		}
		if !e.GetIsCurrent() {
			t.Errorf("%s IsCurrent = false, want true", wantCurrent.machine)
		}
		if e.GetAcceleratorDevice() != wantCurrent.device {
			t.Errorf("%s AcceleratorDevice = %q, want %q", wantCurrent.machine, e.GetAcceleratorDevice(), wantCurrent.device)
		}
	}
	measuredByMachine := make(map[string]int)
	for _, pt := range detail.GetMeasured() {
		measuredByMachine[pt.GetMachine()]++
	}
	if measuredByMachine["g2-standard-8"] != 2 || measuredByMachine["a3-highgpu-8g"] != 1 || measuredByMachine["ct6e-standard-1t"] != 1 {
		t.Errorf("measured counts by machine = %v, want g2-standard-8:2 a3-highgpu-8g:1 ct6e-standard-1t:1", measuredByMachine)
	}

	// 3. /models/{slug} HTML smoke check renders all three active hardware profiles.
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/models/org-multi-accel", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /models/org-multi-accel HTML status = %d", rec.Code)
	}
	html := rec.Body.String()
	for _, want := range []string{"g2-standard-8", "a3-highgpu-8g", "ct6e-standard-1t"} {
		if !strings.Contains(html, want) {
			t.Errorf("/models/org-multi-accel HTML missing %q", want)
		}
	}

	// 4. Per-hardware plan page for the active TPU machine returns 200.
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/models/org-multi-accel/plans/ct6e-standard-1t", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /models/org-multi-accel/plans/ct6e-standard-1t HTML status = %d", rec.Code)
	}
}

func TestBuildModeledHardwareTree_MatchesExecutorCPUPlanHash(t *testing.T) {
	ctx := t.Context()
	m, err := machines.Lookup("c3d-standard-16")
	if err != nil {
		t.Fatalf("machines.Lookup(c3d-standard-16): %v", err)
	}
	mk, err := kernelplan.MachineKind(m)
	if err != nil {
		t.Fatalf("kernelplan.MachineKind: %v", err)
	}
	// 50 GB weights + 12 GiB full-context KV exceeds 85% of c3d-standard-16's 64 GiB RAM,
	// so host RAM caps num_pages below max_blocks=8192.
	refData := InstancePlanData{
		ManifestJSON: `{"tensors":{"w":{"dtype":"BF16","shape":[1024,1024],"length":50000000000}}}`,
		BindingJSON:  `{"bound":{"w":{"dtype":"BF16","shape":[1024,1024]}},"max_position_embeddings":131072,"paged_kv":{"page_size":16,"num_layers":48,"num_kv_heads":4,"head_dim":128,"dtype":"bfloat16","max_blocks":8192}}`,
	}

	_, gotHash, err := buildModeledHardwareTree(ctx, "test-model", refData, m, mk, "abc1234")
	if err != nil {
		t.Fatalf("buildModeledHardwareTree: %v", err)
	}
	execPlan, err := kernelplan.PlanArtifact(ctx, kernelplan.EmitOptions{
		ManifestBytes: []byte(refData.ManifestJSON),
		BindingBytes:  []byte(refData.BindingJSON),
		TreeCommit:    "abc1234",
		MachineKind:   mk,
		Goal:          planpb.PlanGoal_PLAN_GOAL_SPEED,
		RAMBytes:      m.RAMBytes,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(executor): %v", err)
	}
	uncappedPlan, err := kernelplan.PlanArtifact(ctx, kernelplan.EmitOptions{
		ManifestBytes: []byte(refData.ManifestJSON),
		BindingBytes:  []byte(refData.BindingJSON),
		TreeCommit:    "abc1234",
		MachineKind:   mk,
		Goal:          planpb.PlanGoal_PLAN_GOAL_SPEED,
	})
	if err != nil {
		t.Fatalf("PlanArtifact(uncapped): %v", err)
	}
	if execPlan.GetPlanHash() == uncappedPlan.GetPlanHash() {
		t.Fatalf("test setup error: expected RAM cap to reduce num_pages below uncapped %d", uncappedPlan.GetKvPagePool().GetNumPages())
	}
	if gotHash != execPlan.GetPlanHash() {
		t.Fatalf("buildModeledHardwareTree planHash = %q, want executor planHash %q (uncapped=%q)", gotHash, execPlan.GetPlanHash(), uncappedPlan.GetPlanHash())
	}
}

func TestMgmtIndexWorkerStatusAndGracefulDegradation(t *testing.T) {
	deviceBudget := int64(256 * 1024 * 1024)

	healthyWorker := newFakeTensorWorker()
	healthyWorker.statusResp = &pb.GetWorkerStatusResponse{
		Device:              "cuda:0",
		ActiveSessions:      2,
		SharedDeviceWeights: 4,
		Tiers: []*pb.MemoryTierInfo{
			{
				Tier:        pb.MemoryTier_MEMORY_TIER_DEVICE,
				UsedBytes:   128 * 1024 * 1024,
				BudgetBytes: &deviceBudget,
				HandleCount: 6,
			},
			{
				Tier:        pb.MemoryTier_MEMORY_TIER_DROPPED,
				UsedBytes:   0,
				HandleCount: 2,
				Evictions:   3,
				Faults:      1,
			},
		},
	}
	healthyAddr := startFakeWorkerServer(t, healthyWorker)

	slowBlock := make(chan struct{})
	t.Cleanup(func() { close(slowBlock) })
	slowWorker := newFakeTensorWorker()
	slowWorker.statusBlock = slowBlock
	slowAddr := startFakeWorkerServer(t, slowWorker)

	s, _ := newTestMgmtServer(t)
	s.workerStatusTimeout = 150 * time.Millisecond
	s.workerEndpoints = map[string]workerEndpoint{
		"10.0.0.1": {endpoint: healthyAddr, podName: "vxpu-worker-a"},
		"10.0.0.2": {endpoint: slowAddr, podName: "vxpu-worker-b"},
	}
	now := time.Now()
	s.workerSessions.Put("sess-1", newWorkerSession(healthyAddr, "10.0.0.1", "vxpu-worker-a", "cuda:0", time.Hour, now, now))
	s.workerSessions.Put("sess-2", newWorkerSession(slowAddr, "10.0.0.2", "vxpu-worker-b", "cuda:0", time.Hour, now, now))

	h := s.ManagementHandler()

	// Verify Accept: application/json returns live occupancy for the healthy
	// worker and degrades gracefully within the bounded timeout for the slow worker.
	start := time.Now()
	reqJSON := httptest.NewRequest(http.MethodGet, "/", nil)
	reqJSON.Header.Set("Accept", "application/json")
	recJSON := httptest.NewRecorder()
	h.ServeHTTP(recJSON, reqJSON)
	elapsed := time.Since(start)

	if recJSON.Code != http.StatusOK {
		t.Fatalf("GET / JSON status = %d, want 200: %s", recJSON.Code, recJSON.Body.String())
	}
	if elapsed > 2*time.Second {
		t.Fatalf("GET / JSON took %v, expected bounded timeout near 150ms", elapsed)
	}

	var st pb.RouterStatus
	if err := protojson.Unmarshal(recJSON.Body.Bytes(), &st); err != nil {
		t.Fatalf("protojson.Unmarshal RouterStatus: %v\n%s", err, recJSON.Body.String())
	}
	if len(st.GetWorkers()) != 2 {
		t.Fatalf("len(RouterStatus.Workers) = %d, want 2: %+v", len(st.GetWorkers()), st.GetWorkers())
	}

	wHealthy := st.GetWorkers()[0]
	if wHealthy.GetPodName() != "vxpu-worker-a" || wHealthy.GetEndpoint() != healthyAddr || wHealthy.GetLastError() != "" {
		t.Fatalf("unexpected healthy worker identity/error: %+v", wHealthy)
	}
	if wHealthy.GetDevice() != "cuda:0" || wHealthy.GetActiveSessions() != 2 || wHealthy.GetSharedDeviceWeights() != 4 {
		t.Fatalf("healthy worker summary = (device=%q, sessions=%d, shared=%d), want (cuda:0, 2, 4)",
			wHealthy.GetDevice(), wHealthy.GetActiveSessions(), wHealthy.GetSharedDeviceWeights())
	}
	if len(wHealthy.GetTiers()) != 2 || wHealthy.GetTiers()[0].GetUsedBytes() != 128*1024*1024 || wHealthy.GetTiers()[0].GetBudgetBytes() != deviceBudget || wHealthy.GetTiers()[1].BudgetBytes != nil {
		t.Fatalf("unexpected healthy worker tiers: %+v", wHealthy.GetTiers())
	}

	wSlow := st.GetWorkers()[1]
	if wSlow.GetPodName() != "vxpu-worker-b" || wSlow.GetEndpoint() != slowAddr || wSlow.GetLastError() == "" || wSlow.GetActiveSessions() != 1 {
		t.Fatalf("unexpected slow worker fallback: %+v", wSlow)
	}

	// Verify HTML renders the dynamic worker identities, formatted occupancy, and timeout error.
	reqHTML := httptest.NewRequest(http.MethodGet, "/", nil)
	recHTML := httptest.NewRecorder()
	h.ServeHTTP(recHTML, reqHTML)
	if recHTML.Code != http.StatusOK {
		t.Fatalf("GET / HTML status = %d, want 200", recHTML.Code)
	}
	body := recHTML.Body.String()
	for _, want := range []string{"vxpu-worker-a", "vxpu-worker-b", "128.0 MiB / 256.0 MiB", "DeadlineExceeded"} {
		if !strings.Contains(body, want) {
			t.Errorf("GET / HTML missing %q", want)
		}
	}
}

func TestMgmtIndexFunctionHealthAndBadPlanLink(t *testing.T) {
	worker := newFakeTensorWorker()
	worker.statsResp["sess-health"] = &pb.GetSessionStatsResponse{
		SessionId: "sess-health", Device: "cuda:0", LiveFunctions: 2,
		Functions: []*pb.FunctionStatsInfo{
			{Handle: 1, Name: "fast_decode", CallCount: 12, WarmCallCount: 10, WarmMeanMs: 6.25, CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED, CompileBackend: "inductor"},
			{Handle: 2, Name: "slow_decode", CallCount: 12, WarmCallCount: 10, WarmMeanMs: 25.0, CompileStatus: pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED, CompileBackend: "inductor"},
		},
	}
	workerAddr := startFakeWorkerServer(t, worker)

	s, _ := newTestMgmtServer(t)
	now := time.Now()
	s.workerSessions.Put("sess-health", newWorkerSession(workerAddr, "10.0.0.1", "vxpu-worker-0", "cuda:0", time.Hour, now, now))
	for _, entry := range []struct {
		handle uint64
		name   string
	}{{1, "fast_decode"}, {2, "slow_decode"}} {
		s.functionPlans.Put(functionPlanKey{sessionID: "sess-health", handle: entry.handle}, DefinedFunctionPlan{
			Name: entry.name, Accelerator: "NVIDIA L4",
			Roofline: FunctionRoofline{PredictedMinMs: 5.0, HBMBytes: 1_500_000_000, Bottleneck: RooflineBottleneckMemory},
		})
	}

	rec := httptest.NewRecorder()
	s.ManagementHandler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET / HTML status = %d, want 200", rec.Code)
	}
	body := rec.Body.String()
	for _, want := range []string{
		"Function Health", "fast_decode", "slow_decode", "cuda:0", "compiled",
		"5.00 ms", "6.25 ms", "80.0%", "25.00 ms", "20.0%", "healthy",
		"https://github.com/gke-labs/generation-ai/issues/new?labels=BADPLAN", "Report BADPLAN: slow_decode",
	} {
		if !strings.Contains(body, want) {
			t.Errorf("GET / HTML missing %q", want)
		}
	}
	if strings.Contains(body, "Report BADPLAN: fast_decode") {
		t.Errorf("GET / HTML unexpectedly rendered Report BADPLAN link for healthy function fast_decode")
	}
}

func TestProbeDeviceMPSAndSXM4(t *testing.T) {
	for _, tc := range []struct {
		gpu  string
		want string
	}{
		{"NVIDIA A100-SXM4-40GB", "cuda"},
		{"NVIDIA A100-SXM4-80GB", "cuda"},
		{"NVIDIA Tesla M40", "cuda"},
		{"Apple M4 Pro GPU", "mps"},
		{"Apple M4 Max", "mps"},
		{"Apple MPS", "mps"},
		{"Cloud TPU v5e", "tpu"},
	} {
		if got := probeDevice(&pb.Probe{Gpu: tc.gpu, GpuCount: 1}); got != tc.want {
			t.Errorf("probeDevice(%q) = %q, want %q", tc.gpu, got, tc.want)
		}
	}
}
