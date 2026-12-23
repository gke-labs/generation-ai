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

package main

import (
	"bytes"
	"context"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/kubernetes/fake"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func TestParseServerTarget_Valid(t *testing.T) {
	tests := []struct {
		name string
		raw  string
		want serverTarget
	}{
		{
			name: "k8s_default",
			raw:  "k8s://",
			want: serverTarget{
				Kind:         serverTargetK8s,
				ResourceKind: k8sResourceAuto,
				Name:         "vxpu-router",
				Port:         50051,
			},
		},
		{
			name: "k8s_default_with_context",
			raw:  "k8s://?context=gke_proj_us-central1_cluster",
			want: serverTarget{
				Kind:         serverTargetK8s,
				Context:      "gke_proj_us-central1_cluster",
				ResourceKind: k8sResourceAuto,
				Name:         "vxpu-router",
				Port:         50051,
			},
		},
		{
			name: "k8s_name_only",
			raw:  "k8s://my-router",
			want: serverTarget{
				Kind:         serverTargetK8s,
				ResourceKind: k8sResourceAuto,
				Name:         "my-router",
				Port:         50051,
			},
		},
		{
			name: "k8s_name_and_port",
			raw:  "k8s://my-router:50052",
			want: serverTarget{
				Kind:         serverTargetK8s,
				ResourceKind: k8sResourceAuto,
				Name:         "my-router",
				Port:         50052,
			},
		},
		{
			name: "k8s_namespace_and_name",
			raw:  "k8s://ml-prod/my-router",
			want: serverTarget{
				Kind:         serverTargetK8s,
				Namespace:    "ml-prod",
				ResourceKind: k8sResourceAuto,
				Name:         "my-router",
				Port:         50051,
			},
		},
		{
			name: "k8s_namespace_name_port_context",
			raw:  "k8s://ml-prod/my-router:50052?context=prod-ctx",
			want: serverTarget{
				Kind:         serverTargetK8s,
				Context:      "prod-ctx",
				Namespace:    "ml-prod",
				ResourceKind: k8sResourceAuto,
				Name:         "my-router",
				Port:         50052,
			},
		},
		{
			name: "k8s_svc_kind",
			raw:  "k8s://svc/my-router:50053",
			want: serverTarget{
				Kind:         serverTargetK8s,
				ResourceKind: k8sResourceService,
				Name:         "my-router",
				Port:         50053,
			},
		},
		{
			name: "k8s_service_kind_alias",
			raw:  "k8s://service/my-router",
			want: serverTarget{
				Kind:         serverTargetK8s,
				ResourceKind: k8sResourceService,
				Name:         "my-router",
				Port:         50051,
			},
		},
		{
			name: "k8s_pod_kind",
			raw:  "k8s://pod/my-router",
			want: serverTarget{
				Kind:         serverTargetK8s,
				ResourceKind: k8sResourcePod,
				Name:         "my-router",
				Port:         50051,
			},
		},
		{
			name: "k8s_namespace_svc_name_port",
			raw:  "k8s://ml-prod/svc/my-router:50054?context=staging",
			want: serverTarget{
				Kind:         serverTargetK8s,
				Context:      "staging",
				Namespace:    "ml-prod",
				ResourceKind: k8sResourceService,
				Name:         "my-router",
				Port:         50054,
			},
		},
		{
			name: "k8s_namespace_pod_name",
			raw:  "k8s://ml-prod/pod/my-router-0",
			want: serverTarget{
				Kind:         serverTargetK8s,
				Namespace:    "ml-prod",
				ResourceKind: k8sResourcePod,
				Name:         "my-router-0",
				Port:         50051,
			},
		},
		{
			name: "direct_host_port",
			raw:  "10.0.0.5:50051",
			want: serverTarget{
				Kind:    serverTargetDirect,
				Address: "10.0.0.5:50051",
			},
		},
		{
			name: "direct_ipv6_port",
			raw:  "[::1]:50051",
			want: serverTarget{
				Kind:    serverTargetDirect,
				Address: "[::1]:50051",
			},
		},
		{
			name: "grpc_host_port",
			raw:  "grpc://10.0.0.5:50051",
			want: serverTarget{
				Kind:    serverTargetDirect,
				Address: "10.0.0.5:50051",
			},
		},
		{
			name: "grpc_ipv6_port",
			raw:  "GRPC://[::1]:50052",
			want: serverTarget{
				Kind:    serverTargetDirect,
				Address: "[::1]:50052",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseServerTarget(tc.raw)
			if err != nil {
				t.Fatalf("parseServerTarget(%q) unexpected error: %v", tc.raw, err)
			}
			if got != tc.want {
				t.Errorf("parseServerTarget(%q) = %+v, want %+v", tc.raw, got, tc.want)
			}
		})
	}
}

func TestParseServerTarget_Invalid(t *testing.T) {
	tests := []struct {
		name    string
		raw     string
		wantErr string
	}{
		{name: "empty", raw: "", wantErr: "empty server target"},
		{name: "whitespace", raw: "   ", wantErr: "empty server target"},
		{name: "http_scheme", raw: "http://10.0.0.5:50051", wantErr: "unsupported server URI scheme"},
		{name: "k8s_missing_slashes", raw: "k8s:vxpu-router", wantErr: "invalid k8s server URI"},
		{name: "grpc_missing_slashes", raw: "grpc:localhost:50051", wantErr: "invalid grpc server URI"},
		{name: "direct_missing_port", raw: "10.0.0.5", wantErr: "expected host:port"},
		{name: "direct_missing_host", raw: ":50051", wantErr: "missing host"},
		{name: "direct_zero_port", raw: "10.0.0.5:0", wantErr: "invalid port"},
		{name: "direct_port_overflow", raw: "10.0.0.5:70000", wantErr: "invalid port"},
		{name: "direct_port_non_numeric", raw: "10.0.0.5:grpc", wantErr: "invalid port"},
		{name: "grpc_empty", raw: "grpc://", wantErr: "missing host:port"},
		{name: "grpc_missing_port", raw: "grpc://10.0.0.5", wantErr: "expected host:port"},
		{name: "grpc_with_path", raw: "grpc://10.0.0.5:50051/extra", wantErr: "without path"},
		{name: "grpc_with_query", raw: "grpc://10.0.0.5:50051?foo=bar", wantErr: "without path"},
		{name: "grpc_with_userinfo", raw: "grpc://user@10.0.0.5:50051", wantErr: "without path"},
		{name: "k8s_leading_slash", raw: "k8s:///vxpu-router", wantErr: "empty path segment"},
		{name: "k8s_trailing_slash", raw: "k8s://default/", wantErr: "empty path segment"},
		{name: "k8s_svc_missing_name", raw: "k8s://svc/", wantErr: "empty path segment"},
		{name: "k8s_missing_name_before_port", raw: "k8s://:50051", wantErr: "missing target name"},
		{name: "k8s_unknown_kind", raw: "k8s://default/deploy/vxpu-router", wantErr: "unknown resource kind"},
		{name: "k8s_too_many_segments", raw: "k8s://a/b/c/d", wantErr: "too many path segments"},
		{name: "k8s_invalid_namespace", raw: "k8s://BAD_NS/vxpu-router", wantErr: "invalid namespace"},
		{name: "k8s_invalid_name", raw: "k8s://default/BAD_NAME", wantErr: "invalid target name"},
		{name: "k8s_invalid_port", raw: "k8s://default/vxpu-router:0", wantErr: "invalid port"},
		{name: "k8s_empty_query", raw: "k8s://?", wantErr: "empty query"},
		{name: "k8s_empty_context", raw: "k8s://?context=", wantErr: "context query parameter must not be empty"},
		{name: "k8s_duplicate_context", raw: "k8s://?context=a&context=b", wantErr: "duplicate context"},
		{name: "k8s_unknown_query_param", raw: "k8s://?ns=default", wantErr: "unknown query parameter"},
		{name: "k8s_fragment", raw: "k8s://vxpu-router#frag", wantErr: "fragments are not supported"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseServerTarget(tc.raw)
			if err == nil {
				t.Fatalf("parseServerTarget(%q) = %+v, want error containing %q", tc.raw, got, tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("parseServerTarget(%q) error = %q, want substring %q", tc.raw, err.Error(), tc.wantErr)
			}
		})
	}
}

func TestResolveServerSpec_Precedence(t *testing.T) {
	if got := resolveServerSpec("127.0.0.1:50051", "k8s://"); got != "127.0.0.1:50051" {
		t.Errorf("explicit --router should win over VXPU_SERVER: got %q", got)
	}
	if got := resolveServerSpec("k8s://ns/router", "127.0.0.1:50051"); got != "k8s://ns/router" {
		t.Errorf("explicit --router k8s:// should win over VXPU_SERVER: got %q", got)
	}
	if got := resolveServerSpec("", "k8s://"); got != "k8s://" {
		t.Errorf("VXPU_SERVER should be used when --router is empty: got %q", got)
	}
	if got := resolveServerSpec("  ", "  grpc://10.0.0.5:50051  "); got != "grpc://10.0.0.5:50051" {
		t.Errorf("whitespace should be trimmed: got %q", got)
	}
	if got := resolveServerSpec("", ""); got != "" {
		t.Errorf("empty when neither set: got %q", got)
	}
}

func readyPod(ns, name string, labels map[string]string, ports ...corev1.ContainerPort) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: ns,
			Name:      name,
			Labels:    labels,
		},
		Spec: corev1.PodSpec{
			Containers: []corev1.Container{
				{
					Name:  "router",
					Ports: ports,
				},
			},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			Conditions: []corev1.PodCondition{
				{Type: corev1.PodReady, Status: corev1.ConditionTrue},
			},
		},
	}
}

func TestResolveK8sForwardTarget(t *testing.T) {
	t.Run("service_skips_unready_and_maps_named_port", func(t *testing.T) {
		unready := readyPod("ml", "vxpu-router-0", map[string]string{"app": "vxpu-router"})
		unready.Status.Conditions[0].Status = corev1.ConditionFalse
		ready := readyPod("ml", "vxpu-router-1", map[string]string{"app": "vxpu-router"}, corev1.ContainerPort{
			Name:          "grpc",
			ContainerPort: 15051,
		})
		svc := &corev1.Service{
			ObjectMeta: metav1.ObjectMeta{Namespace: "ml", Name: "vxpu-router"},
			Spec: corev1.ServiceSpec{
				Selector: map[string]string{"app": "vxpu-router"},
				Ports: []corev1.ServicePort{
					{Name: "grpc", Port: 50051, TargetPort: intstr.FromString("grpc")},
				},
			},
		}
		cs := fake.NewClientset(svc, unready, ready)
		client := &k8sClient{clientset: cs, namespace: "ml"}

		target, err := parseServerTarget("k8s://")
		if err != nil {
			t.Fatalf("parseServerTarget: %v", err)
		}
		got, err := resolveK8sForwardTarget(t.Context(), client, target)
		if err != nil {
			t.Fatalf("resolveK8sForwardTarget: %v", err)
		}
		want := k8sForwardTarget{Namespace: "ml", Pod: "vxpu-router-1", Port: 15051}
		if got != want {
			t.Errorf("got %+v, want %+v", got, want)
		}
		// Ensure target resolution is strictly read-only.
		for _, a := range cs.Actions() {
			if a.GetVerb() != "get" && a.GetVerb() != "list" {
				t.Errorf("unexpected mutating k8s action: %s %s", a.GetVerb(), a.GetResource().Resource)
			}
		}
	})

	t.Run("auto_falls_back_to_pod_when_service_missing", func(t *testing.T) {
		pod := readyPod("default", "vxpu-router", nil)
		cs := fake.NewClientset(pod)
		client := &k8sClient{clientset: cs, namespace: "default"}

		target, err := parseServerTarget("k8s://")
		if err != nil {
			t.Fatalf("parseServerTarget: %v", err)
		}
		got, err := resolveK8sForwardTarget(t.Context(), client, target)
		if err != nil {
			t.Fatalf("resolveK8sForwardTarget: %v", err)
		}
		want := k8sForwardTarget{Namespace: "default", Pod: "vxpu-router", Port: 50051}
		if got != want {
			t.Errorf("got %+v, want %+v", got, want)
		}
	})

	t.Run("explicit_svc_does_not_fallback_to_pod", func(t *testing.T) {
		pod := readyPod("default", "vxpu-router", nil)
		cs := fake.NewClientset(pod)
		client := &k8sClient{clientset: cs, namespace: "default"}

		target, err := parseServerTarget("k8s://svc/vxpu-router")
		if err != nil {
			t.Fatalf("parseServerTarget: %v", err)
		}
		if _, err := resolveK8sForwardTarget(t.Context(), client, target); err == nil || !strings.Contains(err.Error(), "not found") {
			t.Fatalf("resolveK8sForwardTarget(svc) = %v, want not found error", err)
		}
	})

	t.Run("explicit_pod_bypasses_service", func(t *testing.T) {
		svc := &corev1.Service{
			ObjectMeta: metav1.ObjectMeta{Namespace: "prod", Name: "my-router"},
			Spec: corev1.ServiceSpec{
				Selector: map[string]string{"app": "other"},
				Ports:    []corev1.ServicePort{{Port: 50051, TargetPort: intstr.FromInt32(9999)}},
			},
		}
		pod := readyPod("prod", "my-router", nil)
		cs := fake.NewClientset(svc, pod)
		client := &k8sClient{clientset: cs, namespace: "default"}

		target, err := parseServerTarget("k8s://prod/pod/my-router:50052")
		if err != nil {
			t.Fatalf("parseServerTarget: %v", err)
		}
		got, err := resolveK8sForwardTarget(t.Context(), client, target)
		if err != nil {
			t.Fatalf("resolveK8sForwardTarget: %v", err)
		}
		want := k8sForwardTarget{Namespace: "prod", Pod: "my-router", Port: 50052}
		if got != want {
			t.Errorf("got %+v, want %+v", got, want)
		}
	})

	t.Run("missing_and_unready_targets_return_clear_errors", func(t *testing.T) {
		now := metav1.Now()
		pendingPod := readyPod("default", "pending-router", nil)
		pendingPod.Status.Phase = corev1.PodPending
		unreadyPod := readyPod("default", "unready-router", nil)
		unreadyPod.Status.Conditions[0].Status = corev1.ConditionFalse
		termPod := readyPod("default", "term-router", nil)
		termPod.DeletionTimestamp = &now
		unreadySvcPod := readyPod("default", "svc-pod", map[string]string{"app": "unready-svc"})
		unreadySvcPod.Status.Conditions[0].Status = corev1.ConditionFalse

		cs := fake.NewClientset(
			pendingPod,
			unreadyPod,
			termPod,
			unreadySvcPod,
			&corev1.Service{
				ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: "no-selector"},
				Spec:       corev1.ServiceSpec{Ports: []corev1.ServicePort{{Port: 50051}}},
			},
			&corev1.Service{
				ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: "wrong-port"},
				Spec: corev1.ServiceSpec{
					Selector: map[string]string{"app": "x"},
					Ports:    []corev1.ServicePort{{Port: 8080}},
				},
			},
			&corev1.Service{
				ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: "no-pods"},
				Spec: corev1.ServiceSpec{
					Selector: map[string]string{"app": "nobody"},
					Ports:    []corev1.ServicePort{{Port: 50051}},
				},
			},
			&corev1.Service{
				ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: "unready-svc"},
				Spec: corev1.ServiceSpec{
					Selector: map[string]string{"app": "unready-svc"},
					Ports:    []corev1.ServicePort{{Port: 50051}},
				},
			},
		)
		client := &k8sClient{clientset: cs, namespace: "default"}

		cases := []struct {
			uri     string
			wantErr string
		}{
			{uri: "k8s://", wantErr: "not found as a Service or Pod"},
			{uri: "k8s://pending-router", wantErr: "not running (phase: Pending)"},
			{uri: "k8s://unready-router", wantErr: "is not ready"},
			{uri: "k8s://term-router", wantErr: "is terminating"},
			{uri: "k8s://no-selector", wantErr: "has no selector"},
			{uri: "k8s://wrong-port", wantErr: "has no port 50051"},
			{uri: "k8s://no-pods", wantErr: "has no backing pods"},
			{uri: "k8s://unready-svc", wantErr: "has no ready pods"},
		}
		for _, tc := range cases {
			target, err := parseServerTarget(tc.uri)
			if err != nil {
				t.Fatalf("parseServerTarget(%q): %v", tc.uri, err)
			}
			_, err = resolveK8sForwardTarget(t.Context(), client, target)
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("resolveK8sForwardTarget(%q) = %v, want substring %q", tc.uri, err, tc.wantErr)
			}
		}
		for _, a := range cs.Actions() {
			if a.GetVerb() != "get" && a.GetVerb() != "list" {
				t.Errorf("unexpected mutating k8s action: %s %s", a.GetVerb(), a.GetResource().Resource)
			}
		}
	})
}

func TestNewK8sClientForContext(t *testing.T) {
	kubeconfig := `apiVersion: v1
kind: Config
current-context: ctx-a
clusters:
- name: cluster-a
  cluster:
    server: https://cluster-a.example.invalid:6443
- name: cluster-b
  cluster:
    server: https://cluster-b.example.invalid:6443
users:
- name: user-a
  user:
    token: token-a
- name: user-b
  user:
    token: token-b
contexts:
- name: ctx-a
  context:
    cluster: cluster-a
    user: user-a
    namespace: ns-a
- name: ctx-b
  context:
    cluster: cluster-b
    user: user-b
    namespace: ns-b
`
	cfgPath := filepath.Join(t.TempDir(), "kubeconfig")
	if err := os.WriteFile(cfgPath, []byte(kubeconfig), 0o600); err != nil {
		t.Fatalf("writing kubeconfig: %v", err)
	}
	t.Setenv("KUBECONFIG", cfgPath)

	defClient, err := newK8sClientForContext("")
	if err != nil {
		t.Fatalf("newK8sClientForContext(default): %v", err)
	}
	if defClient.namespace != "ns-a" || defClient.config.Host != "https://cluster-a.example.invalid:6443" {
		t.Errorf("default context = (ns=%q host=%q), want (ns-a, cluster-a)", defClient.namespace, defClient.config.Host)
	}

	bClient, err := newK8sClientForContext("ctx-b")
	if err != nil {
		t.Fatalf("newK8sClientForContext(ctx-b): %v", err)
	}
	if bClient.namespace != "ns-b" || bClient.config.Host != "https://cluster-b.example.invalid:6443" {
		t.Errorf("ctx-b = (ns=%q host=%q), want (ns-b, cluster-b)", bClient.namespace, bClient.config.Host)
	}

	if _, err := newK8sClientForContext("missing-ctx"); err == nil || !strings.Contains(err.Error(), "missing-ctx") {
		t.Errorf("newK8sClientForContext(missing-ctx) = %v, want error mentioning missing-ctx", err)
	}
}

type stubEngineServer struct {
	pb.UnimplementedEngineServer
	mu              sync.Mutex
	statsCalls      atomic.Int32
	explainCalls    atomic.Int32
	registerCalls   atomic.Int32
	listModelsCalls atomic.Int32
	chatCalls       atomic.Int32
	getJobCalls     atomic.Int32
	lastRegisterReq *pb.RegisterModelRequest
	listModelsResp  *pb.ListModelsResponse
	startJobResp    *pb.Job
	jobPollSeq      map[string][]*pb.Job
	jobPollIdx      map[string]int
	listJobsResp    *pb.ListJobsResponse
	lastJobsKind    string
}

func startStubEngine(t *testing.T, stub *stubEngineServer) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen: %v", err)
	}
	gs := grpc.NewServer()
	pb.RegisterEngineServer(gs, stub)
	go func() { _ = gs.Serve(lis) }()
	t.Cleanup(gs.Stop)
	return lis.Addr().String()
}

func (s *stubEngineServer) GetModelStats(context.Context, *pb.GetModelStatsRequest) (*pb.GetModelStatsResponse, error) {
	s.statsCalls.Add(1)
	return &pb.GetModelStatsResponse{SummaryJson: `{"ok":true}`}, nil
}

func (s *stubEngineServer) ExplainModel(context.Context, *pb.ExplainModelRequest) (*pb.ExplainModelResponse, error) {
	s.explainCalls.Add(1)
	return &pb.ExplainModelResponse{PlanJson: `{"plan":"ok"}`}, nil
}

func (s *stubEngineServer) RegisterModel(_ context.Context, req *pb.RegisterModelRequest) (*pb.RegisterModelResponse, error) {
	s.registerCalls.Add(1)
	s.mu.Lock()
	s.lastRegisterReq = proto.CloneOf(req)
	s.mu.Unlock()
	rev := req.GetRevision()
	if rev == "" {
		rev = "main"
	}
	resp := &pb.RegisterModelResponse{
		Model:       req.GetModel(),
		Revision:    rev,
		Commit:      "abc123456789",
		WeightBytes: 1_200_000_000,
	}
	if !req.GetWeightsOnly() {
		resp.Artifact = "vxpu-artifacts/" + strings.ToLower(req.GetModel()) + ":abc123456789_img"
		resp.Compiled = true
	}
	return resp, nil
}

func (s *stubEngineServer) StartImportJob(_ context.Context, req *pb.StartImportJobRequest) (*pb.Job, error) {
	reg := req.GetRequest()
	s.registerCalls.Add(1)
	s.mu.Lock()
	s.lastRegisterReq = proto.CloneOf(reg)
	override := s.startJobResp
	s.mu.Unlock()
	if override != nil {
		return proto.CloneOf(override), nil
	}
	rev := reg.GetRevision()
	if rev == "" {
		rev = "main"
	}
	res := &pb.JobResult{
		Model:       reg.GetModel(),
		Revision:    rev,
		Commit:      "abc123456789",
		WeightBytes: 1_200_000_000,
	}
	if !reg.GetWeightsOnly() {
		res.Artifact = "vxpu-artifacts/" + strings.ToLower(reg.GetModel()) + ":abc123456789_img"
		res.Compiled = true
	}
	return &pb.Job{
		Id:          "import-stub000001",
		Kind:        "import",
		Target:      reg.GetModel() + "@" + rev,
		Phase:       pb.JobPhase_JOB_PHASE_SUCCEEDED,
		Progress:    &pb.JobProgress{Stage: "done", Detail: "Succeeded"},
		Message:     "completed",
		CreatedAt:   "2026-12-06T12:00:00Z",
		UpdatedAt:   "2026-12-06T12:00:01Z",
		CompletedAt: "2026-12-06T12:00:01Z",
		Result:      res,
	}, nil
}

func (s *stubEngineServer) GetJob(_ context.Context, req *pb.GetJobRequest) (*pb.Job, error) {
	s.getJobCalls.Add(1)
	s.mu.Lock()
	defer s.mu.Unlock()
	seq := s.jobPollSeq[req.GetId()]
	if len(seq) == 0 {
		return nil, status.Errorf(codes.NotFound, "job %q not found", req.GetId())
	}
	if s.jobPollIdx == nil {
		s.jobPollIdx = map[string]int{}
	}
	idx := s.jobPollIdx[req.GetId()]
	if idx >= len(seq) {
		idx = len(seq) - 1
	} else {
		s.jobPollIdx[req.GetId()] = idx + 1
	}
	return proto.CloneOf(seq[idx]), nil
}

func (s *stubEngineServer) ListJobs(_ context.Context, req *pb.ListJobsRequest) (*pb.ListJobsResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.lastJobsKind = req.GetKind()
	if s.listJobsResp == nil {
		return &pb.ListJobsResponse{}, nil
	}
	return proto.CloneOf(s.listJobsResp), nil
}

func (s *stubEngineServer) ListModels(context.Context, *pb.ListModelsRequest) (*pb.ListModelsResponse, error) {
	s.listModelsCalls.Add(1)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.listModelsResp != nil {
		return proto.CloneOf(s.listModelsResp), nil
	}
	return &pb.ListModelsResponse{}, nil
}

func (s *stubEngineServer) NewSession(context.Context, *pb.NewSessionRequest) (*pb.NewSessionResponse, error) {
	return &pb.NewSessionResponse{SessionId: "sess-1"}, nil
}

func (s *stubEngineServer) Chat(context.Context, *pb.ChatRequest) (*pb.ChatResponse, error) {
	s.chatCalls.Add(1)
	return &pb.ChatResponse{Text: "blue"}, nil
}

func startStubEngineServer(t *testing.T) (string, *stubEngineServer) {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen: %v", err)
	}
	stub := &stubEngineServer{}
	gs := grpc.NewServer()
	pb.RegisterEngineServer(gs, stub)
	go func() {
		_ = gs.Serve(lis)
	}()
	t.Cleanup(func() {
		gs.Stop()
		_ = lis.Close()
	})
	return lis.Addr().String(), stub
}

func TestConnectRouter_DirectAndK8sAndCLI(t *testing.T) {
	addr, stub := startStubEngineServer(t)

	origK8s := getK8sClientForContext
	origFwd := startPortForward
	t.Cleanup(func() {
		getK8sClientForContext = origK8s
		startPortForward = origFwd
	})

	t.Run("direct_host_port_skips_k8s", func(t *testing.T) {
		getK8sClientForContext = func(string) (*k8sClient, error) {
			t.Fatal("getK8sClientForContext must not be called for direct targets")
			return nil, nil
		}
		t.Setenv(serverEnvVar, addr)

		if err := cmdStats(t.Context(), []string{"org/model"}); err != nil {
			t.Fatalf("cmdStats(VXPU_SERVER=host:port): %v", err)
		}
		if stub.statsCalls.Load() != 1 {
			t.Errorf("GetModelStats calls = %d, want 1", stub.statsCalls.Load())
		}
	})

	t.Run("grpc_uri_skips_k8s_and_covers_subcommands", func(t *testing.T) {
		getK8sClientForContext = func(string) (*k8sClient, error) {
			t.Fatal("getK8sClientForContext must not be called for grpc:// targets")
			return nil, nil
		}
		t.Setenv(serverEnvVar, "grpc://"+addr)

		if err := cmdRegister(t.Context(), []string{"org/model"}); err != nil {
			t.Fatalf("cmdRegister(grpc://): %v", err)
		}
		if err := cmdExplain(t.Context(), []string{"org/model"}); err != nil {
			t.Fatalf("cmdExplain(grpc://): %v", err)
		}
		if err := cmdAsk(t.Context(), []string{"--model", "org/model", "Is the sky blue?"}); err != nil {
			t.Fatalf("cmdAsk(grpc://): %v", err)
		}
		if stub.registerCalls.Load() != 1 || stub.explainCalls.Load() != 1 || stub.chatCalls.Load() != 1 {
			t.Errorf("calls = (register:%d explain:%d chat:%d), want (1, 1, 1)",
				stub.registerCalls.Load(), stub.explainCalls.Load(), stub.chatCalls.Load())
		}
	})

	t.Run("router_flag_precedence_over_env", func(t *testing.T) {
		getK8sClientForContext = func(string) (*k8sClient, error) {
			t.Fatal("getK8sClientForContext must not be called when --router is direct")
			return nil, nil
		}
		t.Setenv(serverEnvVar, "invalid://should-not-be-used")

		if err := cmdStats(t.Context(), []string{"--router", addr, "org/model"}); err != nil {
			t.Fatalf("cmdStats(--router): %v", err)
		}
	})

	t.Run("k8s_auto_port_forward_and_teardown", func(t *testing.T) {
		svc := &corev1.Service{
			ObjectMeta: metav1.ObjectMeta{Namespace: "ml", Name: "vxpu-router"},
			Spec: corev1.ServiceSpec{
				Selector: map[string]string{"vxpu.gke-labs.dev/router": "vxpu-router"},
				Ports:    []corev1.ServicePort{{Port: 50051, TargetPort: intstr.FromInt32(50051)}},
			},
		}
		pod := readyPod("ml", "vxpu-router-abc", map[string]string{"vxpu.gke-labs.dev/router": "vxpu-router"})
		cs := fake.NewClientset(svc, pod)

		var gotContext string
		getK8sClientForContext = func(ctxName string) (*k8sClient, error) {
			gotContext = ctxName
			return &k8sClient{clientset: cs, namespace: "ml"}, nil
		}
		var fwdNS, fwdPod string
		var fwdPort int
		var stopped atomic.Bool
		startPortForward = func(_ context.Context, _ *k8sClient, ns, podName string, port int) (string, func(), error) {
			fwdNS, fwdPod, fwdPort = ns, podName, port
			return addr, func() { stopped.Store(true) }, nil
		}

		t.Setenv(serverEnvVar, "k8s://?context=prod")
		if err := cmdStats(t.Context(), []string{"org/model"}); err != nil {
			t.Fatalf("cmdStats(k8s://): %v", err)
		}
		if gotContext != "prod" {
			t.Errorf("kubeconfig context = %q, want %q", gotContext, "prod")
		}
		if fwdNS != "ml" || fwdPod != "vxpu-router-abc" || fwdPort != 50051 {
			t.Errorf("port-forward target = (%q, %q, %d), want (ml, vxpu-router-abc, 50051)", fwdNS, fwdPod, fwdPort)
		}
		if !stopped.Load() {
			t.Errorf("port-forward stop callback was not called when command exited")
		}
	})

	t.Run("k8s_import_models_and_aliases", func(t *testing.T) {
		svc := &corev1.Service{
			ObjectMeta: metav1.ObjectMeta{Namespace: "ml", Name: "vxpu-router"},
			Spec: corev1.ServiceSpec{
				Selector: map[string]string{"vxpu.gke-labs.dev/router": "vxpu-router"},
				Ports:    []corev1.ServicePort{{Port: 50051, TargetPort: intstr.FromInt32(50051)}},
			},
		}
		pod := readyPod("ml", "vxpu-router-abc", map[string]string{"vxpu.gke-labs.dev/router": "vxpu-router"})
		cs := fake.NewClientset(svc, pod)

		getK8sClientForContext = func(string) (*k8sClient, error) {
			return &k8sClient{clientset: cs, namespace: "ml"}, nil
		}
		var forwards atomic.Int32
		var stops atomic.Int32
		startPortForward = func(pfCtx context.Context, _ *k8sClient, _, _ string, _ int) (string, func(), error) {
			if _, ok := pfCtx.Deadline(); !ok {
				t.Errorf("startPortForward received context without deadline")
			}
			forwards.Add(1)
			return addr, func() { stops.Add(1) }, nil
		}
		stub.mu.Lock()
		stub.listModelsResp = &pb.ListModelsResponse{
			Models: []*pb.ModelInfo{{
				Model:            "Qwen/Qwen3-8B-FP8",
				Revision:         "main",
				Commit:           "abc1234567890000",
				WeightsImported:  true,
				ImportPhase:      "Ready",
				Compiled:         true,
				Artifact:         "vxpu-artifacts/qwen/qwen3-8b-fp8:abc123456789_img",
				WeightBytes:      8_500_000_000,
				Phase:            pb.InstancePhase_INSTANCE_PHASE_PASSED,
				ActiveExecutors:  1,
				ServingExecutors: 1,
			}},
		}
		stub.mu.Unlock()
		t.Setenv(k8sServiceHostEnvVar, "")
		t.Setenv(serverEnvVar, "k8s://ml/vxpu-router")

		// 1. vxpu import (default: weights + compile).
		var out, errOut bytes.Buffer
		if err := runImportCommand(t.Context(), "import", []string{"Qwen/Qwen3-8B-FP8"}, &out, &errOut); err != nil {
			t.Fatalf("vxpu import: %v", err)
		}
		if !strings.Contains(out.String(), "imported Qwen/Qwen3-8B-FP8@main") || !strings.Contains(out.String(), "compiled") {
			t.Errorf("import output = %q", out.String())
		}
		if strings.Contains(out.String(), "kubectl get models") {
			t.Errorf("import output must not contain stale kubectl hint: %q", out.String())
		}
		stub.mu.Lock()
		if stub.lastRegisterReq.GetWeightsOnly() {
			t.Errorf("default vxpu import set WeightsOnly=true, want false")
		}
		stub.mu.Unlock()

		// 2. vxpu import --weights-only over VXPU_SERVER=k8s://.
		out.Reset()
		errOut.Reset()
		if err := runImportCommand(t.Context(), "import", []string{"--weights-only", "org/model@v2"}, &out, &errOut); err != nil {
			t.Fatalf("vxpu import --weights-only: %v", err)
		}
		if !strings.Contains(out.String(), "weights only") || !strings.Contains(out.String(), "org/model@v2") {
			t.Errorf("import --weights-only output = %q", out.String())
		}
		stub.mu.Lock()
		if !stub.lastRegisterReq.GetWeightsOnly() || stub.lastRegisterReq.GetRevision() != "v2" {
			t.Errorf("lastRegisterReq = %+v, want WeightsOnly=true Revision=v2", stub.lastRegisterReq)
		}
		stub.mu.Unlock()

		// 3. vxpu models (table + --json) over VXPU_SERVER=k8s://.
		out.Reset()
		errOut.Reset()
		if err := runModelsCommand(t.Context(), nil, &out, &errOut); err != nil {
			t.Fatalf("vxpu models: %v", err)
		}
		if !strings.Contains(out.String(), "Qwen/Qwen3-8B-FP8") || !strings.Contains(out.String(), "serving") {
			t.Errorf("models table output = %q", out.String())
		}

		out.Reset()
		errOut.Reset()
		if err := runModelsCommand(t.Context(), []string{"--json"}, &out, &errOut); err != nil {
			t.Fatalf("vxpu models --json: %v", err)
		}
		var listResp pb.ListModelsResponse
		if err := protojson.Unmarshal(out.Bytes(), &listResp); err != nil {
			t.Fatalf("unmarshal models --json: %v\n%s", err, out.String())
		}
		if len(listResp.GetModels()) != 1 || listResp.Models[0].GetModel() != "Qwen/Qwen3-8B-FP8" {
			t.Errorf("models --json decoded = %+v", &listResp)
		}

		// 4. vxpu register alias keeps compatible output, emits deprecation notice, and works over VXPU_SERVER=k8s://.
		out.Reset()
		errOut.Reset()
		if err := runImportCommand(t.Context(), "register", []string{"--plan", "VXPU_FUSED_EXPERTS=0", "org/model"}, &out, &errOut); err != nil {
			t.Fatalf("vxpu register: %v", err)
		}
		if !strings.Contains(errOut.String(), "deprecated") || !strings.Contains(errOut.String(), "vxpu import") {
			t.Errorf("register stderr = %q, want deprecation note", errOut.String())
		}
		if !strings.Contains(out.String(), "registered org/model@main") || !strings.Contains(out.String(), "plan: map[VXPU_FUSED_EXPERTS:0]") {
			t.Errorf("register output = %q", out.String())
		}

		// 5. vxpu mirror alias routes through VXPU_SERVER with WeightsOnly=true and prints deprecation warning.
		out.Reset()
		errOut.Reset()
		if err := runMirrorCommand(t.Context(), []string{"org/model"}, &out, &errOut); err != nil {
			t.Fatalf("vxpu mirror: %v", err)
		}
		if !strings.Contains(errOut.String(), "deprecated") || !strings.Contains(errOut.String(), "vxpu import --weights-only") {
			t.Errorf("mirror stderr = %q, want deprecation note", errOut.String())
		}
		if strings.Contains(out.String(), "kubectl get models") {
			t.Errorf("mirror output must not contain stale kubectl hint: %q", out.String())
		}
		stub.mu.Lock()
		if !stub.lastRegisterReq.GetWeightsOnly() {
			t.Errorf("vxpu mirror should set WeightsOnly=true")
		}
		stub.mu.Unlock()

		if forwards.Load() != 6 || stops.Load() != 6 {
			t.Errorf("port-forward lifecycle = (starts:%d stops:%d), want (6, 6)", forwards.Load(), stops.Load())
		}

		// 6. Legacy vxpu mirror --namespace/--service honors --timeout on port-forward setup.
		origMSFwd := startModelstorePortForward
		t.Cleanup(func() { startModelstorePortForward = origMSFwd })
		var legacyHadDeadline bool
		startModelstorePortForward = func(pfCtx context.Context, ns, svcName string, port int) (string, func(), error) {
			_, legacyHadDeadline = pfCtx.Deadline()
			if ns != "custom-ns" || svcName != "modelstore" || port != 80 {
				t.Errorf("legacy port-forward target = (%q, %q, %d), want (custom-ns, modelstore, 80)", ns, svcName, port)
			}
			<-pfCtx.Done()
			return "", nil, pfCtx.Err()
		}
		out.Reset()
		errOut.Reset()
		err := runMirrorCommand(t.Context(), []string{"--namespace", "custom-ns", "--timeout", "20ms", "org/model"}, &out, &errOut)
		if err == nil || !strings.Contains(err.Error(), "deadline exceeded") {
			t.Errorf("legacy mirror with expired timeout = %v, want deadline exceeded", err)
		}
		if !legacyHadDeadline {
			t.Errorf("legacy mirror port-forward context did not carry --timeout deadline")
		}
	})
}

func TestOpenServerTarget_InClusterServiceDNS(t *testing.T) {
	origK8s, origFwd, origNS := getK8sClientForContext, startPortForward, inClusterNamespacePath
	t.Cleanup(func() {
		getK8sClientForContext, startPortForward, inClusterNamespacePath = origK8s, origFwd, origNS
	})

	nsFile := filepath.Join(t.TempDir(), "namespace")
	if err := os.WriteFile(nsFile, []byte("team-a\n"), 0o600); err != nil {
		t.Fatalf("writing namespace file: %v", err)
	}
	missingNS := filepath.Join(t.TempDir(), "missing")

	// Direct in-cluster Service DNS cases must not invoke the k8s client or port-forward.
	for _, tc := range []struct {
		name, env, flag, nsPath, want string
	}{
		{"default_with_sa_ns", "", "", nsFile, "vxpu-router.team-a.svc:50051"},
		{"default_without_sa_ns", "", "", missingNS, "vxpu-router:50051"},
		{"k8s_auto_with_ns", "k8s://ml/vxpu-router", "", nsFile, "vxpu-router.ml.svc:50051"},
		{"k8s_svc_with_port", "", "k8s://ml/svc/router:50052", nsFile, "router.ml.svc:50052"},
		{"k8s_empty_with_sa_ns", "k8s://", "", nsFile, "vxpu-router.team-a.svc:50051"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(k8sServiceHostEnvVar, "10.0.0.1")
			t.Setenv(kubeconfigEnvVar, "")
			t.Setenv(serverEnvVar, tc.env)
			inClusterNamespacePath = tc.nsPath
			getK8sClientForContext = func(string) (*k8sClient, error) {
				t.Fatal("getK8sClientForContext called for in-cluster Service DNS")
				return nil, nil
			}
			startPortForward = func(context.Context, *k8sClient, string, string, int) (string, func(), error) {
				t.Fatal("startPortForward called for in-cluster Service DNS")
				return "", nil, nil
			}
			addr, stop, err := openServerTarget(t.Context(), tc.flag, defaultRouterName, routerSettings{})
			if err != nil {
				t.Fatalf("openServerTarget() error = %v", err)
			}
			stop()
			if addr != tc.want {
				t.Errorf("openServerTarget() = %q, want %q", addr, tc.want)
			}
		})
	}

	// Explicit pod/, ?context=, KUBECONFIG override, and out-of-cluster targets must still use port-forward.
	svc := &corev1.Service{
		ObjectMeta: metav1.ObjectMeta{Namespace: "ml", Name: "router"},
		Spec: corev1.ServiceSpec{
			Selector: map[string]string{"app": "router"},
			Ports:    []corev1.ServicePort{{Port: 50052, TargetPort: intstr.FromInt32(50052)}},
		},
	}
	cs := fake.NewClientset(svc, readyPod("ml", "router-0", map[string]string{"app": "router"}))
	for _, tc := range []struct {
		name, k8sHost, kubeconfig, spec, wantCtx string
		wantPort                                 int
	}{
		{"in_cluster_pod", "10.0.0.1", "", "k8s://ml/pod/router-0:50055", "", 50055},
		{"in_cluster_context", "10.0.0.1", "", "k8s://ml/svc/router:50052?context=other", "other", 50052},
		{"in_cluster_kubeconfig", "10.0.0.1", "/tmp/other-kubeconfig", "k8s://ml/svc/router:50052", "", 50052},
		{"out_of_cluster_svc", "", "", "k8s://ml/svc/router:50052", "", 50052},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(k8sServiceHostEnvVar, tc.k8sHost)
			t.Setenv(kubeconfigEnvVar, tc.kubeconfig)
			t.Setenv(serverEnvVar, tc.spec)
			inClusterNamespacePath = nsFile
			var gotCtx string
			var gotPort int
			getK8sClientForContext = func(ctxName string) (*k8sClient, error) {
				gotCtx = ctxName
				return &k8sClient{clientset: cs, namespace: "ml"}, nil
			}
			startPortForward = func(_ context.Context, _ *k8sClient, _, _ string, port int) (string, func(), error) {
				gotPort = port
				return "127.0.0.1:41234", func() {}, nil
			}
			addr, stop, err := openServerTarget(t.Context(), "", defaultRouterName, routerSettings{})
			if err != nil {
				t.Fatalf("openServerTarget() error = %v", err)
			}
			stop()
			if addr != "127.0.0.1:41234" || gotCtx != tc.wantCtx || gotPort != tc.wantPort {
				t.Errorf("got (addr=%q ctx=%q port=%d), want (127.0.0.1:41234, %q, %d)",
					addr, gotCtx, gotPort, tc.wantCtx, tc.wantPort)
			}
		})
	}
}
