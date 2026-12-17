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
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

func TestImportJob_LifecycleAndClientCancelDoesNotFailJob(t *testing.T) {
	ctx := t.Context()
	store := &fakeModelstore{
		importStatus: weightstore.ModelStatus{
			Phase: "Importing", FilesImported: 2, FilesTotal: 5, BytesImported: 1_500_000_000,
		},
	}
	s, clientset := newCatalogServer(t, store)

	// StartImportJob returns immediately during weight import.
	job, err := s.StartImportJob(ctx, &pb.StartImportJobRequest{
		Request: &pb.RegisterModelRequest{Model: "org/M", Plan: map[string]string{"VXPU_FOO": "1"}},
	})
	if err != nil {
		t.Fatalf("StartImportJob: %v", err)
	}
	if job.Phase != pb.JobPhase_JOB_PHASE_RUNNING || job.Progress.GetStage() != "importing" ||
		job.Progress.GetFilesCompleted() != 2 || job.Progress.GetFilesTotal() != 5 {
		t.Fatalf("initial job = %+v, want RUNNING importing 2/5", job)
	}
	// Plan switches are persisted immediately during StartImportJob.
	if gotPlan, err := s.getPlan(ctx, "org/M"); err != nil || gotPlan["VXPU_FOO"] != "1" {
		t.Fatalf("persisted plan = (%v, %v), want VXPU_FOO=1", gotPlan, err)
	}

	// Cancelled caller on GetJob/ListJobs must not fail the shared import job.
	cancelledCtx, cancel := context.WithCancel(ctx)
	cancel()
	_, _ = s.GetJob(cancelledCtx, &pb.GetJobRequest{Id: job.Id})
	_, _ = s.ListJobs(cancelledCtx, &pb.ListJobsRequest{})

	// Weights finish importing: background loop creates the deterministic K8s Job.
	store.mu.Lock()
	store.importStatus = weightstore.ModelStatus{Phase: "Ready", FilesImported: 5, FilesTotal: 5, BytesImported: 4_200_000_000}
	store.mu.Unlock()

	k8sName := compileJobName(weightstore.ArtifactRepository("org/M"), artifactTag(testCommit, s.imageName))
	var k8sJob *batchv1.Job
	for deadline := time.Now().Add(2 * time.Second); time.Now().Before(deadline); time.Sleep(10 * time.Millisecond) {
		k8sJob, err = clientset.BatchV1().Jobs("ns").Get(ctx, k8sName, metav1.GetOptions{})
		if err == nil {
			break
		}
	}
	if err != nil {
		t.Fatalf("background loop did not create compile job %s: %v", k8sName, err)
	}

	// Cancelled GetJob during compile stage must also leave the shared job healthy.
	_, _ = s.GetJob(cancelledCtx, &pb.GetJobRequest{Id: k8sName})

	// Polling by either the Stage 1 ID or the compile Job name succeeds once finished.
	store.mu.Lock()
	store.compiled = true
	store.mu.Unlock()
	k8sJob.Status.Succeeded = 1
	now := metav1.Now()
	k8sJob.Status.CompletionTime = &now
	if _, err := clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, k8sJob, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus: %v", err)
	}

	got, err := s.GetJob(ctx, &pb.GetJobRequest{Id: job.Id})
	if err != nil {
		t.Fatalf("GetJob(%s): %v", job.Id, err)
	}
	if got.Phase != pb.JobPhase_JOB_PHASE_SUCCEEDED || !got.Result.GetCompiled() ||
		got.Result.GetCommit() != testCommit || got.Result.GetWeightBytes() != 42 {
		t.Fatalf("final job = %+v, want SUCCEEDED compiled=true commit=%s weights=42", got, testCommit)
	}
	if got.Progress.GetFilesCompleted() != 5 || got.Progress.GetFilesTotal() != 5 {
		t.Errorf("transfer counts lost after compile: %+v", got.Progress)
	}
}

func TestImportJob_MultiRouterDeduplicationRevisionsAndMovingBranch(t *testing.T) {
	ctx := t.Context()
	store := &fakeModelstore{commit: testCommit}
	ms := httptest.NewServer(store.handler(t))
	t.Cleanup(ms.Close)
	clientset := fake.NewClientset()

	r1 := newCatalogServerWithClientset(t, ms.URL, clientset)
	r2 := newCatalogServerWithClientset(t, ms.URL, clientset)

	// Two revisions resolving to the same commit across replicas share one Job ID and K8s Job.
	j1, err := r1.StartImportJob(ctx, &pb.StartImportJobRequest{Request: &pb.RegisterModelRequest{Model: "org/M", Revision: "main"}})
	if err != nil {
		t.Fatalf("r1.StartImportJob(main): %v", err)
	}
	j2, err := r2.StartImportJob(ctx, &pb.StartImportJobRequest{Request: &pb.RegisterModelRequest{Model: "org/M", Revision: testCommit}})
	if err != nil {
		t.Fatalf("r2.StartImportJob(commit): %v", err)
	}
	if j1.Id != j2.Id {
		t.Fatalf("same-commit revisions got distinct IDs: %q vs %q", j1.Id, j2.Id)
	}

	// Fail the K8s Job, observe FAILED on r1, then retry on r2: r1 must immediately see the fresh retry.
	k8sJob, err := clientset.BatchV1().Jobs("ns").Get(ctx, j1.Id, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Get K8s job: %v", err)
	}
	k8sJob.Status.Conditions = []batchv1.JobCondition{{
		Type: batchv1.JobFailed, Status: corev1.ConditionTrue, Reason: "BackoffLimitExceeded", LastTransitionTime: metav1.Now(),
	}}
	if _, err := clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, k8sJob, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus(JobFailed): %v", err)
	}
	if failed, err := r1.GetJob(ctx, &pb.GetJobRequest{Id: j1.Id}); err != nil || failed.Phase != pb.JobPhase_JOB_PHASE_FAILED {
		t.Fatalf("r1.GetJob(failed) = (%v, %v), want FAILED", failed.GetPhase(), err)
	}
	if _, err := r2.StartImportJob(ctx, &pb.StartImportJobRequest{Request: &pb.RegisterModelRequest{Model: "org/M"}}); err != nil {
		t.Fatalf("r2.StartImportJob(retry): %v", err)
	}
	if retried, err := r1.GetJob(ctx, &pb.GetJobRequest{Id: j1.Id}); err != nil || retried.Phase == pb.JobPhase_JOB_PHASE_FAILED {
		t.Fatalf("r1.GetJob after r2 retry = (%v, %v), want non-FAILED live state", retried.GetPhase(), err)
	}

	// Mark commit 1 finished, then advance main to commit 2 while commit 1's K8s Job still exists.
	k8sJob, _ = clientset.BatchV1().Jobs("ns").Get(ctx, j1.Id, metav1.GetOptions{})
	k8sJob.Status.Succeeded = 1
	if _, err := clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, k8sJob, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("UpdateStatus(Succeeded): %v", err)
	}
	store.mu.Lock()
	store.commit = "fedcba9876543210fedc"
	store.importStatus = weightstore.ModelStatus{Phase: "Importing", FilesImported: 1, FilesTotal: 4, BytesImported: 100_000_000}
	store.mu.Unlock()

	jNew, err := r2.StartImportJob(ctx, &pb.StartImportJobRequest{Request: &pb.RegisterModelRequest{Model: "org/M", Revision: "main"}})
	if err != nil {
		t.Fatalf("r2.StartImportJob(new commit): %v", err)
	}
	if jNew.Phase != pb.JobPhase_JOB_PHASE_RUNNING || jNew.Progress.GetStage() != "importing" {
		t.Fatalf("moving branch job = %+v, want RUNNING importing", jNew)
	}
	// A fresh replica without local state must see the active import, not the older finished compile Job.
	r3 := newCatalogServerWithClientset(t, ms.URL, clientset)
	gotNew, err := r3.GetJob(ctx, &pb.GetJobRequest{Id: jNew.Id})
	if err != nil || gotNew.Phase != pb.JobPhase_JOB_PHASE_RUNNING || gotNew.Progress.GetStage() != "importing" {
		t.Fatalf("r3.GetJob(moving branch) = (%+v, %v), want RUNNING importing", gotNew, err)
	}
	listResp, err := r3.ListJobs(ctx, &pb.ListJobsRequest{Kind: "import"})
	if err != nil || len(listResp.Jobs) != 2 {
		t.Fatalf("r3.ListJobs = (%d jobs, %v), want 2 (active import + prior compile)", len(listResp.GetJobs()), err)
	}

	// Cross-replica Failed modelstore import is surfaced instead of NotFound.
	store.mu.Lock()
	store.importStatus = weightstore.ModelStatus{Phase: "Failed", Message: "401 Unauthorized"}
	store.mu.Unlock()
	if failedMS, err := r3.GetJob(ctx, &pb.GetJobRequest{Id: jNew.Id}); err != nil ||
		failedMS.Phase != pb.JobPhase_JOB_PHASE_FAILED || !strings.Contains(failedMS.Message, "401 Unauthorized") {
		t.Fatalf("r3.GetJob(modelstore Failed) = (%+v, %v), want FAILED 401 Unauthorized", failedMS, err)
	}
	// Cross-replica Ready gap before compile Job exists returns PENDING instead of NotFound.
	store.mu.Lock()
	store.importStatus = weightstore.ModelStatus{Phase: "Ready"}
	store.mu.Unlock()
	if pendingHandoff, err := r3.GetJob(ctx, &pb.GetJobRequest{Id: jNew.Id}); err != nil ||
		pendingHandoff.Phase != pb.JobPhase_JOB_PHASE_PENDING || pendingHandoff.Progress.GetStage() != "compiling" {
		t.Fatalf("r3.GetJob(Ready handoff gap) = (%+v, %v), want PENDING compiling", pendingHandoff, err)
	}
}

func TestImportJob_PodWarningsAndErrors(t *testing.T) {
	ctx := t.Context()
	store := &fakeModelstore{}
	s, clientset := newCatalogServer(t, store)
	s.compileUnschedulable = time.Minute

	job, err := s.StartImportJob(ctx, &pb.StartImportJobRequest{Request: &pb.RegisterModelRequest{Model: "org/M"}})
	if err != nil {
		t.Fatalf("StartImportJob: %v", err)
	}
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: job.Id + "-pod", Namespace: "ns",
			Labels:            map[string]string{"vxpu.gke-labs.dev/compile": job.Id},
			CreationTimestamp: metav1.Now(),
		},
	}
	if _, err := clientset.CoreV1().Pods("ns").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatalf("Create pod: %v", err)
	}

	cases := []struct {
		name       string
		podStatus  corev1.PodStatus
		jobFailed  bool
		wantPhase  pb.JobPhase
		wantDetail string
		wantMsg    string
	}{
		{
			name: "image_pull_backoff",
			podStatus: corev1.PodStatus{
				Phase: corev1.PodPending,
				ContainerStatuses: []corev1.ContainerStatus{{
					Name:  "compile",
					State: corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "ImagePullBackOff", Message: "pull denied"}},
				}},
			},
			wantPhase: pb.JobPhase_JOB_PHASE_RUNNING, wantDetail: "ImagePullBackOff", wantMsg: "pull denied",
		},
		{
			name: "unschedulable_warning",
			podStatus: corev1.PodStatus{
				Phase: corev1.PodPending,
				Conditions: []corev1.PodCondition{{
					Type: corev1.PodScheduled, Status: corev1.ConditionFalse, Reason: corev1.PodReasonUnschedulable,
					Message: "Insufficient memory", LastTransitionTime: metav1.Now(),
				}},
			},
			wantPhase: pb.JobPhase_JOB_PHASE_RUNNING, wantDetail: "Unschedulable", wantMsg: "Insufficient memory",
		},
		{
			name: "unschedulable_expired_then_recoverable",
			podStatus: corev1.PodStatus{
				Phase: corev1.PodPending,
				Conditions: []corev1.PodCondition{{
					Type: corev1.PodScheduled, Status: corev1.ConditionFalse, Reason: corev1.PodReasonUnschedulable,
					Message: "Insufficient memory", LastTransitionTime: metav1.NewTime(time.Now().Add(-2 * time.Minute)),
				}},
			},
			wantPhase: pb.JobPhase_JOB_PHASE_FAILED, wantDetail: "Unschedulable", wantMsg: "cannot be scheduled",
		},
		{
			name: "recovers_when_scheduled",
			podStatus: corev1.PodStatus{
				Phase: corev1.PodRunning,
				ContainerStatuses: []corev1.ContainerStatus{{
					Name:  "compile",
					State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}},
				}},
			},
			wantPhase: pb.JobPhase_JOB_PHASE_RUNNING, wantDetail: "Running", wantMsg: "running",
		},
		{
			name: "oom_killed_job_failed",
			podStatus: corev1.PodStatus{
				Phase: corev1.PodFailed,
				ContainerStatuses: []corev1.ContainerStatus{{
					Name:  "compile",
					State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{Reason: "OOMKilled", ExitCode: 137}},
				}},
			},
			jobFailed: true, wantPhase: pb.JobPhase_JOB_PHASE_FAILED, wantDetail: "OOMKilled", wantMsg: "OOMKilled",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			pod.Status = tc.podStatus
			if _, err := clientset.CoreV1().Pods("ns").UpdateStatus(ctx, pod, metav1.UpdateOptions{}); err != nil {
				t.Fatalf("UpdateStatus(pod): %v", err)
			}
			if tc.jobFailed {
				k8sJob, _ := clientset.BatchV1().Jobs("ns").Get(ctx, job.Id, metav1.GetOptions{})
				k8sJob.Status.Conditions = []batchv1.JobCondition{{
					Type: batchv1.JobFailed, Status: corev1.ConditionTrue, Reason: "BackoffLimitExceeded", LastTransitionTime: metav1.Now(),
				}}
				if _, err := clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, k8sJob, metav1.UpdateOptions{}); err != nil {
					t.Fatalf("UpdateStatus(job): %v", err)
				}
			}
			got, err := s.GetJob(ctx, &pb.GetJobRequest{Id: job.Id})
			if err != nil {
				t.Fatalf("GetJob: %v", err)
			}
			if got.Phase != tc.wantPhase || got.Progress.GetDetail() != tc.wantDetail || !strings.Contains(got.Message, tc.wantMsg) {
				t.Errorf("got (phase=%v detail=%q msg=%q), want (%v %q containing %q)",
					got.Phase, got.Progress.GetDetail(), got.Message, tc.wantPhase, tc.wantDetail, tc.wantMsg)
			}
		})
	}
}

func TestImportJob_LocalAgentWeightsOnlyAndValidation(t *testing.T) {
	ctx := t.Context()
	store := &fakeModelstore{
		importStatus: weightstore.ModelStatus{
			Phase: "Ready", FilesImported: 3, FilesTotal: 3, BytesImported: 2_500_000_000,
		},
	}
	s, _ := newCatalogServer(t, store)
	s.clientset = nil // local-agent / non-Kubernetes mode

	wJob, err := s.StartImportJob(ctx, &pb.StartImportJobRequest{
		Request: &pb.RegisterModelRequest{Model: "org/M", Revision: "v1", WeightsOnly: true},
	})
	if err != nil {
		t.Fatalf("StartImportJob(weights_only): %v", err)
	}
	if wJob.Phase != pb.JobPhase_JOB_PHASE_SUCCEEDED || wJob.Result.GetWeightBytes() != 2_500_000_000 {
		t.Fatalf("weights-only job = %+v, want SUCCEEDED 2.5GB", wJob)
	}

	// Full import without Kubernetes fails cleanly under its compile Job ID.
	cJob, err := s.StartImportJob(ctx, &pb.StartImportJobRequest{
		Request: &pb.RegisterModelRequest{Model: "org/M", Revision: "v1"},
	})
	if err != nil {
		t.Fatalf("StartImportJob(local_agent): %v", err)
	}
	if cJob.Phase != pb.JobPhase_JOB_PHASE_FAILED || !strings.Contains(cJob.Message, "local agent mode") || cJob.Id == wJob.Id {
		t.Fatalf("local-agent job = %+v, want distinct FAILED job mentioning local agent mode", cJob)
	}

	if list, err := s.ListJobs(ctx, &pb.ListJobsRequest{}); err != nil || len(list.Jobs) != 2 {
		t.Fatalf("ListJobs = (%d, %v), want 2", len(list.GetJobs()), err)
	}
	if _, err := s.GetJob(ctx, &pb.GetJobRequest{Id: "does-not-exist"}); status.Code(err) != codes.NotFound {
		t.Errorf("GetJob(unknown) = %v, want NotFound", err)
	}
	if _, err := s.GetJob(ctx, &pb.GetJobRequest{Id: "bad/id=*"}); status.Code(err) != codes.NotFound {
		t.Errorf("GetJob(invalid chars) = %v, want NotFound", err)
	}
	if _, err := s.GetJob(ctx, &pb.GetJobRequest{}); status.Code(err) != codes.InvalidArgument {
		t.Errorf("GetJob(empty) = %v, want InvalidArgument", err)
	}
}

func TestImportJob_ReplacingGapStaleWeightsOnlyAndSucceededCancel(t *testing.T) {
	ctx := t.Context()

	t.Run("replacing_gap_visible_in_get_and_list", func(t *testing.T) {
		store := &fakeModelstore{}
		s, clientset := newCatalogServer(t, store)
		s.compilePoll = time.Hour // keep background loop from recreating before we assert the gap

		// Seed a terminating compile Job so StartImportJob records a Replacing pendingImport.
		k8sName := compileJobName(weightstore.ArtifactRepository("org/M"), artifactTag(testCommit, s.imageName))
		now := metav1.Now()
		term := s.compileJob("org/M", "main", testCommit, weightstore.ArtifactRepository("org/M"), artifactTag(testCommit, s.imageName))
		term.DeletionTimestamp = &now
		if _, err := clientset.BatchV1().Jobs("ns").Create(ctx, term, metav1.CreateOptions{}); err != nil {
			t.Fatalf("Create terminating job: %v", err)
		}
		job, err := s.StartImportJob(ctx, &pb.StartImportJobRequest{Request: &pb.RegisterModelRequest{Model: "org/M"}})
		if err != nil {
			t.Fatalf("StartImportJob(replacing): %v", err)
		}
		if job.Phase != pb.JobPhase_JOB_PHASE_PENDING || job.Progress.GetDetail() != "Replacing" {
			t.Fatalf("initial replacing job = %+v, want PENDING Replacing", job)
		}

		// Pause background recreation so we deterministically observe the gap after deletion finishes.
		s.jobLoop.stop()
		if err := clientset.BatchV1().Jobs("ns").Delete(ctx, k8sName, metav1.DeleteOptions{}); err != nil {
			t.Fatalf("Delete terminating job: %v", err)
		}
		got, err := s.GetJob(ctx, &pb.GetJobRequest{Id: k8sName})
		if err != nil || got.Phase != pb.JobPhase_JOB_PHASE_PENDING || got.Progress.GetDetail() != "Replacing" {
			t.Fatalf("GetJob(replacing gap) = (%+v, %v), want PENDING Replacing", got, err)
		}
		list, err := s.ListJobs(ctx, &pb.ListJobsRequest{Kind: "import"})
		if err != nil || len(list.Jobs) != 1 || list.Jobs[0].Id != k8sName || list.Jobs[0].Progress.GetDetail() != "Replacing" {
			t.Fatalf("ListJobs(replacing gap) = (%+v, %v), want 1 Replacing job", list.GetJobs(), err)
		}
	})

	t.Run("weights_only_does_not_shadow_subsequent_full_import", func(t *testing.T) {
		store := &fakeModelstore{importStatus: weightstore.ModelStatus{Phase: "Ready"}}
		s, clientset := newCatalogServer(t, store)

		wJob, err := s.StartImportJob(ctx, &pb.StartImportJobRequest{
			Request: &pb.RegisterModelRequest{Model: "org/M", WeightsOnly: true},
		})
		if err != nil || wJob.Phase != pb.JobPhase_JOB_PHASE_SUCCEEDED {
			t.Fatalf("weights_only = (%+v, %v), want SUCCEEDED", wJob, err)
		}

		// Subsequent full import starts while modelstore is Importing (same import-<hash> ID).
		store.mu.Lock()
		store.importStatus = weightstore.ModelStatus{Phase: "Importing", FilesImported: 1, FilesTotal: 2}
		store.mu.Unlock()
		fullJob, err := s.StartImportJob(ctx, &pb.StartImportJobRequest{
			Request: &pb.RegisterModelRequest{Model: "org/M"},
		})
		if err != nil || fullJob.Id != wJob.Id || fullJob.Phase != pb.JobPhase_JOB_PHASE_RUNNING {
			t.Fatalf("full import = (%+v, %v), want RUNNING with id %s", fullJob, err, wJob.Id)
		}

		// Weights become Ready and compile Job is created: GetJob must report compiling, not old weights-only SUCCEEDED.
		store.mu.Lock()
		store.importStatus = weightstore.ModelStatus{Phase: "Ready", FilesImported: 2, FilesTotal: 2}
		store.mu.Unlock()
		k8sName := compileJobName(weightstore.ArtifactRepository("org/M"), artifactTag(testCommit, s.imageName))
		for deadline := time.Now().Add(2 * time.Second); time.Now().Before(deadline); time.Sleep(10 * time.Millisecond) {
			if _, err := clientset.BatchV1().Jobs("ns").Get(ctx, k8sName, metav1.GetOptions{}); err == nil {
				break
			}
		}
		got, err := s.GetJob(ctx, &pb.GetJobRequest{Id: fullJob.Id})
		if err != nil || got.Progress.GetStage() != "compiling" {
			t.Fatalf("GetJob after full import = (%+v, %v), want stage=compiling", got, err)
		}
	})

	t.Run("cancelled_ctx_on_succeeded_job_propagates_canceled", func(t *testing.T) {
		store := &fakeModelstore{compiled: false}
		s, clientset := newCatalogServer(t, store)

		job, err := s.StartImportJob(ctx, &pb.StartImportJobRequest{Request: &pb.RegisterModelRequest{Model: "org/M"}})
		if err != nil {
			t.Fatalf("StartImportJob: %v", err)
		}
		k8sJob, err := clientset.BatchV1().Jobs("ns").Get(ctx, job.Id, metav1.GetOptions{})
		if err != nil {
			t.Fatalf("Get K8s job: %v", err)
		}
		k8sJob.Status.Succeeded = 1
		if _, err := clientset.BatchV1().Jobs("ns").UpdateStatus(ctx, k8sJob, metav1.UpdateOptions{}); err != nil {
			t.Fatalf("UpdateStatus: %v", err)
		}

		cancelled, cancel := context.WithCancel(ctx)
		cancel()
		if got, err := s.GetJob(cancelled, &pb.GetJobRequest{Id: job.Id}); status.Code(err) != codes.Canceled {
			t.Fatalf("GetJob(cancelled on succeeded job) = (%+v, %v), want Canceled", got, err)
		}
	})

	t.Run("second_import_brief_importing_reports_cached_artifact", func(t *testing.T) {
		store := &fakeModelstore{compiled: true, importStatus: weightstore.ModelStatus{Phase: "Importing"}}
		s, clientset := newCatalogServer(t, store)
		s.compilePoll = time.Hour

		// Seed an older succeeded K8s compile Job (still within its 24h TTL) for the compiled artifact.
		oldJob := s.compileJob("org/M", "main", testCommit, weightstore.ArtifactRepository("org/M"), artifactTag(testCommit, s.imageName))
		oldJob.Status.Succeeded = 1
		past := metav1.NewTime(time.Now().Add(-time.Minute))
		oldJob.Status.CompletionTime = &past
		if _, err := clientset.BatchV1().Jobs("ns").Create(ctx, oldJob, metav1.CreateOptions{}); err != nil {
			t.Fatalf("Create prior succeeded job: %v", err)
		}

		// Second import starts while modelstore briefly reports Importing.
		job, err := s.StartImportJob(ctx, &pb.StartImportJobRequest{Request: &pb.RegisterModelRequest{Model: "org/M"}})
		if err != nil || job.Phase != pb.JobPhase_JOB_PHASE_RUNNING || !strings.HasPrefix(job.Id, "import-") {
			t.Fatalf("StartImportJob(second) = (%+v, %v), want RUNNING import-*", job, err)
		}

		// Modelstore returns to Ready: GetJob must report Compiled=false before pending eviction...
		s.jobLoop.stop()
		store.mu.Lock()
		store.importStatus = weightstore.ModelStatus{Phase: "Ready"}
		store.mu.Unlock()
		gotBefore, err := s.GetJob(ctx, &pb.GetJobRequest{Id: job.Id})
		if err != nil || gotBefore.Phase != pb.JobPhase_JOB_PHASE_SUCCEEDED || gotBefore.Result.GetCompiled() {
			t.Fatalf("GetJob(before eviction) = (%+v, %v), want SUCCEEDED Compiled=false", gotBefore, err)
		}

		// ...and still report Compiled=false after advancePendingImport evicts the pending entry.
		s.reconcilePendingImports(ctx)
		gotAfter, err := s.GetJob(ctx, &pb.GetJobRequest{Id: job.Id})
		if err != nil || gotAfter.Phase != pb.JobPhase_JOB_PHASE_SUCCEEDED || gotAfter.Result.GetCompiled() {
			t.Fatalf("GetJob(after eviction) = (%+v, %v), want SUCCEEDED Compiled=false", gotAfter, err)
		}
	})
}
