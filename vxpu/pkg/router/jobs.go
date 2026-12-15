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
	"crypto/sha256"
	"encoding/hex"
	stderrors "errors"
	"fmt"
	"sort"
	"strings"
	"time"
	"unicode"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

const (
	jobKindImport = "import"

	annotationModel     = "vxpu.gke-labs.dev/model"
	annotationRevision  = "vxpu.gke-labs.dev/revision"
	annotationCommit    = "vxpu.gke-labs.dev/commit"
	annotationArtifact  = "vxpu.gke-labs.dev/artifact"
	annotationJobKind   = "vxpu.gke-labs.dev/job-kind"
	annotationCreatedAt = "vxpu.gke-labs.dev/created-at"
)

// pendingImport holds minimal handoff state while an import waits on modelstore
// weight transfer or replacement of a terminating Kubernetes compile Job. Once
// a Kubernetes compile Job exists, the entry is evicted so Kubernetes is the
// sole source of truth across router replicas and restarts.
type pendingImport struct {
	// id is the deterministic Stage 1 job ID ("import-<hash>") or compile Job name.
	id string
	// model is the Hugging Face repository ID.
	model string
	// revision is the requested branch, tag, or commit.
	revision string
	// storeName is the lowercase modelstore repository name returned by ImportRepo.
	storeName string
	// weightsOnly skips compilation when true.
	weightsOnly bool
	// createdAt records when StartImportJob accepted the operation.
	createdAt time.Time
}

func weightImportJobID(model, revision string) string {
	if revision == "" {
		revision = "main"
	}
	h := sha256.Sum256([]byte(strings.ToLower(model) + "@" + revision))
	return "import-" + hex.EncodeToString(h[:5])
}

// isValidDNS1123Label reports whether s is a valid RFC 1123 DNS label.
func isValidDNS1123Label(s string) bool {
	if len(s) == 0 || len(s) > 63 || s[0] == '-' || s[len(s)-1] == '-' {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-') {
			return false
		}
	}
	return true
}

func (s *Server) jobPollInterval() time.Duration {
	if s.compilePoll > 0 {
		return s.compilePoll
	}
	return 5 * time.Second
}

func (s *Server) ensureJobLoop() {
	s.mu.Lock()
	if s.closed || s.jobLoopCancel != nil {
		wake := s.jobWake
		s.mu.Unlock()
		if wake != nil {
			select {
			case wake <- struct{}{}:
			default:
			}
		}
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	done, wake := make(chan struct{}), make(chan struct{}, 1)
	s.jobLoopCancel, s.jobLoopDone, s.jobWake = cancel, done, wake
	s.mu.Unlock()

	go func() {
		defer close(done)
		ticker := time.NewTicker(s.jobPollInterval())
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-wake:
			case <-ticker.C:
			}
			s.reconcilePendingImports(ctx)
		}
	}()
	select {
	case wake <- struct{}{}:
	default:
	}
}

func (s *Server) stopJobLoop() {
	s.mu.Lock()
	s.closed = true
	cancel, done := s.jobLoopCancel, s.jobLoopDone
	s.mu.Unlock()
	if cancel != nil {
		cancel()
		<-done
	}
}

func (s *Server) reconcilePendingImports(ctx context.Context) {
	s.mu.RLock()
	pending := make([]pendingImport, 0, len(s.pendingImports))
	for _, p := range s.pendingImports {
		pending = append(pending, p)
	}
	s.mu.RUnlock()

	for _, p := range pending {
		if ctx.Err() != nil {
			return
		}
		done, err := s.advancePendingImport(ctx, p)
		if err != nil {
			klog.FromContext(ctx).Error(err, "advancing pending import job", "job_id", p.id, "model", p.model)
			continue
		}
		if done {
			s.mu.Lock()
			delete(s.pendingImports, p.id)
			s.mu.Unlock()
		}
	}
}

func (s *Server) advancePendingImport(ctx context.Context, p pendingImport) (bool, error) {
	ms, err := s.weightStore.GetModelStatus(ctx, p.storeName)
	if err != nil {
		return false, err
	}
	if ms.Phase == "Failed" {
		s.saveLocalJob(newImportJob(p.id, p.model, p.revision, pb.JobPhase_JOB_PHASE_FAILED, "importing", "ModelstoreFailed",
			fmt.Sprintf("modelstore import of %s failed: %s", p.storeName, ms.Message), p.createdAt))
		return true, nil
	}
	if ms.Phase != "Ready" {
		return false, nil
	}
	if p.weightsOnly {
		job, err := s.buildWeightsOnlyResult(ctx, p.id, p.model, p.revision, ms, p.createdAt)
		if err != nil {
			return false, err
		}
		s.saveLocalJob(job)
		return true, nil
	}
	job, handedOff, err := s.startCompileForReadyModel(ctx, p.model, p.revision, p.createdAt, true)
	if err != nil {
		return false, err
	}
	if handedOff && job != nil && job.Phase == pb.JobPhase_JOB_PHASE_SUCCEEDED && !job.GetResult().GetCompiled() {
		cached := proto.CloneOf(job)
		cached.Id = p.id
		attachTransferCounts(cached, ms)
		s.saveLocalJob(cached)
	}
	return handedOff, nil
}

func (s *Server) validateImportRequest(req *pb.RegisterModelRequest) error {
	if req == nil {
		return status.Error(codes.InvalidArgument, "import request is required")
	}
	if req.Model == "" || strings.IndexFunc(req.Model, unicode.IsSpace) >= 0 {
		return status.Errorf(codes.InvalidArgument, "model %q is not a Hugging Face repository id", req.Model)
	}
	if s.weightStore == nil {
		return status.Error(codes.FailedPrecondition, "registering models by name needs modelstore (deploy it, or start the router with --modelstore)")
	}
	for k, v := range req.Plan {
		if strings.TrimSpace(v) == "" {
			return status.Errorf(codes.InvalidArgument, "plan switch %s is empty: leave it out instead", k)
		}
	}
	for _, owned := range routerOwnedSwitches {
		if _, set := req.Plan[owned]; set {
			return status.Errorf(codes.InvalidArgument, "%s is the router's to set (it wires the executors it starts), not a registered plan's", owned)
		}
	}
	if req.PlanFile != nil {
		return status.Error(codes.InvalidArgument, "registering a model with a plan file is not supported yet; pass it with LoadModel instead")
	}
	if err := kernelplan.ValidatePlanGoal(req.Goal); err != nil {
		return status.Errorf(codes.InvalidArgument, "%v", err)
	}
	if req.Goal != planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH {
		return status.Error(codes.InvalidArgument, "registering a model with a non-default goal is not supported yet; pass it with LoadModel instead")
	}
	if req.WeightsOnly && (len(req.Plan) > 0 || req.Golden != nil) {
		return status.Error(codes.InvalidArgument, "weights_only cannot be combined with plan switches or a golden reference")
	}
	if req.Golden != nil && req.Golden.Format != "vxpu-golden/1" {
		return status.Errorf(codes.InvalidArgument, "unknown golden format %q, expected vxpu-golden/1", req.Golden.Format)
	}
	return nil
}

func (s *Server) persistImportMetadata(ctx context.Context, req *pb.RegisterModelRequest) error {
	if len(req.Plan) > 0 {
		if err := s.putPlan(ctx, req.Model, req.Plan); err != nil {
			return status.Errorf(codes.Unavailable, "storing the plan of %s: %v", req.Model, err)
		}
		s.setHints(req.Model, req.Plan, true)
		klog.FromContext(ctx).Info("Stored the model's plan", "model", req.Model, "switches", planSwitches(req.Plan))
	}
	if req.Golden != nil {
		if err := s.putGolden(ctx, req.Model, req.Golden); err != nil {
			return status.Errorf(codes.Unavailable, "storing golden file for %s: %v", req.Model, err)
		}
		klog.FromContext(ctx).Info("Stored the model's golden reference document", "model", req.Model)
	}
	return nil
}

// StartImportJob starts or attaches to an asynchronous model import and compile
// job and returns its current Job snapshot immediately.
func (s *Server) StartImportJob(ctx context.Context, req *pb.StartImportJobRequest) (*pb.Job, error) {
	regReq := req.GetRequest()
	if err := s.validateImportRequest(regReq); err != nil {
		return nil, err
	}
	revision := regReq.Revision
	if revision == "" {
		revision = "main"
	}
	klog.FromContext(ctx).Info("StartImportJob", "model", regReq.Model, "revision", revision, "weights_only", regReq.WeightsOnly)

	storeName, err := s.weightStore.ImportRepo(ctx, regReq.Model, revision)
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "importing %s into modelstore: %v", regReq.Model, err)
	}
	if err := s.persistImportMetadata(ctx, regReq); err != nil {
		return nil, err
	}
	ms, err := s.weightStore.GetModelStatus(ctx, storeName)
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "checking modelstore status for %s: %v", storeName, err)
	}
	now, importID := time.Now().UTC(), weightImportJobID(regReq.Model, revision)
	switch ms.Phase {
	case "Failed":
		job := newImportJob(importID, regReq.Model, revision, pb.JobPhase_JOB_PHASE_FAILED, "importing", "ModelstoreFailed",
			fmt.Sprintf("modelstore import of %s failed: %s", storeName, ms.Message), now)
		s.saveLocalJob(job)
		return job, nil
	case "Ready":
		if regReq.WeightsOnly {
			job, err := s.buildWeightsOnlyResult(ctx, importID, regReq.Model, revision, ms, now)
			if err != nil {
				return nil, err
			}
			s.saveLocalJob(job)
			return job, nil
		}
		job, handedOff, err := s.startCompileForReadyModel(ctx, regReq.Model, revision, now, true)
		if err != nil {
			return nil, err
		}
		if !handedOff {
			s.trackPendingImport(pendingImport{id: job.Id, model: regReq.Model, revision: revision, storeName: storeName, createdAt: now})
		}
		return job, nil
	default:
		s.trackPendingImport(pendingImport{id: importID, model: regReq.Model, revision: revision, storeName: storeName, weightsOnly: regReq.WeightsOnly, createdAt: now})
		return jobFromModelstoreStatus(importID, regReq.Model, revision, ms, now), nil
	}
}

func (s *Server) startCompileForReadyModel(ctx context.Context, model, revision string, createdAt time.Time, replaceFinished bool) (*pb.Job, bool, error) {
	commit, err := s.weightStore.ResolveCommit(ctx, model, revision)
	if err != nil {
		return nil, false, status.Errorf(codes.Internal, "resolving %s@%s: %v", model, revision, err)
	}
	repo := weightstore.ArtifactRepository(model)
	tag := artifactTag(commit, s.runtimeImage())
	artifact, jobID := repo+":"+tag, s.compileJobName(repo, tag)

	exists, err := s.weightStore.ManifestExists(ctx, repo, tag)
	if err != nil {
		return nil, false, status.Errorf(codes.Unavailable, "%v", err)
	}
	if exists {
		job, err := s.buildCachedArtifactJob(ctx, jobID, model, revision, commit, artifact, createdAt)
		if err != nil {
			return nil, false, err
		}
		s.saveLocalJob(job)
		return job, true, nil
	}
	if err := s.checkCanCompile(); err != nil {
		job := newImportJob(jobID, model, revision, pb.JobPhase_JOB_PHASE_FAILED, "compiling", "FailedPrecondition", status.Convert(err).Message(), createdAt)
		s.saveLocalJob(job)
		return job, true, nil
	}
	k8sJob, replacing, err := s.ensureCompileJob(ctx, model, revision, commit, repo, tag, createdAt, replaceFinished)
	if err != nil {
		return nil, false, err
	}
	if replacing {
		job := newImportJob(jobID, model, revision, pb.JobPhase_JOB_PHASE_PENDING, "compiling", "Replacing", fmt.Sprintf("replacing previous compile job %s", jobID), createdAt)
		job.Result.Commit, job.Result.Artifact = commit, artifact
		return job, false, nil
	}
	s.mu.Lock()
	delete(s.localJobs, jobID)
	s.mu.Unlock()
	job, err := s.observeCompileJob(ctx, k8sJob)
	if err != nil {
		return nil, false, err
	}
	return job, true, nil
}

// GetJob returns the latest observed status of one job by ID without mutating state.
func (s *Server) GetJob(ctx context.Context, req *pb.GetJobRequest) (*pb.Job, error) {
	id := strings.TrimSpace(req.GetId())
	if id == "" {
		return nil, status.Error(codes.InvalidArgument, "job id is required")
	}
	if !isValidDNS1123Label(id) {
		return nil, status.Errorf(codes.NotFound, "job %q not found", id)
	}
	if strings.HasPrefix(id, s.compileJobPrefix()) && s.clientset != nil {
		if k8sJob, err := s.getCompileJob(ctx, id); err != nil {
			return nil, err
		} else if k8sJob != nil {
			return s.observeCompileJob(ctx, k8sJob)
		}
		if replacing := s.replacingJobSnapshot(id); replacing != nil {
			return replacing, nil
		}
	}
	if strings.HasPrefix(id, "import-") {
		if job, err := s.observeWeightImportByID(ctx, id); err != nil {
			return nil, err
		} else if job != nil {
			return job, nil
		}
	}
	if local := s.getLocalJob(id); local != nil {
		return local, nil
	}
	return nil, status.Errorf(codes.NotFound, "job %q not found", id)
}

// ListJobs returns active and recent jobs known to the router as a pure read.
func (s *Server) ListJobs(ctx context.Context, req *pb.ListJobsRequest) (*pb.ListJobsResponse, error) {
	kindFilter := strings.TrimSpace(req.GetKind())
	byID := s.snapshotLocalJobs()
	s.mergePendingReplacingJobs(byID)
	if s.weightStore != nil {
		entries, err := s.weightStore.ListModels(ctx)
		if err != nil {
			klog.FromContext(ctx).V(2).Info("Skipping modelstore import discovery in ListJobs", "error", err)
		} else {
			now := time.Now().UTC()
			for _, e := range entries {
				if !weightstore.IsInternalRepository(e.Name) && (e.Status.Phase == "Importing" || e.Status.Phase == "Failed") {
					model, rev := entryModelAndRevision(e)
					id := weightImportJobID(model, rev)
					byID[id] = jobFromModelstoreStatus(id, model, rev, e.Status, now)
				}
			}
		}
	}
	if s.clientset != nil {
		list, err := s.clientset.BatchV1().Jobs(s.namespace).List(ctx, metav1.ListOptions{LabelSelector: s.compileJobListSelector()})
		if err != nil {
			return nil, status.Errorf(codes.Internal, "listing compile jobs: %v", err)
		}
		gen := s.Generation()
		for i := range list.Items {
			if !ownsGenerationLabels(list.Items[i].Labels, gen) {
				continue
			}
			job, err := s.observeCompileJob(ctx, &list.Items[i])
			if err != nil {
				return nil, err
			}
			byID[job.Id] = job
		}
	}
	jobs := make([]*pb.Job, 0, len(byID))
	for _, job := range byID {
		if kindFilter == "" || job.Kind == kindFilter {
			jobs = append(jobs, job)
		}
	}
	sort.Slice(jobs, func(i, j int) bool {
		if jobs[i].CreatedAt != jobs[j].CreatedAt {
			return jobs[i].CreatedAt > jobs[j].CreatedAt
		}
		return jobs[i].Id < jobs[j].Id
	})
	return &pb.ListJobsResponse{Jobs: jobs}, nil
}

func (s *Server) observeWeightImportByID(ctx context.Context, id string) (*pb.Job, error) {
	if s.weightStore == nil {
		return nil, nil
	}
	s.mu.RLock()
	p, ok := s.pendingImports[id]
	s.mu.RUnlock()
	if ok {
		ms, err := s.weightStore.GetModelStatus(ctx, p.storeName)
		if err != nil {
			return nil, status.Errorf(codes.Unavailable, "reading modelstore status for %s: %v", p.storeName, err)
		}
		return s.observeModelstoreEntry(ctx, id, p.model, p.revision, p.weightsOnly, true, ms, p.createdAt)
	}
	entries, err := s.weightStore.ListModels(ctx)
	if err != nil {
		klog.FromContext(ctx).V(2).Info("Skipping modelstore lookup in GetJob", "job_id", id, "error", err)
		return nil, nil
	}
	now := time.Now().UTC()
	for _, entry := range entries {
		if weightstore.IsInternalRepository(entry.Name) {
			continue
		}
		if model, rev := entryModelAndRevision(entry); weightImportJobID(model, rev) == id {
			return s.observeModelstoreEntry(ctx, id, model, rev, false, false, entry.Status, now)
		}
	}
	return nil, nil
}

func (s *Server) observeModelstoreEntry(ctx context.Context, id, model, rev string, weightsOnly, pending bool, ms weightstore.ModelStatus, createdAt time.Time) (*pb.Job, error) {
	if ms.Phase != "Ready" {
		return jobFromModelstoreStatus(id, model, rev, ms, createdAt), nil
	}
	if weightsOnly {
		return s.buildWeightsOnlyResult(ctx, id, model, rev, ms, createdAt)
	}
	if local := s.getLocalJob(id); local != nil && local.Phase == pb.JobPhase_JOB_PHASE_SUCCEEDED && !local.GetResult().GetCompiled() {
		return local, nil
	}
	commit, err := s.weightStore.ResolveCommit(ctx, model, rev)
	if err != nil {
		return jobFromModelstoreStatus(id, model, rev, ms, createdAt), nil
	}
	repo, tag := weightstore.ArtifactRepository(model), artifactTag(commit, s.runtimeImage())
	k8sName := s.compileJobName(repo, tag)
	if pending {
		if job, err := s.cachedArtifactIfPresent(ctx, id, model, rev, commit, repo, tag, ms, createdAt); err != nil || job != nil {
			return job, err
		}
	}
	if s.clientset != nil {
		if k8sJob, err := s.getCompileJob(ctx, k8sName); err != nil {
			return nil, err
		} else if k8sJob != nil && (!pending || !jobFinished(k8sJob)) {
			job, err := s.observeCompileJob(ctx, k8sJob)
			if err != nil {
				return nil, err
			}
			job.Id = id
			attachTransferCounts(job, ms)
			return job, nil
		}
	}
	if !pending {
		if job, err := s.cachedArtifactIfPresent(ctx, id, model, rev, commit, repo, tag, ms, createdAt); err != nil || job != nil {
			return job, err
		}
	}
	if local := s.getLocalJob(k8sName); local != nil {
		local.Id = id
		attachTransferCounts(local, ms)
		return local, nil
	}
	if local := s.getLocalJob(id); local != nil {
		return local, nil
	}
	job := newImportJob(id, model, rev, pb.JobPhase_JOB_PHASE_PENDING, "compiling", "WaitingForCompileJob", "weights imported; waiting for compile job", createdAt)
	job.Result.Commit, job.Result.Artifact = commit, repo+":"+tag
	attachTransferCounts(job, ms)
	return job, nil
}

func (s *Server) cachedArtifactIfPresent(ctx context.Context, id, model, rev, commit, repo, tag string, ms weightstore.ModelStatus, createdAt time.Time) (*pb.Job, error) {
	exists, err := s.weightStore.ManifestExists(ctx, repo, tag)
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "%v", err)
	}
	if !exists {
		return nil, nil
	}
	job, err := s.buildCachedArtifactJob(ctx, id, model, rev, commit, repo+":"+tag, createdAt)
	if err != nil {
		return nil, err
	}
	attachTransferCounts(job, ms)
	return job, nil
}

func (s *Server) ensureCompileJob(ctx context.Context, model, revision, commit, repo, tag string, createdAt time.Time, replaceFinished bool) (*batchv1.Job, bool, error) {
	jobs := s.clientset.BatchV1().Jobs(s.namespace)
	desired := s.compileJob(model, revision, commit, repo, tag)
	if !createdAt.IsZero() {
		desired.Annotations[annotationCreatedAt] = createdAt.UTC().Format(time.RFC3339)
	}
	current, err := jobs.Get(ctx, desired.Name, metav1.GetOptions{})
	if err != nil && !errors.IsNotFound(err) {
		return nil, false, status.Errorf(codes.Internal, "reading compile job %s: %v", desired.Name, err)
	}
	if err == nil {
		if current.DeletionTimestamp != nil {
			return nil, true, nil
		}
		if !jobFinished(current) || !replaceFinished {
			return current, false, nil
		}
		klog.FromContext(ctx).Info("Replacing a finished compile job: the artifact it was for is missing", "job", desired.Name, "succeeded", current.Status.Succeeded)
		bg := metav1.DeletePropagationBackground
		if delErr := jobs.Delete(ctx, desired.Name, metav1.DeleteOptions{PropagationPolicy: &bg}); delErr != nil && !errors.IsNotFound(delErr) {
			return nil, false, status.Errorf(codes.Internal, "deleting finished compile job %s: %v", desired.Name, delErr)
		}
	}
	created, createErr := jobs.Create(ctx, desired, metav1.CreateOptions{})
	if createErr == nil {
		klog.FromContext(ctx).Info("Compiling model", "model", model, "commit", commit, "job", desired.Name, "artifact", repo+":"+tag)
		return created, false, nil
	}
	if !errors.IsAlreadyExists(createErr) {
		return nil, false, status.Errorf(codes.Internal, "creating compile job: %v", createErr)
	}
	if err == nil {
		return nil, true, nil
	}
	current, getErr := jobs.Get(ctx, desired.Name, metav1.GetOptions{})
	if getErr != nil {
		return nil, false, status.Errorf(codes.Internal, "reading compile job %s: %v", desired.Name, getErr)
	}
	return current, current.DeletionTimestamp != nil, nil
}

func (s *Server) getCompileJob(ctx context.Context, name string) (*batchv1.Job, error) {
	job, err := s.clientset.BatchV1().Jobs(s.namespace).Get(ctx, name, metav1.GetOptions{})
	if errors.IsNotFound(err) {
		return nil, nil
	}
	if err != nil {
		return nil, status.Errorf(codes.Internal, "reading compile job %s: %v", name, err)
	}
	if job.Labels["app"] != "vxpu-compile" || !ownsGenerationLabels(job.Labels, s.Generation()) {
		return nil, nil
	}
	return job, nil
}

func (s *Server) buildWeightsOnlyResult(ctx context.Context, id, model, revision string, ms weightstore.ModelStatus, createdAt time.Time) (*pb.Job, error) {
	m, err := s.weightStore.GetManifest(ctx, weightstore.RepositoryName(model), revision)
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "reading imported manifest for %s@%s: %v", model, revision, err)
	}
	commit := m.Annotations[weightstore.AnnotationHubCommit]
	if commit == "" {
		return nil, status.Errorf(codes.Internal, "resolving %s@%s: modelstore manifest has no %s annotation", model, revision, weightstore.AnnotationHubCommit)
	}
	weightSize := max(m.TotalBytes(), ms.BytesImported)
	var artifact string
	if s.runtimeImage() != "" {
		repo, tag := weightstore.ArtifactRepository(model), artifactTag(commit, s.runtimeImage())
		if exists, err := s.weightStore.ManifestExists(ctx, repo, tag); err != nil {
			return nil, status.Errorf(codes.Unavailable, "%v", err)
		} else if exists {
			artifact = repo + ":" + tag
		}
	}
	klog.FromContext(ctx).Info("Imported model weights", "model", model, "revision", revision, "commit", commit, "weight_bytes", weightSize)
	job := newImportJob(id, model, revision, pb.JobPhase_JOB_PHASE_SUCCEEDED, "done", "Ready",
		fmt.Sprintf("imported weights for %s@%s (%s)", model, revision, formatJobBytes(weightSize)), createdAt)
	job.Result.Commit, job.Result.Artifact, job.Result.WeightBytes = commit, artifact, weightSize
	attachTransferCounts(job, ms)
	return job, nil
}

func (s *Server) buildCachedArtifactJob(ctx context.Context, id, model, revision, commit, artifact string, createdAt time.Time) (*pb.Job, error) {
	wb, err := s.artifactWeightBytes(ctx, artifact)
	if err != nil {
		return nil, status.Errorf(codes.Internal, "reading the compiled artifact %s: %v", artifact, err)
	}
	s.recordRegisteredModel(model, commit, artifact)
	klog.FromContext(ctx).Info("Registered model", "model", model, "commit", commit, "artifact", artifact, "compiled", false)
	job := newImportJob(id, model, revision, pb.JobPhase_JOB_PHASE_SUCCEEDED, "done", "Cached", fmt.Sprintf("artifact %s already compiled", artifact), createdAt)
	job.Result.Commit, job.Result.Artifact, job.Result.WeightBytes = commit, artifact, wb
	return job, nil
}

type podObservation struct {
	// podName is the name of the newest compile pod, or empty when none exists yet.
	podName string
	// detail is the short Kubernetes reason or phase surfaced in JobProgress.detail.
	detail string
	// message is the human-readable status or warning line surfaced in Job.message.
	message string
	// warningReason records an actionable waiting or non-zero termination reason.
	warningReason string
	// unschedulableReason holds the scheduler message when the pod cannot be scheduled.
	unschedulableReason string
	// unschedulableExpired reports whether the pod stayed unschedulable past s.compileUnschedulable.
	unschedulableExpired bool
}

func (s *Server) inspectCompilePods(ctx context.Context, k8sJobName string) podObservation {
	if s.clientset == nil {
		return podObservation{detail: "Pending", message: fmt.Sprintf("waiting for compile job %s", k8sJobName)}
	}
	pods, err := s.clientset.CoreV1().Pods(s.namespace).List(ctx, metav1.ListOptions{LabelSelector: "vxpu.gke-labs.dev/compile=" + k8sJobName})
	if err != nil {
		return podObservation{detail: "Pending", message: fmt.Sprintf("reading pods for compile job %s: %v", k8sJobName, err)}
	}
	if len(pods.Items) == 0 {
		return podObservation{detail: "Pending", message: fmt.Sprintf("waiting for compile pod (job %s)", k8sJobName)}
	}
	p := pods.Items[0]
	for _, cand := range pods.Items[1:] {
		if cand.CreationTimestamp.After(p.CreationTimestamp.Time) || (cand.CreationTimestamp.Equal(&p.CreationTimestamp) && cand.Name > p.Name) {
			p = cand
		}
	}
	return s.observePod(p, k8sJobName)
}

func (s *Server) observePod(p corev1.Pod, k8sJobName string) podObservation {
	statuses := append(append([]corev1.ContainerStatus(nil), p.Status.InitContainerStatuses...), p.Status.ContainerStatuses...)
	if obs, ok := observeContainerStatuses(p.Name, k8sJobName, statuses, true); ok {
		return obs
	}
	for _, c := range p.Status.Conditions {
		if c.Type == corev1.PodScheduled && c.Status == corev1.ConditionFalse && c.Reason == corev1.PodReasonUnschedulable {
			return podObservation{
				podName: p.Name, detail: "Unschedulable",
				unschedulableReason:  c.Message,
				unschedulableExpired: !c.LastTransitionTime.IsZero() && time.Since(c.LastTransitionTime.Time) > s.compileUnschedulable,
				message:              fmt.Sprintf("pod %s unschedulable: %s", p.Name, c.Message),
			}
		}
	}
	if obs, ok := observeContainerStatuses(p.Name, k8sJobName, statuses, false); ok {
		return obs
	}
	phase := string(p.Status.Phase)
	if phase == "" {
		phase = "Pending"
	}
	return podObservation{podName: p.Name, detail: phase, message: fmt.Sprintf("compile pod %s is %s (job %s)", p.Name, phase, k8sJobName)}
}

func observeContainerStatuses(podName, k8sJobName string, statuses []corev1.ContainerStatus, warningsOnly bool) (podObservation, bool) {
	for _, cs := range statuses {
		if w := cs.State.Waiting; w != nil && w.Reason != "" {
			isWarn := w.Reason != "ContainerCreating" && w.Reason != "PodInitializing"
			if warningsOnly != isWarn {
				continue
			}
			msg := fmt.Sprintf("compile pod %s: %s", podName, w.Reason)
			if isWarn {
				msg = fmt.Sprintf("pod %s container %s waiting (%s)", podName, cs.Name, w.Reason)
				if m := strings.TrimSpace(w.Message); m != "" {
					msg += ": " + m
				}
			}
			obs := podObservation{podName: podName, detail: w.Reason, message: msg}
			if isWarn {
				obs.warningReason = w.Reason
				if lt := cs.LastTerminationState.Terminated; lt != nil && lt.Reason != "" {
					obs.warningReason = lt.Reason
				}
			}
			return obs, true
		}
		if warningsOnly {
			if t := cs.State.Terminated; t != nil && t.ExitCode != 0 {
				reason := t.Reason
				if reason == "" {
					reason = fmt.Sprintf("ExitCode%d", t.ExitCode)
				}
				msg := fmt.Sprintf("pod %s container %s terminated (%s, exit code %d)", podName, cs.Name, reason, t.ExitCode)
				if m := strings.TrimSpace(t.Message); m != "" {
					msg += ": " + m
				}
				return podObservation{podName: podName, detail: reason, warningReason: reason, message: msg}, true
			}
		} else if cs.State.Running != nil {
			return podObservation{podName: podName, detail: "Running", message: fmt.Sprintf("compile pod %s running (job %s)", podName, k8sJobName)}, true
		}
	}
	return podObservation{}, false
}

func (s *Server) observeCompileJob(ctx context.Context, k8sJob *batchv1.Job) (*pb.Job, error) {
	nowStr := time.Now().UTC().Format(time.RFC3339)
	ann := k8sJob.Annotations
	model, rev := ann[annotationModel], ann[annotationRevision]
	if rev == "" {
		rev = "main"
	}
	kind := ann[annotationJobKind]
	if kind == "" {
		kind = jobKindImport
	}
	target := k8sJob.Name
	if model != "" {
		target = model + "@" + rev
	}
	createdAt := ann[annotationCreatedAt]
	if createdAt == "" && !k8sJob.CreationTimestamp.IsZero() {
		createdAt = k8sJob.CreationTimestamp.UTC().Format(time.RFC3339)
	}
	job := &pb.Job{
		Id: k8sJob.Name, Kind: kind, Target: target, CreatedAt: createdAt, UpdatedAt: nowStr,
		Result: &pb.JobResult{Model: model, Revision: rev, Commit: ann[annotationCommit], Artifact: ann[annotationArtifact]},
	}
	if k8sJob.DeletionTimestamp != nil {
		job.Phase, job.Progress, job.Message = pb.JobPhase_JOB_PHASE_PENDING, &pb.JobProgress{Stage: "compiling", Detail: "Terminating"}, fmt.Sprintf("replacing compile job %s", k8sJob.Name)
		return job, nil
	}
	if k8sJob.Status.Succeeded > 0 {
		return s.observeSucceededCompileJob(ctx, k8sJob, job, nowStr)
	}
	obs := s.inspectCompilePods(ctx, k8sJob.Name)
	if ctx.Err() != nil {
		return nil, status.FromContextError(ctx.Err()).Err()
	}
	if cond, failed := jobFailedCondition(k8sJob); failed {
		return s.observeFailedCompileJob(ctx, k8sJob, cond, obs, job, nowStr), nil
	}
	if obs.unschedulableExpired {
		job.Phase, job.CompletedAt = pb.JobPhase_JOB_PHASE_FAILED, nowStr
		job.Progress = &pb.JobProgress{Stage: "compiling", Detail: "Unschedulable"}
		job.Message = fmt.Sprintf("compiling %s: job %s's pod cannot be scheduled: %s", model, k8sJob.Name, obs.unschedulableReason)
		return job, nil
	}
	job.Phase = pb.JobPhase_JOB_PHASE_RUNNING
	if k8sJob.Status.Active == 0 && obs.podName == "" {
		job.Phase = pb.JobPhase_JOB_PHASE_PENDING
	}
	job.Progress, job.Message = &pb.JobProgress{Stage: "compiling", Detail: obs.detail}, obs.message
	return job, nil
}

func (s *Server) observeSucceededCompileJob(ctx context.Context, k8sJob *batchv1.Job, job *pb.Job, nowStr string) (*pb.Job, error) {
	completedAt := nowStr
	if k8sJob.Status.CompletionTime != nil && !k8sJob.Status.CompletionTime.IsZero() {
		completedAt = k8sJob.Status.CompletionTime.UTC().Format(time.RFC3339)
	}
	artifact := job.Result.GetArtifact()
	if s.weightStore != nil && artifact != "" {
		wb, err := s.artifactWeightBytes(ctx, artifact)
		if err != nil {
			if ctx.Err() != nil || stderrors.Is(err, context.Canceled) || stderrors.Is(err, context.DeadlineExceeded) {
				ctxErr := ctx.Err()
				if ctxErr == nil {
					ctxErr = err
				}
				return nil, status.FromContextError(ctxErr).Err()
			}
			job.Phase, job.CompletedAt = pb.JobPhase_JOB_PHASE_FAILED, completedAt
			job.Progress = &pb.JobProgress{Stage: "compiling", Detail: "Failed"}
			job.Message = fmt.Sprintf("reading the compiled artifact %s: %v", artifact, err)
			return job, nil
		}
		job.Result.WeightBytes = wb
		s.recordRegisteredModel(job.Result.GetModel(), job.Result.GetCommit(), artifact)
	}
	job.Phase, job.CompletedAt, job.Result.Compiled = pb.JobPhase_JOB_PHASE_SUCCEEDED, completedAt, true
	job.Progress, job.Message = &pb.JobProgress{Stage: "done", Detail: "Succeeded"}, fmt.Sprintf("compiled %s (%s)", job.Target, artifact)
	return job, nil
}

func (s *Server) observeFailedCompileJob(ctx context.Context, k8sJob *batchv1.Job, cond batchv1.JobCondition, obs podObservation, job *pb.Job, nowStr string) *pb.Job {
	detail := cond.Reason
	if obs.warningReason != "" {
		detail = obs.warningReason
	}
	logTail := s.compileLogTail(ctx, k8sJob.Name, 20)
	if obs.warningReason != "" && !strings.Contains(logTail, obs.warningReason) {
		logTail = obs.message + "; " + logTail
	}
	completedAt := nowStr
	if failedAt := jobFailedAt(k8sJob, cond); !failedAt.IsZero() {
		completedAt = failedAt.UTC().Format(time.RFC3339)
	}
	job.Phase, job.CompletedAt = pb.JobPhase_JOB_PHASE_FAILED, completedAt
	job.Progress = &pb.JobProgress{Stage: "compiling", Detail: detail}
	job.Message = fmt.Sprintf("compiling %s failed (job %s: %s): %s", job.Result.GetModel(), k8sJob.Name, cond.Reason, logTail)
	return job
}

func jobFromModelstoreStatus(id, model, rev string, ms weightstore.ModelStatus, createdAt time.Time) *pb.Job {
	if ms.Phase == "Failed" {
		return newImportJob(id, model, rev, pb.JobPhase_JOB_PHASE_FAILED, "importing", "ModelstoreFailed",
			fmt.Sprintf("modelstore import of %s failed: %s", weightstore.RepositoryName(model), ms.Message), createdAt)
	}
	detail := ms.Phase
	if detail == "" {
		detail = "Importing"
	}
	msg := "importing weights into modelstore"
	if ms.FilesTotal > 0 {
		msg = fmt.Sprintf("importing weights into modelstore (%d/%d files, %s)", ms.FilesImported, ms.FilesTotal, formatJobBytes(ms.BytesImported))
	} else if ms.BytesImported > 0 {
		msg = fmt.Sprintf("importing weights into modelstore (%s)", formatJobBytes(ms.BytesImported))
	}
	job := newImportJob(id, model, rev, pb.JobPhase_JOB_PHASE_RUNNING, "importing", detail, msg, createdAt)
	attachTransferCounts(job, ms)
	return job
}

func newImportJob(id, model, rev string, phase pb.JobPhase, stage, detail, msg string, createdAt time.Time) *pb.Job {
	nowStr := time.Now().UTC().Format(time.RFC3339)
	job := &pb.Job{
		Id: id, Kind: jobKindImport, Target: model + "@" + rev, Phase: phase,
		Progress: &pb.JobProgress{Stage: stage, Detail: detail}, Message: msg,
		CreatedAt: createdAt.UTC().Format(time.RFC3339), UpdatedAt: nowStr,
		Result: &pb.JobResult{Model: model, Revision: rev},
	}
	if phase == pb.JobPhase_JOB_PHASE_SUCCEEDED || phase == pb.JobPhase_JOB_PHASE_FAILED {
		job.CompletedAt = nowStr
	}
	return job
}

func jobFailureError(job *pb.Job) error {
	switch job.GetProgress().GetDetail() {
	case "Unschedulable":
		return status.Error(codes.ResourceExhausted, job.GetMessage())
	case "FailedPrecondition":
		return status.Error(codes.FailedPrecondition, job.GetMessage())
	case "ModelstoreFailed":
		return status.Error(codes.Unavailable, job.GetMessage())
	default:
		return status.Error(codes.Internal, job.GetMessage())
	}
}

func (s *Server) trackPendingImport(p pendingImport) {
	s.mu.Lock()
	if s.pendingImports == nil {
		s.pendingImports = make(map[string]pendingImport)
	}
	s.pendingImports[p.id] = p
	delete(s.localJobs, p.id)
	s.mu.Unlock()
	s.ensureJobLoop()
}

func (s *Server) replacingJobSnapshot(id string) *pb.Job {
	s.mu.RLock()
	p, ok := s.pendingImports[id]
	s.mu.RUnlock()
	if !ok {
		return nil
	}
	return newImportJob(id, p.model, p.revision, pb.JobPhase_JOB_PHASE_PENDING, "compiling", "Replacing",
		fmt.Sprintf("replacing previous compile job %s", id), p.createdAt)
}

func (s *Server) mergePendingReplacingJobs(byID map[string]*pb.Job) {
	prefix := s.compileJobPrefix()
	s.mu.RLock()
	defer s.mu.RUnlock()
	for id, p := range s.pendingImports {
		if strings.HasPrefix(id, prefix) {
			byID[id] = newImportJob(id, p.model, p.revision, pb.JobPhase_JOB_PHASE_PENDING, "compiling", "Replacing",
				fmt.Sprintf("replacing previous compile job %s", id), p.createdAt)
		}
	}
}

func (s *Server) saveLocalJob(job *pb.Job) {
	s.mu.Lock()
	if s.localJobs == nil {
		s.localJobs = make(map[string]*pb.Job)
	}
	s.localJobs[job.Id] = proto.CloneOf(job)
	s.mu.Unlock()
}

func (s *Server) getLocalJob(id string) *pb.Job {
	s.mu.RLock()
	job := s.localJobs[id]
	s.mu.RUnlock()
	if job == nil {
		return nil
	}
	return proto.CloneOf(job)
}

func (s *Server) snapshotLocalJobs() map[string]*pb.Job {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make(map[string]*pb.Job, len(s.localJobs))
	for id, job := range s.localJobs {
		out[id] = proto.CloneOf(job)
	}
	return out
}

func (s *Server) recordRegisteredModel(model, commit, artifact string) {
	if model == "" || artifact == "" {
		return
	}
	s.mu.Lock()
	if s.registeredModels == nil {
		s.registeredModels = make(map[string]modelRef)
	}
	s.registeredModels[model] = modelRef{Model: model, Commit: commit, Artifact: artifact}
	s.mu.Unlock()
}

func (s *Server) artifactWeightBytes(ctx context.Context, artifact string) (int64, error) {
	repo, tag, err := weightstore.ParseArtifactRef(artifact)
	if err != nil {
		return 0, err
	}
	manifest, err := s.weightStore.FetchFile(ctx, repo, tag, "manifest.json")
	if err != nil {
		return 0, err
	}
	return weightBytes(string(manifest))
}

func entryModelAndRevision(entry weightstore.ModelEntry) (string, string) {
	model, rev := entry.Status.Repo, entry.Status.Revision
	if model == "" {
		model = entry.Name
	}
	if rev == "" {
		rev = "main"
	}
	return model, rev
}

func attachTransferCounts(job *pb.Job, ms weightstore.ModelStatus) {
	if job.Progress == nil || (ms.FilesTotal == 0 && ms.BytesImported == 0) {
		return
	}
	job.Progress.FilesCompleted, job.Progress.FilesTotal, job.Progress.BytesCompleted = int32(ms.FilesImported), int32(ms.FilesTotal), ms.BytesImported
}

func formatJobBytes(b int64) string {
	switch {
	case b >= 1e9:
		return fmt.Sprintf("%.1f GB", float64(b)/1e9)
	case b >= 1e6:
		return fmt.Sprintf("%.1f MB", float64(b)/1e6)
	case b >= 1e3:
		return fmt.Sprintf("%.1f KB", float64(b)/1e3)
	default:
		return fmt.Sprintf("%d B", b)
	}
}
