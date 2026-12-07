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
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	stderrors "errors"
	"fmt"
	"regexp"
	"sort"
	"strings"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

// The model catalog (#357): models served by name.
//
// RegisterModel imports a model's weights into modelstore and compiles
// it for the router's executor image: a Kubernetes Job runs the executor
// image's `python -m vxpu.compile`, which exports the artifact (reading
// the model through modelstore's Hub API, never the weights) and pushes
// it to modelstore as vxpu-artifacts/<model>:<tag>. The tag names the
// commit and the executor image, so it is the catalog entry: whether a
// model is registered for this engine is whether the tag exists, and the
// catalog lives in modelstore, not in the router. NewSession with a model
// name resolves the tag, fetches the artifact from modelstore and loads
// it (on an external executor when the router has one, else on an
// executor pod), once; later sessions reuse it. When weights exist in
// modelstore without a compiled artifact for the current executor image,
// loadByName reads or creates the deterministic compile Job in Kubernetes
// and returns a retryable loading status until the artifact appears or
// the Job fails.

// compileMaxCacheLen is the KV cache length artifacts are compiled for.
const compileMaxCacheLen = 1024

// defaultCompileFailureTTL is the duration for which loadByName reports a
// failed compile Job before replacing it.
const defaultCompileFailureTTL = time.Minute

var tagUnsafe = regexp.MustCompile(`[^A-Za-z0-9._-]`)

// artifactTag is the catalog entry for a model commit compiled by an
// executor image: the commit's first 12 characters and imageKey, as a
// valid registry tag.
func artifactTag(commit, image string) string {
	short := commit
	if len(short) > 12 {
		short = short[:12]
	}
	tag := tagUnsafe.ReplaceAllString(short+"_"+imageKey(image), "-")
	if len(tag) > 128 {
		tag = tag[:128]
	}
	return tag
}

// imageKey names the executor image in the catalog: the first 12 hex
// digits of its digest when the reference has one, else its repository's
// last path element and tag ("vxpu-executor-v34"). Only a digest names
// fixed contents: a tag such as :latest that is rebuilt keeps its key, so
// artifacts compiled by the previous build are reused (the router warns
// at startup when the image is not pinned by digest).
func imageKey(image string) string {
	if i := strings.LastIndex(image, "@sha256:"); i >= 0 {
		digest := image[i+len("@sha256:"):]
		if len(digest) > 12 {
			digest = digest[:12]
		}
		return digest
	}
	repo, tag := image, "latest"
	if i := strings.LastIndex(image, ":"); i > strings.LastIndex(image, "/") {
		repo, tag = image[:i], image[i+1:]
	}
	return repo[strings.LastIndex(repo, "/")+1:] + "-" + tag
}

// PinnedByDigest reports whether an image reference names a digest.
func PinnedByDigest(image string) bool {
	return strings.Contains(image, "@sha256:")
}

// defaultCompileResources: export runs on the meta device, so a compile
// needs little; the request fits a single kind node, and the limit lets a
// large model's export (real buffers such as rotary tables) burst.
func defaultCompileResources() corev1.ResourceRequirements {
	return corev1.ResourceRequirements{
		Requests: corev1.ResourceList{corev1.ResourceCPU: resource.MustParse("500m"), corev1.ResourceMemory: resource.MustParse("2Gi")},
		Limits:   corev1.ResourceList{corev1.ResourceMemory: resource.MustParse("32Gi")},
	}
}

// RegisterModel makes a model servable by name. See the file comment.
func (s *Server) RegisterModel(ctx context.Context, req *pb.RegisterModelRequest) (*pb.RegisterModelResponse, error) {
	log := klog.FromContext(ctx)
	if req.Model == "" || strings.ContainsAny(req.Model, " \t\n") {
		return nil, status.Errorf(codes.InvalidArgument, "model %q is not a Hugging Face repository id", req.Model)
	}
	if s.weightStore == nil {
		return nil, status.Error(codes.FailedPrecondition, "registering models by name needs modelstore (deploy it, or start the router with --modelstore)")
	}
	for k, v := range req.Plan { // every load would refuse it: say so now, before anything is imported
		if strings.TrimSpace(v) == "" {
			return nil, status.Errorf(codes.InvalidArgument, "plan switch %s is empty: leave it out instead", k)
		}
	}
	revision := req.Revision
	if revision == "" {
		revision = "main"
	}
	log.Info("RegisterModel", "model", req.Model, "revision", revision)
	for _, owned := range routerOwnedSwitches {
		if _, set := req.Plan[owned]; set {
			return nil, status.Errorf(codes.InvalidArgument, "%s is the router's to set (it wires the executors it starts), not a registered plan's", owned)
		}
	}
	if req.PlanFile != nil {
		return nil, status.Error(codes.InvalidArgument, "registering a model with a plan file is not supported yet; pass it with LoadModel instead")
	}
	if err := kernelplan.ValidatePlanGoal(req.Goal); err != nil {
		return nil, status.Errorf(codes.InvalidArgument, "%v", err)
	}
	if req.Goal != planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH {
		return nil, status.Error(codes.InvalidArgument, "registering a model with a non-default goal is not supported yet; pass it with LoadModel instead")
	}
	if req.WeightsOnly && (len(req.Plan) > 0 || req.Golden != nil) {
		return nil, status.Error(codes.InvalidArgument, "weights_only cannot be combined with plan switches or a golden reference")
	}

	// The weights first (quick when modelstore already has them): export
	// reads the model's config and headers from modelstore, and
	// executors read the weights from it (or its bucket).
	name, err := s.weightStore.ImportRepo(ctx, req.Model, revision)
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "importing %s into modelstore: %v", req.Model, err)
	}
	importStatus, err := s.weightStore.WaitForImport(ctx, name, 5*time.Second)
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "%v", err)
	}
	repo := weightstore.ArtifactRepository(req.Model)
	if req.WeightsOnly {
		m, err := s.weightStore.GetManifest(ctx, weightstore.RepositoryName(req.Model), revision)
		if err != nil {
			return nil, status.Errorf(codes.Unavailable, "reading imported manifest for %s@%s: %v", req.Model, revision, err)
		}
		commit := m.Annotations[weightstore.AnnotationHubCommit]
		if commit == "" {
			return nil, status.Errorf(codes.Internal, "resolving %s@%s: modelstore manifest has no %s annotation", req.Model, revision, weightstore.AnnotationHubCommit)
		}
		weightSize := importStatus.BytesImported
		if total := m.TotalBytes(); total > 0 {
			weightSize = total
		}
		resp := &pb.RegisterModelResponse{
			Model:       req.Model,
			Revision:    revision,
			Commit:      commit,
			WeightBytes: weightSize,
		}
		if s.imageName != "" {
			tag := artifactTag(commit, s.imageName)
			exists, err := s.weightStore.ManifestExists(ctx, repo, tag)
			if err != nil {
				return nil, status.Errorf(codes.Unavailable, "%v", err)
			}
			if exists {
				resp.Artifact = repo + ":" + tag
			}
		}
		log.Info("Imported model weights", "model", req.Model, "revision", revision, "commit", commit, "weight_bytes", resp.WeightBytes)
		return resp, nil
	}
	commit, err := s.weightStore.ResolveCommit(ctx, req.Model, revision)
	if err != nil {
		return nil, status.Errorf(codes.Internal, "resolving %s@%s: %v", req.Model, revision, err)
	}
	tag := artifactTag(commit, s.imageName)
	if len(req.Plan) > 0 {
		if err := s.putPlan(ctx, req.Model, req.Plan); err != nil {
			return nil, status.Errorf(codes.Unavailable, "storing the plan of %s: %v", req.Model, err)
		}
		// the next session loads it under the new plan (loadByName
		// compares it with the one a loaded tag was loaded under)
		s.setHints(req.Model, req.Plan, true)
		log.Info("Stored the model's plan", "model", req.Model, "switches", planSwitches(req.Plan))
	}
	if req.Golden != nil {
		if req.Golden.Format != "vxpu-golden/1" {
			return nil, status.Errorf(codes.InvalidArgument, "unknown golden format %q, expected vxpu-golden/1", req.Golden.Format)
		}
		if err := s.putGolden(ctx, req.Model, req.Golden); err != nil {
			return nil, status.Errorf(codes.Unavailable, "storing golden file for %s: %v", req.Model, err)
		}
		log.Info("Stored the model's golden reference document", "model", req.Model)
	}
	resp := &pb.RegisterModelResponse{Model: req.Model, Revision: revision, Commit: commit, Artifact: repo + ":" + tag}

	exists, err := s.weightStore.ManifestExists(ctx, repo, tag)
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "%v", err)
	}
	if !exists {
		// A compile outlives an impatient client: a retry attaches to it.
		if _, err := s.flights.Do(ctx, "compile/"+repo+":"+tag, func() (string, bool, error) {
			err := s.runCompileJob(context.WithoutCancel(ctx), req.Model, commit, repo, tag)
			return "", false, err
		}); err != nil {
			if stderrors.Is(err, context.Canceled) || stderrors.Is(err, context.DeadlineExceeded) {
				return nil, status.FromContextError(err).Err()
			}
			return nil, err
		}
		resp.Compiled = true
	}
	manifest, err := s.weightStore.FetchFile(ctx, repo, tag, "manifest.json")
	if err != nil {
		return nil, status.Errorf(codes.Internal, "reading the compiled artifact: %v", err)
	}
	if resp.WeightBytes, err = weightBytes(string(manifest)); err != nil {
		return nil, status.Errorf(codes.Internal, "compiled artifact %s: %v", resp.Artifact, err)
	}
	log.Info("Registered model", "model", req.Model, "commit", commit, "artifact", resp.Artifact, "compiled", resp.Compiled)

	s.mu.Lock()
	if s.registeredModels == nil {
		s.registeredModels = make(map[string]modelRef)
	}
	s.registeredModels[req.Model] = modelRef{Model: req.Model, Commit: commit, Artifact: repo + ":" + tag}
	s.mu.Unlock()

	return resp, nil
}

// ListModels returns every model known to the router, combining modelstore's
// imported repositories and compiled artifacts with the router's loaded and
// serving executor instances.
func (s *Server) ListModels(ctx context.Context, _ *pb.ListModelsRequest) (*pb.ListModelsResponse, error) {
	type modelKey struct {
		lowerModel string
		revision   string
	}
	var models []*pb.ModelInfo
	byRevKey := map[modelKey]*pb.ModelInfo{}
	byArtifact := map[string]*pb.ModelInfo{}
	byModel := map[string][]*pb.ModelInfo{}

	registerEntry := func(info *pb.ModelInfo, trackRevision bool) {
		models = append(models, info)
		lower := strings.ToLower(info.Model)
		if trackRevision {
			byRevKey[modelKey{lowerModel: lower, revision: info.Revision}] = info
		}
		if info.Artifact != "" {
			byArtifact[info.Artifact] = info
		}
		byModel[lower] = append(byModel[lower], info)
	}

	if s.weightStore != nil {
		entries, err := s.weightStore.ListModels(ctx)
		if err != nil {
			return nil, status.Errorf(codes.Unavailable, "listing models from modelstore: %v", err)
		}
		artifactTags := map[string]map[string]bool{}
		for _, entry := range entries {
			if strings.HasPrefix(entry.Name, "vxpu-artifacts/") {
				set := make(map[string]bool, len(entry.Tags))
				for _, tag := range entry.Tags {
					set[tag] = true
				}
				artifactTags[entry.Name] = set
			}
		}

		for _, entry := range entries {
			if weightstore.IsInternalRepository(entry.Name) {
				continue
			}
			tags := append([]string(nil), entry.Tags...)
			// Visit named revisions (such as "main") before commit-hex tags so
			// commit-only aliases deduplicate against their named revision.
			sort.Slice(tags, func(i, j int) bool {
				ci, cj := isHexLike(tags[i]), isHexLike(tags[j])
				if ci != cj {
					return !ci
				}
				return tags[i] < tags[j]
			})

			seenCommit := map[string]bool{}
			for _, tag := range tags {
				m, err := s.weightStore.GetManifest(ctx, entry.Name, tag)
				if stderrors.Is(err, weightstore.ErrNotFound) {
					continue
				}
				if err != nil {
					return nil, status.Errorf(codes.Unavailable, "reading modelstore manifest %s:%s: %v", entry.Name, tag, err)
				}
				repo := m.Annotations[weightstore.AnnotationHubRepo]
				if repo == "" {
					repo = entry.Name
				}
				commit := m.Annotations[weightstore.AnnotationHubCommit]
				rev := m.Annotations[weightstore.AnnotationHubRevision]
				if rev == "" {
					rev = tag
				}
				if commit != "" && tag == commit && seenCommit[strings.ToLower(repo)+"@"+commit] {
					continue
				}
				if commit != "" {
					seenCommit[strings.ToLower(repo)+"@"+commit] = true
				}
				k := modelKey{lowerModel: strings.ToLower(repo), revision: rev}
				if _, exists := byRevKey[k]; exists {
					continue
				}

				compiled, artifact, err := s.checkCompiledArtifact(ctx, repo, commit, artifactTags)
				if err != nil {
					return nil, status.Errorf(codes.Unavailable, "checking compiled artifact for %s: %v", repo, err)
				}
				importPhase := "Ready"
				if entry.Status.Phase != "" && entry.Status.Phase != "Ready" && (entry.Status.Revision == "" || entry.Status.Revision == rev) {
					importPhase = entry.Status.Phase
				}
				registerEntry(&pb.ModelInfo{
					Model:           repo,
					Revision:        rev,
					Commit:          commit,
					WeightsImported: true,
					ImportPhase:     importPhase,
					Compiled:        compiled,
					Artifact:        artifact,
					WeightBytes:     m.TotalBytes(),
					Phase:           pb.InstancePhase_INSTANCE_PHASE_NOT_LOADED,
				}, true)
			}

			// Surface in-progress or failed imports that do not yet have a stored manifest tag.
			if entry.Status.Phase != "" && entry.Status.Phase != "Ready" {
				repo := entry.Status.Repo
				if repo == "" {
					repo = entry.Name
				}
				rev := entry.Status.Revision
				if rev == "" {
					rev = "main"
				}
				k := modelKey{lowerModel: strings.ToLower(repo), revision: rev}
				if _, exists := byRevKey[k]; !exists {
					registerEntry(&pb.ModelInfo{
						Model:           repo,
						Revision:        rev,
						WeightsImported: false,
						ImportPhase:     entry.Status.Phase,
						WeightBytes:     entry.Status.BytesImported,
						Phase:           pb.InstancePhase_INSTANCE_PHASE_NOT_LOADED,
					}, true)
				}
			}
		}
	}

	routerStatus := s.routerStatus(ctx)
	compatible := func(m *pb.ModelInfo, commit, artifact string) bool {
		if commit != "" && m.Commit != "" && m.Commit != commit {
			return false
		}
		if artifact != "" && m.Artifact != "" && m.Artifact != artifact {
			return false
		}
		if artifact != "" && m.Artifact == "" && m.WeightsImported && !m.Compiled {
			if s.imageName != "" || commit == "" || m.Commit != commit {
				return false
			}
		}
		return true
	}
	findOrAdd := func(model, commit, artifact string) *pb.ModelInfo {
		if artifact != "" {
			if info, ok := byArtifact[artifact]; ok {
				return info
			}
		}
		lower := strings.ToLower(model)
		if matches := byModel[lower]; len(matches) > 0 {
			if commit != "" {
				for _, m := range matches {
					if m.Commit == commit && compatible(m, commit, artifact) {
						return m
					}
				}
			}
			var candidates []*pb.ModelInfo
			for _, m := range matches {
				if compatible(m, commit, artifact) {
					candidates = append(candidates, m)
				}
			}
			if len(candidates) == 1 {
				return candidates[0]
			}
			for _, m := range candidates {
				if m.Revision == "main" {
					return m
				}
			}
			if len(candidates) > 0 {
				return candidates[0]
			}
		}
		if model == "" {
			return nil
		}
		info := &pb.ModelInfo{
			Model:    model,
			Commit:   commit,
			Compiled: artifact != "",
			Artifact: artifact,
			Phase:    pb.InstancePhase_INSTANCE_PHASE_NOT_LOADED,
		}
		registerEntry(info, false)
		return info
	}

	for _, fm := range routerStatus.GetModels() {
		info := findOrAdd(fm.GetModel(), fm.GetCommit(), fm.GetArtifact())
		if info == nil {
			continue
		}
		if info.Commit == "" && fm.GetCommit() != "" {
			info.Commit = fm.GetCommit()
		}
		if info.Artifact == "" && fm.GetArtifact() != "" {
			info.Artifact = fm.GetArtifact()
			info.Compiled = true
			byArtifact[info.Artifact] = info
		}
	}
	for _, inst := range routerStatus.GetInstances() {
		info := findOrAdd(inst.GetModel(), "", inst.GetArtifact())
		if info == nil {
			continue
		}
		info.ActiveExecutors++
		if inst.GetPhase() == pb.InstancePhase_INSTANCE_PHASE_PASSED {
			info.ServingExecutors++
		}
		info.Phase = mergeModelInstancePhase(info.Phase, inst.GetPhase())
	}

	sort.Slice(models, func(i, j int) bool {
		li, lj := strings.ToLower(models[i].Model), strings.ToLower(models[j].Model)
		if li != lj {
			return li < lj
		}
		if models[i].Model != models[j].Model {
			return models[i].Model < models[j].Model
		}
		if models[i].Revision != models[j].Revision {
			return models[i].Revision < models[j].Revision
		}
		if models[i].Commit != models[j].Commit {
			return models[i].Commit < models[j].Commit
		}
		return models[i].Artifact < models[j].Artifact
	})
	return &pb.ListModelsResponse{Models: models}, nil
}

func (s *Server) checkCompiledArtifact(ctx context.Context, repo, commit string, artifactTags map[string]map[string]bool) (bool, string, error) {
	if commit == "" || s.imageName == "" {
		return false, "", nil
	}
	artRepo := weightstore.ArtifactRepository(repo)
	tag := artifactTag(commit, s.imageName)
	if tags, ok := artifactTags[artRepo]; ok {
		if tags[tag] {
			return true, artRepo + ":" + tag, nil
		}
		return false, "", nil
	}
	exists, err := s.weightStore.ManifestExists(ctx, artRepo, tag)
	if err != nil {
		return false, "", err
	}
	if exists {
		return true, artRepo + ":" + tag, nil
	}
	return false, "", nil
}

func isHexLike(s string) bool {
	if len(s) < 7 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}

func instancePhasePriority(p pb.InstancePhase) int {
	switch p {
	case pb.InstancePhase_INSTANCE_PHASE_PASSED:
		return 6
	case pb.InstancePhase_INSTANCE_PHASE_CHECKING:
		return 5
	case pb.InstancePhase_INSTANCE_PHASE_LOADING:
		return 4
	case pb.InstancePhase_INSTANCE_PHASE_FAILED:
		return 3
	case pb.InstancePhase_INSTANCE_PHASE_REFUSED:
		return 2
	case pb.InstancePhase_INSTANCE_PHASE_NOT_LOADED:
		return 1
	default:
		return 0
	}
}

func mergeModelInstancePhase(cur, next pb.InstancePhase) pb.InstancePhase {
	if instancePhasePriority(next) > instancePhasePriority(cur) {
		return next
	}
	return cur
}

func (s *Server) checkCanCompile() error {
	if s.clientset == nil {
		return status.Error(codes.FailedPrecondition, "compiling models requires a Kubernetes cluster; router is running in local agent mode")
	}
	if s.imageName == "" {
		return status.Error(codes.FailedPrecondition, "compiling models requires an executor image (--image or VXPU_EXECUTOR_IMAGE)")
	}
	return nil
}

func (s *Server) compileFailureBackoff() time.Duration {
	if s.compileFailureTTL > 0 {
		return s.compileFailureTTL
	}
	return defaultCompileFailureTTL
}

func compilingStatus(model, revision, imageName string) error {
	return status.Errorf(codes.FailedPrecondition, "model %s@%s is still loading (compiling artifact for executor image %s)", model, revision, imageName)
}

// compileJob builds the Kubernetes Job that runs vxpu.compile for model@commit.
func (s *Server) compileJob(model, commit, repo, tag string) *batchv1.Job {
	name := compileJobName(repo, tag)
	backoff, deadline, ttl := int32(1), int64(3600), int32(86400)
	return &batchv1.Job{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: s.namespace,
			Labels:    map[string]string{"app": "vxpu-compile"},
			Annotations: map[string]string{
				"vxpu.gke-labs.dev/model":    model,
				"vxpu.gke-labs.dev/commit":   commit,
				"vxpu.gke-labs.dev/artifact": repo + ":" + tag,
				"vxpu.gke-labs.dev/image":    s.imageName,
			},
		},
		Spec: batchv1.JobSpec{
			BackoffLimit:            &backoff,
			ActiveDeadlineSeconds:   &deadline,
			TTLSecondsAfterFinished: &ttl,
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: map[string]string{"app": "vxpu-compile", "vxpu.gke-labs.dev/compile": name}},
				Spec: corev1.PodSpec{
					RestartPolicy: corev1.RestartPolicyNever,
					Containers: []corev1.Container{{
						Name:    "compile",
						Image:   s.imageName,
						Command: []string{"python", "-m", "vxpu.compile"},
						Args: []string{model, "--modelstore", s.weightStore.URL(), "--tag", tag, "--revision", commit,
							"--max-cache-len", fmt.Sprint(compileMaxCacheLen)},
						Resources: s.compileResources,
					}},
				},
			},
		},
	}
}

// jobFailedCondition returns the JobFailed condition when the Job has failed.
func jobFailedCondition(job *batchv1.Job) (batchv1.JobCondition, bool) {
	for _, cond := range job.Status.Conditions {
		if cond.Type == batchv1.JobFailed && cond.Status == corev1.ConditionTrue {
			return cond, true
		}
	}
	return batchv1.JobCondition{}, false
}

// jobFailedAt returns when a failed compile Job reached its failed condition,
// falling back to LastProbeTime and then CreationTimestamp if unset.
func jobFailedAt(job *batchv1.Job, cond batchv1.JobCondition) time.Time {
	if !cond.LastTransitionTime.IsZero() {
		return cond.LastTransitionTime.Time
	}
	if !cond.LastProbeTime.IsZero() {
		return cond.LastProbeTime.Time
	}
	return job.CreationTimestamp.Time
}

// replaceCompileJob deletes a finished compile Job and creates a fresh one
// without sleeping in the request handler. If deletion is still completing,
// AlreadyExists returns compilingStatus so the next client poll creates it.
func (s *Server) replaceCompileJob(ctx context.Context, model, revision, commit, repo, tag string) error {
	name := compileJobName(repo, tag)
	jobs := s.clientset.BatchV1().Jobs(s.namespace)
	background := metav1.DeletePropagationBackground
	if err := jobs.Delete(ctx, name, metav1.DeleteOptions{PropagationPolicy: &background}); err != nil && !errors.IsNotFound(err) {
		return status.Errorf(codes.Internal, "deleting finished compile job %s: %v", name, err)
	}
	if _, err := jobs.Create(ctx, s.compileJob(model, commit, repo, tag), metav1.CreateOptions{}); err != nil && !errors.IsAlreadyExists(err) {
		return status.Errorf(codes.Internal, "creating compile job %s: %v", name, err)
	}
	return compilingStatus(model, revision, s.imageName)
}

// ensureAutoCompile observes or creates the deterministic Kubernetes compile
// Job for a model whose weights exist in modelstore without an artifact for
// the current executor image. It reads Kubernetes state fresh on each call
// without spawning background goroutines or sleeping.
func (s *Server) ensureAutoCompile(ctx context.Context, model, revision, commit, repo, tag string) error {
	if err := s.checkCanCompile(); err != nil {
		return err
	}
	log := klog.FromContext(ctx)
	name := compileJobName(repo, tag)
	jobs := s.clientset.BatchV1().Jobs(s.namespace)

	current, err := jobs.Get(ctx, name, metav1.GetOptions{})
	if errors.IsNotFound(err) {
		_, createErr := jobs.Create(ctx, s.compileJob(model, commit, repo, tag), metav1.CreateOptions{})
		if createErr == nil {
			log.Info("Auto-triggered compile job for model without artifact for current executor image",
				"model", model, "revision", revision, "commit", commit, "job", name, "artifact", repo+":"+tag, "image", s.imageName)
			return compilingStatus(model, revision, s.imageName)
		}
		if errors.IsAlreadyExists(createErr) {
			return compilingStatus(model, revision, s.imageName)
		}
		return status.Errorf(codes.Internal, "creating compile job %s: %v", name, createErr)
	}
	if err != nil {
		return status.Errorf(codes.Internal, "reading compile job %s: %v", name, err)
	}
	if current.DeletionTimestamp != nil {
		return compilingStatus(model, revision, s.imageName)
	}
	if !jobFinished(current) {
		if why, stuck := s.compileUnschedulableFor(ctx, name); stuck {
			return status.Errorf(codes.ResourceExhausted, "compiling %s: job %s's pod cannot be scheduled: %s", model, name, why)
		}
		return compilingStatus(model, revision, s.imageName)
	}
	if cond, failed := jobFailedCondition(current); failed {
		failedAt := jobFailedAt(current, cond)
		if !failedAt.IsZero() && time.Since(failedAt) < s.compileFailureBackoff() {
			return status.Errorf(codes.Internal, "compiling %s failed (job %s: %s): %s", model, name, cond.Reason, s.compileLogTail(ctx, name, 20))
		}
		log.Info("Replacing expired failed compile job", "model", model, "commit", commit, "job", name, "artifact", repo+":"+tag)
		return s.replaceCompileJob(ctx, model, revision, commit, repo, tag)
	}
	log.Info("Replacing stale completed compile job whose artifact is missing", "model", model, "commit", commit, "job", name, "artifact", repo+":"+tag)
	return s.replaceCompileJob(ctx, model, revision, commit, repo, tag)
}

// runCompileJob runs vxpu.compile for model@commit in a Kubernetes Job
// (the executor image, on whatever CPU node fits) and waits for it. The
// Job's name is derived from the artifact, so a second router call (or a
// restarted router) attaches to a Job already running.
func (s *Server) runCompileJob(ctx context.Context, model, commit, repo, tag string) error {
	if err := s.checkCanCompile(); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return status.FromContextError(err).Err()
	}
	log := klog.FromContext(ctx)
	job := s.compileJob(model, commit, repo, tag)
	name := job.Name
	if err := s.createCompileJob(ctx, job); err != nil {
		return err
	}
	log.Info("Compiling model", "model", model, "commit", commit, "job", name, "artifact", repo+":"+tag)
	for {
		current, err := s.clientset.BatchV1().Jobs(s.namespace).Get(ctx, name, metav1.GetOptions{})
		if err != nil {
			return status.Errorf(codes.Internal, "reading compile job %s: %v", name, err)
		}
		if current.Status.Succeeded > 0 {
			log.Info("Compile job succeeded", "job", name, "summary", s.compileSummary(ctx, name))
			return nil
		}
		for _, cond := range current.Status.Conditions {
			if cond.Type == batchv1.JobFailed && cond.Status == corev1.ConditionTrue {
				return status.Errorf(codes.Internal, "compiling %s failed (job %s: %s): %s", model, name, cond.Reason, s.compileLogTail(ctx, name, 20))
			}
		}
		if why, stuck := s.compileUnschedulableFor(ctx, name); stuck {
			return status.Errorf(codes.ResourceExhausted, "compiling %s: job %s's pod cannot be scheduled: %s", model, name, why)
		}
		select {
		case <-ctx.Done():
			return status.FromContextError(ctx.Err()).Err()
		case <-time.After(s.compilePoll):
		}
	}
}

// compileJobName names the compile Job after the artifact it produces, so
// a second router call (or a restarted router) attaches to it.
func compileJobName(repo, tag string) string {
	h := sha256.Sum256([]byte(repo + ":" + tag))
	return "vxpu-compile-" + hex.EncodeToString(h[:5])
}

// createCompileJob creates the compile Job, or attaches to one already
// running under its name. The caller only compiles when the artifact is
// missing, so a Job of that name that has already finished is stale: a
// failure that should be retried, or a success whose artifact has since
// left modelstore. It is deleted and the Job created again, rather than
// its outcome answering every register until its TTL expires.
func (s *Server) createCompileJob(ctx context.Context, job *batchv1.Job) error {
	jobs := s.clientset.BatchV1().Jobs(s.namespace)
	for attempt := 0; ; attempt++ {
		_, err := jobs.Create(ctx, job, metav1.CreateOptions{})
		if err == nil {
			return nil
		}
		if !errors.IsAlreadyExists(err) {
			return status.Errorf(codes.Internal, "creating compile job: %v", err)
		}
		current, err := jobs.Get(ctx, job.Name, metav1.GetOptions{})
		if errors.IsNotFound(err) {
			continue // deleted in between: create it
		}
		if err != nil {
			return status.Errorf(codes.Internal, "reading compile job %s: %v", job.Name, err)
		}
		if !jobFinished(current) {
			return nil // running: attach
		}
		if attempt > 0 {
			return status.Errorf(codes.Internal, "compile job %s finished again before it could be replaced", job.Name)
		}
		klog.FromContext(ctx).Info("Replacing a finished compile job: the artifact it was for is missing", "job", job.Name,
			"succeeded", current.Status.Succeeded)
		background := metav1.DeletePropagationBackground
		if err := jobs.Delete(ctx, job.Name, metav1.DeleteOptions{PropagationPolicy: &background}); err != nil && !errors.IsNotFound(err) {
			return status.Errorf(codes.Internal, "deleting finished compile job %s: %v", job.Name, err)
		}
		for {
			if _, err := jobs.Get(ctx, job.Name, metav1.GetOptions{}); errors.IsNotFound(err) {
				break
			}
			select {
			case <-ctx.Done():
				return status.FromContextError(ctx.Err()).Err()
			case <-time.After(s.compilePoll):
			}
		}
	}
}

// jobFinished reports whether a Job has completed or failed.
func jobFinished(job *batchv1.Job) bool {
	if job.Status.Succeeded > 0 {
		return true
	}
	for _, cond := range job.Status.Conditions {
		if (cond.Type == batchv1.JobFailed || cond.Type == batchv1.JobComplete) && cond.Status == corev1.ConditionTrue {
			return true
		}
	}
	return false
}

// compileUnschedulableFor reports whether the compile job's pod has been
// unschedulable (no node with the resources it requests) for longer than
// s.compileUnschedulable, and the scheduler's reason. Otherwise the Job
// would wait out its hour-long deadline in silence.
func (s *Server) compileUnschedulableFor(ctx context.Context, job string) (string, bool) {
	return s.jobPodUnschedulableFor(ctx, "vxpu.gke-labs.dev/compile="+job)
}

func (s *Server) jobPodUnschedulableFor(ctx context.Context, labelSelector string) (string, bool) {
	pods, err := s.clientset.CoreV1().Pods(s.namespace).List(ctx, metav1.ListOptions{LabelSelector: labelSelector})
	if err != nil {
		return "", false
	}
	for _, p := range pods.Items {
		for _, c := range p.Status.Conditions {
			if c.Type == corev1.PodScheduled && c.Status == corev1.ConditionFalse && c.Reason == corev1.PodReasonUnschedulable &&
				time.Since(c.LastTransitionTime.Time) > s.compileUnschedulable {
				return c.Message, true
			}
		}
	}
	return "", false
}

// compileLogTail is the end of the compile job's newest pod's log.
func (s *Server) compileLogTail(ctx context.Context, job string, lines int64) string {
	return s.jobPodLogTail(ctx, "vxpu.gke-labs.dev/compile="+job, lines)
}

func (s *Server) jobPodLogTail(ctx context.Context, labelSelector string, lines int64) string {
	pods, err := s.clientset.CoreV1().Pods(s.namespace).List(ctx, metav1.ListOptions{LabelSelector: labelSelector})
	if err != nil || len(pods.Items) == 0 {
		return fmt.Sprintf("(no pod log: %v)", err)
	}
	newest := pods.Items[0]
	for _, p := range pods.Items[1:] {
		if p.CreationTimestamp.After(newest.CreationTimestamp.Time) {
			newest = p
		}
	}
	raw, err := s.clientset.CoreV1().Pods(s.namespace).GetLogs(newest.Name, &corev1.PodLogOptions{TailLines: &lines}).DoRaw(ctx)
	if err != nil {
		return fmt.Sprintf("(reading log of %s: %v)", newest.Name, err)
	}
	return strings.TrimSpace(string(raw))
}

// compileSummary is the JSON summary vxpu.compile prints last, if found.
func (s *Server) compileSummary(ctx context.Context, job string) string {
	tail := s.compileLogTail(ctx, job, 5)
	var last string
	sc := bufio.NewScanner(bytes.NewReader([]byte(tail)))
	for sc.Scan() {
		if line := strings.TrimSpace(sc.Text()); strings.HasPrefix(line, "{") && json.Valid([]byte(line)) {
			last = line
		}
	}
	return last
}

// goldenKey returns a hash of the golden reference document for staleness comparison.
func goldenKey(gf *planpb.GoldenFile) (string, error) {
	if gf == nil {
		return "", nil
	}
	data, err := kernelplan.WriteGoldenJSON(gf)
	if err != nil {
		return "", fmt.Errorf("encoding golden json: %w", err)
	}
	h := sha256.Sum256(data)
	return hex.EncodeToString(h[:16]), nil
}

// fetchCatalogArtifact checks that repo:tag is compiled and reads its artifact
// files (including optional verify.pt2) into a LoadModelRequest carrying hints.
// When the artifact is missing for the current executor image, it observes or
// creates the deterministic compile Job in Kubernetes and returns a retryable
// loading status or the Job's failure.
func (s *Server) fetchCatalogArtifact(ctx context.Context, model, revision, commit, repo, tag string, hints map[string]string) (*pb.LoadModelRequest, error) {
	exists, err := s.weightStore.ManifestExists(ctx, repo, tag)
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "%v", err)
	}
	if !exists {
		return nil, s.ensureAutoCompile(ctx, model, revision, commit, repo, tag)
	}
	files := map[string][]byte{}
	for _, f := range []string{"manifest.json", "binding.json", "prefill.pt2", "decode.pt2"} {
		data, err := s.weightStore.FetchFile(ctx, repo, tag, f)
		if err != nil {
			return nil, status.Errorf(codes.Internal, "reading artifact %s:%s: %v", repo, tag, err)
		}
		files[f] = data
	}
	verifyGraph, err := s.weightStore.FetchFile(ctx, repo, tag, "verify.pt2")
	if err != nil {
		if !stderrors.Is(err, weightstore.ErrNotFound) {
			return nil, status.Errorf(codes.Internal, "reading artifact %s:%s/verify.pt2: %v", repo, tag, err)
		}
		verifyGraph = nil
	}
	return &pb.LoadModelRequest{
		ManifestJson: string(files["manifest.json"]),
		BindingJson:  string(files["binding.json"]),
		PrefillGraph: files["prefill.pt2"],
		DecodeGraph:  files["decode.pt2"],
		VerifyGraph:  verifyGraph,
		Plan:         hints,
	}, nil
}

// loadByName returns the model key of a registered model, recording desired
// state with the reconciler for pod executors or loading directly on an
// external executor when configured. Unregistered models fail with FAILED_PRECONDITION.
func (s *Server) loadByName(ctx context.Context, model, revision string) (string, error) {
	if s.weightStore == nil {
		return "", status.Error(codes.FailedPrecondition, "models by name need modelstore")
	}
	if revision == "" {
		revision = "main"
	}
	commit, err := s.weightStore.ResolveCommit(ctx, model, revision)
	if stderrors.Is(err, weightstore.ErrNotFound) {
		return "", status.Errorf(codes.FailedPrecondition, "model %s@%s is not registered: call RegisterModel", model, revision)
	}
	if err != nil {
		return "", status.Errorf(codes.Unavailable, "resolving %s@%s: %v", model, revision, err)
	}
	repo := weightstore.ArtifactRepository(model)
	tag := artifactTag(commit, s.imageName)

	gf, err := s.getGolden(ctx, model)
	if err != nil {
		return "", status.Errorf(codes.Unavailable, "reading golden file for %s: %v", model, err)
	}

	if len(s.externalExecutors) == 0 {
		hints, err := s.getPlan(ctx, model)
		if err != nil {
			return "", status.Errorf(codes.Unavailable, "reading the plan of %s: %v", model, err)
		}
		s.mu.RLock()
		key, known := s.loadedTags[tag]
		s.mu.RUnlock()
		var req *pb.LoadModelRequest
		if known {
			if prev, ok := s.reconciler.Desired(key); ok && prev.Request != nil {
				req = proto.Clone(prev.Request).(*pb.LoadModelRequest)
				req.Plan = hints
			}
		}
		if req == nil {
			req, err = s.fetchCatalogArtifact(ctx, model, revision, commit, repo, tag, hints)
			if err != nil {
				return "", err
			}
			key = artifactKey(req.ManifestJson)
			s.mu.Lock()
			s.loadedTags[tag] = key
			s.keyModel[key] = modelRef{Model: model, Commit: commit, Artifact: repo + ":" + tag}
			s.mu.Unlock()
		}
		if err := s.reconcileAndWait(ctx, InstanceDesired{Key: key, Model: model, Artifact: repo + ":" + tag, Request: req, Golden: gf, ByName: true}); err != nil {
			return "", err
		}
		return key, nil
	}

	currentGolden, err := goldenKey(gf)
	if err != nil {
		return "", status.Errorf(codes.Internal, "golden key for %s: %v", model, err)
	}
	s.mu.RLock()
	key, loaded := s.loadedTags[tag]
	current, known := s.hints[statsKey(model)]
	mState := s.models[key]
	_, hasEndpoint := s.modelEndpoint[key]
	stale := loaded && ((known && mState.hints != current) || mState.golden != currentGolden)
	s.mu.RUnlock()
	if loaded && stale {
		klog.FromContext(ctx).Info("The model's plan or golden document changed; loading it again", "model", model, "model_key", key)
		s.forgetModel(key, "")
	} else if loaded {
		if mState.standing == standingRefused {
			return "", status.Errorf(codes.FailedPrecondition, "golden check failed: %v", mState.err)
		}
		if hasEndpoint && mState.standing == standingPassed {
			return key, nil
		}
		klog.FromContext(ctx).Info("Loaded model's executor is gone; loading again", "model", model, "model_key", key)
		s.forgetModel(key, "")
	}
	loadedKey, err := s.flights.Do(ctx, "load/"+repo+":"+tag, func() (string, bool, error) {
		ctx := context.WithoutCancel(ctx)
		hints, err := s.getPlan(ctx, model)
		if err != nil {
			return "", false, status.Errorf(codes.Unavailable, "reading the plan of %s: %v", model, err)
		}
		s.setHints(model, hints, false)
		req, err := s.fetchCatalogArtifact(ctx, model, revision, commit, repo, tag, nil)
		if err != nil {
			return "", status.Code(err) == codes.FailedPrecondition, err
		}
		modelKey := artifactKey(req.ManifestJson)
		key, err := s.loadExternalArtifact(ctx, req, func(ctx context.Context, info *executorInfo, manifest string, planFile *planpb.PlanFile) map[string]string {
			return s.planLoad(ctx, model, []byte(manifest), []byte(req.BindingJson), req.PrefillGraph, req.DecodeGraph, hints, info, planFile)
		})
		recordLoaded := func(k string) {
			s.mu.Lock()
			s.loadedTags[tag] = k
			st := s.models[k]
			st.hints, st.golden = hintsKey(hints), currentGolden
			s.models[k] = st
			s.mu.Unlock()
		}
		if err != nil {
			if status.Code(err) == codes.FailedPrecondition && s.modelStanding(modelKey).standing == standingRefused {
				recordLoaded(modelKey)
				return "", true, err
			}
			return "", false, err
		}
		recordLoaded(key)
		s.mu.Lock()
		s.keyModel[key] = modelRef{Model: model, Commit: commit, Artifact: repo + ":" + tag}
		s.mu.Unlock()
		return key, true, nil
	})
	if err != nil {
		if stderrors.Is(err, context.Canceled) || stderrors.Is(err, context.DeadlineExceeded) {
			return "", status.FromContextError(err).Err()
		}
		return "", err
	}
	return loadedKey, nil
}
