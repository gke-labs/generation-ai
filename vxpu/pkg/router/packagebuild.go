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
	"fmt"
	"sort"
	"strings"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/collections"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

const (
	labelPackageCompileApp   = "vxpu-package-compile"
	labelPackageBuild        = "vxpu.gke-labs.dev/package-build"
	annotationMachineKind    = "vxpu.gke-labs.dev/machine-kind"
	annotationSoftwareVer    = "vxpu.gke-labs.dev/software-version"
	annotationPackageKeys    = "vxpu.gke-labs.dev/package-keys"
	packageCompileJobTimeout = int64(3600)
	packageCompileJobTTL     = int32(86400)
)

func (s *Server) canBuildPackages() bool {
	if s.weightStore == nil {
		return false
	}
	if s.hasLocalAgent() {
		return true
	}
	return s.clientset != nil && s.runtimeImage() != ""
}

func (s *Server) packageBuildDedup() *collections.Deduplicator[string, struct{}] {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.pkgBuildDedup == nil {
		s.pkgBuildDedup = collections.NewDeduplicator[string, struct{}]()
	}
	return s.pkgBuildDedup
}

// packageCompileJobName derives a deterministic RFC 1123 Job name (<= 63 chars)
// from the compile target identity, full required program package keys, and
// executor image so concurrent loads, mid-build uploads, and multiple router
// replicas share one Kubernetes Job.
func packageCompileJobName(req *pb.CompileRequest, requiredKeys []string, imageName string) string {
	h := sha256.New()
	writePart := func(v string) {
		_, _ = h.Write([]byte(v))
		_, _ = h.Write([]byte{0})
	}
	writePart(strings.ToLower(req.GetModel()))
	writePart(req.GetArtifact())
	writePart(req.GetProgram())
	writePart(req.GetMachineKind())
	writePart(req.GetSoftwareVersion())
	writePart(req.GetDevice())
	writePart(imageName)
	keys := requiredKeys
	if len(keys) == 0 {
		keys = sortedPackageKeys(req.GetPackages())
	} else {
		keys = append([]string(nil), requiredKeys...)
		sort.Strings(keys)
	}
	for _, k := range keys {
		writePart(k)
	}
	return "vxpu-pkg-" + hex.EncodeToString(h.Sum(nil)[:8])
}

func sortedPackageKeys(pkgs []*planpb.Package) []string {
	keys := make([]string, 0, len(pkgs))
	for _, p := range pkgs {
		if k := p.GetKey(); k != "" {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	return keys
}

// packageCompileJob builds the Kubernetes Job that runs vxpu-agent in one-shot
// compile mode against reqRef in modelstore using runtimeImg (defaulting to
// the server's target runtime image).
func (s *Server) packageCompileJob(name string, req *pb.CompileRequest, reqRef string, placement Placement, runtimeImg string) *batchv1.Job {
	if runtimeImg == "" {
		runtimeImg = s.runtimeImage()
	}
	backoff := int32(1)
	deadline := packageCompileJobTimeout
	ttl := packageCompileJobTTL
	automount := false
	keys := sortedPackageKeys(req.GetPackages())

	resources := corev1.ResourceRequirements{
		Requests: corev1.ResourceList{
			corev1.ResourceCPU:              resource.MustParse("500m"),
			corev1.ResourceMemory:           resource.MustParse("2Gi"),
			corev1.ResourceEphemeralStorage: resource.MustParse("4Gi"),
		},
		Limits: corev1.ResourceList{
			corev1.ResourceMemory: resource.MustParse("32Gi"),
		},
	}
	for k, v := range s.compileResources.Requests {
		resources.Requests[k] = v.DeepCopy()
	}
	resources.Requests[corev1.ResourceEphemeralStorage] = resource.MustParse("4Gi")
	for k, v := range s.compileResources.Limits {
		resources.Limits[k] = v.DeepCopy()
	}

	var nodeSelector map[string]string
	var tolerations []corev1.Toleration
	var env []corev1.EnvVar
	if placement.IsAccelerator() {
		accelSpec := buildAcceleratorPodSpec(placement)
		nodeSelector = accelSpec.NodeSelector
		tolerations = accelSpec.Tolerations
		for k, v := range accelSpec.Requests {
			resources.Requests[k] = v.DeepCopy()
		}
		for k, v := range accelSpec.Limits {
			resources.Limits[k] = v.DeepCopy()
		}
		env = append(env, accelSpec.Env...)
	}

	labels := map[string]string{
		"app":             labelPackageCompileApp,
		labelPackageBuild: name,
	}
	annotations := map[string]string{
		"vxpu.gke-labs.dev/model":    req.GetModel(),
		"vxpu.gke-labs.dev/artifact": req.GetArtifact(),
		annotationMachineKind:        req.GetMachineKind(),
		annotationSoftwareVer:        req.GetSoftwareVersion(),
		annotationPackageKeys:        strings.Join(keys, ","),
		annotationImage:              runtimeImg,
	}
	s.annotateAgentOverlay(annotations)
	job := &batchv1.Job{
		ObjectMeta: metav1.ObjectMeta{
			Name:        name,
			Namespace:   s.namespace,
			Labels:      labels,
			Annotations: annotations,
		},
		Spec: batchv1.JobSpec{
			BackoffLimit:            &backoff,
			ActiveDeadlineSeconds:   &deadline,
			TTLSecondsAfterFinished: &ttl,
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels},
				Spec: corev1.PodSpec{
					ServiceAccountName:           agentServiceAccountName,
					AutomountServiceAccountToken: &automount,
					RestartPolicy:                corev1.RestartPolicyNever,
					NodeSelector:                 nodeSelector,
					Tolerations:                  tolerations,
					Volumes: []corev1.Volume{{
						Name: "work",
						VolumeSource: corev1.VolumeSource{
							EmptyDir: &corev1.EmptyDirVolumeSource{},
						},
					}},
					Containers: []corev1.Container{{
						Name:  "compile",
						Image: runtimeImg,
						Args: []string{
							"--compile-request=" + reqRef,
							"--store=" + s.weightStore.URL(),
							"--work-root=/tmp/vxpu",
						},
						Env:       env,
						Resources: resources,
						VolumeMounts: []corev1.VolumeMount{{
							Name:      "work",
							MountPath: "/tmp/vxpu",
						}},
					}},
				},
			},
		},
	}
	s.applyAgentOverlay(&job.Spec.Template.Spec, &job.Spec.Template.Spec.Containers[0], true)
	return job
}

// ensurePackageCompileJob observes or creates the deterministic Kubernetes Job
// that builds req's missing packages into modelstore using runtimeImg
// (defaulting to the server's target runtime image). It returns errInstanceLoading
// while the Job is active, nil if the Job already succeeded and every required
// package is now in modelstore, or a FailedPrecondition refusal if compilation
// failed or finished without producing the required packages.
func (s *Server) ensurePackageCompileJob(ctx context.Context, req *pb.CompileRequest, requiredKeys []string, placement Placement, runtimeImg string) error {
	if runtimeImg == "" {
		runtimeImg = s.runtimeImage()
	}
	if s.clientset == nil || runtimeImg == "" || s.weightStore == nil {
		return status.Error(codes.FailedPrecondition, "on-demand package compilation requires Kubernetes, an executor image, and modelstore")
	}
	if req.GetArtifact() == "" {
		return status.Errorf(codes.FailedPrecondition, "cannot compile packages for %s without a modelstore artifact reference", req.GetModel())
	}
	if req.GetMachineKind() == "" || req.GetSoftwareVersion() == "" {
		return status.Errorf(codes.FailedPrecondition, "cannot compile packages for %s without machine kind and software version", req.GetModel())
	}
	if req.GetDevice() != "cpu" && placement.IsMultiHostTPU() {
		return status.Errorf(codes.FailedPrecondition, "on-demand package compilation is not yet supported for multi-host TPU slices (%s)", placement.Accelerator)
	}

	log := klog.FromContext(ctx)
	name := packageCompileJobName(req, requiredKeys, s.podImageIdentityFor(runtimeImg))
	keys := sortedPackageKeys(req.GetPackages())
	jobs := s.clientset.BatchV1().Jobs(s.namespace)

	jobPlacement := placement
	if req.GetDevice() == "cpu" {
		jobPlacement = Placement{}
	}

	current, err := jobs.Get(ctx, name, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		reqRef, storeErr := s.weightStore.PutCompileRequest(ctx, req.GetModel(), name, req)
		if storeErr != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			return status.Errorf(codes.Unavailable, "storing compile request for %s: %v", req.GetModel(), storeErr)
		}
		_, createErr := jobs.Create(ctx, s.packageCompileJob(name, req, reqRef, jobPlacement, runtimeImg), metav1.CreateOptions{})
		if createErr == nil {
			log.Info("Created package compile job", "model", req.GetModel(), "job", name, "artifact", req.GetArtifact(), "device", req.GetDevice(), "packages", len(keys))
			return errInstanceLoading
		}
		if !apierrors.IsAlreadyExists(createErr) {
			return status.Errorf(codes.Internal, "creating package compile job %s: %v", name, createErr)
		}
		current, err = jobs.Get(ctx, name, metav1.GetOptions{})
	}
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return status.Errorf(codes.Unavailable, "reading package compile job %s: %v", name, err)
	}
	if current.DeletionTimestamp != nil {
		return errInstanceLoading
	}
	selector := labelPackageBuild + "=" + name
	if !jobFinished(current) {
		if why, stuck := s.jobPodUnschedulableFor(ctx, selector); stuck {
			return status.Errorf(codes.ResourceExhausted, "compiling packages for %s: job %s's pod cannot be scheduled: %s", req.GetModel(), name, why)
		}
		return errInstanceLoading
	}
	if cond, failed := jobFailedCondition(current); failed {
		if recErr := s.checkRecordedCompileFailures(ctx, req.GetModel(), keys, name); recErr != nil {
			return recErr
		}
		return status.Errorf(codes.FailedPrecondition, "compiling packages for %s failed (job %s: %s): %s", req.GetModel(), name, cond.Reason, s.jobPodLogTail(ctx, selector, 20))
	}

	// The Job succeeded: re-check modelstore in case packages were uploaded
	// between StagePackages and jobs.Get; refuse if required keys remain absent.
	stillMissing, err := s.missingPackagesInStore(ctx, req.GetModel(), keys)
	if err != nil {
		return err
	}
	if len(stillMissing) == 0 {
		return nil
	}
	if recErr := s.checkRecordedCompileFailures(ctx, req.GetModel(), stillMissing, name); recErr != nil {
		return recErr
	}
	return status.Errorf(codes.FailedPrecondition, "package compile job %s succeeded for %s, but required package(s) [%s] are still missing from modelstore", name, req.GetModel(), strings.Join(stillMissing, ", "))
}

// compilePackagesViaAgent builds missing packages through the local agent's
// compiler service in local-agent mode. Concurrent identical requests share one
// attempt via collections.Deduplicator without forwarding errors to waiters.
func (s *Server) compilePackagesViaAgent(ctx context.Context, agentClient pb.AgentClient, req *pb.CompileRequest) error {
	if s.weightStore == nil || agentClient == nil {
		return status.Error(codes.FailedPrecondition, "local package compilation requires modelstore and an agent")
	}
	if req.GetArtifact() == "" {
		return status.Errorf(codes.FailedPrecondition, "cannot compile packages for %s without a modelstore artifact reference", req.GetModel())
	}
	if req.GetMachineKind() == "" || req.GetSoftwareVersion() == "" {
		return status.Errorf(codes.FailedPrecondition, "cannot compile packages for %s without machine kind and software version", req.GetModel())
	}

	dedupKey := packageCompileJobName(req, nil, s.podImageIdentity())
	_, err := s.packageBuildDedup().Do(ctx, dedupKey, func() (struct{}, bool, error) {
		model := req.GetModel()
		keys := sortedPackageKeys(req.GetPackages())
		missing, err := s.missingPackagesInStore(ctx, model, keys)
		if err != nil {
			return struct{}{}, false, err
		}
		if len(missing) == 0 {
			return struct{}{}, true, nil
		}
		if recErr := s.checkRecordedCompileFailures(ctx, model, missing, ""); recErr != nil {
			return struct{}{}, false, recErr
		}
		missingSet := make(map[string]bool, len(missing))
		for _, k := range missing {
			missingSet[k] = true
		}
		var toBuild []*planpb.Package
		for _, p := range req.GetPackages() {
			if missingSet[p.GetKey()] {
				toBuild = append(toBuild, p)
			}
		}
		compileReq := &pb.CompileRequest{
			Artifact:        req.GetArtifact(),
			Plan:            req.GetPlan(),
			MachineKind:     req.GetMachineKind(),
			SoftwareVersion: req.GetSoftwareVersion(),
			Device:          req.GetDevice(),
			Packages:        toBuild,
			Model:           model,
			Program:         req.GetProgram(),
		}
		compiler := kernelplan.NewCompilerClient(agentClient, s.weightStore)
		compiler.UseCredentials(s.agentCreds)
		rep, err := compiler.Compile(ctx, model, compileReq)
		if err != nil {
			if ctx.Err() != nil {
				return struct{}{}, false, ctx.Err()
			}
			if status.Code(err) != codes.Unknown {
				return struct{}{}, false, err
			}
			return struct{}{}, false, status.Errorf(codes.Internal, "compiling packages for %s: %v", model, err)
		}
		if len(rep.GetFailed()) > 0 {
			var parts []string
			for _, f := range rep.GetFailed() {
				parts = append(parts, fmt.Sprintf("%s (%s): %s", f.GetPackage().GetName(), f.GetPackage().GetKey(), f.GetReason()))
			}
			return struct{}{}, false, status.Errorf(codes.FailedPrecondition, "compiling packages for %s failed: %s", model, strings.Join(parts, "; "))
		}
		stillMissing, err := s.missingPackagesInStore(ctx, model, missing)
		if err != nil {
			return struct{}{}, false, err
		}
		if len(stillMissing) > 0 {
			return struct{}{}, false, status.Errorf(codes.FailedPrecondition, "packages [%s] for %s are still missing after compilation", strings.Join(stillMissing, ", "), model)
		}
		return struct{}{}, true, nil
	})
	return err
}

// localPackageBuild tracks an asynchronous local-agent package compilation so
// concurrent loads deduplicate onto one build and eager fallback can load
// immediately while compilation runs in the background.
type localPackageBuild struct {
	// cancel aborts the background compilation when the reconciler stops.
	cancel context.CancelFunc
	// done reports whether the background compilation goroutine has finished.
	done bool
	// err records the error returned by compilePackagesViaAgent, if any.
	err error
	// waiters holds the set of instance keys to re-enqueue when the build finishes.
	waiters map[string]struct{}
}

// ensureLocalPackageBuild starts or attaches to an asynchronous local-agent
// package compilation for req. It returns errInstanceLoading while the build is
// running, nil when it finished without error, or the build's error on failure.
func (r *ModelReconciler) ensureLocalPackageBuild(ctx context.Context, instanceKey string, agentClient pb.AgentClient, req *pb.CompileRequest, requiredKeys []string) error {
	if r.server.weightStore == nil || agentClient == nil {
		return status.Error(codes.FailedPrecondition, "local package compilation requires modelstore and an agent")
	}
	if req.GetArtifact() == "" {
		return status.Errorf(codes.FailedPrecondition, "cannot compile packages for %s without a modelstore artifact reference", req.GetModel())
	}
	if req.GetMachineKind() == "" || req.GetSoftwareVersion() == "" {
		return status.Errorf(codes.FailedPrecondition, "cannot compile packages for %s without machine kind and software version", req.GetModel())
	}

	buildKey := packageCompileJobName(req, requiredKeys, r.server.podImageIdentity())
	r.mu.Lock()
	if r.localBuilds == nil {
		r.localBuilds = make(map[string]*localPackageBuild)
	}
	if b, ok := r.localBuilds[buildKey]; ok {
		if !b.done {
			b.waiters[instanceKey] = struct{}{}
			r.mu.Unlock()
			return errInstanceLoading
		}
		err := b.err
		delete(r.localBuilds, buildKey)
		r.mu.Unlock()
		return err
	}
	if r.stopped || ctx.Err() != nil {
		r.mu.Unlock()
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return context.Canceled
	}
	buildCtx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	b := &localPackageBuild{
		cancel:  cancel,
		waiters: map[string]struct{}{instanceKey: {}},
	}
	r.localBuilds[buildKey] = b
	r.wg.Add(1)
	r.mu.Unlock()

	reqCopy := proto.CloneOf(req)
	klog.FromContext(ctx).Info("Starting background local-agent package build",
		"key", instanceKey, "model", reqCopy.GetModel(), "build", buildKey, "packages", len(reqCopy.GetPackages()))
	go func() {
		defer r.wg.Done()
		defer cancel()
		err := r.server.compilePackagesViaAgent(buildCtx, agentClient, reqCopy)
		r.mu.Lock()
		b.done = true
		b.err = err
		waiters := make([]string, 0, len(b.waiters))
		for k := range b.waiters {
			waiters = append(waiters, k)
		}
		if len(waiters) == 0 && r.localBuilds[buildKey] == b {
			delete(r.localBuilds, buildKey)
		}
		r.mu.Unlock()
		for _, k := range waiters {
			r.queue.Add(k)
		}
	}()
	return errInstanceLoading
}

func (s *Server) missingPackagesInStore(ctx context.Context, model string, keys []string) ([]string, error) {
	var missing []string
	for _, k := range keys {
		present, err := s.weightStore.HasPackage(ctx, model, k)
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			return nil, status.Errorf(codes.Unavailable, "checking package %s for %s in modelstore: %v", k, model, err)
		}
		if !present {
			missing = append(missing, k)
		}
	}
	return missing, nil
}

func (s *Server) checkRecordedCompileFailures(ctx context.Context, model string, keys []string, jobName string) error {
	if s.weightStore == nil {
		return nil
	}
	var parts []string
	for _, k := range keys {
		failure, err := s.weightStore.GetCompileFailure(ctx, model, k)
		if err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			return status.Errorf(codes.Unavailable, "checking compile failure for %s/%s: %v", model, k, err)
		}
		if failure != nil {
			parts = append(parts, fmt.Sprintf("%s (%s): %s", failure.GetPackage().GetName(), k, failure.GetReason()))
		}
	}
	if len(parts) == 0 {
		return nil
	}
	if jobName != "" {
		return status.Errorf(codes.FailedPrecondition, "compiling packages for %s failed (job %s): %s", model, jobName, strings.Join(parts, "; "))
	}
	return status.Errorf(codes.FailedPrecondition, "package compilation previously failed for %s: %s", model, strings.Join(parts, "; "))
}

// resolveProgramArtifactRef returns the modelstore artifact reference for prog.
// A separate-model program (prog.Artifact != "") must supply a valid modelstore
// reference and never falls back to the primary load's artifact.
func (s *Server) resolveProgramArtifactRef(ctx context.Context, desired *InstanceDesired, prog *planpb.Program, model string) (string, error) {
	if progArt := strings.TrimSpace(prog.GetArtifact()); progArt != "" {
		if _, _, err := weightstore.ParseArtifactRef(progArt); err != nil {
			return "", status.Errorf(codes.FailedPrecondition, "cannot automatically compile packages for program %q: artifact %q is not a modelstore reference (repository:tag)", prog.GetName(), progArt)
		}
		return progArt, nil
	}
	if desired.Artifact != "" {
		return desired.Artifact, nil
	}
	s.mu.RLock()
	ref := s.keyModel[desired.Key].Artifact
	s.mu.RUnlock()
	if ref != "" {
		return ref, nil
	}
	if s.weightStore != nil && desired.Request != nil && desired.Request.GetManifestJson() != "" {
		return s.ensureArtifactInStore(ctx, model, desired.Request)
	}
	return "", nil
}

// ensureArtifactInStore publishes a direct LoadModelRequest's primary artifact
// files into modelstore so a compile Job or agent can stage them by reference.
// The tag hashes the executor image and all uploaded file bytes to avoid tag
// collisions when different graphs or images share a manifest.
func (s *Server) ensureArtifactInStore(ctx context.Context, model string, req *pb.LoadModelRequest) (string, error) {
	if s.weightStore == nil || model == "" || req == nil || req.GetManifestJson() == "" {
		return "", nil
	}
	type artifactFile struct {
		name string
		data []byte
	}
	files := []artifactFile{
		{name: "manifest.json", data: []byte(req.GetManifestJson())},
		{name: "binding.json", data: []byte(req.GetBindingJson())},
		{name: "prefill.pt2", data: req.GetPrefillGraph()},
		{name: "decode.pt2", data: req.GetDecodeGraph()},
	}
	if len(req.GetVerifyGraph()) > 0 {
		files = append(files, artifactFile{name: "verify.pt2", data: req.GetVerifyGraph()})
	}

	h := sha256.New()
	_, _ = h.Write([]byte(imageKey(s.runtimeImage())))
	_, _ = h.Write([]byte{0})
	for _, f := range files {
		if len(f.data) == 0 {
			continue
		}
		_, _ = h.Write([]byte(f.name))
		_, _ = h.Write([]byte{0})
		_, _ = h.Write(f.data)
		_, _ = h.Write([]byte{0})
	}

	repo := weightstore.ArtifactRepository(model)
	tag := "load-" + hex.EncodeToString(h.Sum(nil)[:16])
	exists, err := s.weightStore.ManifestExists(ctx, repo, tag)
	if err != nil {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		return "", status.Errorf(codes.Unavailable, "checking artifact %s:%s in modelstore: %v", repo, tag, err)
	}
	if exists {
		return repo + ":" + tag, nil
	}

	var layers []weightstore.Layer
	for _, f := range files {
		if len(f.data) == 0 {
			continue
		}
		digest, err := s.weightStore.PutBlob(ctx, repo, f.data)
		if err != nil {
			if ctx.Err() != nil {
				return "", ctx.Err()
			}
			return "", status.Errorf(codes.Unavailable, "uploading %s for %s:%s: %v", f.name, repo, tag, err)
		}
		layers = append(layers, weightstore.Layer{
			MediaType:   weightstore.MediaTypeFile,
			Digest:      digest,
			Size:        int64(len(f.data)),
			Annotations: map[string]string{"org.opencontainers.image.title": f.name},
		})
	}
	manifest := weightstore.Manifest{
		SchemaVersion: 2,
		MediaType:     "application/vnd.oci.image.manifest.v1+json",
		Config:        weightstore.EmptyConfig,
		Layers:        layers,
	}
	if err := s.weightStore.PutManifest(ctx, repo, tag, &manifest); err != nil {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		return "", status.Errorf(codes.Unavailable, "writing artifact manifest %s:%s: %v", repo, tag, err)
	}
	return repo + ":" + tag, nil
}

func compileDevice(machineKind string, placement Placement) (string, error) {
	if machineKind != "" {
		return kernelplan.DeviceForMachineKind(machineKind)
	}
	if placement.IsTPU() {
		return "tpu", nil
	}
	if placement.IsAccelerator() {
		return "cuda", nil
	}
	return "cpu", nil
}

func packagesForKeys(prog *planpb.Program, missingKeys []string) []*planpb.Package {
	want := make(map[string]bool, len(missingKeys))
	for _, k := range missingKeys {
		want[k] = true
	}
	seen := make(map[string]bool, len(missingKeys))
	var pkgs []*planpb.Package
	for _, seg := range prog.GetSegments() {
		k := seg.GetPackageKey()
		if k == "" || !want[k] || seen[k] {
			continue
		}
		seen[k] = true
		pkgs = append(pkgs, &planpb.Package{
			Name: seg.GetName(),
			Key:  k,
		})
	}
	sort.Slice(pkgs, func(i, j int) bool {
		return pkgs[i].GetKey() < pkgs[j].GetKey()
	})
	return pkgs
}
