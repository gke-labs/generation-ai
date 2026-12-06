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
	"fmt"
	"sort"
	"strings"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

const (
	ociManifestMediaType       = "application/vnd.oci.image.manifest.v1+json"
	artifactMediaType          = "application/vnd.gke-labs.vxpu.artifact.v1"
	defaultPackageBuildTimeout = 60 * time.Minute
)

// PackageBuildRequest describes one program's missing compiled packages that
// the router builds and publishes to modelstore on demand.
type PackageBuildRequest struct {
	// Model is the model repository name in modelstore (for example "org/model").
	Model string

	// Artifact is the modelstore artifact reference (for example "vxpu-artifacts/org/model:tag").
	Artifact string

	// Plan is the execution plan under which the packages compile.
	Plan *planpb.PlanFile

	// Program names the program in Plan.Programs to compile (for example "decode", "verify", or "draft").
	Program string

	// MachineKind is the target hardware identifier (for example "gpu:nvidia l4").
	MachineKind string

	// SoftwareVersion is the executor software version (git tree commit).
	SoftwareVersion string

	// Device is the compilation device ("cuda" or "cpu").
	Device string

	// Packages lists the missing compiled packages to build.
	Packages []*planpb.Package

	// Agent is the vxpu-agent client on the matching executor hosting the compiler service.
	Agent pb.AgentClient
}

// PackageBuilder builds missing AOTInductor packages and publishes them to modelstore.
type PackageBuilder func(ctx context.Context, req PackageBuildRequest) error

// pkgBuildFlight coordinates concurrent loads waiting on the same in-flight package build.
type pkgBuildFlight struct {
	// done closes when the package build finishes.
	done chan struct{}
	// err holds the outcome of the package build once done is closed.
	err error
}

// UsePackageBuilder configures a custom builder that runs when required compiled
// packages are missing during model staging.
func (s *Server) UsePackageBuilder(fn PackageBuilder) {
	s.mu.Lock()
	s.packageBuilder = fn
	s.mu.Unlock()
}

func (s *Server) getPackageBuilder() PackageBuilder {
	s.mu.RLock()
	fn := s.packageBuilder
	s.mu.RUnlock()
	return fn
}

// canBuildPackages reports whether the router can build missing compiled packages
// into modelstore (either through a configured builder hook or through modelstore).
func (s *Server) canBuildPackages() bool {
	s.mu.RLock()
	hasBuilder := s.packageBuilder != nil
	hasStore := s.weightStore != nil
	s.mu.RUnlock()
	return hasBuilder || hasStore
}

func pkgFlightKey(model, pkgKey string) string {
	return model + "/" + pkgKey
}

// ensurePackagesBuilt builds any missing packages in req while deduplicating
// concurrent builds that need the same (model, package_key). Unclaimed keys in
// req build together in one batch so the compiler service can compile segments
// in parallel, while keys already being built by another load wait on that flight.
func (s *Server) ensurePackagesBuilt(ctx context.Context, req PackageBuildRequest) error {
	pending := dedupPackagesByKey(req.Packages)
	for len(pending) > 0 {
		if ctx.Err() != nil {
			return ctx.Err()
		}

		type waitedFlight struct {
			flight *pkgBuildFlight
			pkgs   []*planpb.Package
		}

		var toClaim []*planpb.Package
		var waiting []*waitedFlight
		waitedByFlight := make(map[*pkgBuildFlight]*waitedFlight)
		var ownFlight *pkgBuildFlight

		s.pkgBuildMu.Lock()
		if s.pkgFlights == nil {
			s.pkgFlights = make(map[string]*pkgBuildFlight)
		}
		for _, pkg := range pending {
			fk := pkgFlightKey(req.Model, pkg.GetKey())
			if existing, ok := s.pkgFlights[fk]; ok {
				wf, seen := waitedByFlight[existing]
				if !seen {
					wf = &waitedFlight{flight: existing}
					waitedByFlight[existing] = wf
					waiting = append(waiting, wf)
				}
				wf.pkgs = append(wf.pkgs, pkg)
				continue
			}
			toClaim = append(toClaim, pkg)
		}
		if len(toClaim) > 0 {
			ownFlight = &pkgBuildFlight{done: make(chan struct{})}
			for _, pkg := range toClaim {
				s.pkgFlights[pkgFlightKey(req.Model, pkg.GetKey())] = ownFlight
			}
		}
		s.pkgBuildMu.Unlock()

		if len(toClaim) > 0 {
			claimReq := req
			claimReq.Packages = toClaim
			buildErr := s.runClaimedPackageBuild(ctx, claimReq, ownFlight)
			if buildErr != nil {
				return buildErr
			}
		}

		var retry []*planpb.Package
		for _, wf := range waiting {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-wf.flight.done:
				if wf.flight.err == nil {
					continue
				}
				if (stderrors.Is(wf.flight.err, context.Canceled) || stderrors.Is(wf.flight.err, context.DeadlineExceeded)) && ctx.Err() == nil {
					retry = append(retry, wf.pkgs...)
					continue
				}
				return wf.flight.err
			}
		}
		pending = retry
	}
	return nil
}

func (s *Server) runClaimedPackageBuild(ctx context.Context, req PackageBuildRequest, flight *pkgBuildFlight) (buildErr error) {
	finished := false
	defer func() {
		s.pkgBuildMu.Lock()
		if !finished {
			flight.err = status.Errorf(codes.Internal, "package build panicked for %s", req.Model)
		} else {
			flight.err = buildErr
		}
		for _, pkg := range req.Packages {
			delete(s.pkgFlights, pkgFlightKey(req.Model, pkg.GetKey()))
		}
		close(flight.done)
		s.pkgBuildMu.Unlock()
	}()

	buildErr = s.runPackageBuild(ctx, req)
	finished = true
	return buildErr
}

func (s *Server) runPackageBuild(ctx context.Context, req PackageBuildRequest) error {
	if fn := s.getPackageBuilder(); fn != nil {
		return fn(ctx, req)
	}
	return s.compilePackagesViaAgent(ctx, req)
}

// compilePackagesViaAgent builds missing AOTInductor packages through vxpu-agent's
// compiler service on the matching executor and verifies that each built package
// lands in modelstore under vxpu-packages/<model>.
func (s *Server) compilePackagesViaAgent(ctx context.Context, req PackageBuildRequest) error {
	if s.weightStore == nil {
		return status.Error(codes.FailedPrecondition, "building compiled packages requires modelstore")
	}
	if req.Agent == nil {
		return status.Error(codes.FailedPrecondition, "building compiled packages requires an executor agent")
	}
	if req.Model == "" {
		return status.Error(codes.FailedPrecondition, "building compiled packages requires a model name")
	}
	if req.Artifact == "" {
		return status.Errorf(codes.FailedPrecondition, "building compiled packages for %s requires a modelstore artifact reference", req.Model)
	}
	if req.MachineKind == "" {
		return status.Error(codes.FailedPrecondition, "building compiled packages requires a target machine kind")
	}
	if req.SoftwareVersion == "" {
		return status.Error(codes.FailedPrecondition, "building compiled packages requires an executor software version")
	}
	device := req.Device
	if device == "" {
		var err error
		device, err = kernelplan.DeviceForMachineKind(req.MachineKind)
		if err != nil {
			return status.Errorf(codes.FailedPrecondition, "deriving compilation device for %s: %v", req.MachineKind, err)
		}
	}

	// Re-check modelstore so already-built packages are skipped and recorded
	// compile failures for this exact machine and software version fail fast.
	var toBuild []*planpb.Package
	var recordedFailures []*planpb.CompileFailure
	for _, pkg := range req.Packages {
		has, err := s.weightStore.HasPackage(ctx, req.Model, pkg.GetKey())
		if err != nil {
			return status.Errorf(codes.Unavailable, "checking package %s in modelstore: %v", pkg.GetKey(), err)
		}
		if has {
			continue
		}
		failure, err := s.weightStore.GetCompileFailure(ctx, req.Model, pkg.GetKey())
		if err != nil {
			return status.Errorf(codes.Unavailable, "checking compile failure for %s in modelstore: %v", pkg.GetKey(), err)
		}
		if failure != nil && failure.GetMachineKind() == req.MachineKind && failure.GetSoftwareVersion() == req.SoftwareVersion {
			recordedFailures = append(recordedFailures, failure)
			continue
		}
		toBuild = append(toBuild, pkg)
	}
	if len(recordedFailures) > 0 {
		return status.Errorf(codes.FailedPrecondition, "package compilation previously failed for %s: %s",
			req.Model, formatCompileFailures(recordedFailures))
	}
	if len(toBuild) == 0 {
		return nil
	}

	compiler := kernelplan.NewCompilerClient(req.Agent, s.weightStore)
	if s.agentCreds != nil {
		compiler.UseCredentials(s.agentCreds)
	}
	compileReq := &pb.CompileRequest{
		Artifact:        req.Artifact,
		Plan:            req.Plan,
		Program:         req.Program,
		MachineKind:     req.MachineKind,
		SoftwareVersion: req.SoftwareVersion,
		Device:          device,
		Packages:        toBuild,
		Model:           req.Model,
	}

	log := klog.FromContext(ctx)
	log.Info("Building missing AOTInductor packages via agent compiler",
		"model", req.Model, "program", req.Program, "artifact", req.Artifact,
		"machine_kind", req.MachineKind, "software_version", req.SoftwareVersion,
		"device", device, "packages", len(toBuild))

	rep, err := compiler.Compile(ctx, req.Model, compileReq)
	if err != nil {
		if isRefusal(err) || status.Code(err) != codes.Unknown {
			return err
		}
		return status.Errorf(codes.Internal, "compiling packages for %s (%s): %v", req.Model, req.Program, err)
	}
	if len(rep.GetFailed()) > 0 {
		return status.Errorf(codes.FailedPrecondition, "compiling packages for %s (%s) failed: %s",
			req.Model, req.Program, formatCompileFailures(rep.GetFailed()))
	}

	presentKeys := make(map[string]bool, len(rep.GetPresent()))
	for _, p := range rep.GetPresent() {
		presentKeys[p.GetKey()] = true
	}
	var stillMissing []string
	for _, pkg := range toBuild {
		if presentKeys[pkg.GetKey()] {
			continue
		}
		has, err := s.weightStore.HasPackage(ctx, req.Model, pkg.GetKey())
		if err != nil {
			return status.Errorf(codes.Unavailable, "verifying compiled package %s in modelstore: %v", pkg.GetKey(), err)
		}
		if !has {
			stillMissing = append(stillMissing, pkg.GetKey())
		}
	}
	if len(stillMissing) > 0 {
		return status.Errorf(codes.FailedPrecondition, "package(s) [%s] still missing from modelstore after compilation for %s",
			strings.Join(stillMissing, ", "), req.Model)
	}

	log.Info("Built AOTInductor packages into modelstore",
		"model", req.Model, "program", req.Program, "machine_kind", req.MachineKind, "packages", len(toBuild))
	return nil
}

// ensureArtifactInStore publishes a direct LoadModel request's weightless artifact
// files into modelstore when no catalog artifact reference exists, so vxpu-agent's
// compiler service can stage the artifact.
func (s *Server) ensureArtifactInStore(ctx context.Context, model, key string, req *pb.LoadModelRequest) (string, error) {
	if s.weightStore == nil || model == "" || req == nil || req.GetManifestJson() == "" || len(req.GetDecodeGraph()) == 0 {
		return "", nil
	}
	repo := weightstore.ArtifactRepository(model)
	tag := "load-" + key
	exists, err := s.weightStore.ManifestExists(ctx, repo, tag)
	if err != nil {
		return "", status.Errorf(codes.Unavailable, "checking artifact %s:%s in modelstore: %v", repo, tag, err)
	}
	if exists {
		return repo + ":" + tag, nil
	}

	type namedFile struct {
		name string
		data []byte
	}
	files := []namedFile{
		{name: "manifest.json", data: []byte(req.GetManifestJson())},
		{name: "binding.json", data: []byte(req.GetBindingJson())},
		{name: "prefill.pt2", data: req.GetPrefillGraph()},
		{name: "decode.pt2", data: req.GetDecodeGraph()},
		{name: "verify.pt2", data: req.GetVerifyGraph()},
	}
	var layers []weightstore.Layer
	for _, f := range files {
		if len(f.data) == 0 {
			continue
		}
		digest, err := s.weightStore.PutBlob(ctx, repo, f.data)
		if err != nil {
			return "", status.Errorf(codes.Unavailable, "uploading artifact blob %s to modelstore: %v", f.name, err)
		}
		layers = append(layers, weightstore.Layer{
			MediaType:   weightstore.MediaTypeFile,
			Digest:      digest,
			Size:        int64(len(f.data)),
			Annotations: map[string]string{"org.opencontainers.image.title": f.name},
		})
	}
	sort.Slice(layers, func(i, j int) bool {
		return layers[i].Annotations["org.opencontainers.image.title"] < layers[j].Annotations["org.opencontainers.image.title"]
	})
	manifest := &weightstore.Manifest{
		SchemaVersion: 2,
		MediaType:     ociManifestMediaType,
		ArtifactType:  artifactMediaType,
		Config:        weightstore.EmptyConfig,
		Layers:        layers,
	}
	if err := s.weightStore.PutManifest(ctx, repo, tag, manifest); err != nil {
		return "", status.Errorf(codes.Unavailable, "writing artifact manifest %s:%s in modelstore: %v", repo, tag, err)
	}
	return repo + ":" + tag, nil
}

func dedupPackagesByKey(pkgs []*planpb.Package) []*planpb.Package {
	seen := make(map[string]bool, len(pkgs))
	out := make([]*planpb.Package, 0, len(pkgs))
	for _, pkg := range pkgs {
		if pkg == nil || pkg.GetKey() == "" || seen[pkg.GetKey()] {
			continue
		}
		seen[pkg.GetKey()] = true
		out = append(out, pkg)
	}
	return out
}

func packagesForKeys(prog *planpb.Program, keys []string) []*planpb.Package {
	if prog == nil || len(keys) == 0 {
		return nil
	}
	want := make(map[string]bool, len(keys))
	for _, k := range keys {
		want[k] = true
	}
	seen := make(map[string]bool, len(keys))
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
	return pkgs
}

// isMissingPackagesStageError reports whether err is a FailedPrecondition
// returned by Agent.StagePackages because one or more compiled packages are
// absent from both the agent's local cache and modelstore.
func isMissingPackagesStageError(err error) bool {
	if status.Code(err) != codes.FailedPrecondition {
		return false
	}
	msg := status.Convert(err).Message()
	return strings.Contains(msg, "missing package(s) [") && !strings.Contains(msg, "no modelstore is configured")
}

// parseMissingPackageKeys extracts the bracketed package key list from an
// Agent.StagePackages FailedPrecondition error message.
func parseMissingPackageKeys(msg string) []string {
	const prefix = "missing package(s) ["
	start := strings.Index(msg, prefix)
	if start < 0 {
		return nil
	}
	rest := msg[start+len(prefix):]
	end := strings.Index(rest, "]")
	if end < 0 {
		return nil
	}
	var out []string
	for _, part := range strings.Split(rest[:end], ",") {
		if k := strings.TrimSpace(part); k != "" {
			out = append(out, k)
		}
	}
	return out
}

func formatCompileFailures(failures []*planpb.CompileFailure) string {
	parts := make([]string, 0, len(failures))
	for _, f := range failures {
		name := f.GetPackage().GetName()
		key := f.GetPackage().GetKey()
		reason := strings.TrimSpace(f.GetReason())
		switch {
		case name != "" && key != "":
			parts = append(parts, fmt.Sprintf("%s (%s): %s", name, key, reason))
		case key != "":
			parts = append(parts, fmt.Sprintf("%s: %s", key, reason))
		default:
			parts = append(parts, reason)
		}
	}
	return strings.Join(parts, "; ")
}

func planPackagesSignature(pf *planpb.PlanFile) string {
	if pf == nil {
		return ""
	}
	var b strings.Builder
	b.WriteString(pf.GetPlanHash())
	for _, prog := range pf.GetPrograms() {
		b.WriteByte('|')
		b.WriteString(prog.GetName())
		b.WriteByte(':')
		b.WriteString(prog.GetModel())
		for _, k := range programPackageKeys(prog) {
			b.WriteByte(',')
			b.WriteString(k)
		}
	}
	return b.String()
}
