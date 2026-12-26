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
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"sort"
	"strings"

	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"
	"google.golang.org/protobuf/types/descriptorpb"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

// Package is one compiled package required by a plan.
type Package = planpb.Package

// PackageReport records which compiled packages a plan requires, and
// which exist in or are missing from the package store.
type PackageReport = planpb.PackageReport

// PackageStore answers whether compiled packages exist or have failed to compile, and clears failures.
type PackageStore interface {
	// HasPackage reports whether model contains a compiled package for key.
	HasPackage(ctx context.Context, model, key string) (bool, error)
	// GetCompileFailure returns any recorded compilation failure for key under model.
	GetCompileFailure(ctx context.Context, model, key string) (*planpb.CompileFailure, error)
	// RecordCompileFailure records a compilation failure under model.
	RecordCompileFailure(ctx context.Context, model string, failure *planpb.CompileFailure) error
	// ClearCompileFailure clears recorded compilation failure for package key under model.
	ClearCompileFailure(ctx context.Context, model, key string) error

	// GetBodyCompileOutcome returns the last observed compilation outcome for op and body on machineKind and softwareVersion.
	// Returns (nil, nil) if no outcome has been observed (not known).
	GetBodyCompileOutcome(ctx context.Context, op, body, machineKind, softwareVersion string) (*planpb.BodyCompileOutcome, error)
	// RecordBodyCompileOutcome records the compilation outcome for a body on machineKind and softwareVersion,
	// replacing any previous record under the same identity.
	RecordBodyCompileOutcome(ctx context.Context, outcome *planpb.BodyCompileOutcome) error
	// ListBodyCompileOutcomes lists observed body compilation outcomes for machineKind.
	ListBodyCompileOutcomes(ctx context.Context, machineKind string) ([]*planpb.BodyCompileOutcome, error)
}

// MachineKind derives the hardware target identifier from a catalog machine.
func MachineKind(m *machines.Machine) (string, error) {
	if m == nil {
		return "", errors.New("machine is required")
	}
	if m.GPU != nil && m.GPUCount > 0 {
		if gpu := strings.TrimSpace(m.GPU.Name); gpu != "" {
			switch m.AcceleratorDevice() {
			case "tpu":
				return "tpu:" + strings.ToLower(gpu), nil
			case "mps":
				return "mps:" + strings.ToLower(gpu), nil
			default:
				return "gpu:" + strings.ToLower(gpu), nil
			}
		}
	}
	return fmt.Sprintf("cpu:%s:%s",
		strings.ToLower(strings.TrimSpace(m.CPU.Model)),
		strings.ToLower(strings.TrimSpace(m.CPU.SIMD)),
	), nil
}

// MachineKindFromProbe derives the hardware target identifier from an executor probe.
func MachineKindFromProbe(p *v1alpha1.Probe) (string, error) {
	if p == nil {
		return "", errors.New("probe is required")
	}
	if gpu := strings.TrimSpace(p.Gpu); gpu != "" {
		switch NormalizeDeviceType(p.Device) {
		case "tpu":
			return "tpu:" + strings.ToLower(gpu), nil
		case "mps":
			return "mps:" + strings.ToLower(gpu), nil
		default:
			return "gpu:" + strings.ToLower(gpu), nil
		}
	}
	return fmt.Sprintf("cpu:%s:%s",
		strings.ToLower(strings.TrimSpace(p.Cpu)),
		strings.ToLower(strings.TrimSpace(p.Simd)),
	), nil
}

// MachineKindFromName resolves name in the machine catalog.
func MachineKindFromName(name string) (string, error) {
	m, err := machines.Lookup(name)
	if err != nil {
		return "", err
	}
	return MachineKind(m)
}

// DeviceForMachineKind derives the target execution device ("cuda", "tpu", "mps", or "cpu")
// from a machine kind produced by MachineKind or MachineKindFromProbe.
func DeviceForMachineKind(machineKind string) (string, error) {
	switch {
	case strings.HasPrefix(machineKind, "gpu:"):
		return "cuda", nil
	case strings.HasPrefix(machineKind, "tpu:"), strings.HasPrefix(machineKind, "xla:"):
		return "tpu", nil
	case strings.HasPrefix(machineKind, "mps:"):
		return "mps", nil
	case strings.HasPrefix(machineKind, "cpu:"):
		return "cpu", nil
	default:
		return "", fmt.Errorf("cannot derive execution device from machine kind %q", machineKind)
	}
}

// IsCompiledInKnob reports whether fd compiles into a package segment.
// It returns an error if fd does not declare whether it is compiled in.
func IsCompiledInKnob(fd protoreflect.FieldDescriptor) (bool, error) {
	opts, ok := fd.Options().(*descriptorpb.FieldOptions)
	if !ok || opts == nil || !proto.HasExtension(opts, planpb.E_CompiledIn) {
		return false, fmt.Errorf("knob %s does not declare whether it is compiled into a package", fd.Name())
	}
	return proto.GetExtension(opts, planpb.E_CompiledIn).(bool), nil
}

// InSegmentKnobs formats compiled-in tuning knobs in deterministic sorted order.
func InSegmentKnobs(knobs *planpb.Knobs) (string, error) {
	if knobs == nil {
		return "", nil
	}
	m := knobs.ProtoReflect()
	var pairs []string
	var err error
	m.Range(func(fd protoreflect.FieldDescriptor, val protoreflect.Value) bool {
		compiled, kerr := IsCompiledInKnob(fd)
		if kerr != nil {
			err = kerr
			return false
		}
		if compiled {
			pairs = append(pairs, fmt.Sprintf("%s=%v;", fd.Name(), val.Interface()))
		}
		return true
	})
	if err != nil {
		return "", err
	}
	sort.Strings(pairs)
	return strings.Join(pairs, ""), nil
}

// PackageSpec specifies the planner inputs that determine a compiled package.
type PackageSpec struct {
	// SoftwareVersion is the executor software version (image digest or tree commit).
	SoftwareVersion string
	// ArtifactMD5 is the checksum of the model artifact's manifest and binding bytes.
	ArtifactMD5 string
	// Segment identifies which segment of the model is compiled (e.g. "submod_0").
	Segment string
	// Program identifies the exported graph when not the default decode.pt2 (for example "verify").
	Program string
	// Bodies names the kernel implementation bodies chosen for the segment in execution order.
	Bodies []string
	// Knobs are the tuning knobs planned for the model, set by the planner before execution.
	Knobs *planpb.Knobs
	// MachineKind is the hardware compilation target.
	MachineKind string
}

// ErrSoftwareVersionRequired reports that naming a compiled package requires an
// executor software version.
var ErrSoftwareVersionRequired = errors.New("software version is required")

// ErrOutcomeStore reports a failure reading recorded body compile outcomes from
// the package store. Callers can distinguish transient store outages from plan
// refusals with errors.Is(err, ErrOutcomeStore).
var ErrOutcomeStore = errors.New("outcome store")

// PackageKey computes the deterministic content key for a compiled segment package.
func PackageKey(spec PackageSpec) (string, error) {
	if spec.SoftwareVersion == "" {
		return "", ErrSoftwareVersionRequired
	}
	if spec.ArtifactMD5 == "" {
		return "", errors.New("artifact MD5 is required")
	}
	if spec.Segment == "" {
		return "", errors.New("segment is required")
	}
	if spec.MachineKind == "" {
		return "", errors.New("machine kind is required")
	}

	h := sha256.New()
	writeField := func(s string) {
		h.Write([]byte(s))
		h.Write([]byte{0})
	}

	writeField(spec.SoftwareVersion)
	writeField(spec.ArtifactMD5)
	writeField(spec.Segment)
	writeField(spec.MachineKind)
	if spec.Program != "" {
		writeField("P=" + spec.Program)
	}

	if len(spec.Bodies) > 0 {
		for i, b := range spec.Bodies {
			writeField(fmt.Sprintf("B%d=%s", i, b))
		}
	} else {
		writeField("B-")
	}

	inSegment, err := InSegmentKnobs(spec.Knobs)
	if err != nil {
		return "", err
	}
	writeField(inSegment)

	sum := h.Sum(nil)
	return hex.EncodeToString(sum[:16]), nil
}

// ValidateSegmentPackageKeys refuses any segment that carries a package key
// when its run mode does not execute from a package.
func ValidateSegmentPackageKeys(segments []*planpb.Segment) error {
	for _, seg := range segments {
		if seg == nil {
			continue
		}
		if seg.PackageKey != "" && !SaysPackage(seg.Run) {
			return fmt.Errorf("segment %q has package key %q but run mode is %s", seg.Name, seg.PackageKey, seg.Run)
		}
	}
	return nil
}

// RequiredPackages lists the compiled packages plan requires for machineKind across segments.
// RequiredPackages includes exactly the segments whose plan value says package (either an
// uncaptured ahead-of-time compiled package or a package captured into a CUDA graph).
// A segment with an unspecified run mode is refused.
// Host segments cannot run from a package; a host segment marked as a package is refused.
// A segment that does not run from a package cannot carry a package key; such a plan is refused.
// When a packaged segment already names a package key in the plan, RequiredPackages checks that
// it matches the key computed for machineKind and refuses any mismatch.
// For a pass-through model plan (such as tiny Llama), every segment runs as plain torch,
// so no compiled packages are required.
//
// Each compiled package is named from its own segment: the kernel implementation bodies
// chosen for the call sites in that segment, and the compiled-in tuning knobs from plan.Knobs.
// A plan site with an empty body is allowed (for example, when an operator's choice falls back
// to default unoptimized execution or where no specific kernel body was selected); it is named
// with an empty body string ("") at that call site's positional index. Until knobs are partitioned
// by segment, a changed compiled-in knob renames every compiled package; outside knobs leave
// all package names unchanged.
// ProgramPackageTag returns the PackageSpec.Program tag derived from a
// program's exported graph filename. The default decode.pt2 graph maps to ""
// so decode package keys keep their canonical representation, while verify.pt2
// maps to "verify".
func ProgramPackageTag(graph string) string {
	g := strings.TrimSpace(graph)
	if g == "" || g == "decode.pt2" || g == ProgramNameDecode {
		return ""
	}
	return strings.TrimSuffix(g, ".pt2")
}

// RequiredPackagesForProgram lists the compiled packages prog requires for
// machineKind across segments.
func RequiredPackagesForProgram(
	treeCommit string,
	prog *planpb.Program,
	segments []*planpb.Segment,
	machineKind string,
) ([]*Package, error) {
	if prog == nil {
		return nil, errors.New("program is required")
	}
	if machineKind == "" {
		return nil, errors.New("machine kind is required")
	}
	if len(segments) == 0 {
		return nil, nil
	}

	// Clone segments before JoinProgram so RequiredPackagesForProgram never
	// mutates caller-owned prog.Segments (which would alter PlanHash).
	segClones := make([]*planpb.Segment, len(segments))
	for i, seg := range segments {
		if seg != nil {
			segClones[i] = proto.CloneOf(seg)
		}
	}

	if err := JoinProgram(segClones, prog); err != nil {
		return nil, err
	}
	if err := ValidateSegmentPackageKeys(segClones); err != nil {
		return nil, err
	}

	programTag := ProgramPackageTag(prog.Graph)

	var pkgs []*Package
	for _, seg := range segClones {
		if seg == nil {
			continue
		}
		if seg.Run == planpb.SegmentRun_SEGMENT_RUN_UNSPECIFIED {
			return nil, fmt.Errorf("segment %q has unspecified run mode", seg.Name)
		}
		if seg.Host && SaysPackage(seg.Run) {
			return nil, fmt.Errorf("host segment %q cannot run from a package (%s)", seg.Name, seg.Run)
		}
		if !SaysPackage(seg.Run) {
			continue
		}
		var bodies []string
		for _, cs := range seg.CallSites {
			if cs == nil || cs.Node == "" {
				continue
			}
			bodies = append(bodies, cs.Body)
		}
		key, err := PackageKey(PackageSpec{
			SoftwareVersion: treeCommit,
			ArtifactMD5:     prog.ArtifactMd5,
			Segment:         seg.Name,
			Program:         programTag,
			Bodies:          bodies,
			Knobs:           prog.Knobs,
			MachineKind:     machineKind,
		})
		if err != nil {
			return nil, err
		}
		if seg.PackageKey != "" && seg.PackageKey != key {
			return nil, fmt.Errorf("segment %q names package key %q, which does not match key %q for machine %q", seg.Name, seg.PackageKey, key, machineKind)
		}
		pkgs = append(pkgs, &Package{
			Name: seg.Name,
			Key:  key,
		})
	}
	return pkgs, nil
}

// ProgramWithArtifactMD5 returns prog, or a clone with ArtifactMd5 populated
// from plan when prog belongs to the primary artifact (Artifact == "") and has
// an empty ArtifactMd5.
func ProgramWithArtifactMD5(plan *planpb.PlanFile, prog *planpb.Program) *planpb.Program {
	if prog == nil {
		return &planpb.Program{ArtifactMd5: plan.GetArtifactMd5()}
	}
	if prog.Artifact == "" && prog.ArtifactMd5 == "" && plan.GetArtifactMd5() != "" {
		clone := proto.CloneOf(prog)
		clone.ArtifactMd5 = plan.GetArtifactMd5()
		return clone
	}
	return prog
}

// RequiredPackages lists the compiled packages plan's primary program requires
// for machineKind across segments.
func RequiredPackages(
	plan *planpb.PlanFile,
	segments []*planpb.Segment,
	machineKind string,
) ([]*Package, error) {
	if plan == nil {
		return nil, errors.New("plan is required")
	}
	if machineKind == "" {
		return nil, errors.New("machine kind is required")
	}
	if len(segments) == 0 {
		return nil, nil
	}
	prog := ProgramWithArtifactMD5(plan, PrimaryProgram(plan))
	return RequiredPackagesForProgram(plan.TreeCommit, prog, segments, machineKind)
}

// CheckPackagesForProgram reports which compiled packages prog requires for
// machineKind across segments, and which are present, missing, or failed in store.
func CheckPackagesForProgram(
	ctx context.Context,
	store PackageStore,
	model string,
	treeCommit string,
	prog *planpb.Program,
	segments []*planpb.Segment,
	machineKind string,
) (*PackageReport, error) {
	required, err := RequiredPackagesForProgram(treeCommit, prog, segments, machineKind)
	if err != nil {
		return nil, fmt.Errorf("computing required packages: %w", err)
	}
	report := &PackageReport{
		Required:     required,
		Present:      make([]*Package, 0),
		Missing:      make([]*Package, 0),
		Failed:       make([]*planpb.CompileFailure, 0),
		BodyOutcomes: make([]*planpb.BodyCompileOutcome, 0),
		MachineKind:  machineKind,
	}
	if store == nil {
		report.Missing = append(report.Missing, required...)
		return report, nil
	}
	bodyOutcomes, err := store.ListBodyCompileOutcomes(ctx, machineKind)
	if err != nil {
		return nil, fmt.Errorf("listing body compile outcomes for %s: %w", machineKind, err)
	}
	if len(bodyOutcomes) > 0 {
		report.BodyOutcomes = append(report.BodyOutcomes, bodyOutcomes...)
	}
	for _, pkg := range required {
		exists, err := store.HasPackage(ctx, model, pkg.Key)
		if err != nil {
			return nil, fmt.Errorf("checking package %s (%s): %w", pkg.Name, pkg.Key, err)
		}
		if exists {
			report.Present = append(report.Present, pkg)
			continue
		}
		fail, err := store.GetCompileFailure(ctx, model, pkg.Key)
		if err != nil {
			return nil, fmt.Errorf("checking failure for package %s (%s): %w", pkg.Name, pkg.Key, err)
		}
		if fail != nil {
			report.Failed = append(report.Failed, fail)
		} else {
			report.Missing = append(report.Missing, pkg)
		}
	}
	return report, nil
}

// CheckPackages reports which compiled packages plan's primary program requires
// for machineKind across segments, and which are present, missing, or failed.
func CheckPackages(
	ctx context.Context,
	store PackageStore,
	model string,
	plan *planpb.PlanFile,
	segments []*planpb.Segment,
	machineKind string,
) (*PackageReport, error) {
	if plan == nil {
		return nil, errors.New("plan is required")
	}
	prog := ProgramWithArtifactMD5(plan, PrimaryProgram(plan))
	return CheckPackagesForProgram(ctx, store, model, plan.TreeCommit, prog, segments, machineKind)
}
