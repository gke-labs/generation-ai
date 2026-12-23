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
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"

	"google.golang.org/grpc/credentials"
	"google.golang.org/protobuf/encoding/protojson"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/mtls"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
	"github.com/gke-labs/generation-ai/vxpu/pkg/stepplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

var buildTreeCommit string

func init() {
	if info, ok := debug.ReadBuildInfo(); ok {
		for _, s := range info.Settings {
			if s.Key == "vcs.revision" && s.Value != "" {
				buildTreeCommit = s.Value
				break
			}
		}
	}
}

func shouldWriteJSON(outPath string, asJSON bool) (bool, error) {
	if outPath == "" || outPath == "-" {
		return asJSON, nil
	}
	isJSON := strings.HasSuffix(strings.ToLower(outPath), ".json")
	if asJSON && !isJSON {
		return false, fmt.Errorf("--json conflicts with output filename %s: filename must end in .json", outPath)
	}
	return isJSON || asJSON, nil
}

func cmdPlan(ctx context.Context, args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: vxpu toolbox plan [emit|step|show|packages|segments|tree|graph|verify] [flags]")
	}
	switch args[0] {
	case "-h", "--help", "help":
		_, err := fmt.Fprintln(os.Stderr, "usage: vxpu toolbox plan [emit|step|show|packages|segments|tree|graph|verify] [flags]")
		return err
	case "emit":
		return cmdPlanEmit(ctx, args[1:])
	case "step":
		return cmdPlanStep(ctx, args[1:])
	case "show":
		return cmdPlanShow(ctx, args[1:])
	case "packages":
		return cmdPlanPackages(ctx, args[1:])
	case "segments":
		return cmdPlanSegments(ctx, args[1:])
	case "tree":
		return cmdPlanTree(ctx, args[1:])
	case "graph", "stepgraph", "step-graph":
		return cmdPlanGraph(ctx, args[1:])
	case "verify":
		return cmdPlanVerify(ctx, args[1:])
	default:
		return fmt.Errorf("unknown plan command %q", args[0])
	}
}

type programBindingsFlag struct {
	defaultVal string
	byName     map[string]string
}

func (f *programBindingsFlag) String() string {
	var parts []string
	if f.defaultVal != "" {
		parts = append(parts, f.defaultVal)
	}
	for k, v := range f.byName {
		parts = append(parts, k+"="+v)
	}
	return strings.Join(parts, ",")
}

func (f *programBindingsFlag) Set(val string) error {
	val = strings.TrimSpace(val)
	if val == "" {
		return fmt.Errorf("empty value")
	}
	if name, target, ok := strings.Cut(val, "="); ok {
		name = strings.TrimSpace(name)
		target = strings.TrimSpace(target)
		if name == "" || target == "" {
			return fmt.Errorf("expected [program=]value, got %q", val)
		}
		if f.byName == nil {
			f.byName = make(map[string]string)
		}
		f.byName[name] = target
		return nil
	}
	f.defaultVal = val
	return nil
}

func (f *programBindingsFlag) isEmpty() bool {
	return f.defaultVal == "" && len(f.byName) == 0
}

type resolvedProgram struct {
	prog        *planpb.Program
	artifactRef string
	model       string
	segments    []*planpb.Segment
	report      *planpb.PackageReport
}

func resolvePlanPrograms(
	ctx context.Context,
	pf *planpb.PlanFile,
	store *weightstore.Client,
	artifactFlags programBindingsFlag,
	modelFlags programBindingsFlag,
) ([]*resolvedProgram, error) {
	programs := pf.GetPrograms()
	if len(programs) == 0 {
		programs = []*planpb.Program{{
			Name:        kernelplan.ProgramNameDecode,
			Graph:       "decode.pt2",
			ArtifactMd5: pf.GetArtifactMd5(),
		}}
	}
	knownPrograms := make(map[string]bool, len(programs))
	for _, prog := range programs {
		if prog != nil && prog.GetName() != "" {
			knownPrograms[prog.GetName()] = true
		}
	}
	for name := range artifactFlags.byName {
		if !knownPrograms[name] {
			return nil, fmt.Errorf("--artifact %s=...: plan has no program %q", name, name)
		}
	}
	for name := range modelFlags.byName {
		if !knownPrograms[name] {
			return nil, fmt.Errorf("--model %s=...: plan has no program %q", name, name)
		}
	}

	var resolved []*resolvedProgram
	for _, prog := range programs {
		if prog == nil {
			continue
		}
		name := prog.GetName()
		isPrimary := prog.GetArtifact() == ""
		artRef := artifactFlags.byName[name]
		if artRef == "" && (isPrimary || len(programs) == 1) {
			artRef = artifactFlags.defaultVal
		}
		if artRef == "" {
			if programHasCompiledPackages(prog) {
				return nil, fmt.Errorf("program %q requires compiled packages; pass --artifact %s=<repository:tag>", name, name)
			}
			if isPrimary {
				return nil, fmt.Errorf("program %q requires --artifact <repository:tag> or --artifact %s=<repository:tag>", name, name)
			}
			continue
		}
		progModel := modelFlags.byName[name]
		if progModel == "" && (isPrimary || len(programs) == 1) && modelFlags.defaultVal != "" {
			progModel = modelFlags.defaultVal
		}
		if progModel == "" {
			progModel = strings.TrimSpace(prog.GetModel())
		}
		if progModel == "" {
			return nil, fmt.Errorf("program %q has no model name; pass --model %s=<name>", name, name)
		}

		artRepo, artTag, err := weightstore.ParseArtifactRef(artRef)
		if err != nil {
			return nil, fmt.Errorf("parsing --artifact for program %q: %w", name, err)
		}
		graphFile := prog.GetGraph()
		if graphFile == "" {
			graphFile = "decode.pt2"
		}
		segs, err := kernelplan.ReadSegmentsFromStoreForProgram(ctx, store, artRepo, artTag, graphFile)
		if err != nil {
			return nil, fmt.Errorf("reading segments from artifact %q for program %q: %w", artRef, name, err)
		}
		resolved = append(resolved, &resolvedProgram{
			prog:        kernelplan.ProgramWithArtifactMD5(pf, prog),
			artifactRef: artRef,
			model:       progModel,
			segments:    segs,
		})
	}
	return resolved, nil
}

func mergePackageReports(resolved []*resolvedProgram, machineKind string) *planpb.PackageReport {
	report := &planpb.PackageReport{
		Required:     make([]*planpb.Package, 0),
		Present:      make([]*planpb.Package, 0),
		Missing:      make([]*planpb.Package, 0),
		Failed:       make([]*planpb.CompileFailure, 0),
		BodyOutcomes: make([]*planpb.BodyCompileOutcome, 0),
		MachineKind:  machineKind,
	}
	seenOutcomes := make(map[string]bool)
	for _, rp := range resolved {
		if rp.report == nil {
			continue
		}
		report.Required = append(report.Required, rp.report.Required...)
		report.Present = append(report.Present, rp.report.Present...)
		report.Missing = append(report.Missing, rp.report.Missing...)
		report.Failed = append(report.Failed, rp.report.Failed...)
		for _, bo := range rp.report.BodyOutcomes {
			k := bo.GetOp() + "\x00" + bo.GetBody() + "\x00" + bo.GetMachineKind() + "\x00" + bo.GetSoftwareVersion()
			if !seenOutcomes[k] {
				seenOutcomes[k] = true
				report.BodyOutcomes = append(report.BodyOutcomes, bo)
			}
		}
	}
	return report
}

// cmdPlanPackages computes the required compiled packages for a model plan
// and reports which exist or are missing from the package store.
func cmdPlanPackages(ctx context.Context, args []string) error {
	flags := flag.NewFlagSet("plan packages", flag.ContinueOnError)
	flags.Usage = func() {
		if _, err := fmt.Fprintf(flags.Output(), "Usage: vxpu plan packages --plan FILE --artifact [PROG=]REF [--artifact PROG=REF ...] (--machine NAME | --machine-kind KIND) [--model [PROG=]NAME] [--modelstore URL] [--build --agent HOST:PORT [--tls-dir DIR]] [--clear NAME] [--out FILE] [--json]\n\nCompute the required compiled packages for every program in a model plan and verify their status in the package store. Exits non-zero if any required package could not be built.\n\nFlags:\n"); err != nil {
			return
		}
		flags.PrintDefaults()
	}
	planPath := flags.String("plan", "", "path to plan file (required)")
	var artifactFlags programBindingsFlag
	flags.Var(&artifactFlags, "artifact", "artifact reference in the store as [program=]repository:tag (repeatable; required)")
	machine := flags.String("machine", "", "machine kind name (catalog machine)")
	machineKind := flags.String("machine-kind", "", "explicit machine kind (for example, cpu:...:avx512 or gpu:nvidia l4)")
	var modelFlags programBindingsFlag
	flags.Var(&modelFlags, "model", "model name in package store as [program=]name (repeatable; defaults to Program.model)")
	storeURL := flags.String("modelstore", os.Getenv("VXPU_MODELSTORE_URL"), "modelstore URL (required, default: $VXPU_MODELSTORE_URL)")
	buildMissing := flags.Bool("build", false, "build missing packages through the compile service on the agent")
	agentAddr := flags.String("agent", "", "agent endpoint (host:port) to run compilation on")
	tlsDir := flags.String("tls-dir", "", "directory containing ca.crt, tls.crt, and tls.key for agent and compiler mTLS; empty dials plaintext")
	clearPkg := flags.String("clear", "", "clear recorded compile failure for one package key the plan names, by segment name or key")
	outPath := flags.String("out", "", "output file path (default: stdout)")
	asJSON := flags.Bool("json", false, "output report as JSON")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *planPath == "" {
		return fmt.Errorf("--plan is required")
	}
	if artifactFlags.isEmpty() {
		return fmt.Errorf("--artifact is required")
	}
	if *machine != "" && *machineKind != "" {
		return fmt.Errorf("--machine and --machine-kind are mutually exclusive")
	}
	if *machine == "" && *machineKind == "" {
		return fmt.Errorf("--machine or --machine-kind is required")
	}
	if *storeURL == "" {
		return fmt.Errorf("--modelstore or $VXPU_MODELSTORE_URL is required")
	}
	if *buildMissing && *agentAddr == "" {
		return fmt.Errorf("--agent is required when --build is set")
	}
	if !*buildMissing && *agentAddr != "" {
		return fmt.Errorf("--build is required when --agent is set")
	}
	if !*buildMissing && *tlsDir != "" {
		return fmt.Errorf("--build is required when --tls-dir is set")
	}
	if len(flags.Args()) > 0 {
		return fmt.Errorf("unexpected arguments: %v", flags.Args())
	}
	writeJSON, err := shouldWriteJSON(*outPath, *asJSON)
	if err != nil {
		return err
	}
	pf, err := kernelplan.ReadPlan(*planPath)
	if err != nil {
		return fmt.Errorf("reading plan: %w", err)
	}
	store := weightstore.New(*storeURL)

	var mk, device string
	if *machineKind != "" {
		mk = *machineKind
		device, err = kernelplan.DeviceForMachineKind(mk)
		if err != nil {
			return fmt.Errorf("resolving machine kind %q: %w", mk, err)
		}
	} else {
		mach, err := machines.Lookup(*machine)
		if err != nil {
			return fmt.Errorf("resolving machine %q: %w", *machine, err)
		}
		mk, err = kernelplan.MachineKind(mach)
		if err != nil {
			return fmt.Errorf("deriving machine kind for %q: %w", *machine, err)
		}
		device, err = kernelplan.DeviceForMachineKind(mk)
		if err != nil {
			return fmt.Errorf("resolving device for machine %q: %w", *machine, err)
		}
	}

	resolved, err := resolvePlanPrograms(ctx, pf, store, artifactFlags, modelFlags)
	if err != nil {
		return err
	}

	if *clearPkg != "" {
		type clearMatch struct {
			program string
			model   string
			key     string
		}
		var matches []clearMatch
		for _, rp := range resolved {
			reqPkgs, err := kernelplan.RequiredPackagesForProgram(pf.GetTreeCommit(), rp.prog, rp.segments, mk)
			if err != nil {
				return fmt.Errorf("computing required packages for program %q: %w", rp.prog.GetName(), err)
			}
			for _, p := range reqPkgs {
				if p.Name == *clearPkg || p.Key == *clearPkg {
					matches = append(matches, clearMatch{
						program: rp.prog.GetName(),
						model:   rp.model,
						key:     p.Key,
					})
					break
				}
			}
		}
		if len(matches) == 0 {
			return fmt.Errorf("package %q is not named by the plan", *clearPkg)
		}
		if len(matches) > 1 {
			names := make([]string, len(matches))
			for i, m := range matches {
				names[i] = m.program
			}
			return fmt.Errorf("package %q matches multiple programs (%s); pass the package key to --clear", *clearPkg, strings.Join(names, ", "))
		}
		if err := store.ClearCompileFailure(ctx, matches[0].model, matches[0].key); err != nil {
			return fmt.Errorf("clearing compile failure for %s (%s): %w", *clearPkg, matches[0].key, err)
		}
	}

	anyMissing := false
	for _, rp := range resolved {
		rep, err := kernelplan.CheckPackagesForProgram(ctx, store, rp.model, pf.GetTreeCommit(), rp.prog, rp.segments, mk)
		if err != nil {
			return fmt.Errorf("checking packages for program %q: %w", rp.prog.GetName(), err)
		}
		rp.report = rep
		if len(rep.Missing) > 0 {
			anyMissing = true
		}
	}

	if *buildMissing && anyMissing {
		if pf.GetTreeCommit() == "" {
			return errors.New("plan has no tree commit (software version); cannot build packages without a software version")
		}
		var creds credentials.TransportCredentials
		if *tlsDir != "" {
			var err error
			creds, err = mtls.LoadCoordinatorClientCredentials(ctx, *tlsDir)
			if err != nil {
				return fmt.Errorf("loading coordinator mTLS credentials: %w", err)
			}
		}
		agentClient, done, err := dialAgentWithCredentials(ctx, *agentAddr, creds)
		if err != nil {
			return fmt.Errorf("dialing agent at %s: %w", *agentAddr, err)
		}
		defer done()

		compiler := kernelplan.NewCompilerClient(agentClient, store)
		compiler.UseCredentials(creds)

		for _, rp := range resolved {
			if len(rp.report.Missing) == 0 {
				continue
			}
			req := &pb.CompileRequest{
				Artifact:        rp.artifactRef,
				Plan:            pf,
				Program:         rp.prog.GetName(),
				MachineKind:     mk,
				SoftwareVersion: pf.GetTreeCommit(),
				Device:          device,
				Packages:        rp.report.Missing,
				Model:           rp.model,
			}
			if _, err := compiler.Compile(ctx, rp.model, req); err != nil {
				return fmt.Errorf("compiling packages for program %q: %w", rp.prog.GetName(), err)
			}
			rep, err := kernelplan.CheckPackagesForProgram(ctx, store, rp.model, pf.GetTreeCommit(), rp.prog, rp.segments, mk)
			if err != nil {
				return fmt.Errorf("checking packages for program %q: %w", rp.prog.GetName(), err)
			}
			rp.report = rep
			if len(rep.Missing) > 0 {
				var missingNames []string
				for _, m := range rep.Missing {
					missingNames = append(missingNames, m.Name)
				}
				return fmt.Errorf("required package(s) missing from store after build for program %q: %s", rp.prog.GetName(), strings.Join(missingNames, ", "))
			}
		}
	}

	report := mergePackageReports(resolved, mk)
	var out []byte
	if writeJSON {
		opts := protojson.MarshalOptions{
			Multiline: true,
			Indent:    "  ",
		}
		out, err = opts.Marshal(report)
		if err != nil {
			return fmt.Errorf("marshaling package report: %w", err)
		}
		out = append(out, '\n')
	} else {
		var buf bytes.Buffer
		fmt.Fprintf(&buf, "Required: %d, Present: %d, Missing: %d, Failed: %d\n", len(report.Required), len(report.Present), len(report.Missing), len(report.Failed))
		for _, p := range report.Required {
			fmt.Fprintf(&buf, "  %s: %s\n", p.Name, p.Key)
		}
		for _, f := range report.Failed {
			pkgName := ""
			pkgKey := ""
			if f.Package != nil {
				pkgName = f.Package.Name
				pkgKey = f.Package.Key
			}
			fmt.Fprintf(&buf, "  failed: %s (%s) on %s (software version %s): %s\n", pkgName, pkgKey, f.MachineKind, f.SoftwareVersion, f.Reason)
		}
		for _, bo := range report.BodyOutcomes {
			if !bo.Compiled {
				fmt.Fprintf(&buf, "  failed body: %s (%s) on %s (software version %s): %s\n", bo.Body, bo.Op, bo.MachineKind, bo.SoftwareVersion, bo.Reason)
			}
		}
		out = buf.Bytes()
	}
	if *outPath == "" || *outPath == "-" {
		if _, err := os.Stdout.Write(out); err != nil {
			return err
		}
	} else {
		if err := os.WriteFile(*outPath, out, 0644); err != nil {
			return err
		}
	}
	for _, f := range report.Failed {
		pkgName := ""
		pkgKey := ""
		if f.Package != nil {
			pkgName = f.Package.Name
			pkgKey = f.Package.Key
		}
		fmt.Fprintf(os.Stderr, "failed to build package %s (%s) for %s (software version %s): %s\n",
			pkgName, pkgKey, f.MachineKind, f.SoftwareVersion, f.Reason)
	}
	requiredNames := make(map[string]bool)
	requiredKeys := make(map[string]bool)
	for _, p := range report.Required {
		requiredNames[p.Name] = true
		requiredKeys[p.Key] = true
	}
	var failedNames []string
	for _, f := range report.Failed {
		if f.Package == nil || requiredNames[f.Package.Name] || requiredKeys[f.Package.Key] {
			name := "unknown"
			if f.Package != nil && f.Package.Name != "" {
				name = f.Package.Name
			}
			failedNames = append(failedNames, name)
		}
	}
	if len(failedNames) > 0 {
		return fmt.Errorf("required package(s) could not be built: %s", strings.Join(failedNames, ", "))
	}
	return nil
}

// cmdPlanShow shows a step plan: stream assignments (EXPLAIN),
// with measured actuals beside each node when present (EXPLAIN ANALYZE),
// or formats any plan document as stable JSON.
func cmdPlanShow(ctx context.Context, args []string) error {
	flags := flag.NewFlagSet("plan show", flag.ContinueOnError)
	flags.Usage = func() {
		if _, err := fmt.Fprintf(flags.Output(), "Usage: vxpu plan show --type TYPE [--graph FILE] [--json] PLAN_FILE\n\nShow a plan document: stream assignments (EXPLAIN) with measured actuals beside each node when present (EXPLAIN ANALYZE), or stable JSON.\n\nFlags:\n"); err != nil {
			return
		}
		flags.PrintDefaults()
	}
	docType := flags.String("type", "", "document type: stepplan, stepgraph, plan, record, catalog, table")
	graphPath := flags.String("graph", "", "optional step graph description file")
	asJSON := flags.Bool("json", false, "show plan document as JSON")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *docType == "" {
		return fmt.Errorf("--type is required: must be one of stepplan, stepgraph, plan, record, catalog, table")
	}
	if flags.NArg() != 1 {
		return fmt.Errorf("usage: vxpu plan show --type TYPE [--graph FILE] [--json] PLAN_FILE")
	}

	target := flags.Arg(0)
	switch *docType {
	case "stepplan", "step":
		plan, err := stepplan.ReadPlan(target)
		if err != nil {
			return fmt.Errorf("read step plan: %w", err)
		}
		if *asJSON {
			out, err := kernelplan.MarshalAsJSON(plan)
			if err != nil {
				return fmt.Errorf("format JSON: %w", err)
			}
			fmt.Print(string(out))
			return nil
		}
		var desc *planpb.StepGraphDescription
		if *graphPath != "" {
			desc, err = stepplan.ReadDescription(*graphPath)
			if err != nil {
				return fmt.Errorf("read step graph: %w", err)
			}
		}
		return stepplan.PrintWithDescription(os.Stdout, plan, desc)

	case "stepgraph", "graph":
		desc, err := stepplan.ReadDescription(target)
		if err != nil {
			return fmt.Errorf("read step graph: %w", err)
		}
		out, err := kernelplan.MarshalAsJSON(desc)
		if err != nil {
			return fmt.Errorf("format JSON: %w", err)
		}
		fmt.Print(string(out))
		return nil

	case "plan", "planfile":
		pf, err := kernelplan.ReadPlan(target)
		if err != nil {
			return fmt.Errorf("read plan: %w", err)
		}
		out, err := kernelplan.MarshalAsJSON(pf)
		if err != nil {
			return fmt.Errorf("format JSON: %w", err)
		}
		fmt.Print(string(out))
		return nil

	case "record", "kernelrecord":
		rec, err := kernelplan.ReadKernelRecord(target)
		if err != nil {
			return fmt.Errorf("read kernel record: %w", err)
		}
		out, err := kernelplan.MarshalAsJSON(rec)
		if err != nil {
			return fmt.Errorf("format JSON: %w", err)
		}
		fmt.Print(string(out))
		return nil

	case "catalog", "kernelcatalog":
		cat, err := kernelplan.ReadKernelCatalog(target)
		if err != nil {
			return fmt.Errorf("read kernel catalog: %w", err)
		}
		out, err := kernelplan.MarshalAsJSON(cat)
		if err != nil {
			return fmt.Errorf("format JSON: %w", err)
		}
		fmt.Print(string(out))
		return nil

	case "table", "kerneltable":
		var tbl planpb.KernelTable
		if err := kernelplan.ReadJSON(target, &tbl); err != nil {
			return fmt.Errorf("read kernel table: %w", err)
		}
		out, err := kernelplan.MarshalAsJSON(&tbl)
		if err != nil {
			return fmt.Errorf("format JSON: %w", err)
		}
		fmt.Print(string(out))
		return nil

	default:
		return fmt.Errorf("unknown document type %q: must be one of stepplan, stepgraph, plan, record, catalog, table", *docType)
	}
}

func cmdPlanStep(ctx context.Context, args []string) error {
	flags := flag.NewFlagSet("plan step", flag.ContinueOnError)
	graphPath := flags.String("graph", "", "input step graph description file")
	outPath := flags.String("out", "stepplan.pb", "output step plan file")
	serialize := flags.Bool("serialize", false, "serialize all nodes on the main stream in call order")
	asJSON := flags.Bool("json", false, "output step plan as JSON")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *graphPath == "" {
		return fmt.Errorf("--graph is required")
	}

	writeJSON, err := shouldWriteJSON(*outPath, *asJSON)
	if err != nil {
		return err
	}

	desc, err := stepplan.ReadDescription(*graphPath)
	if err != nil {
		return fmt.Errorf("read step graph: %w", err)
	}

	plan, err := stepplan.Plan(desc, stepplan.Options{
		Serialize: *serialize,
	})
	if err != nil {
		return fmt.Errorf("plan step graph: %w", err)
	}

	var outBytes []byte
	if writeJSON {
		outBytes, err = stepplan.MarshalAsJSON(plan)
	} else {
		outBytes, err = stepplan.Marshal(plan)
	}
	if err != nil {
		return fmt.Errorf("marshal step plan: %w", err)
	}

	if *outPath == "" || *outPath == "-" {
		_, err := os.Stdout.Write(outBytes)
		return err
	}
	return os.WriteFile(*outPath, outBytes, 0644)
}

// validateSpeculationDepth verifies that specDepth is -1 for planner-chosen depth or within [0, math.MaxInt32].
func validateSpeculationDepth(specDepth int) error {
	if specDepth < -1 || specDepth > math.MaxInt32 {
		return fmt.Errorf("--speculation-depth must be -1 (planner-chosen) or in [0, %d], got %d", math.MaxInt32, specDepth)
	}
	return nil
}

// buildSpeculationOptions translates CLI speculation flags into kernelplan.SpeculationOptions.
// It returns (nil, nil) when none of the speculation flags are configured.
func buildSpeculationOptions(draftArtifact, runRecordPath string, specDepth int) (*kernelplan.SpeculationOptions, error) {
	if err := validateSpeculationDepth(specDepth); err != nil {
		return nil, err
	}
	if draftArtifact == "" && runRecordPath == "" && specDepth == -1 {
		return nil, nil
	}
	opts := &kernelplan.SpeculationOptions{
		DraftArtifact: draftArtifact,
		Requested:     draftArtifact != "",
	}
	if runRecordPath != "" {
		rec, err := kernelplan.ReadPlan(runRecordPath)
		if err != nil {
			return nil, fmt.Errorf("read run record %s: %w", runRecordPath, err)
		}
		opts.RunRecord = rec
	}
	if specDepth >= 0 {
		d := int32(specDepth)
		opts.FixedDepth = &d
	}
	return opts, nil
}

func bodyAppliesToDevice(body *planpb.KernelBody, deviceType string) bool {
	target := kernelplan.NormalizeDeviceType(deviceType)
	for _, d := range body.GetDevices() {
		if kernelplan.NormalizeDeviceType(d) == target {
			return true
		}
	}
	return body.GetHost() && slices.Contains(body.GetDevices(), "cpu")
}

func resolveReferenceBody(bodies []*planpb.KernelBody, deviceType string) (*planpb.KernelBody, bool) {
	for _, b := range bodies {
		if b.GetName() == "reference" && b.GetCondition() == nil && bodyAppliesToDevice(b, deviceType) {
			return b, true
		}
	}
	for _, b := range bodies {
		if b.GetCondition() == nil && b.GetNumerics() == "bit-identical" && bodyAppliesToDevice(b, deviceType) {
			return b, true
		}
	}
	return nil, false
}

// applyTorchCompile rewrites plan so every cataloged call site uses its catalog
// reference body and clears kernel knobs. Dense segments that contain an op
// without a lowerable reference body switch to SEGMENT_RUN_PLAIN_TORCH because
// AOTInductor packages cannot lower those ops.
func applyTorchCompile(plan *planpb.PlanFile, cat *planpb.KernelCatalog, machineKind string) error {
	if cat == nil {
		var err error
		cat, err = kernelplan.DefaultKernelCatalog()
		if err != nil {
			return fmt.Errorf("default kernel catalog: %w", err)
		}
	}
	device, err := kernelplan.DeviceForMachineKind(machineKind)
	if err != nil {
		return fmt.Errorf("resolve device for %q: %w", machineKind, err)
	}
	deviceType := kernelplan.NormalizeDeviceType(device)

	bodiesByOp := make(map[string][]*planpb.KernelBody)
	for _, b := range cat.GetBodies() {
		if b != nil && b.GetOp() != "" {
			bodiesByOp[b.GetOp()] = append(bodiesByOp[b.GetOp()], b)
		}
	}

	for _, prog := range plan.GetPrograms() {
		if prog == nil {
			continue
		}
		prog.Knobs = nil
		sitesByID := make(map[string]*planpb.PlanSite, len(prog.GetSites()))
		for _, site := range prog.GetSites() {
			if site != nil && site.GetId() != "" {
				sitesByID[site.GetId()] = site
			}
		}

		for _, seg := range prog.GetSegments() {
			if seg == nil {
				continue
			}
			seg.PackageKey = ""
			hasUnlowerable := false
			for _, cs := range seg.GetCallSites() {
				if cs == nil || cs.Op == "" {
					continue
				}
				bodies := bodiesByOp[cs.Op]
				if len(bodies) == 0 {
					if !seg.Host {
						hasUnlowerable = true
					}
					continue
				}
				refBody, ok := resolveReferenceBody(bodies, deviceType)
				if !ok {
					return fmt.Errorf("torch-compile: op %q has no reference body in kernel catalog for device %q", cs.Op, deviceType)
				}
				if site := sitesByID[cs.Node]; site != nil {
					site.Body = refBody.GetName()
					site.BodyReason = nil
				}
				if cs.Body != "" {
					cs.Body = refBody.GetName()
					cs.BodyReason = nil
				}
				if !seg.Host && !refBody.GetLowerable() {
					hasUnlowerable = true
				}
			}
			if !seg.Host && hasUnlowerable && kernelplan.SaysPackage(seg.Run) {
				seg.Run = planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH
			}
		}

		if len(prog.Segments) > 0 {
			progForPkg := kernelplan.ProgramWithArtifactMD5(plan, prog)
			pkgs, err := kernelplan.RequiredPackagesForProgram(plan.GetTreeCommit(), progForPkg, prog.Segments, machineKind)
			if err != nil {
				return fmt.Errorf("recompute torch-compile package keys for program %q: %w", prog.GetName(), err)
			}
			pkgKeys := make(map[string]string, len(pkgs))
			for _, pkg := range pkgs {
				pkgKeys[pkg.Name] = pkg.Key
			}
			for _, seg := range prog.Segments {
				if seg != nil {
					seg.PackageKey = pkgKeys[seg.Name]
				}
			}
		}
	}

	plan.PlanHash = ""
	if err := kernelplan.EnsurePlanIdentity(plan); err != nil {
		return fmt.Errorf("recompute torch-compile plan identity: %w", err)
	}
	return nil
}

// cmdPlanEmit emits a physical execution plan (EXPLAIN) for an artifact before execution.
func cmdPlanEmit(ctx context.Context, args []string) error {
	flags := flag.NewFlagSet("plan emit", flag.ContinueOnError)
	flags.Usage = func() {
		if _, err := fmt.Fprintf(flags.Output(), "Usage: vxpu plan emit --artifact DIR [--out FILE] [--rows N,...] [--tree-commit COMMIT] [--catalog PATH] [--table FILE] [--machine NAME | --machine-kind KIND] [--goal pass-through|speed] [--plain-torch | --torch-compile] [--modelstore URL] [--draft-artifact DIR] [--run-record FILE] [--speculation-depth N] [--kv-concurrency N] [--json]\n\nEmit a physical execution plan (EXPLAIN) for an artifact before execution.\n\nFlags:\n"); err != nil {
			return
		}
		flags.PrintDefaults()
	}
	artifact := flags.String("artifact", "", "artifact directory containing decode.pt2, manifest.json, binding.json")
	out := flags.String("out", "plan.pb", "output plan file")
	rowsStr := flags.String("rows", "", "comma-separated row counts to plan for")
	treeCommitFlag := flags.String("tree-commit", buildTreeCommit, "git tree commit")
	catalogPath := flags.String("catalog", "", "path to kernel catalog file or directory")
	tablePath := flags.String("table", "", "path to kernel table JSON file")
	machine := flags.String("machine", "c3d-standard-60", "target machine kind name (catalog machine)")
	machineKind := flags.String("machine-kind", "", "explicit target machine kind (for example, cpu:...:avx512 or gpu:nvidia l4)")
	goalFlag := flags.String("goal", "pass-through", "planning goal: pass-through or speed")
	plainTorch := flags.Bool("plain-torch", false, "force every segment to SEGMENT_RUN_PLAIN_TORCH with no compiled package")
	torchCompile := flags.Bool("torch-compile", false, "compile segments with AOTInductor and CUDA graphs using reference ops instead of custom kernels")
	storeURL := flags.String("modelstore", "", "modelstore URL")
	draftArtifact := flags.String("draft-artifact", "", "separate draft-model artifact directory for speculative decoding")
	runRecordPath := flags.String("run-record", "", "measured run record (PlanFile) providing draft acceptance counts and timings for planner-chosen speculative depth")
	specDepth := flags.Int("speculation-depth", -1, "explicit fixed speculative draft depth override (0 disables speculation; -1 lets the planner choose)")
	kvConcurrency := flags.Int("kv-concurrency", 0, "maximum concurrent full-context sessions to cap the planned KV page pool for (0 defaults to 1)")
	asJSON := flags.Bool("json", false, "output plan as JSON")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *plainTorch && *torchCompile {
		return fmt.Errorf("--plain-torch and --torch-compile are mutually exclusive")
	}
	if *artifact == "" {
		return fmt.Errorf("--artifact is required")
	}
	machineSet := false
	machineKindSet := false
	flags.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "machine":
			machineSet = true
		case "machine-kind":
			machineKindSet = true
		}
	})
	if machineSet && machineKindSet {
		return fmt.Errorf("--machine and --machine-kind are mutually exclusive")
	}
	if *storeURL != "" && (!machineSet || *machine == "") && *machineKind == "" {
		return fmt.Errorf("--machine or --machine-kind is required when querying compile outcomes from store")
	}

	writeJSON, err := shouldWriteJSON(*out, *asJSON)
	if err != nil {
		return err
	}

	treeCommit := *treeCommitFlag
	if treeCommit == "" || treeCommit == "unknown" {
		return fmt.Errorf("tree commit is unknown; build with VCS info or set via -ldflags")
	}

	var mk string
	var targetMachine *machines.Machine
	var gpuMemoryBytes, ramBytes int64
	if *machineKind != "" {
		if _, err := kernelplan.DeviceForMachineKind(*machineKind); err != nil {
			return fmt.Errorf("resolving machine kind %q: %w", *machineKind, err)
		}
		mk = *machineKind
	} else {
		targetMachine, err = machines.Lookup(*machine)
		if err != nil {
			return fmt.Errorf("resolving machine %q: %w", *machine, err)
		}
		mk, err = kernelplan.MachineKind(targetMachine)
		if err != nil {
			return fmt.Errorf("resolving machine %q: %w", *machine, err)
		}
		ramBytes = targetMachine.RAMBytes
		if targetMachine.GPU != nil {
			gpuMemoryBytes = targetMachine.GPU.MemoryBytes
		}
	}
	var store kernelplan.PackageStore
	if *storeURL != "" {
		store = weightstore.New(*storeURL)
	}

	goal, err := kernelplan.ParsePlanGoal(*goalFlag)
	if err != nil {
		return err
	}
	if *torchCompile {
		goal = planpb.PlanGoal_PLAN_GOAL_SPEED
	}

	var rowCounts []int
	if *rowsStr != "" {
		for _, part := range strings.Split(*rowsStr, ",") {
			r, err := strconv.Atoi(part)
			if err != nil || r <= 0 {
				return fmt.Errorf("invalid row count %q: must be positive integer", part)
			}
			rowCounts = append(rowCounts, r)
		}
		if len(rowCounts) == 0 {
			return fmt.Errorf("invalid --rows %q: must specify at least one positive integer", *rowsStr)
		}
	}

	manifestBytes, err := os.ReadFile(filepath.Join(*artifact, "manifest.json"))
	if err != nil {
		return fmt.Errorf("read manifest: %w", err)
	}
	bindingBytes, err := os.ReadFile(filepath.Join(*artifact, "binding.json"))
	if err != nil {
		return fmt.Errorf("read binding: %w", err)
	}

	var decodeGraph []byte
	pt2Path := filepath.Join(*artifact, "decode.pt2")
	switch data, err := os.ReadFile(pt2Path); {
	case err == nil:
		decodeGraph = data
	case !os.IsNotExist(err):
		return fmt.Errorf("read %s: %w", pt2Path, err)
	}

	var verifyGraph []byte
	verifyPath := filepath.Join(*artifact, "verify.pt2")
	switch data, err := os.ReadFile(verifyPath); {
	case err == nil:
		verifyGraph = data
	case !os.IsNotExist(err):
		return fmt.Errorf("read %s: %w", verifyPath, err)
	}

	var cat *planpb.KernelCatalog
	if *catalogPath != "" {
		cat, err = kernelplan.ReadKernelCatalog(*catalogPath)
		if err != nil {
			return fmt.Errorf("read kernel catalog: %w", err)
		}
	}

	var table *planpb.KernelTable
	if *tablePath != "" {
		var tbl planpb.KernelTable
		if err := kernelplan.ReadJSON(*tablePath, &tbl); err != nil {
			return fmt.Errorf("read kernel table: %w", err)
		}
		table = &tbl
	}

	specOpts, err := buildSpeculationOptions(*draftArtifact, *runRecordPath, *specDepth)
	if err != nil {
		return err
	}

	sharding, err := planner.PlanTPUShardingFromJSON(manifestBytes, bindingBytes, targetMachine)
	if err != nil {
		return err
	}

	plan, err := kernelplan.PlanArtifact(ctx, kernelplan.EmitOptions{
		ManifestBytes:     manifestBytes,
		BindingBytes:      bindingBytes,
		DecodeGraph:       decodeGraph,
		VerifyGraph:       verifyGraph,
		TreeCommit:        treeCommit,
		RowCounts:         rowCounts,
		MachineKind:       mk,
		Goal:              goal,
		Catalog:           cat,
		Table:             table,
		Store:             store,
		Speculation:       specOpts,
		Sharding:          sharding,
		GPUMemoryBytes:    gpuMemoryBytes,
		RAMBytes:          ramBytes,
		KVPoolConcurrency: *kvConcurrency,
	})
	if err != nil {
		return fmt.Errorf("emit plan: %w", err)
	}
	if *plainTorch {
		applyPlainTorch(plan)
		if err := kernelplan.EnsurePlanIdentity(plan); err != nil {
			return fmt.Errorf("recompute plain-torch plan identity: %w", err)
		}
	}
	if *torchCompile {
		if err := applyTorchCompile(plan, cat, mk); err != nil {
			return err
		}
	}

	var data []byte
	if writeJSON {
		data, err = kernelplan.MarshalAsJSON(plan)
	} else {
		data, err = kernelplan.Marshal(plan)
	}
	if err != nil {
		return fmt.Errorf("marshal plan: %w", err)
	}

	if *out == "" || *out == "-" {
		_, err := os.Stdout.Write(data)
		return err
	}
	return os.WriteFile(*out, data, 0644)
}

func programHasCompiledPackages(prog *planpb.Program) bool {
	if prog == nil {
		return false
	}
	for _, seg := range prog.GetSegments() {
		if seg == nil {
			continue
		}
		if kernelplan.SaysPackage(seg.GetRun()) || seg.GetPackageKey() != "" {
			return true
		}
	}
	return false
}

func applyPlainTorch(plan *planpb.PlanFile) {
	if plan == nil {
		return
	}
	for _, prog := range plan.GetPrograms() {
		if prog == nil {
			continue
		}
		prog.Knobs = nil
		for _, site := range prog.GetSites() {
			site.Body = "reference"
		}
		for _, seg := range prog.GetSegments() {
			seg.Run = planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH
			seg.PackageKey = ""
		}
	}
	plan.PlanHash = ""
}

// cmdPlanSegments inspects the exported graph in an artifact and lists its
// segments and custom operator call sites.
func cmdPlanSegments(ctx context.Context, args []string) error {
	flags := flag.NewFlagSet("plan segments", flag.ContinueOnError)
	flags.Usage = func() {
		if _, err := fmt.Fprintf(flags.Output(), "Usage: vxpu plan segments --artifact DIR [--out FILE] [--json] [--host-ops]\n\nList the segments and custom operator call sites in an artifact.\n\nFlags:\n"); err != nil {
			return
		}
		flags.PrintDefaults()
	}
	artifact := flags.String("artifact", "", "artifact directory containing decode.pt2")
	outPath := flags.String("out", "", "output file path (default: stdout)")
	asJSON := flags.Bool("json", false, "output report as JSON")
	hostOps := flags.Bool("host-ops", false, "print the set of operators that cut segments")
	if err := flags.Parse(args); err != nil {
		return err
	}

	if *hostOps {
		writeJSON, err := shouldWriteJSON(*outPath, *asJSON)
		if err != nil {
			return err
		}
		ops := kernelplan.HostOpNames()
		var out []byte
		if writeJSON {
			data, err := json.MarshalIndent(ops, "", "  ")
			if err != nil {
				return fmt.Errorf("marshaling host ops: %w", err)
			}
			out = append(data, '\n')
		} else {
			out = []byte(strings.Join(ops, "\n") + "\n")
		}
		if *outPath == "" || *outPath == "-" {
			_, err = os.Stdout.Write(out)
			return err
		}
		return os.WriteFile(*outPath, out, 0644)
	}

	if *artifact == "" {
		return fmt.Errorf("--artifact is required")
	}

	writeJSON, err := shouldWriteJSON(*outPath, *asJSON)
	if err != nil {
		return err
	}

	segments, err := kernelplan.ReadSegments(*artifact)
	if err != nil {
		return fmt.Errorf("read segments: %w", err)
	}

	var out []byte
	if writeJSON {
		data, err := json.MarshalIndent(segments, "", "  ")
		if err != nil {
			return fmt.Errorf("marshaling segments: %w", err)
		}
		out = append(data, '\n')
	} else {
		var buf bytes.Buffer
		for _, seg := range segments {
			kind := "dense"
			if seg.Host {
				kind = "host"
			}
			fmt.Fprintf(&buf, "%s (%s):\n", seg.Name, kind)
			if len(seg.Reads) > 0 {
				var readNames []string
				for _, r := range seg.Reads {
					readNames = append(readNames, fmt.Sprintf("%s (%s)", r.Name, r.Kind))
				}
				fmt.Fprintf(&buf, "  reads: %s\n", strings.Join(readNames, ", "))
			}
			if len(seg.Writes) > 0 {
				var writeNames []string
				for _, w := range seg.Writes {
					if w.Resident != "" {
						writeNames = append(writeNames, fmt.Sprintf("%s -> %s (%s)", w.Name, w.Resident, w.Kind))
					} else {
						writeNames = append(writeNames, fmt.Sprintf("%s (%s)", w.Name, w.Kind))
					}
				}
				fmt.Fprintf(&buf, "  writes: %s\n", strings.Join(writeNames, ", "))
			}
			for _, site := range seg.CallSites {
				if site.Site != "" {
					fmt.Fprintf(&buf, "  %s: %s at %s\n", site.Node, site.Op, site.Site)
				} else {
					fmt.Fprintf(&buf, "  %s: %s\n", site.Node, site.Op)
				}
			}
		}
		out = buf.Bytes()
	}

	if *outPath == "" || *outPath == "-" {
		_, err = os.Stdout.Write(out)
		return err
	}
	return os.WriteFile(*outPath, out, 0644)
}
