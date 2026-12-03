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
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/health/grpc_health_v1"
	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/collections"
)

// dialCompiler connects to the compiler endpoint using creds, or plaintext when
// creds is nil.
func dialCompiler(endpoint string, creds credentials.TransportCredentials) (*grpc.ClientConn, pb.CompilerClient, error) {
	if creds == nil {
		creds = insecure.NewCredentials()
	}
	conn, err := grpc.NewClient(endpoint, grpc.WithTransportCredentials(creds))
	if err != nil {
		return nil, nil, fmt.Errorf("dialing compiler on %s: %w", endpoint, err)
	}
	return conn, pb.NewCompilerClient(conn), nil
}

// CompilerClient orchestrates package compilation by managing a compiler process
// on an agent and sending Compile gRPC requests to its published endpoint.
type CompilerClient struct {
	// agent manages compiler processes on the target machine.
	agent pb.AgentClient

	// store records compilation outcomes and clears successes.
	store PackageStore

	// creds holds gRPC transport credentials for dialing the compiler endpoint, or nil for plaintext.
	creds credentials.TransportCredentials

	// dedup deduplicates concurrent requests for the same compilation inputs.
	dedup *collections.Deduplicator[string, *planpb.PackageReport]
}

// NewCompilerClient returns a CompilerClient that compiles packages using agent and records outcomes in store.
func NewCompilerClient(agent pb.AgentClient, store PackageStore) *CompilerClient {
	if agent == nil {
		panic("kernelplan: agent must not be nil")
	}
	if store == nil {
		panic("kernelplan: store must not be nil")
	}
	return &CompilerClient{
		agent: agent,
		store: store,
		dedup: collections.NewDeduplicator[string, *planpb.PackageReport](),
	}
}

// UseCredentials sets the gRPC transport credentials used when dialing the
// compiler endpoint. When creds is nil, CompilerClient dials over plaintext.
func (c *CompilerClient) UseCredentials(creds credentials.TransportCredentials) {
	c.creds = creds
}

// Compile compiles requested packages for an artifact under a plan by asking the agent
// for a serving compiler process, waiting until the service answers, sending the request,
// and stopping the process when done.
func (c *CompilerClient) Compile(ctx context.Context, model string, req *pb.CompileRequest) (*planpb.PackageReport, error) {
	if model == "" {
		return nil, errors.New("model name is required")
	}
	if req == nil {
		return nil, errors.New("compile request is required")
	}
	if len(req.GetPackages()) == 0 {
		return &planpb.PackageReport{
			MachineKind: req.GetMachineKind(),
		}, nil
	}

	key := compileDedupKey(model, req)
	var leaderCleanupErr error
	report, err := c.dedup.Do(ctx, key, func() (*planpb.PackageReport, bool, error) {
		rep, cleanupErr, compileErr := c.compileDirect(ctx, model, req)
		if cleanupErr != nil {
			leaderCleanupErr = cleanupErr
		}
		if compileErr != nil {
			return nil, false, compileErr
		}
		return rep, true, nil
	})
	if err != nil {
		return nil, err
	}
	if leaderCleanupErr != nil {
		return nil, leaderCleanupErr
	}
	return report, nil
}

func (c *CompilerClient) compileDirect(ctx context.Context, model string, req *pb.CompileRequest) (report *planpb.PackageReport, cleanupErr error, compileErr error) {
	procID := newProcessID()

	// 1. Ask agent for a serving compile process with the staged artifact.
	_, err := c.agent.StartProcess(ctx, &pb.StartProcessRequest{
		Id:       procID,
		Process:  "compiler",
		Artifact: req.GetArtifact(),
	})
	if err != nil {
		return nil, nil, fmt.Errorf("starting compiler process: %w", err)
	}

	// 2. Stop the process when work completes, or caller fails or is cancelled.
	defer func() {
		stopCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
		defer cancel()
		if _, stopErr := c.agent.StopProcess(stopCtx, &pb.StopProcessRequest{Id: procID}); stopErr != nil {
			log := klog.FromContext(ctx)
			log.Error(stopErr, "stopping compiler process", "id", procID)
			if cleanupErr == nil {
				cleanupErr = fmt.Errorf("stopping compiler process %s: %w", procID, stopErr)
			}
		}
	}()

	// 3. Find the endpoint in the process table.
	statusResp, err := c.agent.GetProcess(ctx, &pb.GetProcessRequest{Id: procID})
	if err != nil {
		return nil, cleanupErr, fmt.Errorf("getting compiler process status: %w", err)
	}
	st := statusResp.GetStatus()
	if st == nil {
		return nil, cleanupErr, errors.New("compiler process status is nil")
	}
	endpoint := st.GetEndpoint()
	if endpoint == "" {
		if st.GetState() != "running" || st.GetExitCode() != 0 || st.GetSignal() != 0 {
			return nil, cleanupErr, formatExitedError(st)
		}
		return nil, cleanupErr, fmt.Errorf("compiler process %s has no published endpoint", procID)
	}

	// 4. Connect to published endpoint.
	conn, compClient, err := dialCompiler(endpoint, c.creds)
	if err != nil {
		return nil, cleanupErr, fmt.Errorf("dialing compiler on %s: %w", endpoint, err)
	}
	defer func() {
		if closeErr := conn.Close(); closeErr != nil {
			log := klog.FromContext(ctx)
			log.Error(closeErr, "closing compiler connection", "endpoint", endpoint)
			if cleanupErr == nil {
				cleanupErr = fmt.Errorf("closing compiler connection to %s: %w", endpoint, closeErr)
			}
		}
	}()

	// 5. Establish readiness over the connection.
	if err := c.waitForReady(ctx, procID, conn); err != nil {
		return nil, cleanupErr, err
	}

	// 6. Send the compile request.
	if req.Model == "" {
		req.Model = model
	}
	resp, err := compClient.Compile(ctx, req)
	if err != nil {
		return nil, cleanupErr, fmt.Errorf("compile RPC: %w", err)
	}
	rep := resp.GetReport()
	if rep == nil {
		return nil, cleanupErr, errors.New("compile service returned nil PackageReport")
	}

	// 7. Record outcomes in the package store.
	for _, f := range rep.GetFailed() {
		if err := c.store.RecordCompileFailure(ctx, model, f); err != nil {
			return nil, cleanupErr, fmt.Errorf("recording compile failure: %w", err)
		}
	}
	for _, p := range rep.GetPresent() {
		if err := c.store.ClearCompileFailure(ctx, model, p.GetKey()); err != nil {
			return nil, cleanupErr, fmt.Errorf("clearing compile failure for present package %s: %w", p.GetName(), err)
		}
	}

	// 8. Record per-body outcomes for present packages and isolate distinct
	//    unrecorded bodies from failed packages on the still-running compiler.
	if err := c.recordAndIsolateBodyOutcomes(ctx, compClient, req, rep); err != nil {
		return nil, cleanupErr, err
	}

	return rep, cleanupErr, nil
}

func selectCompileProgram(plan *planpb.PlanFile, program string) *planpb.Program {
	if plan == nil {
		return nil
	}
	if program != "" {
		return ProgramByName(plan, program)
	}
	return PrimaryProgram(plan)
}

// segmentBodyTargets returns the distinct (op, body) pairs chosen in segName,
// each paired with the graph node name of its first call site in segment order.
// It skips call sites without a chosen body in prog.Sites.
func segmentBodyTargets(prog *planpb.Program, segName string) []*pb.BodyCompileTarget {
	if prog == nil || segName == "" {
		return nil
	}
	siteBody := make(map[string]string, len(prog.GetSites()))
	for _, s := range prog.GetSites() {
		if s.GetId() != "" && s.GetBody() != "" {
			siteBody[s.GetId()] = s.GetBody()
		}
	}
	if len(siteBody) == 0 {
		return nil
	}
	var seg *planpb.Segment
	for _, candidate := range prog.GetSegments() {
		if candidate.GetName() == segName {
			seg = candidate
			break
		}
	}
	if seg == nil {
		return nil
	}
	seen := make(map[opBodyKey]bool)
	var targets []*pb.BodyCompileTarget
	for _, cs := range seg.GetCallSites() {
		op := cs.GetOp()
		node := cs.GetNode()
		body := siteBody[node]
		if op == "" || node == "" || body == "" {
			continue
		}
		k := opBodyKey{op: op, body: body}
		if seen[k] {
			continue
		}
		seen[k] = true
		targets = append(targets, &pb.BodyCompileTarget{
			Op:   op,
			Body: body,
			Node: node,
		})
	}
	return targets
}

// collectPackageBodyTargets extracts distinct (op, body) targets for each
// present and failed package in rep from the selected program in plan.
func collectPackageBodyTargets(
	plan *planpb.PlanFile,
	program string,
	rep *planpb.PackageReport,
) (map[string][]*pb.BodyCompileTarget, map[string][]*pb.BodyCompileTarget, bool) {
	prog := selectCompileProgram(plan, program)
	presentTargets := make(map[string][]*pb.BodyCompileTarget, len(rep.GetPresent()))
	failedTargets := make(map[string][]*pb.BodyCompileTarget, len(rep.GetFailed()))
	hasAny := false
	for _, p := range rep.GetPresent() {
		if targets := segmentBodyTargets(prog, p.GetName()); len(targets) > 0 {
			presentTargets[p.GetName()] = targets
			hasAny = true
		}
	}
	for _, f := range rep.GetFailed() {
		name := f.GetPackage().GetName()
		if targets := segmentBodyTargets(prog, name); len(targets) > 0 {
			failedTargets[name] = targets
			hasAny = true
		}
	}
	return presentTargets, failedTargets, hasAny
}

// recordPresentBodyOutcomes records every distinct body in present packages as
// compiling unless known already records it as compiling.
func (c *CompilerClient) recordPresentBodyOutcomes(
	ctx context.Context,
	rep *planpb.PackageReport,
	presentTargets map[string][]*pb.BodyCompileTarget,
	known map[opBodyKey]*planpb.BodyCompileOutcome,
	machineKind string,
	softwareVersion string,
) error {
	for _, p := range rep.GetPresent() {
		for _, t := range presentTargets[p.GetName()] {
			k := opBodyKey{op: t.GetOp(), body: t.GetBody()}
			if prev, ok := known[k]; ok && prev.GetCompiled() {
				continue
			}
			outcome := &planpb.BodyCompileOutcome{
				Op:              t.GetOp(),
				Body:            t.GetBody(),
				MachineKind:     machineKind,
				SoftwareVersion: softwareVersion,
				Compiled:        true,
			}
			if err := c.store.RecordBodyCompileOutcome(ctx, outcome); err != nil {
				return fmt.Errorf("recording body compile outcome for %s/%s: %w", outcome.Op, outcome.Body, err)
			}
			known[k] = outcome
			rep.BodyOutcomes = append(rep.BodyOutcomes, outcome)
		}
	}
	return nil
}

// isolateFailedBodyOutcomes asks compClient to compile each distinct unrecorded
// body from failed packages in isolation and records the returned outcomes.
func (c *CompilerClient) isolateFailedBodyOutcomes(
	ctx context.Context,
	compClient pb.CompilerClient,
	req *pb.CompileRequest,
	rep *planpb.PackageReport,
	failedTargets map[string][]*pb.BodyCompileTarget,
	known map[opBodyKey]*planpb.BodyCompileOutcome,
) error {
	queued := make(map[opBodyKey]bool)
	var toIsolate []*pb.BodyCompileTarget
	for _, f := range rep.GetFailed() {
		for _, t := range failedTargets[f.GetPackage().GetName()] {
			k := opBodyKey{op: t.GetOp(), body: t.GetBody()}
			if _, ok := known[k]; ok || queued[k] {
				continue
			}
			queued[k] = true
			toIsolate = append(toIsolate, t)
		}
	}
	if len(toIsolate) == 0 {
		return nil
	}
	bodiesResp, err := compClient.CompileBodies(ctx, &pb.CompileBodiesRequest{
		Artifact:        req.GetArtifact(),
		Plan:            req.GetPlan(),
		MachineKind:     req.GetMachineKind(),
		SoftwareVersion: req.GetSoftwareVersion(),
		Device:          req.GetDevice(),
		Targets:         toIsolate,
		Program:         req.GetProgram(),
	})
	if err != nil {
		return fmt.Errorf("isolating body compile outcomes: %w", err)
	}
	for _, outcome := range bodiesResp.GetOutcomes() {
		if err := c.store.RecordBodyCompileOutcome(ctx, outcome); err != nil {
			return fmt.Errorf("recording body compile outcome for %s/%s: %w", outcome.GetOp(), outcome.GetBody(), err)
		}
		known[opBodyKey{op: outcome.GetOp(), body: outcome.GetBody()}] = outcome
		rep.BodyOutcomes = append(rep.BodyOutcomes, outcome)
	}
	return nil
}

// logUnattributedPackageFailures logs each failed package whose distinct bodies
// all compiled in isolation, indicating a combination or non-body failure.
func logUnattributedPackageFailures(
	ctx context.Context,
	rep *planpb.PackageReport,
	failedTargets map[string][]*pb.BodyCompileTarget,
	known map[opBodyKey]*planpb.BodyCompileOutcome,
	machineKind string,
	softwareVersion string,
) {
	log := klog.FromContext(ctx)
	for _, f := range rep.GetFailed() {
		targets := failedTargets[f.GetPackage().GetName()]
		if len(targets) == 0 {
			continue
		}
		allCompiled := true
		for _, t := range targets {
			outcome, ok := known[opBodyKey{op: t.GetOp(), body: t.GetBody()}]
			if !ok || !outcome.GetCompiled() {
				allCompiled = false
				break
			}
		}
		if allCompiled {
			log.Info("all bodies in failed package compiled in isolation; failure is not attributable to a single body",
				"package", f.GetPackage().GetName(),
				"machineKind", machineKind,
				"softwareVersion", softwareVersion,
				"bodies", len(targets),
			)
		}
	}
}

// recordAndIsolateBodyOutcomes records compiling bodies from present packages
// and isolates distinct unrecorded bodies from failed packages by calling
// CompileBodies on compClient. Bodies already recorded for the request's
// machine kind and software version cost no new isolated builds.
func (c *CompilerClient) recordAndIsolateBodyOutcomes(
	ctx context.Context,
	compClient pb.CompilerClient,
	req *pb.CompileRequest,
	rep *planpb.PackageReport,
) error {
	for _, outcome := range rep.GetBodyOutcomes() {
		if err := c.store.RecordBodyCompileOutcome(ctx, outcome); err != nil {
			return fmt.Errorf("recording body compile outcome for %s/%s: %w", outcome.GetOp(), outcome.GetBody(), err)
		}
	}

	plan := req.GetPlan()
	machineKind := req.GetMachineKind()
	softwareVersion := req.GetSoftwareVersion()
	if plan == nil || machineKind == "" || softwareVersion == "" {
		return nil
	}

	presentTargets, failedTargets, hasAny := collectPackageBodyTargets(plan, req.GetProgram(), rep)
	if !hasAny {
		return nil
	}

	existing, err := c.store.ListBodyCompileOutcomes(ctx, machineKind)
	if err != nil {
		return fmt.Errorf("listing body compile outcomes: %w", err)
	}
	known := make(map[opBodyKey]*planpb.BodyCompileOutcome, len(existing))
	for _, o := range existing {
		if o.GetMachineKind() == machineKind && o.GetSoftwareVersion() == softwareVersion {
			known[opBodyKey{op: o.GetOp(), body: o.GetBody()}] = o
		}
	}

	if err := c.recordPresentBodyOutcomes(ctx, rep, presentTargets, known, machineKind, softwareVersion); err != nil {
		return err
	}
	if err := c.isolateFailedBodyOutcomes(ctx, compClient, req, rep, failedTargets, known); err != nil {
		return err
	}
	logUnattributedPackageFailures(ctx, rep, failedTargets, known, machineKind, softwareVersion)
	return nil
}

func (c *CompilerClient) waitForReady(ctx context.Context, procID string, conn *grpc.ClientConn) error {
	healthClient := grpc_health_v1.NewHealthClient(conn)

	for {
		if ctx.Err() != nil {
			return c.checkExitedOrCtxErr(ctx, procID)
		}

		// Check whether the process exited before serving.
		statusResp, err := c.agent.GetProcess(ctx, &pb.GetProcessRequest{Id: procID})
		if err != nil {
			if ctx.Err() != nil {
				return c.checkExitedOrCtxErr(ctx, procID)
			}
			return fmt.Errorf("checking compiler process status: %w", err)
		}
		st := statusResp.GetStatus()
		if st == nil {
			return errors.New("compiler process status is nil")
		}
		if st.GetState() != "running" || st.GetExitCode() != 0 || st.GetSignal() != 0 {
			return formatExitedError(st)
		}

		// Check health over the connection.
		resp, checkErr := healthClient.Check(ctx, &grpc_health_v1.HealthCheckRequest{})
		if checkErr == nil && resp.GetStatus() == grpc_health_v1.HealthCheckResponse_SERVING {
			return nil
		}

		select {
		case <-ctx.Done():
			return c.checkExitedOrCtxErr(ctx, procID)
		case <-time.After(50 * time.Millisecond):
		}
	}
}

func (c *CompilerClient) checkExitedOrCtxErr(ctx context.Context, procID string) error {
	lookupCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	if statusResp, err := c.agent.GetProcess(lookupCtx, &pb.GetProcessRequest{Id: procID}); err == nil && statusResp.GetStatus() != nil {
		st := statusResp.GetStatus()
		if st.GetState() != "running" || st.GetExitCode() != 0 || st.GetSignal() != 0 {
			return formatExitedError(st)
		}
	}
	return ctx.Err()
}

func formatExitedError(st *pb.ProcessStatus) error {
	out := strings.TrimSpace(st.GetOutput())
	if out != "" {
		return fmt.Errorf("compiler process %s (exit code %d, signal %d):\n%s",
			st.GetState(), st.GetExitCode(), st.GetSignal(), out)
	}
	return fmt.Errorf("compiler process %s (exit code %d, signal %d)",
		st.GetState(), st.GetExitCode(), st.GetSignal())
}

// compileDedupKey identifies a compilation request for in-flight deduplication.
// It omits req.Plan because each package key already hashes the plan's kernel
// bodies and compiled-in knobs for that segment.
func compileDedupKey(model string, req *pb.CompileRequest) string {
	pkgs := make([]string, len(req.GetPackages()))
	for i, p := range req.GetPackages() {
		pkgs[i] = p.GetName() + "=" + p.GetKey()
	}
	sort.Strings(pkgs)
	return fmt.Sprintf("model=%s;art=%s;prog=%s;mk=%s;ver=%s;dev=%s;par=%d;pkgs=%s",
		model,
		req.GetArtifact(),
		req.GetProgram(),
		req.GetMachineKind(),
		req.GetSoftwareVersion(),
		req.GetDevice(),
		req.GetParallelBuilds(),
		strings.Join(pkgs, ","),
	)
}

func newProcessID() string {
	b := make([]byte, 8)
	if _, err := rand.Read(b); err != nil {
		return fmt.Sprintf("compiler-%d", time.Now().UnixNano())
	}
	return fmt.Sprintf("compiler-%s", hex.EncodeToString(b))
}
