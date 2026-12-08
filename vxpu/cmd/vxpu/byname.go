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
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"text/tabwriter"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

// Models by name (#357, #1083): `vxpu import` brings a model into modelstore
// and compiles it for the router's executor image, `vxpu models` inspects
// imported, compiled, and serving models, and `vxpu ask --model` opens a
// session on a model by name.

// splitRevision splits REPO[@REVISION].
func splitRevision(ref string) (string, string) {
	if repo, revision, ok := strings.Cut(ref, "@"); ok {
		return repo, revision
	}
	return ref, ""
}

func cmdImport(ctx context.Context, args []string) error {
	return runImportCommand(ctx, "import", args, os.Stdout, os.Stderr)
}

func cmdRegister(ctx context.Context, args []string) error {
	return runImportCommand(ctx, "register", args, os.Stdout, os.Stderr)
}

func runImportCommand(ctx context.Context, cmdName string, args []string, out, errOut io.Writer) error {
	return runImportCommandWithPoll(ctx, cmdName, args, defaultJobPoll, out, errOut)
}

func runImportCommandWithPoll(ctx context.Context, cmdName string, args []string, poll time.Duration, out, errOut io.Writer) error {
	if cmdName == "register" {
		if _, err := fmt.Fprintln(errOut, `warning: "vxpu register" is deprecated; use "vxpu import" instead`); err != nil {
			return err
		}
	}
	flags := flag.NewFlagSet(cmdName, flag.ContinueOnError)
	flags.SetOutput(errOut)
	pod := flags.String("pod", defaultRouterName, "router pod name")
	routerAddr := flags.String("router", "", routerFlagUsage)
	weightsOnly := flags.Bool("weights-only", false, "import model weights into modelstore without compiling a vXPU artifact")
	detach := flags.Bool("detach", false, "start the import job and return its job ID without waiting")
	golden := flags.String("golden", "", "optional golden tokens file to verify against")
	timeout := flags.Duration("timeout", 2*time.Hour, "how long to wait (importing weights and compiling can take a while)")
	plan := map[string]string{}
	flags.Func("plan", "VXPU_NAME=VALUE: a switch the router sends with every load of the model, as the "+
		"environment would set it (repeatable; replaces the model's plan)", func(kv string) error {
		k, v, ok := strings.Cut(kv, "=")
		if !ok || !strings.HasPrefix(k, "VXPU_") {
			return fmt.Errorf("%q: expected VXPU_NAME=VALUE", kv)
		}
		plan[k] = v
		return nil
	})
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 1 {
		return fmt.Errorf("usage: vxpu %s [flags] REPO[@REVISION]", cmdName)
	}
	if *weightsOnly && (len(plan) > 0 || *golden != "") {
		return errors.New("--weights-only cannot be combined with --plan or --golden")
	}
	var goldenDoc *planpb.GoldenFile
	if *golden != "" {
		gf, err := kernelplan.ReadGoldenFile(*golden)
		if err != nil {
			return fmt.Errorf("reading golden file: %w", err)
		}
		goldenDoc = gf
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	client, done, err := connectRouter(ctx, *routerAddr, *pod, envRouterSettings())
	if err != nil {
		return err
	}
	defer done()
	return runImportModel(ctx, client, cmdName, flags.Arg(0), *weightsOnly, *detach, poll, plan, goldenDoc, out)
}

func runImportModel(ctx context.Context, client pb.EngineClient, cmdName, ref string, weightsOnly, detach bool, poll time.Duration, plan map[string]string, goldenDoc *planpb.GoldenFile, out io.Writer) error {
	repo, revision := splitRevision(ref)
	var writeErr error
	switch {
	case weightsOnly:
		_, writeErr = fmt.Fprintf(out, "importing %s weights into modelstore...\n", ref)
	case cmdName == "register":
		_, writeErr = fmt.Fprintf(out, "registering %s (importing weights into modelstore, compiling if needed)...\n", ref)
	default:
		_, writeErr = fmt.Fprintf(out, "importing %s (importing weights into modelstore, compiling if needed)...\n", ref)
	}
	if writeErr != nil {
		return writeErr
	}
	started := time.Now()
	job, err := client.StartImportJob(ctx, &pb.StartImportJobRequest{
		Request: &pb.RegisterModelRequest{
			Model:       repo,
			Revision:    revision,
			Plan:        plan,
			Golden:      goldenDoc,
			WeightsOnly: weightsOnly,
		},
	}, grpc.WaitForReady(true))
	if err != nil {
		return fmt.Errorf("StartImportJob: %w", err)
	}
	if detach {
		if isTerminalJobPhase(job.GetPhase()) {
			if job.GetPhase() != pb.JobPhase_JOB_PHASE_SUCCEEDED {
				return fmt.Errorf("job %s %s: %s", job.GetId(), formatJobPhase(job.GetPhase()), job.GetMessage())
			}
			return writeImportResult(out, cmdName, weightsOnly, plan, job, started)
		}
		stage := job.GetProgress().GetStage()
		if stage == "" {
			stage = formatJobPhase(job.GetPhase())
		}
		if _, err := fmt.Fprintf(out, "started job %s for %s (%s, stage=%s)\n", job.GetId(), job.GetTarget(), formatJobPhase(job.GetPhase()), stage); err != nil {
			return err
		}
		_, err := fmt.Fprintf(out, "Run \"vxpu job --watch %s\" to follow progress.\n", job.GetId())
		return err
	}
	if !isTerminalJobPhase(job.GetPhase()) {
		if _, err := fmt.Fprintf(out, "job %s started for %s\n", job.GetId(), job.GetTarget()); err != nil {
			return err
		}
	}
	job, err = pollJobUntilDone(ctx, client, job, poll, false, out)
	if err != nil {
		return err
	}
	return writeImportResult(out, cmdName, weightsOnly, plan, job, started)
}

func writeImportResult(out io.Writer, cmdName string, weightsOnly bool, plan map[string]string, job *pb.Job, started time.Time) error {
	res := job.GetResult()
	if weightsOnly {
		if res.GetArtifact() != "" {
			_, err := fmt.Fprintf(out, "imported %s@%s (commit %s): weights only, %s in modelstore, existing artifact %s (%.0fs)\n",
				res.GetModel(), res.GetRevision(), res.GetCommit(), formatWeightSize(res.GetWeightBytes()), res.GetArtifact(), time.Since(started).Seconds())
			return err
		}
		_, err := fmt.Fprintf(out, "imported %s@%s (commit %s): weights only, %s in modelstore (%.0fs)\n",
			res.GetModel(), res.GetRevision(), res.GetCommit(), formatWeightSize(res.GetWeightBytes()), time.Since(started).Seconds())
		return err
	}
	how := "already compiled for this engine"
	if res.GetCompiled() {
		how = "compiled"
	}
	past := "imported"
	if cmdName == "register" {
		past = "registered"
	}
	if _, err := fmt.Fprintf(out, "%s %s@%s (commit %s): %s, %.1f GB of weights, artifact %s (%.0fs)\n",
		past, res.GetModel(), res.GetRevision(), res.GetCommit(), how, float64(res.GetWeightBytes())/1e9, res.GetArtifact(), time.Since(started).Seconds()); err != nil {
		return err
	}
	if len(plan) > 0 {
		if _, err := fmt.Fprintf(out, "plan: %v (sent with every load of the model)\n", plan); err != nil {
			return err
		}
	}
	return nil
}

// cmdModels lists all models known to vxpu-router, combining modelstore catalog
// entries with the router's loaded and serving executor state.
func cmdModels(ctx context.Context, args []string) error {
	return runModelsCommand(ctx, args, os.Stdout, os.Stderr)
}

func runModelsCommand(ctx context.Context, args []string, out, errOut io.Writer) error {
	flags := flag.NewFlagSet("models", flag.ContinueOnError)
	flags.SetOutput(errOut)
	pod := flags.String("pod", defaultRouterName, "router pod name")
	routerAddr := flags.String("router", "", routerFlagUsage)
	asJSON := flags.Bool("json", false, "output models as JSON")
	timeout := flags.Duration("timeout", time.Minute, "how long to wait for the router")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return errors.New("usage: vxpu models [flags]")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	client, done, err := connectRouter(ctx, *routerAddr, *pod, envRouterSettings())
	if err != nil {
		return err
	}
	defer done()
	resp, err := client.ListModels(ctx, &pb.ListModelsRequest{}, grpc.WaitForReady(true))
	if err != nil {
		return fmt.Errorf("ListModels: %w", err)
	}
	return writeModelsOutput(out, resp, *asJSON)
}

func writeModelsOutput(out io.Writer, resp *pb.ListModelsResponse, asJSON bool) error {
	if asJSON {
		opts := protojson.MarshalOptions{
			Multiline:     true,
			Indent:        "  ",
			UseProtoNames: true,
		}
		data, err := opts.Marshal(resp)
		if err != nil {
			return fmt.Errorf("marshaling models JSON: %w", err)
		}
		_, err = fmt.Fprintln(out, string(data))
		return err
	}
	if len(resp.GetModels()) == 0 {
		_, err := fmt.Fprintln(out, `No models found. Run "vxpu import REPO" to import a model.`)
		return err
	}
	w := tabwriter.NewWriter(out, 0, 4, 2, ' ', 0)
	if _, err := fmt.Fprintln(w, "MODEL\tREVISION\tCOMMIT\tWEIGHTS\tCOMPILED\tSTATUS"); err != nil {
		return err
	}
	for _, m := range resp.GetModels() {
		rev := m.GetRevision()
		if rev == "" {
			rev = "-"
		}
		compiled := "no"
		if m.GetCompiled() {
			compiled = "yes"
		}
		if _, err := fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t%s\n",
			m.GetModel(), rev, shortCommit(m.GetCommit()), formatModelWeights(m), compiled, formatModelStatus(m)); err != nil {
			return err
		}
	}
	return w.Flush()
}

func shortCommit(commit string) string {
	if commit == "" {
		return "-"
	}
	if len(commit) > 12 {
		return commit[:12]
	}
	return commit
}

func formatWeightSize(b int64) string {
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

func formatModelWeights(m *pb.ModelInfo) string {
	switch m.GetImportPhase() {
	case "Importing":
		return "importing"
	case "Failed":
		return "failed"
	}
	if !m.GetWeightsImported() {
		return "-"
	}
	if m.GetWeightBytes() > 0 {
		return formatWeightSize(m.GetWeightBytes())
	}
	return "ready"
}

func formatModelStatus(m *pb.ModelInfo) string {
	switch m.GetPhase() {
	case pb.InstancePhase_INSTANCE_PHASE_PASSED:
		if m.GetServingExecutors() > 1 {
			return fmt.Sprintf("serving (%d)", m.GetServingExecutors())
		}
		return "serving"
	case pb.InstancePhase_INSTANCE_PHASE_LOADING:
		return "loading"
	case pb.InstancePhase_INSTANCE_PHASE_CHECKING:
		return "checking"
	case pb.InstancePhase_INSTANCE_PHASE_FAILED:
		return "failed"
	case pb.InstancePhase_INSTANCE_PHASE_REFUSED:
		return "refused"
	default:
		return "idle"
	}
}

// envRouterSettings are the router settings the environment gives, for a
// command that creates the router if there is none (as `vxpu ask` does).
func envRouterSettings() routerSettings {
	return routerSettings{image: os.Getenv("VXPU_ROUTER_IMAGE"), executorImage: os.Getenv("VXPU_EXECUTOR_IMAGE"),
		accelerator: "nvidia-l4", modelstore: os.Getenv("VXPU_MODELSTORE_URL"),
		externalExecutors: os.Getenv("VXPU_EXTERNAL_EXECUTORS"), externalModelstore: os.Getenv("VXPU_MODELSTORE_EXTERNAL_URL")}
}

// loadPoll is how often askByName asks again while a model loads.
var loadPoll = 15 * time.Second

// stillLoading reports whether NewSession's error is a state that passes
// on its own: the model compiling an artifact for the current executor image,
// loading on its executor, being reloaded after an eviction, or loading again
// after a failed load. Every other error (not registered, compile failure, no
// modelstore, ...) is final.
func stillLoading(err error) bool {
	msg := status.Convert(err).Message()
	switch status.Code(err) {
	case codes.FailedPrecondition:
		return strings.Contains(msg, "still loading") || strings.Contains(msg, "being reloaded")
	case codes.Unavailable:
		return strings.Contains(msg, "loads it again")
	}
	return false
}

// askByName opens a session on a registered model by name (the router
// loads it the first time; NewSession reports it loading until it is)
// and runs one chat turn.
func askByName(ctx context.Context, client pb.EngineClient, repo, revision, prompt string, maxNewTokens int, requireCompiled, asJSON bool, out, statusOut io.Writer) error {
	started := time.Now()
	req := &pb.NewSessionRequest{Model: repo, Revision: revision}
	if requireCompiled {
		req.AllowFallback = proto.Bool(false)
	}
	var session *pb.NewSessionResponse
	for {
		var err error
		session, err = client.NewSession(ctx, req, grpc.WaitForReady(true))
		if err == nil {
			break
		}
		if !stillLoading(err) {
			return fmt.Errorf("NewSession: %w", err)
		}
		if ctx.Err() != nil {
			return fmt.Errorf("timed out waiting for %s to load: %w", repo, err)
		}
		if _, err := fmt.Fprintf(statusOut, "  loading %s... (%.0fs: %s)\n", repo, time.Since(started).Seconds(), status.Convert(err).Message()); err != nil {
			return err
		}
		time.Sleep(loadPoll)
	}
	if session.GetServingFallback() {
		if _, err := fmt.Fprintf(statusOut, "session on %s ready in %.1fs (serving eager fallback while compiled packages build)\n", repo, time.Since(started).Seconds()); err != nil {
			return err
		}
	} else {
		if _, err := fmt.Fprintf(statusOut, "session on %s ready in %.1fs\n", repo, time.Since(started).Seconds()); err != nil {
			return err
		}
	}
	started = time.Now()
	reply, err := client.Chat(ctx, &pb.ChatRequest{SessionId: session.SessionId, Text: prompt, MaxNewTokens: int32(maxNewTokens)})
	if err != nil {
		return fmt.Errorf("Chat: %w", err)
	}
	res, err := askResultFromChat(session, reply)
	if err != nil {
		return err
	}
	return writeAskResult(out, prompt, res, time.Since(started), asJSON)
}

// cmdStats prints the engine's statistics for a model served by name,
// and with --records writes every stored record (JSON lines; readable by
// `python -m vxpu.expert_stats`).
func cmdStats(ctx context.Context, args []string) error {
	flags := flag.NewFlagSet("stats", flag.ContinueOnError)
	pod := flags.String("pod", defaultRouterName, "router pod name")
	routerAddr := flags.String("router", "", routerFlagUsage)
	records := flags.String("records", "", "also write the stored records to this file (JSON lines; the newest 64 MiB)")
	timeout := flags.Duration("timeout", 5*time.Minute, "how long to wait for the summary")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 1 {
		return fmt.Errorf("usage: vxpu stats [flags] REPO")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	client, done, err := connectRouter(ctx, *routerAddr, *pod, envRouterSettings())
	if err != nil {
		return err
	}
	defer done()
	resp, err := client.GetModelStats(ctx, &pb.GetModelStatsRequest{Model: flags.Arg(0), Records: *records != ""})
	if err != nil {
		return fmt.Errorf("GetModelStats: %w", err)
	}
	fmt.Println(resp.SummaryJson)
	if *records != "" {
		if err := os.WriteFile(*records, []byte(resp.RecordsJsonl+"\n"), 0o644); err != nil {
			return err
		}
		fmt.Printf("records written to %s\n", *records)
	}
	return nil
}

// cmdExplain shows the plan the coordinator chose for a model's last
// load by name, and why (#394).
func cmdExplain(ctx context.Context, args []string) error {
	flags := flag.NewFlagSet("explain", flag.ContinueOnError)
	pod := flags.String("pod", defaultRouterName, "router pod name")
	routerAddr := flags.String("router", "", routerFlagUsage)
	artifact := flags.String("artifact", "", "with --machines: an artifact directory (manifest.json, binding.json) to plan offline")
	fleet := flags.String("machines", "", "plan offline on these machines, from the catalog: TYPE[:COUNT],... (e.g. g2-standard-48:2,c3d-standard-60:2)")
	records := flags.String("records", "", "with --machines: request records (vxpu stats --records) whose expert selections place GPU experts")
	asJSON := flags.Bool("json", false, "with --machines: every candidate in full, as JSON")
	serve := flags.String("serve", "", "with --machines: show the planner searching layouts live, on this address (e.g. :8080)")
	cuts := flags.String("cuts", "", "with --machines: where the step can be cut into ranges (python -m vxpu.cuts ARTIFACT > FILE; default: the artifact's cuts.json, if any)")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *fleet != "" {
		return explainOffline(ctx, *artifact, *fleet, *records, *cuts, *asJSON, *serve)
	}
	if flags.NArg() != 1 {
		return fmt.Errorf("usage: vxpu explain [flags] REPO | vxpu explain --artifact DIR --machines TYPE[:COUNT],...")
	}
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	client, done, err := connectRouter(ctx, *routerAddr, *pod, envRouterSettings())
	if err != nil {
		return err
	}
	defer done()
	resp, err := client.ExplainModel(ctx, &pb.ExplainModelRequest{Model: flags.Arg(0)})
	if err != nil {
		return fmt.Errorf("ExplainModel: %w", err)
	}
	fmt.Println(resp.PlanJson)
	return nil
}
