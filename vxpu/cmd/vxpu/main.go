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

// vxpu runs vXPU artifacts on Kubernetes accelerators.
//
// The client is deliberately free of PyTorch, Python, and CUDA: it
// ships an artifact directory (manifest + weightless graphs, tens of
// MB) to an executor pod — creating the pod on demand — and chats over
// gRPC. Weights never pass through this machine; the executor
// rehydrates them from the manifest's content-addressed references.
//
//	vxpu import Qwen/Qwen3-8B-FP8
//	vxpu models
//	vxpu ask --model Qwen/Qwen3-8B-FP8 "Is the sky blue?"
//	vxpu up      # just the router, for notebooks/clients to connect to
//	vxpu down
package main

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/klog/v2"

	"github.com/gke-labs/generation-ai/vxpu/k8s/crds"
	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

//go:embed router.yaml
var routerManifest string

const maxMessageBytes = 128 * 1024 * 1024

func main() {
	ctx := context.Background()
	code := 0
	if err := run(ctx, os.Args[1:], os.Stdout, os.Stderr); err != nil {
		var exitErr *exitError
		if errors.As(err, &exitErr) {
			code = exitErr.code
		} else {
			cmd := ""
			if len(os.Args) > 1 {
				cmd = os.Args[1]
				if cmd == "toolbox" && len(os.Args) > 2 {
					cmd = "toolbox " + os.Args[2]
				}
			}
			klog.FromContext(ctx).Error(err, "command failed", "command", cmd)
			code = 1
		}
	}
	if code != 0 {
		os.Exit(code)
	}
}

type askSpeculation struct {
	// Depth is the fixed draft depth executed during speculative decode steps.
	Depth int32 `json:"depth"`
	// AcceptedDraftsAStep is the mean number of draft tokens accepted per decode step.
	AcceptedDraftsAStep float64 `json:"accepted_drafts_a_step"`
	// TokensAStreamAStep is the mean number of tokens emitted per decode step.
	TokensAStreamAStep float64 `json:"tokens_a_stream_a_step"`
	// MedianDraftMs is the median host wall time spent proposing draft tokens per speculative step in milliseconds.
	MedianDraftMs float64 `json:"median_draft_ms"`
	// MedianVerifyMs is the median host wall time spent running target verification per speculative step in milliseconds.
	MedianVerifyMs float64 `json:"median_verify_ms"`
}

type askResult struct {
	// PlanHash is the plan identity confirmed by the router for this session.
	PlanHash string `json:"plan_hash,omitempty"`
	// ServingFallback reports whether the session ran on an uncompiled eager
	// fallback plan while compiled AOTInductor packages build in the background.
	ServingFallback bool `json:"serving_fallback,omitempty"`
	// Text is the decoded reply text when running a Chat turn.
	Text string `json:"text,omitempty"`
	// TokenIDs holds the generated token IDs when running a Generate turn via --prompt-ids.
	TokenIDs []int32 `json:"token_ids,omitempty"`
	// FinishReason reports why generation stopped.
	FinishReason pb.FinishReason `json:"-"`
	// Generated is the number of tokens produced by the turn.
	Generated int32 `json:"generated"`
	// PrefillMs is the prefill latency reported by the executor in milliseconds.
	PrefillMs float32 `json:"prefill_ms"`
	// MsPerToken is the decode latency per generated token in milliseconds.
	MsPerToken float32 `json:"ms_per_token"`
	// TokPerSec is the single-stream decode throughput in tokens per second.
	TokPerSec float64 `json:"tok_per_sec"`
	// PeakGPUBytes is the peak GPU memory allocated during the turn in bytes.
	PeakGPUBytes int64 `json:"peak_gpu_bytes"`
	// askSpeculation holds speculative decoding metrics when speculation ran during the turn.
	*askSpeculation
}

func cmdAsk(ctx context.Context, args []string) error {
	log := klog.FromContext(ctx)
	flags := flag.NewFlagSet("ask", flag.ContinueOnError)
	artifact := flags.String("artifact", ".", "artifact directory (manifest.json, binding.json, *.pt2)")
	pod := flags.String("pod", defaultRouterName, "router pod name")
	image := flags.String("image", os.Getenv("VXPU_ROUTER_IMAGE"), "router image (used only if the router has to be created)")
	executorImage := flags.String("executor-image", os.Getenv("VXPU_EXECUTOR_IMAGE"), "executor image (used only if the router has to be created)")
	accelerator := flags.String("accelerator", "nvidia-l4", "GKE accelerator label for the executor pod")
	modelstore := flags.String("modelstore", os.Getenv("VXPU_MODELSTORE_URL"), "modelstore URL for weights")
	externalExecutors := flags.String("external-executor", os.Getenv("VXPU_EXTERNAL_EXECUTORS"), "comma-separated executor addresses outside Kubernetes")
	routerAddr := flags.String("router", "", routerFlagUsage)
	adminRouterAddr := flags.String("admin-router", "", "vxpu-router admin gRPC address exposing vxpu.Executor (required when --profile-decode-steps > 0)")
	model := flags.String("model", "", "an imported model (REPO[@REVISION], see `vxpu import` and `vxpu models`) instead of --artifact")
	planPath := flags.String("plan", "", "physical execution plan file emitted by `vxpu toolbox plan emit`")
	draftArtifact := flags.String("draft-artifact", "", "separate draft-model artifact directory for speculative decoding")
	runRecordPath := flags.String("run-record", "", "measured run record (PlanFile) providing draft acceptance counts for planner-chosen speculative depth")
	specDepth := flags.Int("speculation-depth", -1, "explicit fixed speculative draft depth override (0 disables speculation; -1 lets the planner choose)")
	goalStr := flags.String("goal", "", "plan goal when --plan is unset (pass-through or speed)")
	promptIDsStr := flags.String("prompt-ids", "", "comma-separated token IDs for deterministic greedy Generate instead of Chat")
	warmup := flags.Int("warmup", 0, "untimed warm-up tokens executed on a separate session before the measured turn")
	profileDecodeSteps := flags.Int("profile-decode-steps", 0, "optional post-run GPU kernel profile window (decode steps) for EXPLAIN ANALYZE; requires --prompt-ids and --admin-router; 0 disables profiling")
	asJSON := flags.Bool("json", false, "emit structured JSON stats instead of prose")
	requireCompiled := flags.Bool("require-compiled", false, "wait for compiled AOTInductor packages instead of serving on the eager fallback plan")
	maxNewTokens := flags.Int("max-new-tokens", 96, "tokens per reply")
	timeout := flags.Duration("timeout", 20*time.Minute, "end-to-end timeout (cold loads rehydrate all weights)")
	if err := flags.Parse(args); err != nil {
		return err
	}
	prompt := strings.Join(flags.Args(), " ")
	promptIDs, err := parseAskPromptIDs(*promptIDsStr)
	if err != nil {
		return err
	}
	if prompt == "" && len(promptIDs) == 0 {
		return errors.New("usage: vxpu ask [flags] PROMPT (or --prompt-ids ID,ID,...)")
	}
	if *model != "" && (*planPath != "" || *goalStr != "" || *draftArtifact != "" || *runRecordPath != "" || *specDepth != -1 || *profileDecodeSteps > 0 || strings.TrimSpace(*adminRouterAddr) != "") {
		return errors.New("--model cannot be combined with --plan, --goal, --draft-artifact, --run-record, --speculation-depth, --profile-decode-steps, or --admin-router")
	}
	if *planPath != "" && (*draftArtifact != "" || *runRecordPath != "" || *specDepth != -1) {
		return errors.New("--plan cannot be combined with --draft-artifact, --run-record, or --speculation-depth")
	}
	if *profileDecodeSteps < 0 {
		return fmt.Errorf("--profile-decode-steps must be non-negative, got %d", *profileDecodeSteps)
	}
	if *profileDecodeSteps > 0 && len(promptIDs) == 0 {
		return errors.New("--profile-decode-steps requires --prompt-ids")
	}
	if *profileDecodeSteps > 0 && strings.TrimSpace(*adminRouterAddr) == "" {
		return errors.New("--profile-decode-steps requires --admin-router")
	}
	if err := validateSpeculationDepth(*specDepth); err != nil {
		return err
	}
	planFile, goal, err := resolveAskPlan(*planPath, *goalStr)
	if err != nil {
		return err
	}

	client, done, err := connectRouter(ctx, *routerAddr, *pod, routerSettings{
		image: *image, executorImage: *executorImage, accelerator: *accelerator,
		modelstore: *modelstore, externalExecutors: *externalExecutors,
	})
	if err != nil {
		return err
	}
	defer done()
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()

	statusOut := os.Stdout
	if *asJSON {
		statusOut = os.Stderr
	}
	if *model != "" {
		repo, revision := splitRevision(*model)
		return askByName(ctx, client, repo, revision, prompt, *maxNewTokens, *requireCompiled, *asJSON, os.Stdout, statusOut)
	}
	log.V(2).Info("shipping the artifact", "artifact", *artifact)
	loadOpts := askLoadOptions{
		artifact:        *artifact,
		accelerator:     *accelerator,
		planFile:        planFile,
		goal:            goal,
		draftArtifact:   *draftArtifact,
		runRecordPath:   *runRecordPath,
		specDepth:       *specDepth,
		requireCompiled: *requireCompiled,
	}
	if err := loadArtifactForAsk(ctx, client, loadOpts, statusOut); err != nil {
		return err
	}
	if *warmup > 0 {
		if _, err := runAskTurn(ctx, client, prompt, promptIDs, int32(*warmup), *requireCompiled); err != nil {
			return fmt.Errorf("warmup turn: %w", err)
		}
	}
	started := time.Now()
	res, err := runAskTurn(ctx, client, prompt, promptIDs, int32(*maxNewTokens), *requireCompiled)
	if err != nil {
		return err
	}
	elapsed := time.Since(started)
	if *profileDecodeSteps > 0 {
		adminConn, stopAdmin, err := connectRouterConn(ctx, *adminRouterAddr, "", routerSettings{})
		if err != nil {
			return fmt.Errorf("connecting to --admin-router %s: %w", *adminRouterAddr, err)
		}
		defer stopAdmin()
		if err := runAskProfileTurn(ctx, client, pb.NewExecutorClient(adminConn), promptIDs, int32(*profileDecodeSteps)); err != nil {
			return fmt.Errorf("decode profile turn: %w", err)
		}
	}
	return writeAskResult(os.Stdout, prompt, res, elapsed, *asJSON)
}

// runAskProfileTurn runs a short post-warmup decode trace window on the already-loaded
// engine so the router caches raw GPU kernel timings for EXPLAIN ANALYZE without
// adding profiler overhead to the timed generation turn.
func runAskProfileTurn(ctx context.Context, engine pb.EngineClient, exec pb.ExecutorClient, promptIDs []int32, profileSteps int32) error {
	sess, err := engine.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		return fmt.Errorf("NewSession: %w", err)
	}
	// Run 2 unprofiled warm decode steps plus the requested profiled decode steps,
	// plus 1 for the prefill-emitted first token.
	maxNew := profileSteps + 3
	stream, err := exec.Execute(ctx, &pb.ExecuteRequest{
		Request: &pb.GenerateRequest{
			SessionId:    sess.SessionId,
			InputIds:     promptIDs,
			MaxNewTokens: proto.Int32(maxNew),
			DoSample:     proto.Bool(false),
			IgnoreEos:    proto.Bool(true),
		},
		ProfileDecodeSteps: profileSteps,
	})
	if err != nil {
		return fmt.Errorf("Execute: %w", err)
	}
	for {
		resp, err := stream.Recv()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return fmt.Errorf("Execute recv: %w", err)
		}
		if resp.GetResponse().GetDone() {
			return nil
		}
	}
}

func parseAskPromptIDs(spec string) ([]int32, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return nil, nil
	}
	var ids []int32
	for _, tok := range strings.Split(spec, ",") {
		tok = strings.TrimSpace(tok)
		if tok == "" {
			continue
		}
		v, err := strconv.ParseInt(tok, 10, 32)
		if err != nil {
			return nil, fmt.Errorf("invalid token id %q in --prompt-ids: %w", tok, err)
		}
		ids = append(ids, int32(v))
	}
	if len(ids) == 0 {
		return nil, errors.New("--prompt-ids must contain at least one token id")
	}
	return ids, nil
}

func resolveAskPlan(planPath, goalStr string) (*planpb.PlanFile, planpb.PlanGoal, error) {
	if planPath != "" && goalStr != "" {
		return nil, planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH, errors.New("set either --plan or --goal, not both")
	}
	if planPath != "" {
		pf, err := kernelplan.ReadPlan(planPath)
		if err != nil {
			return nil, planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH, fmt.Errorf("reading --plan: %w", err)
		}
		if err := kernelplan.EnsurePlanIdentity(pf); err != nil {
			return nil, planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH, fmt.Errorf("plan identity: %w", err)
		}
		return pf, planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH, nil
	}
	if goalStr == "" {
		return nil, planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH, nil
	}
	goal, err := kernelplan.ParsePlanGoal(goalStr)
	if err != nil {
		return nil, planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH, err
	}
	return nil, goal, nil
}

type askLoadOptions struct {
	artifact        string
	accelerator     string
	planFile        *planpb.PlanFile
	goal            planpb.PlanGoal
	draftArtifact   string
	runRecordPath   string
	specDepth       int
	requireCompiled bool
}

func loadArtifactForAsk(ctx context.Context, client pb.EngineClient, opts askLoadOptions, out io.Writer) error {
	files := map[string][]byte{}
	for _, name := range []string{"manifest.json", "binding.json", "prefill.pt2", "decode.pt2"} {
		data, err := os.ReadFile(filepath.Join(opts.artifact, name))
		if err != nil {
			return fmt.Errorf("reading artifact: %w", err)
		}
		files[name] = data
	}
	var verifyGraph []byte
	verifyPath := filepath.Join(opts.artifact, "verify.pt2")
	switch data, err := os.ReadFile(verifyPath); {
	case err == nil:
		verifyGraph = data
	case !os.IsNotExist(err):
		return fmt.Errorf("reading artifact %s: %w", verifyPath, err)
	}
	if err := checkShippable(files["manifest.json"]); err != nil {
		return err
	}

	planFile := opts.planFile
	if planFile == nil {
		specOpts, err := buildSpeculationOptions(opts.draftArtifact, opts.runRecordPath, opts.specDepth)
		if err != nil {
			return err
		}
		if specOpts != nil {
			if opts.goal != planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH {
				return fmt.Errorf(
					"combining --goal=%s with --draft-artifact or --speculation-depth requires --plan (emit with 'vxpu toolbox plan emit --goal=%s ...' and build packages with 'vxpu toolbox plan packages --build')",
					opts.goal, opts.goal,
				)
			}
			treeCommit := buildTreeCommit
			if treeCommit == "unknown" {
				treeCommit = ""
			}
			emitted, err := kernelplan.PlanArtifact(ctx, kernelplan.EmitOptions{
				ManifestBytes: files["manifest.json"],
				BindingBytes:  files["binding.json"],
				TreeCommit:    treeCommit,
				MachineKind:   machineKindForAccelerator(opts.accelerator),
				Speculation:   specOpts,
			})
			if err != nil {
				return fmt.Errorf("planning speculation: %w", err)
			}
			// Only attach a client-emitted plan when speculation is active. When
			// speculation resolves to depth 0, leave PlanFile nil so the router
			// probes the executor's actual hardware and package store.
			if emitted.GetSpeculation() != nil {
				planFile = emitted
			}
		}
	}
	if planFile.GetSpeculation().GetDepth() > 0 && len(verifyGraph) == 0 {
		return fmt.Errorf("speculative plan requests depth=%d, but artifact %s does not contain verify.pt2", planFile.GetSpeculation().GetDepth(), opts.artifact)
	}

	graphBytes := len(files["prefill.pt2"]) + len(files["decode.pt2"]) + len(verifyGraph)
	if _, err := fmt.Fprintf(out, "shipping artifact %s (%d MB graphs; weights stay remote)\n",
		opts.artifact, graphBytes/(1024*1024)); err != nil {
		return err
	}

	started := time.Now()
	loadReq := &pb.LoadModelRequest{
		ManifestJson: string(files["manifest.json"]),
		BindingJson:  string(files["binding.json"]),
		PrefillGraph: files["prefill.pt2"],
		DecodeGraph:  files["decode.pt2"],
		VerifyGraph:  verifyGraph,
		PlanFile:     planFile,
		Goal:         opts.goal,
	}
	if opts.requireCompiled {
		loadReq.AllowFallback = proto.Bool(false)
	}
	loadResp, err := client.LoadModel(ctx, loadReq, grpc.WaitForReady(true))
	if err != nil {
		return fmt.Errorf("LoadModel: %w", err)
	}
	if loadResp.GetServingFallback() {
		if _, err := fmt.Fprintf(out, "model loaded in %.1fs (serving eager fallback while compiled packages build)\n", time.Since(started).Seconds()); err != nil {
			return err
		}
	} else {
		if _, err := fmt.Fprintf(out, "model loaded in %.1fs\n", time.Since(started).Seconds()); err != nil {
			return err
		}
	}
	return nil
}

func openAskSession(ctx context.Context, client pb.EngineClient, requireCompiled bool) (*pb.NewSessionResponse, error) {
	started := time.Now()
	req := &pb.NewSessionRequest{}
	if requireCompiled {
		req.AllowFallback = proto.Bool(false)
	}
	for {
		session, err := client.NewSession(ctx, req)
		if err == nil {
			return session, nil
		}
		if !stillLoading(err) {
			return nil, fmt.Errorf("NewSession: %w", err)
		}
		if ctx.Err() != nil {
			return nil, fmt.Errorf("timed out waiting for model load: %w", err)
		}
		if _, err := fmt.Fprintf(os.Stderr, "  loading... (%.0fs: %s)\n", time.Since(started).Seconds(), status.Convert(err).Message()); err != nil {
			return nil, err
		}
		time.Sleep(5 * time.Second)
	}
}

func runAskTurn(ctx context.Context, client pb.EngineClient, prompt string, promptIDs []int32, maxNewTokens int32, requireCompiled bool) (askResult, error) {
	session, err := openAskSession(ctx, client, requireCompiled)
	if err != nil {
		return askResult{}, err
	}
	res := askResult{
		PlanHash:        session.GetPlanHash(),
		ServingFallback: session.GetServingFallback(),
	}
	if len(promptIDs) > 0 {
		stream, err := client.Generate(ctx, &pb.GenerateRequest{
			SessionId:    session.GetSessionId(),
			InputIds:     promptIDs,
			MaxNewTokens: proto.Int32(maxNewTokens),
			DoSample:     proto.Bool(false),
		})
		if err != nil {
			return askResult{}, fmt.Errorf("Generate: %w", err)
		}
		for {
			chunk, err := stream.Recv()
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				return askResult{}, fmt.Errorf("Generate recv: %w", err)
			}
			res.TokenIDs = append(res.TokenIDs, chunk.GetTokenIds()...)
			if chunk.GetDone() {
				res.FinishReason = chunk.GetFinishReason()
				res.Generated = chunk.GetGenerated()
				res.PrefillMs = chunk.GetPrefillMs()
				res.MsPerToken = chunk.GetMsPerToken()
				res.PeakGPUBytes = chunk.GetPeakGpuBytes()
				spec, err := deriveAskSpeculation(chunk.GetSpeculation())
				if err != nil {
					return askResult{}, err
				}
				res.askSpeculation = spec
			}
		}
		if res.MsPerToken > 0 {
			res.TokPerSec = 1000.0 / float64(res.MsPerToken)
		}
		return res, nil
	}
	reply, err := client.Chat(ctx, &pb.ChatRequest{
		SessionId:    session.GetSessionId(),
		Text:         prompt,
		MaxNewTokens: maxNewTokens,
	})
	if err != nil {
		return askResult{}, fmt.Errorf("Chat: %w", err)
	}
	return askResultFromChat(session, reply)
}

func askResultFromChat(session *pb.NewSessionResponse, reply *pb.ChatResponse) (askResult, error) {
	spec, err := deriveAskSpeculation(reply.GetSpeculation())
	if err != nil {
		return askResult{}, err
	}
	res := askResult{
		PlanHash:        session.GetPlanHash(),
		ServingFallback: session.GetServingFallback(),
		Text:            reply.GetText(),
		FinishReason:    reply.GetFinishReason(),
		Generated:       reply.GetGenerated(),
		PrefillMs:       reply.GetPrefillMs(),
		MsPerToken:      reply.GetMsPerToken(),
		PeakGPUBytes:    reply.GetPeakGpuBytes(),
		askSpeculation:  spec,
	}
	if res.MsPerToken > 0 {
		res.TokPerSec = 1000.0 / float64(res.MsPerToken)
	}
	return res, nil
}

func deriveAskSpeculation(spec *pb.SpeculationStats) (*askSpeculation, error) {
	if spec == nil {
		return nil, nil
	}
	metrics, err := kernelplan.DeriveSpeculationMetrics(&planpb.PlanExecutionStats{
		DecodeSteps:        proto.Int64(spec.GetDecodeSteps()),
		DraftedByPosition:  spec.GetDraftedByPosition(),
		AcceptedByPosition: spec.GetAcceptedByPosition(),
	})
	if err != nil {
		return nil, fmt.Errorf("invalid speculation stats from executor: %w", err)
	}
	if !metrics.HasSpeculation {
		return nil, nil
	}
	return &askSpeculation{
		Depth:               spec.GetDepth(),
		AcceptedDraftsAStep: metrics.AcceptedDraftsAStep,
		TokensAStreamAStep:  metrics.TokensAStreamAStep,
		MedianDraftMs:       spec.GetMedianDraftMs(),
		MedianVerifyMs:      spec.GetMedianVerifyMs(),
	}, nil
}

type askResultJSON struct {
	askResult
	// FinishReason reports why generation stopped using a lowercase label such as "eos", "length", or "cache_limit".
	FinishReason string `json:"finish_reason,omitempty"`
}

func truncationNotice(finishReason pb.FinishReason) string {
	switch finishReason {
	case pb.FinishReason_FINISH_REASON_LENGTH:
		return "[truncated: reached max_new_tokens limit]\n"
	case pb.FinishReason_FINISH_REASON_CACHE_LIMIT:
		return "[truncated: reached session KV cache capacity (max_cache_len)]\n"
	default:
		return ""
	}
}

func writeAskResult(out io.Writer, prompt string, res askResult, elapsed time.Duration, asJSON bool) error {
	if asJSON {
		payload := askResultJSON{
			askResult:    res,
			FinishReason: res.FinishReason.Label(),
		}
		data, err := json.MarshalIndent(payload, "", "  ")
		if err != nil {
			return fmt.Errorf("marshal ask result: %w", err)
		}
		_, err = fmt.Fprintln(out, string(data))
		return err
	}
	finishInfo := ""
	if label := res.FinishReason.Label(); label != "" {
		finishInfo = fmt.Sprintf(", finish=%s", label)
	}
	truncation := truncationNotice(res.FinishReason)
	vram := ""
	if res.PeakGPUBytes > 0 {
		vram = fmt.Sprintf(", %.1f MiB peak VRAM", float64(res.PeakGPUBytes)/(1024*1024))
	}
	specInfo := ""
	if res.askSpeculation != nil {
		specInfo = fmt.Sprintf(
			", spec depth=%d accepted=%.2f/step tokens=%.2f/step draft=%.3fms verify=%.3fms",
			res.Depth, res.AcceptedDraftsAStep, res.TokensAStreamAStep, res.MedianDraftMs, res.MedianVerifyMs,
		)
	}
	if len(res.TokenIDs) > 0 {
		_, err := fmt.Fprintf(out, "tokens: %v\n%s(%d tokens%s, %.3f ms/token, %.2f tok/s%s%s, %.1fs round trip)\n",
			res.TokenIDs, truncation, res.Generated, finishInfo, res.MsPerToken, res.TokPerSec, vram, specInfo, elapsed.Seconds())
		return err
	}
	_, err := fmt.Fprintf(out, "\n>>> %s\n%s\n\n%s(%d tokens%s, %.3f ms/token, %.2f tok/s%s%s, %.1fs round trip)\n",
		prompt, res.Text, truncation, res.Generated, finishInfo, res.MsPerToken, res.TokPerSec, vram, specInfo, elapsed.Seconds())
	return err
}

// cmdUp ensures the router is running without loading a model, so
// other clients (e.g. the Python client from a notebook) can connect
// via port-forward or the in-cluster Service.
func cmdUp(ctx context.Context, args []string) error {
	flags := flag.NewFlagSet("up", flag.ContinueOnError)
	pod := flags.String("pod", "vxpu-router", "router pod name")
	image := flags.String("image",
		os.Getenv("VXPU_ROUTER_IMAGE"), "router image")
	executorImage := flags.String("executor-image",
		os.Getenv("VXPU_EXECUTOR_IMAGE"), "executor image")
	accelerator := flags.String("accelerator", "nvidia-l4",
		"GKE accelerator label for the executor pod")
	modelstore := flags.String("modelstore", os.Getenv("VXPU_MODELSTORE_URL"),
		"modelstore URL to keep weights in (empty: the router finds modelstore.modelstore if deployed, else caches weights itself)")
	externalExecutors := flags.String("external-executor", os.Getenv("VXPU_EXTERNAL_EXECUTORS"),
		"comma-separated executor addresses outside Kubernetes (GPU VMs, Macs) that models registered by name are placed on")
	externalModelstore := flags.String("modelstore-external-url", os.Getenv("VXPU_MODELSTORE_EXTERNAL_URL"),
		"modelstore's address for external executors, which cannot resolve its in-cluster Service (empty: they get --modelstore's URL)")
	if err := flags.Parse(args); err != nil {
		return err
	}
	// A running router keeps the settings it was started with unless
	// a flag names a new value: `vxpu up` on its own means "make sure
	// it is running", not "reset it to the defaults".
	set := map[string]bool{}
	flags.Visit(func(f *flag.Flag) { set[f.Name] = true })
	if current, err := podSettings(ctx, *pod); err != nil {
		return err
	} else if current != nil {
		if !set["image"] && current.image != "" {
			*image = current.image
		}
		if !set["executor-image"] && current.executorImage != "" {
			*executorImage = current.executorImage
		}
		if !set["accelerator"] && current.accelerator != "" {
			*accelerator = current.accelerator
		}
		if !set["modelstore"] {
			*modelstore = current.modelstore
		}
		if !set["external-executor"] {
			*externalExecutors = current.externalExecutors
		}
		if !set["modelstore-external-url"] {
			*externalModelstore = current.externalModelstore
		}
	}
	if err := ensurePod(ctx, *pod, routerSettings{image: *image, executorImage: *executorImage, accelerator: *accelerator,
		modelstore: *modelstore, externalExecutors: *externalExecutors, externalModelstore: *externalModelstore}, true); err != nil {
		return fmt.Errorf("ensuring router pod: %w", err)
	}
	serverURI := "k8s://"
	if *pod != defaultRouterName {
		serverURI = "k8s://" + *pod
	}
	fmt.Printf("router %s is ready\n", *pod)
	fmt.Printf("  from the vxpu CLI:        export VXPU_SERVER=%s\n", serverURI)
	fmt.Printf("  from outside the cluster: kubectl port-forward pod/%s 50051:50051\n", *pod)
	fmt.Printf("  from inside the cluster:  %s:50051\n", *pod)
	return nil
}

func cmdDown(ctx context.Context, args []string) error {
	flags := flag.NewFlagSet("down", flag.ContinueOnError)
	pod := flags.String("pod", defaultRouterName, "router pod (and service) name")
	if err := flags.Parse(args); err != nil {
		return err
	}
	return deleteRouterResources(ctx, *pod)
}

// routerSettings are the values a running router was created with.
type routerSettings struct {
	image, executorImage, accelerator, modelstore string
	// externalExecutors is a comma-separated list of host:port addresses for external executors.
	externalExecutors string
	// externalModelstore is the modelstore URL used by external executors.
	externalModelstore string
}

// ensurePod makes sure the router pod is running and ready.
// With reconfigure set (`vxpu up`), ensurePod applies the router manifest
// (ServiceAccount, Role, RoleBinding, Service, Pod) using server-side apply.
// Applying every time keeps an existing router's Service and RBAC current.
// If the API server rejects an in-place update with an invalid error,
// or if the pod has exited, ensurePod deletes and recreates the pod.
// Without reconfigure (`vxpu ask`), ensurePod reuses a running router
// to preserve the accelerator chosen with `up` and retain its weight cache (issue #221).
func ensurePod(ctx context.Context, pod string, want routerSettings, reconfigure bool) error {
	image, executorImage, accelerator := want.image, want.executorImage, want.accelerator
	phase, err := podPhase(ctx, pod)
	if err != nil {
		return err
	}
	if image == "" {
		if phase != "" {
			return waitReady(ctx, pod)
		}
		return fmt.Errorf(
			"router pod %q not found: start it with `vxpu up` (or set VXPU_ROUTER_IMAGE, set %s, or pass --router)",
			pod, serverEnvVar)
	}
	if phase == "Failed" || phase == "Succeeded" {
		fmt.Printf("router pod %s has exited (%s); recreating\n", pod, phase)
		if err := deletePod(ctx, pod); err != nil {
			return err
		}
		phase = ""
	}
	if phase != "" && !reconfigure {
		fmt.Printf("using router %s as it is (run `vxpu up` to change its image or accelerator)\n", pod)
		return waitReady(ctx, pod)
	}
	fmt.Printf("applying router %s (image %s, executor-image %s, accelerator %s, modelstore %q, external executors %q, "+
		"modelstore for them %q)\n", pod, image, executorImage, accelerator, want.modelstore, want.externalExecutors,
		want.externalModelstore)
	if err := applyManifest(ctx, crds.WorkerSessionCRD); err != nil {
		if !apierrors.IsForbidden(err) {
			return err
		}
		klog.FromContext(ctx).Info("Skipping WorkerSession CRD apply due to insufficient permissions; assuming cluster administrator installed it", "error", err)
	}
	manifest := strings.NewReplacer(
		`"NAME"`, fmt.Sprintf("%q", pod),
		`"IMAGE"`, fmt.Sprintf("%q", image),
		`"EXECUTOR_IMAGE"`, fmt.Sprintf("%q", executorImage),
		`"ACCELERATOR"`, fmt.Sprintf("%q", accelerator),
		`"MODELSTORE"`, fmt.Sprintf("%q", want.modelstore),
		`"EXTERNAL_EXECUTORS"`, fmt.Sprintf("%q", want.externalExecutors),
		`"MODELSTORE_EXTERNAL_URL"`, fmt.Sprintf("%q", want.externalModelstore),
	).Replace(routerManifest)
	if err := applyManifest(ctx, manifest); err != nil {
		if errors.Is(err, errPodNeedsRecreate) {
			// Pods are immutable apart from a few fields; recreate.
			fmt.Printf("router pod %s cannot be updated in place; recreating\n", pod)
			if derr := deletePod(ctx, pod); derr != nil {
				return derr
			}
			if err := applyManifest(ctx, manifest); err != nil {
				return err
			}
		} else {
			return err
		}
	}
	return waitReady(ctx, pod)
}

// machineKindForAccelerator maps a CLI --accelerator label to a kernelplan machine kind.
func machineKindForAccelerator(accelerator string) string {
	norm := strings.ToLower(strings.TrimSpace(accelerator))
	if norm == "" || norm == "cpu" {
		return "cpu:unknown"
	}
	return "gpu:" + strings.ReplaceAll(norm, "-", " ")
}

// checkShippable refuses an artifact exported from a local checkpoint
// directory: its manifest binds weights to file:// paths on the
// exporting machine, which an executor elsewhere cannot read. Catching
// it here is better than on the executor, which would already have
// evicted the model it was serving to make room.
func checkShippable(manifestJSON []byte) error {
	var manifest struct {
		Files map[string]struct {
			Source string `json:"source"`
		} `json:"files"`
	}
	if err := json.Unmarshal(manifestJSON, &manifest); err != nil {
		return fmt.Errorf("parsing manifest.json: %w", err)
	}
	for _, f := range manifest.Files {
		if strings.HasPrefix(f.Source, "file://") {
			return fmt.Errorf("artifact binds weights to local files, which the executor cannot read (%s); export from a Hub repo id to ship it, or run it in-process", f.Source)
		}
	}
	return nil
}

// cmdMirror is a deprecated alias for `vxpu import --weights-only`. By default
// it imports weights through vxpu-router over --router or $VXPU_SERVER. When
// --namespace or --service is explicitly supplied, it falls back to direct
// port-forwarding to that modelstore Service.
func cmdMirror(ctx context.Context, args []string) error {
	return runMirrorCommand(ctx, args, os.Stdout, os.Stderr)
}

var startModelstorePortForward = portForwardService

func runMirrorCommand(ctx context.Context, args []string, out, errOut io.Writer) error {
	if _, err := fmt.Fprintln(errOut, `warning: "vxpu mirror" is deprecated; use "vxpu import --weights-only" instead`); err != nil {
		return err
	}
	flags := flag.NewFlagSet("mirror", flag.ContinueOnError)
	flags.SetOutput(errOut)
	pod := flags.String("pod", defaultRouterName, "router pod name")
	routerAddr := flags.String("router", "", routerFlagUsage)
	timeout := flags.Duration("timeout", 2*time.Hour, "how long to wait for the weight import")
	namespace := flags.String("namespace", "modelstore", "legacy: namespace of the modelstore Service (bypasses vxpu-router)")
	service := flags.String("service", "modelstore", "legacy: name of the modelstore Service (bypasses vxpu-router)")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 1 {
		return errors.New("usage: vxpu mirror [flags] REPO[@REVISION]")
	}
	var routerSet, podSet, legacySet bool
	flags.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "router":
			routerSet = true
		case "pod":
			podSet = true
		case "namespace", "service":
			legacySet = true
		}
	})
	if legacySet && (routerSet || podSet) {
		return errors.New("--router and --pod cannot be combined with --namespace or --service")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	if !legacySet {
		client, done, err := connectRouter(ctx, *routerAddr, *pod, envRouterSettings())
		if err != nil {
			return err
		}
		defer done()
		return runImportModel(ctx, client, "import", flags.Arg(0), true, false, defaultJobPoll, nil, nil, out)
	}
	repo, revision := splitRevision(flags.Arg(0))
	if revision == "" {
		revision = "main"
	}
	addr, stop, err := startModelstorePortForward(ctx, *namespace, *service, 80)
	if err != nil {
		return fmt.Errorf("port-forward to modelstore: %w", err)
	}
	defer stop()
	store := weightstore.New("http://" + addr)
	name, err := store.ImportRepo(ctx, repo, revision)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(out, "importing %s@%s weights into modelstore...\n", repo, revision); err != nil {
		return err
	}
	last := weightstore.ModelStatus{}
	for {
		st, err := store.GetModelStatus(ctx, name)
		if err != nil {
			return err
		}
		if st != last {
			if _, err := fmt.Fprintf(out, "  %s: %d/%d files, %s\n", st.Phase, st.FilesImported, st.FilesTotal, formatWeightSize(st.BytesImported)); err != nil {
				return err
			}
			last = st
		}
		switch st.Phase {
		case "Ready":
			_, err := fmt.Fprintf(out, "imported %s@%s: weights only, %s in modelstore\n", repo, revision, formatWeightSize(st.BytesImported))
			return err
		case "Failed":
			return fmt.Errorf("import failed: %s", st.Message)
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(5 * time.Second):
		}
	}
}
