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

// vxpu-bench drives the end-to-end L4 model benchmark through modelstore,
// vxpu-agent, vxpu-router, and vxpu ask across --plain-torch, --torch-compile,
// --goal=speed, and optional --draft-model speculation.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"

	"k8s.io/klog/v2"

	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/router"
)

const (
	// defaultPrompt is the default English prompt tokenized for non-tiny benchmark runs.
	defaultPrompt = "Explain how Kubernetes schedules pods onto GPU nodes."
	// defaultTinyPrompts is the default raw token-ID prompt for the synthetic tiny fixture.
	defaultTinyPrompts = "57,146,242,100"
)

// PromptSpec holds the resolved benchmark prompt text (when tokenized) and its token IDs.
type PromptSpec struct {
	// Text is the input prompt text when tokenized from text; empty for raw token-ID overrides.
	Text string
	// TokenIDs is the non-empty sequence of prompt token IDs passed to vxpu ask --prompt-ids.
	TokenIDs []int32
}

type emittedPlans struct {
	// plainTorch is the --plain-torch baseline plan path.
	plainTorch string
	// torchCompile is the --torch-compile plan path.
	torchCompile string
	// optimized is the --goal=speed plan path.
	optimized string
	// speculative is the optional speculative plan path.
	speculative string
	// draftArtDir is the optional exported draft artifact directory.
	draftArtDir string
}

type modeResults struct {
	// baseline is the --plain-torch ask result.
	baseline AskRun
	// torchCompile is the --torch-compile ask result.
	torchCompile AskRun
	// optimized is the --goal=speed ask result.
	optimized AskRun
	// speculative is the optional speculative ask result.
	speculative *AskRun
}

func main() {
	ctx := context.Background()
	if err := run(ctx, os.Args[1:]); err != nil {
		klog.FromContext(ctx).Error(err, "vxpu-bench failed")
		klog.Flush()
		os.Exit(1)
	}
	klog.Flush()
}

func run(ctx context.Context, args []string) error {
	ctx, cancel := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer cancel()

	if len(args) > 0 && args[0] == "merge-site" {
		return runMergeSite(args[1:])
	}

	cfg, err := parseConfig(args, os.Getenv)
	if err != nil {
		return err
	}
	_, err = RunBenchmark(ctx, cfg)
	return err
}

func runMergeSite(args []string) error {
	flags := flag.NewFlagSet("vxpu-bench merge-site", flag.ContinueOnError)
	klog.InitFlags(flags)
	var outDir string
	flags.StringVar(&outDir, "out", "", "output directory for the merged read-only static management UI")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if outDir == "" {
		return errors.New("merge-site requires --out")
	}
	if flags.NArg() == 0 {
		return errors.New("merge-site requires at least one snapshot directory")
	}
	return router.MergeStaticSiteDirs(outDir, flags.Args()...)
}

func parseEnvInt(getenv func(string) string, key string, fallback int) (int, error) {
	v := getenv(key)
	if v == "" {
		return fallback, nil
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return 0, fmt.Errorf("invalid integer for %s=%q: %w", key, v, err)
	}
	return n, nil
}

func parseEnvFloat(getenv func(string) string, key string, fallback float64) (float64, error) {
	v := getenv(key)
	if v == "" {
		return fallback, nil
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil {
		return 0, fmt.Errorf("invalid float for %s=%q: %w", key, v, err)
	}
	return f, nil
}

func envString(getenv func(string) string, key, fallback string) string {
	if v := getenv(key); v != "" {
		return v
	}
	return fallback
}

func defaultConfigFromEnv(getenv func(string) string) (Config, error) {
	stepTokens, errStep := parseEnvInt(getenv, "BENCH_SPEC_STEP_TOKENS", 4)
	baseTokens, errBase := parseEnvInt(getenv, "BENCH_BASELINE_TOKENS", 16)
	optTokens, errOpt := parseEnvInt(getenv, "BENCH_OPTIMIZED_TOKENS", 64)
	warmupTokens, errWarmup := parseEnvInt(getenv, "BENCH_WARMUP_TOKENS", 4)
	profileSteps, errProfile := parseEnvInt(getenv, "BENCH_PROFILE_DECODE_STEPS", 5)
	maxCacheLen, errCache := parseEnvInt(getenv, "BENCH_MAX_CACHE_LEN", 0)
	bandwidthGBs, errBW := parseEnvFloat(getenv, "BENCH_BANDWIDTH_GBS", 300)
	if err := errors.Join(errStep, errBase, errOpt, errWarmup, errProfile, errCache, errBW); err != nil {
		return Config{}, err
	}
	return Config{
		Model:              envString(getenv, "BENCH_MODEL", "Qwen/Qwen3-30B-A3B-GPTQ-Int4"),
		DraftModel:         envString(getenv, "BENCH_DRAFT_MODEL", ""),
		SpecStepTokens:     stepTokens,
		Tiny:               getenv("BENCH_TINY") == "1",
		BaselineTokens:     baseTokens,
		OptimizedTokens:    optTokens,
		WarmupTokens:       warmupTokens,
		ProfileDecodeSteps: profileSteps,
		MaxCacheLen:        maxCacheLen,
		MachineKind:        envString(getenv, "BENCH_MACHINE_KIND", ""),
		BandwidthGBs:       bandwidthGBs,
		Device:             envString(getenv, "BENCH_DEVICE", "cuda"),
		SkipSetup:          getenv("BENCH_SKIP_SETUP") == "1",
		CacheDir:           envString(getenv, "BENCH_CACHE_DIR", ""),
		PackageStoreDir:    envString(getenv, "BENCH_PACKAGE_STORE_DIR", ""),
		OutputDir:          envString(getenv, "BENCH_OUTPUT_DIR", "/tmp/bench-artifacts"),
		MgmtSiteDir:        envString(getenv, "BENCH_MGMT_SITE_DIR", ""),
		Prompt:             envString(getenv, "BENCH_PROMPT", ""),
		Prompts:            envString(getenv, "BENCH_PROMPTS", ""),
		StepSummary:        envString(getenv, "GITHUB_STEP_SUMMARY", ""),
	}, nil
}

func parseConfig(args []string, getenv func(string) string) (Config, error) {
	cfg, err := defaultConfigFromEnv(getenv)
	if err != nil {
		return Config{}, err
	}

	flags := flag.NewFlagSet("vxpu-bench", flag.ContinueOnError)
	klog.InitFlags(flags)
	flags.StringVar(&cfg.Model, "model", cfg.Model, "Hugging Face model repo ID")
	flags.StringVar(&cfg.DraftModel, "draft-model", cfg.DraftModel, "optional draft model repo ID (or 'tiny') for speculative decoding")
	flags.IntVar(&cfg.SpecStepTokens, "step-tokens", cfg.SpecStepTokens, "step-tokens count exported for speculative verification")
	flags.BoolVar(&cfg.Tiny, "tiny", cfg.Tiny, "run against the tiny 3-shard AWQ fixture via local HF mirror")
	flags.IntVar(&cfg.BaselineTokens, "baseline-tokens", cfg.BaselineTokens, "greedy decode tokens for baseline --plain-torch run")
	flags.IntVar(&cfg.OptimizedTokens, "optimized-tokens", cfg.OptimizedTokens, "greedy decode tokens for timed compiled and speed runs")
	flags.IntVar(&cfg.WarmupTokens, "warmup-tokens", cfg.WarmupTokens, "warmup decode tokens before timing")
	flags.IntVar(&cfg.ProfileDecodeSteps, "profile-decode-steps", cfg.ProfileDecodeSteps, "post-run decode steps traced for EXPLAIN ANALYZE GPU timings (0 disables)")
	flags.IntVar(&cfg.MaxCacheLen, "max-cache-len", cfg.MaxCacheLen, "maximum KV cache length (default: 64 for --tiny, else 256)")
	flags.StringVar(&cfg.MachineKind, "machine-kind", cfg.MachineKind, "explicit target machine kind (default: auto-detected)")
	flags.Float64Var(&cfg.BandwidthGBs, "bandwidth-gbs", cfg.BandwidthGBs, "assumed HBM bandwidth ceiling in GB/s")
	flags.StringVar(&cfg.Device, "device", cfg.Device, "execution device: cuda or cpu")
	flags.BoolVar(&cfg.SkipSetup, "skip-setup", cfg.SkipSetup, "skip Python venv setup and reuse existing binaries")
	flags.StringVar(&cfg.CacheDir, "cache-dir", cfg.CacheDir, "cache directory for venvs, HF cache, and run scratch dirs")
	flags.StringVar(&cfg.PackageStoreDir, "package-store-dir", cfg.PackageStoreDir, "persistent modelstore directory for compiled .pt2 packages (default: <cache-dir>/packages)")
	flags.StringVar(&cfg.OutputDir, "output-dir", cfg.OutputDir, "output directory for reports and service logs")
	flags.StringVar(&cfg.MgmtSiteDir, "mgmt-site-dir", cfg.MgmtSiteDir, "output directory for the read-only static management UI snapshot (default: <output-dir>/mgmt-site)")
	flags.StringVar(&cfg.Prompt, "prompt", cfg.Prompt, fmt.Sprintf("text prompt tokenized with the model tokenizer (default for non-tiny: %q; mutually exclusive with --prompts)", defaultPrompt))
	flags.StringVar(&cfg.Prompts, "prompts", cfg.Prompts, fmt.Sprintf("comma-separated raw prompt token IDs (mutually exclusive with --prompt; default for --tiny: %s)", defaultTinyPrompts))
	flags.StringVar(&cfg.StepSummary, "step-summary", cfg.StepSummary, "optional path to append Markdown summary")

	if err := flags.Parse(args); err != nil {
		return Config{}, err
	}
	if flags.NArg() > 0 {
		return Config{}, fmt.Errorf("unexpected positional arguments: %v", flags.Args())
	}
	if cfg.MaxCacheLen == 0 {
		if cfg.Tiny {
			cfg.MaxCacheLen = 64
		} else {
			cfg.MaxCacheLen = 256
		}
	}
	if cfg.MgmtSiteDir == "" {
		cfg.MgmtSiteDir = filepath.Join(cfg.OutputDir, "mgmt-site")
	}
	if cfg.Prompt != "" && cfg.Prompts != "" {
		return Config{}, errors.New("--prompt (BENCH_PROMPT) and --prompts (BENCH_PROMPTS) cannot both be set")
	}
	if cfg.Prompt != "" && strings.TrimSpace(cfg.Prompt) == "" {
		return Config{}, errors.New("--prompt must not be whitespace-only")
	}
	if cfg.Prompt == "" && cfg.Prompts == "" {
		if cfg.Tiny {
			// Avoid prompts that hit an exact BF16 tie in the tiny fixture's MoE top-k router.
			cfg.Prompts = defaultTinyPrompts
		} else {
			cfg.Prompt = defaultPrompt
		}
	}
	if cfg.Prompts != "" {
		if _, err := parsePromptIDs(cfg.Prompts); err != nil {
			return Config{}, err
		}
	}
	return cfg, nil
}

func parsePromptIDs(spec string) ([]int32, error) {
	var ids []int32
	for _, tok := range strings.Split(strings.TrimSpace(spec), ",") {
		tok = strings.TrimSpace(tok)
		if tok == "" {
			continue
		}
		v, err := strconv.ParseInt(tok, 10, 32)
		if err != nil {
			return nil, fmt.Errorf("invalid token ID %q in --prompts: %w", tok, err)
		}
		if v < 0 {
			return nil, fmt.Errorf("negative token ID %d in --prompts", v)
		}
		ids = append(ids, int32(v))
	}
	if len(ids) == 0 {
		return nil, errors.New("--prompts must contain at least one token ID")
	}
	return ids, nil
}

func formatPromptIDs(ids []int32) string {
	parts := make([]string, len(ids))
	for i, id := range ids {
		parts[i] = strconv.FormatInt(int64(id), 10)
	}
	return strings.Join(parts, ",")
}

func resolvePrompt(ctx context.Context, cfg Config, artDir string, tokenize func(context.Context, string, string) ([]int32, error)) (PromptSpec, error) {
	var spec PromptSpec
	var err error
	if cfg.Prompts != "" {
		spec.TokenIDs, err = parsePromptIDs(cfg.Prompts)
	} else {
		spec.Text = cfg.Prompt
		spec.TokenIDs, err = tokenize(ctx, artDir, cfg.Prompt)
	}
	if err != nil {
		return PromptSpec{}, err
	}
	if len(spec.TokenIDs) == 0 {
		return PromptSpec{}, fmt.Errorf("tokenizer produced no token IDs for prompt %q", cfg.Prompt)
	}
	for _, id := range spec.TokenIDs {
		if id < 0 {
			return PromptSpec{}, fmt.Errorf("tokenizer produced negative token ID %d for prompt %q", id, cfg.Prompt)
		}
	}
	if cfg.MaxCacheLen > 0 && len(spec.TokenIDs) >= cfg.MaxCacheLen {
		return PromptSpec{}, fmt.Errorf("prompt length %d must be smaller than --max-cache-len %d", len(spec.TokenIDs), cfg.MaxCacheLen)
	}
	return spec, nil
}

// RunBenchmark executes the full end-to-end benchmark lifecycle and writes reports to cfg.OutputDir.
func RunBenchmark(ctx context.Context, cfg Config) (*BenchReport, error) {
	h, err := NewHarness(ctx, cfg)
	if err != nil {
		return nil, err
	}
	failed := true
	defer func() {
		h.Close(ctx, failed)
	}()

	machineKind, model, draftModel, err := prepareEnvironment(ctx, h, cfg)
	if err != nil {
		return nil, err
	}
	artDir := filepath.Join(h.workDir, "artifact")
	modelID, err := exportTargetArtifact(ctx, h, model, draftModel, artDir)
	if err != nil {
		return nil, err
	}
	promptSpec, err := resolvePrompt(ctx, cfg, artDir, h.TokenizePrompt)
	if err != nil {
		return nil, err
	}
	klog.FromContext(ctx).Info("Resolved benchmark prompt", "prompt", promptSpec.Text, "tokenCount", len(promptSpec.TokenIDs), "tokenIDs", promptSpec.TokenIDs)
	plans, err := emitPlans(ctx, h, machineKind, artDir, draftModel)
	if err != nil {
		return nil, err
	}
	if err := buildRequiredPackages(ctx, h, machineKind, modelID, artDir, draftModel, plans); err != nil {
		return nil, err
	}
	results, err := runModes(ctx, h, artDir, draftModel, formatPromptIDs(promptSpec.TokenIDs), plans)
	if err != nil {
		return nil, err
	}
	explain, err := buildExplainSummary(artDir, plans.optimized, model)
	if err != nil {
		return nil, err
	}
	report, err := BuildReport(ReportInput{
		ArtifactDir:    artDir,
		Model:          model,
		Machine:        h.detectedMachine,
		MachineKind:    machineKind,
		Prompt:         promptSpec.Text,
		PromptTokenIDs: promptSpec.TokenIDs,
		BandwidthGBs:   cfg.BandwidthGBs,
		Baseline:       results.baseline,
		TorchCompile:   &results.torchCompile,
		Optimized:      results.optimized,
		Speculative:    results.speculative,
		DraftModel:     draftModel,
	}, explain)
	if err != nil {
		return nil, err
	}
	if err := finalizeBenchmarkOutputs(ctx, report, cfg.OutputDir, cfg.StepSummary, h.routerMgmtURL, cfg.MgmtSiteDir, h.treeCommit, machineKind, os.Stdout, os.Stderr); err != nil {
		return nil, err
	}
	failed = false
	return report, nil
}

func prepareEnvironment(ctx context.Context, h *Harness, cfg Config) (string, string, string, error) {
	if err := h.Setup(ctx); err != nil {
		return "", "", "", err
	}
	if err := h.EnsureBinaries(ctx); err != nil {
		return "", "", "", err
	}
	machineKind, err := h.DetectMachineKind(ctx)
	if err != nil {
		return "", "", "", err
	}
	model, draftModel := cfg.Model, cfg.DraftModel
	if cfg.Tiny {
		model, draftModel, err = h.StartTinyMirror(ctx)
		if err != nil {
			return "", "", "", err
		}
	}
	if err := h.StartServices(ctx); err != nil {
		return "", "", "", err
	}
	return machineKind, model, draftModel, nil
}

func exportTargetArtifact(ctx context.Context, h *Harness, model, draftModel, artDir string) (string, error) {
	stepTokens := 0
	if draftModel != "" {
		stepTokens = h.cfg.SpecStepTokens
	}
	klog.FromContext(ctx).Info("Exporting weightless artifact", "model", model, "maxCacheLen", h.cfg.MaxCacheLen)
	if err := h.ExportArtifact(ctx, model, artDir, stepTokens); err != nil {
		return "", fmt.Errorf("exporting target artifact: %w", err)
	}
	return readModelID(filepath.Join(artDir, "manifest.json"), "model")
}

func emitPlans(ctx context.Context, h *Harness, machineKind, artDir, draftModel string) (emittedPlans, error) {
	plans := emittedPlans{
		plainTorch:   filepath.Join(h.workDir, "baseline.pb"),
		torchCompile: filepath.Join(h.workDir, "torch-compile.pb"),
		optimized:    filepath.Join(h.workDir, "optimized.pb"),
	}
	emit := func(label, outPath string, modeArgs ...string) error {
		args := append([]string{"plan", "emit", "--artifact", artDir, "--out", outPath}, modeArgs...)
		args = append(args, "--machine-kind", machineKind, "--tree-commit", h.compilerVersion)
		if err := h.RunVxpu(ctx, args...); err != nil {
			return fmt.Errorf("emitting %s plan: %w", label, err)
		}
		return nil
	}
	if err := emit("plain-torch", plans.plainTorch, "--plain-torch"); err != nil {
		return emittedPlans{}, err
	}
	if err := emit("torch-compile", plans.torchCompile, "--torch-compile"); err != nil {
		return emittedPlans{}, err
	}
	if err := emit("speed", plans.optimized, "--goal=speed"); err != nil {
		return emittedPlans{}, err
	}
	if draftModel != "" {
		plans.draftArtDir = filepath.Join(h.workDir, "draft-artifact")
		plans.speculative = filepath.Join(h.workDir, "speculative.pb")
		klog.FromContext(ctx).Info("Exporting weightless draft artifact", "draftModel", draftModel, "maxCacheLen", h.cfg.MaxCacheLen)
		if err := h.ExportArtifact(ctx, draftModel, plans.draftArtDir, 0); err != nil {
			return emittedPlans{}, fmt.Errorf("exporting draft artifact: %w", err)
		}
		if err := emit("speculative", plans.speculative, "--draft-artifact", plans.draftArtDir, "--goal=speed"); err != nil {
			return emittedPlans{}, err
		}
	}
	return plans, nil
}

func runModes(ctx context.Context, h *Harness, artDir, draftModel, promptIDs string, plans emittedPlans) (modeResults, error) {
	log := klog.FromContext(ctx)
	log.Info("Running baseline (--plain-torch) through vxpu-router")
	baseRun, err := h.Ask(ctx, artDir, plans.plainTorch, promptIDs, h.cfg.BaselineTokens)
	if err != nil {
		return modeResults{}, err
	}
	log.Info("Running PyTorch compiled (--torch-compile) through vxpu-router")
	tcRun, err := h.Ask(ctx, artDir, plans.torchCompile, promptIDs, h.cfg.OptimizedTokens)
	if err != nil {
		return modeResults{}, err
	}
	log.Info("Running optimized (--goal=speed) through vxpu-router")
	profileSteps := 0
	if h.cfg.Device == "cuda" && h.cfg.ProfileDecodeSteps > 0 {
		profileSteps = h.cfg.ProfileDecodeSteps
	}
	optRun, err := h.AskWithProfile(ctx, artDir, plans.optimized, promptIDs, h.cfg.OptimizedTokens, profileSteps)
	if err != nil {
		return modeResults{}, err
	}
	res := modeResults{baseline: baseRun, torchCompile: tcRun, optimized: optRun}
	if plans.speculative != "" {
		log.Info("Running speculative (--goal=speed) through vxpu-router", "draftModel", draftModel)
		// plans.speculative already carries the draft program and its artifact path from
		// vxpu plan emit; vxpu ask forbids combining --plan with --draft-artifact.
		specRun, err := h.Ask(ctx, artDir, plans.speculative, promptIDs, h.cfg.OptimizedTokens)
		if err != nil {
			return modeResults{}, err
		}
		res.speculative = &specRun
	}
	return res, nil
}

func buildRequiredPackages(ctx context.Context, h *Harness, machineKind, modelID, artDir, draftModel string, plans emittedPlans) error {
	tcHasPkgs, err := planHasPackages(plans.torchCompile)
	if err != nil {
		return err
	}
	optHasPkgs, err := planHasPackages(plans.optimized)
	if err != nil {
		return err
	}
	var specHasPkgs bool
	if plans.speculative != "" {
		specHasPkgs, err = planHasPackages(plans.speculative)
		if err != nil {
			return err
		}
	}
	if !tcHasPkgs && !optHasPkgs && !specHasPkgs {
		return nil
	}

	klog.FromContext(ctx).Info("Building required compiled packages via vxpu-agent into modelstore")
	targetFiles := []string{"manifest.json", "binding.json", "prefill.pt2", "decode.pt2", "verify.pt2"}
	artRef, err := h.PushArtifact(ctx, artDir, modelID, "bench", targetFiles)
	if err != nil {
		return fmt.Errorf("pushing target artifact to modelstore: %w", err)
	}
	if tcHasPkgs {
		if err := buildPackagesForPlan(ctx, h, plans.torchCompile, artRef, modelID, machineKind); err != nil {
			return fmt.Errorf("building torch-compile packages: %w", err)
		}
	}
	if optHasPkgs {
		if err := buildPackagesForPlan(ctx, h, plans.optimized, artRef, modelID, machineKind); err != nil {
			return fmt.Errorf("building speed packages: %w", err)
		}
	}
	if specHasPkgs {
		if err := buildSpeculativePackages(ctx, h, plans, artRef, modelID, draftModel, machineKind); err != nil {
			return err
		}
	}
	return h.PersistPackages(ctx)
}

func buildSpeculativePackages(ctx context.Context, h *Harness, plans emittedPlans, artRef, modelID, draftModel, machineKind string) error {
	var extra []string
	if plans.draftArtDir != "" {
		draftModelID, err := readModelID(filepath.Join(plans.draftArtDir, "manifest.json"), draftModel)
		if err != nil {
			return err
		}
		draftFiles := []string{"manifest.json", "binding.json", "prefill.pt2", "decode.pt2"}
		draftArtRef, err := h.PushArtifact(ctx, plans.draftArtDir, draftModelID, "bench", draftFiles)
		if err != nil {
			return fmt.Errorf("pushing draft artifact to modelstore: %w", err)
		}
		extra = append(extra,
			"--artifact", kernelplan.ProgramNameDraft+"="+draftArtRef,
			"--model", kernelplan.ProgramNameDraft+"="+draftModelID,
		)
	}
	if err := buildPackagesForPlan(ctx, h, plans.speculative, artRef, modelID, machineKind, extra...); err != nil {
		return fmt.Errorf("building speculative packages: %w", err)
	}
	return nil
}

func buildPackagesForPlan(ctx context.Context, h *Harness, planPath, artRef, modelID, machineKind string, extra ...string) error {
	args := []string{
		"plan", "packages",
		"--plan", planPath,
		"--artifact", artRef,
		"--model", modelID,
		"--modelstore", h.modelstoreURL,
		"--build",
		"--agent", h.agentAddr,
		"--machine-kind", machineKind,
	}
	args = append(args, extra...)
	return h.RunVxpu(ctx, args...)
}
