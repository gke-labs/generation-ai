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
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
)

type planVerifyConfig struct {
	artifactDir  string
	executorAddr string
	refPlanPath  string
	optPlanPath  string
	targetOp     string
	refBody      string
	optBody      string
	machineKind  string
	plainTorch   bool
	prompts      [][]int32
	maxNewTokens int32
	outPath      string
}

func cmdPlanVerify(ctx context.Context, args []string) error {
	cfg, err := parsePlanVerifyFlags(args)
	if err != nil {
		return err
	}
	refPlan, optPlan, err := resolveEquivalencePlans(ctx, cfg)
	if err != nil {
		return err
	}

	conn, err := grpc.NewClient(cfg.executorAddr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return fmt.Errorf("dial executor %s: %w", cfg.executorAddr, err)
	}
	defer func() {
		if cerr := conn.Close(); cerr != nil {
			klog.FromContext(ctx).Error(cerr, "closing executor connection")
		}
	}()

	report, err := planner.VerifyPlanEquivalence(ctx, pb.NewExecutorClient(conn), planner.VerifyEquivalenceOptions{
		ArtifactDir:   cfg.artifactDir,
		ReferencePlan: refPlan,
		OptimizedPlan: optPlan,
		Prompts:       cfg.prompts,
		MaxNewTokens:  cfg.maxNewTokens,
		TargetOp:      cfg.targetOp,
		ReferenceBody: cfg.refBody,
		OptimizedBody: cfg.optBody,
	})
	if err != nil {
		return err
	}
	if err := writeEquivalenceReport(report, cfg.outPath); err != nil {
		return err
	}
	if !report.Equivalent {
		return fmt.Errorf("plans are not equivalent: %s", report.Discrepancy)
	}
	return nil
}

func parsePlanVerifyFlags(args []string) (planVerifyConfig, error) {
	flags := flag.NewFlagSet("plan verify", flag.ContinueOnError)
	flags.Usage = func() {
		if _, err := fmt.Fprintf(flags.Output(), "Usage: vxpu plan verify --artifact DIR --executor HOST:PORT [--reference-plan FILE --optimized-plan FILE | --machine-kind KIND [--op OP --optimized-body BODY]] [--prompts 1,2,3;4,5,6] [--max-new-tokens N] [--out FILE]\n\nExecute an unoptimized reference plan and an optimized plan through an executor and judge equivalence in Go.\n\nFlags:\n"); err != nil {
			return
		}
		flags.PrintDefaults()
	}

	var cfg planVerifyConfig
	var promptsSpec string
	var maxNewTokens int
	flags.StringVar(&cfg.artifactDir, "artifact", "", "path to exported model artifact directory (required)")
	flags.StringVar(&cfg.executorAddr, "executor", "", "executor gRPC address HOST:PORT (required)")
	flags.StringVar(&cfg.refPlanPath, "reference-plan", "", "path to unoptimized reference plan file")
	flags.StringVar(&cfg.optPlanPath, "optimized-plan", "", "path to optimized plan file")
	flags.StringVar(&cfg.targetOp, "op", "", "custom operator to toggle between reference and optimized bodies")
	flags.StringVar(&cfg.refBody, "reference-body", "reference", "kernel body for --op in the reference plan")
	flags.StringVar(&cfg.optBody, "optimized-body", "", "kernel body for --op in the optimized plan")
	flags.StringVar(&cfg.machineKind, "machine-kind", "", "target machine kind when building plans from the artifact")
	flags.BoolVar(&cfg.plainTorch, "plain-torch", false, "force plain-torch segment execution when building plans from the artifact")
	flags.StringVar(&promptsSpec, "prompts", "1,2,3,4", "semicolon-separated prompts of comma-separated token ids")
	flags.IntVar(&maxNewTokens, "max-new-tokens", 16, "greedy decode tokens generated per prompt")
	flags.StringVar(&cfg.outPath, "out", "", "path to write the protojson PlanEquivalenceReport (stdout if empty)")

	if err := flags.Parse(args); err != nil {
		return cfg, err
	}
	if flags.NArg() > 0 {
		return cfg, fmt.Errorf("unexpected positional arguments: %v", flags.Args())
	}
	if cfg.artifactDir == "" {
		return cfg, fmt.Errorf("--artifact is required")
	}
	if cfg.executorAddr == "" {
		return cfg, fmt.Errorf("--executor is required")
	}
	if maxNewTokens <= 0 {
		return cfg, fmt.Errorf("--max-new-tokens must be positive, got %d", maxNewTokens)
	}
	prompts, err := parsePromptsSpec(promptsSpec)
	if err != nil {
		return cfg, err
	}
	cfg.prompts = prompts
	cfg.maxNewTokens = int32(maxNewTokens)
	return cfg, nil
}

func resolveEquivalencePlans(ctx context.Context, cfg planVerifyConfig) (*planpb.PlanFile, *planpb.PlanFile, error) {
	if cfg.refPlanPath != "" || cfg.optPlanPath != "" {
		if cfg.refPlanPath == "" || cfg.optPlanPath == "" {
			return nil, nil, fmt.Errorf("--reference-plan and --optimized-plan must both be provided")
		}
		refPlan, err := kernelplan.ReadPlan(cfg.refPlanPath)
		if err != nil {
			return nil, nil, fmt.Errorf("read reference plan: %w", err)
		}
		if err := kernelplan.EnsurePlanIdentity(refPlan); err != nil {
			return nil, nil, fmt.Errorf("reference plan identity: %w", err)
		}
		optPlan, err := kernelplan.ReadPlan(cfg.optPlanPath)
		if err != nil {
			return nil, nil, fmt.Errorf("read optimized plan: %w", err)
		}
		if err := kernelplan.EnsurePlanIdentity(optPlan); err != nil {
			return nil, nil, fmt.Errorf("optimized plan identity: %w", err)
		}
		return refPlan, optPlan, nil
	}
	refPlan, optPlan, err := planner.BuildEquivalencePlans(ctx, planner.EquivalencePlanOptions{
		ArtifactDir:         cfg.artifactDir,
		MachineKind:         cfg.machineKind,
		TreeCommit:          buildTreeCommit,
		TargetOp:            cfg.targetOp,
		ReferenceBody:       cfg.refBody,
		OptimizedBody:       cfg.optBody,
		ReferencePlainTorch: true,
		OptimizedPlainTorch: cfg.plainTorch,
	})
	if err != nil {
		return nil, nil, fmt.Errorf("build equivalence plans: %w", err)
	}
	return refPlan, optPlan, nil
}

func writeEquivalenceReport(report *planpb.PlanEquivalenceReport, outPath string) error {
	data, err := planner.MarshalEquivalenceReportJSON(report)
	if err != nil {
		return fmt.Errorf("marshal equivalence report: %w", err)
	}
	if outPath != "" && outPath != "-" {
		if err := os.WriteFile(outPath, append(data, '\n'), 0o644); err != nil {
			return fmt.Errorf("write equivalence report: %w", err)
		}
		return nil
	}
	fmt.Println(string(data))
	return nil
}

func parsePromptsSpec(spec string) ([][]int32, error) {
	parts := strings.Split(spec, ";")
	prompts := make([][]int32, 0, len(parts))
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		toks := strings.Split(part, ",")
		ids := make([]int32, 0, len(toks))
		for _, tok := range toks {
			tok = strings.TrimSpace(tok)
			if tok == "" {
				continue
			}
			v, err := strconv.ParseInt(tok, 10, 32)
			if err != nil {
				return nil, fmt.Errorf("invalid token id %q in --prompts: %w", tok, err)
			}
			ids = append(ids, int32(v))
		}
		if len(ids) > 0 {
			prompts = append(prompts, ids)
		}
	}
	if len(prompts) == 0 {
		return nil, fmt.Errorf("--prompts must contain at least one token id")
	}
	return prompts, nil
}
