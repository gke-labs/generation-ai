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
	"os"
	"path/filepath"
	"strings"
	"testing"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

func TestCmdPlanVerify_Validation(t *testing.T) {
	tmp := t.TempDir()
	artDir := filepath.Join(tmp, "artifact")
	if err := os.MkdirAll(artDir, 0o755); err != nil {
		t.Fatalf("mkdir artifact: %v", err)
	}
	for name, content := range map[string]string{
		"manifest.json": `{"tensors":{}}`,
		"binding.json":  `{"bound":{},"state":["kv"]}`,
		"prefill.pt2":   "prefill",
		"decode.pt2":    "decode",
	} {
		if err := os.WriteFile(filepath.Join(artDir, name), []byte(content), 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}

	refPath := filepath.Join(tmp, "ref.json")
	optPath := filepath.Join(tmp, "opt.json")
	refBytes, err := kernelplan.MarshalAsJSON(&planpb.PlanFile{ArtifactMd5: "abc", TreeCommit: "c1", Goal: planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH})
	if err != nil {
		t.Fatalf("marshal ref plan: %v", err)
	}
	optBytes, err := kernelplan.MarshalAsJSON(&planpb.PlanFile{ArtifactMd5: "abc", TreeCommit: "c1", Goal: planpb.PlanGoal_PLAN_GOAL_SPEED})
	if err != nil {
		t.Fatalf("marshal opt plan: %v", err)
	}
	if err := os.WriteFile(refPath, refBytes, 0o644); err != nil {
		t.Fatalf("write ref plan: %v", err)
	}
	if err := os.WriteFile(optPath, optBytes, 0o644); err != nil {
		t.Fatalf("write opt plan: %v", err)
	}

	cases := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{
			name:    "missing_artifact",
			args:    []string{"verify", "--executor", "127.0.0.1:50051"},
			wantErr: "--artifact is required",
		},
		{
			name:    "missing_executor",
			args:    []string{"verify", "--artifact", artDir},
			wantErr: "--executor is required",
		},
		{
			name:    "unexpected_positional_args",
			args:    []string{"verify", "--artifact", artDir, "--executor", "127.0.0.1:50051", "--reference-plan", refPath, "--optimized-plan", optPath, "extra"},
			wantErr: "unexpected positional arguments",
		},
		{
			name:    "non_positive_max_new_tokens",
			args:    []string{"verify", "--artifact", artDir, "--executor", "127.0.0.1:50051", "--reference-plan", refPath, "--optimized-plan", optPath, "--max-new-tokens", "0"},
			wantErr: "--max-new-tokens must be positive",
		},
		{
			name:    "op_without_optimized_body",
			args:    []string{"verify", "--artifact", artDir, "--executor", "127.0.0.1:50051", "--reference-plan", refPath, "--optimized-plan", optPath, "--op", "vxpu::int4_linear"},
			wantErr: "optimized body is required",
		},
		{
			name:    "only_reference_plan",
			args:    []string{"verify", "--artifact", artDir, "--executor", "127.0.0.1:50051", "--reference-plan", refPath},
			wantErr: "--reference-plan and --optimized-plan",
		},
		{
			name:    "invalid_prompts",
			args:    []string{"verify", "--artifact", artDir, "--executor", "127.0.0.1:50051", "--prompts", "1,abc"},
			wantErr: "invalid token id",
		},
		{
			name:    "empty_prompts",
			args:    []string{"verify", "--artifact", artDir, "--executor", "127.0.0.1:50051", "--prompts", " ; "},
			wantErr: "--prompts must contain at least one token id",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := cmdPlan(t.Context(), tc.args)
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("cmdPlan(%v) = %v, want substring %q", tc.args, err, tc.wantErr)
			}
		})
	}
}
