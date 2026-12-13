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
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"google.golang.org/protobuf/proto"
)

func TestAskHelpers(t *testing.T) {
	ids, err := parseAskPromptIDs("3, 11, 27, 42")
	if err != nil || len(ids) != 4 || ids[0] != 3 || ids[3] != 42 {
		t.Fatalf("parseAskPromptIDs = %v, %v", ids, err)
	}
	if _, err := parseAskPromptIDs("not-an-int"); err == nil {
		t.Fatalf("expected error on invalid token id")
	}

	_, goal, err := resolveAskPlan("", "speed")
	if err != nil || goal != planpb.PlanGoal_PLAN_GOAL_SPEED {
		t.Fatalf("resolveAskPlan(speed) = %v, %v", goal, err)
	}
	if _, _, err := resolveAskPlan("/tmp/p.pb", "speed"); err == nil {
		t.Fatalf("expected error when both --plan and --goal are set")
	}

	res := askResult{
		PlanHash: "abc123", TokenIDs: []int32{221, 52}, Generated: 2,
		PrefillMs: 5.0, MsPerToken: 10.0, TokPerSec: 100.0, PeakGPUBytes: 16 * 1024 * 1024,
	}
	var jsonBuf bytes.Buffer
	if err := writeAskResult(&jsonBuf, "", res, time.Second, true); err != nil {
		t.Fatalf("writeAskResult(json): %v", err)
	}
	var decoded askResult
	if err := json.Unmarshal(jsonBuf.Bytes(), &decoded); err != nil || decoded.TokPerSec != 100.0 || decoded.PeakGPUBytes != 16*1024*1024 {
		t.Fatalf("decoded askResult = %+v (err=%v)", decoded, err)
	}

	var textBuf bytes.Buffer
	if err := writeAskResult(&textBuf, "", res, time.Second, false); err != nil {
		t.Fatalf("writeAskResult(text): %v", err)
	}
	if !strings.Contains(textBuf.String(), "100.00 tok/s") || !strings.Contains(textBuf.String(), "16.0 MiB peak VRAM") {
		t.Fatalf("unexpected text output: %s", textBuf.String())
	}
}

func TestLoadArtifactForAsk_RefusesSpeedGoalWithSpeculationWithoutPlan(t *testing.T) {
	artDir := t.TempDir()
	for name, content := range map[string]string{
		"manifest.json": `{"source":{"repo":"org/model"},"config":{"vocab_size":256},"files":{}}`,
		"binding.json":  `{"max_cache_len":64,"step_tokens":4}`,
		"prefill.pt2":   "stub",
		"decode.pt2":    "stub",
		"verify.pt2":    "stub",
	} {
		if err := os.WriteFile(filepath.Join(artDir, name), []byte(content), 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}
	var out bytes.Buffer
	err := loadArtifactForAsk(t.Context(), nil, askLoadOptions{
		artifact:      artDir,
		goal:          planpb.PlanGoal_PLAN_GOAL_SPEED,
		draftArtifact: t.TempDir(),
		specDepth:     -1,
	}, &out)
	if err == nil || !strings.Contains(err.Error(), "requires --plan") {
		t.Fatalf("loadArtifactForAsk(speed + draft without --plan) = %v, want error requiring --plan", err)
	}
}

func TestAskSpeculationTelemetry(t *testing.T) {
	spec, err := deriveAskSpeculation(&pb.SpeculationStats{
		Depth:              3,
		DecodeSteps:        4,
		DraftedByPosition:  []int64{4, 4, 4},
		AcceptedByPosition: []int64{3, 2, 1},
		MedianDraftMs:      proto.Float64(1.25),
		MedianVerifyMs:     proto.Float64(8.5),
	})
	if err != nil {
		t.Fatalf("deriveAskSpeculation: %v", err)
	}
	if spec == nil || spec.Depth != 3 || spec.AcceptedDraftsAStep != 1.5 || spec.TokensAStreamAStep != 2.5 || spec.MedianDraftMs != 1.25 || spec.MedianVerifyMs != 8.5 {
		t.Fatalf("unexpected derived speculation: %+v", spec)
	}

	res := askResult{
		PlanHash:       "spec123",
		TokenIDs:       []int32{1, 2, 3},
		Generated:      3,
		MsPerToken:     4.0,
		TokPerSec:      250.0,
		askSpeculation: spec,
	}
	var jsonBuf bytes.Buffer
	if err := writeAskResult(&jsonBuf, "", res, time.Second, true); err != nil {
		t.Fatalf("writeAskResult(json): %v", err)
	}
	var raw map[string]any
	if err := json.Unmarshal(jsonBuf.Bytes(), &raw); err != nil {
		t.Fatalf("unmarshal ask JSON: %v", err)
	}
	if raw["depth"] != float64(3) || raw["accepted_drafts_a_step"] != 1.5 || raw["tokens_a_stream_a_step"] != 2.5 || raw["median_draft_ms"] != 1.25 || raw["median_verify_ms"] != 8.5 {
		t.Fatalf("unexpected ask JSON speculation fields: %v", raw)
	}

	var textBuf bytes.Buffer
	if err := writeAskResult(&textBuf, "", res, time.Second, false); err != nil {
		t.Fatalf("writeAskResult(text): %v", err)
	}
	if !strings.Contains(textBuf.String(), "spec depth=3 accepted=1.50/step tokens=2.50/step draft=1.250ms verify=8.500ms") {
		t.Fatalf("unexpected ask text output: %s", textBuf.String())
	}

	// Non-speculative run or run with zero drafted tokens omits speculation telemetry.
	noSpec, err := deriveAskSpeculation(&pb.SpeculationStats{
		Depth:              3,
		DecodeSteps:        1,
		DraftedByPosition:  []int64{0, 0, 0},
		AcceptedByPosition: []int64{0, 0, 0},
	})
	if err != nil || noSpec != nil {
		t.Fatalf("deriveAskSpeculation(no drafts) = (%+v, %v), want (nil, nil)", noSpec, err)
	}
}

func TestCmdAsk_ProfileDecodeStepsValidation(t *testing.T) {
	cases := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{
			name:    "requires prompt ids",
			args:    []string{"--profile-decode-steps", "5", "--admin-router", "127.0.0.1:50052", "hello"},
			wantErr: "--profile-decode-steps requires --prompt-ids",
		},
		{
			name:    "requires admin router",
			args:    []string{"--profile-decode-steps", "5", "--prompt-ids", "1,2,3"},
			wantErr: "--profile-decode-steps requires --admin-router",
		},
		{
			name:    "disallows profile steps with model",
			args:    []string{"--model", "Qwen/Qwen3-30B-A3B-GPTQ-Int4", "--prompt-ids", "1,2,3", "--profile-decode-steps", "5", "--admin-router", "127.0.0.1:50052"},
			wantErr: "--model cannot be combined with",
		},
		{
			name:    "disallows admin router with model",
			args:    []string{"--model", "Qwen/Qwen3-30B-A3B-GPTQ-Int4", "--admin-router", "127.0.0.1:50052", "hello"},
			wantErr: "--model cannot be combined with",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := cmdAsk(t.Context(), tc.args)
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("cmdAsk(%v) = %v, want error containing %q", tc.args, err, tc.wantErr)
			}
		})
	}
}

func TestWriteAskResult_FinishReason(t *testing.T) {
	for _, tc := range []struct {
		reason     pb.FinishReason
		wantLabel  string
		wantNotice string
	}{
		{reason: pb.FinishReason_FINISH_REASON_EOS, wantLabel: "eos"},
		{reason: pb.FinishReason_FINISH_REASON_LENGTH, wantLabel: "length", wantNotice: "[truncated: reached max_new_tokens limit]"},
		{reason: pb.FinishReason_FINISH_REASON_CACHE_LIMIT, wantLabel: "cache_limit", wantNotice: "[truncated: reached session KV cache capacity (max_cache_len)]"},
	} {
		t.Run(tc.wantLabel, func(t *testing.T) {
			res := askResult{Text: "hello", FinishReason: tc.reason, Generated: 12, MsPerToken: 5, TokPerSec: 200}
			var proseBuf, jsonBuf bytes.Buffer
			if err := writeAskResult(&proseBuf, "prompt", res, time.Second, false); err != nil {
				t.Fatalf("writeAskResult(prose): %v", err)
			}
			gotProse := proseBuf.String()
			if !strings.Contains(gotProse, "finish="+tc.wantLabel) {
				t.Errorf("prose missing finish=%s:\n%s", tc.wantLabel, gotProse)
			}
			if tc.wantNotice == "" && strings.Contains(gotProse, "[truncated:") {
				t.Errorf("unexpected truncation notice:\n%s", gotProse)
			}
			if tc.wantNotice != "" && !strings.Contains(gotProse, tc.wantNotice) {
				t.Errorf("prose missing notice %q:\n%s", tc.wantNotice, gotProse)
			}

			if err := writeAskResult(&jsonBuf, "prompt", res, time.Second, true); err != nil {
				t.Fatalf("writeAskResult(json): %v", err)
			}
			var decoded askResultJSON
			if err := json.Unmarshal(jsonBuf.Bytes(), &decoded); err != nil {
				t.Fatalf("unmarshal JSON: %v", err)
			}
			if decoded.FinishReason != tc.wantLabel {
				t.Errorf("JSON finish_reason = %q, want %q", decoded.FinishReason, tc.wantLabel)
			}
		})
	}
}
