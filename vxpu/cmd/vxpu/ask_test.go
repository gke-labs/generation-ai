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
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"google.golang.org/grpc"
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

type fakeGenerateStream struct {
	grpc.ServerStreamingClient[pb.GenerateResponse]
	chunks []*pb.GenerateResponse
	idx    int
}

func (s *fakeGenerateStream) Recv() (*pb.GenerateResponse, error) {
	if s.idx >= len(s.chunks) {
		return nil, io.EOF
	}
	c := s.chunks[s.idx]
	s.idx++
	return c, nil
}

type fakeAskClient struct {
	pb.EngineClient
	chatResp       *pb.ChatResponse
	generateChunks []*pb.GenerateResponse
}

func (c *fakeAskClient) NewSession(context.Context, *pb.NewSessionRequest, ...grpc.CallOption) (*pb.NewSessionResponse, error) {
	return &pb.NewSessionResponse{SessionId: "s1", PlanHash: "plan-1"}, nil
}

func (c *fakeAskClient) Chat(context.Context, *pb.ChatRequest, ...grpc.CallOption) (*pb.ChatResponse, error) {
	return proto.CloneOf(c.chatResp), nil
}

func (c *fakeAskClient) Generate(context.Context, *pb.GenerateRequest, ...grpc.CallOption) (grpc.ServerStreamingClient[pb.GenerateResponse], error) {
	return &fakeGenerateStream{chunks: c.generateChunks}, nil
}

func TestAskFinishReason(t *testing.T) {
	cases := []struct {
		reason         string
		wantNotice     string
		wantNoTruncate bool
	}{
		{reason: "eos", wantNoTruncate: true},
		{reason: "length", wantNotice: "[truncated: reached max_new_tokens limit]"},
		{reason: "cache_limit", wantNotice: "[truncated: reached session KV cache capacity (max_cache_len)]"},
	}

	for _, tc := range cases {
		t.Run("chat_"+tc.reason, func(t *testing.T) {
			client := &fakeAskClient{
				chatResp: &pb.ChatResponse{
					Text:         "hello",
					Generated:    12,
					PrefillMs:    3.0,
					MsPerToken:   5.0,
					FinishReason: tc.reason,
				},
			}
			res, err := runAskTurn(t.Context(), client, "prompt", nil, 64, false)
			if err != nil {
				t.Fatalf("runAskTurn(chat): %v", err)
			}
			if res.FinishReason != tc.reason {
				t.Fatalf("FinishReason = %q, want %q", res.FinishReason, tc.reason)
			}

			var textBuf bytes.Buffer
			if err := writeAskResult(&textBuf, "prompt", res, time.Second, false); err != nil {
				t.Fatalf("writeAskResult(text): %v", err)
			}
			gotText := textBuf.String()
			if !strings.Contains(gotText, "finish="+tc.reason) {
				t.Errorf("text output missing finish=%s:\n%s", tc.reason, gotText)
			}
			if tc.wantNotice != "" && !strings.Contains(gotText, tc.wantNotice) {
				t.Errorf("text output missing notice %q:\n%s", tc.wantNotice, gotText)
			}
			if tc.wantNoTruncate && strings.Contains(gotText, "[truncated:") {
				t.Errorf("text output unexpectedly contains truncation notice:\n%s", gotText)
			}

			var jsonBuf bytes.Buffer
			if err := writeAskResult(&jsonBuf, "prompt", res, time.Second, true); err != nil {
				t.Fatalf("writeAskResult(json): %v", err)
			}
			var decoded askResult
			if err := json.Unmarshal(jsonBuf.Bytes(), &decoded); err != nil {
				t.Fatalf("unmarshal JSON: %v", err)
			}
			if decoded.FinishReason != tc.reason {
				t.Errorf("JSON finish_reason = %q, want %q", decoded.FinishReason, tc.reason)
			}
		})

		t.Run("generate_"+tc.reason, func(t *testing.T) {
			client := &fakeAskClient{
				generateChunks: []*pb.GenerateResponse{
					{TokenIds: []int32{10, 20}, Done: false},
					{Done: true, FinishReason: tc.reason, Generated: 2, PrefillMs: 4.0, MsPerToken: 8.0},
				},
			}
			res, err := runAskTurn(t.Context(), client, "", []int32{1, 2}, 64, false)
			if err != nil {
				t.Fatalf("runAskTurn(generate): %v", err)
			}
			if res.FinishReason != tc.reason {
				t.Fatalf("FinishReason = %q, want %q", res.FinishReason, tc.reason)
			}

			var textBuf bytes.Buffer
			if err := writeAskResult(&textBuf, "", res, time.Second, false); err != nil {
				t.Fatalf("writeAskResult(text): %v", err)
			}
			gotText := textBuf.String()
			if !strings.Contains(gotText, "finish="+tc.reason) {
				t.Errorf("text output missing finish=%s:\n%s", tc.reason, gotText)
			}
			if tc.wantNotice != "" && !strings.Contains(gotText, tc.wantNotice) {
				t.Errorf("text output missing notice %q:\n%s", tc.wantNotice, gotText)
			}
			if tc.wantNoTruncate && strings.Contains(gotText, "[truncated:") {
				t.Errorf("text output unexpectedly contains truncation notice:\n%s", gotText)
			}
		})
	}
}
