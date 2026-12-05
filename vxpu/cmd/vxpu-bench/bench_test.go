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
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/protobuf/encoding/protojson"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/router"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

func TestBuildReportActiveBytesAndFormatting(t *testing.T) {
	artDir := t.TempDir()
	manifest := map[string]any{
		"config": map[string]any{
			"num_experts":         4,
			"num_experts_per_tok": 2,
		},
		"tensors": map[string]any{
			"e0": map[string]any{"length": 1024},
			"e1": map[string]any{"length": 1024},
		},
	}
	binding := map[string]any{
		"bound": map[string]any{
			"model.embed_tokens.weight":       map[string]any{"shape": []int{16, 8}, "dtype": "BF16"},
			"model.layers.0.experts.gate_up":  map[string]any{"shape": []int{4, 8, 8}, "dtype": "I8"},
			"model.layers.0.self_attn.q_proj": map[string]any{"length": 512},
		},
		"stacked": map[string]any{
			"experts_down": map[string]any{
				"parts": [][]string{{"e0"}, {"e1"}, {"e0"}, {"e1"}},
			},
		},
	}
	if err := writeJSONFile(filepath.Join(artDir, "manifest.json"), manifest, true); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONFile(filepath.Join(artDir, "binding.json"), binding, true); err != nil {
		t.Fatal(err)
	}

	tc := AskRun{PlanHash: "tc", TokenIDs: []int32{10, 20, 30, 40}, MsPerToken: 5.0, TokPerSec: 200.0, PeakGPUBytes: 2 * 1024 * 1024}
	spec := AskRun{
		PlanHash: "spec", TokenIDs: []int32{10, 20, 30, 40}, MsPerToken: 2.5, TokPerSec: 400.0, PeakGPUBytes: 3 * 1024 * 1024,
		SpeculationTelemetry: &SpeculationTelemetry{
			Depth:               3,
			AcceptedDraftsAStep: 1.75,
			TokensAStreamAStep:  2.75,
			MedianDraftMs:       1.425,
			MedianVerifyMs:      5.375,
		},
	}
	explain := ExplainSummary{TotalSegments: 3, SegmentRun: "SEGMENT_RUN_PACKAGE", TotalCallSites: 10, PlannedCallSites: 10}

	report, err := BuildReport(ReportInput{
		ArtifactDir:    artDir,
		Model:          tinyTargetModelID,
		MachineKind:    "gpu:nvidia l4",
		Prompt:         defaultPrompt,
		PromptTokenIDs: []int32{151644, 872, 198, 840, 1140},
		BandwidthGBs:   300,
		Baseline:       AskRun{PlanHash: "base", TokenIDs: []int32{10, 20, 30}, MsPerToken: 10.0, TokPerSec: 100.0, PeakGPUBytes: 1024 * 1024},
		TorchCompile:   &tc,
		Optimized:      AskRun{PlanHash: "opt", TokenIDs: []int32{10, 20, 30, 40}, MsPerToken: 4.0, TokPerSec: 250.0, PeakGPUBytes: 2 * 1024 * 1024},
		Speculative:    &spec,
		DraftModel:     tinyDraftModelID,
	}, explain)
	if err != nil {
		t.Fatalf("BuildReport: %v", err)
	}

	// embed: 16*8*2 / 16 = 16; prestacked experts: (4*8*8*1 / 4) * 2 = 128; q_proj: 512; stacked: 2 * 1024 = 2048 -> 2704 bytes.
	if report.ActiveBytesPerToken != 2704 {
		t.Errorf("ActiveBytesPerToken = %d, want 2704", report.ActiveBytesPerToken)
	}
	if !report.TokensMatch || report.Speedup != 2.5 || *report.TorchCompileSpeedup != 2.0 || *report.SpeculativeSpeedup != 4.0 {
		t.Errorf("unexpected metrics: tokens_match=%v speedup=%v tc=%v spec=%v", report.TokensMatch, report.Speedup, report.TorchCompileSpeedup, report.SpeculativeSpeedup)
	}

	outDir := t.TempDir()
	summaryPath := filepath.Join(t.TempDir(), "step-summary.md")
	var stdout, stderr bytes.Buffer
	if err := WriteAndVerifyReport(report, outDir, summaryPath, &stdout, &stderr); err != nil {
		t.Fatalf("WriteAndVerifyReport: %v", err)
	}
	rawJSON, err := os.ReadFile(filepath.Join(outDir, "bench-report.json"))
	if err != nil {
		t.Fatalf("reading bench-report.json: %v", err)
	}
	var roundTrip map[string]any
	if err := json.Unmarshal(rawJSON, &roundTrip); err != nil {
		t.Fatalf("unmarshaling bench-report.json: %v", err)
	}
	if roundTrip["prompt"] != defaultPrompt {
		t.Errorf("bench-report.json prompt = %v, want %q", roundTrip["prompt"], defaultPrompt)
	}
	if gotIDs, ok := roundTrip["prompt_token_ids"].([]any); !ok || len(gotIDs) != 5 || gotIDs[0] != float64(151644) || gotIDs[4] != float64(1140) {
		t.Errorf("bench-report.json prompt_token_ids = %v, want [151644 872 198 840 1140]", roundTrip["prompt_token_ids"])
	}
	if roundTrip["tokens_match"] != true || roundTrip["torch_compile_tokens_match"] != true || roundTrip["speculative_tokens_match"] != true {
		t.Errorf("unexpected token match flags: %v", roundTrip)
	}
	specJSON, ok := roundTrip["speculative"].(map[string]any)
	if !ok {
		t.Fatalf("missing speculative section in bench-report.json: %v", roundTrip)
	}
	if specJSON["depth"] != float64(3) ||
		specJSON["accepted_drafts_a_step"] != 1.75 ||
		specJSON["tokens_a_stream_a_step"] != 2.75 ||
		specJSON["median_draft_ms"] != 1.425 ||
		specJSON["median_verify_ms"] != 5.375 {
		t.Errorf("unexpected speculative telemetry in bench-report.json: %v", specJSON)
	}
	optJSON, ok := roundTrip["optimized"].(map[string]any)
	if !ok {
		t.Fatalf("missing optimized section in bench-report.json: %v", roundTrip)
	}
	for _, key := range []string{"depth", "accepted_drafts_a_step", "tokens_a_stream_a_step", "median_draft_ms", "median_verify_ms"} {
		if _, exists := optJSON[key]; exists {
			t.Errorf("unexpected speculative field %q on optimized section: %v", key, optJSON)
		}
	}
	stepBytes, err := os.ReadFile(summaryPath)
	if err != nil {
		t.Fatalf("reading step summary: %v", err)
	}
	wantPromptLine := "- **Prompt**: `\"Explain how Kubernetes schedules pods onto GPU nodes.\"` (5 tokens)"
	if !strings.Contains(string(stepBytes), wantPromptLine) {
		t.Errorf("step summary missing prompt line:\ngot:\n%s\nwant substring:\n%s", string(stepBytes), wantPromptLine)
	}
	if !strings.Contains(string(stepBytes), "| Speculative (`--goal=speed` + `tiny/qwen3-draft`) |") {
		t.Errorf("step summary missing speculative row: %s", string(stepBytes))
	}
	wantBreakdown := "- **Depth**: 3, **Accepted drafts/step**: 1.75, **Tokens/step**: 2.75, **Median draft**: 1.425 ms, **Median verify**: 5.375 ms"
	if !strings.Contains(string(stepBytes), "### Speculative Breakdown") || !strings.Contains(string(stepBytes), wantBreakdown) {
		t.Errorf("step summary missing speculative breakdown:\ngot:\n%s\nwant substring:\n%s", string(stepBytes), wantBreakdown)
	}
}

func TestSpeculativeTelemetryOmittedWithoutDraftAndRoundTripsZeroAccepted(t *testing.T) {
	artDir := t.TempDir()
	if err := writeJSONFile(filepath.Join(artDir, "manifest.json"), map[string]any{}, false); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONFile(filepath.Join(artDir, "binding.json"), map[string]any{}, false); err != nil {
		t.Fatal(err)
	}

	// Without --draft-model, bench-report.json omits the speculative section and
	// bench-summary.md omits the Speculative Breakdown section.
	noSpecReport, err := BuildReport(ReportInput{
		ArtifactDir:  artDir,
		Model:        "m",
		MachineKind:  "gpu:nvidia l4",
		BandwidthGBs: 300,
		Baseline:     AskRun{TokenIDs: []int32{1, 2, 3}, MsPerToken: 10.0, TokPerSec: 100.0},
		Optimized:    AskRun{TokenIDs: []int32{1, 2, 3, 4}, MsPerToken: 4.0, TokPerSec: 250.0},
	}, ExplainSummary{})
	if err != nil {
		t.Fatalf("BuildReport(no draft): %v", err)
	}
	rawNoSpec, err := json.Marshal(noSpecReport)
	if err != nil {
		t.Fatalf("marshal no-spec report: %v", err)
	}
	var decodedNoSpec map[string]any
	if err := json.Unmarshal(rawNoSpec, &decodedNoSpec); err != nil {
		t.Fatalf("unmarshal no-spec report: %v", err)
	}
	if _, exists := decodedNoSpec["speculative"]; exists {
		t.Errorf("expected speculative section omitted without --draft-model: %v", decodedNoSpec)
	}
	if md := FormatMarkdown(noSpecReport); strings.Contains(md, "Speculative Breakdown") {
		t.Errorf("expected Speculative Breakdown omitted without --draft-model:\n%s", md)
	}

	// Verify AskRun JSON round-trips zero accepted_drafts_a_step without dropping it.
	askJSON := `{"token_ids":[1,2,3],"generated":3,"ms_per_token":12.5,"tok_per_sec":80,"depth":2,"accepted_drafts_a_step":0,"tokens_a_stream_a_step":1,"median_draft_ms":2.1,"median_verify_ms":10.4}`
	var run AskRun
	if err := json.Unmarshal([]byte(askJSON), &run); err != nil {
		t.Fatalf("unmarshal AskRun: %v", err)
	}
	if run.SpeculationTelemetry == nil || run.Depth != 2 || run.AcceptedDraftsAStep != 0 || run.TokensAStreamAStep != 1.0 || run.MedianDraftMs != 2.1 || run.MedianVerifyMs != 10.4 {
		t.Fatalf("unexpected AskRun speculation telemetry: %+v", run.SpeculationTelemetry)
	}
	reencoded, err := json.Marshal(run)
	if err != nil {
		t.Fatalf("marshal AskRun: %v", err)
	}
	if !strings.Contains(string(reencoded), `"accepted_drafts_a_step":0`) {
		t.Errorf("expected zero accepted_drafts_a_step preserved in JSON: %s", string(reencoded))
	}
}

func TestWriteAndVerifyReportTokenMismatch(t *testing.T) {
	artDir := t.TempDir()
	if err := writeJSONFile(filepath.Join(artDir, "manifest.json"), map[string]any{}, false); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONFile(filepath.Join(artDir, "binding.json"), map[string]any{}, false); err != nil {
		t.Fatal(err)
	}
	spec := AskRun{TokenIDs: []int32{1, 2, 99}, MsPerToken: 2.0, TokPerSec: 500.0}
	report, err := BuildReport(ReportInput{
		ArtifactDir:  artDir,
		Model:        "m",
		MachineKind:  "gpu:nvidia l4",
		BandwidthGBs: 300,
		Baseline:     AskRun{TokenIDs: []int32{1, 2, 3}, MsPerToken: 10.0, TokPerSec: 100.0},
		Optimized:    AskRun{TokenIDs: []int32{1, 2, 3, 4}, MsPerToken: 4.0, TokPerSec: 250.0},
		Speculative:  &spec,
	}, ExplainSummary{})
	if err != nil {
		t.Fatalf("BuildReport: %v", err)
	}
	if report.TokensMatch || report.SpeculativeTokensMatch == nil || *report.SpeculativeTokensMatch {
		t.Fatalf("expected mismatch flags false, got tokens_match=%v spec=%v", report.TokensMatch, report.SpeculativeTokensMatch)
	}

	outDir := t.TempDir()
	var stdout, stderr bytes.Buffer
	if err := WriteAndVerifyReport(report, outDir, "", &stdout, &stderr); err == nil {
		t.Fatal("expected WriteAndVerifyReport to fail on token mismatch")
	}
	if !strings.Contains(stderr.String(), "greedy token mismatch (speculative)") {
		t.Errorf("stderr = %q, want speculative mismatch error", stderr.String())
	}
	if _, err := os.Stat(filepath.Join(outDir, "bench-report.json")); err != nil {
		t.Errorf("expected bench-report.json to be written even on mismatch: %v", err)
	}
}

func TestBuildCmdEnvLibPathList(t *testing.T) {
	lookup := func(env []string, key string) string {
		prefix := key + "="
		for _, entry := range env {
			if after, ok := strings.CutPrefix(entry, prefix); ok {
				return after
			}
		}
		return ""
	}

	// A longer path prefix such as /usr/local/nvidia/lib64/stubs must not suppress prepending /usr/local/nvidia/lib64.
	envWithStubs := buildCmdEnv([]string{
		"LD_LIBRARY_PATH=/usr/local/nvidia/lib64/stubs:/other",
		"LIBRARY_PATH=/usr/local/nvidia/lib64-stub",
	}, "/tmp/bin", "", "", "", "")
	for _, key := range []string{"LD_LIBRARY_PATH", "LIBRARY_PATH"} {
		entries := filepath.SplitList(lookup(envWithStubs, key))
		if len(entries) == 0 || entries[0] != nvidiaLibDir {
			t.Errorf("%s entries = %v, want %q prepended", key, entries, nvidiaLibDir)
		}
	}

	// An exact entry already in the list must not be duplicated.
	envWithExact := buildCmdEnv([]string{
		"LD_LIBRARY_PATH=/other:" + nvidiaLibDir,
	}, "/tmp/bin", "", "", "", "")
	entries := filepath.SplitList(lookup(envWithExact, "LD_LIBRARY_PATH"))
	if count := slices.Index(entries, nvidiaLibDir); count != 1 || len(entries) != 2 {
		t.Errorf("LD_LIBRARY_PATH entries = %v, want exact existing entry preserved without duplication", entries)
	}
}

func TestDetectCUDAHomePrecedence(t *testing.T) {
	venvDir := t.TempDir()
	cu13Dir := filepath.Join(venvDir, "lib", "python3.13", "site-packages", "nvidia", "cu13")
	if err := os.MkdirAll(cu13Dir, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CUDA_HOME", "/usr/local/cuda-old")
	if got := detectCUDAHome(t.Context(), venvDir); got != cu13Dir {
		t.Errorf("detectCUDAHome(venv) = %q, want %q", got, cu13Dir)
	}
	if got := detectCUDAHome(t.Context(), ""); got != "/usr/local/cuda-old" {
		t.Errorf("detectCUDAHome(empty) = %q, want inherited CUDA_HOME", got)
	}
}

func TestParseConfigPromptFlagsAndEnv(t *testing.T) {
	emptyEnv := func(string) string { return "" }
	mapEnv := func(m map[string]string) func(string) string {
		return func(k string) string { return m[k] }
	}

	t.Run("non-tiny defaults to real English prompt", func(t *testing.T) {
		cfg, err := parseConfig(nil, emptyEnv)
		if err != nil {
			t.Fatalf("parseConfig: %v", err)
		}
		if cfg.Prompt != defaultPrompt || cfg.Prompts != "" {
			t.Errorf("got prompt=%q prompts=%q, want prompt=%q prompts=\"\"", cfg.Prompt, cfg.Prompts, defaultPrompt)
		}
	})

	t.Run("tiny defaults to synthetic raw token IDs", func(t *testing.T) {
		cfg, err := parseConfig([]string{"--tiny"}, emptyEnv)
		if err != nil {
			t.Fatalf("parseConfig: %v", err)
		}
		if cfg.Prompt != "" || cfg.Prompts != defaultTinyPrompts {
			t.Errorf("got prompt=%q prompts=%q, want prompt=\"\" prompts=%q", cfg.Prompt, cfg.Prompts, defaultTinyPrompts)
		}
	})

	t.Run("BENCH_PROMPT env and --prompt flag override", func(t *testing.T) {
		cfg, err := parseConfig(nil, mapEnv(map[string]string{"BENCH_PROMPT": "From env"}))
		if err != nil {
			t.Fatalf("parseConfig(env): %v", err)
		}
		if cfg.Prompt != "From env" || cfg.Prompts != "" {
			t.Errorf("got prompt=%q prompts=%q, want prompt=\"From env\" prompts=\"\"", cfg.Prompt, cfg.Prompts)
		}
		cfg, err = parseConfig([]string{"--prompt", "From flag"}, mapEnv(map[string]string{"BENCH_PROMPT": "From env"}))
		if err != nil {
			t.Fatalf("parseConfig(flag override): %v", err)
		}
		if cfg.Prompt != "From flag" || cfg.Prompts != "" {
			t.Errorf("got prompt=%q prompts=%q, want prompt=\"From flag\" prompts=\"\"", cfg.Prompt, cfg.Prompts)
		}
	})

	t.Run("explicit --prompts and BENCH_PROMPTS override non-tiny default", func(t *testing.T) {
		cfg, err := parseConfig([]string{"--prompts", "10,20,30"}, emptyEnv)
		if err != nil {
			t.Fatalf("parseConfig(--prompts): %v", err)
		}
		if cfg.Prompt != "" || cfg.Prompts != "10,20,30" {
			t.Errorf("got prompt=%q prompts=%q, want prompt=\"\" prompts=\"10,20,30\"", cfg.Prompt, cfg.Prompts)
		}
		cfg, err = parseConfig(nil, mapEnv(map[string]string{"BENCH_PROMPTS": "7,8,9"}))
		if err != nil {
			t.Fatalf("parseConfig(BENCH_PROMPTS): %v", err)
		}
		if cfg.Prompt != "" || cfg.Prompts != "7,8,9" {
			t.Errorf("got prompt=%q prompts=%q, want prompt=\"\" prompts=\"7,8,9\"", cfg.Prompt, cfg.Prompts)
		}
	})

	t.Run("explicit --prompt works with --tiny", func(t *testing.T) {
		cfg, err := parseConfig([]string{"--tiny", "--prompt", "t57 t146 t242 t100"}, emptyEnv)
		if err != nil {
			t.Fatalf("parseConfig(--tiny --prompt): %v", err)
		}
		if cfg.Prompt != "t57 t146 t242 t100" || cfg.Prompts != "" {
			t.Errorf("got prompt=%q prompts=%q, want prompt=\"t57 t146 t242 t100\" prompts=\"\"", cfg.Prompt, cfg.Prompts)
		}
	})

	for _, tc := range []struct {
		name string
		args []string
		env  map[string]string
	}{
		{name: "both flags", args: []string{"--prompt", "hello", "--prompts", "1,2,3"}},
		{name: "both env vars", env: map[string]string{"BENCH_PROMPT": "hello", "BENCH_PROMPTS": "1,2,3"}},
		{name: "env prompt with flag prompts", args: []string{"--prompts", "1,2,3"}, env: map[string]string{"BENCH_PROMPT": "hello"}},
		{name: "env prompts with flag prompt", args: []string{"--prompt", "hello"}, env: map[string]string{"BENCH_PROMPTS": "1,2,3"}},
		{name: "whitespace-only prompt", args: []string{"--prompt", "   \t\n "}},
		{name: "non-numeric prompts", args: []string{"--prompts", "1,abc,3"}},
		{name: "negative prompts", args: []string{"--prompts", "1,-2,3"}},
		{name: "empty comma prompts", args: []string{"--prompts", " , , "}},
	} {
		t.Run("rejects "+tc.name, func(t *testing.T) {
			if _, err := parseConfig(tc.args, mapEnv(tc.env)); err == nil {
				t.Fatalf("expected parseConfig error for %s", tc.name)
			}
		})
	}
}

func TestResolvePrompt(t *testing.T) {
	t.Run("tokenizes text prompt", func(t *testing.T) {
		var gotArtDir, gotPrompt string
		spec, err := resolvePrompt(t.Context(), Config{Prompt: defaultPrompt, MaxCacheLen: 256}, "/tmp/art", func(_ context.Context, artDir, prompt string) ([]int32, error) {
			gotArtDir, gotPrompt = artDir, prompt
			return []int32{151644, 872, 198, 42}, nil
		})
		if err != nil {
			t.Fatalf("resolvePrompt: %v", err)
		}
		if gotArtDir != "/tmp/art" || gotPrompt != defaultPrompt {
			t.Errorf("tokenizer received (%q, %q), want (%q, %q)", gotArtDir, gotPrompt, "/tmp/art", defaultPrompt)
		}
		if spec.Text != defaultPrompt || !slices.Equal(spec.TokenIDs, []int32{151644, 872, 198, 42}) {
			t.Errorf("unexpected PromptSpec: %+v", spec)
		}
		if got := formatPromptIDs(spec.TokenIDs); got != "151644,872,198,42" {
			t.Errorf("formatPromptIDs = %q, want %q", got, "151644,872,198,42")
		}
	})

	t.Run("raw prompts bypass tokenizer", func(t *testing.T) {
		called := false
		spec, err := resolvePrompt(t.Context(), Config{Prompts: "57, 146, 242, 100", MaxCacheLen: 64}, "/tmp/art", func(context.Context, string, string) ([]int32, error) {
			called = true
			return nil, nil
		})
		if err != nil {
			t.Fatalf("resolvePrompt: %v", err)
		}
		if called {
			t.Fatal("tokenizer should not be called when --prompts is set")
		}
		if spec.Text != "" || !slices.Equal(spec.TokenIDs, []int32{57, 146, 242, 100}) {
			t.Errorf("unexpected PromptSpec: %+v", spec)
		}
	})

	t.Run("validates tokenizer errors and bounds", func(t *testing.T) {
		if _, err := resolvePrompt(t.Context(), Config{Prompt: "hi", MaxCacheLen: 64}, "/tmp/art", func(context.Context, string, string) ([]int32, error) {
			return nil, errors.New("boom")
		}); err == nil {
			t.Error("expected tokenizer error")
		}
		if _, err := resolvePrompt(t.Context(), Config{Prompt: "hi", MaxCacheLen: 64}, "/tmp/art", func(context.Context, string, string) ([]int32, error) {
			return nil, nil
		}); err == nil {
			t.Error("expected error for empty token IDs")
		}
		if _, err := resolvePrompt(t.Context(), Config{Prompt: "hi", MaxCacheLen: 64}, "/tmp/art", func(context.Context, string, string) ([]int32, error) {
			return []int32{1, -5}, nil
		}); err == nil {
			t.Error("expected error for negative token ID")
		}
		if _, err := resolvePrompt(t.Context(), Config{Prompt: "hi", MaxCacheLen: 4}, "/tmp/art", func(context.Context, string, string) ([]int32, error) {
			return []int32{1, 2, 3, 4}, nil
		}); err == nil {
			t.Error("expected error when tokenized prompt fills max-cache-len")
		}
	})
}

func TestResolveTokenizerSource(t *testing.T) {
	t.Run("prefers tokenizer files inside artifact directory", func(t *testing.T) {
		artDir := t.TempDir()
		if err := writeTinyTokenizer(artDir); err != nil {
			t.Fatal(err)
		}
		repo, rev, err := resolveTokenizerSource(artDir, "fallback/model")
		if err != nil {
			t.Fatalf("resolveTokenizerSource: %v", err)
		}
		if repo != artDir || rev != "" {
			t.Errorf("got (%q, %q), want (%q, \"\")", repo, rev, artDir)
		}
	})

	t.Run("uses pinned commit_sha from manifest", func(t *testing.T) {
		artDir := t.TempDir()
		manifest := map[string]any{
			"source": map[string]any{
				"repo":          "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
				"revision":      "main",
				"commit_sha":    "abc123def456",
				"commit_pinned": true,
			},
		}
		if err := writeJSONFile(filepath.Join(artDir, "manifest.json"), manifest, false); err != nil {
			t.Fatal(err)
		}
		repo, rev, err := resolveTokenizerSource(artDir, "fallback")
		if err != nil {
			t.Fatalf("resolveTokenizerSource: %v", err)
		}
		if repo != "Qwen/Qwen3-30B-A3B-GPTQ-Int4" || rev != "abc123def456" {
			t.Errorf("got (%q, %q), want (Qwen/Qwen3-30B-A3B-GPTQ-Int4, abc123def456)", repo, rev)
		}
	})

	t.Run("omits local revision for local directory repos", func(t *testing.T) {
		localRepo := t.TempDir()
		artDir := t.TempDir()
		manifest := map[string]any{
			"source": map[string]any{
				"repo":          localRepo,
				"revision":      "local",
				"commit_sha":    "local",
				"commit_pinned": false,
			},
		}
		if err := writeJSONFile(filepath.Join(artDir, "manifest.json"), manifest, false); err != nil {
			t.Fatal(err)
		}
		repo, rev, err := resolveTokenizerSource(artDir, "fallback")
		if err != nil {
			t.Fatalf("resolveTokenizerSource: %v", err)
		}
		if repo != localRepo || rev != "" {
			t.Errorf("got (%q, %q), want (%q, \"\")", repo, rev, localRepo)
		}
	})
}

func TestFormatPromptSummaryAndRawReportJSON(t *testing.T) {
	if got := formatPromptSummary("line1\n  line2", []int32{1, 2}); got != "`\"line1 line2\"` (2 tokens)" {
		t.Errorf("multiline summary = %q", got)
	}
	longPrompt := strings.Repeat("a", 100)
	if got := formatPromptSummary(longPrompt, []int32{1}); !strings.Contains(got, "...") || !strings.HasSuffix(got, "(1 token)") {
		t.Errorf("truncated summary = %q", got)
	}
	if got := formatPromptSummary("", []int32{57, 146, 242, 100}); got != "raw token IDs `[57, 146, 242, 100]` (4 tokens)" {
		t.Errorf("raw summary = %q", got)
	}
	if got := formatPromptSummary("", []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}); got != "raw token IDs `[1, 2, 3, 4, 5, 6, 7, 8, ...]` (10 tokens)" {
		t.Errorf("long raw summary = %q", got)
	}

	artDir := t.TempDir()
	if err := writeJSONFile(filepath.Join(artDir, "manifest.json"), map[string]any{}, false); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONFile(filepath.Join(artDir, "binding.json"), map[string]any{}, false); err != nil {
		t.Fatal(err)
	}
	rawReport, err := BuildReport(ReportInput{
		ArtifactDir:    artDir,
		Model:          tinyTargetModelID,
		MachineKind:    "gpu:nvidia l4",
		PromptTokenIDs: []int32{57, 146, 242, 100},
		BandwidthGBs:   300,
		Baseline:       AskRun{TokenIDs: []int32{1, 2}, MsPerToken: 10, TokPerSec: 100},
		Optimized:      AskRun{TokenIDs: []int32{1, 2, 3}, MsPerToken: 5, TokPerSec: 200},
	}, ExplainSummary{})
	if err != nil {
		t.Fatalf("BuildReport: %v", err)
	}
	data, err := json.Marshal(rawReport)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if _, exists := decoded["prompt"]; exists {
		t.Errorf("expected prompt omitted for raw token IDs: %v", decoded)
	}
	if md := FormatMarkdown(rawReport); !strings.Contains(md, "- **Prompt**: raw token IDs `[57, 146, 242, 100]` (4 tokens)") {
		t.Errorf("markdown missing raw prompt summary:\n%s", md)
	}
}

func TestEstimateActiveDecodeBytesPLEAndNestedTextConfig(t *testing.T) {
	artDir := t.TempDir()
	manifest := map[string]any{
		"config": map[string]any{
			"model_type": "gemma4",
			"text_config": map[string]any{
				"num_experts":   8,
				"top_k_experts": 2,
			},
		},
	}
	binding := map[string]any{
		"bound": map[string]any{
			"model.model.language_model.embed_tokens_per_layer.weight": map[string]any{
				"shape": []int{262144, 10752},
				"dtype": "BF16",
			},
			"model.lm_head.weight": map[string]any{
				"shape": []int{262144, 2560},
				"dtype": "BF16",
			},
			"model.model.language_model.layers.0.mlp.down_proj.weight": map[string]any{
				"length": 1000,
			},
			"model.model.language_model.layers.0.experts.w1": map[string]any{
				"shape": []int{8, 16, 4},
				"dtype": "BF16",
			},
		},
	}
	if err := writeJSONFile(filepath.Join(artDir, "manifest.json"), manifest, true); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONFile(filepath.Join(artDir, "binding.json"), binding, true); err != nil {
		t.Fatal(err)
	}

	tc := AskRun{PlanHash: "tc", TokenIDs: []int32{10, 20}, MsPerToken: 38.0, TokPerSec: 26.3, PeakGPUBytes: 14 * 1024 * 1024 * 1024}
	explain := ExplainSummary{TotalSegments: 1, SegmentRun: "SEGMENT_RUN_CAPTURED", TotalCallSites: 0, PlannedCallSites: 0}
	report, err := BuildReport(ReportInput{
		ArtifactDir:  artDir,
		Model:        "google/gemma-4-E4B-it",
		MachineKind:  "gpu:nvidia l4",
		BandwidthGBs: 300,
		Baseline:     AskRun{PlanHash: "base", TokenIDs: []int32{10, 20}, MsPerToken: 100.0, TokPerSec: 10.0, PeakGPUBytes: 14 * 1024 * 1024 * 1024},
		TorchCompile: &tc,
		Optimized:    tc,
	}, explain)
	if err != nil {
		t.Fatalf("BuildReport: %v", err)
	}

	// PLE row: 10752*2 = 21504; tied lm_head (full): 262144*2560*2 = 1342177280;
	// down_proj: 1000; nested text_config experts: (8*16*4*2 / 8) * 2 = 256.
	wantActive := int64(21504 + 1342177280 + 1000 + 256)
	if report.ActiveBytesPerToken != wantActive {
		t.Errorf("ActiveBytesPerToken = %d, want %d", report.ActiveBytesPerToken, wantActive)
	}
	md := FormatMarkdown(report)
	if !strings.Contains(md, "- **Segments**: 1 (`SEGMENT_RUN_CAPTURED`), **Call sites**: 0 (planned: 0)") {
		t.Errorf("unexpected zero-call-site EXPLAIN breakdown:\n%s", md)
	}
}

func TestSnapshotManagementUIAndConfig(t *testing.T) {
	outDir := t.TempDir()
	cfg, err := parseConfig([]string{"--output-dir", outDir}, func(string) string { return "" })
	if err != nil {
		t.Fatalf("parseConfig default mgmt-site-dir: %v", err)
	}
	wantDefaultSite := filepath.Join(outDir, "mgmt-site")
	if cfg.MgmtSiteDir != wantDefaultSite {
		t.Fatalf("default MgmtSiteDir = %q, want %q", cfg.MgmtSiteDir, wantDefaultSite)
	}

	customSite := filepath.Join(t.TempDir(), "custom-site")
	cfg, err = parseConfig([]string{"--output-dir", outDir, "--mgmt-site-dir", customSite}, func(string) string { return "" })
	if err != nil {
		t.Fatalf("parseConfig custom mgmt-site-dir: %v", err)
	}
	if cfg.MgmtSiteDir != customSite {
		t.Fatalf("custom MgmtSiteDir = %q, want %q", cfg.MgmtSiteDir, customSite)
	}

	// Serve a live management HTTP endpoint populated via protojson so we test
	// the exact HTTP fetch + static export path used by vxpu-bench.
	statusPayload := &pb.RouterStatus{
		Models: []*pb.FleetModel{{Model: "org/bench-model"}},
		Instances: []*pb.FleetInstance{{
			Key:          "bench-inst-1",
			Model:        "org/bench-model",
			Phase:        pb.InstancePhase_INSTANCE_PHASE_PASSED,
			MachineKind:  "gpu:nvidia l4",
			PlanHash:     "abcdef0123456789",
			HasPlan:      true,
			HasEstimates: true,
		}},
	}
	planPayload := &planpb.ModelTree{
		Model:   "org/bench-model",
		HasPlan: true,
		Segments: []*planpb.Segment{{
			Name: "submod_0",
			Run:  planpb.SegmentRun_SEGMENT_RUN_CAPTURED,
		}},
	}
	estPayload := &pb.InstanceEstimates{
		Key:                "bench-inst-1",
		Model:              "org/bench-model",
		CurrentMachine:     "g2-standard-8",
		CurrentMachineKind: "gpu:nvidia l4",
		DenseBytes:         1024 * 1024 * 1024,
		ActiveDecodeBytes:  512 * 1024 * 1024,
		Estimates: []*pb.HardwareEstimate{{
			Machine:      "g2-standard-8",
			IsGpu:        true,
			Accelerator:  "1x NVIDIA L4",
			IsCurrent:    true,
			Fits:         true,
			MsPerToken:   10.0,
			TokensPerSec: 100.0,
		}},
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, _ *http.Request) {
		b, err := protojson.Marshal(statusPayload)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(b)
	})
	mux.HandleFunc("GET /instances/bench-inst-1/plan", func(w http.ResponseWriter, _ *http.Request) {
		b, err := protojson.Marshal(planPayload)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(b)
	})
	mux.HandleFunc("GET /instances/bench-inst-1/estimates", func(w http.ResponseWriter, _ *http.Request) {
		b, err := protojson.Marshal(estPayload)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(b)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	report := &BenchReport{
		Model:               "org/bench-model",
		MachineKind:         "gpu:nvidia l4",
		BandwidthGBs:        300,
		ActiveBytesPerToken: 512 * 1024 * 1024,
		FloorMsPerToken:     1.79,
		FloorTokPerSec:      558.0,
		Prompt:              "TOP_SECRET_PROMPT_TEXT",
		PromptTokenIDs:      []int32{9991, 9992},
		TokensMatch:         true,
		Speedup:             2.5,
		Baseline: AskRun{
			PlanHash:       "base0000",
			Generated:      16,
			MsPerToken:     25.0,
			TokPerSec:      40.0,
			PercentOfFloor: 7.2,
			Text:           "TOP_SECRET_REPLY_TEXT",
			TokenIDs:       []int32{8881, 8882},
		},
		Optimized: AskRun{
			PlanHash:       "abcdef0123456789",
			Generated:      64,
			MsPerToken:     10.0,
			TokPerSec:      100.0,
			PercentOfFloor: 17.9,
			PeakGPUBytes:   2 * 1024 * 1024 * 1024,
			Text:           "TOP_SECRET_REPLY_TEXT",
			TokenIDs:       []int32{8881, 8882},
		},
	}

	if err := snapshotManagementUI(t.Context(), srv.URL, wantDefaultSite, "1234567890abcdef", "gpu:nvidia l4", report); err != nil {
		t.Fatalf("snapshotManagementUI: %v", err)
	}

	instDir := router.StaticInstanceDir("bench-inst-1")
	modelSlug := router.ModelSlug("org/bench-model")
	expectedFiles := []string{
		filepath.Join(wantDefaultSite, "index.html"),
		filepath.Join(wantDefaultSite, "status.json"),
		filepath.Join(wantDefaultSite, "snapshot.json"),
		filepath.Join(wantDefaultSite, "models", modelSlug, "index.html"),
		filepath.Join(wantDefaultSite, "models", modelSlug, "model.json"),
		filepath.Join(wantDefaultSite, "instances", instDir, "plan.html"),
		filepath.Join(wantDefaultSite, "instances", instDir, "plan.json"),
		filepath.Join(wantDefaultSite, "instances", instDir, "estimates.html"),
		filepath.Join(wantDefaultSite, "instances", instDir, "estimates.json"),
	}
	for _, f := range expectedFiles {
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatalf("expected exported file %s: %v", f, err)
		}
		text := string(raw)
		for _, secret := range []string{"TOP_SECRET_PROMPT_TEXT", "TOP_SECRET_REPLY_TEXT", "9991", "8881"} {
			if strings.Contains(text, secret) {
				t.Errorf("exported file %s leaked %q", f, secret)
			}
		}
	}

	indexBytes, err := os.ReadFile(filepath.Join(wantDefaultSite, "index.html"))
	if err != nil {
		t.Fatalf("ReadFile index.html: %v", err)
	}
	for _, want := range []string{"Read-only snapshot", "Measured Benchmarks", "models/" + modelSlug + "/index.html", "100.00", "2.50x", "greedy match"} {
		if !strings.Contains(string(indexBytes), want) {
			t.Errorf("index.html missing %q", want)
		}
	}

	modelBytes, err := os.ReadFile(filepath.Join(wantDefaultSite, "models", modelSlug, "index.html"))
	if err != nil {
		t.Fatalf("ReadFile models/%s/index.html: %v", modelSlug, err)
	}
	for _, want := range []string{"org/bench-model", "Predicted Benchmarks across Hardware", "Measured Overlay", "g2-standard-8", "100 tok/s", "of predicted", "greedy match"} {
		if !strings.Contains(string(modelBytes), want) {
			t.Errorf("models/%s/index.html missing %q", modelSlug, want)
		}
	}

	// Verify a snapshot failure still persists bench-report.json, bench-summary.md,
	// step summary, and stdout output.
	failingSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "mgmt server unavailable", http.StatusInternalServerError)
	}))
	defer failingSrv.Close()

	failOutDir := t.TempDir()
	failStepSummary := filepath.Join(t.TempDir(), "step-summary.md")
	var failStdout, failStderr bytes.Buffer
	err = finalizeBenchmarkOutputs(t.Context(), report, failOutDir, failStepSummary, failingSrv.URL, filepath.Join(failOutDir, "mgmt-site"), "1234567890abcdef", "gpu:nvidia l4", &failStdout, &failStderr)
	if err == nil || !strings.Contains(err.Error(), "snapshotting management UI") {
		t.Fatalf("expected snapshot error, got: %v", err)
	}
	for _, f := range []string{
		filepath.Join(failOutDir, "bench-report.json"),
		filepath.Join(failOutDir, "bench-summary.md"),
		failStepSummary,
	} {
		if _, statErr := os.Stat(f); statErr != nil {
			t.Errorf("expected report artifact %s to be persisted despite snapshot failure: %v", f, statErr)
		}
	}
	if !strings.Contains(failStdout.String(), "org/bench-model") {
		t.Errorf("expected markdown summary printed to stdout despite snapshot failure, got:\n%s", failStdout.String())
	}

	// Verify a greedy token mismatch still persists both report files and static snapshot.
	mismatchReport := *report
	mismatchReport.TokensMatch = false
	mismatchReport.Optimized.TokenIDs = []int32{8881, 7777}
	mismatchOutDir := t.TempDir()
	mismatchSiteDir := filepath.Join(mismatchOutDir, "mgmt-site")
	var mismatchStdout, mismatchStderr bytes.Buffer
	err = finalizeBenchmarkOutputs(t.Context(), &mismatchReport, mismatchOutDir, "", srv.URL, mismatchSiteDir, "1234567890abcdef", "gpu:nvidia l4", &mismatchStdout, &mismatchStderr)
	if err == nil || !strings.Contains(err.Error(), "greedy token identity check failed") {
		t.Fatalf("expected greedy token mismatch error, got: %v", err)
	}
	for _, f := range []string{
		filepath.Join(mismatchOutDir, "bench-report.json"),
		filepath.Join(mismatchOutDir, "bench-summary.md"),
		filepath.Join(mismatchSiteDir, "index.html"),
		filepath.Join(mismatchSiteDir, "snapshot.json"),
	} {
		if _, statErr := os.Stat(f); statErr != nil {
			t.Errorf("expected artifact %s to be persisted despite token mismatch: %v", f, statErr)
		}
	}
}

func TestMergeSiteSubcommand(t *testing.T) {
	dirA := filepath.Join(t.TempDir(), "site-a")
	dirB := filepath.Join(t.TempDir(), "site-b")
	mergedDir := filepath.Join(t.TempDir(), "merged")

	writeSnap := func(dir, key, model string) {
		t.Helper()
		snap := &router.StaticSiteSnapshot{
			Status: &pb.RouterStatus{
				Models: []*pb.FleetModel{{Model: model}},
				Instances: []*pb.FleetInstance{{
					Key:         key,
					Model:       model,
					Phase:       pb.InstancePhase_INSTANCE_PHASE_PASSED,
					MachineKind: "gpu:nvidia l4",
				}},
			},
			Metadata: &pb.StaticSnapshotMetadata{
				Commit:            "1234567890abcdef",
				CapturedAtRfc3339: "2026-12-04T07:00:00Z",
				Source:            "vxpu-bench",
				Hardware:          "gpu:nvidia l4",
				Benchmarks: []*pb.BenchmarkSummary{{
					Model:       model,
					MachineKind: "gpu:nvidia l4",
					TokensMatch: true,
				}},
			},
		}
		if err := router.WriteStaticSite(dir, snap); err != nil {
			t.Fatalf("WriteStaticSite(%s): %v", model, err)
		}
	}
	writeSnap(dirA, "inst-a", "Qwen/Qwen3-30B-A3B-GPTQ-Int4")
	writeSnap(dirB, "inst-b", "google/gemma-4-E4B-it")

	if err := run(t.Context(), []string{"merge-site", "--out", mergedDir, dirA, dirB}); err != nil {
		t.Fatalf("run(merge-site): %v", err)
	}
	indexBytes, err := os.ReadFile(filepath.Join(mergedDir, "index.html"))
	if err != nil {
		t.Fatalf("ReadFile merged index.html: %v", err)
	}
	for _, want := range []string{"Qwen/Qwen3-30B-A3B-GPTQ-Int4", "google/gemma-4-E4B-it", "Read-only snapshot"} {
		if !strings.Contains(string(indexBytes), want) {
			t.Errorf("merged index.html missing %q", want)
		}
	}
}

func TestBenchQwen3L4Tiny(t *testing.T) {
	if os.Getenv("RUN_GPU_BENCH") == "" {
		t.Skip("Skipping GPU benchmark e2e test; RUN_GPU_BENCH not set")
	}
	outDir := t.TempDir()
	cfg, err := parseConfig([]string{
		"--tiny",
		"--draft-model", "tiny",
		"--skip-setup",
		"--baseline-tokens", "8",
		"--optimized-tokens", "16",
		"--warmup-tokens", "2",
		"--output-dir", outDir,
	}, os.Getenv)
	if err != nil {
		t.Fatalf("parseConfig: %v", err)
	}
	report, err := RunBenchmark(t.Context(), cfg)
	if err != nil {
		t.Fatalf("RunBenchmark: %v", err)
	}
	if !report.TokensMatch || report.DraftModel != tinyDraftModelID || report.TorchCompile == nil || report.Speculative == nil {
		t.Fatalf("unexpected report: %+v", report)
	}
	if report.Prompt != "" || !slices.Equal(report.PromptTokenIDs, []int32{57, 146, 242, 100}) {
		t.Errorf("unexpected prompt metadata: prompt=%q token_ids=%v", report.Prompt, report.PromptTokenIDs)
	}
	if report.Baseline.TokPerSec <= 0 || report.TorchCompile.TokPerSec <= 0 || report.Optimized.TokPerSec <= 0 || report.Speculative.TokPerSec <= 0 {
		t.Errorf("expected positive tok/s across all modes: %+v", report)
	}
	st := report.Speculative.SpeculationTelemetry
	if st == nil || st.Depth <= 0 || st.TokensAStreamAStep < 1.0 || st.MedianDraftMs <= 0 || st.MedianVerifyMs <= 0 {
		t.Errorf("expected populated speculative telemetry, got: %+v", st)
	}
	for _, rel := range []string{"index.html", "status.json", "snapshot.json"} {
		if _, err := os.Stat(filepath.Join(outDir, "mgmt-site", rel)); err != nil {
			t.Errorf("expected static management UI file %s: %v", rel, err)
		}
	}
	planMatches, err := filepath.Glob(filepath.Join(outDir, "mgmt-site", "instances", "*", "plan.html"))
	if err != nil || len(planMatches) == 0 {
		t.Errorf("expected exported instance plan.html under mgmt-site/instances/, matches=%v err=%v", planMatches, err)
	}
	estMatches, err := filepath.Glob(filepath.Join(outDir, "mgmt-site", "instances", "*", "estimates.html"))
	if err != nil || len(estMatches) == 0 {
		t.Errorf("expected exported instance estimates.html under mgmt-site/instances/, matches=%v err=%v", estMatches, err)
	}
}

func TestCompilerSoftwareVersion(t *testing.T) {
	ctx := t.Context()
	repoDir := t.TempDir()
	writeFile := func(rel, content string) {
		t.Helper()
		full := filepath.Join(repoDir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatalf("MkdirAll(%s): %v", rel, err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatalf("WriteFile(%s): %v", rel, err)
		}
	}
	runGit := func(args ...string) string {
		t.Helper()
		fullArgs := append([]string{"-C", repoDir, "-c", "user.name=test", "-c", "user.email=test@example.com"}, args...)
		out, err := exec.CommandContext(ctx, "git", fullArgs...).CombinedOutput()
		if err != nil {
			t.Fatalf("git %v failed: %v\n%s", args, err, string(out))
		}
		return strings.TrimSpace(string(out))
	}

	writeFile("vxpu/images/executor/Dockerfile", "FROM python:3.13-slim\nRUN pip install torch==2.14.1\n")
	writeFile("vxpu/pkg/kernelplan/package.go", "package kernelplan\n")
	writeFile("vxpu/python/vxpu/compile_package.py", "def compile():\n    return 1\n")
	writeFile("README.md", "initial readme\n")

	runGit("init")
	runGit("add", ".")
	runGit("commit", "-m", "initial")
	head1 := runGit("rev-parse", "HEAD")

	v1, err := compilerSoftwareVersion(repoDir)
	if err != nil {
		t.Fatalf("compilerSoftwareVersion(initial): %v", err)
	}
	if !strings.HasPrefix(v1, "compiler-") {
		t.Fatalf("compilerSoftwareVersion = %q, want compiler- prefix", v1)
	}

	// Unrelated commit must change git HEAD without changing compilerSoftwareVersion.
	writeFile("README.md", "updated readme\n")
	runGit("add", "README.md")
	runGit("commit", "-m", "docs: update readme")
	head2 := runGit("rev-parse", "HEAD")
	if head2 == head1 {
		t.Fatalf("expected unrelated commit to advance HEAD, both %q", head1)
	}
	vUnrelated, err := compilerSoftwareVersion(repoDir)
	if err != nil {
		t.Fatalf("compilerSoftwareVersion(unrelated): %v", err)
	}
	if vUnrelated != v1 {
		t.Errorf("compilerSoftwareVersion changed across unrelated commit: got %q, want %q", vUnrelated, v1)
	}

	// Transient Python caches and egg-info directories must not affect the version.
	writeFile("vxpu/python/vxpu/__pycache__/compile_package.cpython-313.pyc", "bytecode")
	writeFile("vxpu/python/vxpu.egg-info/PKG-INFO", "Name: vxpu\n")
	vWithCaches, err := compilerSoftwareVersion(repoDir)
	if err != nil {
		t.Fatalf("compilerSoftwareVersion(with caches): %v", err)
	}
	if vWithCaches != v1 {
		t.Errorf("compilerSoftwareVersion changed after writing Python cache files: got %q, want %q", vWithCaches, v1)
	}

	// Changing any compiler input must invalidate the version.
	prev := v1
	for _, tc := range []struct {
		rel     string
		content string
	}{
		{"vxpu/python/vxpu/compile_package.py", "def compile():\n    return 2\n"},
		{"vxpu/images/executor/Dockerfile", "FROM python:3.13-slim\nRUN pip install torch==2.15.0\n"},
		{"vxpu/pkg/kernelplan/package.go", "package kernelplan\n// changed\n"},
	} {
		writeFile(tc.rel, tc.content)
		next, err := compilerSoftwareVersion(repoDir)
		if err != nil {
			t.Fatalf("compilerSoftwareVersion after editing %s: %v", tc.rel, err)
		}
		if next == prev {
			t.Errorf("compilerSoftwareVersion did not change after editing %s (still %q)", tc.rel, next)
		}
		prev = next
	}

	// Verify the live repository root produces a valid compiler version.
	realRoot, err := gitOutput(ctx, "", "rev-parse", "--show-toplevel")
	if err != nil {
		t.Fatalf("gitOutput rev-parse: %v", err)
	}
	realVer, err := compilerSoftwareVersion(realRoot)
	if err != nil {
		t.Fatalf("compilerSoftwareVersion(realRoot): %v", err)
	}
	if !strings.HasPrefix(realVer, "compiler-") {
		t.Errorf("real repo compilerSoftwareVersion = %q, want compiler- prefix", realVer)
	}
}

func TestParseConfigPackageStoreDir(t *testing.T) {
	emptyEnv := func(string) string { return "" }
	mapEnv := func(vals map[string]string) func(string) string {
		return func(k string) string { return vals[k] }
	}

	cfg, err := parseConfig(nil, mapEnv(map[string]string{"BENCH_PACKAGE_STORE_DIR": "/env/packages"}))
	if err != nil {
		t.Fatalf("parseConfig(env): %v", err)
	}
	if cfg.PackageStoreDir != "/env/packages" {
		t.Errorf("PackageStoreDir = %q, want /env/packages", cfg.PackageStoreDir)
	}

	cfg, err = parseConfig([]string{"--package-store-dir", "/flag/packages"}, mapEnv(map[string]string{"BENCH_PACKAGE_STORE_DIR": "/env/packages"}))
	if err != nil {
		t.Fatalf("parseConfig(flag override): %v", err)
	}
	if cfg.PackageStoreDir != "/flag/packages" {
		t.Errorf("PackageStoreDir = %q, want /flag/packages", cfg.PackageStoreDir)
	}

	cfg, err = parseConfig(nil, emptyEnv)
	if err != nil {
		t.Fatalf("parseConfig(default): %v", err)
	}
	if cfg.PackageStoreDir != "" {
		t.Errorf("default PackageStoreDir = %q, want empty (resolved under CacheDir by NewHarness)", cfg.PackageStoreDir)
	}
}

func TestPackageStorePersistsAcrossRunsAndExcludesWeights(t *testing.T) {
	ctx := t.Context()
	repoRoot, err := gitOutput(ctx, "", "rev-parse", "--show-toplevel")
	if err != nil {
		t.Fatalf("finding repo root: %v", err)
	}

	// Build modelstore once into a test-local bin dir.
	binDir := t.TempDir()
	msBin := filepath.Join(binDir, "modelstore")
	buildCmd := exec.CommandContext(ctx, "go", "build", "-buildvcs=false", "-o", msBin, "./cmd/modelstore")
	buildCmd.Dir = filepath.Join(repoRoot, "modelstore")
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("building modelstore: %v\n%s", err, string(out))
	}

	compilerVer, err := compilerSoftwareVersion(repoRoot)
	if err != nil {
		t.Fatalf("compilerSoftwareVersion: %v", err)
	}
	modelID := "org/test-bench-model"
	machineKind := "gpu:nvidia l4"
	plan := &planpb.PlanFile{
		ArtifactMd5: "0123456789abcdef0123456789abcdef",
		TreeCommit:  compilerVer,
		Goal:        planpb.PlanGoal_PLAN_GOAL_SPEED,
		Programs: []*planpb.Program{
			{
				Name:        kernelplan.ProgramNameDecode,
				Graph:       "decode.pt2",
				ArtifactMd5: "0123456789abcdef0123456789abcdef",
				Knobs:       &planpb.Knobs{},
			},
		},
	}
	segments := []*planpb.Segment{
		{
			Name: "seg0",
			Run:  planpb.SegmentRun_SEGMENT_RUN_PACKAGE,
		},
	}
	reqPkgs, err := kernelplan.RequiredPackages(plan, segments, machineKind)
	if err != nil || len(reqPkgs) != 1 {
		t.Fatalf("RequiredPackages: pkgs=%v err=%v", reqPkgs, err)
	}
	pkg := reqPkgs[0]
	pkgPayload := []byte("compiled-aotinductor-pt2-payload")
	weightBytes := []byte("simulated-multi-gb-hf-safetensors-weight-shard")
	weightSum := sha256.Sum256(weightBytes)
	weightSHA := hex.EncodeToString(weightSum[:])

	packageStoreDir := filepath.Join(t.TempDir(), "packages")

	startModelstore := func(blobsDir string) (string, func()) {
		t.Helper()
		ports, err := pickFreePorts(1)
		if err != nil {
			t.Fatalf("pickFreePorts: %v", err)
		}
		port := ports[0]
		h := &Harness{repoRoot: repoRoot}
		logPath := filepath.Join(t.TempDir(), "modelstore.log")
		if err := h.startService(ctx, "modelstore", port, logPath, msBin, "serve", "--port", strconv.Itoa(port), "--blob-store", blobsDir); err != nil {
			t.Fatalf("startService(modelstore): %v", err)
		}
		return fmt.Sprintf("http://127.0.0.1:%d", port), func() {
			h.Close(ctx, false)
		}
	}

	// Run 1: cold package store reports missing package, compiles/pushes package,
	// writes an unrelated artifact and raw HF weight blob, then persists only packages.
	run1Blobs := filepath.Join(t.TempDir(), "run1-blobs")
	if synced, err := syncPackageStore(ctx, packageStoreDir, run1Blobs); err != nil || synced != 0 {
		t.Fatalf("run1 seed syncPackageStore: synced=%d err=%v", synced, err)
	}
	ms1URL, stopMS1 := startModelstore(run1Blobs)
	store1 := weightstore.New(ms1URL)

	rep1, err := kernelplan.CheckPackages(ctx, store1, modelID, plan, segments, machineKind)
	if err != nil {
		stopMS1()
		t.Fatalf("run1 CheckPackages: %v", err)
	}
	if len(rep1.Required) != 1 || len(rep1.Present) != 0 || len(rep1.Missing) != 1 {
		stopMS1()
		t.Fatalf("run1 CheckPackages = required:%d present:%d missing:%d, want 1/0/1", len(rep1.Required), len(rep1.Present), len(rep1.Missing))
	}

	pkgRepo := weightstore.PackageRepository(modelID)
	pkgDigest, err := store1.PutBlob(ctx, pkgRepo, pkgPayload)
	if err != nil {
		stopMS1()
		t.Fatalf("PutBlob(package): %v", err)
	}
	pkgManifest := &weightstore.Manifest{
		SchemaVersion: 2,
		MediaType:     ociManifestMediaType,
		ArtifactType:  "application/vnd.gke-labs.vxpu.package.v1+json",
		Config:        weightstore.EmptyConfig,
		Layers: []weightstore.Layer{{
			MediaType:   weightstore.MediaTypeFile,
			Digest:      pkgDigest,
			Size:        int64(len(pkgPayload)),
			Annotations: map[string]string{"org.opencontainers.image.title": pkg.Key + ".pt2"},
		}},
	}
	if err := store1.PutManifest(ctx, pkgRepo, pkg.Key, pkgManifest); err != nil {
		stopMS1()
		t.Fatalf("PutManifest(package): %v", err)
	}

	// Also push an unrelated vxpu-artifacts entry and write a raw weight blob in blobs/.
	artRepo := weightstore.ArtifactRepository(modelID)
	artDigest, err := store1.PutBlob(ctx, artRepo, []byte(`{"model":"org/test-bench-model"}`))
	if err != nil {
		stopMS1()
		t.Fatalf("PutBlob(artifact): %v", err)
	}
	if err := store1.PutManifest(ctx, artRepo, "bench", &weightstore.Manifest{
		SchemaVersion: 2,
		MediaType:     ociManifestMediaType,
		ArtifactType:  artifactMediaType,
		Config:        weightstore.EmptyConfig,
		Layers: []weightstore.Layer{{
			MediaType:   weightstore.MediaTypeFile,
			Digest:      artDigest,
			Size:        int64(len(`{"model":"org/test-bench-model"}`)),
			Annotations: map[string]string{"org.opencontainers.image.title": "manifest.json"},
		}},
	}); err != nil {
		stopMS1()
		t.Fatalf("PutManifest(artifact): %v", err)
	}
	if err := os.WriteFile(filepath.Join(run1Blobs, "blobs", weightSHA), weightBytes, 0o644); err != nil {
		stopMS1()
		t.Fatalf("writing simulated HF weight blob: %v", err)
	}

	synced, err := syncPackageStore(ctx, run1Blobs, packageStoreDir)
	stopMS1()
	if err != nil {
		t.Fatalf("run1 persist syncPackageStore: %v", err)
	}
	if synced != 1 {
		t.Fatalf("run1 persist synced = %d, want 1", synced)
	}
	if err := os.RemoveAll(run1Blobs); err != nil {
		t.Fatalf("removing run1Blobs: %v", err)
	}

	// Verify weight blob and vxpu-artifacts were NOT copied into packageStoreDir.
	if _, err := os.Stat(filepath.Join(packageStoreDir, "blobs", weightSHA)); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("expected HF weight blob excluded from packageStoreDir, stat err = %v", err)
	}
	refEntries, err := os.ReadDir(filepath.Join(packageStoreDir, "refs"))
	if err != nil {
		t.Fatalf("ReadDir(packageStoreDir/refs): %v", err)
	}
	for _, entry := range refEntries {
		if strings.Contains(decodeRefKey(entry.Name()), "vxpu-artifacts") {
			t.Errorf("unexpected vxpu-artifacts ref persisted in packageStoreDir: %s", entry.Name())
		}
	}

	// Run 2: fresh ephemeral blobs dir seeded from packageStoreDir reports required package
	// already present without recompiling and serves the exact .pt2 payload.
	run2Blobs := filepath.Join(t.TempDir(), "run2-blobs")
	seeded, err := syncPackageStore(ctx, packageStoreDir, run2Blobs)
	if err != nil {
		t.Fatalf("run2 seed syncPackageStore: %v", err)
	}
	if seeded != 1 {
		t.Fatalf("run2 seed synced = %d, want 1", seeded)
	}
	ms2URL, stopMS2 := startModelstore(run2Blobs)
	defer stopMS2()
	store2 := weightstore.New(ms2URL)

	rep2, err := kernelplan.CheckPackages(ctx, store2, modelID, plan, segments, machineKind)
	if err != nil {
		t.Fatalf("run2 CheckPackages: %v", err)
	}
	if len(rep2.Required) != 1 || len(rep2.Present) != 1 || len(rep2.Missing) != 0 {
		t.Fatalf("run2 CheckPackages = required:%d present:%d missing:%d, want 1/1/0", len(rep2.Required), len(rep2.Present), len(rep2.Missing))
	}
	gotPayload, err := store2.FetchFile(ctx, pkgRepo, pkg.Key, pkg.Key+".pt2")
	if err != nil {
		t.Fatalf("run2 FetchFile: %v", err)
	}
	if !bytes.Equal(gotPayload, pkgPayload) {
		t.Errorf("run2 fetched payload = %q, want %q", string(gotPayload), string(pkgPayload))
	}

	// A changed compiler version must miss the cached package and trigger recompilation.
	changedPlan := &planpb.PlanFile{
		ArtifactMd5: plan.ArtifactMd5,
		TreeCommit:  compilerVer + "-changed",
		Goal:        plan.Goal,
		Programs:    plan.Programs,
	}
	repChanged, err := kernelplan.CheckPackages(ctx, store2, modelID, changedPlan, segments, machineKind)
	if err != nil {
		t.Fatalf("changed CheckPackages: %v", err)
	}
	if len(repChanged.Present) != 0 || len(repChanged.Missing) != 1 {
		t.Errorf("changed compiler version CheckPackages = present:%d missing:%d, want 0/1", len(repChanged.Present), len(repChanged.Missing))
	}
}

func TestEnsureBinariesSkipSetupRebuildsAgentWithCompilerVersion(t *testing.T) {
	ctx := t.Context()
	repoRoot, err := gitOutput(ctx, "", "rev-parse", "--show-toplevel")
	if err != nil {
		t.Fatalf("finding repo root: %v", err)
	}
	compilerVer, err := compilerSoftwareVersion(repoRoot)
	if err != nil {
		t.Fatalf("compilerSoftwareVersion: %v", err)
	}

	binDir := t.TempDir()
	workDir := t.TempDir()
	sentinels := map[string]string{
		"vxpu":        "#!/bin/sh\necho prebuilt-vxpu\n",
		"vxpu-agent":  "#!/bin/sh\necho prebuilt-agent-git-head\n",
		"vxpu-router": "#!/bin/sh\necho prebuilt-router\n",
		"modelstore":  "#!/bin/sh\necho prebuilt-modelstore\n",
	}
	for name, content := range sentinels {
		if err := os.WriteFile(filepath.Join(binDir, name), []byte(content), 0o755); err != nil {
			t.Fatalf("writing sentinel %s: %v", name, err)
		}
	}

	h := &Harness{
		cfg:             Config{SkipSetup: true, OutputDir: t.TempDir()},
		repoRoot:        repoRoot,
		compilerVersion: compilerVer,
		workDir:         workDir,
		binDir:          binDir,
	}
	if err := h.EnsureBinaries(ctx); err != nil {
		t.Fatalf("EnsureBinaries(SkipSetup): %v", err)
	}

	// Shared prebuilt binaries, including binDir/vxpu-agent, must remain untouched.
	for name, want := range sentinels {
		got, err := os.ReadFile(filepath.Join(binDir, name))
		if err != nil {
			t.Fatalf("reading sentinel %s: %v", name, err)
		}
		if string(got) != want {
			t.Errorf("EnsureBinaries(SkipSetup) overwrote %s", name)
		}
	}

	wantAgentBin := filepath.Join(workDir, "vxpu-agent")
	if h.agentBin != wantAgentBin {
		t.Fatalf("h.agentBin = %q, want %q", h.agentBin, wantAgentBin)
	}
	if !isExecutable(h.agentBin) {
		t.Fatalf("expected run-local agent binary %s to be executable", h.agentBin)
	}

	// Start the built run-local agent and confirm DescribeMachine reports compilerVersion.
	ports, err := pickFreePorts(1)
	if err != nil {
		t.Fatalf("pickFreePorts: %v", err)
	}
	agentPort := ports[0]
	agentArgs := []string{
		"--port", strconv.Itoa(agentPort),
		"--host", "127.0.0.1",
		"--mount-root", filepath.Join(workDir, "mounts"),
		"--work-root", filepath.Join(workDir, "agent-work"),
	}
	if err := h.startService(ctx, "vxpu-agent", agentPort, filepath.Join(h.cfg.OutputDir, "agent.log"), h.agentBin, agentArgs...); err != nil {
		t.Fatalf("starting built vxpu-agent: %v", err)
	}
	defer h.Close(ctx, false)

	conn, err := grpc.NewClient(fmt.Sprintf("127.0.0.1:%d", agentPort), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("grpc.NewClient: %v", err)
	}
	defer func() {
		if cerr := conn.Close(); cerr != nil {
			t.Errorf("closing grpc conn: %v", cerr)
		}
	}()

	resp, err := pb.NewAgentClient(conn).DescribeMachine(ctx, &pb.DescribeMachineRequest{})
	if err != nil {
		t.Fatalf("DescribeMachine: %v", err)
	}
	if got := resp.GetSoftwareVersion(); got != compilerVer {
		t.Errorf("vxpu-agent software_version = %q, want %q", got, compilerVer)
	}
}
