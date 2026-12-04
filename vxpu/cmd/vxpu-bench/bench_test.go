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
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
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

func TestBenchQwen3L4Tiny(t *testing.T) {
	if os.Getenv("RUN_GPU_BENCH") == "" {
		t.Skip("Skipping GPU benchmark e2e test; RUN_GPU_BENCH not set")
	}
	cfg, err := parseConfig([]string{
		"--tiny",
		"--draft-model", "tiny",
		"--skip-setup",
		"--baseline-tokens", "8",
		"--optimized-tokens", "16",
		"--warmup-tokens", "2",
		"--output-dir", t.TempDir(),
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
}
