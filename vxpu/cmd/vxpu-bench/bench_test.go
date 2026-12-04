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
	spec := AskRun{PlanHash: "spec", TokenIDs: []int32{10, 20, 30, 40}, MsPerToken: 2.5, TokPerSec: 400.0, PeakGPUBytes: 3 * 1024 * 1024}
	explain := ExplainSummary{TotalSegments: 3, SegmentRun: "SEGMENT_RUN_PACKAGE", TotalCallSites: 10, PlannedCallSites: 10}

	report, err := BuildReport(ReportInput{
		ArtifactDir:  artDir,
		Model:        tinyTargetModelID,
		MachineKind:  "gpu:nvidia l4",
		BandwidthGBs: 300,
		Baseline:     AskRun{PlanHash: "base", TokenIDs: []int32{10, 20, 30}, MsPerToken: 10.0, TokPerSec: 100.0, PeakGPUBytes: 1024 * 1024},
		TorchCompile: &tc,
		Optimized:    AskRun{PlanHash: "opt", TokenIDs: []int32{10, 20, 30, 40}, MsPerToken: 4.0, TokPerSec: 250.0, PeakGPUBytes: 2 * 1024 * 1024},
		Speculative:  &spec,
		DraftModel:   tinyDraftModelID,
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
	if roundTrip["tokens_match"] != true || roundTrip["torch_compile_tokens_match"] != true || roundTrip["speculative_tokens_match"] != true {
		t.Errorf("unexpected token match flags: %v", roundTrip)
	}
	stepBytes, err := os.ReadFile(summaryPath)
	if err != nil {
		t.Fatalf("reading step summary: %v", err)
	}
	if !strings.Contains(string(stepBytes), "| Speculative (`--goal=speed` + `tiny/qwen3-draft`) |") {
		t.Errorf("step summary missing speculative row: %s", string(stepBytes))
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
	if report.Baseline.TokPerSec <= 0 || report.TorchCompile.TokPerSec <= 0 || report.Optimized.TokPerSec <= 0 || report.Speculative.TokPerSec <= 0 {
		t.Errorf("expected positive tok/s across all modes: %+v", report)
	}
}
