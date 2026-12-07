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

package site

import (
	"encoding/json"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/router"
)

var (
	hrefAttrRE = regexp.MustCompile(`href="([^"]+)"`)
	srcAttrRE  = regexp.MustCompile(`src="([^"]+)"`)
)

func writeTestSnapshot(
	t *testing.T,
	dir string,
	instKey string,
	model string,
	artifact string,
	capturedAt string,
	bench *pb.BenchmarkSummary,
) {
	t.Helper()
	snap := &router.StaticSiteSnapshot{
		Status: &pb.RouterStatus{
			Models: []*pb.FleetModel{
				{
					Model:             model,
					Artifact:          artifact,
					DenseBytes:        2 * 1024 * 1024 * 1024,
					ActiveDecodeBytes: 1536 * 1024 * 1024,
				},
			},
			Instances: []*pb.FleetInstance{
				{
					Key:      instKey,
					Model:    model,
					Artifact: artifact,
					Phase:    pb.InstancePhase_INSTANCE_PHASE_PASSED,
					PlanHash: "abcdef1234567890",
				},
			},
		},
		Plans: map[string]*planpb.ModelTree{
			instKey: {
				Model: model,
				Segments: []*planpb.Segment{
					{Name: "decode"},
				},
			},
		},
		Estimates: map[string]*pb.InstanceEstimates{
			instKey: {
				Key:               instKey,
				Model:             model,
				CurrentMachine:    "g2-standard-8",
				DenseBytes:        2 * 1024 * 1024 * 1024,
				ActiveDecodeBytes: 1536 * 1024 * 1024,
				Estimates: []*pb.HardwareEstimate{
					{
						Machine:      "g2-standard-8",
						Accelerator:  "1x NVIDIA L4",
						IsGpu:        true,
						Fits:         true,
						IsCurrent:    true,
						TokensPerSec: 65.0,
						MsPerToken:   15.38,
					},
					{
						Machine:      "a3-highgpu-1g",
						Accelerator:  "1x NVIDIA H100 80GB",
						IsGpu:        true,
						Fits:         true,
						TokensPerSec: 420.0,
						MsPerToken:   2.38,
					},
				},
			},
		},
		Metadata: &pb.StaticSnapshotMetadata{
			CapturedAtRfc3339: capturedAt,
			Commit:            "0123456789abcdef0123456789abcdef01234567",
			Source:            "test-workflow",
			Hardware:          "g2-standard-8 (NVIDIA L4)",
			Benchmarks:        []*pb.BenchmarkSummary{bench},
		},
	}
	if err := router.WriteStaticSite(dir, snap); err != nil {
		t.Fatalf("WriteStaticSite(%s): %v", dir, err)
	}
}

func assertAllRelativeLinksValid(t *testing.T, siteDir string) int {
	t.Helper()
	htmlCount := 0
	err := filepath.WalkDir(siteDir, func(filePath string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() || !strings.HasSuffix(d.Name(), ".html") {
			return nil
		}
		htmlCount++
		raw, err := os.ReadFile(filePath)
		if err != nil {
			return err
		}
		relFile, err := filepath.Rel(siteDir, filePath)
		if err != nil {
			return err
		}
		checkAttr := func(attrName string, re *regexp.Regexp) {
			matches := re.FindAllStringSubmatch(string(raw), -1)
			for _, m := range matches {
				ref := m[1]
				if strings.HasPrefix(ref, "http://") || strings.HasPrefix(ref, "https://") || strings.HasPrefix(ref, "#") || strings.HasPrefix(ref, "data:") {
					continue
				}
				if strings.HasPrefix(ref, "/") {
					t.Errorf("%s contains root-relative %s %q (breaks under /generation-ai/ subpath)", relFile, attrName, ref)
					continue
				}
				pathPart, _, _ := strings.Cut(ref, "#")
				pathPart, _, _ = strings.Cut(pathPart, "?")
				if pathPart == "" {
					continue
				}
				target := filepath.Clean(filepath.Join(filepath.Dir(filePath), filepath.FromSlash(pathPart)))
				if _, err := os.Stat(target); err != nil {
					t.Errorf("%s has broken relative %s %q (resolved to %s): %v", relFile, attrName, ref, target, err)
				}
			}
		}
		checkAttr("href", hrefAttrRE)
		checkAttr("src", srcAttrRE)
		return nil
	})
	if err != nil {
		t.Fatalf("walking site directory %s: %v", siteDir, err)
	}
	return htmlCount
}

func TestBuildWithSnapshotsAndRealDocs(t *testing.T) {
	tmp := t.TempDir()
	qwenSnap := filepath.Join(tmp, "snap-qwen")
	gemmaSnap := filepath.Join(tmp, "snap-gemma")
	outDir := filepath.Join(tmp, "site")

	writeTestSnapshot(t, qwenSnap,
		"inst-qwen3-30b-aaaa1111",
		"Qwen/Qwen3-30B-A3B-GPTQ-Int4",
		"vxpu-qwen3-30b:bench",
		"2026-12-05T06:00:00Z",
		&pb.BenchmarkSummary{
			Model:       "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
			Machine:     "g2-standard-8",
			MachineKind: "gpu:nvidia l4",
			TokensMatch: true,
			Modes: []*pb.BenchmarkModeResult{
				{Name: "Baseline (--plain-torch)", TokPerSec: 12.4, MsPerToken: 80.6, Speedup: 1.0},
				{Name: "Optimized (--goal=speed)", TokPerSec: 54.2, MsPerToken: 18.45, Speedup: 4.37, PercentOfFloor: 79.4},
				{Name: "Speculative (--goal=speed)", TokPerSec: 91.6, MsPerToken: 10.92, Speedup: 7.39, SpeculationDepth: 4},
			},
		},
	)
	writeTestSnapshot(t, gemmaSnap,
		"inst-gemma4-e4b-bbbb2222",
		"google/gemma-4-E4B-it",
		"vxpu-gemma4-e4b:bench",
		"2026-12-05T07:00:00Z",
		&pb.BenchmarkSummary{
			Model:       "google/gemma-4-E4B-it",
			Machine:     "g2-standard-8",
			MachineKind: "gpu:nvidia l4",
			TokensMatch: true,
			Modes: []*pb.BenchmarkModeResult{
				{Name: "Baseline (--plain-torch)", TokPerSec: 18.0, MsPerToken: 55.5, Speedup: 1.0},
				{Name: "Optimized (--goal=speed)", TokPerSec: 72.5, MsPerToken: 13.79, Speedup: 4.03, PercentOfFloor: 85.2},
			},
		},
	)

	docsDir := filepath.Join("..", "..", "docs")
	if err := Build(BuildOptions{
		OutDir:       outDir,
		DocsDir:      docsDir,
		SnapshotDirs: []string{qwenSnap, gemmaSnap},
	}); err != nil {
		t.Fatalf("Build: %v", err)
	}

	requiredFiles := []string{
		".nojekyll",
		"index.html",
		"docs/index.html",
		"docs/concepts/unification/index.html",
		"docs/concepts/hypervisor-for-gpus/index.html",
		"docs/design/index.html",
		"docs/representation/index.html",
		"dashboard/index.html",
		"dashboard/status.json",
		"dashboard/snapshot.json",
		"dashboard/models/" + router.ModelSlug("Qwen/Qwen3-30B-A3B-GPTQ-Int4") + "/index.html",
		"dashboard/models/" + router.ModelSlug("google/gemma-4-E4B-it") + "/index.html",
		"dashboard/models/" + router.ModelSlug("Qwen/Qwen3-30B-A3B-GPTQ-Int4") + "/plans/g2-standard-8/index.html",
		"dashboard/instances/inst-qwen3-30b-aaaa1111/plan.html",
		"dashboard/instances/inst-qwen3-30b-aaaa1111/estimates.html",
	}
	for _, rel := range requiredFiles {
		if _, err := os.Stat(filepath.Join(outDir, filepath.FromSlash(rel))); err != nil {
			t.Errorf("expected generated file %s: %v", rel, err)
		}
	}

	// Verify landing page dynamic benchmark summary card and nav shell.
	homeBytes, err := os.ReadFile(filepath.Join(outDir, "index.html"))
	if err != nil {
		t.Fatalf("reading home index.html: %v", err)
	}
	home := string(homeBytes)
	for _, want := range []string{
		`href="dashboard/index.html"`,
		`href="docs/index.html"`,
		`href="https://github.com/gke-labs/generation-ai"`,
		"Qwen/Qwen3-30B-A3B-GPTQ-Int4",
		"91.6",
		"7.39x vs baseline",
		"spec depth 4",
		"google/gemma-4-E4B-it",
		"72.5",
		"85.2% HBM floor",
		"0123456789ab",
		"greedy match",
		"docs/concepts/unification/index.html",
		"docs/concepts/hypervisor-for-gpus/index.html",
	} {
		if !strings.Contains(home, want) {
			t.Errorf("home index.html missing %q", want)
		}
	}

	// Verify concept doc cross-link rewrites into the rendered design doc with matching anchor.
	unificationBytes, err := os.ReadFile(filepath.Join(outDir, "docs", "concepts", "unification", "index.html"))
	if err != nil {
		t.Fatalf("reading unification doc: %v", err)
	}
	if !strings.Contains(string(unificationBytes), `href="../../design/index.html#standalone-package-compilation"`) {
		t.Errorf("unification doc did not rewrite ../design.md#standalone-package-compilation to local rendered page")
	}
	designBytes, err := os.ReadFile(filepath.Join(outDir, "docs", "design", "index.html"))
	if err != nil {
		t.Fatalf("reading design doc: %v", err)
	}
	if !strings.Contains(string(designBytes), `id="standalone-package-compilation"`) {
		t.Errorf("design doc missing expected heading anchor id=%q", "standalone-package-compilation")
	}

	// Verify standalone router.WriteStaticSite output stays free of project-site chrome.
	rawDashBytes, err := os.ReadFile(filepath.Join(qwenSnap, "index.html"))
	if err != nil {
		t.Fatalf("reading raw snapshot index.html: %v", err)
	}
	if strings.Contains(string(rawDashBytes), `class="site-nav"`) {
		t.Errorf("standalone router.WriteStaticSite output unexpectedly contains project site-nav chrome")
	}

	// Verify shared top-level nav bar appears at every dashboard page depth.
	navChecks := map[string]string{
		"dashboard/index.html": "../",
		"dashboard/models/" + router.ModelSlug("Qwen/Qwen3-30B-A3B-GPTQ-Int4") + "/index.html":                     "../../../",
		"dashboard/models/" + router.ModelSlug("Qwen/Qwen3-30B-A3B-GPTQ-Int4") + "/plans/g2-standard-8/index.html": "../../../../../",
		"dashboard/instances/inst-qwen3-30b-aaaa1111/plan.html":                                                    "../../../",
		"dashboard/instances/inst-qwen3-30b-aaaa1111/estimates.html":                                               "../../../",
	}
	for rel, up := range navChecks {
		raw, err := os.ReadFile(filepath.Join(outDir, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("reading %s: %v", rel, err)
		}
		text := string(raw)
		for _, want := range []string{
			`class="site-nav"`,
			`.site-nav {`,
			`href="` + up + `index.html"`,
			`href="` + up + `dashboard/index.html"`,
			`href="` + up + `docs/index.html"`,
		} {
			if !strings.Contains(text, want) {
				t.Errorf("%s missing %q", rel, want)
			}
		}
	}

	if count := assertAllRelativeLinksValid(t, outDir); count < 10 {
		t.Errorf("expected at least 10 generated HTML files, found %d", count)
	}
}

func TestBuildOfflineWithoutSnapshots(t *testing.T) {
	outDir := filepath.Join(t.TempDir(), "offline-site")
	docsDir := filepath.Join("..", "..", "docs")

	if err := Build(BuildOptions{
		OutDir:  outDir,
		DocsDir: docsDir,
	}); err != nil {
		t.Fatalf("Build offline: %v", err)
	}

	homeBytes, err := os.ReadFile(filepath.Join(outDir, "index.html"))
	if err != nil {
		t.Fatalf("reading offline index.html: %v", err)
	}
	home := string(homeBytes)
	if !strings.Contains(home, "Offline build") {
		t.Errorf("offline home page missing graceful offline summary fallback")
	}
	if !strings.Contains(home, "No benchmark snapshots attached") {
		t.Errorf("offline home page missing offline notice")
	}

	dashBytes, err := os.ReadFile(filepath.Join(outDir, "dashboard", "index.html"))
	if err != nil {
		t.Fatalf("reading offline dashboard/index.html: %v", err)
	}
	dash := string(dashBytes)
	if !strings.Contains(dash, `href="../index.html"`) || !strings.Contains(dash, `href="../docs/index.html"`) || !strings.Contains(dash, `href="../docs/notebooks/index.html"`) {
		t.Errorf("offline dashboard page missing relative site nav links")
	}

	nbBytes, err := os.ReadFile(filepath.Join(outDir, "docs", "notebooks", "index.html"))
	if err != nil {
		t.Fatalf("reading offline docs/notebooks/index.html: %v", err)
	}
	nb := string(nbBytes)
	if !strings.Contains(nb, "without captured") || !strings.Contains(nb, `href="../../index.html"`) {
		t.Errorf("offline notebooks index missing graceful fallback or relative nav links")
	}

	if count := assertAllRelativeLinksValid(t, outDir); count < 6 {
		t.Errorf("expected at least 6 generated HTML files in offline build, found %d", count)
	}
}

func TestBuildWithRecordedNotebooksAndStepThroughPlayer(t *testing.T) {
	tmp := t.TempDir()
	recDir := filepath.Join(tmp, "recordings", "l4-notebook-recordings")
	if err := os.MkdirAll(recDir, 0o755); err != nil {
		t.Fatalf("mkdir recordings: %v", err)
	}
	// Include </script> in a recorded cell stream output to verify inline script escaping.
	recordingJSON := `{
  "format": "vxpu-notebook-recording/v1",
  "notebook": "quantize-on-vxpu.ipynb",
  "recorded": "2026-12-06T07:15:00+00:00",
  "duration": 84.5,
  "errors": 0,
  "aborted": null,
  "cells": [
    {
      "type": "markdown",
      "html": "<h1>Quantize a Hugging Face model on a remote GPU with vXPU</h1>\n<p>Runs <code>TorchAoConfig</code> INT8 quantization from a CPU-only notebook.</p>"
    },
    {
      "type": "code",
      "source": "import torch\nprint('CUDA available on this machine:', torch.cuda.is_available())",
      "html": "<span class=\"kn\">import</span> torch"
    },
    {
      "type": "code",
      "source": "import vxpu\nsession = vxpu.remote.enable()\nprint('</script><script>alert(1)</script>')",
      "html": "<span class=\"kn\">import</span> vxpu"
    }
  ],
  "events": [
    {"type": "status", "state": "busy", "t": 0.01, "cell": 1},
    {"type": "input", "count": 1, "t": 0.02, "cell": 1},
    {"type": "stream", "name": "stdout", "text": "CUDA available on this machine: False\n", "t": 0.05, "cell": 1},
    {"type": "status", "state": "idle", "t": 0.06, "cell": 1},
    {"type": "status", "state": "busy", "t": 0.20, "cell": 2},
    {"type": "input", "count": 2, "t": 0.21, "cell": 2},
    {"type": "stream", "name": "stdout", "text": "Connected to remote L4 </script><script>alert(1)</script>\n", "t": 0.30, "cell": 2},
    {"type": "status", "state": "idle", "t": 0.31, "cell": 2}
  ]
}`
	if err := os.WriteFile(filepath.Join(recDir, "quantize-on-vxpu.recording.json"), []byte(recordingJSON), 0o644); err != nil {
		t.Fatalf("writing recording fixture: %v", err)
	}

	outDir := filepath.Join(tmp, "site")
	docsDir := filepath.Join("..", "..", "docs")
	if err := Build(BuildOptions{
		OutDir:       outDir,
		DocsDir:      docsDir,
		NotebooksDir: filepath.Join(tmp, "recordings"),
	}); err != nil {
		t.Fatalf("Build with notebooks: %v", err)
	}

	for _, rel := range []string{
		"docs/notebooks/index.html",
		"docs/notebooks/player.css",
		"docs/notebooks/player.js",
		"docs/notebooks/quantize-on-vxpu/index.html",
		"docs/notebooks/quantize-on-vxpu/quantize-on-vxpu.recording.json",
	} {
		if _, err := os.Stat(filepath.Join(outDir, filepath.FromSlash(rel))); err != nil {
			t.Errorf("expected generated notebook asset %s: %v", rel, err)
		}
	}

	homeBytes, err := os.ReadFile(filepath.Join(outDir, "index.html"))
	if err != nil {
		t.Fatalf("reading home index.html: %v", err)
	}
	home := string(homeBytes)
	for _, want := range []string{
		`href="docs/notebooks/index.html"`,
		`href="docs/notebooks/quantize-on-vxpu/index.html"`,
		"Quantize a Hugging Face model on a remote GPU with vXPU",
		"1m24s",
	} {
		if !strings.Contains(home, want) {
			t.Errorf("home index.html missing %q", want)
		}
	}

	docsIndexBytes, err := os.ReadFile(filepath.Join(outDir, "docs", "index.html"))
	if err != nil {
		t.Fatalf("reading docs/index.html: %v", err)
	}
	if !strings.Contains(string(docsIndexBytes), `href="notebooks/quantize-on-vxpu/index.html"`) {
		t.Errorf("docs/index.html missing relative link to recorded notebook")
	}

	pagePath := filepath.Join(outDir, "docs", "notebooks", "quantize-on-vxpu", "index.html")
	pageBytes, err := os.ReadFile(pagePath)
	if err != nil {
		t.Fatalf("reading notebook page: %v", err)
	}
	page := string(pageBytes)
	for _, want := range []string{
		`href="../player.css"`,
		`src="../player.js"`,
		`href="quantize-on-vxpu.recording.json"`,
		`href="../../../index.html"`,
		`href="../../../dashboard/index.html"`,
		`href="../../../docs/index.html"`,
		`href="../../../docs/notebooks/index.html"`,
		`id="next-cell"`,
		`id="prev-cell"`,
		`id="reset"`,
		`id="show-all"`,
		`id="cell-progress"`,
		`id="play"`,
		`id="recording"`,
		`\u003c/script\u003e`,
	} {
		if !strings.Contains(page, want) {
			t.Errorf("notebook page missing %q", want)
		}
	}
	if strings.Contains(page, `</script><script>alert(1)</script>`) {
		t.Errorf("unescaped closing script tag leaked into notebook HTML")
	}

	// Verify the wrapped player.html embeds valid JSON that round-trips the escaped output text.
	const scriptStart = `<script id="recording" type="application/json">`
	_, afterStart, foundStart := strings.Cut(page, scriptStart)
	if !foundStart {
		t.Fatalf("notebook page missing %q", scriptStart)
	}
	embeddedJSON, _, foundEnd := strings.Cut(afterStart, `</script>`)
	if !foundEnd {
		t.Fatalf("notebook page missing closing </script> after embedded recording")
	}
	var roundTripped struct {
		Format string `json:"format"`
		Events []struct {
			Text string `json:"text"`
		} `json:"events"`
	}
	if err := json.Unmarshal([]byte(embeddedJSON), &roundTripped); err != nil {
		t.Fatalf("unmarshaling embedded recording JSON: %v", err)
	}
	if roundTripped.Format != notebookRecordingFormat {
		t.Errorf("embedded recording format = %q, want %q", roundTripped.Format, notebookRecordingFormat)
	}
	if len(roundTripped.Events) <= 6 {
		t.Fatalf("embedded recording has %d events, want at least 7", len(roundTripped.Events))
	}
	if roundTripped.Events[6].Text != "Connected to remote L4 </script><script>alert(1)</script>\n" {
		t.Errorf("round-tripped event[6].text = %q, want escaped script payload restored", roundTripped.Events[6].Text)
	}

	if count := assertAllRelativeLinksValid(t, outDir); count < 7 {
		t.Errorf("expected at least 7 generated HTML files with notebooks, found %d", count)
	}
}

func TestBuildRejectsInvalidNotebookRecording(t *testing.T) {
	tmp := t.TempDir()
	recDir := filepath.Join(tmp, "recordings")
	if err := os.MkdirAll(recDir, 0o755); err != nil {
		t.Fatalf("mkdir recordings: %v", err)
	}
	if err := os.WriteFile(filepath.Join(recDir, "bad.recording.json"), []byte(`{"format":"unknown/v0"}`), 0o644); err != nil {
		t.Fatalf("writing bad recording: %v", err)
	}
	err := Build(BuildOptions{
		OutDir:       filepath.Join(tmp, "site"),
		DocsDir:      filepath.Join("..", "..", "docs"),
		NotebooksDir: recDir,
	})
	if err == nil || !strings.Contains(err.Error(), "unsupported format") {
		t.Fatalf("Build error = %v, want unsupported format error", err)
	}
}

func TestBuildRejectsDocCollisions(t *testing.T) {
	t.Run("reserved notebooks directory", func(t *testing.T) {
		tmp := t.TempDir()
		docsDir := filepath.Join(tmp, "docs")
		if err := os.MkdirAll(docsDir, 0o755); err != nil {
			t.Fatalf("mkdir docs: %v", err)
		}
		if err := os.WriteFile(filepath.Join(docsDir, "notebooks.md"), []byte("# Notebooks\n"), 0o644); err != nil {
			t.Fatalf("writing notebooks.md: %v", err)
		}
		err := Build(BuildOptions{
			OutDir:  filepath.Join(tmp, "site"),
			DocsDir: docsDir,
		})
		if err == nil || !strings.Contains(err.Error(), "reserved docs/notebooks/") {
			t.Fatalf("Build error = %v, want reserved docs/notebooks/ collision error", err)
		}
	})

	t.Run("duplicate doc slugs", func(t *testing.T) {
		tmp := t.TempDir()
		docsDir := filepath.Join(tmp, "docs")
		if err := os.MkdirAll(docsDir, 0o755); err != nil {
			t.Fatalf("mkdir docs: %v", err)
		}
		for _, name := range []string{"foo-bar.md", "foo_bar.md"} {
			if err := os.WriteFile(filepath.Join(docsDir, name), []byte("# Title\n"), 0o644); err != nil {
				t.Fatalf("writing %s: %v", name, err)
			}
		}
		err := Build(BuildOptions{
			OutDir:  filepath.Join(tmp, "site"),
			DocsDir: docsDir,
		})
		if err == nil || !strings.Contains(err.Error(), "collide on output path") {
			t.Fatalf("Build error = %v, want duplicate doc slug collision error", err)
		}
	})
}

func TestParseNotebookRecordingUppercaseSuffixFallback(t *testing.T) {
	tmp := t.TempDir()
	recPath := filepath.Join(tmp, "demo.RECORDING.JSON")
	raw := `{"format":"vxpu-notebook-recording/v1","notebook":"","recorded":"2026-12-06T00:00:00+00:00","duration":5.0,"errors":0,"aborted":null,"cells":[],"events":[]}`
	if err := os.WriteFile(recPath, []byte(raw), 0o644); err != nil {
		t.Fatalf("writing recording: %v", err)
	}
	loaded, err := loadNotebookRecordings(tmp, DefaultRepoURL)
	if err != nil {
		t.Fatalf("loadNotebookRecordings: %v", err)
	}
	if len(loaded) != 1 {
		t.Fatalf("got %d recordings, want 1", len(loaded))
	}
	if loaded[0].entry.Notebook != "demo.ipynb" || loaded[0].entry.Slug != "demo" {
		t.Fatalf("got notebook=%q slug=%q, want notebook=%q slug=%q", loaded[0].entry.Notebook, loaded[0].entry.Slug, "demo.ipynb", "demo")
	}
}

func TestRenderMarkdownConstructs(t *testing.T) {
	src := `# Demo Title

Lead paragraph with **clean ` + "`modelstore`" + `-backed tensors** and *emphasis*.

## Section One

> Quoted architectural note.

1. **Parent item.**
   - Nested bullet with [safe link](https://example.com) and [bad link](javascript:alert(1)).

## Section One

| Col A | Col B | Col C |
|---|---|---|
| ` + "`foo`" + ` | a \| b | <script>alert(1)</script> |
| keep | trail \| | c\| |

` + "```go" + `
x := 1 < 2
` + "```" + `

` + "````markdown" + `
` + "```sh" + `
echo hi
` + "```" + `
` + "````" + `

After outer fence.
`
	doc, err := renderMarkdown(src, nil)
	if err != nil {
		t.Fatalf("renderMarkdown: %v", err)
	}
	if doc.Title != "Demo Title" {
		t.Errorf("Title = %q, want %q", doc.Title, "Demo Title")
	}
	if !strings.Contains(doc.Summary, "clean modelstore-backed tensors") {
		t.Errorf("Summary = %q, expected stripped inline markdown", doc.Summary)
	}
	if len(doc.Headings) != 2 || doc.Headings[0].ID != "section-one" || doc.Headings[1].ID != "section-one-1" {
		t.Errorf("Headings = %+v, want disambiguated IDs section-one and section-one-1", doc.Headings)
	}
	htmlOut := string(doc.BodyHTML)
	for _, want := range []string{
		`<strong>clean <code>modelstore</code>-backed tensors</strong>`,
		`<em>emphasis</em>`,
		`<h2 id="section-one">Section One</h2>`,
		`<h2 id="section-one-1">Section One</h2>`,
		`<blockquote>`,
		`<ol>`,
		`<ul>`,
		`<a href="https://example.com" rel="noopener noreferrer">safe link</a>`,
		`<div class="table-wrap"><table>`,
		`<td>a | b</td>`,
		`<td>keep</td>`,
		`<td>trail |</td>`,
		`<td>c|</td>`,
		"<pre><code class=\"language-go\">x := 1 &lt; 2\n</code></pre>",
		"<pre><code class=\"language-markdown\">```sh\necho hi\n```\n</code></pre>",
		`<p>After outer fence.</p>`,
	} {
		if !strings.Contains(htmlOut, want) {
			t.Errorf("rendered HTML missing %q\ngot:\n%s", want, htmlOut)
		}
	}
	if strings.Contains(htmlOut, "javascript:") || strings.Contains(htmlOut, "<script>") {
		t.Errorf("rendered HTML leaked unsafe link or raw script tag:\n%s", htmlOut)
	}
}

func TestRenderMarkdownDisallowedSchemesWithDocLinkResolver(t *testing.T) {
	docOutBySrc := map[string]string{
		"concepts/foo.md": "docs/concepts/foo/index.html",
		"design.md":       "docs/design/index.html",
	}
	resolver := func(rawHref string) string {
		return resolveDocLink("concepts/foo.md", "docs/concepts/foo/index.html", rawHref, docOutBySrc, DefaultRepoURL, DefaultDocsRepoBasePath)
	}
	src := `# Links

See [design](../design.md#overview), [email](mailto:a@b.c), [js](javascript:alert(1)), and [data](data:text/plain,hi).
`
	doc, err := renderMarkdown(src, resolver)
	if err != nil {
		t.Fatalf("renderMarkdown: %v", err)
	}
	htmlOut := string(doc.BodyHTML)

	if !strings.Contains(htmlOut, `<a href="../../design/index.html#overview">design</a>`) {
		t.Errorf("expected local doc link rewrite, got:\n%s", htmlOut)
	}
	for _, forbidden := range []string{
		"mailto:",
		"javascript:",
		"data:",
		"blob/main/vxpu/docs/concepts/mailto",
		`<a href`,
	} {
		// Only the valid design link should produce an anchor tag.
		if forbidden == `<a href` {
			if strings.Count(htmlOut, `<a href`) != 1 {
				t.Errorf("expected exactly 1 anchor tag, got:\n%s", htmlOut)
			}
			continue
		}
		if strings.Contains(htmlOut, forbidden) {
			t.Errorf("disallowed scheme leaked into rendered HTML (%q):\n%s", forbidden, htmlOut)
		}
	}
	if !strings.Contains(htmlOut, "email, js, and data.") {
		t.Errorf("expected disallowed links to fall back to plain text labels, got:\n%s", htmlOut)
	}
}
