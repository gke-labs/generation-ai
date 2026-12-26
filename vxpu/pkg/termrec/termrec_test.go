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

package termrec

import (
	"bytes"
	"encoding/json"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func TestRecorder_RoundTripMonotonicityAndRedaction(t *testing.T) {
	base := time.Date(2026, 12, 5, 12, 0, 0, 0, time.UTC)
	times := []time.Time{
		base,
		base.Add(25 * time.Millisecond),
		base.Add(10 * time.Millisecond), // Backwards jump must clamp to previous offset.
		base.Add(80 * time.Millisecond),
		base.Add(150 * time.Millisecond),
		base.Add(220 * time.Millisecond),
	}
	idx := 0
	nowFn := func() time.Time {
		if idx >= len(times) {
			return times[len(times)-1]
		}
		v := times[idx]
		idx++
		return v
	}

	var stdoutTee bytes.Buffer
	rec := NewRecorder(RecordOptions{
		Title:   "Explain artifact",
		Command: "vxpu explain --artifact /tmp/test-run-42/model",
		Cols:    96,
		Rows:    20,
		Now:     nowFn,
		Stdout:  &stdoutTee,
		Redactions: []Redaction{
			{Old: "/tmp/test-run-42", New: "<tmp>"},
			{Old: "/tmp/test-run-42/model", New: "./model"},
		},
	})

	// Split the redacted path across two stdout writes to verify boundary redaction.
	if _, err := rec.Stdout().Write([]byte("loading /tmp/test-run-")); err != nil {
		t.Fatalf("write stdout chunk 1: %v", err)
	}
	if _, err := rec.Stdout().Write([]byte("42/model/manifest.json\n")); err != nil {
		t.Fatalf("write stdout chunk 2: %v", err)
	}
	if _, err := rec.Stderr().Write([]byte("note: cached in /tmp/test-run-42\n")); err != nil {
		t.Fatalf("write stderr: %v", err)
	}
	if _, err := rec.Stdout().Write([]byte("done\n")); err != nil {
		t.Fatalf("write stdout chunk 3: %v", err)
	}

	got := rec.Finish(0)

	if got.GetCommand() != "vxpu explain --artifact ./model" {
		t.Fatalf("command = %q, want longest-prefix redaction", got.GetCommand())
	}
	if !strings.Contains(stdoutTee.String(), "/tmp/test-run-42/model") {
		t.Fatalf("tee stdout should preserve unredacted live output, got %q", stdoutTee.String())
	}

	// Verify file write/read round-trip via protojson.
	outPath := filepath.Join(t.TempDir(), "session.recording.json")
	if err := WriteFile(outPath, got); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	loaded, err := ReadFile(outPath)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	if !proto.Equal(got, loaded) {
		t.Fatalf("round-trip mismatch:\ngot:  %v\nwant: %v", loaded, got)
	}

	// Check timestamp monotonicity and zero leaked temp paths.
	var prev int64
	var combined strings.Builder
	for i, ev := range loaded.GetEvents() {
		if i > 0 && ev.GetOffsetMs() < prev {
			t.Fatalf("event %d offset %d < previous %d", i, ev.GetOffsetMs(), prev)
		}
		prev = ev.GetOffsetMs()
		combined.WriteString(ev.GetText())
	}
	if strings.Contains(combined.String(), "/tmp/test-run-42") {
		t.Fatalf("redacted path leaked into output: %q", combined.String())
	}
	if !strings.Contains(combined.String(), "loading ./model/manifest.json\n") {
		t.Fatalf("expected split-chunk redaction in stdout, got %q", combined.String())
	}
	if !strings.Contains(combined.String(), "note: cached in <tmp>\n") {
		t.Fatalf("expected stderr redaction, got %q", combined.String())
	}
	if loaded.GetDurationMs() < prev {
		t.Fatalf("duration_ms %d < final offset %d", loaded.GetDurationMs(), prev)
	}
}

func TestValidate_RejectsInvalidRecordings(t *testing.T) {
	validEvent := &pb.TerminalEvent{
		OffsetMs: 10,
		Stream:   pb.TerminalStream_TERMINAL_STREAM_STDOUT,
		Text:     "ok\n",
	}
	cases := []struct {
		name string
		rec  *pb.TerminalRecording
	}{
		{name: "nil", rec: nil},
		{name: "zero_cols", rec: &pb.TerminalRecording{Cols: 0, Rows: 24}},
		{name: "zero_rows", rec: &pb.TerminalRecording{Cols: 80, Rows: 0}},
		{name: "negative_duration", rec: &pb.TerminalRecording{Cols: 80, Rows: 24, DurationMs: -1}},
		{
			name: "non_monotonic_events",
			rec: &pb.TerminalRecording{
				Cols: 80, Rows: 24, DurationMs: 50,
				Events: []*pb.TerminalEvent{
					{OffsetMs: 30, Stream: pb.TerminalStream_TERMINAL_STREAM_STDOUT, Text: "a"},
					{OffsetMs: 20, Stream: pb.TerminalStream_TERMINAL_STREAM_STDOUT, Text: "b"},
				},
			},
		},
		{
			name: "unspecified_stream",
			rec: &pb.TerminalRecording{
				Cols: 80, Rows: 24, DurationMs: 20,
				Events: []*pb.TerminalEvent{{OffsetMs: 5, Text: "a"}},
			},
		},
		{
			name: "duration_shorter_than_events",
			rec: &pb.TerminalRecording{
				Cols: 80, Rows: 24, DurationMs: 5,
				Events: []*pb.TerminalEvent{validEvent},
			},
		},
	}
	for _, tc := range cases {
		if err := Validate(tc.rec); err == nil {
			t.Errorf("%s: expected validation error, got nil", tc.name)
		}
	}
}

func TestRecordCommand_ExitCodeAndRedaction(t *testing.T) {
	tmpDir := t.TempDir()

	okCmd := exec.Command("sh", "-c", `printf 'dir=%s\n' "$1"; printf 'warn\n' >&2`, "_", tmpDir)
	okRec, err := RecordCommand(okCmd, RecordOptions{
		Title:   "Shell check",
		Command: "demo --dir " + tmpDir,
		Redactions: []Redaction{
			{Old: tmpDir, New: "./workspace"},
		},
	})
	if err != nil {
		t.Fatalf("RecordCommand(exit 0): %v", err)
	}
	if okRec.GetExitCode() != 0 {
		t.Fatalf("exit_code = %d, want 0", okRec.GetExitCode())
	}
	if okRec.GetCommand() != "demo --dir ./workspace" {
		t.Fatalf("command = %q, want redacted path", okRec.GetCommand())
	}
	var gotOut, gotErr strings.Builder
	for _, ev := range okRec.GetEvents() {
		if ev.GetStream() == pb.TerminalStream_TERMINAL_STREAM_STDOUT {
			gotOut.WriteString(ev.GetText())
		} else {
			gotErr.WriteString(ev.GetText())
		}
	}
	if gotOut.String() != "dir=./workspace\n" {
		t.Fatalf("stdout = %q, want %q", gotOut.String(), "dir=./workspace\n")
	}
	if gotErr.String() != "warn\n" {
		t.Fatalf("stderr = %q, want %q", gotErr.String(), "warn\n")
	}

	failCmd := exec.Command("sh", "-c", `printf 'boom\n' >&2; exit 7`)
	failRec, err := RecordCommand(failCmd, RecordOptions{Title: "Failing command"})
	if err == nil {
		t.Fatalf("expected error from failing command")
	}
	if failRec.GetExitCode() != 7 {
		t.Fatalf("exit_code = %d, want 7", failRec.GetExitCode())
	}
}

func TestRenderPlayer_ControlsANSIFallbackAndXSSSafety(t *testing.T) {
	xssPayload := "</script><img src=x onerror=alert(1)>"
	rec := &pb.TerminalRecording{
		Title:      "Safe Player " + xssPayload,
		Command:    "vxpu ask " + xssPayload,
		Cols:       100,
		Rows:       24,
		ExitCode:   0,
		DurationMs: 1200,
		Events: []*pb.TerminalEvent{
			{
				OffsetMs: 100,
				Stream:   pb.TerminalStream_TERMINAL_STREAM_STDOUT,
				Text:     "\x1b]0;window-title\x07\x1b[1;32mPASS\x1b[0m " + xssPayload + "\n",
			},
			{
				OffsetMs: 650,
				Stream:   pb.TerminalStream_TERMINAL_STREAM_STDERR,
				Text:     "\x1b[33mwarn\x1b[0m line\n",
			},
		},
	}

	htmlFrag, err := RenderPlayer(rec)
	if err != nil {
		t.Fatalf("RenderPlayer: %v", err)
	}
	out := string(htmlFrag)

	for _, want := range []string{
		`class="tr-player"`,
		`data-tr-play`,
		`data-tr-restart`,
		`data-tr-scrub`,
		`type="range"`,
		`data-tr-speed="1"`,
		`data-tr-speed="2"`,
		`data-tr-speed="instant"`,
		`data-tr-copy`,
		`Copy Command`,
		`<noscript>`,
		`<span class="tr-bold tr-fg-32">PASS</span>`,
		`<span class="tr-stderr tr-fg-33">warn</span>`,
	} {
		if !strings.Contains(out, want) {
			t.Errorf("player HTML missing %q", want)
		}
	}

	const marker = `<script type="application/json" class="tr-data">`
	start := strings.Index(out, marker)
	if start < 0 {
		t.Fatalf("missing embedded JSON script block")
	}
	markupBeforeJSON := out[:start]
	if strings.Contains(markupBeforeJSON, "window-title") {
		t.Errorf("OSC sequence title should be stripped from static output")
	}
	if strings.Contains(out, xssPayload) {
		t.Errorf("unescaped XSS payload found in player HTML")
	}
	if strings.Contains(out, "<img src=x") {
		t.Errorf("raw HTML tag from XSS payload leaked into player HTML")
	}

	// Verify embedded JSON inside <script class="tr-data"> parses back cleanly.
	rest := out[start+len(marker):]
	end := strings.Index(rest, "</script>")
	if end < 0 {
		t.Fatalf("missing closing </script> tag")
	}
	var parsed map[string]any
	if err := json.Unmarshal([]byte(rest[:end]), &parsed); err != nil {
		t.Fatalf("embedded JSON is invalid: %v", err)
	}
	if parsed["command"] != rec.GetCommand() {
		t.Fatalf("embedded command = %v, want %q", parsed["command"], rec.GetCommand())
	}

	// Verify PlayerJS uses safe DOM construction with zero innerHTML calls.
	js := string(PlayerJS())
	for _, forbidden := range []string{"innerHTML", "outerHTML", "insertAdjacentHTML"} {
		if strings.Contains(js, forbidden) {
			t.Errorf("player.js must not use %s", forbidden)
		}
	}

	// Verify standalone and multi-step walkthrough page rendering.
	page, err := RenderStandalonePage(rec)
	if err != nil {
		t.Fatalf("RenderStandalonePage: %v", err)
	}
	if !strings.Contains(string(page), "<!DOCTYPE html>") || !strings.Contains(string(page), ".tr-player") {
		t.Fatalf("unexpected standalone page output")
	}

	wt, err := RenderWalkthroughPage("vXPU Walkthrough", "Captured directly from Go tests.", []WalkthroughStep{
		{Heading: "Inspect hardware", Description: "List catalog machines.", Recording: rec},
		{Heading: "Run inference", Description: "Ask a model.", Recording: rec},
	})
	if err != nil {
		t.Fatalf("RenderWalkthroughPage: %v", err)
	}
	if strings.Count(string(wt), `class="tr-player"`) != 2 {
		t.Fatalf("expected 2 embedded players in walkthrough page")
	}
}
