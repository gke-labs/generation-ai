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

// Package termrec records CLI sessions as plain-text protojson files and
// renders them into a zero-dependency embedded HTML terminal replay player.
package termrec

import (
	"cmp"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"google.golang.org/protobuf/encoding/protojson"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	// DefaultCols is the default virtual terminal width in character columns.
	DefaultCols int32 = 100
	// DefaultRows is the default virtual terminal height in character rows.
	DefaultRows int32 = 24
)

// Redaction replaces a literal substring (such as a temporary directory path)
// with a stable placeholder in the recorded command line and output events.
type Redaction struct {
	// Old is the literal substring to replace. Empty values are ignored.
	Old string
	// New is the replacement string written into the recording.
	New string
}

// RecordOptions configures a terminal recording session.
type RecordOptions struct {
	// Title is the short heading displayed in the player header bar.
	Title string
	// Command is the shell command line displayed in the prompt and copied by the Copy Command button.
	// When empty, RecordCommand derives it from cmd.Args.
	Command string
	// Cols is the virtual terminal width in character columns (defaults to DefaultCols).
	Cols int32
	// Rows is the virtual terminal height in character rows (defaults to DefaultRows).
	Rows int32
	// Redactions lists literal substring replacements applied to Command and captured output.
	Redactions []Redaction
	// Now returns the current time for event offsets (defaults to time.Now).
	Now func() time.Time
	// Stdout optionally tees recorded stdout writes to another writer.
	Stdout io.Writer
	// Stderr optionally tees recorded stderr writes to another writer.
	Stderr io.Writer
}

// Recorder captures timestamped stdout and stderr chunks into a TerminalRecording.
type Recorder struct {
	mu         sync.Mutex
	opts       RecordOptions
	redactions []Redaction
	now        func() time.Time
	startTime  time.Time
	lastOffset int64
	events     []*pb.TerminalEvent
}

// NewRecorder starts a new terminal recording session using opts.
func NewRecorder(opts RecordOptions) *Recorder {
	if opts.Cols <= 0 {
		opts.Cols = DefaultCols
	}
	if opts.Rows <= 0 {
		opts.Rows = DefaultRows
	}
	nowFn := opts.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	redactions := normalizeRedactions(opts.Redactions)
	return &Recorder{
		opts:       opts,
		redactions: redactions,
		now:        nowFn,
		startTime:  nowFn(),
	}
}

// Stdout returns an io.Writer that records stdout chunks with monotonic offsets.
func (r *Recorder) Stdout() io.Writer {
	return &streamWriter{rec: r, stream: pb.TerminalStream_TERMINAL_STREAM_STDOUT, tee: r.opts.Stdout}
}

// Stderr returns an io.Writer that records stderr chunks with monotonic offsets.
func (r *Recorder) Stderr() io.Writer {
	return &streamWriter{rec: r, stream: pb.TerminalStream_TERMINAL_STREAM_STDERR, tee: r.opts.Stderr}
}

// WriteEvent records one output chunk on stream at the current monotonic offset.
// Adjacent chunks written to the same stream within the same millisecond are coalesced.
func (r *Recorder) WriteEvent(stream pb.TerminalStream, text string) {
	if text == "" {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	offset := r.currentOffsetLocked()
	if n := len(r.events); n > 0 && r.events[n-1].OffsetMs == offset && r.events[n-1].Stream == stream {
		r.events[n-1].Text += text
		return
	}
	r.events = append(r.events, &pb.TerminalEvent{
		OffsetMs: offset,
		Stream:   stream,
		Text:     text,
	})
}

// Finish closes the recording with exitCode, applies configured redactions, and
// returns the completed TerminalRecording.
func (r *Recorder) Finish(exitCode int32) *pb.TerminalRecording {
	r.mu.Lock()
	defer r.mu.Unlock()
	duration := r.currentOffsetLocked()
	events := make([]*pb.TerminalEvent, len(r.events))
	for i, ev := range r.events {
		events[i] = &pb.TerminalEvent{
			OffsetMs: ev.OffsetMs,
			Stream:   ev.Stream,
			Text:     ev.Text,
		}
	}
	events = applyRedactionsToEvents(events, r.redactions)
	cmdLine := applyRedactions(r.opts.Command, r.redactions)
	return &pb.TerminalRecording{
		Title:      r.opts.Title,
		Command:    cmdLine,
		Cols:       r.opts.Cols,
		Rows:       r.opts.Rows,
		ExitCode:   exitCode,
		DurationMs: duration,
		Events:     events,
	}
}

func (r *Recorder) currentOffsetLocked() int64 {
	elapsed := r.now().Sub(r.startTime).Milliseconds()
	if elapsed < 0 {
		elapsed = 0
	}
	if elapsed < r.lastOffset {
		elapsed = r.lastOffset
	}
	r.lastOffset = elapsed
	return elapsed
}

type streamWriter struct {
	rec    *Recorder
	stream pb.TerminalStream
	tee    io.Writer
}

func (w *streamWriter) Write(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	w.rec.WriteEvent(w.stream, string(p))
	if w.tee != nil {
		if _, err := w.tee.Write(p); err != nil {
			return 0, err
		}
	}
	return len(p), nil
}

// RecordCommand runs cmd, records its stdout, stderr, timing, and exit code,
// and returns the completed TerminalRecording alongside any execution error.
func RecordCommand(cmd *exec.Cmd, opts RecordOptions) (*pb.TerminalRecording, error) {
	if cmd == nil {
		return nil, errors.New("command must not be nil")
	}
	if strings.TrimSpace(opts.Command) == "" {
		opts.Command = formatCommandArgs(cmd.Args)
	}
	if cmd.Stdout != nil {
		if opts.Stdout != nil {
			opts.Stdout = io.MultiWriter(cmd.Stdout, opts.Stdout)
		} else {
			opts.Stdout = cmd.Stdout
		}
	}
	if cmd.Stderr != nil {
		if opts.Stderr != nil {
			opts.Stderr = io.MultiWriter(cmd.Stderr, opts.Stderr)
		} else {
			opts.Stderr = cmd.Stderr
		}
	}

	rec := NewRecorder(opts)
	cmd.Stdout = rec.Stdout()
	cmd.Stderr = rec.Stderr()

	err := cmd.Run()
	exitCode := int32(0)
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			exitCode = int32(exitErr.ExitCode())
		} else {
			exitCode = -1
		}
	}
	return rec.Finish(exitCode), err
}

// Validate checks that rec has valid terminal dimensions, supported streams,
// and monotonically non-decreasing event timestamps within DurationMs.
func Validate(rec *pb.TerminalRecording) error {
	if rec == nil {
		return errors.New("terminal recording must not be nil")
	}
	if rec.GetCols() <= 0 {
		return fmt.Errorf("cols must be positive, got %d", rec.GetCols())
	}
	if rec.GetRows() <= 0 {
		return fmt.Errorf("rows must be positive, got %d", rec.GetRows())
	}
	if rec.GetDurationMs() < 0 {
		return fmt.Errorf("duration_ms must be non-negative, got %d", rec.GetDurationMs())
	}
	var prev int64
	for i, ev := range rec.GetEvents() {
		if ev == nil {
			return fmt.Errorf("event %d must not be nil", i)
		}
		if ev.GetOffsetMs() < 0 {
			return fmt.Errorf("event %d has negative offset_ms %d", i, ev.GetOffsetMs())
		}
		if i > 0 && ev.GetOffsetMs() < prev {
			return fmt.Errorf("event %d offset_ms %d precedes previous offset_ms %d", i, ev.GetOffsetMs(), prev)
		}
		switch ev.GetStream() {
		case pb.TerminalStream_TERMINAL_STREAM_STDOUT, pb.TerminalStream_TERMINAL_STREAM_STDERR:
		default:
			return fmt.Errorf("event %d has unsupported stream %v", i, ev.GetStream())
		}
		prev = ev.GetOffsetMs()
	}
	if len(rec.GetEvents()) > 0 && rec.GetDurationMs() < prev {
		return fmt.Errorf("duration_ms %d is less than final event offset_ms %d", rec.GetDurationMs(), prev)
	}
	return nil
}

// MarshalJSON validates rec and encodes it as formatted protojson with a trailing newline.
func MarshalJSON(rec *pb.TerminalRecording) ([]byte, error) {
	if err := Validate(rec); err != nil {
		return nil, err
	}
	data, err := protojson.MarshalOptions{
		Multiline:     true,
		Indent:        "  ",
		UseProtoNames: true,
	}.Marshal(rec)
	if err != nil {
		return nil, fmt.Errorf("marshaling terminal recording: %w", err)
	}
	return append(data, '\n'), nil
}

// UnmarshalJSON decodes a protojson TerminalRecording and validates it.
func UnmarshalJSON(data []byte) (*pb.TerminalRecording, error) {
	rec := &pb.TerminalRecording{}
	if err := protojson.Unmarshal(data, rec); err != nil {
		return nil, fmt.Errorf("unmarshaling terminal recording: %w", err)
	}
	if err := Validate(rec); err != nil {
		return nil, err
	}
	return rec, nil
}

// WriteFile validates rec and writes it as formatted protojson to path.
func WriteFile(path string, rec *pb.TerminalRecording) error {
	data, err := MarshalJSON(rec)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("creating directory for %s: %w", path, err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf("writing %s: %w", path, err)
	}
	return nil
}

// ReadFile reads and validates a protojson TerminalRecording from path.
func ReadFile(path string) (*pb.TerminalRecording, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("reading %s: %w", path, err)
	}
	rec, err := UnmarshalJSON(data)
	if err != nil {
		return nil, fmt.Errorf("parsing %s: %w", path, err)
	}
	return rec, nil
}

func normalizeRedactions(in []Redaction) []Redaction {
	var out []Redaction
	for _, r := range in {
		if r.Old == "" {
			continue
		}
		out = append(out, r)
	}
	// Apply longer prefixes before shorter ones so nested paths redact cleanly.
	slices.SortStableFunc(out, func(a, b Redaction) int {
		return cmp.Compare(len(b.Old), len(a.Old))
	})
	return out
}

func applyRedactions(s string, redactions []Redaction) string {
	for _, r := range redactions {
		s = strings.ReplaceAll(s, r.Old, r.New)
	}
	return s
}

// applyRedactionsToEvents replaces redacted substrings within individual events
// and across adjacent same-stream event boundaries without merging timestamps.
func applyRedactionsToEvents(events []*pb.TerminalEvent, redactions []Redaction) []*pb.TerminalEvent {
	if len(redactions) == 0 || len(events) == 0 {
		return events
	}
	for _, r := range redactions {
		for _, ev := range events {
			ev.Text = strings.ReplaceAll(ev.Text, r.Old, r.New)
		}
		redactAcrossStreamBoundaries(events, r)
	}
	filtered := events[:0]
	for _, ev := range events {
		if ev.Text != "" {
			filtered = append(filtered, ev)
		}
	}
	return filtered
}

func redactAcrossStreamBoundaries(events []*pb.TerminalEvent, r Redaction) {
	start := 0
	for start < len(events) {
		stream := events[start].Stream
		end := start + 1
		for end < len(events) && events[end].Stream == stream {
			end++
		}
		if end-start > 1 {
			redactSpan(events[start:end], r)
		}
		start = end
	}
}

func redactSpan(span []*pb.TerminalEvent, r Redaction) {
	for {
		var joined strings.Builder
		starts := make([]int, len(span))
		for i, ev := range span {
			starts[i] = joined.Len()
			joined.WriteString(ev.Text)
		}
		full := joined.String()
		idx := strings.Index(full, r.Old)
		if idx < 0 {
			return
		}
		matchEnd := idx + len(r.Old)
		first := 0
		for first+1 < len(span) && starts[first+1] <= idx {
			first++
		}
		last := first
		for last+1 < len(span) && starts[last+1] < matchEnd {
			last++
		}
		firstLocalStart := idx - starts[first]
		if first == last {
			firstLocalEnd := matchEnd - starts[first]
			span[first].Text = span[first].Text[:firstLocalStart] + r.New + span[first].Text[firstLocalEnd:]
			continue
		}
		span[first].Text = span[first].Text[:firstLocalStart] + r.New
		for i := first + 1; i < last; i++ {
			span[i].Text = ""
		}
		lastLocalEnd := matchEnd - starts[last]
		span[last].Text = span[last].Text[lastLocalEnd:]
	}
}

func formatCommandArgs(args []string) string {
	if len(args) == 0 {
		return ""
	}
	quoted := make([]string, len(args))
	for i, arg := range args {
		quoted[i] = shellQuoteArg(arg)
	}
	return strings.Join(quoted, " ")
}

func shellQuoteArg(arg string) string {
	if arg == "" {
		return `""`
	}
	if !strings.ContainsAny(arg, " \t\n\"'\\$`|&;<>()*?[]{}") {
		return arg
	}
	return `"` + strings.NewReplacer(`\`, `\\`, `"`, `\"`, `$`, `\$`, "`", "\\`").Replace(arg) + `"`
}
