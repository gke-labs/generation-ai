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
	_ "embed"
	"fmt"
	"html/template"
	"strings"

	"google.golang.org/protobuf/encoding/protojson"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

//go:embed templates/player.css
var playerCSS string

//go:embed templates/player.js
var playerJS string

//go:embed templates/player.html
var playerHTML string

//go:embed templates/standalone.html
var standaloneHTML string

//go:embed templates/walkthrough.html
var walkthroughHTML string

var (
	playerTemplate      = template.Must(template.New("termrec-player").Parse(playerHTML))
	standaloneTemplate  = template.Must(template.New("termrec-standalone").Parse(standaloneHTML))
	walkthroughTemplate = template.Must(template.New("termrec-walkthrough").Parse(walkthroughHTML))
)

// PlayerCSS returns the self-contained stylesheet for embedded terminal players.
// It uses the site dark-theme CSS custom properties with standalone fallbacks.
func PlayerCSS() template.CSS {
	return template.CSS(playerCSS)
}

// PlayerJS returns the zero-dependency vanilla JavaScript runtime that drives
// all embedded terminal players on a page.
func PlayerJS() template.JS {
	return template.JS(playerJS)
}

type playerView struct {
	// Title is the short heading displayed in the player header bar.
	Title string
	// Command is the shell command shown in the prompt and copied by the Copy Command button.
	Command string
	// Cols is the virtual terminal width in character columns.
	Cols int32
	// Rows is the virtual terminal height in character rows.
	Rows int32
	// ExitCode is the recorded command exit status.
	ExitCode int32
	// DurationMs is the timeline duration in milliseconds.
	DurationMs int64
	// ScrubMax is the range input maximum (at least 1 so zero-duration clips render a valid slider).
	ScrubMax int64
	// DurationLabel is the formatted total duration string shown beside the scrub bar.
	DurationLabel string
	// StaticOutput is the pre-rendered, safely escaped ANSI HTML output for no-JS fallback.
	StaticOutput template.HTML
	// DataJSON is the script-safe compact protojson recording payload parsed by player.js.
	DataJSON template.JS
}

// RenderPlayer validates rec and renders an embeddable HTML terminal player
// widget with a static pre-rendered output fallback for non-JS browsers.
func RenderPlayer(rec *pb.TerminalRecording) (template.HTML, error) {
	if err := Validate(rec); err != nil {
		return "", err
	}
	rawJSON, err := protojson.MarshalOptions{
		UseProtoNames: true,
	}.Marshal(rec)
	if err != nil {
		return "", fmt.Errorf("marshaling recording for player: %w", err)
	}
	title := strings.TrimSpace(rec.GetTitle())
	if title == "" {
		title = "Terminal Recording"
	}
	durationMs := rec.GetDurationMs()
	scrubMax := durationMs
	if scrubMax < 1 {
		scrubMax = 1
	}
	view := playerView{
		Title:         title,
		Command:       rec.GetCommand(),
		Cols:          rec.GetCols(),
		Rows:          rec.GetRows(),
		ExitCode:      rec.GetExitCode(),
		DurationMs:    durationMs,
		ScrubMax:      scrubMax,
		DurationLabel: formatDurationMs(durationMs),
		StaticOutput:  renderStaticOutput(rec.GetEvents()),
		DataJSON:      escapeScriptJSON(rawJSON),
	}
	var buf bytes.Buffer
	if err := playerTemplate.Execute(&buf, view); err != nil {
		return "", fmt.Errorf("rendering terminal player: %w", err)
	}
	return template.HTML(buf.String()), nil
}

type standalonePageView struct {
	// Title is the HTML document title.
	Title string
	// CSS is the embedded player stylesheet.
	CSS template.CSS
	// JS is the embedded player script.
	JS template.JS
	// Player is the rendered terminal player widget.
	Player template.HTML
}

// RenderStandalonePage renders a complete, self-contained HTML page embedding
// one terminal recording with its CSS, vanilla JS runtime, and static fallback.
func RenderStandalonePage(rec *pb.TerminalRecording) ([]byte, error) {
	player, err := RenderPlayer(rec)
	if err != nil {
		return nil, err
	}
	title := strings.TrimSpace(rec.GetTitle())
	if title == "" {
		title = "Terminal Recording"
	}
	var buf bytes.Buffer
	if err := standaloneTemplate.Execute(&buf, standalonePageView{
		Title:  title,
		CSS:    PlayerCSS(),
		JS:     PlayerJS(),
		Player: player,
	}); err != nil {
		return nil, fmt.Errorf("rendering standalone page: %w", err)
	}
	return buf.Bytes(), nil
}

// WalkthroughStep pairs prose context with a test-captured terminal recording.
type WalkthroughStep struct {
	// Heading is the step title displayed above the recording player.
	Heading string
	// Description explains what the command demonstrates.
	Description string
	// Recording is the test-captured TerminalRecording embedded in this step.
	Recording *pb.TerminalRecording
}

type renderedWalkthroughStep struct {
	// Number is the 1-based step index.
	Number int
	// Heading is the step title.
	Heading string
	// Description is the step summary prose.
	Description string
	// Player is the rendered terminal player widget.
	Player template.HTML
}

type walkthroughPageView struct {
	// Title is the walkthrough page title.
	Title string
	// Subtitle introduces the walkthrough workflow.
	Subtitle string
	// CSS is the embedded player stylesheet.
	CSS template.CSS
	// JS is the embedded player script shared by all players on the page.
	JS template.JS
	// Steps lists the rendered walkthrough steps in display order.
	Steps []renderedWalkthroughStep
}

// RenderWalkthroughPage renders a self-contained HTML walkthrough page containing
// one or more steps with embedded terminal players sharing a single CSS/JS bundle.
func RenderWalkthroughPage(title, subtitle string, steps []WalkthroughStep) ([]byte, error) {
	rendered := make([]renderedWalkthroughStep, 0, len(steps))
	for i, step := range steps {
		player, err := RenderPlayer(step.Recording)
		if err != nil {
			return nil, fmt.Errorf("step %d (%s): %w", i+1, step.Heading, err)
		}
		rendered = append(rendered, renderedWalkthroughStep{
			Number:      i + 1,
			Heading:     step.Heading,
			Description: step.Description,
			Player:      player,
		})
	}
	var buf bytes.Buffer
	if err := walkthroughTemplate.Execute(&buf, walkthroughPageView{
		Title:    title,
		Subtitle: subtitle,
		CSS:      PlayerCSS(),
		JS:       PlayerJS(),
		Steps:    rendered,
	}); err != nil {
		return nil, fmt.Errorf("rendering walkthrough page: %w", err)
	}
	return buf.Bytes(), nil
}

func formatDurationMs(ms int64) string {
	if ms < 0 {
		ms = 0
	}
	return fmt.Sprintf("%.1fs", float64(ms)/1000.0)
}

// escapeScriptJSON escapes HTML-significant characters inside JSON so an
// embedded <script type="application/json"> tag can never be broken out of.
func escapeScriptJSON(raw []byte) template.JS {
	replacer := strings.NewReplacer(
		"<", `\u003c`,
		">", `\u003e`,
		"&", `\u0026`,
		"\u2028", `\u2028`,
		"\u2029", `\u2029`,
	)
	return template.JS(replacer.Replace(string(raw)))
}
