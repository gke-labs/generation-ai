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
	"html"
	"html/template"
	"strconv"
	"strings"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

type ansiState struct {
	bold      bool
	dim       bool
	italic    bool
	underline bool
	fg        int
	bg        int
}

func (s *ansiState) reset() {
	*s = ansiState{}
}

func (s *ansiState) applySGR(params string) {
	if params == "" {
		s.reset()
		return
	}
	for _, part := range strings.Split(params, ";") {
		if part == "" {
			s.reset()
			continue
		}
		code, err := strconv.Atoi(part)
		if err != nil {
			continue
		}
		switch {
		case code == 0:
			s.reset()
		case code == 1:
			s.bold = true
		case code == 2:
			s.dim = true
		case code == 3:
			s.italic = true
		case code == 4:
			s.underline = true
		case code == 22:
			s.bold = false
			s.dim = false
		case code == 23:
			s.italic = false
		case code == 24:
			s.underline = false
		case (code >= 30 && code <= 37) || (code >= 90 && code <= 97):
			s.fg = code
		case code == 39:
			s.fg = 0
		case (code >= 40 && code <= 47) || (code >= 100 && code <= 107):
			s.bg = code
		case code == 49:
			s.bg = 0
		}
	}
}

func (s ansiState) classes(stream pb.TerminalStream) string {
	var cls []string
	if stream == pb.TerminalStream_TERMINAL_STREAM_STDERR {
		cls = append(cls, "tr-stderr")
	}
	if s.bold {
		cls = append(cls, "tr-bold")
	}
	if s.dim {
		cls = append(cls, "tr-dim")
	}
	if s.italic {
		cls = append(cls, "tr-italic")
	}
	if s.underline {
		cls = append(cls, "tr-ul")
	}
	if s.fg != 0 {
		cls = append(cls, "tr-fg-"+strconv.Itoa(s.fg))
	}
	if s.bg != 0 {
		cls = append(cls, "tr-bg-"+strconv.Itoa(s.bg))
	}
	return strings.Join(cls, " ")
}

// renderStaticOutput renders the complete final terminal output as safely
// escaped HTML with ANSI SGR spans so pages remain readable without JavaScript.
func renderStaticOutput(events []*pb.TerminalEvent) template.HTML {
	var out strings.Builder
	var state ansiState
	for _, ev := range events {
		if ev == nil || ev.GetText() == "" {
			continue
		}
		renderANSIText(&out, ev.GetText(), ev.GetStream(), &state)
	}
	return template.HTML(out.String())
}

func renderANSIText(out *strings.Builder, text string, stream pb.TerminalStream, state *ansiState) {
	text = strings.ReplaceAll(text, "\r\n", "\n")
	i := 0
	for i < len(text) {
		esc := strings.IndexByte(text[i:], 0x1b)
		if esc < 0 {
			writeStyledText(out, text[i:], stream, *state)
			return
		}
		if esc > 0 {
			writeStyledText(out, text[i:i+esc], stream, *state)
		}
		i += esc
		next := consumeEscape(text, i, state)
		if next <= i {
			// Skip lone ESC bytes rather than emitting raw control characters.
			i++
			continue
		}
		i = next
	}
}

func consumeEscape(text string, start int, state *ansiState) int {
	if start+1 >= len(text) {
		return start + 1
	}
	switch text[start+1] {
	case '[':
		// CSI sequence: ESC [ <params> <final byte 0x40..0x7E>
		j := start + 2
		for j < len(text) && (text[j] < 0x40 || text[j] > 0x7e) {
			j++
		}
		if j >= len(text) {
			return len(text)
		}
		if text[j] == 'm' {
			state.applySGR(text[start+2 : j])
		}
		return j + 1
	case ']':
		// OSC sequence: ESC ] ... (BEL or ESC \)
		j := start + 2
		for j < len(text) {
			if text[j] == 0x07 {
				return j + 1
			}
			if text[j] == 0x1b && j+1 < len(text) && text[j+1] == '\\' {
				return j + 2
			}
			j++
		}
		return len(text)
	default:
		return start + 2
	}
}

func writeStyledText(out *strings.Builder, plain string, stream pb.TerminalStream, state ansiState) {
	if plain == "" {
		return
	}
	escaped := html.EscapeString(plain)
	cls := state.classes(stream)
	if cls == "" {
		out.WriteString(escaped)
		return
	}
	out.WriteString(`<span class="`)
	out.WriteString(cls)
	out.WriteString(`">`)
	out.WriteString(escaped)
	out.WriteString(`</span>`)
}
