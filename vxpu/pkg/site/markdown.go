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
	"fmt"
	"html"
	"html/template"
	"strings"
	"unicode"
)

type docHeading struct {
	// Level is the HTML heading level (2 for h2, 3 for h3, etc.).
	Level int
	// ID is the GitHub-compatible fragment identifier for this heading.
	ID string
	// Text is the plain display text of the heading.
	Text string
}

type markdownDoc struct {
	// Title is the plain text of the first level-1 heading, when present.
	Title string
	// Summary is the plain text of the first lead paragraph after the title.
	Summary string
	// Headings lists level-2 and level-3 headings for table-of-contents navigation.
	Headings []docHeading
	// BodyHTML is the rendered HTML body omitting the leading level-1 heading.
	BodyHTML template.HTML
}

func renderMarkdown(src string, resolveLink func(rawHref string) string) markdownDoc {
	lines := strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n")
	r := &markdownRenderer{
		resolveLink: resolveLink,
		usedIDs:     make(map[string]int),
	}
	var out strings.Builder
	r.renderBlocks(lines, &out, true)
	return markdownDoc{
		Title:    r.title,
		Summary:  r.summary,
		Headings: r.headings,
		BodyHTML: template.HTML(out.String()),
	}
}

type markdownRenderer struct {
	// resolveLink rewrites relative documentation links to site or repository URLs.
	resolveLink func(rawHref string) string
	// usedIDs tracks emitted heading IDs to keep anchor IDs unique within one document.
	usedIDs map[string]int
	// title stores the first level-1 heading text.
	title string
	// summary stores the first top-level paragraph text.
	summary string
	// headings records H2 and H3 headings for table-of-contents navigation.
	headings []docHeading
}

func (r *markdownRenderer) renderBlocks(lines []string, out *strings.Builder, topLevel bool) {
	i := 0
	for i < len(lines) {
		line := lines[i]
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			i++
			continue
		}
		if fence, ok := parseFenceStart(trimmed); ok {
			i = r.renderFencedCode(lines, i+1, fence, out)
			continue
		}
		if level, rawHeading, ok := parseATXHeading(trimmed); ok {
			r.renderHeading(level, rawHeading, out, topLevel)
			i++
			continue
		}
		if isHorizontalRule(trimmed) {
			out.WriteString("<hr>\n")
			i++
			continue
		}
		if strings.HasPrefix(trimmed, ">") {
			i = r.renderBlockquote(lines, i, out)
			continue
		}
		if i+1 < len(lines) && isTableHeader(lines[i], lines[i+1]) {
			i = r.renderTable(lines, i, out)
			continue
		}
		if item, ok := parseListItem(line); ok {
			i = r.renderList(lines, i, item.indent, item.ordered, out)
			continue
		}
		i = r.renderParagraph(lines, i, out, topLevel)
	}
}

func (r *markdownRenderer) renderFencedCode(lines []string, start int, fence fenceStart, out *strings.Builder) int {
	i := start
	var codeLines []string
	for i < len(lines) {
		if isFenceEnd(strings.TrimSpace(lines[i]), fence) {
			i++
			break
		}
		codeLines = append(codeLines, lines[i])
		i++
	}
	if fence.lang != "" {
		fmt.Fprintf(out, "<pre><code class=\"language-%s\">%s</code></pre>\n",
			html.EscapeString(fence.lang), html.EscapeString(strings.Join(codeLines, "\n")))
	} else {
		fmt.Fprintf(out, "<pre><code>%s</code></pre>\n",
			html.EscapeString(strings.Join(codeLines, "\n")))
	}
	return i
}

func (r *markdownRenderer) renderHeading(level int, rawHeading string, out *strings.Builder, topLevel bool) {
	plain := stripInlineMarkdown(rawHeading)
	id := r.uniqueHeadingID(plain)
	if topLevel && level == 1 && r.title == "" {
		r.title = plain
		return
	}
	if topLevel && (level == 2 || level == 3) {
		r.headings = append(r.headings, docHeading{
			Level: level,
			ID:    id,
			Text:  plain,
		})
	}
	fmt.Fprintf(out, "<h%d id=\"%s\">%s</h%d>\n", level, html.EscapeString(id), r.renderInline(rawHeading), level)
}

func (r *markdownRenderer) renderBlockquote(lines []string, start int, out *strings.Builder) int {
	i := start
	var quoteLines []string
	for i < len(lines) {
		qt := strings.TrimSpace(lines[i])
		if !strings.HasPrefix(qt, ">") {
			break
		}
		rest := strings.TrimPrefix(qt, ">")
		rest = strings.TrimPrefix(rest, " ")
		quoteLines = append(quoteLines, rest)
		i++
	}
	out.WriteString("<blockquote>\n")
	r.renderBlocks(quoteLines, out, false)
	out.WriteString("</blockquote>\n")
	return i
}

func (r *markdownRenderer) renderTable(lines []string, start int, out *strings.Builder) int {
	headers := splitTableRow(lines[start])
	i := start + 2
	out.WriteString("<div class=\"table-wrap\"><table><thead><tr>")
	for _, cell := range headers {
		fmt.Fprintf(out, "<th>%s</th>", r.renderInline(cell))
	}
	out.WriteString("</tr></thead><tbody>\n")
	for i < len(lines) {
		rowTrim := strings.TrimSpace(lines[i])
		if rowTrim == "" || !strings.Contains(rowTrim, "|") {
			break
		}
		cells := splitTableRow(lines[i])
		out.WriteString("<tr>")
		for c := range headers {
			val := ""
			if c < len(cells) {
				val = cells[c]
			}
			fmt.Fprintf(out, "<td>%s</td>", r.renderInline(val))
		}
		out.WriteString("</tr>\n")
		i++
	}
	out.WriteString("</tbody></table></div>\n")
	return i
}

func (r *markdownRenderer) renderParagraph(lines []string, start int, out *strings.Builder, topLevel bool) int {
	i := start
	var paraLines []string
	for i < len(lines) {
		curTrim := strings.TrimSpace(lines[i])
		if curTrim == "" {
			break
		}
		if len(paraLines) > 0 && startsBlock(lines, i) {
			break
		}
		paraLines = append(paraLines, curTrim)
		i++
	}
	joined := strings.Join(paraLines, " ")
	if topLevel && r.summary == "" {
		r.summary = summarizeText(stripInlineMarkdown(joined), 220)
	}
	fmt.Fprintf(out, "<p>%s</p>\n", r.renderInline(joined))
	return i
}

type listItem struct {
	// indent is the leading space count of the list marker.
	indent int
	// ordered reports whether the marker is numbered (such as "1. ").
	ordered bool
	// text is the content after the marker on the first line.
	text string
}

func (r *markdownRenderer) renderList(lines []string, start, baseIndent int, ordered bool, out *strings.Builder) int {
	tag := "ul"
	if ordered {
		tag = "ol"
	}
	fmt.Fprintf(out, "<%s>\n", tag)
	i := start
	for i < len(lines) {
		item, ok := parseListItem(lines[i])
		if !ok || item.indent != baseIndent || item.ordered != ordered {
			break
		}
		i++
		var itemText []string
		itemText = append(itemText, strings.TrimSpace(item.text))
		var nestedHTML strings.Builder

		for i < len(lines) {
			cur := lines[i]
			if strings.TrimSpace(cur) == "" {
				// Look ahead: stay in this list only if the next non-blank line
				// belongs to this list or is indented under this item.
				next := i + 1
				for next < len(lines) && strings.TrimSpace(lines[next]) == "" {
					next++
				}
				if next < len(lines) {
					if nextItem, isList := parseListItem(lines[next]); isList && nextItem.indent == baseIndent && nextItem.ordered == ordered {
						i = next
						break
					}
					if countLeadingSpaces(lines[next]) > baseIndent {
						i = next
						continue
					}
				}
				break
			}
			if sub, isSub := parseListItem(cur); isSub {
				if sub.indent > baseIndent {
					i = r.renderList(lines, i, sub.indent, sub.ordered, &nestedHTML)
					continue
				}
				break
			}
			if countLeadingSpaces(cur) > baseIndent {
				itemText = append(itemText, strings.TrimSpace(cur))
				i++
				continue
			}
			break
		}

		fmt.Fprintf(out, "<li>%s", r.renderInline(strings.Join(itemText, " ")))
		if nestedHTML.Len() > 0 {
			out.WriteByte('\n')
			out.WriteString(nestedHTML.String())
		}
		out.WriteString("</li>\n")
	}
	fmt.Fprintf(out, "</%s>\n", tag)
	return i
}

func startsBlock(lines []string, idx int) bool {
	trimmed := strings.TrimSpace(lines[idx])
	if _, ok := parseFenceStart(trimmed); ok {
		return true
	}
	if _, _, ok := parseATXHeading(trimmed); ok {
		return true
	}
	if isHorizontalRule(trimmed) || strings.HasPrefix(trimmed, ">") {
		return true
	}
	if _, ok := parseListItem(lines[idx]); ok {
		return true
	}
	if idx+1 < len(lines) && isTableHeader(lines[idx], lines[idx+1]) {
		return true
	}
	return false
}

type fenceStart struct {
	// char is the fence delimiter character ('`' or '~').
	char byte
	// length is the number of delimiter characters in the opening fence.
	length int
	// lang is the optional language tag on the opening fence line.
	lang string
}

func parseFenceStart(trimmed string) (fenceStart, bool) {
	if strings.HasPrefix(trimmed, "```") {
		rest := strings.TrimLeft(trimmed, "`")
		fenceLen := len(trimmed) - len(rest)
		if fenceLen >= 3 && !strings.Contains(rest, "`") {
			lang := ""
			if fields := strings.Fields(rest); len(fields) > 0 {
				lang = fields[0]
			}
			return fenceStart{char: '`', length: fenceLen, lang: lang}, true
		}
	}
	if strings.HasPrefix(trimmed, "~~~") {
		rest := strings.TrimLeft(trimmed, "~")
		fenceLen := len(trimmed) - len(rest)
		if fenceLen >= 3 {
			lang := ""
			if fields := strings.Fields(rest); len(fields) > 0 {
				lang = fields[0]
			}
			return fenceStart{char: '~', length: fenceLen, lang: lang}, true
		}
	}
	return fenceStart{}, false
}

func isFenceEnd(trimmed string, fence fenceStart) bool {
	if len(trimmed) < fence.length {
		return false
	}
	for i := range len(trimmed) {
		if trimmed[i] != fence.char {
			return false
		}
	}
	return true
}

func parseATXHeading(trimmed string) (int, string, bool) {
	level := 0
	for level < len(trimmed) && level < 6 && trimmed[level] == '#' {
		level++
	}
	if level == 0 || level >= len(trimmed) || trimmed[level] != ' ' {
		return 0, "", false
	}
	text := strings.TrimSpace(trimmed[level+1:])
	text = strings.TrimRight(text, "#")
	text = strings.TrimSpace(text)
	if text == "" {
		return 0, "", false
	}
	return level, text, true
}

func isHorizontalRule(trimmed string) bool {
	if len(trimmed) < 3 {
		return false
	}
	var ch rune
	count := 0
	for _, r := range trimmed {
		if r == ' ' {
			continue
		}
		if r != '-' && r != '*' && r != '_' {
			return false
		}
		if ch == 0 {
			ch = r
		} else if r != ch {
			return false
		}
		count++
	}
	return count >= 3
}

func parseListItem(line string) (listItem, bool) {
	indent := countLeadingSpaces(line)
	rest := line[indent:]
	if len(rest) >= 2 && (rest[0] == '-' || rest[0] == '*') && rest[1] == ' ' {
		return listItem{indent: indent, ordered: false, text: rest[2:]}, true
	}
	j := 0
	for j < len(rest) && rest[j] >= '0' && rest[j] <= '9' {
		j++
	}
	if j > 0 && j+1 < len(rest) && rest[j] == '.' && rest[j+1] == ' ' {
		return listItem{indent: indent, ordered: true, text: rest[j+2:]}, true
	}
	return listItem{}, false
}

func countLeadingSpaces(s string) int {
	n := 0
	for n < len(s) && s[n] == ' ' {
		n++
	}
	return n
}

func isTableHeader(headerLine, sepLine string) bool {
	h := strings.TrimSpace(headerLine)
	s := strings.TrimSpace(sepLine)
	if !strings.Contains(h, "|") || !strings.Contains(s, "|") {
		return false
	}
	cells := splitTableRow(s)
	if len(cells) == 0 {
		return false
	}
	for _, cell := range cells {
		c := strings.TrimSpace(cell)
		c = strings.TrimPrefix(c, ":")
		c = strings.TrimSuffix(c, ":")
		if len(c) < 3 {
			return false
		}
		for i := range len(c) {
			if c[i] != '-' {
				return false
			}
		}
	}
	return true
}

func splitTableRow(line string) []string {
	s := strings.TrimSpace(line)
	s = strings.TrimPrefix(s, "|")
	if strings.HasSuffix(s, "|") && !hasOddTrailingBackslashes(s[:len(s)-1]) {
		s = s[:len(s)-1]
	}

	var out []string
	var cell strings.Builder
	for i := 0; i < len(s); i++ {
		if s[i] == '\\' && i+1 < len(s) {
			if s[i+1] == '|' {
				cell.WriteByte('|')
				i++
				continue
			}
			if s[i+1] == '\\' {
				cell.WriteString("\\\\")
				i++
				continue
			}
		}
		if s[i] == '|' {
			out = append(out, strings.TrimSpace(cell.String()))
			cell.Reset()
			continue
		}
		cell.WriteByte(s[i])
	}
	out = append(out, strings.TrimSpace(cell.String()))
	return out
}

func hasOddTrailingBackslashes(s string) bool {
	count := 0
	for i := len(s) - 1; i >= 0 && s[i] == '\\'; i-- {
		count++
	}
	return count%2 == 1
}

func (r *markdownRenderer) uniqueHeadingID(text string) string {
	base := slugifyHeading(text)
	if base == "" {
		base = "section"
	}
	count := r.usedIDs[base]
	r.usedIDs[base] = count + 1
	if count == 0 {
		return base
	}
	return fmt.Sprintf("%s-%d", base, count)
}

func slugifyHeading(text string) string {
	var b strings.Builder
	for _, ch := range strings.ToLower(text) {
		switch {
		case (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9'):
			b.WriteRune(ch)
		case ch == ' ' || ch == '-':
			b.WriteByte('-')
		}
	}
	return strings.Trim(b.String(), "-")
}

func (r *markdownRenderer) renderInline(s string) string {
	var out strings.Builder
	i := 0
	for i < len(s) {
		// Backslash escapes for common markdown punctuation.
		if s[i] == '\\' && i+1 < len(s) && isEscapable(s[i+1]) {
			out.WriteString(html.EscapeString(s[i+1 : i+2]))
			i += 2
			continue
		}

		// Inline code span.
		if s[i] == '`' {
			end := strings.IndexByte(s[i+1:], '`')
			if end >= 0 {
				code := s[i+1 : i+1+end]
				fmt.Fprintf(&out, "<code>%s</code>", html.EscapeString(code))
				i += end + 2
				continue
			}
		}

		// Markdown link: [label](href).
		if s[i] == '[' {
			if label, href, nextIdx, ok := parseInlineLink(s, i); ok {
				if isSafeHref(href) {
					resolved := href
					if r.resolveLink != nil {
						resolved = r.resolveLink(href)
					}
					if isSafeHref(resolved) {
						ext := ""
						if strings.HasPrefix(resolved, "http://") || strings.HasPrefix(resolved, "https://") {
							ext = ` rel="noopener noreferrer"`
						}
						fmt.Fprintf(&out, `<a href="%s"%s>%s</a>`, html.EscapeString(resolved), ext, r.renderInline(label))
					} else {
						out.WriteString(r.renderInline(label))
					}
				} else {
					out.WriteString(r.renderInline(label))
				}
				i = nextIdx
				continue
			}
		}

		// Bold (**...**).
		if i+1 < len(s) && s[i] == '*' && s[i+1] == '*' {
			if closeIdx := findClosingDelimiter(s, i+2, "**"); closeIdx > i+2 {
				fmt.Fprintf(&out, "<strong>%s</strong>", r.renderInline(s[i+2:closeIdx]))
				i = closeIdx + 2
				continue
			}
		}

		// Emphasis (*...*).
		if s[i] == '*' && (i+1 >= len(s) || s[i+1] != ' ') {
			if closeIdx := findClosingSingleStar(s, i+1); closeIdx > i+1 {
				fmt.Fprintf(&out, "<em>%s</em>", r.renderInline(s[i+1:closeIdx]))
				i = closeIdx + 1
				continue
			}
		}

		out.WriteString(html.EscapeString(s[i : i+1]))
		i++
	}
	return out.String()
}

func isEscapable(c byte) bool {
	switch c {
	case '\\', '`', '*', '_', '{', '}', '[', ']', '(', ')', '#', '+', '-', '.', '!', '|':
		return true
	default:
		return false
	}
}

func parseInlineLink(s string, start int) (string, string, int, bool) {
	depth := 0
	inCode := false
	closeBracket := -1
	for i := start; i < len(s); i++ {
		if s[i] == '`' {
			inCode = !inCode
			continue
		}
		if inCode {
			continue
		}
		if s[i] == '[' {
			depth++
		} else if s[i] == ']' {
			depth--
			if depth == 0 {
				closeBracket = i
				break
			}
		}
	}
	if closeBracket < 0 || closeBracket+1 >= len(s) || s[closeBracket+1] != '(' {
		return "", "", 0, false
	}
	closeParen := -1
	parenDepth := 0
	for i := closeBracket + 1; i < len(s); i++ {
		if s[i] == '(' {
			parenDepth++
		} else if s[i] == ')' {
			parenDepth--
			if parenDepth == 0 {
				closeParen = i
				break
			}
		}
	}
	if closeParen < 0 {
		return "", "", 0, false
	}
	return s[start+1 : closeBracket], strings.TrimSpace(s[closeBracket+2 : closeParen]), closeParen + 1, true
}

func findClosingDelimiter(s string, start int, delim string) int {
	inCode := false
	for i := start; i+len(delim) <= len(s); i++ {
		if s[i] == '`' {
			inCode = !inCode
			continue
		}
		if inCode {
			continue
		}
		if s[i:i+len(delim)] == delim {
			return i
		}
	}
	return -1
}

func findClosingSingleStar(s string, start int) int {
	inCode := false
	for i := start; i < len(s); i++ {
		if s[i] == '`' {
			inCode = !inCode
			continue
		}
		if inCode {
			continue
		}
		if s[i] == '*' {
			if i+1 < len(s) && s[i+1] == '*' {
				i++
				continue
			}
			if i > start && s[i-1] != ' ' {
				return i
			}
		}
	}
	return -1
}

func isSafeHref(href string) bool {
	trimmed := strings.TrimSpace(href)
	if trimmed == "" {
		return false
	}
	lower := strings.ToLower(trimmed)
	if strings.HasPrefix(lower, "http://") || strings.HasPrefix(lower, "https://") || strings.HasPrefix(lower, "#") {
		return true
	}
	// Reject any other explicit URL scheme (such as javascript:, data:, vbscript:).
	if colon := strings.IndexByte(lower, ':'); colon >= 0 {
		slash := strings.IndexByte(lower, '/')
		if slash < 0 || colon < slash {
			return false
		}
	}
	return true
}

func stripInlineMarkdown(s string) string {
	var out strings.Builder
	i := 0
	for i < len(s) {
		if s[i] == '\\' && i+1 < len(s) && isEscapable(s[i+1]) {
			out.WriteByte(s[i+1])
			i += 2
			continue
		}
		if s[i] == '`' {
			end := strings.IndexByte(s[i+1:], '`')
			if end >= 0 {
				out.WriteString(s[i+1 : i+1+end])
				i += end + 2
				continue
			}
		}
		if s[i] == '[' {
			if label, _, nextIdx, ok := parseInlineLink(s, i); ok {
				out.WriteString(stripInlineMarkdown(label))
				i = nextIdx
				continue
			}
		}
		if i+1 < len(s) && s[i] == '*' && s[i+1] == '*' {
			if closeIdx := findClosingDelimiter(s, i+2, "**"); closeIdx > i+2 {
				out.WriteString(stripInlineMarkdown(s[i+2 : closeIdx]))
				i = closeIdx + 2
				continue
			}
		}
		if s[i] == '*' && (i+1 >= len(s) || s[i+1] != ' ') {
			if closeIdx := findClosingSingleStar(s, i+1); closeIdx > i+1 {
				out.WriteString(stripInlineMarkdown(s[i+1 : closeIdx]))
				i = closeIdx + 1
				continue
			}
		}
		out.WriteByte(s[i])
		i++
	}
	return strings.TrimSpace(out.String())
}

func summarizeText(s string, maxRunes int) string {
	fields := strings.Fields(s)
	clean := strings.Join(fields, " ")
	runes := []rune(clean)
	if len(runes) <= maxRunes {
		return clean
	}
	cut := maxRunes
	for cut > maxRunes/2 && !unicode.IsSpace(runes[cut-1]) {
		cut--
	}
	trimmed := strings.TrimRightFunc(string(runes[:cut]), func(r rune) bool {
		return unicode.IsSpace(r) || r == ',' || r == ';' || r == ':'
	})
	return trimmed + "…"
}
