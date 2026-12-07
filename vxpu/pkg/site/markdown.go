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
	"bytes"
	"fmt"
	"html/template"
	"net/url"
	"strings"
	"unicode"

	"github.com/yuin/goldmark"
	"github.com/yuin/goldmark/ast"
	"github.com/yuin/goldmark/extension"
	extast "github.com/yuin/goldmark/extension/ast"
	"github.com/yuin/goldmark/renderer"
	"github.com/yuin/goldmark/renderer/html"
	"github.com/yuin/goldmark/text"
	"github.com/yuin/goldmark/util"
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

var docMarkdown = goldmark.New(
	goldmark.WithExtensions(extension.GFM),
	goldmark.WithRendererOptions(
		renderer.WithNodeRenderers(util.Prioritized(tableWrapRenderer{}, 400)),
	),
)

func renderMarkdown(src string, resolveLink func(rawHref string) string) (markdownDoc, error) {
	source := []byte(src)
	root := docMarkdown.Parser().Parse(text.NewReader(source))

	t := &docTransformer{
		source:      source,
		resolveLink: resolveLink,
		usedIDs:     make(map[string]int),
	}
	t.walk(root, true)

	var out bytes.Buffer
	if err := docMarkdown.Renderer().Render(&out, source, root); err != nil {
		return markdownDoc{}, err
	}
	return markdownDoc{
		Title:    t.title,
		Summary:  t.summary,
		Headings: t.headings,
		BodyHTML: template.HTML(out.String()),
	}, nil
}

type tableWrapRenderer struct{}

func (tableWrapRenderer) RegisterFuncs(reg renderer.NodeRendererFuncRegisterer) {
	reg.Register(extast.KindTable, renderWrappedTable)
}

func renderWrappedTable(w util.BufWriter, _ []byte, n ast.Node, entering bool) (ast.WalkStatus, error) {
	if entering {
		if _, err := w.WriteString(`<div class="table-wrap"><table`); err != nil {
			return ast.WalkStop, err
		}
		if n.Attributes() != nil {
			html.RenderAttributes(w, n, extension.TableAttributeFilter)
		}
		if _, err := w.WriteString(">\n"); err != nil {
			return ast.WalkStop, err
		}
		return ast.WalkContinue, nil
	}
	if _, err := w.WriteString("</table></div>\n"); err != nil {
		return ast.WalkStop, err
	}
	return ast.WalkContinue, nil
}

type docTransformer struct {
	// source is the raw markdown input referenced by AST text segments.
	source []byte
	// resolveLink rewrites relative documentation links to site or repository URLs.
	resolveLink func(rawHref string) string
	// usedIDs tracks emitted heading IDs to keep anchor IDs unique within one document.
	usedIDs map[string]int
	// title stores the first top-level level-1 heading text.
	title string
	// summary stores the first top-level paragraph text.
	summary string
	// headings records top-level H2 and H3 headings for table-of-contents navigation.
	headings []docHeading
}

func (t *docTransformer) walk(parent ast.Node, topLevel bool) {
	for child := parent.FirstChild(); child != nil; {
		next := child.NextSibling()
		switch n := child.(type) {
		case *ast.Heading:
			t.handleHeading(parent, n, topLevel)
		case *ast.Paragraph:
			if topLevel && t.summary == "" {
				t.summary = summarizeText(plainText(n, t.source), 220)
			}
			t.walk(n, false)
		case *ast.Link:
			t.walk(n, false)
			t.handleLink(parent, n)
		case *ast.AutoLink:
			t.handleAutoLink(parent, n)
		case *ast.Image:
			t.walk(n, false)
			t.handleImage(parent, n)
		default:
			t.walk(child, false)
		}
		child = next
	}
}

func (t *docTransformer) handleHeading(parent ast.Node, n *ast.Heading, topLevel bool) {
	plain := plainText(n, t.source)
	if topLevel && n.Level == 1 && t.title == "" {
		t.title = plain
		parent.RemoveChild(parent, n)
		return
	}
	id := t.uniqueHeadingID(plain)
	n.SetAttributeString("id", []byte(id))
	if topLevel && (n.Level == 2 || n.Level == 3) {
		t.headings = append(t.headings, docHeading{
			Level: n.Level,
			ID:    id,
			Text:  plain,
		})
	}
	t.walk(n, false)
}

func (t *docTransformer) handleLink(parent ast.Node, n *ast.Link) {
	resolved, ok := t.resolveSafeHref(string(n.Destination))
	if !ok {
		unwrapNode(parent, n)
		return
	}
	n.Destination = []byte(resolved)
	if isExternalHTTP(resolved) {
		n.SetAttributeString("rel", []byte("noopener noreferrer"))
	}
}

func (t *docTransformer) handleAutoLink(parent ast.Node, n *ast.AutoLink) {
	label := n.Label(t.source)
	if n.AutoLinkType == ast.AutoLinkEmail {
		parent.ReplaceChild(parent, n, newRawString(label))
		return
	}
	rawHref := string(n.URL(t.source))
	resolved, ok := t.resolveSafeHref(rawHref)
	if !ok {
		parent.ReplaceChild(parent, n, newRawString(label))
		return
	}
	if resolved != rawHref {
		link := ast.NewLink()
		link.Destination = []byte(resolved)
		link.AppendChild(link, newRawString(label))
		if isExternalHTTP(resolved) {
			link.SetAttributeString("rel", []byte("noopener noreferrer"))
		}
		parent.ReplaceChild(parent, n, link)
		return
	}
	if isExternalHTTP(resolved) {
		n.SetAttributeString("rel", []byte("noopener noreferrer"))
	}
}

func (t *docTransformer) handleImage(parent ast.Node, n *ast.Image) {
	resolved, ok := t.resolveSafeHref(string(n.Destination))
	if !ok {
		unwrapNode(parent, n)
		return
	}
	n.Destination = []byte(resolved)
}

func (t *docTransformer) resolveSafeHref(rawHref string) (string, bool) {
	if !isSafeHref(rawHref) {
		return "", false
	}
	resolved := strings.TrimSpace(rawHref)
	if t.resolveLink != nil {
		resolved = t.resolveLink(resolved)
	}
	if !isSafeHref(resolved) {
		return "", false
	}
	return resolved, true
}

func (t *docTransformer) uniqueHeadingID(text string) string {
	base := slugifyHeading(text)
	if base == "" {
		base = "section"
	}
	count := t.usedIDs[base]
	t.usedIDs[base] = count + 1
	if count == 0 {
		return base
	}
	return fmt.Sprintf("%s-%d", base, count)
}

func unwrapNode(parent, target ast.Node) {
	for c := target.FirstChild(); c != nil; {
		next := c.NextSibling()
		parent.InsertBefore(parent, target, c)
		c = next
	}
	parent.RemoveChild(parent, target)
}

func newRawString(val []byte) *ast.String {
	s := ast.NewString(val)
	s.SetRaw(true)
	return s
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

func isSafeHref(href string) bool {
	trimmed := strings.TrimSpace(href)
	if trimmed == "" {
		return false
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return false
	}
	switch strings.ToLower(u.Scheme) {
	case "", "http", "https":
		return true
	default:
		return false
	}
}

func isExternalHTTP(href string) bool {
	lower := strings.ToLower(href)
	return strings.HasPrefix(lower, "http://") || strings.HasPrefix(lower, "https://")
}

func plainText(node ast.Node, source []byte) string {
	var b strings.Builder
	writePlainText(&b, node, source)
	return strings.TrimSpace(b.String())
}

func writePlainText(b *strings.Builder, node ast.Node, source []byte) {
	for c := node.FirstChild(); c != nil; c = c.NextSibling() {
		switch v := c.(type) {
		case *ast.CodeSpan:
			for sub := v.FirstChild(); sub != nil; sub = sub.NextSibling() {
				if t, ok := sub.(*ast.Text); ok {
					b.Write(t.Segment.Value(source))
				}
			}
		case *ast.Text:
			val := v.Segment.Value(source)
			if !v.IsRaw() {
				val = util.UnescapePunctuations(util.ResolveEntityNames(val))
			}
			b.Write(val)
			if v.SoftLineBreak() || v.HardLineBreak() {
				b.WriteByte(' ')
			}
		case *ast.String:
			val := v.Value
			if !v.IsRaw() {
				val = util.UnescapePunctuations(util.ResolveEntityNames(val))
			}
			b.Write(val)
		case *ast.AutoLink:
			b.Write(v.Label(source))
		case *ast.RawHTML:
			// Omit raw HTML from plain text summaries and heading anchors.
		default:
			writePlainText(b, c, source)
		}
	}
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
