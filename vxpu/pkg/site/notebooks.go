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
	"cmp"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"html"
	"html/template"
	"io/fs"
	"math"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

const (
	notebooksSubDir         = "notebooks"
	notebookRecordingFormat = "vxpu-notebook-recording/v1"
	notebookRecordingSuffix = ".recording.json"
	playerHTMLFileName      = "player.html"
	playerCSSFileName       = "player.css"
	playerJSFileName        = "player.js"

	playerCSSLinkTag       = `<link rel="stylesheet" href="player.css">`
	playerJSScriptTag      = `<script src="player.js"></script>`
	playerRecordingTag     = `<script id="recording" type="application/json"></script>`
	playerHeaderStartTag   = `<header>`
	notebookNavOverrideCSS = `
body { padding: 0; }
.site-nav { margin: 0; background: #161b22; border-bottom-color: #30363d; }
.site-brand, .site-nav-links a:hover, .site-nav-links a.active { color: #e6edf3; }
.site-brand-sub, .site-nav-links a { color: #8b949e; }
.notebook-subbar { background: var(--input); border-bottom: 1px solid var(--border); padding: 8px 24px; font-size: 13px; color: var(--muted); }
.notebook-subbar-inner { max-width: 1280px; margin: 0 auto; display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
.notebook-subbar a { color: var(--accent); text-decoration: none; }
.notebook-subbar a:hover { text-decoration: underline; }
.notebook-breadcrumb, .notebook-links { display: inline-flex; align-items: center; gap: 8px; flex-wrap: wrap; }
`
)

//go:embed templates/notebooks_index.html
var notebooksIndexHTML string

//go:embed templates/notebook_nav.html
var notebookNavHTML string

var (
	notebooksIndexTemplate = template.Must(template.New("notebooks-index").Funcs(templateFuncs).Parse(notebooksIndexHTML))
	notebookNavTemplate    = template.Must(template.New("notebook-nav").Parse(notebookNavHTML))

	htmlH1RE  = regexp.MustCompile(`(?is)<h1\b[^>]*>(.*?)</h1>`)
	htmlPRE   = regexp.MustCompile(`(?is)<p\b[^>]*>(.*?)</p>`)
	htmlTagRE = regexp.MustCompile(`<[^>]+>`)
)

// knownNotebookRepoPaths maps example notebook filenames to their repository paths
// so rendered walkthrough pages can link to the source notebook on GitHub.
var knownNotebookRepoPaths = map[string]string{
	"quantize-on-vxpu.ipynb": "vxpu/examples/quantize/quantize-on-vxpu.ipynb",
	"finetune-on-vxpu.ipynb": "vxpu/examples/finetune/finetune-on-vxpu.ipynb",
	"rl-grpo-on-vxpu.ipynb":  "vxpu/examples/rl-grpo/rl-grpo-on-vxpu.ipynb",
	"gemma4-on-vxpu.ipynb":   "vxpu/examples/gemma4/gemma4-on-vxpu.ipynb",
}

type notebookRecordingFile struct {
	// Format is the recording schema version identifier emitted by record-notebook-run.
	Format string `json:"format"`
	// Notebook is the source notebook filename (for example, "quantize-on-vxpu.ipynb").
	Notebook string `json:"notebook"`
	// Recorded is the ISO-8601 UTC timestamp when execution began.
	Recorded string `json:"recorded"`
	// Duration is the wall-clock duration of the notebook run in seconds.
	Duration float64 `json:"duration"`
	// Errors is the count of kernel error events recorded during the run.
	Errors int `json:"errors"`
	// Aborted holds the exception summary if execution stopped early, or nil when complete.
	Aborted *string `json:"aborted"`
	// Cells holds the notebook cells rendered in document order.
	Cells []notebookRecordingCell `json:"cells"`
	// Events holds the raw timestamped kernel output events.
	Events []json.RawMessage `json:"events"`
}

type notebookRecordingCell struct {
	// Type is the cell kind ("markdown", "code", or "raw").
	Type string `json:"type"`
	// HTML is the pre-rendered HTML for markdown or syntax-highlighted code cells.
	HTML string `json:"html"`
}

type notebookEntry struct {
	// Slug is the URL-safe directory name derived from the notebook filename.
	Slug string
	// Notebook is the source .ipynb filename.
	Notebook string
	// Title is the display heading extracted from the first markdown H1 or filename.
	Title string
	// Summary is the plain-text lead paragraph extracted from the first markdown cell.
	Summary string
	// Recorded is the timestamp string recorded in the artifact.
	Recorded string
	// DurationText is the formatted wall-clock duration (for example, "1m24s").
	DurationText string
	// CodeCellCount is the number of code cells in the notebook.
	CodeCellCount int
	// EventCount is the number of recorded kernel events.
	EventCount int
	// Errors is the number of kernel error events captured in the recording.
	Errors int
	// Aborted holds the abort reason when the run terminated early.
	Aborted string
	// OutRel is the slash-separated HTML output path relative to the site root.
	OutRel string
	// JSONFileName is the filename of the raw recording JSON stored alongside index.html.
	JSONFileName string
	// SourceURL is the GitHub blob URL for the source notebook when known.
	SourceURL string
}

type notebookCardView struct {
	notebookEntry
	// Href is the relative link from the current page to the notebook player page.
	Href string
}

type notebooksIndexView struct {
	// CSS is the embedded base stylesheet inlined into the page.
	CSS template.CSS
	// Nav holds relative top-level navigation links for docs/notebooks/index.html.
	Nav siteNav
	// Notebooks lists recorded notebook walkthrough cards.
	Notebooks []notebookCardView
}

type notebookNavView struct {
	// Nav holds relative top-level navigation links for this notebook page's depth.
	Nav siteNav
	// Notebook is the source .ipynb filename shown in the breadcrumb bar.
	Notebook string
	// JSONHref is the relative path to the raw recording JSON artifact.
	JSONHref string
	// SourceURL is the GitHub blob URL for the source notebook when known.
	SourceURL string
}

type loadedRecording struct {
	// entry holds parsed display metadata and output paths for the notebook.
	entry notebookEntry
	// rawJSON holds the original recording file bytes copied alongside index.html.
	rawJSON []byte
	// scriptJSON holds the compacted, HTML-safe JSON embedded in <script id="recording">.
	scriptJSON string
}

func buildNotebooks(outDir, notebooksDir, playerAssetsDir, docsDir, repoURL string) ([]notebookEntry, error) {
	loaded, err := loadNotebookRecordings(notebooksDir, repoURL)
	if err != nil {
		return nil, err
	}

	var playerTemplateHTML string
	notebooksOutDir := filepath.Join(outDir, docsDirName, notebooksSubDir)
	if len(loaded) > 0 {
		assetsDir, err := resolvePlayerAssetsDir(playerAssetsDir, docsDir)
		if err != nil {
			return nil, err
		}
		if err := copySharedPlayerAssets(notebooksOutDir, assetsDir); err != nil {
			return nil, err
		}
		rawPlayerHTML, err := os.ReadFile(filepath.Join(assetsDir, playerHTMLFileName))
		if err != nil {
			return nil, fmt.Errorf("reading notebook player template %s: %w", filepath.Join(assetsDir, playerHTMLFileName), err)
		}
		playerTemplateHTML = string(rawPlayerHTML)
	}

	entries := make([]notebookEntry, 0, len(loaded))
	for _, rec := range loaded {
		entries = append(entries, rec.entry)
		pagePath := filepath.Join(outDir, filepath.FromSlash(rec.entry.OutRel))
		pageDir := filepath.Dir(pagePath)
		if err := os.MkdirAll(pageDir, 0o755); err != nil {
			return nil, fmt.Errorf("creating notebook directory %s: %w", pageDir, err)
		}
		if err := os.WriteFile(filepath.Join(pageDir, rec.entry.JSONFileName), rec.rawJSON, 0o644); err != nil {
			return nil, fmt.Errorf("writing recording JSON for %s: %w", rec.entry.Notebook, err)
		}

		depth := strings.Count(rec.entry.OutRel, "/")
		wrapped, err := wrapNotebookPlayerHTML(playerTemplateHTML, rec, siteNavForDepth(depth, repoURL))
		if err != nil {
			return nil, fmt.Errorf("rendering notebook page %s: %w", rec.entry.Notebook, err)
		}
		if err := os.WriteFile(pagePath, []byte(wrapped), 0o644); err != nil {
			return nil, fmt.Errorf("writing notebook page %s: %w", pagePath, err)
		}
	}

	if err := writeNotebooksIndex(outDir, entries, repoURL); err != nil {
		return nil, err
	}
	return entries, nil
}

// wrapNotebookPlayerHTML populates vxpu/dev/tasks/notebook-player/player.html
// with the recorded notebook metadata and inline JSON, rewrites asset references
// to the shared ../player.css and ../player.js files, and injects the shared
// site navigation bar and breadcrumb strip before <header>.
func wrapNotebookPlayerHTML(playerHTML string, rec loadedRecording, nav siteNav) (string, error) {
	for _, marker := range []string{playerCSSLinkTag, playerHeaderStartTag, playerRecordingTag, playerJSScriptTag} {
		if !strings.Contains(playerHTML, marker) {
			return "", fmt.Errorf("player.html missing expected marker %q", marker)
		}
	}

	var navBuf bytes.Buffer
	if err := notebookNavTemplate.Execute(&navBuf, notebookNavView{
		Nav:       nav,
		Notebook:  rec.entry.Notebook,
		JSONHref:  rec.entry.JSONFileName,
		SourceURL: rec.entry.SourceURL,
	}); err != nil {
		return "", fmt.Errorf("executing notebook nav template: %w", err)
	}

	abortedNote := ""
	if rec.entry.Aborted != "" {
		abortedNote = " · aborted: " + rec.entry.Aborted
	}

	page := strings.NewReplacer(
		"__TITLE__", html.EscapeString(rec.entry.Notebook),
		"__RECORDED__", html.EscapeString(rec.entry.Recorded),
		"__DURATION__", html.EscapeString(rec.entry.DurationText),
		"__ABORTED__", html.EscapeString(abortedNote),
	).Replace(playerHTML)

	styleTag := `<link rel="stylesheet" href="../` + playerCSSFileName + `">` + "\n<style>\n" +
		dashboardNavCSS + notebookNavOverrideCSS + "</style>"
	page = strings.Replace(page, playerCSSLinkTag, styleTag, 1)
	page = strings.Replace(page, playerHeaderStartTag, navBuf.String()+playerHeaderStartTag, 1)
	page = strings.Replace(page, playerRecordingTag,
		`<script id="recording" type="application/json">`+rec.scriptJSON+`</script>`, 1)
	page = strings.Replace(page, playerJSScriptTag, `<script src="../`+playerJSFileName+`"></script>`, 1)
	return page, nil
}

func loadNotebookRecordings(notebooksDir, repoURL string) ([]loadedRecording, error) {
	dir := strings.TrimSpace(notebooksDir)
	if dir == "" {
		return nil, nil
	}

	var paths []string
	err := filepath.WalkDir(dir, func(filePath string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			return nil
		}
		if strings.HasSuffix(strings.ToLower(d.Name()), notebookRecordingSuffix) {
			paths = append(paths, filePath)
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("scanning notebooks directory %s: %w", dir, err)
	}
	slices.Sort(paths)

	seenSlugs := make(map[string]string, len(paths))
	loaded := make([]loadedRecording, 0, len(paths))
	for _, p := range paths {
		rec, err := parseNotebookRecording(p, repoURL)
		if err != nil {
			return nil, err
		}
		if prev, exists := seenSlugs[rec.entry.Slug]; exists {
			return nil, fmt.Errorf("duplicate notebook slug %q from %s and %s", rec.entry.Slug, prev, p)
		}
		seenSlugs[rec.entry.Slug] = p
		loaded = append(loaded, rec)
	}
	slices.SortFunc(loaded, func(a, b loadedRecording) int {
		return cmp.Compare(a.entry.Slug, b.entry.Slug)
	})
	return loaded, nil
}

func parseNotebookRecording(filePath, repoURL string) (loadedRecording, error) {
	raw, err := os.ReadFile(filePath)
	if err != nil {
		return loadedRecording{}, fmt.Errorf("reading notebook recording %s: %w", filePath, err)
	}

	var doc notebookRecordingFile
	if err := json.Unmarshal(raw, &doc); err != nil {
		return loadedRecording{}, fmt.Errorf("parsing notebook recording %s: %w", filePath, err)
	}
	if doc.Format != notebookRecordingFormat {
		return loadedRecording{}, fmt.Errorf("notebook recording %s has unsupported format %q (want %q)", filePath, doc.Format, notebookRecordingFormat)
	}

	notebookName := strings.TrimSpace(doc.Notebook)
	if notebookName == "" {
		base := filepath.Base(filePath)
		if len(base) >= len(notebookRecordingSuffix) &&
			strings.EqualFold(base[len(base)-len(notebookRecordingSuffix):], notebookRecordingSuffix) {
			base = base[:len(base)-len(notebookRecordingSuffix)]
		}
		notebookName = base + ".ipynb"
	}
	slug := docSlug(notebookName)
	if slug == "" {
		return loadedRecording{}, fmt.Errorf("notebook recording %s produced an empty slug from %q", filePath, notebookName)
	}

	title, summary := extractNotebookTitleAndSummary(doc.Cells, notebookName)
	codeCells := 0
	for _, c := range doc.Cells {
		if c.Type == "code" {
			codeCells++
		}
	}

	aborted := ""
	if doc.Aborted != nil {
		aborted = strings.TrimSpace(*doc.Aborted)
	}

	sourceURL := ""
	if repoURL != "" {
		if repoPath, ok := knownNotebookRepoPaths[notebookName]; ok {
			sourceURL = repoURL + "/blob/main/" + repoPath
		}
	}

	scriptJSON, err := safeEmbeddedJSON(raw)
	if err != nil {
		return loadedRecording{}, fmt.Errorf("encoding embedded JSON for %s: %w", filePath, err)
	}

	entry := notebookEntry{
		Slug:          slug,
		Notebook:      notebookName,
		Title:         title,
		Summary:       summary,
		Recorded:      strings.TrimSpace(doc.Recorded),
		DurationText:  formatRecordingDuration(doc.Duration),
		CodeCellCount: codeCells,
		EventCount:    len(doc.Events),
		Errors:        doc.Errors,
		Aborted:       aborted,
		OutRel:        path.Join(docsDirName, notebooksSubDir, slug, indexFileName),
		JSONFileName:  slug + notebookRecordingSuffix,
		SourceURL:     sourceURL,
	}
	return loadedRecording{
		entry:      entry,
		rawJSON:    raw,
		scriptJSON: scriptJSON,
	}, nil
}

func copySharedPlayerAssets(notebooksOutDir, assetsDir string) error {
	if err := os.MkdirAll(notebooksOutDir, 0o755); err != nil {
		return fmt.Errorf("creating notebooks output directory %s: %w", notebooksOutDir, err)
	}
	for _, name := range []string{playerCSSFileName, playerJSFileName} {
		src := filepath.Join(assetsDir, name)
		data, err := os.ReadFile(src)
		if err != nil {
			return fmt.Errorf("reading shared notebook player asset %s: %w", src, err)
		}
		dst := filepath.Join(notebooksOutDir, name)
		if err := os.WriteFile(dst, data, 0o644); err != nil {
			return fmt.Errorf("writing shared notebook player asset %s: %w", dst, err)
		}
	}
	return nil
}

func resolvePlayerAssetsDir(explicitDir, docsDir string) (string, error) {
	if trimmed := strings.TrimSpace(explicitDir); trimmed != "" {
		return trimmed, nil
	}
	if trimmedDocs := strings.TrimSpace(docsDir); trimmedDocs != "" {
		candidate := filepath.Join(filepath.Dir(filepath.Clean(trimmedDocs)), "dev", "tasks", "notebook-player")
		_, err := os.Stat(filepath.Join(candidate, playerJSFileName))
		if err == nil {
			return candidate, nil
		}
		if !errors.Is(err, os.ErrNotExist) {
			return "", fmt.Errorf("checking notebook player assets in %s: %w", candidate, err)
		}
	}
	return "", errors.New("notebook player assets directory not found; set --player-assets-dir")
}

func writeNotebooksIndex(outDir string, notebooks []notebookEntry, repoURL string) error {
	indexOut := path.Join(docsDirName, notebooksSubDir, indexFileName)
	cards := notebookCardsForPage(indexOut, notebooks)
	depth := strings.Count(indexOut, "/")
	if err := renderToFile(filepath.Join(outDir, filepath.FromSlash(indexOut)), notebooksIndexTemplate, notebooksIndexView{
		CSS:       template.CSS(baseCSS),
		Nav:       siteNavForDepth(depth, repoURL),
		Notebooks: cards,
	}); err != nil {
		return fmt.Errorf("rendering notebooks index: %w", err)
	}
	return nil
}

func notebookCardsForPage(fromOutRel string, notebooks []notebookEntry) []notebookCardView {
	cards := make([]notebookCardView, 0, len(notebooks))
	for _, nb := range notebooks {
		cards = append(cards, notebookCardView{
			notebookEntry: nb,
			Href:          relativeHref(fromOutRel, nb.OutRel),
		})
	}
	return cards
}

func extractNotebookTitleAndSummary(cells []notebookRecordingCell, fallbackNotebook string) (string, string) {
	var title, summary string
	for _, cell := range cells {
		if cell.Type != "markdown" || strings.TrimSpace(cell.HTML) == "" {
			continue
		}
		if title == "" {
			if m := htmlH1RE.FindStringSubmatch(cell.HTML); len(m) == 2 {
				title = stripHTMLText(m[1])
			}
		}
		if summary == "" {
			if m := htmlPRE.FindStringSubmatch(cell.HTML); len(m) == 2 {
				summary = stripHTMLText(m[1])
			}
		}
		if title != "" && summary != "" {
			break
		}
	}
	if title == "" {
		title = fallbackDocTitle(fallbackNotebook)
	}
	return title, summary
}

func stripHTMLText(fragment string) string {
	plain := htmlTagRE.ReplaceAllString(fragment, " ")
	plain = html.UnescapeString(plain)
	return strings.Join(strings.Fields(plain), " ")
}

func formatRecordingDuration(seconds float64) string {
	if seconds < 0 || math.IsNaN(seconds) || math.IsInf(seconds, 0) {
		seconds = 0
	}
	totalSecs := int(seconds)
	return fmt.Sprintf("%dm%02ds", totalSecs/60, totalSecs%60)
}

// safeEmbeddedJSON compacts valid JSON and escapes characters that could close
// or alter an inline HTML <script type="application/json"> element.
func safeEmbeddedJSON(raw []byte) (string, error) {
	var compacted bytes.Buffer
	if err := json.Compact(&compacted, raw); err != nil {
		return "", err
	}
	replacer := strings.NewReplacer(
		"<", `\u003c`,
		">", `\u003e`,
		"&", `\u0026`,
		"\u2028", `\u2028`,
		"\u2029", `\u2029`,
	)
	return replacer.Replace(compacted.String()), nil
}
