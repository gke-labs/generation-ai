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

// Package site builds the static GitHub Pages website for generation-ai and
// vXPU. It renders the project landing page, concept and architecture markdown
// documentation under /docs/, and the merged read-only benchmark management UI
// under /dashboard/ using subpath-safe relative links.
package site

import (
	"bytes"
	"cmp"
	_ "embed"
	"errors"
	"fmt"
	"html/template"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/router"
)

const (
	// DefaultRepoURL is the default GitHub repository link used in site navigation.
	DefaultRepoURL = "https://github.com/gke-labs/generation-ai"
	// DefaultDocsRepoBasePath is the repository-relative path of vxpu/docs.
	DefaultDocsRepoBasePath = "vxpu/docs"

	indexFileName = "index.html"
	docsDirName   = "docs"
	dashDirName   = "dashboard"
)

//go:embed templates/base.css
var baseCSS string

//go:embed templates/home.html
var homeHTML string

//go:embed templates/docs_index.html
var docsIndexHTML string

//go:embed templates/doc_page.html
var docPageHTML string

//go:embed templates/dashboard_offline.html
var dashboardOfflineHTML string

//go:embed templates/dashboard_nav.css
var dashboardNavCSS string

//go:embed templates/dashboard_nav.html
var dashboardNavHTML string

var templateFuncs = template.FuncMap{
	"shortHash": func(h string) string {
		if len(h) > 12 {
			return h[:12]
		}
		return h
	},
	"formatFloat": func(v float64, decimals int) string {
		return fmt.Sprintf(fmt.Sprintf("%%.%df", decimals), v)
	},
}

var (
	homeTemplate             = template.Must(template.New("home").Funcs(templateFuncs).Parse(homeHTML))
	docsIndexTemplate        = template.Must(template.New("docs-index").Funcs(templateFuncs).Parse(docsIndexHTML))
	docPageTemplate          = template.Must(template.New("doc-page").Funcs(templateFuncs).Parse(docPageHTML))
	dashboardOfflineTemplate = template.Must(template.New("dashboard-offline").Funcs(templateFuncs).Parse(dashboardOfflineHTML))
	dashboardNavTemplate     = template.Must(template.New("dashboard-nav").Parse(dashboardNavHTML))
)

// BuildOptions configures static project site generation.
type BuildOptions struct {
	// OutDir is the destination directory where the generated static site is written.
	OutDir string
	// DocsDir is the directory containing markdown documentation (concepts/*.md and *.md).
	DocsDir string
	// NotebooksDir is an optional directory containing recorded *.recording.json notebook files.
	NotebooksDir string
	// PlayerAssetsDir is the directory containing shared player.css and player.js assets for notebooks.
	PlayerAssetsDir string
	// SnapshotDirs lists zero or more exported management UI snapshot directories
	// to merge and mount under dashboard/. When empty, an offline fallback page is written.
	SnapshotDirs []string
	// RepoURL is the external GitHub repository URL shown in navigation links.
	RepoURL string
	// DocsRepoBasePath is the path of DocsDir relative to the repository root
	// used when linking to source files on GitHub (defaults to "vxpu/docs").
	DocsRepoBasePath string
}

type docEntry struct {
	// SrcRel is the slash-separated path relative to DocsDir (such as "concepts/unification.md").
	SrcRel string
	// OutRel is the slash-separated HTML path relative to the site root.
	OutRel string
	// Category identifies whether this document belongs to Concepts or Architecture.
	Category string
	// BadgeClass is the CSS badge class for Category.
	BadgeClass string
	// Title is the document title parsed from its leading H1 heading or filename.
	Title string
	// Summary is the plain-text lead paragraph summary for index cards.
	Summary string
	// SourcePath is the repository-relative path displayed to readers.
	SourcePath string
	// SourceURL is the GitHub blob URL for the source markdown file.
	SourceURL string
	// Headings lists H2 and H3 headings for table-of-contents navigation.
	Headings []docHeading
	// BodyHTML is the rendered HTML prose body.
	BodyHTML template.HTML
}

type docCardView struct {
	// Title is the rendered card heading.
	Title string
	// Summary is the short card description.
	Summary string
	// Category is the badge text shown above Title.
	Category string
	// BadgeClass is the CSS badge class for Category.
	BadgeClass string
	// SourcePath is the repository-relative markdown path.
	SourcePath string
	// Href is the relative link from the current page to the rendered document.
	Href string
}

type benchmarkHeadline struct {
	// Model is the Hugging Face repository ID or fixture label.
	Model string
	// ModelHref is the relative link from site root to the model detail page under dashboard/.
	ModelHref string
	// Hardware is the catalog machine name or machine kind where the benchmark ran.
	Hardware string
	// BestTokPerSec is the highest measured single-stream decode throughput in tokens per second.
	BestTokPerSec float64
	// BestMsPerToken is the decode latency corresponding to BestTokPerSec.
	BestMsPerToken float64
	// BestMode names the benchmark mode that achieved BestTokPerSec.
	BestMode string
	// BestSpeedup is the speedup over plain PyTorch for the best mode, when measured.
	BestSpeedup float64
	// PercentOfFloor is the achieved percentage of the HBM bandwidth ceiling, when measured.
	PercentOfFloor float64
	// SpeculationDepth is the draft depth when speculative decoding produced BestTokPerSec.
	SpeculationDepth int32
	// HasTokensMatch reports whether greedy token equivalence was recorded for this benchmark.
	HasTokensMatch bool
	// TokensMatch reports whether every benchmark mode matched baseline greedy tokens.
	TokensMatch bool
}

type benchmarkOverview struct {
	// HasData reports whether benchmark snapshots populated live dashboard data.
	HasData bool
	// ModelCount is the total number of models tracked in the merged dashboard snapshot.
	ModelCount int
	// ExecutorCount is the total number of active executor instances tracked in the snapshot.
	ExecutorCount int
	// Commit is the git commit SHA recorded in snapshot metadata.
	Commit string
	// CapturedAt is the RFC 3339 capture timestamp recorded in snapshot metadata.
	CapturedAt string
	// Hardware summarizes the hardware recorded in snapshot metadata.
	Hardware string
	// Models holds per-model headline benchmark entries shown on the landing page.
	Models []benchmarkHeadline
}

type siteNav struct {
	// HomeHref is the relative link to the project landing page.
	HomeHref string
	// BenchmarksHref is the relative link to the benchmarks dashboard index.
	BenchmarksHref string
	// DocsHref is the relative link to the documentation index.
	DocsHref string
	// NotebooksHref is the relative link to the recorded notebook walkthroughs index.
	NotebooksHref string
	// RepoURL is the external repository URL shown in the navigation bar.
	RepoURL string
}

type homePageView struct {
	// CSS is the embedded base stylesheet inlined into the page.
	CSS template.CSS
	// Nav holds relative top-level navigation links for the site root.
	Nav siteNav
	// Summary holds dynamically extracted headline benchmark metrics or offline fallback state.
	Summary benchmarkOverview
	// Notebooks lists recorded interactive notebook walkthrough cards linked from the landing page.
	Notebooks []notebookCardView
	// QuantizeNotebookHref links to the recorded quantization notebook walkthrough when available.
	QuantizeNotebookHref string
	// FeaturedDocs lists rendered concept and architecture docs linked from the landing page.
	FeaturedDocs []docCardView
	// RepresentationDocHref links to the graph representation doc when rendered.
	RepresentationDocHref string
	// DesignDocHref links to the design doc when rendered.
	DesignDocHref string
	// UnificationDocHref links to the VM unification concept doc when rendered.
	UnificationDocHref string
	// HypervisorDocHref links to the GPU hypervisor concept doc when rendered.
	HypervisorDocHref string
}

type docsIndexView struct {
	// CSS is the embedded base stylesheet inlined into the page.
	CSS template.CSS
	// Nav holds relative top-level navigation links for docs/index.html.
	Nav siteNav
	// Notebooks lists recorded interactive notebook walkthrough cards.
	Notebooks []notebookCardView
	// Concepts lists rendered docs from concepts/*.md.
	Concepts []docCardView
	// Architecture lists rendered top-level architecture markdown docs.
	Architecture []docCardView
}

type docPageView struct {
	// CSS is the embedded base stylesheet inlined into the page.
	CSS template.CSS
	// Nav holds relative top-level navigation links for this doc page's depth.
	Nav siteNav
	// Title is the document's H1 title.
	Title string
	// Category is the badge text ("Concept" or "Architecture").
	Category string
	// BadgeClass is the CSS badge class for Category.
	BadgeClass string
	// SourcePath is the repository-relative markdown path.
	SourcePath string
	// SourceURL is the GitHub blob URL for the source markdown file.
	SourceURL string
	// Headings lists H2 and H3 headings for table-of-contents navigation.
	Headings []docHeading
	// BodyHTML is the rendered HTML body of the markdown document.
	BodyHTML template.HTML
}

type offlineDashboardView struct {
	// CSS is the embedded base stylesheet inlined into the page.
	CSS template.CSS
	// Nav holds relative top-level navigation links for dashboard/index.html.
	Nav siteNav
}

// Build generates the complete static GitHub Pages website into opts.OutDir.
func Build(opts BuildOptions) error {
	if strings.TrimSpace(opts.OutDir) == "" {
		return errors.New("output directory must not be empty")
	}
	repoURL := strings.TrimRight(cmp.Or(strings.TrimSpace(opts.RepoURL), DefaultRepoURL), "/")
	docsRepoBase := strings.Trim(cmp.Or(strings.TrimSpace(opts.DocsRepoBasePath), DefaultDocsRepoBasePath), "/")

	if err := os.MkdirAll(opts.OutDir, 0o755); err != nil {
		return fmt.Errorf("creating site output directory %s: %w", opts.OutDir, err)
	}
	if err := os.RemoveAll(filepath.Join(opts.OutDir, docsDirName)); err != nil {
		return fmt.Errorf("clearing stale docs directory: %w", err)
	}
	if err := os.RemoveAll(filepath.Join(opts.OutDir, dashDirName)); err != nil {
		return fmt.Errorf("clearing stale dashboard directory: %w", err)
	}

	notebooks, err := buildNotebooks(opts.OutDir, opts.NotebooksDir, opts.PlayerAssetsDir, opts.DocsDir, repoURL)
	if err != nil {
		return err
	}

	docs, docOutBySrc, err := buildDocs(opts.OutDir, opts.DocsDir, repoURL, docsRepoBase, notebooks)
	if err != nil {
		return err
	}

	summary, err := buildDashboard(opts.OutDir, opts.SnapshotDirs, repoURL)
	if err != nil {
		return err
	}

	if err := writeHomePage(opts.OutDir, docs, docOutBySrc, notebooks, summary, repoURL); err != nil {
		return err
	}

	if err := os.WriteFile(filepath.Join(opts.OutDir, ".nojekyll"), nil, 0o644); err != nil {
		return fmt.Errorf("writing .nojekyll: %w", err)
	}
	return nil
}

type discoveredDoc struct {
	// srcRel is the slash-separated path relative to DocsDir.
	srcRel string
	// diskPath is the full filesystem path to the markdown file.
	diskPath string
	// outRel is the slash-separated output path relative to OutDir.
	outRel string
	// category is the section label ("Concept" or "Architecture").
	category string
	// badgeClass is the CSS badge class for category.
	badgeClass string
}

func buildDocs(outDir, docsDir, repoURL, docsRepoBase string, notebooks []notebookEntry) ([]docEntry, map[string]string, error) {
	discovered, err := discoverDocs(docsDir)
	if err != nil {
		return nil, nil, err
	}

	docOutBySrc := make(map[string]string, len(discovered))
	for _, d := range discovered {
		docOutBySrc[d.srcRel] = d.outRel
	}

	docs, err := renderDocEntries(outDir, discovered, docOutBySrc, repoURL, docsRepoBase)
	if err != nil {
		return nil, nil, err
	}
	if err := writeDocsIndex(outDir, docs, notebooks, repoURL); err != nil {
		return nil, nil, err
	}
	return docs, docOutBySrc, nil
}

func discoverDocs(docsDir string) ([]discoveredDoc, error) {
	if strings.TrimSpace(docsDir) == "" {
		return nil, nil
	}
	concepts, err := readMarkdownDir(filepath.Join(docsDir, "concepts"), "concepts", "Concept", "badge-purple")
	if err != nil {
		return nil, err
	}
	arch, err := readMarkdownDir(docsDir, "", "Architecture", "badge-blue")
	if err != nil {
		return nil, err
	}
	discovered := append(concepts, arch...)
	slices.SortFunc(discovered, func(a, b discoveredDoc) int {
		if a.category != b.category {
			if a.category == "Concept" {
				return -1
			}
			return 1
		}
		return cmp.Compare(a.srcRel, b.srcRel)
	})

	notebooksPrefix := path.Join(docsDirName, notebooksSubDir) + "/"
	seenOut := make(map[string]string, len(discovered))
	for _, d := range discovered {
		if strings.HasPrefix(d.outRel, notebooksPrefix) {
			return nil, fmt.Errorf("markdown doc %s conflicts with reserved %s directory", d.srcRel, notebooksPrefix)
		}
		if prev, exists := seenOut[d.outRel]; exists {
			return nil, fmt.Errorf("markdown docs %s and %s collide on output path %s", prev, d.srcRel, d.outRel)
		}
		seenOut[d.outRel] = d.srcRel
	}
	return discovered, nil
}

func readMarkdownDir(dir, subDir, category, badgeClass string) ([]discoveredDoc, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, fmt.Errorf("reading docs directory %s: %w", dir, err)
	}
	var docs []discoveredDoc
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(strings.ToLower(e.Name()), ".md") {
			continue
		}
		slug := docSlug(e.Name())
		srcRel := e.Name()
		outRel := path.Join(docsDirName, slug, indexFileName)
		if subDir != "" {
			srcRel = path.Join(subDir, e.Name())
			outRel = path.Join(docsDirName, subDir, slug, indexFileName)
		}
		docs = append(docs, discoveredDoc{
			srcRel:     srcRel,
			diskPath:   filepath.Join(dir, e.Name()),
			outRel:     outRel,
			category:   category,
			badgeClass: badgeClass,
		})
	}
	return docs, nil
}

func renderDocEntries(
	outDir string,
	discovered []discoveredDoc,
	docOutBySrc map[string]string,
	repoURL string,
	docsRepoBase string,
) ([]docEntry, error) {
	docs := make([]docEntry, 0, len(discovered))
	for _, d := range discovered {
		raw, err := os.ReadFile(d.diskPath)
		if err != nil {
			return nil, fmt.Errorf("reading doc %s: %w", d.diskPath, err)
		}
		rendered, err := renderMarkdown(string(raw), func(rawHref string) string {
			return resolveDocLink(d.srcRel, d.outRel, rawHref, docOutBySrc, repoURL, docsRepoBase)
		})
		if err != nil {
			return nil, fmt.Errorf("rendering markdown %s: %w", d.srcRel, err)
		}
		title := rendered.Title
		if title == "" {
			title = fallbackDocTitle(d.srcRel)
		}
		sourcePath := path.Join(docsRepoBase, d.srcRel)
		sourceURL := ""
		if repoURL != "" {
			sourceURL = repoURL + "/blob/main/" + sourcePath
		}
		entry := docEntry{
			SrcRel:     d.srcRel,
			OutRel:     d.outRel,
			Category:   d.category,
			BadgeClass: d.badgeClass,
			Title:      title,
			Summary:    rendered.Summary,
			SourcePath: sourcePath,
			SourceURL:  sourceURL,
			Headings:   rendered.Headings,
			BodyHTML:   rendered.BodyHTML,
		}
		docs = append(docs, entry)

		depth := strings.Count(d.outRel, "/")
		if err := renderToFile(filepath.Join(outDir, filepath.FromSlash(d.outRel)), docPageTemplate, docPageView{
			CSS:        template.CSS(baseCSS),
			Nav:        siteNavForDepth(depth, repoURL),
			Title:      entry.Title,
			Category:   entry.Category,
			BadgeClass: entry.BadgeClass,
			SourcePath: entry.SourcePath,
			SourceURL:  entry.SourceURL,
			Headings:   entry.Headings,
			BodyHTML:   entry.BodyHTML,
		}); err != nil {
			return nil, fmt.Errorf("rendering doc %s: %w", d.srcRel, err)
		}
	}
	return docs, nil
}

func writeDocsIndex(outDir string, docs []docEntry, notebooks []notebookEntry, repoURL string) error {
	var concepts, arch []docCardView
	docsIndexOut := path.Join(docsDirName, indexFileName)
	for _, d := range docs {
		card := docCardView{
			Title:      d.Title,
			Summary:    d.Summary,
			Category:   d.Category,
			BadgeClass: d.BadgeClass,
			SourcePath: d.SourcePath,
			Href:       relativeHref(docsIndexOut, d.OutRel),
		}
		if d.Category == "Concept" {
			concepts = append(concepts, card)
		} else {
			arch = append(arch, card)
		}
	}
	if err := renderToFile(filepath.Join(outDir, docsDirName, indexFileName), docsIndexTemplate, docsIndexView{
		CSS:          template.CSS(baseCSS),
		Nav:          siteNavForDepth(1, repoURL),
		Notebooks:    notebookCardsForPage(docsIndexOut, notebooks),
		Concepts:     concepts,
		Architecture: arch,
	}); err != nil {
		return fmt.Errorf("rendering docs index: %w", err)
	}
	return nil
}

func buildDashboard(outDir string, snapshotDirs []string, repoURL string) (benchmarkOverview, error) {
	dashOut := filepath.Join(outDir, dashDirName)
	if len(snapshotDirs) == 0 {
		if err := renderToFile(filepath.Join(dashOut, indexFileName), dashboardOfflineTemplate, offlineDashboardView{
			CSS: template.CSS(baseCSS),
			Nav: siteNavForDepth(1, repoURL),
		}); err != nil {
			return benchmarkOverview{}, fmt.Errorf("rendering offline dashboard page: %w", err)
		}
		return benchmarkOverview{}, nil
	}

	snaps := make([]*router.StaticSiteSnapshot, 0, len(snapshotDirs))
	for _, dir := range snapshotDirs {
		snap, err := router.ReadStaticSite(dir)
		if err != nil {
			return benchmarkOverview{}, fmt.Errorf("reading snapshot %s: %w", dir, err)
		}
		snaps = append(snaps, snap)
	}
	merged, err := router.MergeStaticSites(snaps...)
	if err != nil {
		return benchmarkOverview{}, fmt.Errorf("merging snapshots: %w", err)
	}
	if err := router.WriteStaticSite(dashOut, merged); err != nil {
		return benchmarkOverview{}, fmt.Errorf("writing merged dashboard: %w", err)
	}
	if err := wrapDashboardHTML(dashOut, repoURL); err != nil {
		return benchmarkOverview{}, fmt.Errorf("wrapping dashboard pages with site navigation: %w", err)
	}
	return extractBenchmarkOverview(merged), nil
}

func wrapDashboardHTML(dashDir, repoURL string) error {
	return filepath.WalkDir(dashDir, func(filePath string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() || !strings.HasSuffix(strings.ToLower(d.Name()), ".html") {
			return nil
		}
		rel, err := filepath.Rel(dashDir, filePath)
		if err != nil {
			return fmt.Errorf("computing relative path for %s: %w", filePath, err)
		}
		// Pages under dashboard/ start one directory below the site root.
		depth := 1 + strings.Count(filepath.ToSlash(rel), "/")
		raw, err := os.ReadFile(filePath)
		if err != nil {
			return fmt.Errorf("reading dashboard page %s: %w", rel, err)
		}
		wrapped, err := injectDashboardNav(string(raw), siteNavForDepth(depth, repoURL))
		if err != nil {
			return fmt.Errorf("injecting site navigation into %s: %w", rel, err)
		}
		if err := os.WriteFile(filePath, []byte(wrapped), 0o644); err != nil {
			return fmt.Errorf("writing wrapped dashboard page %s: %w", rel, err)
		}
		return nil
	})
}

func injectDashboardNav(pageHTML string, nav siteNav) (string, error) {
	headEnd := indexASCIIFold(pageHTML, "</head>", 0)
	if headEnd < 0 {
		return "", errors.New("missing </head> tag")
	}
	bodyInsert := findBodyInsertIndex(pageHTML, headEnd)
	if bodyInsert < 0 {
		return "", errors.New("missing <body> tag")
	}

	var navBuf bytes.Buffer
	if err := dashboardNavTemplate.Execute(&navBuf, nav); err != nil {
		return "", fmt.Errorf("executing dashboard nav template: %w", err)
	}

	var out strings.Builder
	out.Grow(len(pageHTML) + len(dashboardNavCSS) + navBuf.Len() + 32)
	out.WriteString(pageHTML[:headEnd])
	out.WriteString("\n<style>\n")
	out.WriteString(dashboardNavCSS)
	out.WriteString("</style>\n")
	out.WriteString(pageHTML[headEnd:bodyInsert])
	out.WriteString("\n")
	out.Write(navBuf.Bytes())
	out.WriteString(pageHTML[bodyInsert:])
	return out.String(), nil
}

func findBodyInsertIndex(pageHTML string, start int) int {
	pos := start
	for pos < len(pageHTML) {
		tagStart := indexASCIIFold(pageHTML, "<body", pos)
		if tagStart < 0 {
			return -1
		}
		afterTag := tagStart + len("<body")
		if afterTag >= len(pageHTML) {
			return -1
		}
		next := pageHTML[afterTag]
		if next == '>' || next == ' ' || next == '\t' || next == '\n' || next == '\r' {
			closeOffset := strings.IndexByte(pageHTML[afterTag:], '>')
			if closeOffset < 0 {
				return -1
			}
			return afterTag + closeOffset + 1
		}
		pos = afterTag
	}
	return -1
}

func indexASCIIFold(s, lowerNeedle string, start int) int {
	n := len(lowerNeedle)
	if n == 0 || start < 0 || start+n > len(s) {
		return -1
	}
	for i := start; i <= len(s)-n; i++ {
		match := true
		for j := range n {
			c := s[i+j]
			if c >= 'A' && c <= 'Z' {
				c += 'a' - 'A'
			}
			if c != lowerNeedle[j] {
				match = false
				break
			}
		}
		if match {
			return i
		}
	}
	return -1
}

func writeHomePage(
	outDir string,
	docs []docEntry,
	docOutBySrc map[string]string,
	notebooks []notebookEntry,
	summary benchmarkOverview,
	repoURL string,
) error {
	featured := make([]docCardView, 0, len(docs))
	for _, d := range docs {
		featured = append(featured, docCardView{
			Title:      d.Title,
			Summary:    d.Summary,
			Category:   d.Category,
			BadgeClass: d.BadgeClass,
			SourcePath: d.SourcePath,
			Href:       d.OutRel,
		})
	}
	quantizeHref := ""
	for _, nb := range notebooks {
		if nb.Slug == "quantize-on-vxpu" {
			quantizeHref = nb.OutRel
			break
		}
	}
	view := homePageView{
		CSS:                   template.CSS(baseCSS),
		Nav:                   siteNavForDepth(0, repoURL),
		Summary:               summary,
		Notebooks:             notebookCardsForPage(indexFileName, notebooks),
		QuantizeNotebookHref:  quantizeHref,
		FeaturedDocs:          featured,
		RepresentationDocHref: docOutBySrc["representation.md"],
		DesignDocHref:         docOutBySrc["design.md"],
		UnificationDocHref:    docOutBySrc["concepts/unification.md"],
		HypervisorDocHref:     docOutBySrc["concepts/hypervisor-for-gpus.md"],
	}
	if err := renderToFile(filepath.Join(outDir, indexFileName), homeTemplate, view); err != nil {
		return fmt.Errorf("rendering home page: %w", err)
	}
	return nil
}

func extractBenchmarkOverview(snap *router.StaticSiteSnapshot) benchmarkOverview {
	if snap == nil {
		return benchmarkOverview{}
	}
	slugByModel := modelSlugMap(snap.Status)
	overview := benchmarkOverview{
		ModelCount:    len(snap.Status.GetModels()),
		ExecutorCount: len(snap.Status.GetInstances()),
		Commit:        snap.Metadata.GetCommit(),
		CapturedAt:    snap.Metadata.GetCapturedAtRfc3339(),
		Hardware:      snap.Metadata.GetHardware(),
	}
	overview.Models = extractBenchmarkHeadlines(snap.Metadata.GetBenchmarks(), slugByModel)
	if len(overview.Models) == 0 {
		overview.Models = extractLiveModelHeadlines(snap.Status.GetModels(), slugByModel, overview.Hardware)
	}
	slices.SortFunc(overview.Models, func(a, b benchmarkHeadline) int {
		return cmp.Or(cmp.Compare(a.Model, b.Model), cmp.Compare(a.Hardware, b.Hardware))
	})
	if overview.ModelCount == 0 {
		overview.ModelCount = len(overview.Models)
	}
	overview.HasData = len(overview.Models) > 0 || overview.ModelCount > 0 || overview.ExecutorCount > 0
	return overview
}

func modelSlugMap(status *pb.RouterStatus) map[string]string {
	slugByModel := make(map[string]string)
	for _, m := range status.GetModels() {
		if m.GetModel() == "" {
			continue
		}
		slugByModel[m.GetModel()] = cmp.Or(m.GetSlug(), router.ModelSlug(m.GetModel()))
	}
	for _, inst := range status.GetInstances() {
		if inst.GetModel() == "" || slugByModel[inst.GetModel()] != "" {
			continue
		}
		slugByModel[inst.GetModel()] = cmp.Or(inst.GetModelSlug(), router.ModelSlug(inst.GetModel()))
	}
	return slugByModel
}

func extractBenchmarkHeadlines(benchmarks []*pb.BenchmarkSummary, slugByModel map[string]string) []benchmarkHeadline {
	var models []benchmarkHeadline
	for _, b := range benchmarks {
		best := bestBenchmarkMode(b.GetModes())
		if best == nil || best.GetTokPerSec() <= 0 {
			continue
		}
		slug := slugByModel[b.GetModel()]
		if slug == "" && b.GetModel() != "" {
			slug = router.ModelSlug(b.GetModel())
		}
		models = append(models, benchmarkHeadline{
			Model:            b.GetModel(),
			ModelHref:        dashboardModelHref(slug),
			Hardware:         cmp.Or(b.GetMachine(), b.GetMachineKind()),
			BestTokPerSec:    best.GetTokPerSec(),
			BestMsPerToken:   best.GetMsPerToken(),
			BestMode:         best.GetName(),
			BestSpeedup:      best.GetSpeedup(),
			PercentOfFloor:   best.GetPercentOfFloor(),
			SpeculationDepth: best.GetSpeculationDepth(),
			HasTokensMatch:   true,
			TokensMatch:      b.GetTokensMatch(),
		})
	}
	return models
}

func extractLiveModelHeadlines(fleetModels []*pb.FleetModel, slugByModel map[string]string, hardware string) []benchmarkHeadline {
	var models []benchmarkHeadline
	for _, m := range fleetModels {
		if m.GetBestMeasuredTokPerSec() <= 0 {
			continue
		}
		models = append(models, benchmarkHeadline{
			Model:         m.GetModel(),
			ModelHref:     dashboardModelHref(slugByModel[m.GetModel()]),
			Hardware:      hardware,
			BestTokPerSec: m.GetBestMeasuredTokPerSec(),
			BestMode:      "Live executor",
		})
	}
	return models
}

func dashboardModelHref(slug string) string {
	if slug == "" {
		return ""
	}
	return path.Join(dashDirName, "models", slug, indexFileName)
}

func bestBenchmarkMode(modes []*pb.BenchmarkModeResult) *pb.BenchmarkModeResult {
	var best *pb.BenchmarkModeResult
	for _, m := range modes {
		if m == nil || m.GetTokPerSec() <= 0 {
			continue
		}
		if best == nil || m.GetTokPerSec() > best.GetTokPerSec() {
			best = m
		}
	}
	return best
}

func siteNavForDepth(depth int, repoURL string) siteNav {
	up := strings.Repeat("../", depth)
	return siteNav{
		HomeHref:       up + indexFileName,
		BenchmarksHref: up + dashDirName + "/" + indexFileName,
		DocsHref:       up + docsDirName + "/" + indexFileName,
		NotebooksHref:  up + path.Join(docsDirName, notebooksSubDir, indexFileName),
		RepoURL:        repoURL,
	}
}

func resolveDocLink(
	fromSrcRel string,
	fromOutRel string,
	rawHref string,
	docOutBySrc map[string]string,
	repoURL string,
	docsRepoBase string,
) string {
	trimmed := strings.TrimSpace(rawHref)
	if trimmed == "" || strings.HasPrefix(trimmed, "#") || strings.HasPrefix(trimmed, "http://") || strings.HasPrefix(trimmed, "https://") {
		return trimmed
	}
	pathPart, frag, hasFrag := strings.Cut(trimmed, "#")
	if pathPart == "" {
		return trimmed
	}
	targetSrc := path.Clean(path.Join(path.Dir(fromSrcRel), pathPart))
	if outTarget, ok := docOutBySrc[targetSrc]; ok {
		rel := relativeHref(fromOutRel, outTarget)
		if hasFrag {
			return rel + "#" + frag
		}
		return rel
	}
	if repoURL != "" {
		repoTarget := path.Clean(path.Join(docsRepoBase, targetSrc))
		if !strings.HasPrefix(repoTarget, "..") {
			u := repoURL + "/blob/main/" + repoTarget
			if hasFrag {
				return u + "#" + frag
			}
			return u
		}
	}
	return trimmed
}

func relativeHref(fromFile, toFile string) string {
	fromDir := path.Dir(fromFile)
	if fromDir == "." {
		return toFile
	}
	fromParts := strings.Split(fromDir, "/")
	toParts := strings.Split(toFile, "/")
	common := 0
	for common < len(fromParts) && common < len(toParts)-1 && fromParts[common] == toParts[common] {
		common++
	}
	var parts []string
	for range len(fromParts) - common {
		parts = append(parts, "..")
	}
	parts = append(parts, toParts[common:]...)
	return strings.Join(parts, "/")
}

func docSlug(filename string) string {
	base := strings.TrimSuffix(filename, filepath.Ext(filename))
	return router.ModelSlug(base)
}

func fallbackDocTitle(srcRel string) string {
	base := strings.TrimSuffix(path.Base(srcRel), path.Ext(srcRel))
	words := strings.FieldsFunc(base, func(r rune) bool {
		return r == '-' || r == '_'
	})
	for i, w := range words {
		if len(w) > 0 {
			words[i] = strings.ToUpper(w[:1]) + w[1:]
		}
	}
	return strings.Join(words, " ")
}

func renderToFile(destPath string, tmpl *template.Template, data any) error {
	if err := os.MkdirAll(filepath.Dir(destPath), 0o755); err != nil {
		return fmt.Errorf("creating directory for %s: %w", destPath, err)
	}
	var buf bytes.Buffer
	if err := tmpl.Execute(&buf, data); err != nil {
		return fmt.Errorf("executing template for %s: %w", destPath, err)
	}
	if err := os.WriteFile(destPath, buf.Bytes(), 0o644); err != nil {
		return fmt.Errorf("writing %s: %w", destPath, err)
	}
	return nil
}
