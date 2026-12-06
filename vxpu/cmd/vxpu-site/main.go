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

// vxpu-site builds the static GitHub Pages website for generation-ai and vXPU,
// combining the project landing page, rendered markdown docs under /docs/, and
// the merged read-only benchmark management UI under /dashboard/.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"

	"k8s.io/klog/v2"

	"github.com/gke-labs/generation-ai/vxpu/pkg/site"
)

func main() {
	ctx := context.Background()
	if err := run(ctx, os.Args[1:]); err != nil {
		klog.FromContext(ctx).Error(err, "vxpu-site failed")
		klog.Flush()
		os.Exit(1)
	}
	klog.Flush()
}

func run(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("vxpu-site", flag.ContinueOnError)
	klog.InitFlags(fs)

	var opts site.BuildOptions
	fs.StringVar(&opts.OutDir, "out", "", "output directory for the generated static site (required)")
	fs.StringVar(&opts.DocsDir, "docs-dir", "docs", "directory containing markdown docs (concepts/*.md and *.md)")
	fs.StringVar(&opts.NotebooksDir, "notebooks-dir", "", "optional directory containing recorded *.recording.json notebook files")
	fs.StringVar(&opts.PlayerAssetsDir, "player-assets-dir", "", "optional directory containing shared notebook player.html, player.css, and player.js assets (defaults relative to --docs-dir)")
	fs.StringVar(&opts.RepoURL, "repo-url", site.DefaultRepoURL, "GitHub repository URL linked from site navigation")
	fs.StringVar(&opts.DocsRepoBasePath, "docs-repo-path", site.DefaultDocsRepoBasePath, "repository-relative path of --docs-dir")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if opts.OutDir == "" {
		return errors.New("--out is required")
	}
	opts.SnapshotDirs = fs.Args()

	if err := site.Build(opts); err != nil {
		return fmt.Errorf("building static site: %w", err)
	}
	klog.FromContext(ctx).Info("Built static site",
		"out", opts.OutDir,
		"docs_dir", opts.DocsDir,
		"notebooks_dir", opts.NotebooksDir,
		"snapshots", len(opts.SnapshotDirs),
	)
	return nil
}
