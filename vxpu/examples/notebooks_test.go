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

package examples_test

import (
	"encoding/json"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

type notebookDocument struct {
	// NBFormat is the major Jupyter notebook schema version.
	NBFormat int `json:"nbformat"`
	// Cells lists the notebook's markdown and code cells in document order.
	Cells []notebookCell `json:"cells"`
}

type notebookCell struct {
	// CellType identifies whether the cell holds "markdown", "code", or "raw" content.
	CellType string `json:"cell_type"`
	// ID uniquely identifies the cell inside the notebook when present.
	ID string `json:"id"`
	// ExecutionCount is the Jupyter execution counter, which must be null in committed notebooks.
	ExecutionCount *int `json:"execution_count"`
	// Outputs holds recorded execution outputs, which must be empty in committed notebooks.
	Outputs []json.RawMessage `json:"outputs"`
	// Source stores the cell text as either a JSON string or an array of line strings.
	Source json.RawMessage `json:"source"`
}

func decodeCellSource(raw json.RawMessage) (string, error) {
	if len(raw) == 0 {
		return "", nil
	}
	var single string
	if err := json.Unmarshal(raw, &single); err == nil {
		return single, nil
	}
	var lines []string
	if err := json.Unmarshal(raw, &lines); err != nil {
		return "", err
	}
	return strings.Join(lines, ""), nil
}

func TestExampleNotebooksStructureClearedOutputsAndPythonSyntax(t *testing.T) {
	var notebooks []string
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			if d.Name() == ".ipynb_checkpoints" {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasSuffix(d.Name(), ".ipynb") {
			notebooks = append(notebooks, filepath.ToSlash(path))
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walking example notebooks: %v", err)
	}
	slices.Sort(notebooks)

	for _, required := range []string{
		"rl-grpo/pure-qwen25-grpo-on-vxpu.ipynb",
		"rl-grpo/trl-grpo-on-vxpu.ipynb",
		"sticky-experts/sticky_experts.ipynb",
	} {
		if !slices.Contains(notebooks, required) {
			t.Fatalf("expected %s in discovered notebooks %v", required, notebooks)
		}
	}

	type syntaxPayload struct {
		Path  string   `json:"path"`
		Cells []string `json:"cells"`
	}
	var toCheck []syntaxPayload

	for _, relPath := range notebooks {
		raw, err := os.ReadFile(filepath.FromSlash(relPath))
		if err != nil {
			t.Fatalf("reading %s: %v", relPath, err)
		}
		var doc notebookDocument
		if err := json.Unmarshal(raw, &doc); err != nil {
			t.Fatalf("parsing %s as JSON: %v", relPath, err)
		}
		if doc.NBFormat != 4 {
			t.Errorf("%s: nbformat = %d, want 4", relPath, doc.NBFormat)
		}
		if len(doc.Cells) == 0 {
			t.Errorf("%s: notebook has no cells", relPath)
			continue
		}

		seenIDs := make(map[string]struct{}, len(doc.Cells))
		var codeSources []string
		markdownCount := 0
		for i, cell := range doc.Cells {
			if cell.ID != "" {
				if _, dup := seenIDs[cell.ID]; dup {
					t.Errorf("%s: cell %d reuses duplicate id %q", relPath, i, cell.ID)
				}
				seenIDs[cell.ID] = struct{}{}
			}
			src, err := decodeCellSource(cell.Source)
			if err != nil {
				t.Errorf("%s: cell %d has invalid source JSON: %v", relPath, i, err)
				continue
			}
			if strings.TrimSpace(src) == "" {
				t.Errorf("%s: cell %d (%s) has empty source", relPath, i, cell.CellType)
			}
			switch cell.CellType {
			case "markdown":
				markdownCount++
			case "code":
				if cell.ExecutionCount != nil {
					t.Errorf("%s: cell %d has execution_count=%d, want null", relPath, i, *cell.ExecutionCount)
				}
				if cell.Outputs == nil {
					t.Errorf("%s: cell %d is missing required outputs array", relPath, i)
				} else if len(cell.Outputs) != 0 {
					t.Errorf("%s: cell %d has %d saved outputs, want 0", relPath, i, len(cell.Outputs))
				}
				codeSources = append(codeSources, src)
			}
		}
		if markdownCount == 0 {
			t.Errorf("%s: notebook has no markdown cells", relPath)
		}
		if len(codeSources) == 0 {
			t.Errorf("%s: notebook has no code cells", relPath)
		}
		toCheck = append(toCheck, syntaxPayload{Path: relPath, Cells: codeSources})
	}

	pythonBin, err := exec.LookPath("python3")
	if err != nil {
		t.Skipf("python3 not available for code-cell syntax validation: %v", err)
	}
	payloadJSON, err := json.Marshal(toCheck)
	if err != nil {
		t.Fatalf("marshaling syntax payload: %v", err)
	}
	script := `
import ast
import json
import sys

items = json.loads(sys.stdin.read())
errors = []
for item in items:
    path = item["path"]
    for idx, src in enumerate(item["cells"]):
        try:
            ast.parse(src, filename=f"{path}#code-cell-{idx}")
        except SyntaxError as exc:
            errors.append(f"{path} code cell {idx}: {exc}")
if errors:
    for err_line in errors:
        print(err_line, file=sys.stderr)
    sys.exit(1)
`
	cmd := exec.Command(pythonBin, "-c", script)
	cmd.Stdin = strings.NewReader(string(payloadJSON))
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("notebook code-cell Python syntax check failed: %v\n%s", err, out)
	}
}
