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

package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestCopyOverlay(t *testing.T) {
	src := t.TempDir()
	dst := t.TempDir()

	writeFile := func(rel, content string, perm os.FileMode) {
		t.Helper()
		full := filepath.Join(src, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), perm); err != nil {
			t.Fatal(err)
		}
	}

	writeFile("bin/vxpu-agent", "agent-binary-v1", 0o755)
	writeFile("python/vxpu/__init__.py", "# init", 0o644)
	writeFile("python/vxpu/kernel_catalog/read.json", `{"bodies":[]}`, 0o644)
	writeFile("python/vxpu/csrc/fp4_kernels.cpp", "// kernel", 0o644)

	if err := copyOverlay(src, dst); err != nil {
		t.Fatalf("copyOverlay first pass: %v", err)
	}

	binPath := filepath.Join(dst, "bin", "vxpu-agent")
	info, err := os.Stat(binPath)
	if err != nil {
		t.Fatalf("stat copied binary: %v", err)
	}
	if info.Mode().Perm()&0o111 == 0 {
		t.Errorf("copied binary mode = %o, want executable bits set", info.Mode().Perm())
	}
	got, err := os.ReadFile(filepath.Join(dst, "python", "vxpu", "kernel_catalog", "read.json"))
	if err != nil {
		t.Fatalf("read copied kernel_catalog/read.json: %v", err)
	}
	if string(got) != `{"bodies":[]}` {
		t.Errorf("kernel_catalog/read.json = %q, want %q", got, `{"bodies":[]}`)
	}

	// Re-running copyOverlay overwrites existing files cleanly for initContainer retries.
	writeFile("bin/vxpu-agent", "agent-binary-v2", 0o755)
	if err := copyOverlay(src, dst); err != nil {
		t.Fatalf("copyOverlay second pass: %v", err)
	}
	gotBin, err := os.ReadFile(binPath)
	if err != nil {
		t.Fatalf("read overwritten binary: %v", err)
	}
	if string(gotBin) != "agent-binary-v2" {
		t.Errorf("binary contents = %q, want %q", gotBin, "agent-binary-v2")
	}
}
