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
	"crypto/sha256"
	"encoding/hex"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/gke-labs/generation-ai/vxpu/pkg/agent"
	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

func TestRunRejectsInvalidTLSDir(t *testing.T) {
	err := run(t.Context(), agentOptions{
		port:      0,
		mountRoot: t.TempDir(),
		workRoot:  t.TempDir(),
		tlsDir:    filepath.Join(t.TempDir(), "does-not-exist"),
	})
	if err == nil {
		t.Fatalf("expected run to fail when --tls-dir does not exist")
	}
	if !strings.Contains(err.Error(), "loading agent mTLS credentials") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestRunCompileRequest_RequiresStoreAndSkipsPresentPackages(t *testing.T) {
	if err := run(t.Context(), agentOptions{compileRequest: "vxpu-compile-requests/org/m:tag"}); err == nil || !strings.Contains(err.Error(), "--store is required") {
		t.Fatalf("run without --store = %v, want --store error", err)
	}

	var mu sync.Mutex
	blobs := map[string][]byte{}
	manifests := map[string][]byte{}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := strings.TrimPrefix(r.URL.Path, "/v2/")
		mu.Lock()
		defer mu.Unlock()
		switch {
		case r.Method == http.MethodPost && strings.HasSuffix(path, "/blobs/uploads/"):
			body, _ := io.ReadAll(r.Body)
			d := r.URL.Query().Get("digest")
			if d == "" {
				sum := sha256.Sum256(body)
				d = "sha256:" + hex.EncodeToString(sum[:])
			}
			blobs[d] = body
			w.WriteHeader(http.StatusCreated)
		case r.Method == http.MethodGet && strings.Contains(path, "/blobs/"):
			_, _ = w.Write(blobs[path[strings.LastIndex(path, "/")+1:]])
		case strings.Contains(path, "/manifests/"):
			i := strings.Index(path, "/manifests/")
			key := path[:i] + ":" + path[i+len("/manifests/"):]
			if r.Method == http.MethodPut {
				body, _ := io.ReadAll(r.Body)
				manifests[key] = body
				w.WriteHeader(http.StatusCreated)
			} else if m, ok := manifests[key]; ok {
				if r.Method == http.MethodGet {
					_, _ = w.Write(m)
				}
			} else {
				http.NotFound(w, r)
			}
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(ts.Close)

	ctx := t.Context()
	store := weightstore.New(ts.URL)
	ref, err := store.PutCompileRequest(ctx, "org/m", "job-1", &pb.CompileRequest{
		Model:           "org/m",
		Artifact:        "vxpu-artifacts/org/m:v1",
		MachineKind:     "cpu:avx512",
		SoftwareVersion: "deadbeef",
		Device:          "cpu",
		Packages:        []*planpb.Package{{Name: "submod_0", Key: "present-key"}},
	})
	if err != nil {
		t.Fatalf("PutCompileRequest: %v", err)
	}
	mu.Lock()
	manifests[weightstore.PackageRepository("org/m")+":present-key"] = []byte(`{"schemaVersion":2}`)
	mu.Unlock()

	srv, err := agent.NewServer(t.TempDir(), t.TempDir(), store)
	if err != nil {
		t.Fatalf("agent.NewServer: %v", err)
	}
	srv.Host = "127.0.0.1"
	srv.SoftwareVersion = "deadbeef"
	if err := runCompileRequest(ctx, srv, store, ref); err != nil {
		t.Fatalf("runCompileRequest with all packages present: %v", err)
	}
}
