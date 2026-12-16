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

// Package weightstoretest provides an in-memory OCI and Hub-compatible HTTP
// server for tests that talk to a weightstore or modelstore registry.
package weightstoretest

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"k8s.io/klog/v2"
)

// Server runs an in-memory OCI and Hub-compatible HTTP server for tests.
type Server struct {
	// URL is the base URL of the running HTTP server.
	URL string

	srv       *httptest.Server
	mu        sync.Mutex
	blobs     map[string][]byte
	manifests map[string][]byte
	requests  atomic.Int64
}

type ociLayer struct {
	MediaType   string            `json:"mediaType"`
	Digest      string            `json:"digest"`
	Size        int64             `json:"size"`
	Annotations map[string]string `json:"annotations,omitempty"`
}

type ociManifest struct {
	SchemaVersion int        `json:"schemaVersion"`
	MediaType     string     `json:"mediaType"`
	Layers        []ociLayer `json:"layers"`
}

// NewServer starts an in-memory OCI and Hub-compatible test server and closes
// it automatically when the test finishes.
func NewServer(t testing.TB) *Server {
	t.Helper()
	s := &Server{
		blobs:     make(map[string][]byte),
		manifests: make(map[string][]byte),
	}
	s.srv = httptest.NewServer(http.HandlerFunc(s.serveHTTP))
	s.URL = s.srv.URL
	t.Cleanup(s.Close)
	return s
}

// Close shuts down the underlying HTTP test server.
func (s *Server) Close() {
	s.srv.Close()
}

// Requests returns the number of HTTP requests the server has handled since
// creation or the last call to ResetRequests.
func (s *Server) Requests() int64 {
	return s.requests.Load()
}

// ResetRequests resets the HTTP request counter to zero.
func (s *Server) ResetRequests() {
	s.requests.Store(0)
}

// PutArtifact loads an artifact directory into the server under repo and tag
// and returns the "repo:tag" reference.
func (s *Server) PutArtifact(t testing.TB, repo, tag, artDir string) string {
	t.Helper()
	var layers []ociLayer
	for _, name := range []string{"manifest.json", "binding.json", "decode.pt2", "verify.pt2"} {
		data, err := os.ReadFile(filepath.Join(artDir, name))
		if err != nil {
			if errors.Is(err, os.ErrNotExist) && name != "decode.pt2" {
				continue
			}
			t.Fatalf("read %s: %v", name, err)
		}
		digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
		s.mu.Lock()
		s.blobs[digest] = data
		s.mu.Unlock()
		layers = append(layers, ociLayer{
			MediaType:   "application/octet-stream",
			Digest:      digest,
			Size:        int64(len(data)),
			Annotations: map[string]string{"org.opencontainers.image.title": name},
		})
	}
	body, err := json.Marshal(ociManifest{
		SchemaVersion: 2,
		MediaType:     "application/vnd.oci.image.manifest.v1+json",
		Layers:        layers,
	})
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	s.mu.Lock()
	s.manifests[repo+":"+tag] = body
	s.mu.Unlock()
	return repo + ":" + tag
}

func (s *Server) serveHTTP(w http.ResponseWriter, r *http.Request) {
	s.requests.Add(1)

	if path, ok := strings.CutPrefix(r.URL.Path, "/v2/"); ok {
		s.serveV2(w, r, path)
		return
	}

	if sha, ok := strings.CutPrefix(r.URL.Path, "/blobs/"); ok {
		if (r.Method != http.MethodGet && r.Method != http.MethodHead) || sha == "" || strings.Contains(sha, "/") {
			http.NotFound(w, r)
			return
		}
		s.mu.Lock()
		data, found := s.blobs["sha256:"+sha]
		s.mu.Unlock()
		if !found {
			http.NotFound(w, r)
			return
		}
		writeData(w, r, data)
		return
	}

	if repo, rest, ok := strings.Cut(strings.TrimPrefix(r.URL.Path, "/"), "/resolve/"); ok {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.NotFound(w, r)
			return
		}
		tag, file, ok := strings.Cut(rest, "/")
		if !ok || repo == "" || tag == "" || file == "" {
			http.NotFound(w, r)
			return
		}
		data, found := s.resolveFile(repo, tag, file)
		if !found {
			http.NotFound(w, r)
			return
		}
		writeData(w, r, data)
		return
	}

	http.NotFound(w, r)
}

func (s *Server) serveV2(w http.ResponseWriter, r *http.Request, path string) {
	// Repository names can include slashes and reserved words such as "blobs"
	// or "manifests". Trailing digests and tags never contain a slash, so match
	// the rightmost route marker as modelstore does.
	kind, at := "", -1
	for _, k := range []string{"/blobs/uploads/", "/blobs/", "/manifests/", "/tags/list"} {
		i := strings.LastIndex(path, k)
		if i < 0 || (k == "/tags/list" && i+len(k) != len(path)) {
			continue
		}
		if i > at || (i == at && k == "/blobs/uploads/") {
			kind, at = k, i
		}
	}
	if kind == "" {
		http.NotFound(w, r)
		return
	}
	repo, arg := path[:at], path[at+len(kind):]
	if repo == "" {
		http.NotFound(w, r)
		return
	}

	switch kind {
	case "/blobs/uploads/":
		if r.Method != http.MethodPost || arg != "" {
			http.NotFound(w, r)
			return
		}
		digest := r.URL.Query().Get("digest")
		data, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		s.mu.Lock()
		s.blobs[digest] = data
		s.mu.Unlock()
		w.WriteHeader(http.StatusCreated)
	case "/blobs/":
		if (r.Method != http.MethodGet && r.Method != http.MethodHead) || arg == "" || strings.Contains(arg, "/") {
			http.NotFound(w, r)
			return
		}
		s.mu.Lock()
		data, found := s.blobs[arg]
		s.mu.Unlock()
		if !found {
			http.NotFound(w, r)
			return
		}
		writeData(w, r, data)
	case "/manifests/":
		if arg == "" || strings.Contains(arg, "/") {
			http.NotFound(w, r)
			return
		}
		key := repo + ":" + arg
		switch r.Method {
		case http.MethodPut:
			data, err := io.ReadAll(r.Body)
			if err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			s.mu.Lock()
			s.manifests[key] = data
			s.mu.Unlock()
			w.WriteHeader(http.StatusCreated)
		case http.MethodGet, http.MethodHead:
			s.mu.Lock()
			data, found := s.manifests[key]
			s.mu.Unlock()
			if !found {
				http.NotFound(w, r)
				return
			}
			writeData(w, r, data)
		default:
			http.NotFound(w, r)
		}
	case "/tags/list":
		if r.Method != http.MethodGet {
			http.NotFound(w, r)
			return
		}
		tags := []string{}
		s.mu.Lock()
		for k := range s.manifests {
			if n, tag, ok := strings.Cut(k, ":"); ok && n == repo && !strings.HasPrefix(tag, "sha256:") {
				tags = append(tags, tag)
			}
		}
		s.mu.Unlock()
		slices.Sort(tags)
		data, err := json.Marshal(map[string]any{"name": repo, "tags": tags})
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		writeData(w, r, data)
	}
}

func (s *Server) resolveFile(repo, tag, file string) ([]byte, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	raw, ok := s.manifests[repo+":"+tag]
	if !ok {
		return nil, false
	}
	var m ociManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, false
	}
	for _, l := range m.Layers {
		if l.Annotations["org.opencontainers.image.title"] == file {
			data, found := s.blobs[l.Digest]
			return data, found
		}
	}
	return nil, false
}

func writeData(w http.ResponseWriter, r *http.Request, data []byte) {
	w.Header().Set("Content-Length", strconv.Itoa(len(data)))
	if r.Method == http.MethodHead {
		w.WriteHeader(http.StatusOK)
		return
	}
	if _, err := w.Write(data); err != nil {
		klog.FromContext(r.Context()).V(2).Info("write response failed", "path", r.URL.Path, "error", err)
	}
}
