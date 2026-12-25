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

package importer

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gke-labs/generation-ai/modelstore/pkg/blobstore"
)

func shaHex(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func newTestRepoImporter(t *testing.T, siblings []map[string]any, resolve http.HandlerFunc) *Importer {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/api/models/org/repo/revision/main", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"sha": "c1", "siblings": siblings})
	})
	mux.HandleFunc("/org/repo/resolve/c1/", resolve)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	store, err := blobstore.NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	return New(store, srv.URL)
}

func TestImportRepoConcurrent(t *testing.T) {
	aBody := bytes.Repeat([]byte("a"), 50)
	specs := []struct {
		path string
		body []byte
		lfs  bool
	}{
		{"a.bin", aBody, true},
		{"b.bin", bytes.Repeat([]byte("b"), 40), true},
		{"c.json", bytes.Repeat([]byte("c"), 30), false},
		{"d.bin", bytes.Repeat([]byte("d"), 20), true},
		{"e.json", bytes.Repeat([]byte("e"), 10), false},
		{"a-dup.bin", aBody, true},
		{"f.bin", bytes.Repeat([]byte("f"), 60), true},
	}

	bodies := make(map[string][]byte, len(specs))
	siblings := make([]map[string]any, 0, len(specs))
	for _, s := range specs {
		bodies[s.path] = s.body
		entry := map[string]any{"rfilename": s.path, "size": len(s.body)}
		if s.lfs {
			entry["lfs"] = map[string]any{"sha256": shaHex(s.body), "size": len(s.body)}
		}
		siblings = append(siblings, entry)
	}

	const limit = 3
	var (
		inFlight, maxInFlight, arrived atomic.Int32
		dupFetched                     atomic.Bool
		barrier                        = make(chan struct{})
		bDone                          = make(chan struct{})
	)
	im := newTestRepoImporter(t, siblings, func(w http.ResponseWriter, r *http.Request) {
		name := strings.TrimPrefix(r.URL.Path, "/org/repo/resolve/c1/")
		if name == "a-dup.bin" {
			dupFetched.Store(true)
		}
		cur := inFlight.Add(1)
		defer inFlight.Add(-1)
		for prev := maxInFlight.Load(); cur > prev && !maxInFlight.CompareAndSwap(prev, cur); prev = maxInFlight.Load() {
		}
		if arrived.Add(1) == limit {
			close(barrier)
		}
		select {
		case <-barrier:
		case <-r.Context().Done():
			return
		}
		// Force a.bin to finish after b.bin so output order differs from completion order.
		if name == "a.bin" {
			select {
			case <-bDone:
			case <-r.Context().Done():
				return
			}
		}
		if name == "b.bin" {
			defer close(bDone)
		}
		_, _ = w.Write(bodies[name])
	})
	tr, ok := im.client.Transport.(*http.Transport)
	if !ok || tr.MaxIdleConnsPerHost < defaultImportConcurrency {
		t.Fatalf("MaxIdleConnsPerHost = %d, want >= %d", tr.MaxIdleConnsPerHost, defaultImportConcurrency)
	}
	im.concurrency = limit

	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()

	var (
		inReport    atomic.Bool
		gotProgress []Progress
	)
	commit, files, err := im.ImportRepo(ctx, "org/repo", "main", func(p Progress) {
		if !inReport.CompareAndSwap(false, true) {
			t.Errorf("report callback invoked concurrently")
		}
		defer inReport.Store(false)
		gotProgress = append(gotProgress, p)
	})
	if err != nil || commit != "c1" {
		t.Fatalf("ImportRepo = (%q, %v), want commit c1 and nil err", commit, err)
	}
	if got := maxInFlight.Load(); got != limit {
		t.Errorf("max concurrent downloads = %d, want %d", got, limit)
	}
	if dupFetched.Load() {
		t.Errorf("duplicate LFS sha was fetched redundantly")
	}
	if len(files) != len(specs) || len(gotProgress) != len(specs) {
		t.Fatalf("got %d files and %d progress updates, want %d", len(files), len(gotProgress), len(specs))
	}
	var wantTotalBytes, prevBytes int64
	for i, s := range specs {
		wantTotalBytes += int64(len(s.body))
		if files[i].Path != s.path || files[i].SHA256 != shaHex(s.body) || files[i].Size != int64(len(s.body)) {
			t.Errorf("files[%d] = %+v, want path=%s sha=%s size=%d", i, files[i], s.path, shaHex(s.body), len(s.body))
		}
		p := gotProgress[i]
		if p.FilesTotal != len(specs) || p.FilesImported != i+1 || p.BytesImported <= prevBytes {
			t.Errorf("progress[%d] = %+v (prevBytes=%d)", i, p, prevBytes)
		}
		prevBytes = p.BytesImported
	}
	if prevBytes != wantTotalBytes {
		t.Errorf("final BytesImported = %d, want %d", prevBytes, wantTotalBytes)
	}
}

func TestImportRepoErrorStopsRemainingWork(t *testing.T) {
	var (
		slowStarted   = make(chan struct{})
		slowCancelled = make(chan struct{})
		laterRequests atomic.Int32
	)
	siblings := []map[string]any{
		{"rfilename": "fail.json", "size": 4},
		{"rfilename": "slow.json", "size": 4},
		{"rfilename": "later1.json", "size": 4},
		{"rfilename": "later2.json", "size": 4},
	}
	im := newTestRepoImporter(t, siblings, func(w http.ResponseWriter, r *http.Request) {
		switch strings.TrimPrefix(r.URL.Path, "/org/repo/resolve/c1/") {
		case "fail.json":
			select {
			case <-slowStarted:
			case <-r.Context().Done():
				return
			}
			http.Error(w, "boom", http.StatusInternalServerError)
		case "slow.json":
			close(slowStarted)
			<-r.Context().Done()
			close(slowCancelled)
		default:
			laterRequests.Add(1)
			_, _ = w.Write([]byte("late"))
		}
	})
	im.concurrency = 2

	_, _, err := im.ImportRepo(t.Context(), "org/repo", "main", nil)
	if err == nil || !strings.Contains(err.Error(), "fail.json") || !strings.Contains(err.Error(), "500") {
		t.Fatalf("err = %v, want 500 error for fail.json", err)
	}
	select {
	case <-slowCancelled:
	case <-time.After(5 * time.Second):
		t.Fatal("in-flight download was not cancelled after sibling error")
	}
	if got := laterRequests.Load(); got != 0 {
		t.Errorf("queued files fetched after error = %d, want 0", got)
	}
}

func TestImportRepoContextCancelled(t *testing.T) {
	lfsSHA := shaHex([]byte("weights"))
	var (
		lfsStarted    = make(chan struct{})
		nonLFSStarted = make(chan struct{})
		nonLFSCancel  = make(chan struct{})
		releaseLFS    = make(chan struct{})
		laterRequests atomic.Int32
	)
	siblings := []map[string]any{
		{"rfilename": "weights.bin", "size": 7, "lfs": map[string]any{"sha256": lfsSHA, "size": 7}},
		{"rfilename": "config.json", "size": 2},
		{"rfilename": "later.json", "size": 2},
	}
	im := newTestRepoImporter(t, siblings, func(w http.ResponseWriter, r *http.Request) {
		switch strings.TrimPrefix(r.URL.Path, "/org/repo/resolve/c1/") {
		case "weights.bin":
			close(lfsStarted)
			<-releaseLFS
			http.Error(w, "stopped", http.StatusServiceUnavailable)
		case "config.json":
			close(nonLFSStarted)
			<-r.Context().Done()
			close(nonLFSCancel)
		default:
			laterRequests.Add(1)
			_, _ = w.Write([]byte("{}"))
		}
	})
	// Drain the detached LFS job in a defer so it finishes before t.Cleanup closes srv.
	defer func() {
		close(releaseLFS)
		_, _ = im.Wait(t.Context(), lfsSHA)
	}()
	im.concurrency = 2

	ctx, cancel := context.WithCancel(t.Context())
	go func() {
		<-lfsStarted
		<-nonLFSStarted
		cancel()
	}()

	_, _, err := im.ImportRepo(ctx, "org/repo", "main", nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	select {
	case <-nonLFSCancel:
	case <-time.After(5 * time.Second):
		t.Fatal("non-LFS download was not cancelled")
	}
	if got := laterRequests.Load(); got != 0 {
		t.Errorf("queued files fetched after cancel = %d, want 0", got)
	}
}

func TestStalledDownloadIsCancelled(t *testing.T) {
	// A peer that sends headers and a few bytes, then goes silent.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("partial"))
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	defer srv.Close()
	store, err := blobstore.NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	old := StallTimeout
	StallTimeout = 300 * time.Millisecond
	defer func() { StallTimeout = old }()

	im := New(store, srv.URL)
	sha := strings.Repeat("a", 64)
	if _, err := im.EnsureBlob(t.Context(), sha, srv.URL+"/stall"); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { _, err := im.Wait(t.Context(), sha); done <- err }()
	select {
	case err := <-done:
		if err == nil || !strings.Contains(err.Error(), "no data for") {
			t.Fatalf("want a stall error, got %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("stalled download was not cancelled")
	}
	if st, _, _ := im.Stat(t.Context(), sha); st != Absent {
		t.Errorf("after a failed import the blob should be absent, got %v", st)
	}
}

func TestCheckSource(t *testing.T) {
	im := New(nil, "https://huggingface.co")
	for u, ok := range map[string]bool{
		"https://huggingface.co/org/name/resolve/main/x": true,
		"http://huggingface.co/org/name/resolve/main/x":  false, // token would go in cleartext
		"https://evil.example/x":                         false,
		"http://10.0.0.1:9000/admin":                     false,
	} {
		if err := im.CheckSource(u); (err == nil) != ok {
			t.Errorf("%s: allowed=%v, want %v (%v)", u, err == nil, ok, err)
		}
	}
}

func makePattern(n int) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = byte((i*31 + 17) & 0xff)
	}
	return b
}

func readStoredBlob(t *testing.T, store blobstore.Store, sha string) []byte {
	t.Helper()
	rc, err := store.Open(t.Context(), sha, 0, -1)
	if err != nil {
		t.Fatalf("Open(%s): %v", sha, err)
	}
	defer func() { _ = rc.Close() }()
	got, err := io.ReadAll(rc)
	if err != nil {
		t.Fatalf("ReadAll(%s): %v", sha, err)
	}
	return got
}

func TestFetchConcurrentRanges(t *testing.T) {
	const (
		chunkSize = 4 << 10
		workers   = 4
	)
	payload := makePattern(4*chunkSize + 1234) // 5 chunks including partial tail
	sha := shaHex(payload)

	var (
		inFlight, maxInFlight, arrived, rangeReqs atomic.Int32
		barrier                                   = make(chan struct{})
		chunk1Done                                = make(chan struct{})
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rng := r.Header.Get("Range")
		if rng != "" {
			rangeReqs.Add(1)
			cur := inFlight.Add(1)
			defer inFlight.Add(-1)
			for prev := maxInFlight.Load(); cur > prev && !maxInFlight.CompareAndSwap(prev, cur); prev = maxInFlight.Load() {
			}
			if arrived.Add(1) == workers {
				close(barrier)
			}
			select {
			case <-barrier:
			case <-r.Context().Done():
				return
			}
			// Delay chunk 0 until chunk 1 finishes to exercise out-of-order reassembly.
			if strings.HasPrefix(rng, "bytes=0-") {
				select {
				case <-chunk1Done:
				case <-r.Context().Done():
					return
				}
			}
			if strings.HasPrefix(rng, fmt.Sprintf("bytes=%d-", chunkSize)) {
				defer close(chunk1Done)
			}
		}
		http.ServeContent(w, r, "weights.safetensors", time.Time{}, bytes.NewReader(payload))
	}))
	defer srv.Close()

	store, err := blobstore.NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	im := New(store, srv.URL)
	tr, ok := im.client.Transport.(*http.Transport)
	if !ok {
		t.Fatalf("Transport is %T, want *http.Transport", im.client.Transport)
	}
	minConns := defaultImportConcurrency * defaultRangeConcurrency
	if tr.MaxIdleConnsPerHost < minConns || tr.MaxConnsPerHost != 0 || tr.ForceAttemptHTTP2 {
		t.Fatalf("transport = (MaxIdleConnsPerHost=%d, MaxConnsPerHost=%d, ForceAttemptHTTP2=%v), want MaxIdleConnsPerHost>=%d, MaxConnsPerHost=0, and HTTP/1.1",
			tr.MaxIdleConnsPerHost, tr.MaxConnsPerHost, tr.ForceAttemptHTTP2, minConns)
	}
	im.rangeThreshold = 2 * chunkSize
	im.rangeChunkSize = chunkSize
	im.rangeConcurrency = workers

	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	if _, err := im.EnsureBlob(ctx, sha, srv.URL+"/weights.safetensors"); err != nil {
		t.Fatal(err)
	}
	n, err := im.Wait(ctx, sha)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if n != int64(len(payload)) {
		t.Fatalf("imported %d bytes, want %d", n, len(payload))
	}
	if got := maxInFlight.Load(); got < workers {
		t.Errorf("max concurrent range requests = %d, want >= %d", got, workers)
	}
	if got := rangeReqs.Load(); got != 5 {
		t.Errorf("range requests = %d, want 5", got)
	}
	if got := readStoredBlob(t, store, sha); !bytes.Equal(got, payload) {
		t.Errorf("stored bytes differ from payload (len=%d, want %d)", len(got), len(payload))
	}
}

func TestFetchRangeFallback(t *testing.T) {
	const chunkSize = 4 << 10
	large := makePattern(3*chunkSize + 77)
	small := makePattern(chunkSize + 13)

	cases := []struct {
		name           string
		payload        []byte
		acceptRanges   bool
		chunked        bool
		rejectStatus   int
		wantRangeTried bool
	}{
		{name: "no_accept_ranges", payload: large},
		{name: "unknown_content_length", payload: large, acceptRanges: true, chunked: true},
		{name: "below_threshold", payload: small, acceptRanges: true},
		{name: "range_rejected_416", payload: large, acceptRanges: true, rejectStatus: http.StatusRequestedRangeNotSatisfiable, wantRangeTried: true},
		{name: "range_ignored_200", payload: large, acceptRanges: true, wantRangeTried: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var rangeReqs atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("Range") != "" {
					rangeReqs.Add(1)
					if tc.rejectStatus != 0 {
						http.Error(w, "rejected", tc.rejectStatus)
						return
					}
				}
				if tc.acceptRanges {
					w.Header().Set("Accept-Ranges", "bytes")
				}
				if !tc.chunked {
					w.Header().Set("Content-Length", fmt.Sprintf("%d", len(tc.payload)))
				}
				w.WriteHeader(http.StatusOK)
				if tc.chunked {
					w.(http.Flusher).Flush()
				}
				_, _ = w.Write(tc.payload)
			}))
			defer srv.Close()

			store, err := blobstore.NewLocal(t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			im := New(store, srv.URL)
			im.rangeThreshold = 2 * chunkSize
			im.rangeChunkSize = chunkSize
			im.rangeConcurrency = 4

			sha := shaHex(tc.payload)
			if _, err := im.EnsureBlob(t.Context(), sha, srv.URL+"/file.bin"); err != nil {
				t.Fatal(err)
			}
			n, err := im.Wait(t.Context(), sha)
			if err != nil {
				t.Fatalf("Wait: %v", err)
			}
			if n != int64(len(tc.payload)) {
				t.Fatalf("imported %d bytes, want %d", n, len(tc.payload))
			}
			if got := rangeReqs.Load() > 0; got != tc.wantRangeTried {
				t.Errorf("range requests sent = %d, wantRangeTried = %v", rangeReqs.Load(), tc.wantRangeTried)
			}
			if got := readStoredBlob(t, store, sha); !bytes.Equal(got, tc.payload) {
				t.Errorf("stored bytes differ from payload")
			}
		})
	}
}

func TestFetchRangeChunkFailureCancelsSiblings(t *testing.T) {
	const chunkSize = 4 << 10
	payload := makePattern(4 * chunkSize)
	sha := shaHex(payload)

	var (
		slowStarted   = make(chan struct{})
		slowCancelled = make(chan struct{})
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get("Range") {
		case fmt.Sprintf("bytes=%d-%d", chunkSize, 2*chunkSize-1):
			close(slowStarted)
			<-r.Context().Done()
			close(slowCancelled)
			return
		case fmt.Sprintf("bytes=%d-%d", 2*chunkSize, 3*chunkSize-1):
			select {
			case <-slowStarted:
			case <-r.Context().Done():
				return
			}
			http.Error(w, "chunk failed", http.StatusInternalServerError)
			return
		}
		http.ServeContent(w, r, "weights.safetensors", time.Time{}, bytes.NewReader(payload))
	}))
	defer srv.Close()

	store, err := blobstore.NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	im := New(store, srv.URL)
	im.rangeThreshold = 2 * chunkSize
	im.rangeChunkSize = chunkSize
	im.rangeConcurrency = 3

	if _, err := im.EnsureBlob(t.Context(), sha, srv.URL+"/weights.safetensors"); err != nil {
		t.Fatal(err)
	}
	_, err = im.Wait(t.Context(), sha)
	if err == nil || !strings.Contains(err.Error(), "500") {
		t.Fatalf("Wait err = %v, want 500 error", err)
	}
	select {
	case <-slowCancelled:
	case <-time.After(5 * time.Second):
		t.Fatal("in-flight sibling range request was not cancelled after chunk error")
	}
	if st, _, err := im.Stat(t.Context(), sha); err != nil || st != Absent {
		t.Errorf("Stat after failure = (%v, %v), want (Absent, nil)", st, err)
	}
}

func TestValidContentRange(t *testing.T) {
	for header, want := range map[string]bool{
		"bytes 0-9/100": true,
		"BYTES 0-9/100": true,
		"Bytes 0-9/*":   true,
		"items 0-9/100": false,
		"bytes 0-8/100": false,
		"bytes 0-9/101": false,
		"bytes0-9/100":  false,
		"":              false,
	} {
		if got := validContentRange(header, 0, 9, 100); got != want {
			t.Errorf("validContentRange(%q) = %v, want %v", header, got, want)
		}
	}
}
