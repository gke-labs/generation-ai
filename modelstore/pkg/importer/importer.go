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

// Package importer brings files into the blob store from the Hugging
// Face Hub (or any URL) without the bytes passing through a client:
// modelstore streams them itself, verifying the sha256 on the way.
package importer

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gke-labs/generation-ai/modelstore/pkg/blobstore"
	"k8s.io/klog/v2"
)

// Importer streams blobs into a Store, de-duplicating concurrent
// requests for the same blob.
type Importer struct {
	store      blobstore.Store
	hfEndpoint string
	hfToken    string
	client     *http.Client
	// concurrency is the maximum number of files ImportRepo downloads at once.
	concurrency int
	// rangeConcurrency is the maximum number of concurrent HTTP Range requests
	// used for a single large file.
	rangeConcurrency int
	// rangeChunkSize is the byte size of each HTTP Range request.
	rangeChunkSize int64
	// rangeThreshold is the minimum Content-Length required to download a file
	// with concurrent HTTP Range requests.
	rangeThreshold int64

	mu     sync.Mutex
	jobs   map[string]*job    // by sha
	failed map[string]failure // last failed import by sha, for failureTTL
}

const (
	// defaultImportConcurrency is the maximum number of files ImportRepo
	// downloads at once.
	defaultImportConcurrency = 8
	// defaultRangeConcurrency is the maximum number of concurrent HTTP Range
	// requests per large file.
	defaultRangeConcurrency = 8
	// defaultRangeChunkSize is the byte size of each HTTP Range chunk.
	defaultRangeChunkSize = 8 << 20
	// defaultRangeThreshold is the minimum Content-Length required to split a
	// file across concurrent HTTP Range requests.
	defaultRangeThreshold = 16 << 20
)

type job struct {
	url  string
	done chan struct{}
	err  error
	n    int64
}

// failure remembers why an import failed, so the next request for the
// same blob from the same url is answered with the reason instead of
// starting the same download again.
type failure struct {
	url string
	err error
	at  time.Time
}

const failureTTL = 10 * time.Minute

// ErrRecentFailure wraps the error of an import that failed within
// failureTTL when the same blob is requested from the same url again.
var ErrRecentFailure = errors.New("a recent import of this blob from this url failed")

// New creates an Importer. hfEndpoint is the Hub base URL (default
// https://huggingface.co); the HF_TOKEN environment variable, when set,
// is sent to it for gated repositories.
func New(store blobstore.Store, hfEndpoint string) *Importer {
	if hfEndpoint == "" {
		hfEndpoint = "https://huggingface.co"
	}
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.ResponseHeaderTimeout = 60 * time.Second
	// Disable HTTP/2 so concurrent file and range workers open separate TCP
	// connections instead of multiplexing onto a single HTTP/2 stream. Leave
	// MaxConnsPerHost unset so open initial GETs cannot starve range workers
	// dialing the same host.
	transport.ForceAttemptHTTP2 = false
	transport.TLSNextProto = make(map[string]func(authority string, c *tls.Conn) http.RoundTripper)
	maxIdleConns := defaultImportConcurrency * defaultRangeConcurrency * 2
	transport.MaxIdleConns = maxIdleConns
	transport.MaxIdleConnsPerHost = maxIdleConns
	return &Importer{
		store:      store,
		hfEndpoint: strings.TrimSuffix(hfEndpoint, "/"),
		hfToken:    os.Getenv("HF_TOKEN"),
		// No overall timeout (multi-GB downloads); a stalled body is
		// caught by the per-job progress watchdog in fetch.
		client:           &http.Client{Transport: transport},
		concurrency:      defaultImportConcurrency,
		rangeConcurrency: defaultRangeConcurrency,
		rangeChunkSize:   defaultRangeChunkSize,
		rangeThreshold:   defaultRangeThreshold,
		jobs:             map[string]*job{},
	}
}

// StallTimeout is how long a download may go without delivering a byte
// before its job is cancelled and reported failed.
var StallTimeout = 5 * time.Minute

// ErrBadSource marks a URL modelstore refuses to fetch (a client error).
var ErrBadSource = errors.New("bad source")

// CheckSource says whether modelstore will fetch srcURL: only https
// URLs on the configured Hub host. The import endpoints are reachable
// by anything in the cluster, and this pod holds the bucket
// credentials, so it is not a general-purpose fetcher.
func (im *Importer) CheckSource(srcURL string) error {
	u, err := url.Parse(srcURL)
	if err != nil {
		return fmt.Errorf("%w: invalid url %q: %v", ErrBadSource, srcURL, err)
	}
	h, err := url.Parse(im.hfEndpoint)
	if err != nil {
		return fmt.Errorf("invalid hf endpoint %q: %w", im.hfEndpoint, err)
	}
	if u.Scheme != h.Scheme || u.Host != h.Host {
		return fmt.Errorf("%w: refusing to fetch %q, imports come from %s only", ErrBadSource, srcURL, im.hfEndpoint)
	}
	return nil
}

// Status of a blob: Present with its size, InFlight, or Absent.
type Status int

const (
	Absent Status = iota
	InFlight
	Present
)

// Stat reports whether a blob is present, being imported, or absent.
func (im *Importer) Stat(ctx context.Context, sha string) (Status, int64, error) {
	if size, err := im.store.Stat(ctx, sha); err == nil {
		return Present, size, nil
	} else if !errors.Is(err, blobstore.ErrNotFound) {
		return Absent, 0, err
	}
	im.mu.Lock()
	_, running := im.jobs[sha]
	im.mu.Unlock()
	if running {
		return InFlight, 0, nil
	}
	return Absent, 0, nil
}

// EnsureBlob makes sure blob sha is in the store, fetching it from
// srcURL if needed. It returns as soon as the blob is present or its
// import has started; Wait blocks for completion. Idempotent: a second
// call for a blob in flight joins the existing import.
func (im *Importer) EnsureBlob(ctx context.Context, sha, srcURL string) (Status, error) {
	if !blobstore.ValidSHA(sha) {
		return Absent, fmt.Errorf("invalid sha256 %q", sha)
	}
	st, _, err := im.Stat(ctx, sha)
	if err != nil || st != Absent {
		return st, err
	}
	if err := im.CheckSource(srcURL); err != nil {
		return Absent, err
	}
	im.mu.Lock()
	if _, running := im.jobs[sha]; running {
		im.mu.Unlock()
		return InFlight, nil
	}
	if f, ok := im.failed[sha]; ok && f.url == srcURL && time.Since(f.at) < failureTTL {
		im.mu.Unlock()
		return Absent, fmt.Errorf("%w: %v", ErrRecentFailure, f.err)
	}
	j := &job{url: srcURL, done: make(chan struct{})}
	im.jobs[sha] = j
	im.mu.Unlock()
	go im.run(sha, srcURL, j)
	return InFlight, nil
}

// WaitFor is Wait for a caller that asked for srcURL. An import keyed
// by digest alone could be in flight from another caller's url; if that
// one fails, this caller's url is tried once rather than inheriting a
// failure it never asked for.
func (im *Importer) WaitFor(ctx context.Context, sha, srcURL string) (int64, error) {
	im.mu.Lock()
	j, running := im.jobs[sha]
	im.mu.Unlock()
	n, err := im.Wait(ctx, sha)
	if err == nil || !running || j.url == srcURL || ctx.Err() != nil {
		return n, err
	}
	if _, err := im.EnsureBlob(ctx, sha, srcURL); err != nil {
		return 0, err
	}
	return im.Wait(ctx, sha)
}

// Wait blocks until the import of sha (if any) finishes and returns
// its error. Present blobs return immediately.
func (im *Importer) Wait(ctx context.Context, sha string) (int64, error) {
	im.mu.Lock()
	j, running := im.jobs[sha]
	im.mu.Unlock()
	if !running {
		size, err := im.store.Stat(ctx, sha)
		return size, err
	}
	select {
	case <-j.done:
		return j.n, j.err
	case <-ctx.Done():
		return 0, ctx.Err()
	}
}

func (im *Importer) run(sha, srcURL string, j *job) {
	// The import outlives the request that started it: a dropped client
	// must not abort a 50 GB download that a retry would only restart.
	// It is cancelled only by its own stall watchdog (see fetch).
	ctx := context.Background()
	log := klog.FromContext(ctx).WithValues("sha", sha, "url", srcURL)
	start := time.Now()
	_, n, err := im.fetch(ctx, sha, srcURL)
	j.n, j.err = n, err
	if err != nil {
		log.Error(err, "import failed", "bytes", n)
	} else {
		log.Info("imported blob", "bytes", n, "seconds", int(time.Since(start).Seconds()))
	}
	im.mu.Lock()
	delete(im.jobs, sha)
	if err != nil {
		if im.failed == nil {
			im.failed = map[string]failure{}
		}
		im.failed[sha] = failure{url: srcURL, err: err, at: time.Now()}
	} else {
		delete(im.failed, sha)
	}
	im.mu.Unlock()
	close(j.done)
}

// fetch streams srcURL into the store as blob sha ("" names it by
// content). When the upstream advertises byte ranges and a Content-Length
// above rangeThreshold, fetch downloads chunks with concurrent HTTP Range
// requests and reorders them sequentially within a bounded memory window.
// A download that delivers no byte for StallTimeout is cancelled, so a
// silent peer cannot pin a job forever.
func (im *Importer) fetch(ctx context.Context, sha, srcURL string) (string, int64, error) {
	if err := im.CheckSource(srcURL); err != nil {
		return "", 0, err
	}
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, srcURL, nil)
	if err != nil {
		return "", 0, err
	}
	if im.hfToken != "" {
		req.Header.Set("Authorization", "Bearer "+im.hfToken) // CheckSource: https on the Hub host only
	}
	resp, err := im.client.Do(req)
	if err != nil {
		return "", 0, fmt.Errorf("fetching %s: %w", srcURL, err)
	}
	respClosed := false
	closeResp := func() {
		if !respClosed {
			respClosed = true
			closeBody(ctx, resp, srcURL)
		}
	}
	defer closeResp()
	if resp.StatusCode != http.StatusOK {
		return "", 0, fmt.Errorf("fetching %s: %s", srcURL, resp.Status)
	}
	watchdog := newStallWatch(resp.Body, StallTimeout, func() {
		cancel(fmt.Errorf("no data for %s", StallTimeout))
	})
	defer watchdog.stop()

	var stream io.Reader = watchdog
	rr, ok, err := im.openRangeStream(ctx, srcURL, resp, watchdog.touch)
	if err != nil {
		return "", 0, err
	}
	if ok {
		defer rr.Close()
		closeResp()
		stream = rr
	} else {
		watchdog.touch()
	}

	got, n, err := im.store.Put(ctx, sha, stream)
	if err != nil {
		if cause := context.Cause(ctx); cause != nil && !errors.Is(cause, context.Canceled) {
			err = fmt.Errorf("%w (%v)", err, cause)
		}
		return got, n, fmt.Errorf("storing %s: %w", srcURL, err)
	}
	return got, n, nil
}

// errRangeRejected signals that the upstream ignored or rejected an HTTP Range
// request before range streaming began, so fetch can fall back to the single
// GET stream.
var errRangeRejected = errors.New("range request rejected")

func (im *Importer) openRangeStream(ctx context.Context, srcURL string, resp *http.Response, onProgress func()) (*rangeReader, bool, error) {
	threshold := im.rangeThreshold
	if threshold <= 0 {
		threshold = defaultRangeThreshold
	}
	chunkSize := im.rangeChunkSize
	if chunkSize <= 0 {
		chunkSize = defaultRangeChunkSize
	}
	workers := im.rangeConcurrency
	if workers <= 0 {
		workers = defaultRangeConcurrency
	}
	if workers <= 1 || resp.ContentLength < threshold || resp.ContentLength <= chunkSize || !acceptsByteRanges(resp.Header) {
		return nil, false, nil
	}

	targetURL := srcURL
	if resp.Request != nil && resp.Request.URL != nil {
		targetURL = resp.Request.URL.String()
	}
	rr := im.startRangeReader(ctx, targetURL, resp.ContentLength, chunkSize, workers, onProgress)
	data, err := rr.nextChunk()
	if err != nil {
		rr.Close()
		if errors.Is(err, errRangeRejected) {
			return nil, false, nil
		}
		if cause := context.Cause(ctx); cause != nil && !errors.Is(cause, context.Canceled) {
			err = fmt.Errorf("%w (%v)", err, cause)
		}
		return nil, false, fmt.Errorf("fetching %s: %w", srcURL, err)
	}
	rr.cur = data
	return rr, true, nil
}

func acceptsByteRanges(h http.Header) bool {
	for _, v := range h.Values("Accept-Ranges") {
		for _, tok := range strings.Split(v, ",") {
			if strings.EqualFold(strings.TrimSpace(tok), "bytes") {
				return true
			}
		}
	}
	return false
}

func isRangeRejection(code int) bool {
	switch code {
	case http.StatusOK, http.StatusBadRequest, http.StatusMethodNotAllowed,
		http.StatusRequestedRangeNotSatisfiable, http.StatusNotImplemented:
		return true
	}
	return false
}

func validContentRange(header string, start, end, total int64) bool {
	unit, rest, ok := strings.Cut(strings.TrimSpace(header), " ")
	if !ok || !strings.EqualFold(unit, "bytes") {
		return false
	}
	rangeSpec, sizeSpec, ok := strings.Cut(strings.TrimSpace(rest), "/")
	return ok && rangeSpec == fmt.Sprintf("%d-%d", start, end) &&
		(sizeSpec == "*" || sizeSpec == strconv.FormatInt(total, 10))
}

type chunkJob struct {
	idx int
	ch  chan chunkResult
}

type chunkResult struct {
	data []byte
	err  error
}

// rangeReader downloads a fixed-size HTTP resource using concurrent byte-range
// requests and exposes the bytes sequentially as an io.Reader. The buffered
// ordered channel bounds the number of chunks in flight or held in memory.
type rangeReader struct {
	im         *Importer
	url        string
	sendAuth   bool
	totalSize  int64
	chunkSize  int64
	onProgress func()

	ctx     context.Context
	cancel  context.CancelCauseFunc
	ordered chan chan chunkResult
	cur     []byte
	wg      sync.WaitGroup
}

func (im *Importer) startRangeReader(ctx context.Context, targetURL string, totalSize, chunkSize int64, workers int, onProgress func()) *rangeReader {
	totalChunks := int((totalSize-1)/chunkSize + 1)
	workers = min(workers, totalChunks)
	windowSize := min(workers*2, totalChunks)

	rctx, cancel := context.WithCancelCause(ctx)
	r := &rangeReader{
		im:         im,
		url:        targetURL,
		sendAuth:   im.hfToken != "" && im.CheckSource(targetURL) == nil,
		totalSize:  totalSize,
		chunkSize:  chunkSize,
		onProgress: onProgress,
		ctx:        rctx,
		cancel:     cancel,
		ordered:    make(chan chan chunkResult, windowSize),
	}
	jobs := make(chan chunkJob)

	r.wg.Add(1 + workers)
	go func() {
		defer r.wg.Done()
		defer close(jobs)
		defer close(r.ordered)
		for idx := range totalChunks {
			ch := make(chan chunkResult, 1)
			select {
			case r.ordered <- ch:
			case <-r.ctx.Done():
				return
			}
			select {
			case jobs <- chunkJob{idx: idx, ch: ch}:
			case <-r.ctx.Done():
				return
			}
		}
	}()
	for range workers {
		go func() {
			defer r.wg.Done()
			for job := range jobs {
				data, err := r.fetchChunk(job.idx)
				if err != nil {
					r.cancel(err)
					job.ch <- chunkResult{err: err}
					return
				}
				job.ch <- chunkResult{data: data}
			}
		}()
	}
	return r
}

func (r *rangeReader) fetchChunk(idx int) ([]byte, error) {
	start := int64(idx) * r.chunkSize
	end := min(start+r.chunkSize, r.totalSize) - 1
	wantLen := int(end - start + 1)

	req, err := http.NewRequestWithContext(r.ctx, http.MethodGet, r.url, nil)
	if err != nil {
		return nil, err
	}
	if r.sendAuth {
		req.Header.Set("Authorization", "Bearer "+r.im.hfToken)
	}
	req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", start, end))

	resp, err := r.im.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("fetching range %d-%d: %w", start, end, err)
	}
	defer closeBody(r.ctx, resp, r.url)

	if resp.StatusCode != http.StatusPartialContent {
		if isRangeRejection(resp.StatusCode) {
			return nil, fmt.Errorf("%w: %s", errRangeRejected, resp.Status)
		}
		return nil, fmt.Errorf("fetching range %d-%d: %s", start, end, resp.Status)
	}
	if !validContentRange(resp.Header.Get("Content-Range"), start, end, r.totalSize) {
		return nil, fmt.Errorf("%w: unexpected Content-Range %q for bytes %d-%d/%d",
			errRangeRejected, resp.Header.Get("Content-Range"), start, end, r.totalSize)
	}

	buf := make([]byte, wantLen)
	var body io.Reader = resp.Body
	if r.onProgress != nil {
		body = progressReader{r: resp.Body, onProgress: r.onProgress}
	}
	if _, err := io.ReadFull(body, buf); err != nil {
		return nil, fmt.Errorf("reading range %d-%d: %w", start, end, err)
	}
	// Read past the final byte so we reject oversized responses and let
	// net/http observe io.EOF for HTTP/1.1 keep-alive reuse.
	var extra [1]byte
	if n, err := resp.Body.Read(extra[:]); n > 0 {
		return nil, fmt.Errorf("reading range %d-%d: response exceeded %d bytes", start, end, wantLen)
	} else if err != nil && !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("reading range %d-%d: %w", start, end, err)
	}
	return buf, nil
}

func (r *rangeReader) nextChunk() ([]byte, error) {
	ch, ok := <-r.ordered
	if !ok {
		if r.ctx.Err() != nil {
			return nil, context.Cause(r.ctx)
		}
		return nil, io.EOF
	}
	select {
	case res := <-ch:
		if r.ctx.Err() != nil {
			return nil, context.Cause(r.ctx)
		}
		if res.err != nil {
			return nil, res.err
		}
		return res.data, nil
	case <-r.ctx.Done():
		return nil, context.Cause(r.ctx)
	}
}

func (r *rangeReader) Read(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	for len(r.cur) == 0 {
		data, err := r.nextChunk()
		if err != nil {
			return 0, err
		}
		r.cur = data
	}
	n := copy(p, r.cur)
	r.cur = r.cur[n:]
	if len(r.cur) == 0 {
		r.cur = nil
	}
	return n, nil
}

func (r *rangeReader) Close() {
	r.cancel(nil)
	r.wg.Wait()
}

type progressReader struct {
	r          io.Reader
	onProgress func()
}

func (p progressReader) Read(b []byte) (int, error) {
	n, err := p.r.Read(b)
	if n > 0 {
		p.onProgress()
	}
	return n, err
}

func closeBody(ctx context.Context, resp *http.Response, url string) {
	if err := resp.Body.Close(); err != nil {
		klog.FromContext(ctx).Error(err, "closing response body", "url", url)
	}
}

// stallWatch is a reader that calls onStall when the timeout elapses without
// activity. Each Read that delivers data and each touch call resets the timer.
type stallWatch struct {
	io.Reader
	mu      sync.Mutex
	timer   *time.Timer
	timeout time.Duration
	stopped bool
}

func newStallWatch(r io.Reader, timeout time.Duration, onStall func()) *stallWatch {
	w := &stallWatch{Reader: r, timeout: timeout}
	w.timer = time.AfterFunc(timeout, func() {
		w.mu.Lock()
		stopped := w.stopped
		w.mu.Unlock()
		if !stopped {
			onStall()
		}
	})
	return w
}

func (w *stallWatch) touch() {
	w.mu.Lock()
	if !w.stopped {
		w.timer.Reset(w.timeout)
	}
	w.mu.Unlock()
}

func (w *stallWatch) Read(p []byte) (int, error) {
	n, err := w.Reader.Read(p)
	if n > 0 {
		w.touch()
	}
	return n, err
}

func (w *stallWatch) stop() {
	w.mu.Lock()
	w.stopped = true
	w.timer.Stop()
	w.mu.Unlock()
}

// File is an imported file: its path in the repository, its sha256
// and its size.
type File struct {
	Path   string
	SHA256 string
	Size   int64
}

// HubFile is one file of a Hub repository at a commit.
type HubFile struct {
	Path   string
	SHA256 string // empty for files the Hub stores outside LFS
	Size   int64
	URL    string
}

// ListRepo resolves a Hub repository revision to its commit and files.
func (im *Importer) ListRepo(ctx context.Context, repo, revision string) (string, []HubFile, error) {
	if revision == "" {
		revision = "main"
	}
	api := im.hfEndpoint + "/api/models/" + escapePath(repo) + "/revision/" + url.PathEscape(revision) + "?blobs=true"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, api, nil)
	if err != nil {
		return "", nil, err
	}
	if im.hfToken != "" {
		req.Header.Set("Authorization", "Bearer "+im.hfToken)
	}
	resp, err := im.client.Do(req)
	if err != nil {
		return "", nil, fmt.Errorf("listing %s@%s: %w", repo, revision, err)
	}
	defer closeBody(ctx, resp, api)
	if resp.StatusCode != http.StatusOK {
		body, rerr := io.ReadAll(io.LimitReader(resp.Body, 4096))
		if rerr != nil {
			body = []byte("(unreadable body: " + rerr.Error() + ")")
		}
		return "", nil, fmt.Errorf("listing %s@%s: %s: %s", repo, revision, resp.Status, strings.TrimSpace(string(body)))
	}
	var info struct {
		SHA      string `json:"sha"`
		Siblings []struct {
			Rfilename string `json:"rfilename"`
			Size      int64  `json:"size"`
			LFS       *struct {
				SHA256 string `json:"sha256"`
				Size   int64  `json:"size"`
			} `json:"lfs"`
		} `json:"siblings"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&info); err != nil {
		return "", nil, fmt.Errorf("decoding listing of %s@%s: %w", repo, revision, err)
	}
	commit := info.SHA
	if commit == "" {
		commit = revision
	}
	var files []HubFile
	for _, s := range info.Siblings {
		f := HubFile{Path: s.Rfilename, Size: s.Size,
			URL: im.hfEndpoint + "/" + escapePath(repo) + "/resolve/" + url.PathEscape(commit) + "/" + escapePath(s.Rfilename)}
		if s.LFS != nil {
			f.SHA256, f.Size = s.LFS.SHA256, s.LFS.Size
		}
		files = append(files, f)
	}
	return commit, files, nil
}

// escapePath escapes each segment of a slash-separated path (a repo id
// or a file name), keeping the slashes: "#", "?" and "%" in a file name
// must not be read as URL syntax.
func escapePath(p string) string {
	parts := strings.Split(p, "/")
	for i, s := range parts {
		parts[i] = url.PathEscape(s)
	}
	return strings.Join(parts, "/")
}

// Progress is reported by ImportRepo after each file.
type Progress struct {
	FilesTotal, FilesImported int
	BytesImported             int64
}

// ImportRepo downloads every file of a Hub repository revision into the
// store and returns the imported files in the order ListRepo returns
// them. It downloads files concurrently with a bounded worker pool.
// ImportRepo fetches LFS files by their published sha256 and verifies
// the digest. It hashes non-LFS files, such as configs and tokenizers,
// as they stream. When report is non-nil, ImportRepo calls it serially
// after each file completes.
func (im *Importer) ImportRepo(ctx context.Context, repo, revision string, report func(Progress)) (string, []File, error) {
	commit, files, err := im.ListRepo(ctx, repo, revision)
	if err != nil {
		return "", nil, err
	}
	if len(files) == 0 {
		return commit, nil, nil
	}

	workers := im.concurrency
	if workers <= 0 {
		workers = defaultImportConcurrency
	}
	if workers > len(files) {
		workers = len(files)
	}

	workCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	out := make([]File, len(files))
	var (
		nextIdx  atomic.Int64
		progMu   sync.Mutex
		prog     = Progress{FilesTotal: len(files)}
		errMu    sync.Mutex
		firstErr error
		wg       sync.WaitGroup
	)
	recordErr := func(err error) {
		errMu.Lock()
		if firstErr == nil {
			firstErr = err
		}
		errMu.Unlock()
		cancel()
	}

	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			for {
				if workCtx.Err() != nil {
					return
				}
				i := int(nextIdx.Add(1) - 1)
				if i >= len(files) {
					return
				}
				file, n, err := im.importFile(workCtx, files[i])
				if err != nil {
					recordErr(err)
					return
				}
				out[i] = file
				progMu.Lock()
				if workCtx.Err() == nil {
					prog.BytesImported += n
					prog.FilesImported++
					if report != nil {
						report(prog)
					}
				}
				progMu.Unlock()
			}
		}()
	}
	wg.Wait()

	if firstErr != nil {
		return commit, nil, firstErr
	}
	if err := ctx.Err(); err != nil {
		return commit, nil, err
	}
	return commit, out, nil
}

func (im *Importer) importFile(ctx context.Context, f HubFile) (File, int64, error) {
	if err := ctx.Err(); err != nil {
		return File{}, 0, err
	}
	sha := f.SHA256
	var n int64
	if sha != "" {
		if _, err := im.EnsureBlob(ctx, sha, f.URL); err != nil {
			return File{}, 0, fmt.Errorf("%s: %w", f.Path, err)
		}
		var err error
		if n, err = im.WaitFor(ctx, sha, f.URL); err != nil {
			return File{}, 0, fmt.Errorf("%s: %w", f.Path, err)
		}
	} else {
		got, fetched, err := im.fetch(ctx, "", f.URL)
		if err != nil {
			return File{}, 0, fmt.Errorf("%s: %w", f.Path, err)
		}
		sha, n = got, fetched
	}
	size := f.Size
	if size == 0 {
		size = n
	}
	return File{Path: f.Path, SHA256: sha, Size: size}, n, nil
}
