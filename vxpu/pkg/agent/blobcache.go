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

package agent

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"k8s.io/klog/v2"
)

// defaultBlobFreeHeadroomPercent is the minimum percentage of filesystem
// capacity kept free on BlobDir, leaving a buffer above kubelet's 10%
// nodefs.available eviction threshold.
const defaultBlobFreeHeadroomPercent = 15

// blobState tracks in-flight pins and LRU access order for one staged blob.
type blobState struct {
	// pins is the number of active requests or processes holding this blob.
	pins int
	// lastUsed is the monotonic sequence number of the most recent hit or download.
	lastUsed uint64
}

// blobCache coordinates pinning, recency tracking, space reservations, and
// LRU eviction for staged blobs in BlobDir. Its zero value is ready to use.
type blobCache struct {
	// mu serializes pin updates, recency updates, space reservations, renames, and eviction.
	mu sync.Mutex
	// entries maps blob sha256 to its pin count and last-used sequence number.
	entries map[string]*blobState
	// active holds in-flight blob download reservations.
	active map[*blobReservation]struct{}
	// accessSeq monotonically increments on each cache hit or completed download.
	accessSeq uint64
}

type stagedBlobEntry struct {
	// name is the blob's sha256 filename.
	name string
	// size is the blob file size in bytes.
	size int64
	// modTime is the file's modification time on disk.
	modTime time.Time
	// lastUsed is the in-memory recency sequence number, or 0 if not accessed in this run.
	lastUsed uint64
}

type byteCounter atomic.Int64

func (c *byteCounter) Write(p []byte) (int, error) {
	(*atomic.Int64)(c).Add(int64(len(p)))
	return len(p), nil
}

// blobReservation tracks reserved and written bytes for one in-flight download.
type blobReservation struct {
	// server is the owning agent server.
	server *Server
	// sha is the sha256 of the downloading blob.
	sha string
	// reserved is the byte budget held for this download.
	reserved int64
	// written counts bytes already written to this download's temporary file on disk.
	written byteCounter
	// done reports whether the reservation has been committed or released.
	done bool
}

// pin increments the pin count for each sha in shas and returns an idempotent
// function that releases those pins.
func (c *blobCache) pin(shas []string) func() {
	if len(shas) == 0 {
		return func() {}
	}
	pinned := append([]string(nil), shas...)

	c.mu.Lock()
	if c.entries == nil {
		c.entries = make(map[string]*blobState)
	}
	for _, sha := range pinned {
		e := c.entries[sha]
		if e == nil {
			e = &blobState{}
			c.entries[sha] = e
		}
		e.pins++
	}
	c.mu.Unlock()

	var once sync.Once
	return func() {
		once.Do(func() {
			c.mu.Lock()
			for _, sha := range pinned {
				e := c.entries[sha]
				if e == nil {
					continue
				}
				e.pins--
				if e.pins <= 0 && e.lastUsed == 0 {
					delete(c.entries, sha)
				}
			}
			c.mu.Unlock()
		})
	}
}

func (c *blobCache) touchLocked(sha string) {
	if c.entries == nil {
		c.entries = make(map[string]*blobState)
	}
	c.accessSeq++
	e := c.entries[sha]
	if e == nil {
		e = &blobState{}
		c.entries[sha] = e
	}
	e.lastUsed = c.accessSeq
}

// inFlightLocked sums reserved and still-unwritten bytes across all active
// downloads except exclude, capping each download's written progress at its
// own reservation so chunked downloads cannot mask another download's writes.
func (c *blobCache) inFlightLocked(exclude *blobReservation) (reserved, unwritten int64) {
	for r := range c.active {
		if r == exclude {
			continue
		}
		reserved += r.reserved
		unwritten += max(int64(0), r.reserved-(*atomic.Int64)(&r.written).Load())
	}
	return reserved, unwritten
}

func (s *Server) blobFreeHeadroomPercent() int {
	if s.BlobFreeHeadroomPercent <= 0 {
		return defaultBlobFreeHeadroomPercent
	}
	return min(s.BlobFreeHeadroomPercent, 100)
}

func (s *Server) blobFSUsage(dir string) (availBytes, totalBytes int64, err error) {
	if s.BlobFSUsage != nil {
		return s.BlobFSUsage(dir)
	}
	return defaultBlobFSUsage(dir)
}

func (s *Server) touchBlob(ctx context.Context, path, sha string) {
	s.blobCache.mu.Lock()
	s.blobCache.touchLocked(sha)
	s.blobCache.mu.Unlock()
	now := time.Now()
	if err := os.Chtimes(path, now, now); err != nil && !errors.Is(err, os.ErrNotExist) {
		klog.FromContext(ctx).V(2).Info("updating staged blob mtime", "blob", sha, "error", err)
	}
}

// reserveBlobSpace evicts unpinned blobs as needed and reserves size bytes
// for an incoming download of sha. If size cannot fit within MaxBlobCacheBytes
// and the filesystem free-space headroom even after evicting all unpinned
// blobs, reserveBlobSpace returns ResourceExhausted.
func (s *Server) reserveBlobSpace(ctx context.Context, blobDir, sha string, size int64) (*blobReservation, error) {
	size = max(int64(0), size)
	c := &s.blobCache
	c.mu.Lock()
	defer c.mu.Unlock()

	if err := s.makeSpaceLocked(ctx, blobDir, sha, size, size, nil); err != nil {
		return nil, err
	}
	res := &blobReservation{server: s, sha: sha, reserved: size}
	if c.active == nil {
		c.active = make(map[*blobReservation]struct{})
	}
	c.active[res] = struct{}{}
	return res, nil
}

// expand ensures an already-written temporary file of actualSize bytes fits
// when actualSize exceeds the initially reserved size, such as when the
// upstream response omits Content-Length.
func (r *blobReservation) expand(ctx context.Context, blobDir string, actualSize int64) error {
	if actualSize <= r.reserved {
		return nil
	}
	c := &r.server.blobCache
	c.mu.Lock()
	defer c.mu.Unlock()

	if err := r.server.makeSpaceLocked(ctx, blobDir, r.sha, actualSize, 0, r); err != nil {
		return err
	}
	r.reserved = actualSize
	return nil
}

// commit runs place under the cache lock so renaming the blob into BlobDir,
// releasing the reservation, and recording recency happen atomically.
func (r *blobReservation) commit(place func() error) error {
	c := &r.server.blobCache
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := place(); err != nil {
		return err
	}
	delete(c.active, r)
	r.done = true
	c.touchLocked(r.sha)
	return nil
}

// release cancels the reservation on download failure without updating recency.
func (r *blobReservation) release() {
	if r == nil {
		return
	}
	c := &r.server.blobCache
	c.mu.Lock()
	if !r.done {
		delete(c.active, r)
		r.done = true
	}
	c.mu.Unlock()
}

func (s *Server) makeSpaceLocked(ctx context.Context, blobDir, sha string, additionalCache, additionalDisk int64, self *blobReservation) error {
	blobs, stagedBytes, err := scanBlobDir(blobDir)
	if err != nil {
		return status.Errorf(codes.Internal, "scanning blob directory %s: %v", blobDir, err)
	}
	availBytes, totalBytes, err := s.blobFSUsage(blobDir)
	if err != nil {
		return status.Errorf(codes.Internal, "checking free space for %s: %v", blobDir, err)
	}

	minFreeBytes := freeHeadroomBytes(totalBytes, s.blobFreeHeadroomPercent())
	otherReserved, otherUnwritten := s.blobCache.inFlightLocked(self)

	var byteCapDeficit int64
	if s.MaxBlobCacheBytes > 0 {
		byteCapDeficit = max(int64(0), stagedBytes+otherReserved+additionalCache-s.MaxBlobCacheBytes)
	}
	headroomDeficit := max(int64(0), minFreeBytes-(availBytes-otherUnwritten-additionalDisk))

	needToFree := max(byteCapDeficit, headroomDeficit)
	if needToFree <= 0 {
		return nil
	}

	freed := s.evictUnpinnedLocked(ctx, blobDir, blobs, needToFree)
	if freed >= needToFree {
		return nil
	}
	if byteCapDeficit >= headroomDeficit && s.MaxBlobCacheBytes > 0 {
		return status.Errorf(
			codes.ResourceExhausted,
			"blob %s (%d bytes) exceeds blob cache cap (%d bytes) after evicting all unpinned blobs (%d bytes staged, %d bytes in flight)",
			sha, additionalCache, s.MaxBlobCacheBytes, stagedBytes-freed, otherReserved,
		)
	}
	return status.Errorf(
		codes.ResourceExhausted,
		"blob %s (%d bytes) does not fit within filesystem free-space headroom on %s (%d bytes available after eviction, %d bytes required free out of %d total)",
		sha, additionalCache, blobDir, availBytes+freed-otherUnwritten, minFreeBytes, totalBytes,
	)
}

func (s *Server) evictUnpinnedLocked(ctx context.Context, blobDir string, blobs []stagedBlobEntry, needToFree int64) int64 {
	candidates := make([]stagedBlobEntry, 0, len(blobs))
	for _, b := range blobs {
		if st := s.blobCache.entries[b.name]; st != nil {
			if st.pins > 0 {
				continue
			}
			b.lastUsed = st.lastUsed
		}
		candidates = append(candidates, b)
	}
	sort.Slice(candidates, func(i, j int) bool {
		a, b := candidates[i], candidates[j]
		if (a.lastUsed == 0) != (b.lastUsed == 0) {
			return a.lastUsed == 0
		}
		if a.lastUsed != b.lastUsed {
			return a.lastUsed < b.lastUsed
		}
		if !a.modTime.Equal(b.modTime) {
			return a.modTime.Before(b.modTime)
		}
		return a.name < b.name
	})

	log := klog.FromContext(ctx)
	var freed int64
	for _, victim := range candidates {
		if freed >= needToFree {
			break
		}
		if err := os.Remove(filepath.Join(blobDir, victim.name)); err != nil {
			if errors.Is(err, os.ErrNotExist) {
				delete(s.blobCache.entries, victim.name)
				continue
			}
			log.Error(err, "Removing evicted staged blob", "blob", victim.name)
			continue
		}
		delete(s.blobCache.entries, victim.name)
		freed += victim.size
		log.Info("Evicted staged blob", "blob", victim.name, "size", victim.size)
	}
	return freed
}

func scanBlobDir(blobDir string) ([]stagedBlobEntry, int64, error) {
	entries, err := os.ReadDir(blobDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, 0, nil
		}
		return nil, 0, err
	}
	var (
		blobs       []stagedBlobEntry
		stagedBytes int64
	)
	for _, entry := range entries {
		if !entry.Type().IsRegular() || !sha256Pattern.MatchString(entry.Name()) {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			continue
		}
		blobs = append(blobs, stagedBlobEntry{name: entry.Name(), size: info.Size(), modTime: info.ModTime()})
		stagedBytes += info.Size()
	}
	return blobs, stagedBytes, nil
}

func freeHeadroomBytes(totalBytes int64, percent int) int64 {
	if totalBytes <= 0 || percent <= 0 {
		return 0
	}
	if percent >= 100 {
		return totalBytes
	}
	p := int64(percent)
	return (totalBytes/100)*p + ((totalBytes%100)*p+99)/100
}

func defaultBlobFSUsage(dir string) (availBytes, totalBytes int64, err error) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(dir, &st); err != nil {
		return 0, 0, err
	}
	if st.Bsize <= 0 {
		return 0, 0, fmt.Errorf("invalid filesystem block size %d", st.Bsize)
	}
	bsize := uint64(st.Bsize)
	return clampMulUint64(uint64(st.Bavail), bsize), clampMulUint64(uint64(st.Blocks), bsize), nil
}

func clampMulUint64(a, b uint64) int64 {
	if a == 0 || b == 0 {
		return 0
	}
	if a > math.MaxInt64/b {
		return math.MaxInt64
	}
	return int64(a * b)
}
