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

package router

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
)

// PagedKVPadBlock fills unused block-table slots past a sequence's allocated pages.
const PagedKVPadBlock int32 = -1

// ErrPagedKVOutOfBlocks reports that the physical KV page pool lacks free blocks.
var ErrPagedKVOutOfBlocks = errors.New("paged KV block pool exhausted")

// PagedKVBlockCopy describes a physical KV page copy required before a sequence
// writes new tokens into a shared trailing page.
type PagedKVBlockCopy struct {
	// Src is the shared physical block ID holding existing prefix KV entries.
	Src int32
	// Dst is the newly allocated private physical block ID receiving the copy.
	Dst int32
}

type pagedKVSeq struct {
	// blocks holds physical page IDs in logical block order.
	blocks []int32
	// length is the sequence token count covered by blocks.
	length int
}

// PagedKVBlockAllocator manages a fixed pool of physical KV pages across
// concurrent sequences with reference-counted prefix sharing and copy-on-write.
type PagedKVBlockAllocator struct {
	// mu serializes updates across free, refs, and seqs.
	mu sync.Mutex
	// pageSize is the number of tokens stored in each physical KV page.
	pageSize int
	// free is a stack of unallocated physical block IDs.
	free []int32
	// refs tracks active sequence references per physical block ID.
	refs []int
	// seqs maps each active sequence ID to its logical-to-physical block table.
	seqs map[string]*pagedKVSeq
}

// NewPagedKVBlockAllocator creates a pool of numBlocks physical KV pages of size pageSize.
func NewPagedKVBlockAllocator(numBlocks, pageSize int) (*PagedKVBlockAllocator, error) {
	if numBlocks <= 0 || numBlocks > math.MaxInt32 || pageSize <= 0 {
		return nil, fmt.Errorf("paged KV allocator requires positive numBlocks (<= %d) and pageSize, got numBlocks=%d pageSize=%d", math.MaxInt32, numBlocks, pageSize)
	}
	free := make([]int32, numBlocks)
	for i := range numBlocks {
		free[i] = int32(numBlocks - 1 - i)
	}
	return &PagedKVBlockAllocator{pageSize: pageSize, free: free, refs: make([]int, numBlocks), seqs: make(map[string]*pagedKVSeq)}, nil
}

// Allocate grows seqID's block table to cover seqLen tokens and returns its
// physical block IDs plus any copy-on-write page copy needed before writing
// new tokens. It leaves allocator state unchanged on error.
func (a *PagedKVBlockAllocator) Allocate(seqID string, seqLen int) ([]int32, []PagedKVBlockCopy, error) {
	if seqID == "" || seqLen < 0 {
		return nil, nil, fmt.Errorf("invalid allocate arguments: seqID=%q seqLen=%d", seqID, seqLen)
	}
	a.mu.Lock()
	defer a.mu.Unlock()

	seq := a.seqs[seqID]
	curLen, curBlocks, needsCoW := 0, 0, false
	if seq != nil {
		curLen, curBlocks = seq.length, len(seq.blocks)
		needsCoW = seqLen > curLen && curLen%a.pageSize != 0 && curBlocks > 0 && a.refs[seq.blocks[curBlocks-1]] > 1
	}
	needBlocks := 0
	if seqLen > 0 {
		needBlocks = (seqLen-1)/a.pageSize + 1
	}
	addBlocks := max(0, needBlocks-curBlocks)
	needFree := addBlocks
	if needsCoW {
		needFree++
	}
	if needFree > len(a.free) {
		return nil, nil, fmt.Errorf("%w: seq %q needs %d block(s), %d of %d free", ErrPagedKVOutOfBlocks, seqID, needFree, len(a.free), len(a.refs))
	}
	if seq == nil {
		seq = &pagedKVSeq{}
		a.seqs[seqID] = seq
	}
	var copies []PagedKVBlockCopy
	if needsCoW {
		last := len(seq.blocks) - 1
		src, dst := seq.blocks[last], a.popBlock()
		a.refs[src]--
		seq.blocks[last] = dst
		copies = []PagedKVBlockCopy{{Src: src, Dst: dst}}
	}
	for range addBlocks {
		seq.blocks = append(seq.blocks, a.popBlock())
	}
	seq.length = max(seq.length, seqLen)
	return slices.Clone(seq.blocks), copies, nil
}

// Fork creates dstSeqID sharing all physical blocks of srcSeqID and increments
// each shared block's reference count.
func (a *PagedKVBlockAllocator) Fork(srcSeqID, dstSeqID string) error {
	if dstSeqID == "" {
		return fmt.Errorf("destination sequence ID must be non-empty")
	}
	a.mu.Lock()
	defer a.mu.Unlock()

	src, ok := a.seqs[srcSeqID]
	if !ok {
		return fmt.Errorf("unknown source sequence %q", srcSeqID)
	}
	if _, exists := a.seqs[dstSeqID]; exists {
		return fmt.Errorf("destination sequence %q already exists", dstSeqID)
	}
	for _, b := range src.blocks {
		a.refs[b]++
	}
	a.seqs[dstSeqID] = &pagedKVSeq{blocks: slices.Clone(src.blocks), length: src.length}
	return nil
}

// Free releases seqID's block references and returns any block whose reference
// count reaches zero back to the free pool. Freeing an unknown sequence is a no-op.
func (a *PagedKVBlockAllocator) Free(seqID string) {
	a.mu.Lock()
	defer a.mu.Unlock()

	seq, ok := a.seqs[seqID]
	if !ok {
		return
	}
	delete(a.seqs, seqID)
	for i := len(seq.blocks) - 1; i >= 0; i-- {
		b := seq.blocks[i]
		a.refs[b]--
		if a.refs[b] == 0 {
			a.free = append(a.free, b)
		}
	}
}

// PackBlockTable builds a row-major [len(seqIDs), maxBlocks] int32 block table
// padded with PagedKVPadBlock (-1) for vxpu::paged_kv_write and
// vxpu::paged_gqa_attention.
func (a *PagedKVBlockAllocator) PackBlockTable(seqIDs []string, maxBlocks int) ([]int32, error) {
	if maxBlocks <= 0 || (len(seqIDs) > 0 && len(seqIDs) > math.MaxInt/maxBlocks) {
		return nil, fmt.Errorf("invalid block table dimensions: batch=%d maxBlocks=%d", len(seqIDs), maxBlocks)
	}
	a.mu.Lock()
	defer a.mu.Unlock()

	table := make([]int32, len(seqIDs)*maxBlocks)
	for i := range table {
		table[i] = PagedKVPadBlock
	}
	for row, seqID := range seqIDs {
		seq, ok := a.seqs[seqID]
		if !ok {
			return nil, fmt.Errorf("unknown sequence %q", seqID)
		}
		if len(seq.blocks) > maxBlocks {
			return nil, fmt.Errorf("sequence %q uses %d blocks, exceeds maxBlocks %d", seqID, len(seq.blocks), maxBlocks)
		}
		copy(table[row*maxBlocks:], seq.blocks)
	}
	return table, nil
}

// Blocks returns a copy of seqID's physical block table and whether seqID exists.
func (a *PagedKVBlockAllocator) Blocks(seqID string) ([]int32, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	seq, ok := a.seqs[seqID]
	if !ok {
		return nil, false
	}
	return slices.Clone(seq.blocks), true
}

// FreeBlocks returns the number of currently unallocated physical blocks.
func (a *PagedKVBlockAllocator) FreeBlocks() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.free)
}

// RefCount returns the active reference count for a physical block ID.
func (a *PagedKVBlockAllocator) RefCount(block int32) int {
	a.mu.Lock()
	defer a.mu.Unlock()
	if block < 0 || int(block) >= len(a.refs) {
		return 0
	}
	return a.refs[block]
}

func (a *PagedKVBlockAllocator) popBlock() int32 {
	last := len(a.free) - 1
	b := a.free[last]
	a.free = a.free[:last]
	a.refs[b] = 1
	return b
}
