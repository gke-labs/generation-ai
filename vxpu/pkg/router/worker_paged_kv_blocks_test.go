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
	"slices"
	"testing"
)

func TestPagedKVBlockAllocator_LifecycleAndPacking(t *testing.T) {
	if _, err := NewPagedKVBlockAllocator(0, 16); err == nil {
		t.Fatal("expected error for numBlocks=0")
	}
	if _, err := NewPagedKVBlockAllocator(4, 0); err == nil {
		t.Fatal("expected error for pageSize=0")
	}
	alloc, err := NewPagedKVBlockAllocator(4, 16)
	if err != nil {
		t.Fatalf("NewPagedKVBlockAllocator: %v", err)
	}

	bA, copies, err := alloc.Allocate("a", 10)
	if err != nil || len(copies) != 0 || !slices.Equal(bA, []int32{0}) {
		t.Fatalf("Allocate(a, 10) = (%v, %v, %v), want ([0], nil, nil)", bA, copies, err)
	}
	bA[0] = 99 // Mutating caller's copy must not corrupt allocator state.
	if bA, copies, err = alloc.Allocate("a", 16); err != nil || len(copies) != 0 || !slices.Equal(bA, []int32{0}) {
		t.Fatalf("Allocate(a, 16) = (%v, %v, %v), want ([0], nil, nil)", bA, copies, err)
	}
	if bB, _, err := alloc.Allocate("b", 32); err != nil || !slices.Equal(bB, []int32{1, 2}) || alloc.FreeBlocks() != 1 {
		t.Fatalf("Allocate(b, 32) = (%v, %v), free=%d", bB, err, alloc.FreeBlocks())
	}

	// Exhaustion rolls back without leaking blocks or creating a partial entry.
	if _, _, err := alloc.Allocate("a", 48); !errors.Is(err, ErrPagedKVOutOfBlocks) {
		t.Fatalf("Allocate(a, 48) err = %v, want ErrPagedKVOutOfBlocks", err)
	}
	if _, _, err := alloc.Allocate("c", 32); !errors.Is(err, ErrPagedKVOutOfBlocks) {
		t.Fatalf("Allocate(c, 32) err = %v, want ErrPagedKVOutOfBlocks", err)
	}
	if gotA, ok := alloc.Blocks("a"); !ok || !slices.Equal(gotA, []int32{0}) || alloc.FreeBlocks() != 1 {
		t.Fatalf("after rollback: a=%v free=%d", gotA, alloc.FreeBlocks())
	}
	if _, ok := alloc.Blocks("c"); ok {
		t.Fatal("failed Allocate should not register sequence c")
	}

	// Pack [B, maxBlocks] padded with -1 and reject invalid table parameters.
	if table, err := alloc.PackBlockTable([]string{"a", "b"}, 3); err != nil || !slices.Equal(table, []int32{0, -1, -1, 1, 2, -1}) {
		t.Fatalf("PackBlockTable = (%v, %v), want [0 -1 -1 1 2 -1]", table, err)
	}
	if _, err := alloc.PackBlockTable([]string{"b"}, 1); err == nil {
		t.Fatal("expected error when sequence exceeds maxBlocks")
	}
	if _, err := alloc.PackBlockTable([]string{"missing"}, 2); err == nil {
		t.Fatal("expected error for unknown sequence")
	}

	// Freeing releases blocks for reuse and ignores duplicate frees.
	alloc.Free("b")
	alloc.Free("b")
	if bC, _, err := alloc.Allocate("c", 48); err != nil || len(bC) != 3 || alloc.FreeBlocks() != 0 {
		t.Fatalf("Allocate(c, 48) = (%v, %v), free=%d", bC, err, alloc.FreeBlocks())
	}
	alloc.Free("a")
	alloc.Free("c")
	if alloc.FreeBlocks() != 4 {
		t.Fatalf("FreeBlocks after freeing all = %d, want 4", alloc.FreeBlocks())
	}
}

func TestPagedKVBlockAllocator_PrefixSharingAndCopyOnWrite(t *testing.T) {
	alloc, err := NewPagedKVBlockAllocator(5, 16)
	if err != nil {
		t.Fatalf("NewPagedKVBlockAllocator: %v", err)
	}

	// Full-block shared system prompt forks without CoW when children advance.
	if _, _, err := alloc.Allocate("sys", 16); err != nil {
		t.Fatalf("Allocate(sys, 16): %v", err)
	}
	if err := alloc.Fork("sys", "req1"); err != nil {
		t.Fatalf("Fork(sys, req1): %v", err)
	}
	if err := alloc.Fork("sys", "req1"); err == nil {
		t.Fatal("expected error for duplicate Fork destination")
	}
	if bReq1, copies, err := alloc.Allocate("req1", 20); err != nil || len(copies) != 0 || !slices.Equal(bReq1, []int32{0, 1}) {
		t.Fatalf("Allocate(req1, 20) = (%v, %v, %v), want ([0 1], nil, nil)", bReq1, copies, err)
	}

	// Forking a partial-block sequence shares block 1; growth triggers atomic CoW.
	if err := alloc.Fork("req1", "req2"); err != nil {
		t.Fatalf("Fork(req1, req2): %v", err)
	}
	if alloc.RefCount(0) != 3 || alloc.RefCount(1) != 2 || alloc.FreeBlocks() != 3 {
		t.Fatalf("refs=(%d, %d) free=%d, want (3, 2) free=3", alloc.RefCount(0), alloc.RefCount(1), alloc.FreeBlocks())
	}
	if _, _, err := alloc.Allocate("req2", 80); !errors.Is(err, ErrPagedKVOutOfBlocks) {
		t.Fatalf("Allocate(req2, 80) err = %v, want ErrPagedKVOutOfBlocks", err)
	}
	if gotR2, _ := alloc.Blocks("req2"); !slices.Equal(gotR2, []int32{0, 1}) || alloc.RefCount(1) != 2 || alloc.FreeBlocks() != 3 {
		t.Fatalf("after CoW rollback: req2=%v ref1=%d free=%d", gotR2, alloc.RefCount(1), alloc.FreeBlocks())
	}
	wantCopy := []PagedKVBlockCopy{{Src: 1, Dst: 2}}
	if bReq2, copies, err := alloc.Allocate("req2", 21); err != nil || !slices.Equal(bReq2, []int32{0, 2}) || !slices.Equal(copies, wantCopy) {
		t.Fatalf("Allocate(req2, 21) = (%v, %v, %v), want ([0 2], %v, nil)", bReq2, copies, err, wantCopy)
	}
	if _, copies, err := alloc.Allocate("req1", 22); err != nil || len(copies) != 0 {
		t.Fatalf("Allocate(req1, 22) = (%v, %v), want no CoW after req2 split", copies, err)
	}
	if table, err := alloc.PackBlockTable([]string{"sys", "req1", "req2"}, 2); err != nil || !slices.Equal(table, []int32{0, -1, 0, 1, 0, 2}) {
		t.Fatalf("PackBlockTable shared batch = (%v, %v), want [0 -1 0 1 0 2]", table, err)
	}

	// Shared block 0 stays live until the last referencing sequence frees it.
	alloc.Free("sys")
	alloc.Free("req1")
	if alloc.RefCount(0) != 1 || alloc.RefCount(1) != 0 || alloc.FreeBlocks() != 3 {
		t.Fatalf("after Free(sys, req1): ref0=%d ref1=%d free=%d", alloc.RefCount(0), alloc.RefCount(1), alloc.FreeBlocks())
	}
	alloc.Free("req2")
	if alloc.RefCount(0) != 0 || alloc.FreeBlocks() != 5 {
		t.Fatalf("after freeing all: ref0=%d free=%d, want 0 and 5", alloc.RefCount(0), alloc.FreeBlocks())
	}
}
