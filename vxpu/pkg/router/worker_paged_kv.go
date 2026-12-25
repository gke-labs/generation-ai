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
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// routerInternalStreamSyncID is a reserved StreamSync request ID used by the
// router to drain queued TensorStream frames before reading or syncing paged KV
// tensors via unary worker RPCs. Client StreamSync frames carrying this ID are
// rejected by TensorStream.
const routerInternalStreamSyncID uint64 = math.MaxUint64

type pagedKVGroup struct {
	// batchSize, sMax, pageSize, and maxBlocks describe the cache geometry owned by this group.
	batchSize, sMax, pageSize, maxBlocks int64
	// blockTableHandle is the worker handle for the [B, maxBlocks] int32 block table.
	blockTableHandle uint64
	// livePools counts client KV handles currently bound to this group.
	livePools int
}

type pagedKVPoolEntry struct {
	// poolHandle is the worker tensor handle for the paged KV pool.
	poolHandle uint64
	// shape is the [numBlocks, H_kv, pageSize, D] shape of poolHandle.
	shape []int64
	// group is the shared block allocator and block table owning this pool.
	group *pagedKVGroup
}

type pagedKVSession struct {
	// mu serializes per-session paged KV bindings, syncs, and cleanup.
	mu sync.Mutex
	// functions maps worker function handles to their paged KV plans.
	functions map[uint64]*pagedKVFunctionPlan
	// pools maps client contiguous KV handles to worker paged pool entries.
	pools map[uint64]pagedKVPoolEntry
}

// pagedKVManager tracks opt-in paged KV function plans, physical block
// allocators, and contiguous-to-paged pool bindings per session.
type pagedKVManager struct {
	// mu guards sessions and is never held across worker RPCs.
	mu sync.Mutex
	// sessions maps active session IDs to their per-session paged KV state.
	sessions map[string]*pagedKVSession
}

func (m *pagedKVManager) registerFunction(sessionID string, handle uint64, plan *pagedKVFunctionPlan) {
	if plan == nil {
		return
	}
	m.mu.Lock()
	if m.sessions == nil {
		m.sessions = make(map[string]*pagedKVSession)
	}
	sess := m.sessions[sessionID]
	if sess == nil {
		sess = &pagedKVSession{
			functions: make(map[uint64]*pagedKVFunctionPlan),
			pools:     make(map[uint64]pagedKVPoolEntry),
		}
		m.sessions[sessionID] = sess
	}
	m.mu.Unlock()
	sess.mu.Lock()
	sess.functions[handle] = plan
	sess.mu.Unlock()
}

func (m *pagedKVManager) getSession(sessionID string) *pagedKVSession {
	m.mu.Lock()
	sess := m.sessions[sessionID]
	m.mu.Unlock()
	return sess
}

func (m *pagedKVManager) forgetFunctions(sessionID string, handles []uint64) {
	sess := m.getSession(sessionID)
	if sess == nil || len(handles) == 0 {
		return
	}
	sess.mu.Lock()
	for _, h := range handles {
		delete(sess.functions, h)
	}
	sess.mu.Unlock()
}

func (m *pagedKVManager) forgetSession(sessionID string) {
	m.mu.Lock()
	delete(m.sessions, sessionID)
	m.mu.Unlock()
}

func (m *pagedKVManager) forgetSessionPrefix(prefix string) {
	m.mu.Lock()
	for id := range m.sessions {
		if strings.HasPrefix(id, prefix) {
			delete(m.sessions, id)
		}
	}
	m.mu.Unlock()
}

// extraHandlesForFree returns the worker pool and block_table handles that must
// be freed alongside clientHandles. When commit is false it leaves session
// state unchanged so callers can commit only after an RPC succeeds.
func (m *pagedKVManager) extraHandlesForFree(sessionID string, clientHandles []uint64, commit bool) []uint64 {
	sess := m.getSession(sessionID)
	if sess == nil || len(clientHandles) == 0 {
		return nil
	}
	sess.mu.Lock()
	defer sess.mu.Unlock()

	var extra []uint64
	seen := make(map[uint64]bool, len(clientHandles))
	dropped := make(map[*pagedKVGroup]int)
	for _, h := range clientHandles {
		if seen[h] {
			continue
		}
		entry, ok := sess.pools[h]
		if !ok {
			continue
		}
		seen[h] = true
		extra = append(extra, entry.poolHandle)
		dropped[entry.group]++
		if commit {
			delete(sess.pools, h)
			entry.group.livePools--
		}
		if (commit && entry.group.livePools == 0) || (!commit && entry.group.livePools-dropped[entry.group] == 0) {
			extra = append(extra, entry.group.blockTableHandle)
		}
	}
	return extra
}

// translateCall substitutes contiguous client KV handles with paged pool handles
// and appends the [B, max_blocks] int32 block_table handle when fnHandle was
// rewritten by rewritePagedKV. When drainFn is non-nil it is invoked before
// allocating and syncing new pools so queued stream writes are visible.
func (m *pagedKVManager) translateCall(
	ctx context.Context,
	sessionID string,
	rs resolvedWorkerSession,
	fnHandle uint64,
	clientInputs []uint64,
	drainFn func() error,
) ([]uint64, bool, error) {
	sess := m.getSession(sessionID)
	if sess == nil {
		return clientInputs, false, nil
	}
	sess.mu.Lock()
	defer sess.mu.Unlock()

	plan := sess.functions[fnHandle]
	if plan == nil {
		return clientInputs, false, nil
	}
	group, allMapped, err := resolvePagedKVGroup(sess, fnHandle, plan, clientInputs)
	if err != nil {
		return nil, false, err
	}
	if !allMapped {
		if drainFn != nil {
			if err := drainFn(); err != nil {
				return nil, false, err
			}
		}
		if group != nil {
			if err := materializeGroupLocked(ctx, sessionID, rs, sess, group); err != nil {
				return nil, false, err
			}
		}
		if group, err = bindPagedKVPoolsLocked(ctx, sessionID, rs, sess, plan, clientInputs); err != nil {
			return nil, false, err
		}
	}

	out := make([]uint64, len(clientInputs)+1)
	copy(out, clientInputs)
	for _, kv := range plan.slots {
		out[kv.slot] = sess.pools[clientInputs[kv.slot]].poolHandle
	}
	out[len(clientInputs)] = group.blockTableHandle
	return out, true, nil
}

func resolvePagedKVGroup(sess *pagedKVSession, fnHandle uint64, plan *pagedKVFunctionPlan, inputs []uint64) (*pagedKVGroup, bool, error) {
	if len(inputs) != int(plan.origNumInputs) {
		return nil, false, status.Errorf(codes.InvalidArgument, "paged KV function %d expects %d inputs, got %d", fnHandle, plan.origNumInputs, len(inputs))
	}
	var group *pagedKVGroup
	mapped := 0
	seen := make(map[uint64]bool, len(plan.slots))
	for _, kv := range plan.slots {
		ch := inputs[kv.slot]
		if seen[ch] {
			return nil, false, status.Errorf(codes.InvalidArgument, "paged KV function %d received aliased KV handle %d", fnHandle, ch)
		}
		seen[ch] = true
		if entry, ok := sess.pools[ch]; ok {
			mapped++
			if group == nil {
				group = entry.group
			} else if group != entry.group {
				return nil, false, status.Errorf(codes.InvalidArgument, "paged KV function %d mixed handles from different KV cache groups", fnHandle)
			}
		}
	}
	if group != nil && (group.batchSize != plan.batchSize || group.sMax != plan.sMax || group.pageSize != plan.pageSize) {
		return nil, false, status.Errorf(codes.InvalidArgument, "paged KV geometry mismatch for function %d", fnHandle)
	}
	return group, mapped == len(plan.slots), nil
}

func buildPagedKVAllocOps(plan *pagedKVFunctionPlan) []*pb.BatchOp {
	ops := make([]*pb.BatchOp, 0, 1+len(plan.slots))
	ops = append(ops, &pb.BatchOp{
		Op:   "aten.arange.default",
		Args: []*pb.OpArg{intValArg(plan.sMax)},
		Kwargs: []*pb.NamedOpArg{
			{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: "int64"}}},
			{Name: "device", Value: &pb.OpArg{Kind: &pb.OpArg_DeviceVal{DeviceVal: ""}}},
		},
	})
	for _, kv := range plan.slots {
		ops = append(ops, &pb.BatchOp{
			Op:   "aten.zeros.default",
			Args: []*pb.OpArg{intListArg(kv.shape...)},
			Kwargs: []*pb.NamedOpArg{
				{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: kv.dtype}}},
				{Name: "device", Value: &pb.OpArg{Kind: &pb.OpArg_DeviceVal{DeviceVal: ""}}},
			},
		})
	}
	return ops
}

// bindPagedKVPoolsLocked allocates a block table and paged pools for plan and
// copies each client contiguous KV tensor into its paged pool via
// vxpu.paged_kv_write.default so prior eager or non-rewritten writes survive.
func bindPagedKVPoolsLocked(ctx context.Context, sessionID string, rs resolvedWorkerSession, sess *pagedKVSession, plan *pagedKVFunctionPlan, inputs []uint64) (*pagedKVGroup, error) {
	group, err := allocatePagedKVGroup(ctx, rs, plan)
	if err != nil {
		return nil, err
	}
	created := []uint64{group.blockTableHandle}
	rollback := func() { freeWorkerHandlesBestEffort(ctx, sessionID, rs, created) }

	allocOps := buildPagedKVAllocOps(plan)
	allocResp, err := rs.client.RunOps(ctx, &pb.RunOpsRequest{SessionId: rs.backendSessionID, Ops: allocOps})
	if err != nil {
		rollback()
		return nil, err
	}
	if len(allocResp.GetResults()) != len(allocOps) {
		rollback()
		return nil, status.Errorf(codes.Internal, "allocate paged KV pools returned %d results, want %d", len(allocResp.GetResults()), len(allocOps))
	}
	posHandle := allocResp.GetResults()[0].GetTensor().GetHandle()
	created = append(created, posHandle)
	poolHandles := make([]uint64, len(plan.slots))
	for i := range plan.slots {
		h := allocResp.GetResults()[1+i].GetTensor().GetHandle()
		if h == 0 {
			rollback()
			return nil, status.Errorf(codes.Internal, "allocate paged KV pool returned empty tensor handle")
		}
		poolHandles[i] = h
		created = append(created, h)
	}

	syncOps := make([]*pb.BatchOp, 0, len(plan.slots)/2)
	for i := 0; i+1 < len(plan.slots); i += 2 {
		syncOps = append(syncOps, &pb.BatchOp{
			Op: pagedKVWriteWorkerOp,
			Args: []*pb.OpArg{
				tensorHandleArg(inputs[plan.slots[i].slot]),
				tensorHandleArg(inputs[plan.slots[i+1].slot]),
				tensorHandleArg(poolHandles[i]),
				tensorHandleArg(poolHandles[i+1]),
				tensorHandleArg(group.blockTableHandle),
				tensorHandleArg(posHandle),
			},
		})
	}
	if _, err := rs.client.RunOps(ctx, &pb.RunOpsRequest{
		SessionId:   rs.backendSessionID,
		Ops:         syncOps,
		FreeHandles: []uint64{posHandle},
	}); err != nil {
		rollback()
		return nil, err
	}
	for i, kv := range plan.slots {
		sess.pools[inputs[kv.slot]] = pagedKVPoolEntry{poolHandle: poolHandles[i], shape: kv.shape, group: group}
		group.livePools++
	}
	return group, nil
}

func allocatePagedKVGroup(ctx context.Context, rs resolvedWorkerSession, plan *pagedKVFunctionPlan) (*pagedKVGroup, error) {
	alloc, err := NewPagedKVBlockAllocator(int(plan.batchSize*plan.maxBlocks), int(plan.pageSize))
	if err != nil {
		return nil, status.Errorf(codes.Internal, "create paged KV block allocator: %v", err)
	}
	seqIDs := make([]string, plan.batchSize)
	for b := range plan.batchSize {
		seqIDs[b] = fmt.Sprintf("seq-%d", b)
	}
	for blk := int64(1); blk <= plan.maxBlocks; blk++ {
		tokens := int(min(blk*plan.pageSize, plan.sMax))
		for _, sid := range seqIDs {
			if _, _, err := alloc.Allocate(sid, tokens); err != nil {
				return nil, status.Errorf(codes.ResourceExhausted, "allocate paged KV blocks: %v", err)
			}
		}
	}
	table, err := alloc.PackBlockTable(seqIDs, int(plan.maxBlocks))
	if err != nil {
		return nil, status.Errorf(codes.Internal, "pack paged KV block table: %v", err)
	}
	data := make([]byte, len(table)*4)
	for i, blk := range table {
		binary.LittleEndian.PutUint32(data[i*4:], uint32(blk))
	}
	resp, err := rs.client.PutTensor(ctx, &pb.PutTensorRequest{
		SessionId: rs.backendSessionID,
		Shape:     []int64{plan.batchSize, plan.maxBlocks},
		Dtype:     "int32",
		Data:      data,
	})
	if err != nil {
		return nil, err
	}
	return &pagedKVGroup{
		batchSize:        plan.batchSize,
		sMax:             plan.sMax,
		pageSize:         plan.pageSize,
		maxBlocks:        plan.maxBlocks,
		blockTableHandle: resp.GetTensor().GetHandle(),
	}, nil
}

// materializeHandles copies any tracked paged KV pools referenced by handles
// back into their contiguous client tensors and releases those pools before a
// non-rewritten op, GetTensor, or non-paged function reads or mutates them.
func (m *pagedKVManager) materializeHandles(ctx context.Context, sessionID string, rs resolvedWorkerSession, handles []uint64, drainFn func() error) error {
	sess := m.getSession(sessionID)
	if sess == nil || len(handles) == 0 {
		return nil
	}
	sess.mu.Lock()
	defer sess.mu.Unlock()
	if len(sess.pools) == 0 {
		return nil
	}
	var groups []*pagedKVGroup
	seen := make(map[*pagedKVGroup]bool)
	for _, h := range handles {
		if entry, ok := sess.pools[h]; ok && !seen[entry.group] {
			seen[entry.group] = true
			groups = append(groups, entry.group)
		}
	}
	if len(groups) == 0 {
		return nil
	}
	if drainFn != nil {
		if err := drainFn(); err != nil {
			return err
		}
	}
	for _, g := range groups {
		if err := materializeGroupLocked(ctx, sessionID, rs, sess, g); err != nil {
			return err
		}
	}
	return nil
}

func materializeGroupLocked(ctx context.Context, sessionID string, rs resolvedWorkerSession, sess *pagedKVSession, group *pagedKVGroup) error {
	flatBT, err := runPagedKVOp(ctx, rs, "aten.reshape.default", []*pb.OpArg{
		tensorHandleArg(group.blockTableHandle), intListArg(-1),
	})
	if err != nil {
		return err
	}
	defer freeWorkerHandlesBestEffort(ctx, sessionID, rs, []uint64{flatBT})

	var toRelease []uint64
	var clientKeys []uint64
	for ch, entry := range sess.pools {
		if entry.group != group {
			continue
		}
		if err := syncPagedPoolToContiguous(ctx, sessionID, rs, ch, entry, flatBT); err != nil {
			return err
		}
		clientKeys = append(clientKeys, ch)
		toRelease = append(toRelease, entry.poolHandle)
	}
	for _, ch := range clientKeys {
		delete(sess.pools, ch)
	}
	group.livePools = 0
	toRelease = append(toRelease, group.blockTableHandle)
	freeWorkerHandlesBestEffort(ctx, sessionID, rs, toRelease)
	return nil
}

func syncPagedPoolToContiguous(ctx context.Context, sessionID string, rs resolvedWorkerSession, dst uint64, entry pagedKVPoolEntry, flatBT uint64) error {
	g := entry.group
	hkv, headDim := entry.shape[1], entry.shape[3]
	steps := []struct {
		op   string
		args func(prev uint64) []*pb.OpArg
	}{
		{"aten.index_select.default", func(uint64) []*pb.OpArg {
			return []*pb.OpArg{tensorHandleArg(entry.poolHandle), intValArg(0), tensorHandleArg(flatBT)}
		}},
		{"aten.reshape.default", func(p uint64) []*pb.OpArg {
			return []*pb.OpArg{tensorHandleArg(p), intListArg(g.batchSize, g.maxBlocks, hkv, g.pageSize, headDim)}
		}},
		{"aten.permute.default", func(p uint64) []*pb.OpArg {
			return []*pb.OpArg{tensorHandleArg(p), intListArg(0, 2, 1, 3, 4)}
		}},
		{"aten.reshape.default", func(p uint64) []*pb.OpArg {
			return []*pb.OpArg{tensorHandleArg(p), intListArg(g.batchSize, hkv, g.maxBlocks*g.pageSize, headDim)}
		}},
		{"aten.slice.Tensor", func(p uint64) []*pb.OpArg {
			return []*pb.OpArg{tensorHandleArg(p), intValArg(2), intValArg(0), intValArg(g.sMax), intValArg(1)}
		}},
		{"aten.copy_.default", func(p uint64) []*pb.OpArg {
			return []*pb.OpArg{tensorHandleArg(dst), tensorHandleArg(p)}
		}},
	}
	var prev uint64
	temps := make([]uint64, 0, len(steps))
	defer func() { freeWorkerHandlesBestEffort(ctx, sessionID, rs, temps) }()
	for _, st := range steps {
		next, err := runPagedKVOp(ctx, rs, st.op, st.args(prev))
		if err != nil {
			return err
		}
		temps = append(temps, next)
		prev = next
	}
	return nil
}

func runPagedKVOp(ctx context.Context, rs resolvedWorkerSession, op string, args []*pb.OpArg) (uint64, error) {
	resp, err := rs.client.RunOp(ctx, &pb.RunOpRequest{
		SessionId: rs.backendSessionID,
		Op:        op,
		Args:      args,
	})
	if err != nil {
		return 0, err
	}
	h := resp.GetResult().GetTensor().GetHandle()
	if h == 0 {
		return 0, status.Errorf(codes.Internal, "paged KV helper op %s returned empty tensor", op)
	}
	return h, nil
}

func freeWorkerHandlesBestEffort(ctx context.Context, sessionID string, rs resolvedWorkerSession, handles []uint64) {
	if len(handles) == 0 {
		return
	}
	freeCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), workerDiagnosticTimeout)
	defer cancel()
	if _, err := rs.client.FreeTensors(freeCtx, &pb.FreeTensorsRequest{
		SessionId: rs.backendSessionID,
		Handles:   handles,
	}); err != nil {
		klog.FromContext(ctx).V(1).Info("Failed to free paged KV worker handles", "session_id", sessionID, "err", err)
	}
}

func tensorHandleArg(h uint64) *pb.OpArg {
	return &pb.OpArg{Kind: &pb.OpArg_TensorHandle{TensorHandle: h}}
}
func intValArg(v int64) *pb.OpArg { return &pb.OpArg{Kind: &pb.OpArg_IntVal{IntVal: v}} }
func intListArg(vals ...int64) *pb.OpArg {
	items := make([]*pb.OpArg, len(vals))
	for i, v := range vals {
		items[i] = intValArg(v)
	}
	return &pb.OpArg{Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{Items: items}}}
}

func collectOpArgHandles(args []*pb.OpArg, kwargs []*pb.NamedOpArg, dst *[]uint64) {
	var visit func(*pb.OpArg)
	visit = func(a *pb.OpArg) {
		switch k := a.GetKind().(type) {
		case *pb.OpArg_TensorHandle:
			*dst = append(*dst, k.TensorHandle)
		case *pb.OpArg_SequenceVal:
			for _, item := range k.SequenceVal.GetItems() {
				visit(item)
			}
		}
	}
	for _, a := range args {
		visit(a)
	}
	for _, kw := range kwargs {
		visit(kw.GetValue())
	}
}

func collectBatchOpsHandles(ops []*pb.BatchOp) (refs, frees []uint64) {
	for _, op := range ops {
		collectOpArgHandles(op.GetArgs(), op.GetKwargs(), &refs)
		frees = append(frees, op.GetFreeHandles()...)
	}
	return refs, frees
}

// preparePagedKVUnary materializes any tracked paged KV handles referenced by a
// unary RPC and appends extra worker pool/block_table handles to the forwarded
// request's free list. The returned commit callback releases those tracked
// entries from router state after the RPC succeeds and frees any remaining
// handles (such as a block table released by concurrent frees).
func (s *Server) preparePagedKVUnary(ctx context.Context, sessionID string, refs, frees []uint64, appendExtra func([]uint64)) (func(), error) {
	if s.pagedKV.getSession(sessionID) == nil {
		return nil, nil
	}
	if len(refs) > 0 {
		rs, err := s.resolveWorkerSession(ctx, sessionID)
		if err != nil {
			return nil, err
		}
		if err := s.pagedKV.materializeHandles(ctx, sessionID, rs, refs, nil); err != nil {
			return nil, err
		}
	}
	if len(frees) == 0 {
		return nil, nil
	}
	peeked := s.pagedKV.extraHandlesForFree(sessionID, frees, false)
	if len(peeked) > 0 {
		appendExtra(peeked)
	}
	return func() {
		committed := s.pagedKV.extraHandlesForFree(sessionID, frees, true)
		var remaining []uint64
		for _, h := range committed {
			if !slices.Contains(peeked, h) {
				remaining = append(remaining, h)
			}
		}
		if len(remaining) == 0 {
			return
		}
		rs, err := s.resolveWorkerSession(ctx, sessionID)
		if err != nil {
			klog.FromContext(ctx).V(1).Info("Failed to resolve session for remaining paged KV cleanup", "session_id", sessionID, "err", err)
			return
		}
		freeWorkerHandlesBestEffort(ctx, sessionID, rs, remaining)
	}, nil
}

// preparePagedKVStreamFrame translates paged KV CallFunction frames,
// materializes pools before non-paged frames access tracked handles, and
// appends freed pool/block_table handles to all stream free lists.
func (s *Server) preparePagedKVStreamFrame(ctx context.Context, sessionID string, rs resolvedWorkerSession, req *pb.StreamRequest, drainFn func() error) (*pb.StreamRequest, error) {
	if s.pagedKV.getSession(sessionID) == nil {
		return req, nil
	}
	cloned := false
	cloneOnce := func() {
		if !cloned {
			req = proto.CloneOf(req)
			cloned = true
		}
	}
	switch f := req.GetFrame().(type) {
	case *pb.StreamRequest_CallFunction:
		call := f.CallFunction
		translated, ok, err := s.pagedKV.translateCall(ctx, sessionID, rs, call.GetFunctionHandle(), call.GetInputHandles(), drainFn)
		if err != nil {
			return nil, err
		}
		if ok {
			cloneOnce()
			req.GetCallFunction().InputHandles = translated
		} else if err := s.pagedKV.materializeHandles(ctx, sessionID, rs, call.GetInputHandles(), drainFn); err != nil {
			return nil, err
		}
		if extra := s.pagedKV.extraHandlesForFree(sessionID, call.GetFreeHandles(), true); len(extra) > 0 {
			cloneOnce()
			req.GetCallFunction().FreeHandles = append(req.GetCallFunction().FreeHandles, extra...)
		}
	case *pb.StreamRequest_FreeHandles:
		if extra := s.pagedKV.extraHandlesForFree(sessionID, f.FreeHandles.GetHandles(), true); len(extra) > 0 {
			cloneOnce()
			req.GetFreeHandles().Handles = append(req.GetFreeHandles().Handles, extra...)
		}
	case *pb.StreamRequest_GetTensor:
		if err := s.pagedKV.materializeHandles(ctx, sessionID, rs, []uint64{f.GetTensor.GetHandle()}, drainFn); err != nil {
			return nil, err
		}
	case *pb.StreamRequest_RunOp:
		var refs []uint64
		collectOpArgHandles(f.RunOp.GetArgs(), f.RunOp.GetKwargs(), &refs)
		if err := s.pagedKV.materializeHandles(ctx, sessionID, rs, refs, drainFn); err != nil {
			return nil, err
		}
		if extra := s.pagedKV.extraHandlesForFree(sessionID, f.RunOp.GetFreeHandles(), true); len(extra) > 0 {
			cloneOnce()
			req.GetRunOp().FreeHandles = append(req.GetRunOp().FreeHandles, extra...)
		}
	case *pb.StreamRequest_RunOpsBatch:
		return s.preparePagedKVStreamBatch(ctx, sessionID, rs, req, drainFn)
	}
	return req, nil
}

func (s *Server) preparePagedKVStreamBatch(ctx context.Context, sessionID string, rs resolvedWorkerSession, req *pb.StreamRequest, drainFn func() error) (*pb.StreamRequest, error) {
	batch := req.GetRunOpsBatch()
	var refs []uint64
	for _, op := range batch.GetOps() {
		collectOpArgHandles(op.GetArgs(), op.GetKwargs(), &refs)
	}
	if err := s.pagedKV.materializeHandles(ctx, sessionID, rs, refs, drainFn); err != nil {
		return nil, err
	}
	cloned := false
	cloneOnce := func() {
		if !cloned {
			req = proto.CloneOf(req)
			cloned = true
		}
	}
	for i, op := range batch.GetOps() {
		if extra := s.pagedKV.extraHandlesForFree(sessionID, op.GetFreeHandles(), true); len(extra) > 0 {
			cloneOnce()
			req.GetRunOpsBatch().Ops[i].FreeHandles = append(req.GetRunOpsBatch().Ops[i].FreeHandles, extra...)
		}
	}
	if extra := s.pagedKV.extraHandlesForFree(sessionID, batch.GetFreeHandles(), true); len(extra) > 0 {
		cloneOnce()
		req.GetRunOpsBatch().FreeHandles = append(req.GetRunOpsBatch().FreeHandles, extra...)
	}
	return req, nil
}
