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
	"fmt"
	"slices"
	"sync"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// TPRankSession identifies one backend TensorWorker rank bound to a
// TPSessionGroup.
type TPRankSession struct {
	// Client is the TensorWorker RPC client for this rank.
	Client pb.TensorWorkerClient
	// SessionID is the backend worker session ID on this rank.
	SessionID string
}

type tpFunction struct {
	// rankHandles holds each rank's backend function handle.
	rankHandles []uint64
	// shardHandles holds temporary per-rank sliced weight handles owned by this function.
	shardHandles [][]uint64
}

// TPSessionGroup coordinates a multi-rank tensor-parallel TensorWorker session
// behind one logical session ID.
type TPSessionGroup struct {
	// sessionID is the logical session ID exposed to clients.
	sessionID string
	// ranks holds the ordered backend rank sessions.
	ranks []TPRankSession
	// requireSharding causes DefineFunction to return an error instead of
	// falling back to replicated execution when a graph has no shardable TP blocks.
	requireSharding bool

	// mu guards tensorHandles, functions, and closed.
	mu sync.Mutex
	// tensorHandles maps each logical tensor handle to per-rank backend handles.
	tensorHandles map[uint64][]uint64
	// functions maps each logical function handle to its per-rank function and shard handles.
	functions map[uint64]*tpFunction
	// closed reports whether CloseSession has completed for this group.
	closed bool
}

// NewTPSessionGroup binds worldSize >= 2 backend TensorWorker rank sessions
// behind one logical session ID. When requireSharding is false, DefineFunction
// falls back to replicated execution if a graph has no shardable TP blocks.
func NewTPSessionGroup(sessionID string, ranks []TPRankSession, requireSharding bool) (*TPSessionGroup, error) {
	if sessionID == "" {
		return nil, status.Error(codes.InvalidArgument, "session_id is required")
	}
	if len(ranks) < 2 {
		return nil, status.Errorf(codes.InvalidArgument, "tp session requires at least 2 ranks, got %d", len(ranks))
	}
	for i, r := range ranks {
		if r.Client == nil || r.SessionID == "" {
			return nil, status.Errorf(codes.InvalidArgument, "tp rank %d requires client and session_id", i)
		}
	}
	return &TPSessionGroup{
		sessionID: sessionID, ranks: slices.Clone(ranks), requireSharding: requireSharding,
		tensorHandles: make(map[uint64][]uint64), functions: make(map[uint64]*tpFunction),
	}, nil
}

// SessionID returns the logical session ID for this group.
func (g *TPSessionGroup) SessionID() string { return g.sessionID }

// WorldSize returns the number of backend ranks in this group.
func (g *TPSessionGroup) WorldSize() int { return len(g.ranks) }

// RegisterTPSession registers a TPSessionGroup under its logical session ID so
// TensorWorker RPCs addressed to it fan out across all ranks.
func (s *Server) RegisterTPSession(group *TPSessionGroup) error {
	if group == nil {
		return status.Error(codes.InvalidArgument, "tp session group is required")
	}
	s.tpSessions.Put(group.sessionID, group)
	return nil
}

// PutTensor replicates a tensor upload across all ranks and tracks rank 0's
// handle as the logical handle.
func (g *TPSessionGroup) PutTensor(ctx context.Context, req *pb.PutTensorRequest) (*pb.PutTensorResponse, error) {
	if err := g.withOpenLock(func() {}); err != nil {
		return nil, err
	}
	resps, err := fanOutRanks(ctx, g.ranks, func(callCtx context.Context, _ int, rs TPRankSession) (*pb.PutTensorResponse, error) {
		rReq := proto.CloneOf(req)
		rReq.SessionId = rs.SessionID
		return rs.Client.PutTensor(callCtx, rReq)
	})
	if err != nil {
		g.freePartial(ctx, nil, mapSlice(resps, func(r *pb.PutTensorResponse) []uint64 {
			if h := r.GetTensor().GetHandle(); h != 0 {
				return []uint64{h}
			}
			return nil
		}))
		return nil, err
	}
	g.recordHandle(mapSlice(resps, func(r *pb.PutTensorResponse) uint64 { return r.GetTensor().GetHandle() }))
	return resps[0], nil
}

// GetTensor reads a tensor from rank 0 and applies piggybacked prefix ops or
// handle frees across sibling ranks.
func (g *TPSessionGroup) GetTensor(ctx context.Context, req *pb.GetTensorRequest) (*pb.GetTensorResponse, error) {
	var r0Req *pb.GetTensorRequest
	var siblingOps []*pb.RunOpsRequest
	if err := g.withOpenLock(func() {
		r0Req = proto.CloneOf(req)
		r0Req.SessionId, r0Req.Handle = g.ranks[0].SessionID, g.rankHandleLocked(req.GetHandle(), 0)
		r0Req.FreeHandles = g.mapHandlesLocked(req.GetFreeHandles(), 0)
		g.remapBatchOpsLocked(r0Req.GetPrefixOps(), 0)
		if len(req.GetPrefixOps()) > 0 || len(req.GetFreeHandles()) > 0 {
			siblingOps = make([]*pb.RunOpsRequest, len(g.ranks))
			for r := 1; r < len(g.ranks); r++ {
				sub := proto.CloneOf(&pb.RunOpsRequest{SessionId: g.ranks[r].SessionID, Ops: req.GetPrefixOps()})
				g.remapBatchOpsLocked(sub.GetOps(), r)
				sub.FreeHandles = g.mapHandlesLocked(req.GetFreeHandles(), r)
				siblingOps[r] = sub
			}
		}
	}); err != nil {
		return nil, err
	}
	if siblingOps == nil {
		return g.ranks[0].Client.GetTensor(ctx, r0Req)
	}
	resps, err := fanOutRanks(ctx, g.ranks, func(callCtx context.Context, r int, rs TPRankSession) (*pb.GetTensorResponse, error) {
		if r == 0 {
			return rs.Client.GetTensor(callCtx, r0Req)
		}
		if len(siblingOps[r].GetOps()) == 0 {
			_, e := rs.Client.FreeTensors(callCtx, &pb.FreeTensorsRequest{SessionId: rs.SessionID, Handles: siblingOps[r].GetFreeHandles()})
			return nil, e
		}
		_, e := rs.Client.RunOps(callCtx, siblingOps[r])
		return nil, e
	})
	if err != nil {
		return nil, err
	}
	g.dropHandles(req.GetFreeHandles(), req.GetPrefixOps())
	return resps[0], nil
}

// RunOp replicates an operator invocation across all ranks and tracks any
// returned tensor handle.
func (g *TPSessionGroup) RunOp(ctx context.Context, req *pb.RunOpRequest) (*pb.RunOpResponse, error) {
	rankReqs := make([]*pb.RunOpRequest, len(g.ranks))
	if err := g.withOpenLock(func() {
		for r, rs := range g.ranks {
			rReq := proto.CloneOf(req)
			rReq.SessionId, rReq.FreeHandles = rs.SessionID, g.mapHandlesLocked(req.GetFreeHandles(), r)
			g.remapOpArgsLocked(rReq.GetArgs(), r)
			for _, kw := range rReq.GetKwargs() {
				g.remapOpArgsLocked([]*pb.OpArg{kw.GetValue()}, r)
			}
			rankReqs[r] = rReq
		}
	}); err != nil {
		return nil, err
	}
	resps, err := fanOutRanks(ctx, g.ranks, func(callCtx context.Context, r int, rs TPRankSession) (*pb.RunOpResponse, error) {
		return rs.Client.RunOp(callCtx, rankReqs[r])
	})
	if err != nil {
		return nil, err
	}
	g.recordHandle(mapSlice(resps, func(r *pb.RunOpResponse) uint64 { return r.GetResult().GetTensor().GetHandle() }))
	g.dropHandles(req.GetFreeHandles(), nil)
	return resps[0], nil
}

// RunOps replicates a batched operator invocation across all ranks and tracks
// any returned tensor handles.
func (g *TPSessionGroup) RunOps(ctx context.Context, req *pb.RunOpsRequest) (*pb.RunOpsResponse, error) {
	rankReqs := make([]*pb.RunOpsRequest, len(g.ranks))
	if err := g.withOpenLock(func() {
		for r, rs := range g.ranks {
			rReq := proto.CloneOf(req)
			rReq.SessionId, rReq.FreeHandles = rs.SessionID, g.mapHandlesLocked(req.GetFreeHandles(), r)
			g.remapBatchOpsLocked(rReq.GetOps(), r)
			rankReqs[r] = rReq
		}
	}); err != nil {
		return nil, err
	}
	resps, err := fanOutRanks(ctx, g.ranks, func(callCtx context.Context, r int, rs TPRankSession) (*pb.RunOpsResponse, error) {
		return rs.Client.RunOps(callCtx, rankReqs[r])
	})
	if err != nil {
		return nil, err
	}
	for i := range resps[0].GetResults() {
		g.recordHandle(mapSlice(resps, func(r *pb.RunOpsResponse) uint64 {
			if i < len(r.GetResults()) {
				return r.GetResults()[i].GetTensor().GetHandle()
			}
			return 0
		}))
	}
	g.dropHandles(req.GetFreeHandles(), req.GetOps())
	return resps[0], nil
}

// FreeTensors releases tensor handles across all ranks.
func (g *TPSessionGroup) FreeTensors(ctx context.Context, req *pb.FreeTensorsRequest) (*pb.FreeTensorsResponse, error) {
	rankReqs := make([]*pb.FreeTensorsRequest, len(g.ranks))
	if err := g.withOpenLock(func() {
		for r, rs := range g.ranks {
			rankReqs[r] = &pb.FreeTensorsRequest{SessionId: rs.SessionID, Handles: g.mapHandlesLocked(req.GetHandles(), r)}
		}
	}); err != nil {
		return nil, err
	}
	resps, err := fanOutRanks(ctx, g.ranks, func(callCtx context.Context, r int, rs TPRankSession) (*pb.FreeTensorsResponse, error) {
		return rs.Client.FreeTensors(callCtx, rankReqs[r])
	})
	if err != nil {
		return nil, err
	}
	g.dropHandles(req.GetHandles(), nil)
	return resps[0], nil
}

// Sync synchronizes all backend rank sessions concurrently.
func (g *TPSessionGroup) Sync(ctx context.Context, req *pb.SyncRequest) (*pb.SyncResponse, error) {
	if err := g.withOpenLock(func() {}); err != nil {
		return nil, err
	}
	resps, err := fanOutRanks(ctx, g.ranks, func(callCtx context.Context, _ int, rs TPRankSession) (*pb.SyncResponse, error) {
		rReq := proto.CloneOf(req)
		rReq.SessionId = rs.SessionID
		return rs.Client.Sync(callCtx, rReq)
	})
	if err != nil {
		return nil, err
	}
	return resps[0], nil
}

// DefineFunction runs ShardDefineFunctionTP, slices sharded bound weights onto
// each rank via aten.narrow.default, and defines per-rank functions
// concurrently. Graphs without shardable TP blocks fall back to replicated
// execution unless requireSharding is set.
func (g *TPSessionGroup) DefineFunction(ctx context.Context, req *pb.DefineFunctionRequest) (*pb.DefineFunctionResponse, error) {
	if req == nil {
		return nil, status.Error(codes.InvalidArgument, "define function request is required")
	}
	plan, shardErr := ShardDefineFunctionTP(req, len(g.ranks))
	if shardErr != nil && g.requireSharding {
		return nil, status.Errorf(codes.FailedPrecondition, "tp sharding required: %v", shardErr)
	}
	srcHandles := make([][]uint64, len(g.ranks))
	if err := g.withOpenLock(func() {
		for r := range g.ranks {
			srcHandles[r] = g.mapHandlesLocked(req.GetBoundInputHandles(), r)
		}
	}); err != nil {
		return nil, err
	}

	var rankReqs []*pb.DefineFunctionRequest
	var shardHandles [][]uint64
	if shardErr != nil {
		rankReqs = make([]*pb.DefineFunctionRequest, len(g.ranks))
		for r, rs := range g.ranks {
			rReq := proto.CloneOf(req)
			rReq.SessionId, rReq.BoundInputHandles = rs.SessionID, srcHandles[r]
			rankReqs[r] = rReq
		}
	} else {
		var boundByRank [][]uint64
		var err error
		if shardHandles, boundByRank, err = g.sliceBoundWeights(ctx, plan.WeightShards, srcHandles); err != nil {
			return nil, err
		}
		rankReqs = plan.RankRequests
		for r, rs := range g.ranks {
			rankReqs[r].SessionId, rankReqs[r].BoundInputHandles = rs.SessionID, boundByRank[r]
		}
	}

	resps, err := fanOutRanks(ctx, g.ranks, func(callCtx context.Context, r int, rs TPRankSession) (*pb.DefineFunctionResponse, error) {
		return rs.Client.DefineFunction(callCtx, rankReqs[r])
	})
	if err != nil {
		g.freePartial(ctx, mapSlice(resps, func(r *pb.DefineFunctionResponse) uint64 { return r.GetHandle() }), shardHandles)
		return nil, err
	}
	rankHandles := mapSlice(resps, func(r *pb.DefineFunctionResponse) uint64 { return r.GetHandle() })
	g.mu.Lock()
	g.functions[rankHandles[0]] = &tpFunction{rankHandles: rankHandles, shardHandles: shardHandles}
	g.mu.Unlock()
	return resps[0], nil
}

func (g *TPSessionGroup) sliceBoundWeights(ctx context.Context, specs []WeightShardSpec, srcHandles [][]uint64) ([][]uint64, [][]uint64, error) {
	opIdxByHandle := make(map[uint64]int)
	var shardedIdx []int
	for i, spec := range specs {
		if spec.Sharded {
			if _, ok := opIdxByHandle[spec.Handle]; !ok {
				opIdxByHandle[spec.Handle] = len(shardedIdx)
				shardedIdx = append(shardedIdx, i)
			}
		}
	}
	boundByRank := mapSlice(srcHandles, slices.Clone[[]uint64])
	if len(shardedIdx) == 0 {
		return nil, boundByRank, nil
	}
	resps, err := fanOutRanks(ctx, g.ranks, func(callCtx context.Context, r int, rs TPRankSession) (*pb.RunOpsResponse, error) {
		ops := make([]*pb.BatchOp, len(shardedIdx))
		for k, idx := range shardedIdx {
			spec := specs[idx]
			var start int64
			for prev := range r {
				start += spec.RankShapes[prev][spec.Dim]
			}
			ops[k] = &pb.BatchOp{
				Op: "aten.narrow.default",
				Args: []*pb.OpArg{
					{Kind: &pb.OpArg_TensorHandle{TensorHandle: srcHandles[r][idx]}},
					intOpArg(int64(spec.Dim)), intOpArg(start), intOpArg(spec.RankShapes[r][spec.Dim]),
				},
			}
		}
		resp, callErr := rs.Client.RunOps(callCtx, &pb.RunOpsRequest{SessionId: rs.SessionID, Ops: ops})
		if callErr != nil {
			return nil, callErr
		}
		if len(resp.GetResults()) != len(ops) {
			return resp, status.Errorf(codes.Internal, "weight slice returned %d results, want %d", len(resp.GetResults()), len(ops))
		}
		for i, res := range resp.GetResults() {
			if res.GetTensor().GetHandle() == 0 {
				return resp, status.Errorf(codes.Internal, "weight slice[%d] returned no tensor handle", i)
			}
		}
		return resp, nil
	})
	shardHandles := make([][]uint64, len(g.ranks))
	for r, resp := range resps {
		for _, res := range resp.GetResults() {
			if h := res.GetTensor().GetHandle(); h != 0 {
				shardHandles[r] = append(shardHandles[r], h)
			}
		}
	}
	if err != nil {
		g.freePartial(ctx, nil, shardHandles)
		return nil, nil, err
	}
	for r := range g.ranks {
		for i, spec := range specs {
			if spec.Sharded {
				boundByRank[r][i] = shardHandles[r][opIdxByHandle[spec.Handle]]
			}
		}
	}
	return shardHandles, boundByRank, nil
}

// CallFunction fans out function execution across all rank sessions
// concurrently, waits for all ranks to complete, and returns rank 0's response.
func (g *TPSessionGroup) CallFunction(ctx context.Context, req *pb.CallFunctionRequest) (*pb.CallFunctionResponse, error) {
	rankReqs := make([]*pb.CallFunctionRequest, len(g.ranks))
	var lookupErr error
	if err := g.withOpenLock(func() {
		fn, ok := g.functions[req.GetHandle()]
		if !ok {
			lookupErr = status.Errorf(codes.NotFound, "function handle %d not found", req.GetHandle())
			return
		}
		for r, rs := range g.ranks {
			rReq := proto.CloneOf(req)
			rReq.SessionId, rReq.Handle = rs.SessionID, fn.rankHandles[r]
			rReq.InputHandles = g.mapHandlesLocked(req.GetInputHandles(), r)
			rReq.FreeHandles = g.mapHandlesLocked(req.GetFreeHandles(), r)
			g.remapBatchOpsLocked(rReq.GetPrefixOps(), r)
			rankReqs[r] = rReq
		}
	}); err != nil {
		return nil, err
	}
	if lookupErr != nil {
		return nil, lookupErr
	}
	resps, err := fanOutRanks(ctx, g.ranks, func(callCtx context.Context, r int, rs TPRankSession) (*pb.CallFunctionResponse, error) {
		return rs.Client.CallFunction(callCtx, rankReqs[r])
	})
	if err != nil {
		return nil, err
	}
	numOuts := len(resps[0].GetOutputs())
	for r := 1; r < len(resps); r++ {
		if len(resps[r].GetOutputs()) != numOuts {
			return nil, status.Errorf(codes.Internal, "tp rank %d returned %d outputs, rank 0 returned %d", r, len(resps[r].GetOutputs()), numOuts)
		}
	}
	for i := range numOuts {
		g.recordHandle(mapSlice(resps, func(r *pb.CallFunctionResponse) uint64 { return r.GetOutputs()[i].GetHandle() }))
	}
	g.dropHandles(req.GetFreeHandles(), req.GetPrefixOps())
	return resps[0], nil
}

// FreeFunctions releases function handles and any temporary bound-weight shard
// handles owned by those functions across all ranks.
func (g *TPSessionGroup) FreeFunctions(ctx context.Context, req *pb.FreeFunctionsRequest) (*pb.FreeFunctionsResponse, error) {
	rankFnHandles, rankShardHandles := make([][]uint64, len(g.ranks)), make([][]uint64, len(g.ranks))
	if err := g.withOpenLock(func() {
		for _, h := range req.GetHandles() {
			fn, ok := g.functions[h]
			for r := range g.ranks {
				if ok {
					rankFnHandles[r] = append(rankFnHandles[r], fn.rankHandles[r])
					if r < len(fn.shardHandles) {
						rankShardHandles[r] = append(rankShardHandles[r], fn.shardHandles[r]...)
					}
				} else {
					rankFnHandles[r] = append(rankFnHandles[r], h)
				}
			}
		}
	}); err != nil {
		return nil, err
	}
	resps, err := fanOutRanks(ctx, g.ranks, func(callCtx context.Context, r int, rs TPRankSession) (*pb.FreeFunctionsResponse, error) {
		resp, callErr := rs.Client.FreeFunctions(callCtx, &pb.FreeFunctionsRequest{SessionId: rs.SessionID, Handles: rankFnHandles[r]})
		if callErr != nil {
			return nil, callErr
		}
		if len(rankShardHandles[r]) > 0 {
			if _, freeErr := rs.Client.FreeTensors(callCtx, &pb.FreeTensorsRequest{SessionId: rs.SessionID, Handles: rankShardHandles[r]}); freeErr != nil {
				return nil, freeErr
			}
		}
		return resp, nil
	})
	if err != nil {
		return nil, err
	}
	g.mu.Lock()
	for _, h := range req.GetHandles() {
		delete(g.functions, h)
	}
	g.mu.Unlock()
	return resps[0], nil
}

// CloseSession frees any remaining temporary bound-weight shard handles and
// closes all backend rank sessions concurrently.
func (g *TPSessionGroup) CloseSession(ctx context.Context, _ *pb.CloseSessionRequest) (*pb.CloseSessionResponse, error) {
	g.mu.Lock()
	if g.closed {
		g.mu.Unlock()
		return &pb.CloseSessionResponse{}, nil
	}
	rankShardHandles := make([][]uint64, len(g.ranks))
	for _, fn := range g.functions {
		for r := range fn.shardHandles {
			rankShardHandles[r] = append(rankShardHandles[r], fn.shardHandles[r]...)
		}
	}
	g.mu.Unlock()

	resps, err := fanOutRanks(ctx, g.ranks, func(callCtx context.Context, r int, rs TPRankSession) (*pb.CloseSessionResponse, error) {
		if len(rankShardHandles[r]) > 0 {
			if _, freeErr := rs.Client.FreeTensors(callCtx, &pb.FreeTensorsRequest{SessionId: rs.SessionID, Handles: rankShardHandles[r]}); freeErr != nil {
				klog.FromContext(callCtx).V(1).Info("Failed to free TP shard handles before close", "session_id", rs.SessionID, "rank", r, "err", freeErr)
			}
		}
		return rs.Client.CloseSession(callCtx, &pb.CloseSessionRequest{SessionId: rs.SessionID})
	})
	if err != nil {
		return nil, err
	}
	g.mu.Lock()
	clear(g.functions)
	clear(g.tensorHandles)
	g.closed = true
	g.mu.Unlock()
	return resps[0], nil
}

func (g *TPSessionGroup) withOpenLock(fn func()) error {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed {
		return status.Errorf(codes.NotFound, "session %q not found", g.sessionID)
	}
	fn()
	return nil
}

func (g *TPSessionGroup) rankHandleLocked(logical uint64, rank int) uint64 {
	if perRank, ok := g.tensorHandles[logical]; ok {
		return perRank[rank]
	}
	return logical
}

func (g *TPSessionGroup) mapHandlesLocked(logical []uint64, rank int) []uint64 {
	if len(logical) == 0 {
		return nil
	}
	return mapSlice(logical, func(h uint64) uint64 { return g.rankHandleLocked(h, rank) })
}

func (g *TPSessionGroup) recordHandle(perRank []uint64) {
	if len(perRank) > 0 && perRank[0] != 0 {
		g.mu.Lock()
		g.tensorHandles[perRank[0]] = perRank
		g.mu.Unlock()
	}
}

func (g *TPSessionGroup) dropHandles(handles []uint64, ops []*pb.BatchOp) {
	if len(handles) == 0 && len(ops) == 0 {
		return
	}
	g.mu.Lock()
	for _, h := range handles {
		delete(g.tensorHandles, h)
	}
	for _, op := range ops {
		for _, h := range op.GetFreeHandles() {
			delete(g.tensorHandles, h)
		}
	}
	g.mu.Unlock()
}

func (g *TPSessionGroup) remapOpArgsLocked(args []*pb.OpArg, rank int) {
	for _, a := range args {
		switch k := a.GetKind().(type) {
		case *pb.OpArg_TensorHandle:
			k.TensorHandle = g.rankHandleLocked(k.TensorHandle, rank)
		case *pb.OpArg_SequenceVal:
			g.remapOpArgsLocked(k.SequenceVal.GetItems(), rank)
		}
	}
}

func (g *TPSessionGroup) remapBatchOpsLocked(ops []*pb.BatchOp, rank int) {
	for _, op := range ops {
		g.remapOpArgsLocked(op.GetArgs(), rank)
		for _, kw := range op.GetKwargs() {
			g.remapOpArgsLocked([]*pb.OpArg{kw.GetValue()}, rank)
		}
		op.FreeHandles = g.mapHandlesLocked(op.GetFreeHandles(), rank)
	}
}

func (g *TPSessionGroup) freePartial(ctx context.Context, fnHandles []uint64, tensorHandles [][]uint64) {
	if ctx.Err() != nil {
		return
	}
	if _, err := fanOutRanks(ctx, g.ranks, func(callCtx context.Context, r int, rs TPRankSession) (struct{}, error) {
		log := klog.FromContext(callCtx)
		if r < len(fnHandles) && fnHandles[r] != 0 {
			if _, freeErr := rs.Client.FreeFunctions(callCtx, &pb.FreeFunctionsRequest{SessionId: rs.SessionID, Handles: []uint64{fnHandles[r]}}); freeErr != nil {
				log.V(1).Info("Failed to roll back TP function handle", "session_id", rs.SessionID, "rank", r, "err", freeErr)
			}
		}
		if r < len(tensorHandles) && len(tensorHandles[r]) > 0 {
			if _, freeErr := rs.Client.FreeTensors(callCtx, &pb.FreeTensorsRequest{SessionId: rs.SessionID, Handles: tensorHandles[r]}); freeErr != nil {
				log.V(1).Info("Failed to roll back TP tensor handles", "session_id", rs.SessionID, "rank", r, "err", freeErr)
			}
		}
		return struct{}{}, nil
	}); err != nil {
		klog.FromContext(ctx).V(1).Info("Failed to roll back partial TP handles", "session_id", g.sessionID, "err", err)
	}
}

func mapSlice[In, Out any](in []In, fn func(In) Out) []Out {
	out := make([]Out, len(in))
	for i, v := range in {
		out[i] = fn(v)
	}
	return out
}

func fanOutRanks[T any](ctx context.Context, ranks []TPRankSession, fn func(context.Context, int, TPRankSession) (T, error)) ([]T, error) {
	callCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	resps := make([]T, len(ranks))
	var firstOnce sync.Once
	var firstErr error
	var wg sync.WaitGroup
	for r, rs := range ranks {
		wg.Add(1)
		go func(rank int, rs TPRankSession) {
			defer wg.Done()
			res, err := fn(callCtx, rank, rs)
			if err != nil {
				firstOnce.Do(func() {
					firstErr = fmt.Errorf("tp rank %d: %w", rank, err)
					cancel()
				})
				return
			}
			resps[rank] = res
		}(r, rs)
	}
	wg.Wait()
	return resps, firstErr
}
