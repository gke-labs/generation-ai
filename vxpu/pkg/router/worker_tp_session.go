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
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	tpClientHandleMin      = uint64(1) << 63
	tpRankMetadataKey      = "x-vxpu-tp-rank"
	tpWorldSizeMetadataKey = "x-vxpu-tp-world-size"
	float8E8M0Dtype        = "float8_e8m0fnu"
)

// TPRankSession identifies one backend TensorWorker rank bound to a TPSessionGroup.
type TPRankSession struct {
	// Client is the TensorWorker RPC client for this rank.
	Client pb.TensorWorkerClient
	// SessionID is the backend worker session ID on this rank.
	SessionID string
}

type tpFunction struct {
	rankHandles  []uint64
	shardHandles [][]uint64
}

// TPSessionGroup coordinates a multi-rank tensor-parallel TensorWorker session
// behind one logical session ID.
type TPSessionGroup struct {
	sessionID       string
	device          string
	ranks           []TPRankSession
	requireSharding bool

	mu               sync.Mutex
	speculativeLoops *speculativeLoopController
	recipeStore      *atomic.Pointer[OptimizationRecipeStore]
	tensorHandles    map[uint64][]uint64
	functions        map[uint64]*tpFunction
	closed           bool
}

// NewTPSessionGroup binds worldSize >= 2 backend TensorWorker rank sessions
// behind one logical session ID. The device string identifies the target worker
// hardware (for example "cuda:0" or "cpu"), or is empty when unknown. When
// requireSharding is false, DefineFunction falls back to replicated execution
// if a graph has no shardable TP blocks.
func NewTPSessionGroup(sessionID string, ranks []TPRankSession, device string, requireSharding bool) (*TPSessionGroup, error) {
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
		sessionID: sessionID, device: device, ranks: slices.Clone(ranks), requireSharding: requireSharding,
		speculativeLoops: &speculativeLoopController{},
		tensorHandles:    make(map[uint64][]uint64), functions: make(map[uint64]*tpFunction),
	}, nil
}

// SessionID returns the logical session ID for this group.
func (g *TPSessionGroup) SessionID() string { return g.sessionID }

// Device returns the target worker device string for this group, or empty when unknown.
func (g *TPSessionGroup) Device() string { return g.device }

// WorldSize returns the number of backend ranks in this group.
func (g *TPSessionGroup) WorldSize() int { return len(g.ranks) }

func (g *TPSessionGroup) speculativeController() *speculativeLoopController {
	g.mu.Lock()
	ctrl := g.speculativeLoops
	g.mu.Unlock()
	return ctrl
}

func (g *TPSessionGroup) currentRecipeStore() *OptimizationRecipeStore {
	g.mu.Lock()
	storePtr := g.recipeStore
	g.mu.Unlock()
	if storePtr == nil {
		return nil
	}
	return storePtr.Load()
}

// chooseSpeculativeFields chooses a single (depth, drafter) pair from ctrl so
// all ranks in a TP group execute the exact same speculation plan in lockstep.
func chooseSpeculativeFields(
	ctrl *speculativeLoopController, sessionID string, handle uint64,
	reqDepth *uint32, reqDrafter *pb.SpeculationDrafter,
) (*uint32, *pb.SpeculationDrafter, bool) {
	needDepth := reqDepth == nil
	needDrafter := reqDrafter == nil && (needDepth || *reqDepth > 0)
	if ctrl == nil || (!needDepth && !needDrafter) {
		return nil, nil, false
	}
	depth, drafter, ok := ctrl.choose(sessionID, handle)
	if !ok {
		return nil, nil, false
	}
	var outDepth *uint32
	effectiveDepth := depth
	if needDepth {
		outDepth = proto.Uint32(depth)
	} else {
		effectiveDepth = *reqDepth
	}
	var outDrafter *pb.SpeculationDrafter
	if needDrafter && effectiveDepth > 0 {
		outDrafter = drafter.Enum()
	}
	return outDepth, outDrafter, true
}

// RegisterTPSession registers a TPSessionGroup under its logical session ID so
// TensorWorker RPCs addressed to it fan out across all ranks.
func (s *Server) RegisterTPSession(group *TPSessionGroup) error {
	if group == nil {
		return status.Error(codes.InvalidArgument, "tp session group is required")
	}
	group.mu.Lock()
	group.speculativeLoops = &s.speculativeLoops
	group.recipeStore = &s.recipeStore
	group.mu.Unlock()
	s.tpSessions.Put(group.sessionID, group)
	return nil
}

// parseTPDevice parses a multi-rank tensor-parallel device string of the form
// "<device>:tp=<N>" (for example "cuda:tp=2" or "tpu:tp=2"). It returns
// isTP=false with a nil error for non-TP device strings.
func parseTPDevice(raw string) (string, int, bool, error) {
	kind, suffix, hasColon := strings.Cut(strings.ToLower(strings.TrimSpace(raw)), ":")
	nStr, ok := strings.CutPrefix(suffix, "tp=")
	if !hasColon || !ok {
		return "", 0, false, nil
	}
	if kind != "cpu" && kind != "cuda" && kind != "xla" && kind != "tpu" {
		return "", 0, true, status.Errorf(codes.InvalidArgument, "unsupported tp device %q; expected cpu, cuda, xla, or tpu", raw)
	}
	n, err := strconv.Atoi(nStr)
	if err != nil || n < 2 || strconv.Itoa(n) != nStr {
		return "", 0, true, status.Errorf(codes.InvalidArgument, "invalid tp world size in device %q: expected integer >= 2", raw)
	}
	return kind, n, true, nil
}

func (s *Server) selectTPWorkerEndpoints(worldSize int) ([]string, error) {
	s.mu.RLock()
	ext := slices.Clone(s.externalExecutors)
	poolEps := make([]string, 0, len(s.workerEndpoints))
	for _, entry := range s.workerEndpoints {
		poolEps = append(poolEps, entry.endpoint)
	}
	s.mu.RUnlock()
	slices.Sort(poolEps)

	seen := make(map[string]struct{}, len(ext)+len(poolEps))
	endpoints := make([]string, 0, len(ext)+len(poolEps))
	for _, ep := range append(ext, poolEps...) {
		ep = strings.TrimSpace(ep)
		if ep == "" {
			continue
		}
		if _, dup := seen[ep]; !dup {
			seen[ep] = struct{}{}
			endpoints = append(endpoints, ep)
		}
	}
	if len(endpoints) < worldSize {
		return nil, status.Errorf(codes.FailedPrecondition, "tp world_size=%d requires %d distinct worker endpoints, only %d available", worldSize, worldSize, len(endpoints))
	}
	return endpoints[:worldSize], nil
}

func (s *Server) createTPSession(ctx context.Context, req *pb.CreateSessionRequest, baseDevice string, worldSize int) (*pb.CreateSessionResponse, error) {
	endpoints, err := s.selectTPWorkerEndpoints(worldSize)
	if err != nil {
		return nil, err
	}
	clients := make([]pb.TensorWorkerClient, worldSize)
	for r, ep := range endpoints {
		conn, err := s.workerConn(ep)
		if err != nil {
			return nil, tpRankStatusError(r, err)
		}
		clients[r] = pb.NewTensorWorkerClient(conn)
	}

	callCtx, cancelTimeout := withDefaultTimeout(ctx, s.createWorkerTimeout())
	defer cancelTimeout()
	rankBaseCtx, cancelRanks := context.WithCancel(callCtx)
	defer cancelRanks()

	resps := make([]*pb.CreateSessionResponse, worldSize)
	var wg sync.WaitGroup
	var firstOnce sync.Once
	var firstErr error
	for r, client := range clients {
		wg.Add(1)
		go func(rank int, c pb.TensorWorkerClient) {
			defer wg.Done()
			rankReq := proto.CloneOf(req)
			rankReq.Device = baseDevice
			rankCtx := metadata.AppendToOutgoingContext(rankBaseCtx, tpRankMetadataKey, strconv.Itoa(rank), tpWorldSizeMetadataKey, strconv.Itoa(worldSize))
			resp, err := c.CreateSession(rankCtx, rankReq)
			resps[rank] = resp
			if err == nil && resp.GetSessionId() == "" {
				err = status.Error(codes.Internal, "empty session_id")
			}
			if err != nil {
				firstOnce.Do(func() {
					firstErr = tpRankStatusError(rank, err)
					cancelRanks()
				})
			}
		}(r, client)
	}
	wg.Wait()
	if firstErr != nil {
		rollbackTPRankSessions(ctx, clients, resps)
		return nil, firstErr
	}

	var raw [16]byte
	if _, err := rand.Read(raw[:]); err != nil {
		rollbackTPRankSessions(ctx, clients, resps)
		return nil, status.Errorf(codes.Internal, "generating tp session id: %v", err)
	}
	sessionID := "tp-" + hex.EncodeToString(raw[:])
	ranks := make([]TPRankSession, worldSize)
	for r := range worldSize {
		ranks[r] = TPRankSession{Client: clients[r], SessionID: resps[r].GetSessionId()}
	}
	device := resps[0].GetDevice()
	if device == "" {
		device = baseDevice
	}
	group, err := NewTPSessionGroup(sessionID, ranks, device, false)
	if err != nil {
		rollbackTPRankSessions(ctx, clients, resps)
		return nil, err
	}
	if err := s.RegisterTPSession(group); err != nil {
		rollbackTPRankSessions(ctx, clients, resps)
		return nil, err
	}
	klog.FromContext(ctx).Info("Created TP TensorWorker session", "session_id", sessionID, "device", device, "world_size", worldSize, "endpoints", endpoints)
	return &pb.CreateSessionResponse{SessionId: sessionID, Device: device, Mesh: resps[0].GetMesh(), DeviceProperties: resps[0].GetDeviceProperties()}, nil
}

func rollbackTPRankSessions(ctx context.Context, clients []pb.TensorWorkerClient, resps []*pb.CreateSessionResponse) {
	closeCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), workerDiagnosticTimeout)
	defer cancel()
	var wg sync.WaitGroup
	for r, resp := range resps {
		if sid := resp.GetSessionId(); sid != "" && r < len(clients) && clients[r] != nil {
			wg.Add(1)
			go func(rank int, c pb.TensorWorkerClient, sessionID string) {
				defer wg.Done()
				if _, err := c.CloseSession(closeCtx, &pb.CloseSessionRequest{SessionId: sessionID}); err != nil {
					klog.FromContext(ctx).V(1).Info("Failed to roll back TP rank session", "rank", rank, "session_id", sessionID, "error", err)
				}
			}(r, clients[r], sid)
		}
	}
	wg.Wait()
}

func tpRankStatusError(rank int, err error) error {
	if st, ok := status.FromError(err); ok {
		return status.Errorf(st.Code(), "tp rank %d: %s", rank, st.Message())
	}
	if st := status.FromContextError(err); st.Code() != codes.Unknown {
		return status.Errorf(st.Code(), "tp rank %d: %s", rank, st.Message())
	}
	return status.Errorf(codes.Internal, "tp rank %d: %v", rank, err)
}

// PutTensor replicates a tensor upload across all ranks and tracks rank 0's handle.
func (g *TPSessionGroup) PutTensor(ctx context.Context, req *pb.PutTensorRequest) (*pb.PutTensorResponse, error) {
	if err := g.checkOpen(); err != nil {
		return nil, err
	}
	return fanOutTracked(ctx, g, func(c context.Context, _ int, rs TPRankSession) (*pb.PutTensorResponse, error) {
		r := proto.CloneOf(req)
		r.SessionId = rs.SessionID
		return rs.Client.PutTensor(c, r)
	}, func(r *pb.PutTensorResponse) []uint64 {
		if h := r.GetTensor().GetHandle(); h != 0 {
			return []uint64{h}
		}
		return nil
	}, nil, nil, nil)
}

// GetTensor reads a tensor from rank 0 and applies piggybacked prefix ops or frees across all ranks.
func (g *TPSessionGroup) GetTensor(ctx context.Context, req *pb.GetTensorRequest) (*pb.GetTensorResponse, error) {
	if len(req.GetPrefixOps()) > 0 {
		if _, err := g.RunOps(ctx, &pb.RunOpsRequest{SessionId: g.sessionID, Ops: req.GetPrefixOps()}); err != nil {
			return nil, err
		}
	}
	g.mu.Lock()
	h0, err := g.resolveOpenHandleLocked(req.GetHandle(), 0)
	g.mu.Unlock()
	if err != nil {
		return nil, err
	}
	r0 := proto.CloneOf(req)
	r0.SessionId, r0.Handle, r0.PrefixOps, r0.FreeHandles = g.ranks[0].SessionID, h0, nil, nil
	resp, err := g.ranks[0].Client.GetTensor(ctx, r0)
	if err != nil || len(req.GetFreeHandles()) == 0 {
		return resp, err
	}
	_, err = g.FreeTensors(ctx, &pb.FreeTensorsRequest{SessionId: g.sessionID, Handles: req.GetFreeHandles()})
	return resp, err
}

// RunOp replicates an operator invocation across all ranks and tracks returned tensor handles.
func (g *TPSessionGroup) RunOp(ctx context.Context, req *pb.RunOpRequest) (*pb.RunOpResponse, error) {
	reqs, err := prepareRankReqs(g, func(r int, rs TPRankSession) (*pb.RunOpRequest, error) {
		rReq := proto.CloneOf(req)
		rReq.SessionId, rReq.FreeHandles = rs.SessionID, g.freeHandlesLocked(req.GetFreeHandles(), r)
		return rReq, g.remapArgsLocked(rReq.GetArgs(), rReq.GetKwargs(), r)
	})
	if err != nil {
		return nil, err
	}
	return fanOutTracked(ctx, g, func(c context.Context, r int, rs TPRankSession) (*pb.RunOpResponse, error) {
		return rs.Client.RunOp(c, reqs[r])
	}, func(r *pb.RunOpResponse) []uint64 { return collectResultHandles(r.GetResult()) }, nil, req.GetFreeHandles(), nil)
}

// RunOps replicates a batched operator invocation across all ranks and tracks returned tensor handles.
func (g *TPSessionGroup) RunOps(ctx context.Context, req *pb.RunOpsRequest) (*pb.RunOpsResponse, error) {
	reqs, err := prepareRankReqs(g, func(r int, rs TPRankSession) (*pb.RunOpsRequest, error) {
		rReq := proto.CloneOf(req)
		rReq.SessionId, rReq.FreeHandles = rs.SessionID, g.freeHandlesLocked(req.GetFreeHandles(), r)
		return rReq, g.remapBatchOpsLocked(rReq.GetOps(), r)
	})
	if err != nil {
		return nil, err
	}
	return fanOutTracked(ctx, g, func(c context.Context, r int, rs TPRankSession) (*pb.RunOpsResponse, error) {
		return rs.Client.RunOps(c, reqs[r])
	}, func(r *pb.RunOpsResponse) []uint64 { return collectResultHandles(r.GetResults()...) }, nil, req.GetFreeHandles(), req.GetOps())
}

// FreeTensors releases known tensor handles across all ranks and ignores unknown server-range handles.
func (g *TPSessionGroup) FreeTensors(ctx context.Context, req *pb.FreeTensorsRequest) (*pb.FreeTensorsResponse, error) {
	hasAny := false
	rankHandles, err := prepareRankReqs(g, func(r int, _ TPRankSession) ([]uint64, error) {
		hs := g.freeHandlesLocked(req.GetHandles(), r)
		hasAny = hasAny || len(hs) > 0
		return hs, nil
	})
	if err != nil || !hasAny {
		return &pb.FreeTensorsResponse{}, err
	}
	resps, err := fanOutRanks(ctx, g.ranks, func(c context.Context, r int, rs TPRankSession) (*pb.FreeTensorsResponse, error) {
		return rs.Client.FreeTensors(c, &pb.FreeTensorsRequest{SessionId: rs.SessionID, Handles: rankHandles[r]})
	})
	if err != nil {
		return nil, err
	}
	g.dropHandles(req.GetHandles(), nil)
	return resps[0], nil
}

// Sync synchronizes all backend rank sessions concurrently.
func (g *TPSessionGroup) Sync(ctx context.Context, req *pb.SyncRequest) (*pb.SyncResponse, error) {
	if err := g.checkOpen(); err != nil {
		return nil, err
	}
	resps, err := fanOutRanks(ctx, g.ranks, func(c context.Context, _ int, rs TPRankSession) (*pb.SyncResponse, error) {
		r := proto.CloneOf(req)
		r.SessionId = rs.SessionID
		return rs.Client.Sync(c, r)
	})
	if err != nil {
		return nil, err
	}
	return resps[0], nil
}

func preTPFusionRules(device string) []ssaRewriteRule {
	active := activeRewriteRulesForDevice(device, defaultRewriteRules)
	var rules []ssaRewriteRule
	for _, r := range active {
		switch r.name {
		case bf16IndexedMatvecRuleName, fp4IndexedMatvecRuleName, fp4GroupedMMRuleName, fp8BlockGroupedMMRuleName, fp8BlockLinearRuleName:
			rules = append(rules, r)
		}
	}
	return rules
}

// DefineFunction runs device-active MoE and FP8 block-linear rewrites, shards
// TP blocks with ShardDefineFunctionTP, slices sharded bound weights onto each
// rank, applies remaining per-rank device fusion rewrites, and defines per-rank
// functions concurrently. Graphs without shardable TP blocks fall back to
// replicated execution unless requireSharding is set.
func (g *TPSessionGroup) DefineFunction(ctx context.Context, req *pb.DefineFunctionRequest) (*pb.DefineFunctionResponse, error) {
	if req == nil {
		return nil, status.Error(codes.InvalidArgument, "define function request is required")
	}
	preReq := req
	var preRewrites []*pb.FunctionRewriteRuleInfo
	if preRules := preTPFusionRules(g.device); len(preRules) > 0 {
		preReq, preRewrites = rewriteDefineFunctionWithRuleSummary(req, preRules)
	}
	plan, shardErr := ShardDefineFunctionTP(preReq, len(g.ranks))
	if shardErr != nil && g.requireSharding {
		return nil, status.Errorf(codes.FailedPrecondition, "tp sharding required: %v", shardErr)
	}
	srcHandles, err := prepareRankReqs(g, func(r int, _ TPRankSession) ([]uint64, error) {
		return g.resolveHandlesLocked(req.GetBoundInputHandles(), r)
	})
	if err != nil {
		return nil, err
	}
	log := klog.FromContext(ctx)
	shardedBlocks, reason := 0, ""
	if shardErr != nil {
		reason = shardErr.Error()
	} else {
		shardedBlocks = plan.ShardedBlocks
	}
	log.V(1).Info("TP DefineFunction sharding outcome", "session_id", g.sessionID, "name", req.GetName(), "device", g.device, "world_size", len(g.ranks), "sharded_blocks", shardedBlocks, "replicated", shardErr != nil, "reason", reason)
	rankReqs, boundByRank := make([]*pb.DefineFunctionRequest, len(g.ranks)), srcHandles
	var shardHandles [][]uint64
	if shardErr != nil {
		for r := range g.ranks {
			rankReqs[r] = proto.CloneOf(preReq)
		}
	} else if shardHandles, boundByRank, err = g.sliceBoundWeights(ctx, plan.WeightShards, srcHandles); err != nil {
		return nil, err
	} else {
		rankReqs = plan.RankRequests
	}
	recipeStore := g.currentRecipeStore()
	for r, rs := range g.ranks {
		rankReqs[r].SessionId, rankReqs[r].BoundInputHandles = rs.SessionID, boundByRank[r]
		rewritten, rewrites, _, usedRecipe := applyStoredOptimizationRecipe(ctx, recipeStore, g.sessionID, rankReqs[r], g.device, r == 0, false)
		if usedRecipe {
			var postRewrites []*pb.FunctionRewriteRuleInfo
			rewritten, postRewrites = rewriteDefineFunctionForDeviceWithRules(rewritten, g.device, nil)
			rewrites = append(rewrites, postRewrites...)
		} else {
			rewritten, rewrites = rewriteDefineFunctionForDevice(rankReqs[r], g.device)
		}
		if len(rewrites) > 0 {
			rankReqs[r] = rewritten
		}
		if r == 0 && !usedRecipe && (len(preRewrites) > 0 || len(rewrites) > 0) {
			log.V(1).Info("Fused TP DefineFunction op graph", "session_id", g.sessionID, "device", g.device, "name", req.GetName(), "world_size", len(g.ranks), "fused_ops", countRewrites(preRewrites)+countRewrites(rewrites))
		}
	}
	resps, err := fanOutRanks(ctx, g.ranks, func(c context.Context, r int, rs TPRankSession) (*pb.DefineFunctionResponse, error) {
		return rs.Client.DefineFunction(c, rankReqs[r])
	})
	rankHandles := make([]uint64, len(resps))
	for r, resp := range resps {
		rankHandles[r] = resp.GetHandle()
	}
	if err != nil {
		g.freePartial(ctx, rankHandles, shardHandles)
		return nil, err
	}
	g.mu.Lock()
	if g.closed {
		g.mu.Unlock()
		g.freePartial(ctx, rankHandles, shardHandles)
		return nil, status.Errorf(codes.NotFound, "session %q not found", g.sessionID)
	}
	g.functions[rankHandles[0]] = &tpFunction{rankHandles: rankHandles, shardHandles: shardHandles}
	if plan := firstSpeculativePlan(rankReqs[0].GetOps()); plan != nil && g.speculativeLoops != nil {
		g.speculativeLoops.register(g.sessionID, rankHandles[0], int32(plan.GetMaxDraftDepth()), int32(plan.GetInitialDraftDepth()))
	}
	g.mu.Unlock()
	return resps[0], nil
}

func narrowBatchOps(specs []WeightShardSpec, idxList []int, src []uint64, rank int) []*pb.BatchOp {
	ops := make([]*pb.BatchOp, 0, len(idxList))
	narrowOp := func(handle uint64, dim int, start, length int64) *pb.BatchOp {
		return &pb.BatchOp{Op: "aten.narrow.default", Args: []*pb.OpArg{
			{Kind: &pb.OpArg_TensorHandle{TensorHandle: handle}},
			intOpArg(int64(dim)), intOpArg(start), intOpArg(length),
		}}
	}
	for _, idx := range idxList {
		s := specs[idx]
		if !s.SplitHalves {
			start := int64(0)
			for p := range rank {
				start += s.RankShapes[p][s.Dim]
			}
			ops = append(ops, narrowOp(src[idx], s.Dim, start, s.RankShapes[rank][s.Dim]))
			continue
		}
		halfStart, halfTotal := int64(0), int64(0)
		for p, rs := range s.RankShapes {
			h := rs[s.Dim] / 2
			if p < rank {
				halfStart += h
			}
			halfTotal += h
		}
		halfLen := s.RankShapes[rank][s.Dim] / 2
		ops = append(ops,
			narrowOp(src[idx], s.Dim, halfStart, halfLen),
			narrowOp(src[idx], s.Dim, halfTotal+halfStart, halfLen),
		)
	}
	return ops
}

func runSliceOps(ctx context.Context, ranks []TPRankSession, buildReq func(rank int, rs TPRankSession) *pb.RunOpsRequest) ([][]uint64, error) {
	resps, err := fanOutRanks(ctx, ranks, func(c context.Context, r int, rs TPRankSession) (*pb.RunOpsResponse, error) {
		req := buildReq(r, rs)
		resp, e := rs.Client.RunOps(c, req)
		if e == nil && len(resp.GetResults()) != len(req.GetOps()) {
			e = status.Errorf(codes.Internal, "weight slice returned %d results, want %d", len(resp.GetResults()), len(req.GetOps()))
		}
		for i := 0; e == nil && i < len(resp.GetResults()); i++ {
			if resp.GetResults()[i].GetTensor().GetHandle() == 0 {
				e = status.Errorf(codes.Internal, "weight slice[%d] returned no tensor handle", i)
			}
		}
		return resp, e
	})
	handles := make([][]uint64, len(resps))
	for r, resp := range resps {
		handles[r] = collectResultHandles(resp.GetResults()...)
	}
	return handles, err
}

func runViewDtypeOps(ctx context.Context, ranks []TPRankSession, dtype string, freeInputs bool, pickHandles func(rank int) []uint64) ([][]uint64, error) {
	return runSliceOps(ctx, ranks, func(r int, rs TPRankSession) *pb.RunOpsRequest {
		hs := pickHandles(r)
		ops := make([]*pb.BatchOp, len(hs))
		for i, h := range hs {
			ops[i] = &pb.BatchOp{Op: "aten.view.dtype", Args: []*pb.OpArg{
				{Kind: &pb.OpArg_TensorHandle{TensorHandle: h}},
				{Kind: &pb.OpArg_DtypeVal{DtypeVal: dtype}},
			}}
		}
		req := &pb.RunOpsRequest{SessionId: rs.SessionID, Ops: ops}
		if freeInputs {
			req.FreeHandles = hs
		}
		return req
	})
}

func (g *TPSessionGroup) freeSliceBatches(ctx context.Context, batches ...[][]uint64) {
	all := make([][]uint64, len(g.ranks))
	for r := range g.ranks {
		for _, b := range batches {
			if r < len(b) {
				all[r] = append(all[r], b[r]...)
			}
		}
	}
	g.freePartial(ctx, nil, all)
}

func materializeShardBatchOps(specs []WeightShardSpec, idxList, narrowPos []int, narrowHandles []uint64, e8m0Pos map[int]int, u8Halves []uint64) []*pb.BatchOp {
	ops := make([]*pb.BatchOp, len(idxList))
	for k, idx := range idxList {
		s := specs[idx]
		p := narrowPos[k]
		if s.SplitHalves {
			h0, h1 := narrowHandles[p], narrowHandles[p+1]
			if eIdx, ok := e8m0Pos[k]; ok {
				h0, h1 = u8Halves[2*eIdx], u8Halves[2*eIdx+1]
			}
			ops[k] = &pb.BatchOp{Op: "aten.cat.default", Args: []*pb.OpArg{
				{Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{Items: []*pb.OpArg{
					{Kind: &pb.OpArg_TensorHandle{TensorHandle: h0}},
					{Kind: &pb.OpArg_TensorHandle{TensorHandle: h1}},
				}}}},
				intOpArg(int64(s.Dim)),
			}}
			continue
		}
		// Materialize each narrow view into a contiguous standalone tensor so
		// sharded weights avoid per-step copies and release unsharded storage.
		ops[k] = &pb.BatchOp{
			Op:   "aten.clone.default",
			Args: []*pb.OpArg{{Kind: &pb.OpArg_TensorHandle{TensorHandle: narrowHandles[p]}}},
			Kwargs: []*pb.NamedOpArg{{
				Name:  "memory_format",
				Value: &pb.OpArg{Kind: &pb.OpArg_MemoryFormatVal{MemoryFormatVal: "contiguous_format"}},
			}},
		}
	}
	return ops
}

func (g *TPSessionGroup) sliceBoundWeights(ctx context.Context, specs []WeightShardSpec, src [][]uint64) ([][]uint64, [][]uint64, error) {
	opIdx, idxList, narrowPos := map[uint64]int{}, []int(nil), []int(nil)
	e8m0Pos, e8m0Idx := map[int]int{}, []int(nil)
	nextNarrow := 0
	for i, s := range specs {
		if _, ok := opIdx[s.Handle]; s.Sharded && !ok {
			k := len(idxList)
			opIdx[s.Handle], idxList, narrowPos = k, append(idxList, i), append(narrowPos, nextNarrow)
			if s.SplitHalves {
				if s.Dtype == float8E8M0Dtype {
					e8m0Pos[k], e8m0Idx = len(e8m0Idx), append(e8m0Idx, k)
				}
				nextNarrow += 2
			} else {
				nextNarrow++
			}
		}
	}
	bound := make([][]uint64, len(g.ranks))
	for r := range g.ranks {
		bound[r] = slices.Clone(src[r])
	}
	if len(idxList) == 0 {
		return nil, bound, nil
	}
	narrowHandles, err := runSliceOps(ctx, g.ranks, func(r int, rs TPRankSession) *pb.RunOpsRequest {
		return &pb.RunOpsRequest{SessionId: rs.SessionID, Ops: narrowBatchOps(specs, idxList, src[r], r)}
	})
	if err != nil {
		g.freeSliceBatches(ctx, narrowHandles)
		return nil, nil, err
	}
	var u8Halves [][]uint64
	if len(e8m0Idx) > 0 {
		// PyTorch CUDA aten.cat does not implement float8_e8m0fnu. View narrowed
		// halves as uint8 before concatenation and cast the result back after.
		u8Halves, err = runViewDtypeOps(ctx, g.ranks, "uint8", false, func(r int) []uint64 {
			hs := make([]uint64, 0, len(e8m0Idx)*2)
			for _, k := range e8m0Idx {
				p := narrowPos[k]
				hs = append(hs, narrowHandles[r][p], narrowHandles[r][p+1])
			}
			return hs
		})
		if err != nil {
			g.freeSliceBatches(ctx, narrowHandles, u8Halves)
			return nil, nil, err
		}
	}
	shards, err := runSliceOps(ctx, g.ranks, func(r int, rs TPRankSession) *pb.RunOpsRequest {
		var u8 []uint64
		if len(u8Halves) > 0 {
			u8 = u8Halves[r]
		}
		return &pb.RunOpsRequest{
			SessionId:   rs.SessionID,
			Ops:         materializeShardBatchOps(specs, idxList, narrowPos, narrowHandles[r], e8m0Pos, u8),
			FreeHandles: slices.Concat(narrowHandles[r], u8),
		}
	})
	if err != nil {
		g.freeSliceBatches(ctx, narrowHandles, u8Halves, shards)
		return nil, nil, err
	}
	if len(e8m0Idx) > 0 {
		e8m0Shards, err := runViewDtypeOps(ctx, g.ranks, float8E8M0Dtype, true, func(r int) []uint64 {
			hs := make([]uint64, len(e8m0Idx))
			for j, k := range e8m0Idx {
				hs[j] = shards[r][k]
			}
			return hs
		})
		if err != nil {
			g.freeSliceBatches(ctx, shards, e8m0Shards)
			return nil, nil, err
		}
		for r := range g.ranks {
			for j, k := range e8m0Idx {
				shards[r][k] = e8m0Shards[r][j]
			}
		}
	}
	for r := range g.ranks {
		for i, s := range specs {
			if s.Sharded {
				bound[r][i] = shards[r][opIdx[s.Handle]]
			}
		}
	}
	return shards, bound, nil
}

// CallFunction fans out function execution across all rank sessions concurrently
// and returns rank 0's response. When the function has a registered speculative
// WhileLoop plan, CallFunction chooses one draft depth and drafter and sends
// that same choice to every rank in lockstep, then feeds rank 0's stats back to
// the controller.
func (g *TPSessionGroup) CallFunction(ctx context.Context, req *pb.CallFunctionRequest) (*pb.CallFunctionResponse, error) {
	reqs, err := prepareRankReqs(g, func(r int, rs TPRankSession) (*pb.CallFunctionRequest, error) {
		fn, ok := g.functions[req.GetHandle()]
		if !ok {
			return nil, status.Errorf(codes.NotFound, "function handle %d not found", req.GetHandle())
		}
		inputs, err := g.resolveHandlesLocked(req.GetInputHandles(), r)
		if err != nil {
			return nil, err
		}
		rReq := proto.CloneOf(req)
		rReq.SessionId, rReq.Handle, rReq.InputHandles = rs.SessionID, fn.rankHandles[r], inputs
		rReq.FreeHandles = g.freeHandlesLocked(req.GetFreeHandles(), r)
		return rReq, g.remapBatchOpsLocked(rReq.GetPrefixOps(), r)
	})
	if err != nil {
		return nil, err
	}
	ctrl := g.speculativeController()
	if depth, drafter, ok := chooseSpeculativeFields(ctrl, g.sessionID, req.GetHandle(), req.SpeculationDepth, req.SpeculationDrafter); ok {
		for _, rReq := range reqs {
			if depth != nil {
				rReq.SpeculationDepth = proto.Uint32(*depth)
			}
			if drafter != nil {
				rReq.SpeculationDrafter = drafter.Enum()
			}
		}
	}
	resp, err := fanOutTracked(ctx, g, func(c context.Context, r int, rs TPRankSession) (*pb.CallFunctionResponse, error) {
		return rs.Client.CallFunction(c, reqs[r])
	}, func(resp *pb.CallFunctionResponse) []uint64 {
		hs := make([]uint64, 0, len(resp.GetOutputs()))
		for _, out := range resp.GetOutputs() {
			if h := out.GetHandle(); h != 0 {
				hs = append(hs, h)
			}
		}
		return hs
	}, func(resps []*pb.CallFunctionResponse) error {
		for r := 1; r < len(resps); r++ {
			if got, want := len(resps[r].GetOutputs()), len(resps[0].GetOutputs()); got != want {
				return status.Errorf(codes.Internal, "tp rank %d returned %d outputs, rank 0 returned %d", r, got, want)
			}
		}
		return nil
	}, req.GetFreeHandles(), req.GetPrefixOps())
	if err != nil {
		return nil, err
	}
	if ctrl != nil {
		if stats := resp.GetSpeculation(); stats != nil {
			if decision, updated := ctrl.observe(g.sessionID, req.GetHandle(), stats); updated {
				klog.FromContext(ctx).V(2).Info(
					"Updated speculative while_loop plan",
					"session_id", g.sessionID,
					"handle", req.GetHandle(),
					"depth", decision.Depth,
					"reason", decision.Reason,
				)
			}
		}
	}
	return resp, nil
}

// FreeFunctions releases known function handles and their temporary weight-shard handles across all ranks.
func (g *TPSessionGroup) FreeFunctions(ctx context.Context, req *pb.FreeFunctionsRequest) (*pb.FreeFunctionsResponse, error) {
	rankShards := make([][]uint64, len(g.ranks))
	rankFns, err := prepareRankReqs(g, func(r int, _ TPRankSession) ([]uint64, error) {
		var fns []uint64
		for _, h := range req.GetHandles() {
			if fn, ok := g.functions[h]; ok {
				fns = append(fns, fn.rankHandles[r])
				if r < len(fn.shardHandles) {
					rankShards[r] = append(rankShards[r], fn.shardHandles[r]...)
				}
			}
		}
		return fns, nil
	})
	if err != nil || len(rankFns[0]) == 0 {
		return &pb.FreeFunctionsResponse{}, err
	}
	resps, err := fanOutRanks(ctx, g.ranks, func(c context.Context, r int, rs TPRankSession) (*pb.FreeFunctionsResponse, error) {
		resp, e := rs.Client.FreeFunctions(c, &pb.FreeFunctionsRequest{SessionId: rs.SessionID, Handles: rankFns[r]})
		if e != nil || len(rankShards[r]) == 0 {
			return resp, e
		}
		_, e = rs.Client.FreeTensors(c, &pb.FreeTensorsRequest{SessionId: rs.SessionID, Handles: rankShards[r]})
		return resp, e
	})
	if err != nil {
		return nil, err
	}
	g.mu.Lock()
	for _, h := range req.GetHandles() {
		delete(g.functions, h)
	}
	if g.speculativeLoops != nil {
		g.speculativeLoops.forgetFunctions(g.sessionID, req.GetHandles())
	}
	g.mu.Unlock()
	return resps[0], nil
}

// GetSessionStats queries rank 0 for session statistics, rewrites the response
// session ID to this group's logical session ID, and falls back to the group's
// device when unset. Rank 0's backend function handles are already the logical
// handles returned by DefineFunction.
func (g *TPSessionGroup) GetSessionStats(ctx context.Context, _ *pb.GetSessionStatsRequest) (*pb.GetSessionStatsResponse, error) {
	if err := g.checkOpen(); err != nil {
		return nil, err
	}
	resp, err := g.ranks[0].Client.GetSessionStats(ctx, &pb.GetSessionStatsRequest{SessionId: g.ranks[0].SessionID})
	if err != nil {
		return nil, tpRankStatusError(0, err)
	}
	out := proto.CloneOf(resp)
	if out == nil {
		out = &pb.GetSessionStatsResponse{}
	}
	out.SessionId = g.sessionID
	if out.GetDevice() == "" {
		out.Device = g.device
	}
	return out, nil
}

// CloseSession frees remaining temporary weight-shard handles and closes all
// rank sessions best-effort without canceling healthy siblings if one rank fails.
func (g *TPSessionGroup) CloseSession(ctx context.Context, _ *pb.CloseSessionRequest) (*pb.CloseSessionResponse, error) {
	g.mu.Lock()
	if g.closed {
		g.mu.Unlock()
		return &pb.CloseSessionResponse{}, nil
	}
	rankShards := make([][]uint64, len(g.ranks))
	for _, fn := range g.functions {
		for r := range fn.shardHandles {
			rankShards[r] = append(rankShards[r], fn.shardHandles[r]...)
		}
	}
	clear(g.functions)
	clear(g.tensorHandles)
	g.closed = true
	if g.speculativeLoops != nil {
		g.speculativeLoops.forgetSession(g.sessionID)
	}
	g.mu.Unlock()

	resps := make([]*pb.CloseSessionResponse, len(g.ranks))
	var wg sync.WaitGroup
	var firstOnce sync.Once
	var firstErr error
	for r, rs := range g.ranks {
		wg.Add(1)
		go func(rank int, rs TPRankSession) {
			defer wg.Done()
			if len(rankShards[rank]) > 0 {
				if _, e := rs.Client.FreeTensors(ctx, &pb.FreeTensorsRequest{SessionId: rs.SessionID, Handles: rankShards[rank]}); e != nil {
					klog.FromContext(ctx).V(1).Info("Failed to free TP shard handles before close", "session_id", rs.SessionID, "rank", rank, "err", e)
				}
			}
			resp, err := rs.Client.CloseSession(ctx, &pb.CloseSessionRequest{SessionId: rs.SessionID})
			resps[rank] = resp
			if err != nil {
				firstOnce.Do(func() { firstErr = tpRankStatusError(rank, err) })
			}
		}(r, rs)
	}
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	return resps[0], nil
}

func (g *TPSessionGroup) checkOpen() error {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed {
		return status.Errorf(codes.NotFound, "session %q not found", g.sessionID)
	}
	return nil
}

func (g *TPSessionGroup) resolveOpenHandleLocked(logical uint64, rank int) (uint64, error) {
	if g.closed {
		return 0, status.Errorf(codes.NotFound, "session %q not found", g.sessionID)
	}
	return g.resolveHandleLocked(logical, rank)
}

func prepareRankReqs[Req any](g *TPSessionGroup, build func(r int, rs TPRankSession) (Req, error)) ([]Req, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed {
		return nil, status.Errorf(codes.NotFound, "session %q not found", g.sessionID)
	}
	reqs := make([]Req, len(g.ranks))
	for r, rs := range g.ranks {
		var err error
		if reqs[r], err = build(r, rs); err != nil {
			return nil, err
		}
	}
	return reqs, nil
}

func fanOutTracked[Resp any](
	ctx context.Context, g *TPSessionGroup,
	call func(context.Context, int, TPRankSession) (Resp, error),
	extract func(Resp) []uint64, validate func([]Resp) error,
	freeHandles []uint64, ops []*pb.BatchOp,
) (Resp, error) {
	var zero Resp
	resps, err := fanOutRanks(ctx, g.ranks, call)
	perRank := make([][]uint64, len(resps))
	for r, resp := range resps {
		perRank[r] = extract(resp)
	}
	if err == nil && validate != nil {
		err = validate(resps)
	}
	if err != nil {
		g.freePartial(ctx, nil, perRank)
		return zero, err
	}
	g.recordHandleLists(perRank)
	g.dropHandles(freeHandles, ops)
	return resps[0], nil
}

func (g *TPSessionGroup) resolveHandleLocked(logical uint64, rank int) (uint64, error) {
	if perRank, ok := g.tensorHandles[logical]; ok {
		return perRank[rank], nil
	}
	if logical >= tpClientHandleMin {
		return logical, nil
	}
	return 0, status.Errorf(codes.NotFound, "tensor handle %d not found", logical)
}

func (g *TPSessionGroup) resolveHandlesLocked(logical []uint64, rank int) ([]uint64, error) {
	out := make([]uint64, len(logical))
	for i, h := range logical {
		var err error
		if out[i], err = g.resolveHandleLocked(h, rank); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (g *TPSessionGroup) freeHandlesLocked(logical []uint64, rank int) []uint64 {
	var out []uint64
	for _, h := range logical {
		if perRank, ok := g.tensorHandles[h]; ok {
			out = append(out, perRank[rank])
		} else if h >= tpClientHandleMin {
			out = append(out, h)
		}
	}
	return out
}

func (g *TPSessionGroup) recordHandleLists(perRank [][]uint64) {
	if len(perRank) == 0 || len(perRank[0]) == 0 {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
outer:
	for i, h0 := range perRank[0] {
		if h0 == 0 {
			continue
		}
		mapped := make([]uint64, len(perRank))
		for r := range perRank {
			if i >= len(perRank[r]) || perRank[r][i] == 0 {
				continue outer
			}
			mapped[r] = perRank[r][i]
		}
		g.tensorHandles[h0] = mapped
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

func (g *TPSessionGroup) remapArgsLocked(args []*pb.OpArg, kwargs []*pb.NamedOpArg, rank int) error {
	for _, a := range args {
		switch k := a.GetKind().(type) {
		case *pb.OpArg_TensorHandle:
			h, err := g.resolveHandleLocked(k.TensorHandle, rank)
			if err != nil {
				return err
			}
			k.TensorHandle = h
		case *pb.OpArg_SequenceVal:
			if err := g.remapArgsLocked(k.SequenceVal.GetItems(), nil, rank); err != nil {
				return err
			}
		}
	}
	for _, kw := range kwargs {
		if err := g.remapArgsLocked([]*pb.OpArg{kw.GetValue()}, nil, rank); err != nil {
			return err
		}
	}
	return nil
}

func (g *TPSessionGroup) remapBatchOpsLocked(ops []*pb.BatchOp, rank int) error {
	for _, op := range ops {
		if err := g.remapArgsLocked(op.GetArgs(), op.GetKwargs(), rank); err != nil {
			return err
		}
		op.FreeHandles = g.freeHandlesLocked(op.GetFreeHandles(), rank)
	}
	return nil
}

func (g *TPSessionGroup) remapStreamOpLocked(op *pb.StreamRunOp, rank int) error {
	if err := g.remapArgsLocked(op.GetArgs(), op.GetKwargs(), rank); err != nil {
		return err
	}
	op.FreeHandles = g.freeHandlesLocked(op.GetFreeHandles(), rank)
	return nil
}

func streamRequestID(req *pb.StreamRequest) uint64 {
	if gt := req.GetGetTensor(); gt != nil {
		return gt.GetRequestId()
	}
	return req.GetSync().GetRequestId()
}

type tpRankStreamEvent struct {
	rank int
	resp *pb.StreamResponse
	err  error
}

func (g *TPSessionGroup) openRankStreams(ctx context.Context, cancel context.CancelFunc) ([]pb.TensorWorker_TensorStreamClient, string, *pb.StreamErrorReply, error) {
	streams := make([]pb.TensorWorker_TensorStreamClient, len(g.ranks))
	var device string
	var wg sync.WaitGroup
	var firstOnce sync.Once
	var firstErrReply *pb.StreamErrorReply
	var firstErr error
	fail := func(rank int, er *pb.StreamErrorReply, err error) {
		firstOnce.Do(func() {
			if er != nil {
				firstErrReply = proto.CloneOf(er)
				firstErrReply.Message = fmt.Sprintf("tp rank %d: %s", rank, er.GetMessage())
			} else {
				firstErr = tpRankStatusError(rank, err)
			}
			cancel()
		})
	}
	for r, rs := range g.ranks {
		wg.Add(1)
		go func(rank int, rs TPRankSession) {
			defer wg.Done()
			st, err := rs.Client.TensorStream(ctx)
			if err != nil {
				fail(rank, nil, err)
				return
			}
			streams[rank] = st
			if err := st.Send(&pb.StreamRequest{Frame: &pb.StreamRequest_OpenStream{OpenStream: &pb.StreamOpen{SessionId: rs.SessionID}}}); err != nil && !errors.Is(err, io.EOF) {
				fail(rank, nil, err)
				return
			}
			resp, err := st.Recv()
			if err != nil {
				if errors.Is(err, io.EOF) {
					err = status.Error(codes.Internal, "stream closed before stream_opened")
				}
				fail(rank, nil, err)
				return
			}
			if er := resp.GetErrorReply(); er != nil {
				fail(rank, er, nil)
			} else if opened := resp.GetStreamOpened(); opened == nil {
				fail(rank, nil, status.Error(codes.Internal, "expected stream_opened response"))
			} else if rank == 0 {
				device = opened.GetDevice()
			}
		}(r, rs)
	}
	wg.Wait()
	if firstErrReply != nil || firstErr != nil {
		for rank, st := range streams {
			if st == nil {
				continue
			}
			if err := st.CloseSend(); err != nil && !errors.Is(err, io.EOF) {
				klog.FromContext(ctx).V(1).Info("Failed to close rolled-back TP rank stream", "session_id", g.sessionID, "rank", rank, "error", err)
			}
		}
		return nil, "", firstErrReply, firstErr
	}
	return streams, device, nil, nil
}

func (g *TPSessionGroup) prepareStreamFrame(req *pb.StreamRequest) ([]*pb.StreamRequest, []uint64, bool, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed {
		return nil, nil, false, status.Errorf(codes.NotFound, "session %q not found", g.sessionID)
	}
	n := len(g.ranks)
	reqs := make([]*pb.StreamRequest, n)
	var drop []uint64
	recordDrop := func(hs []uint64) {
		for _, h := range hs {
			if _, ok := g.tensorHandles[h]; ok {
				drop = append(drop, h)
			}
		}
	}
	isBarrier := false
	switch f := req.GetFrame().(type) {
	case *pb.StreamRequest_OpenStream:
		return nil, nil, false, status.Error(codes.InvalidArgument, "open_stream may only be sent as the first frame")
	case *pb.StreamRequest_InternOp, *pb.StreamRequest_PutTensor:
		for r := range n {
			reqs[r] = req
		}
	case *pb.StreamRequest_Sync:
		isBarrier = true
		for r := range n {
			reqs[r] = req
		}
	case *pb.StreamRequest_RunOp:
		for r := range n {
			rReq := proto.CloneOf(req)
			if err := g.remapStreamOpLocked(rReq.GetRunOp(), r); err != nil {
				return nil, nil, false, err
			}
			reqs[r] = rReq
		}
		recordDrop(f.RunOp.GetFreeHandles())
	case *pb.StreamRequest_RunOpsBatch:
		for r := range n {
			rReq := proto.CloneOf(req)
			batch := rReq.GetRunOpsBatch()
			for _, op := range batch.GetOps() {
				if err := g.remapStreamOpLocked(op, r); err != nil {
					return nil, nil, false, err
				}
			}
			batch.FreeHandles = g.freeHandlesLocked(batch.GetFreeHandles(), r)
			reqs[r] = rReq
		}
		recordDrop(f.RunOpsBatch.GetFreeHandles())
		for _, op := range f.RunOpsBatch.GetOps() {
			recordDrop(op.GetFreeHandles())
		}
	case *pb.StreamRequest_FreeHandles:
		for r := range n {
			reqs[r] = &pb.StreamRequest{Frame: &pb.StreamRequest_FreeHandles{
				FreeHandles: &pb.StreamFreeHandles{Handles: g.freeHandlesLocked(f.FreeHandles.GetHandles(), r)},
			}}
		}
		recordDrop(f.FreeHandles.GetHandles())
	case *pb.StreamRequest_CallFunction:
		fn, ok := g.functions[f.CallFunction.GetFunctionHandle()]
		if !ok {
			return nil, nil, false, status.Errorf(codes.NotFound, "function handle %d not found", f.CallFunction.GetFunctionHandle())
		}
		for r := range n {
			inputs, err := g.resolveHandlesLocked(f.CallFunction.GetInputHandles(), r)
			if err != nil {
				return nil, nil, false, err
			}
			rReq := proto.CloneOf(req)
			cf := rReq.GetCallFunction()
			cf.FunctionHandle, cf.InputHandles, cf.FreeHandles = fn.rankHandles[r], inputs, g.freeHandlesLocked(cf.GetFreeHandles(), r)
			reqs[r] = rReq
		}
		if depth, drafter, ok := chooseSpeculativeFields(g.speculativeLoops, g.sessionID, f.CallFunction.GetFunctionHandle(), f.CallFunction.SpeculationDepth, f.CallFunction.SpeculationDrafter); ok {
			for _, rReq := range reqs {
				cf := rReq.GetCallFunction()
				if depth != nil {
					cf.SpeculationDepth = proto.Uint32(*depth)
				}
				if drafter != nil {
					cf.SpeculationDrafter = drafter.Enum()
				}
			}
		}
		recordDrop(f.CallFunction.GetFreeHandles())
	case *pb.StreamRequest_GetTensor:
		isBarrier = true
		h0, err := g.resolveHandleLocked(f.GetTensor.GetHandle(), 0)
		if err != nil {
			return nil, nil, false, err
		}
		reqs[0] = &pb.StreamRequest{Frame: &pb.StreamRequest_GetTensor{
			GetTensor: &pb.StreamGetTensor{RequestId: f.GetTensor.GetRequestId(), Handle: h0},
		}}
		syncReq := &pb.StreamRequest{Frame: &pb.StreamRequest_Sync{
			Sync: &pb.StreamSync{RequestId: f.GetTensor.GetRequestId(), Wait: proto.Bool(true)},
		}}
		for r := 1; r < n; r++ {
			reqs[r] = syncReq
		}
	default:
		return nil, nil, false, status.Error(codes.InvalidArgument, "StreamRequest frame is required")
	}
	return reqs, drop, isBarrier, nil
}

type tpStreamProxy struct {
	group        *TPSessionGroup
	stream       grpc.BidiStreamingServer[pb.StreamRequest, pb.StreamResponse]
	ctx          context.Context
	cancel       context.CancelFunc
	sendChs      []chan *pb.StreamRequest
	acks         []chan struct{}
	events       chan tpRankStreamEvent
	asyncErrCh   chan error
	localErrCh   chan *pb.StreamErrorReply
	dropsMu      sync.Mutex
	tailDrops    []uint64
	barrierDrops [][]uint64
}

func (p *tpStreamProxy) recordAsyncErr(err error) {
	select {
	case p.asyncErrCh <- err:
	default:
	}
	p.cancel()
}

func (p *tpStreamProxy) firstAsync(fallback error) error {
	select {
	case err := <-p.asyncErrCh:
		return err
	default:
		return fallback
	}
}

func (p *tpStreamProxy) queueDrops(drop []uint64, isBarrier bool) {
	p.dropsMu.Lock()
	if len(drop) > 0 {
		p.tailDrops = append(p.tailDrops, drop...)
	}
	if isBarrier {
		p.barrierDrops = append(p.barrierDrops, p.tailDrops)
		p.tailDrops = nil
	}
	p.dropsMu.Unlock()
}

func (p *tpStreamProxy) commitBarrierDrops() {
	p.dropsMu.Lock()
	var drop []uint64
	if len(p.barrierDrops) > 0 {
		drop = p.barrierDrops[0]
		p.barrierDrops = p.barrierDrops[1:]
	}
	p.dropsMu.Unlock()
	p.group.dropHandles(drop, nil)
}

func (p *tpStreamProxy) commitRemainingDrops() {
	p.dropsMu.Lock()
	var drop []uint64
	for _, batch := range p.barrierDrops {
		drop = append(drop, batch...)
	}
	drop = append(drop, p.tailDrops...)
	p.barrierDrops, p.tailDrops = nil, nil
	p.dropsMu.Unlock()
	p.group.dropHandles(drop, nil)
}

func (p *tpStreamProxy) startRankPumps(rankStreams []pb.TensorWorker_TensorStreamClient, wg *sync.WaitGroup) {
	for r, rs := range rankStreams {
		p.sendChs[r], p.acks[r] = make(chan *pb.StreamRequest, 64), make(chan struct{}, 1)
		wg.Add(2)
		go func(rank int, st pb.TensorWorker_TensorStreamClient, ch <-chan *pb.StreamRequest) {
			defer wg.Done()
			for {
				select {
				case <-p.ctx.Done():
					return
				case req, ok := <-ch:
					if !ok {
						if err := st.CloseSend(); err != nil && !errors.Is(err, io.EOF) {
							p.recordAsyncErr(tpRankStatusError(rank, err))
						}
						return
					}
					if err := st.Send(req); err != nil {
						if !errors.Is(err, io.EOF) {
							p.recordAsyncErr(tpRankStatusError(rank, err))
						}
						return
					}
				}
			}
		}(r, rs, p.sendChs[r])
		go func(rank int, st pb.TensorWorker_TensorStreamClient, ack <-chan struct{}) {
			defer wg.Done()
			for {
				resp, err := st.Recv()
				select {
				case p.events <- tpRankStreamEvent{rank: rank, resp: resp, err: err}:
				case <-p.ctx.Done():
					return
				}
				if err != nil || resp.GetErrorReply() != nil {
					return
				}
				select {
				case <-ack:
				case <-p.ctx.Done():
					return
				}
			}
		}(r, rs, p.acks[r])
	}
}

func (p *tpStreamProxy) forwardClientFrames() {
	closeSendChs := func() {
		for _, ch := range p.sendChs {
			close(ch)
		}
	}
	for frameIdx := uint64(1); ; frameIdx++ {
		req, err := p.stream.Recv()
		if p.ctx.Err() != nil {
			return
		}
		if errors.Is(err, io.EOF) {
			closeSendChs()
			return
		}
		if err != nil {
			p.recordAsyncErr(err)
			return
		}
		rankReqs, drop, isBarrier, err := p.group.prepareStreamFrame(req)
		if err != nil {
			st := status.Convert(err)
			p.localErrCh <- &pb.StreamErrorReply{
				RequestId: streamRequestID(req), FrameIndex: frameIdx,
				Code: int32(st.Code()), Message: st.Message(),
			}
			closeSendChs()
			return
		}
		p.queueDrops(drop, isBarrier)
		for r, rReq := range rankReqs {
			select {
			case p.sendChs[r] <- rReq:
			case <-p.ctx.Done():
				return
			}
		}
	}
}

func (p *tpStreamProxy) collectReplies() error {
	n := len(p.acks)
	for {
		replies := make([]*pb.StreamResponse, n)
		eofCount := 0
		for range n {
			var ev tpRankStreamEvent
			select {
			case ev = <-p.events:
			case <-p.ctx.Done():
				return p.firstAsync(p.ctx.Err())
			}
			if errors.Is(ev.err, io.EOF) {
				eofCount++
				continue
			}
			if ev.err != nil {
				return p.firstAsync(tpRankStatusError(ev.rank, ev.err))
			}
			if er := ev.resp.GetErrorReply(); er != nil {
				reply := proto.CloneOf(ev.resp)
				reply.GetErrorReply().Message = fmt.Sprintf("tp rank %d: %s", ev.rank, er.GetMessage())
				return p.stream.Send(reply)
			}
			if ev.resp.GetGetTensorReply() == nil && ev.resp.GetSyncReply() == nil {
				return status.Errorf(codes.Internal, "tp rank %d: unexpected stream response", ev.rank)
			}
			replies[ev.rank] = ev.resp
		}
		if eofCount == n {
			select {
			case er := <-p.localErrCh:
				return p.stream.Send(&pb.StreamResponse{Frame: &pb.StreamResponse_ErrorReply{ErrorReply: er}})
			default:
			}
			if err := p.firstAsync(nil); err != nil {
				return err
			}
			p.commitRemainingDrops()
			return nil
		}
		if eofCount > 0 {
			return status.Errorf(codes.Internal, "tp rank %d: stream closed unexpectedly", slices.Index(replies, nil))
		}
		p.commitBarrierDrops()
		if ctrl := p.group.speculativeController(); ctrl != nil {
			for _, upd := range replies[0].GetGetTensorReply().GetSpeculationUpdates() {
				ctrl.observe(p.group.sessionID, upd.GetFunctionHandle(), upd.GetStats())
			}
			for _, upd := range replies[0].GetSyncReply().GetSpeculationUpdates() {
				ctrl.observe(p.group.sessionID, upd.GetFunctionHandle(), upd.GetStats())
			}
		}
		if err := p.stream.Send(replies[0]); err != nil {
			return err
		}
		for _, ack := range p.acks {
			ack <- struct{}{}
		}
	}
}

// serveTensorStream fans a bidirectional TensorStream out across every rank
// session in this group after the caller consumes frame 0 (StreamOpen).
func (g *TPSessionGroup) serveTensorStream(stream grpc.BidiStreamingServer[pb.StreamRequest, pb.StreamResponse]) error {
	if err := g.checkOpen(); err != nil {
		st := status.Convert(err)
		return sendStreamErrorReply(stream, 0, st.Code(), st.Message())
	}
	rankCtx, cancelRanks := context.WithCancel(stream.Context())
	defer cancelRanks()

	rankStreams, device, openErrReply, openErr := g.openRankStreams(rankCtx, cancelRanks)
	if openErrReply != nil {
		return stream.Send(&pb.StreamResponse{Frame: &pb.StreamResponse_ErrorReply{ErrorReply: openErrReply}})
	}
	if openErr != nil {
		return openErr
	}
	if device == "" {
		device = g.device
	}
	if err := stream.Send(&pb.StreamResponse{
		Frame: &pb.StreamResponse_StreamOpened{StreamOpened: &pb.StreamOpened{SessionId: g.sessionID, Device: device}},
	}); err != nil {
		return err
	}

	n := len(rankStreams)
	proxy := &tpStreamProxy{
		group: g, stream: stream, ctx: rankCtx, cancel: cancelRanks,
		sendChs: make([]chan *pb.StreamRequest, n), acks: make([]chan struct{}, n),
		events: make(chan tpRankStreamEvent, n), asyncErrCh: make(chan error, 1), localErrCh: make(chan *pb.StreamErrorReply, 1),
	}
	var wg sync.WaitGroup
	defer func() {
		cancelRanks()
		wg.Wait()
	}()
	proxy.startRankPumps(rankStreams, &wg)
	go proxy.forwardClientFrames()
	return proxy.collectReplies()
}

func collectResultHandles(results ...*pb.OpResult) []uint64 {
	var out []uint64
	for _, res := range results {
		if h := res.GetTensor().GetHandle(); h != 0 {
			out = append(out, h)
		}
		out = append(out, collectResultHandles(res.GetSequenceVal().GetItems()...)...)
	}
	return out
}

func (g *TPSessionGroup) freePartial(ctx context.Context, fnHandles []uint64, tensorHandles [][]uint64) {
	cleanCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), workerDiagnosticTimeout)
	defer cancel()
	log := klog.FromContext(cleanCtx)
	var wg sync.WaitGroup
	for r, rs := range g.ranks {
		wg.Add(1)
		go func(rank int, rs TPRankSession) {
			defer wg.Done()
			if rank < len(fnHandles) && fnHandles[rank] != 0 {
				if _, e := rs.Client.FreeFunctions(cleanCtx, &pb.FreeFunctionsRequest{SessionId: rs.SessionID, Handles: []uint64{fnHandles[rank]}}); e != nil {
					log.V(1).Info("Failed to roll back TP function handle", "session_id", rs.SessionID, "rank", rank, "err", e)
				}
			}
			if rank < len(tensorHandles) && len(tensorHandles[rank]) > 0 {
				if _, e := rs.Client.FreeTensors(cleanCtx, &pb.FreeTensorsRequest{SessionId: rs.SessionID, Handles: tensorHandles[rank]}); e != nil {
					log.V(1).Info("Failed to roll back TP tensor handles", "session_id", rs.SessionID, "rank", rank, "err", e)
				}
			}
		}(r, rs)
	}
	wg.Wait()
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
			resps[rank] = res
			if err != nil {
				firstOnce.Do(func() {
					firstErr = fmt.Errorf("tp rank %d: %w", rank, err)
					cancel()
				})
			}
		}(r, rs)
	}
	wg.Wait()
	return resps, firstErr
}
