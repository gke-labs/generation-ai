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
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
	"time"

	"google.golang.org/protobuf/proto"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	minWorkerRecipeReplayRuns     = 2
	defaultWorkerRecipeWarmupRuns = 2
	defaultWorkerRecipeTimedRuns  = 5
)

// WorkerRecipeConfig configures live TensorWorker-backed recipe validation and benchmarking.
type WorkerRecipeConfig struct {
	// Client is the TensorWorker gRPC client used to execute and clean up temporary graphs.
	Client pb.TensorWorkerClient
	// SessionID identifies the target worker session. When empty, the validator and evaluator read DefineFunctionRequest.SessionId.
	SessionID string
	// InputHandles lists the sample dynamic input tensor handles passed to CallFunction.
	InputHandles []uint64
	// Tolerance overrides DefaultTensorTolerance for numerical validation when non-zero.
	Tolerance TensorTolerance
	// ReplayRuns sets the CallFunction invocations verified per candidate. Values below 2 default to 2 to catch replay and buffer-aliasing bugs.
	ReplayRuns int
	// WarmupRuns sets the untimed warmup invocations run before timing. Values <= 0 use defaultWorkerRecipeWarmupRuns.
	WarmupRuns int
	// TimedRuns sets the timed invocations averaged into MicrosPerStep. Values <= 0 use defaultWorkerRecipeTimedRuns.
	TimedRuns int
	// TokensPerStep sets the tokens produced per step for TokensPerSec. Zero defaults to 1.
	TokensPerStep float64
	// now returns the current time for step timing and defaults to time.Now when nil.
	now func() time.Time
}

// NewWorkerRecipeValidator returns an OptimizationRecipeValidator that runs the
// unoptimized baseline once on the target worker session, caches its output
// tensors, and checks at least two CallFunction replays of each candidate graph.
func NewWorkerRecipeValidator(ctx context.Context, cfg WorkerRecipeConfig) OptimizationRecipeValidator {
	if ctx == nil {
		ctx = context.Background()
	}
	inputHandles, replayRuns := slices.Clone(cfg.InputHandles), max(cfg.ReplayRuns, minWorkerRecipeReplayRuns)
	var (
		mu            sync.Mutex
		hasBaseline   bool
		cachedSession string
		cachedFP      string
		cachedBounds  []uint64
		baseOutputs   []*pb.GetTensorResponse
	)
	return func(baseline, candidate *pb.DefineFunctionRequest, _ OptimizationRecipe) error {
		sessionID, err := validateWorkerRecipeTarget(cfg.Client, cfg.SessionID, inputHandles, candidate, baseline)
		if err != nil {
			return err
		}
		refOutputs, err := func() ([]*pb.GetTensorResponse, error) {
			mu.Lock()
			defer mu.Unlock()
			fp := functionGraphSignature(baseline)
			if hasBaseline && cachedSession == sessionID && cachedFP == fp && slices.Equal(cachedBounds, baseline.GetBoundInputHandles()) {
				return baseOutputs, nil
			}
			fnHandle, err := defineTempWorkerFunction(ctx, cfg.Client, sessionID, baseline)
			if err != nil {
				return nil, fmt.Errorf("define baseline: %w", err)
			}
			defer freeWorkerFunction(ctx, cfg.Client, sessionID, fnHandle)
			outs, err := callAndReadWorkerOutputs(ctx, cfg.Client, sessionID, fnHandle, inputHandles)
			if err != nil {
				return nil, fmt.Errorf("baseline execution: %w", err)
			}
			cachedSession, cachedFP, cachedBounds, baseOutputs, hasBaseline = sessionID, fp, slices.Clone(baseline.GetBoundInputHandles()), outs, true
			return outs, nil
		}()
		if err != nil {
			return err
		}
		candHandle, err := defineTempWorkerFunction(ctx, cfg.Client, sessionID, candidate)
		if err != nil {
			return fmt.Errorf("define candidate: %w", err)
		}
		defer freeWorkerFunction(ctx, cfg.Client, sessionID, candHandle)
		for run := range replayRuns {
			candOutputs, err := callAndReadWorkerOutputs(ctx, cfg.Client, sessionID, candHandle, inputHandles)
			if err != nil {
				return fmt.Errorf("candidate replay %d: %w", run+1, err)
			}
			if len(candOutputs) != len(refOutputs) {
				return fmt.Errorf("candidate replay %d output count mismatch: baseline=%d candidate=%d", run+1, len(refOutputs), len(candOutputs))
			}
			for i := range refOutputs {
				if err := CheckTensorClose(refOutputs[i], candOutputs[i], cfg.Tolerance); err != nil {
					return fmt.Errorf("candidate replay %d output %d: %w", run+1, i, err)
				}
			}
		}
		return nil
	}
}

// NewWorkerRecipeEvaluator returns an OptimizationRecipeEvaluator that defines
// each verified candidate on the target worker session, runs warmup and timed
// CallFunction iterations, computes latency and throughput, and frees temporary handles.
func NewWorkerRecipeEvaluator(ctx context.Context, cfg WorkerRecipeConfig) OptimizationRecipeEvaluator {
	if ctx == nil {
		ctx = context.Background()
	}
	inputHandles := slices.Clone(cfg.InputHandles)
	warmupRuns, timedRuns, tokensPerStep, now := cfg.WarmupRuns, cfg.TimedRuns, cfg.TokensPerStep, cfg.now
	if warmupRuns <= 0 {
		warmupRuns = defaultWorkerRecipeWarmupRuns
	}
	if timedRuns <= 0 {
		timedRuns = defaultWorkerRecipeTimedRuns
	}
	if tokensPerStep == 0 {
		tokensPerStep = 1
	}
	if now == nil {
		now = time.Now
	}
	return func(rewritten *pb.DefineFunctionRequest, _ OptimizationRecipe) (float64, float64, error) {
		if math.IsNaN(tokensPerStep) || math.IsInf(tokensPerStep, 0) || tokensPerStep <= 0 {
			return 0, 0, fmt.Errorf("invalid tokens_per_step %v", tokensPerStep)
		}
		sessionID, err := validateWorkerRecipeTarget(cfg.Client, cfg.SessionID, inputHandles, rewritten)
		if err != nil {
			return 0, 0, err
		}
		fnHandle, err := defineTempWorkerFunction(ctx, cfg.Client, sessionID, rewritten)
		if err != nil {
			return 0, 0, fmt.Errorf("define candidate: %w", err)
		}
		defer freeWorkerFunction(ctx, cfg.Client, sessionID, fnHandle)
		callReq := &pb.CallFunctionRequest{SessionId: sessionID, Handle: fnHandle, InputHandles: inputHandles}
		for i := range warmupRuns {
			resp, err := cfg.Client.CallFunction(ctx, callReq)
			if err != nil {
				return 0, 0, fmt.Errorf("warmup call %d: %w", i+1, err)
			}
			freeWorkerTensors(ctx, cfg.Client, sessionID, outputTensorHandles(resp))
		}
		if _, err := cfg.Client.Sync(ctx, &pb.SyncRequest{SessionId: sessionID}); err != nil {
			return 0, 0, fmt.Errorf("pre-timing sync: %w", err)
		}
		var timedOutputs []uint64
		defer func() { freeWorkerTensors(ctx, cfg.Client, sessionID, timedOutputs) }()
		start := now()
		for i := range timedRuns {
			resp, err := cfg.Client.CallFunction(ctx, callReq)
			if err != nil {
				return 0, 0, fmt.Errorf("timed call %d: %w", i+1, err)
			}
			timedOutputs = append(timedOutputs, outputTensorHandles(resp)...)
		}
		if _, err := cfg.Client.Sync(ctx, &pb.SyncRequest{SessionId: sessionID}); err != nil {
			return 0, 0, fmt.Errorf("post-timing sync: %w", err)
		}
		elapsed := now().Sub(start)
		if elapsed <= 0 {
			return 0, 0, errors.New("non-positive measured step latency")
		}
		microsPerStep := float64(elapsed) / (float64(time.Microsecond) * float64(timedRuns))
		return microsPerStep, tokensPerStep * 1e6 / microsPerStep, nil
	}
}

func validateWorkerRecipeTarget(client pb.TensorWorkerClient, explicitSession string, inputHandles []uint64, reqs ...*pb.DefineFunctionRequest) (string, error) {
	if client == nil {
		return "", errors.New("worker client is required")
	}
	sessionID := strings.TrimSpace(explicitSession)
	for _, r := range reqs {
		if r == nil {
			return "", errors.New("DefineFunctionRequest is required")
		}
		if sessionID == "" {
			sessionID = strings.TrimSpace(r.GetSessionId())
		}
		if len(inputHandles) != int(r.GetNumInputs()) {
			return "", fmt.Errorf("sample input handle count %d does not match function inputs %d", len(inputHandles), r.GetNumInputs())
		}
	}
	if sessionID == "" {
		return "", errors.New("worker session_id is required")
	}
	return sessionID, nil
}

func defineTempWorkerFunction(ctx context.Context, client pb.TensorWorkerClient, sessionID string, req *pb.DefineFunctionRequest) (uint64, error) {
	defReq := proto.CloneOf(req)
	defReq.SessionId = sessionID
	resp, err := client.DefineFunction(ctx, defReq)
	if err != nil {
		return 0, err
	}
	if resp.GetHandle() == 0 {
		return 0, errors.New("DefineFunction returned zero handle")
	}
	return resp.GetHandle(), nil
}

func callAndReadWorkerOutputs(ctx context.Context, client pb.TensorWorkerClient, sessionID string, fnHandle uint64, inputHandles []uint64) ([]*pb.GetTensorResponse, error) {
	callResp, err := client.CallFunction(ctx, &pb.CallFunctionRequest{SessionId: sessionID, Handle: fnHandle, InputHandles: inputHandles})
	if err != nil {
		return nil, err
	}
	defer freeWorkerTensors(ctx, client, sessionID, outputTensorHandles(callResp))
	outputs := make([]*pb.GetTensorResponse, len(callResp.GetOutputs()))
	for i, meta := range callResp.GetOutputs() {
		h := meta.GetHandle()
		if h == 0 {
			return nil, fmt.Errorf("CallFunction returned zero handle for output %d", i)
		}
		tensorResp, err := client.GetTensor(ctx, &pb.GetTensorRequest{SessionId: sessionID, Handle: h})
		if err != nil {
			return nil, fmt.Errorf("GetTensor output %d (handle %d): %w", i, h, err)
		}
		outputs[i] = tensorResp
	}
	return outputs, nil
}

func outputTensorHandles(resp *pb.CallFunctionResponse) []uint64 {
	handles := make([]uint64, 0, len(resp.GetOutputs()))
	for _, meta := range resp.GetOutputs() {
		if h := meta.GetHandle(); h != 0 {
			handles = append(handles, h)
		}
	}
	return handles
}

func freeWorkerFunction(ctx context.Context, client pb.TensorWorkerClient, sessionID string, handle uint64) {
	if handle == 0 {
		return
	}
	freeCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), workerDiagnosticTimeout)
	defer cancel()
	if _, err := client.FreeFunctions(freeCtx, &pb.FreeFunctionsRequest{SessionId: sessionID, Handles: []uint64{handle}}); err != nil {
		klog.FromContext(ctx).Error(err, "Failed to free temporary recipe search function handle", "session_id", sessionID, "handle", handle)
	}
}

func freeWorkerTensors(ctx context.Context, client pb.TensorWorkerClient, sessionID string, handles []uint64) {
	if len(handles) == 0 {
		return
	}
	freeCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), workerDiagnosticTimeout)
	defer cancel()
	if _, err := client.FreeTensors(freeCtx, &pb.FreeTensorsRequest{SessionId: sessionID, Handles: handles}); err != nil {
		klog.FromContext(ctx).Error(err, "Failed to free temporary recipe search tensor handles", "session_id", sessionID, "handles", len(handles))
	}
}
