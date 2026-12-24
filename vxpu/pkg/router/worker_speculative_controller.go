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
	"slices"
	"strings"
	"sync"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

const (
	speculativeProbeInterval    = 32
	speculativeStatsDecayWindow = 1024
)

// speculativeFnKey identifies one DefineFunction handle in one worker session.
type speculativeFnKey struct {
	// sessionID identifies the owning TensorWorker session.
	sessionID string
	// handle identifies the defined function handle within that session.
	handle uint64
}

// speculativeFnState tracks live per-position acceptance counts, step timings,
// and the current Go-selected draft depth for one speculative DefineFunction.
type speculativeFnState struct {
	// maxDepth is the maximum draft depth supported by verify_body.
	maxDepth int32
	// initialDepth is the initial depth used on startup and periodic probes.
	initialDepth int32
	// currentDepth is the active Go-selected draft depth in [0, maxDepth].
	currentDepth int32
	// draftedByPos holds cumulative draft proposals at each draft position.
	draftedByPos []int64
	// acceptedByPos holds cumulative accepted drafts at each draft position.
	acceptedByPos []int64
	// baseStepCount is the number of timed single-token fallback steps.
	baseStepCount int64
	// baseStepTotalMs is the cumulative wall time of single-token steps in ms.
	baseStepTotalMs float64
	// verifyStepCount is the number of timed multi-token verify steps.
	verifyStepCount int64
	// verifyStepTotalMs is the cumulative wall time of verify steps in ms.
	verifyStepTotalMs float64
	// draftStepTotalMs is the cumulative wall time spent proposing n-gram drafts.
	draftStepTotalMs float64
	// callsSinceDisabled counts consecutive depth-0 calls between probe attempts.
	callsSinceDisabled int64
}

// speculativeLoopController owns adaptive speculation depth selection in Go for
// DefineFunction WhileLoopOp functions, reusing kernelplan.ChooseSpeculationDepth.
type speculativeLoopController struct {
	mu  sync.Mutex
	fns map[speculativeFnKey]*speculativeFnState
}

func (c *speculativeLoopController) register(sessionID string, handle uint64, maxDepth, initialDepth int32) {
	if sessionID == "" || handle == 0 || maxDepth <= 0 {
		return
	}
	initD := min(max(initialDepth, 0), maxDepth)
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.fns == nil {
		c.fns = make(map[speculativeFnKey]*speculativeFnState)
	}
	c.fns[speculativeFnKey{sessionID: sessionID, handle: handle}] = &speculativeFnState{
		maxDepth:      maxDepth,
		initialDepth:  initD,
		currentDepth:  initD,
		draftedByPos:  make([]int64, maxDepth),
		acceptedByPos: make([]int64, maxDepth),
	}
}

func (c *speculativeLoopController) chooseDepth(sessionID string, handle uint64) (uint32, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	st := c.fns[speculativeFnKey{sessionID: sessionID, handle: handle}]
	if st == nil {
		return 0, false
	}
	if st.currentDepth == 0 && st.callsSinceDisabled >= speculativeProbeInterval {
		// Periodically probe with a fresh window so long-lived sessions recover if workload shifts.
		st.callsSinceDisabled = 0
		clear(st.draftedByPos)
		clear(st.acceptedByPos)
		st.baseStepCount = 0
		st.baseStepTotalMs = 0
		st.verifyStepCount = 0
		st.verifyStepTotalMs = 0
		st.draftStepTotalMs = 0
		st.currentDepth = st.initialDepth
	}
	return uint32(st.currentDepth), true
}

func (c *speculativeLoopController) observe(sessionID string, handle uint64, stats *pb.SpeculationRunStats) (kernelplan.SpeculationDecision, bool) {
	if stats == nil {
		return kernelplan.SpeculationDecision{}, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	st := c.fns[speculativeFnKey{sessionID: sessionID, handle: handle}]
	if st == nil {
		return kernelplan.SpeculationDecision{}, false
	}
	if stats.GetActiveDepth() == 0 {
		if st.currentDepth == 0 {
			st.callsSinceDisabled++
		}
		return kernelplan.SpeculationDecision{}, false
	}

	accumulateSpeculationStats(st, stats)
	if len(st.draftedByPos) == 0 || st.draftedByPos[0] <= 0 {
		return kernelplan.SpeculationDecision{}, false
	}
	acc := &kernelplan.SpeculationAcceptance{
		DraftedByPosition:  slices.Clone(st.draftedByPos),
		AcceptedByPosition: slices.Clone(st.acceptedByPos),
	}
	decision := kernelplan.ChooseSpeculationDepth(st.maxDepth, acc, speculativeLoopCost(st), true)
	st.currentDepth = decision.Depth
	if decision.Depth > 0 {
		st.callsSinceDisabled = 0
	}
	return decision, true
}

func accumulateSpeculationStats(st *speculativeFnState, stats *pb.SpeculationRunStats) {
	drafted := stats.GetDraftedByPosition()
	accepted := stats.GetAcceptedByPosition()
	n := min(len(st.draftedByPos), min(len(drafted), len(accepted)))
	for i := range n {
		if drafted[i] > 0 {
			st.draftedByPos[i] += drafted[i]
		}
		if accepted[i] > 0 {
			st.acceptedByPos[i] += accepted[i]
		}
	}
	st.baseStepCount += max(stats.GetBaseStepCount(), 0)
	st.baseStepTotalMs += max(stats.GetBaseStepTotalMs(), 0)
	st.verifyStepCount += max(stats.GetVerifyStepCount(), 0)
	st.verifyStepTotalMs += max(stats.GetVerifyStepTotalMs(), 0)
	st.draftStepTotalMs += max(stats.GetDraftStepTotalMs(), 0)

	// Apply exponential window decay so recent workload acceptance shifts take effect.
	if len(st.draftedByPos) > 0 && st.draftedByPos[0] > speculativeStatsDecayWindow {
		for i := range st.draftedByPos {
			st.draftedByPos[i] /= 2
			st.acceptedByPos[i] /= 2
		}
		st.baseStepCount /= 2
		st.baseStepTotalMs /= 2
		st.verifyStepCount /= 2
		st.verifyStepTotalMs /= 2
		st.draftStepTotalMs /= 2
	}
}

func speculativeLoopCost(st *speculativeFnState) kernelplan.SpeculationCost {
	baseMs := 1.0
	if st.baseStepCount > 0 && st.baseStepTotalMs > 0 {
		baseMs = st.baseStepTotalMs / float64(st.baseStepCount)
	}
	verifyPerTok := 0.04 * baseMs
	draftFixed := 0.02 * baseMs
	if st.baseStepCount > 0 && st.baseStepTotalMs > 0 && st.verifyStepCount > 0 && st.verifyStepTotalMs > 0 {
		verifyMs := st.verifyStepTotalMs / float64(st.verifyStepCount)
		measuredPerTok := (verifyMs - baseMs) / float64(max(st.maxDepth, 1))
		if measuredPerTok > verifyPerTok {
			verifyPerTok = measuredPerTok
		}
		measuredDraft := st.draftStepTotalMs / float64(st.verifyStepCount)
		if measuredDraft > draftFixed {
			draftFixed = measuredDraft
		}
	}
	return kernelplan.SpeculationCost{
		BaseStepMs:       baseMs,
		VerifyBaseMs:     baseMs,
		VerifyPerTokenMs: verifyPerTok,
		DraftFixedMs:     draftFixed,
	}
}

func (c *speculativeLoopController) forgetFunctions(sessionID string, handles []uint64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, h := range handles {
		delete(c.fns, speculativeFnKey{sessionID: sessionID, handle: h})
	}
}

func (c *speculativeLoopController) forgetSession(sessionID string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for k := range c.fns {
		if k.sessionID == sessionID {
			delete(c.fns, k)
		}
	}
}

func (c *speculativeLoopController) forgetSessionPrefix(prefix string) {
	if prefix == "" {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for k := range c.fns {
		if strings.HasPrefix(k.sessionID, prefix) {
			delete(c.fns, k)
		}
	}
}

func firstSpeculativePlan(ops []*pb.FunctionOp) *pb.WhileLoopSpeculationPlan {
	for _, op := range ops {
		if plan := op.GetWhileLoop().GetSpeculation(); plan != nil {
			return plan
		}
	}
	return nil
}
