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
	speculativeProbeInterval       = 32
	speculativeStatsDecayWindow    = 1024
	speculativeMarkovProbeCalls    = 2
	speculativeMarkovProbeAlphaMax = 0.25
)

// speculativeFnKey identifies one DefineFunction handle in one worker session.
type speculativeFnKey struct {
	// sessionID identifies the owning TensorWorker session.
	sessionID string
	// handle identifies the defined function handle within that session.
	handle uint64
}

// speculativeDrafterStats tracks cumulative acceptance counts, step timings,
// and the most recent planner decision for one drafting strategy.
type speculativeDrafterStats struct {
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
	// draftStepTotalMs is the cumulative wall time spent proposing drafts.
	draftStepTotalMs float64
	// lastDecision caches the most recent ChooseSpeculationDepth outcome.
	lastDecision kernelplan.SpeculationDecision
	// hasDecision reports whether lastDecision reflects measured draft telemetry.
	hasDecision bool
}

func newSpeculativeDrafterStats(maxDepth int32) *speculativeDrafterStats {
	return &speculativeDrafterStats{
		draftedByPos:  make([]int64, maxDepth),
		acceptedByPos: make([]int64, maxDepth),
	}
}

func (ds *speculativeDrafterStats) reset() {
	clear(ds.draftedByPos)
	clear(ds.acceptedByPos)
	ds.baseStepCount = 0
	ds.baseStepTotalMs = 0
	ds.verifyStepCount = 0
	ds.verifyStepTotalMs = 0
	ds.draftStepTotalMs = 0
	ds.lastDecision = kernelplan.SpeculationDecision{}
	ds.hasDecision = false
}

// speculativeFnState tracks live per-drafter acceptance counts, step timings,
// and the current Go-selected draft depth and drafter for one speculative
// DefineFunction.
type speculativeFnState struct {
	// maxDepth is the maximum draft depth supported by verify_body.
	maxDepth int32
	// initialDepth is the initial depth used on startup and periodic probes.
	initialDepth int32
	// currentDepth is the active Go-selected draft depth in [0, maxDepth].
	currentDepth int32
	// currentDrafter is the active Go-selected drafting strategy.
	currentDrafter pb.SpeculationDrafter
	// drafters holds per-drafter telemetry keyed by SpeculationDrafter.
	drafters map[pb.SpeculationDrafter]*speculativeDrafterStats
	// markovProbeRemaining counts remaining probe calls before finalizing drafter choice.
	markovProbeRemaining int
	// markovProbed reports whether MARKOV has been probed in the current active cycle.
	markovProbed bool
	// callsSinceDisabled counts consecutive depth-0 calls between probe attempts.
	callsSinceDisabled int64
}

// speculativeLoopController owns adaptive speculation depth and drafter
// selection in Go for DefineFunction WhileLoopOp functions, reusing
// kernelplan.ChooseSpeculationDepth.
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
		maxDepth:       maxDepth,
		initialDepth:   initD,
		currentDepth:   initD,
		currentDrafter: pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM,
		drafters: map[pb.SpeculationDrafter]*speculativeDrafterStats{
			pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM:  newSpeculativeDrafterStats(maxDepth),
			pb.SpeculationDrafter_SPECULATION_DRAFTER_MARKOV: newSpeculativeDrafterStats(maxDepth),
		},
	}
}

func (c *speculativeLoopController) choose(sessionID string, handle uint64) (uint32, pb.SpeculationDrafter, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	st := c.fns[speculativeFnKey{sessionID: sessionID, handle: handle}]
	if st == nil {
		return 0, pb.SpeculationDrafter_SPECULATION_DRAFTER_UNSPECIFIED, false
	}
	if st.currentDepth == 0 && st.callsSinceDisabled >= speculativeProbeInterval {
		// Periodically probe with fresh per-drafter windows so long-lived sessions recover if workload shifts.
		st.callsSinceDisabled = 0
		st.markovProbed = false
		st.markovProbeRemaining = 0
		for _, ds := range st.drafters {
			ds.reset()
		}
		st.currentDrafter = pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM
		st.currentDepth = st.initialDepth
	}
	return uint32(st.currentDepth), st.currentDrafter, true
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

	drafter := stats.GetActiveDrafter()
	if drafter == pb.SpeculationDrafter_SPECULATION_DRAFTER_UNSPECIFIED {
		drafter = st.currentDrafter
	}
	ds := st.drafters[drafter]
	if ds == nil {
		return kernelplan.SpeculationDecision{}, false
	}

	accumulateSpeculationStats(ds, stats)
	hasDrafts := scoreDrafter(st, drafter)
	if drafter != st.currentDrafter {
		return kernelplan.SpeculationDecision{}, false
	}
	return advanceDrafterState(st, drafter, stats.GetDecodeSteps(), hasDrafts)
}

func scoreDrafter(st *speculativeFnState, drafter pb.SpeculationDrafter) bool {
	ds := st.drafters[drafter]
	if ds == nil || len(ds.draftedByPos) == 0 || ds.draftedByPos[0] <= 0 {
		return false
	}
	drafted := slices.Clone(ds.draftedByPos)
	// Zero-draft verify steps pay full verify width for one token without
	// incrementing draftedByPos. Fold them into the drafted denominator so
	// survival probabilities reflect every verify step.
	if zeroDraft := ds.verifyStepCount - drafted[0]; zeroDraft > 0 {
		for i := range drafted {
			if drafted[i] > 0 {
				drafted[i] += zeroDraft
			}
		}
	}
	acc := &kernelplan.SpeculationAcceptance{
		DraftedByPosition:  drafted,
		AcceptedByPosition: slices.Clone(ds.acceptedByPos),
	}
	ds.lastDecision = kernelplan.ChooseSpeculationDepth(st.maxDepth, acc, speculativeLoopCost(st, drafter), true)
	ds.hasDecision = true
	return true
}

func advanceDrafterState(st *speculativeFnState, drafter pb.SpeculationDrafter, decodeSteps int64, hasDrafts bool) (kernelplan.SpeculationDecision, bool) {
	if st.markovProbeRemaining > 0 {
		st.markovProbeRemaining--
		if !hasDrafts && st.markovProbeRemaining > 0 {
			return kernelplan.SpeculationDecision{
				Depth:  st.currentDepth,
				Reason: "warming MARKOV drafter during probe",
			}, true
		}
		st.markovProbeRemaining = 0
		return finalizeDrafterChoice(st), true
	}

	ds := st.drafters[drafter]
	if drafter == pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM {
		if !hasDrafts {
			if decodeSteps <= 0 || st.markovProbed {
				return kernelplan.SpeculationDecision{}, false
			}
			return startMarkovProbe(st, "no NGRAM suffix matches"), true
		}
		decision := ds.lastDecision
		if !st.markovProbed && (decision.Depth == 0 || decision.Alpha < speculativeMarkovProbeAlphaMax) {
			return startMarkovProbe(st, "low NGRAM acceptance"), true
		}
		st.currentDepth = decision.Depth
		if decision.Depth > 0 {
			st.callsSinceDisabled = 0
		}
		return decision, true
	}

	if !hasDrafts {
		return kernelplan.SpeculationDecision{}, false
	}
	decision := ds.lastDecision
	if decision.Depth == 0 {
		return finalizeDrafterChoice(st), true
	}
	st.currentDepth = decision.Depth
	st.callsSinceDisabled = 0
	return decision, true
}

func startMarkovProbe(st *speculativeFnState, cause string) kernelplan.SpeculationDecision {
	st.markovProbed = true
	st.markovProbeRemaining = speculativeMarkovProbeCalls
	st.drafters[pb.SpeculationDrafter_SPECULATION_DRAFTER_MARKOV].reset()
	st.currentDrafter = pb.SpeculationDrafter_SPECULATION_DRAFTER_MARKOV
	st.currentDepth = st.initialDepth
	st.callsSinceDisabled = 0
	return kernelplan.SpeculationDecision{
		Depth:  st.currentDepth,
		Reason: "probing MARKOV drafter after " + cause,
	}
}

func finalizeDrafterChoice(st *speculativeFnState) kernelplan.SpeculationDecision {
	ngramSt := st.drafters[pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM]
	markovSt := st.drafters[pb.SpeculationDrafter_SPECULATION_DRAFTER_MARKOV]
	if ngramSt.hasDecision {
		// Re-score NGRAM so both drafters use any base-step timing observed during the probe.
		scoreDrafter(st, pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM)
	}
	if markovSt.hasDecision {
		scoreDrafter(st, pb.SpeculationDrafter_SPECULATION_DRAFTER_MARKOV)
	}
	ngramDec := ngramSt.lastDecision
	markovDec := markovSt.lastDecision

	if markovSt.hasDecision && markovDec.Depth > 0 &&
		(!ngramSt.hasDecision || ngramDec.Depth == 0 || drafterBeats(markovDec, ngramDec)) {
		st.currentDrafter = pb.SpeculationDrafter_SPECULATION_DRAFTER_MARKOV
		st.currentDepth = markovDec.Depth
		st.callsSinceDisabled = 0
		return markovDec
	}
	if ngramSt.hasDecision && ngramDec.Depth > 0 {
		st.currentDrafter = pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM
		st.currentDepth = ngramDec.Depth
		st.callsSinceDisabled = 0
		return ngramDec
	}
	st.currentDrafter = pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM
	st.currentDepth = 0
	st.callsSinceDisabled = 0
	if markovSt.hasDecision {
		return markovDec
	}
	if ngramSt.hasDecision {
		return ngramDec
	}
	return kernelplan.SpeculationDecision{
		Depth:  0,
		Reason: "disabled speculation: neither NGRAM nor MARKOV proposed accepted drafts",
	}
}

func decisionSpeedup(d kernelplan.SpeculationDecision) float64 {
	if d.Depth <= 0 || d.BaselineMsPerToken <= 0 || d.PredictedMsPerToken <= 0 {
		return 1.0
	}
	return d.BaselineMsPerToken / d.PredictedMsPerToken
}

func drafterBeats(cand, incumbent kernelplan.SpeculationDecision) bool {
	candSpeedup := decisionSpeedup(cand)
	incSpeedup := decisionSpeedup(incumbent)
	if candSpeedup > incSpeedup+1e-6 {
		return true
	}
	if incSpeedup > candSpeedup+1e-6 {
		return false
	}
	return cand.ExpectedTokensPerStep > incumbent.ExpectedTokensPerStep+1e-6
}

func accumulateSpeculationStats(ds *speculativeDrafterStats, stats *pb.SpeculationRunStats) {
	drafted := stats.GetDraftedByPosition()
	accepted := stats.GetAcceptedByPosition()
	n := min(len(ds.draftedByPos), min(len(drafted), len(accepted)))
	for i := range n {
		if drafted[i] > 0 {
			ds.draftedByPos[i] += drafted[i]
		}
		if accepted[i] > 0 {
			ds.acceptedByPos[i] += accepted[i]
		}
	}
	ds.baseStepCount += max(stats.GetBaseStepCount(), 0)
	ds.baseStepTotalMs += max(stats.GetBaseStepTotalMs(), 0)
	ds.verifyStepCount += max(stats.GetVerifyStepCount(), 0)
	ds.verifyStepTotalMs += max(stats.GetVerifyStepTotalMs(), 0)
	ds.draftStepTotalMs += max(stats.GetDraftStepTotalMs(), 0)

	// Apply exponential window decay so recent workload acceptance shifts take effect.
	windowSteps := ds.verifyStepCount
	if len(ds.draftedByPos) > 0 {
		windowSteps = max(ds.draftedByPos[0], windowSteps)
	}
	if windowSteps > speculativeStatsDecayWindow {
		for i := range ds.draftedByPos {
			ds.draftedByPos[i] /= 2
			ds.acceptedByPos[i] /= 2
		}
		ds.baseStepCount /= 2
		ds.baseStepTotalMs /= 2
		ds.verifyStepCount /= 2
		ds.verifyStepTotalMs /= 2
		ds.draftStepTotalMs /= 2
	}
}

func speculativeLoopCost(st *speculativeFnState, drafter pb.SpeculationDrafter) kernelplan.SpeculationCost {
	ds := st.drafters[drafter]
	baseMs := 1.0
	hasBase := false
	if ds.baseStepCount > 0 && ds.baseStepTotalMs > 0 {
		baseMs = ds.baseStepTotalMs / float64(ds.baseStepCount)
		hasBase = true
	} else {
		for other, ods := range st.drafters {
			if other != drafter && ods.baseStepCount > 0 && ods.baseStepTotalMs > 0 {
				baseMs = ods.baseStepTotalMs / float64(ods.baseStepCount)
				hasBase = true
				break
			}
		}
	}
	verifyPerTok := 0.04 * baseMs
	draftFixed := 0.02 * baseMs
	if hasBase && ds.verifyStepCount > 0 && ds.verifyStepTotalMs > 0 {
		verifyMs := ds.verifyStepTotalMs / float64(ds.verifyStepCount)
		measuredPerTok := (verifyMs - baseMs) / float64(max(st.maxDepth, 1))
		if measuredPerTok > verifyPerTok {
			verifyPerTok = measuredPerTok
		}
		measuredDraft := ds.draftStepTotalMs / float64(ds.verifyStepCount)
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
