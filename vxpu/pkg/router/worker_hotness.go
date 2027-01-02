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
	"cmp"
	"math"
	"slices"
	"sync"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const defaultMaxHotnessEntries = 1024

type functionTuningState int

const (
	tuningStateUntuned functionTuningState = iota
	tuningStateInProgress
	tuningStateTuned
)

type hotnessHandleObservation struct {
	// totalCalls is the highest observed CallCount for this function handle.
	totalCalls uint64
	// warmCalls is the highest observed WarmCallCount for this function handle.
	warmCalls uint64
	// calls is the highest counted call total for this function handle.
	calls uint64
	// execMs is the highest observed cumulative execution time in milliseconds for this handle.
	execMs float64
}

// hotnessCandidate describes a hot function tracked for background optimization.
type hotnessCandidate struct {
	// Key identifies the normalized accelerator class and pre-rewrite graph signature.
	Key planFeedbackKey
	// CallCount is the cumulative counted invocations across handles and sessions.
	CallCount uint64
	// MeanMs is the latest valid mean execution latency in milliseconds.
	MeanMs float64
	// TotalExecMs is the cumulative execution time in milliseconds across handles and sessions.
	TotalExecMs float64
	// TuningState records whether this function is untuned, in progress, or tuned.
	TuningState functionTuningState
	// TunedSeedGen records the seed generation at which this function was last tuned.
	TunedSeedGen uint64
}

type functionHotnessEntry struct {
	hotnessCandidate
	// searchSeedGen captures the seed generation active when an in-progress search began.
	searchSeedGen uint64
	// lastUpdatedSeq orders entries for bounded LRU eviction.
	lastUpdatedSeq uint64
}

// functionHotnessTracker accumulates per-function execution time across sessions
// and tracks background tuning eligibility per (device, graph_signature).
type functionHotnessTracker struct {
	// mu guards entries, handles, seq, and seedGen.
	mu sync.Mutex
	// maxEntries caps retained entries. Zero defaults to defaultMaxHotnessEntries.
	maxEntries int
	// seq is a monotonic counter that orders entries for LRU eviction.
	seq uint64
	// seedGen increments whenever callers import new untrusted seed recipes.
	seedGen uint64
	// entries maps each (device, graph_signature) key to its cumulative hotness and tuning state.
	entries map[planFeedbackKey]*functionHotnessEntry
	// handles records the monotonic observation watermark for each active function handle.
	handles map[functionPlanKey]hotnessHandleObservation
}

func resolveExecAndMean(calls uint64, totalMs, meanMs float64) (execMs, mean float64) {
	if isFiniteNonNeg(totalMs) && totalMs > 0 {
		execMs = totalMs
	}
	if isFiniteNonNeg(meanMs) && meanMs > 0 {
		mean = meanMs
		if execMs == 0 {
			execMs = float64(calls) * meanMs
		}
	} else if execMs > 0 {
		mean = execMs / float64(calls)
	}
	return execMs, mean
}

func extractHotnessSample(stats *pb.FunctionStatsInfo) (uint64, float64, float64) {
	if warmCalls := stats.GetWarmCallCount(); warmCalls > 0 {
		execMs, meanMs := resolveExecAndMean(warmCalls, stats.GetWarmTotalMs(), stats.GetWarmMeanMs())
		return warmCalls, execMs, meanMs
	}
	totalCalls := stats.GetCallCount()
	if totalCalls == 0 {
		return 0, 0, 0
	}
	compileMs := stats.GetCompileMs()
	if !isFiniteNonNeg(compileMs) {
		compileMs = 0
	}
	if compileMs > 0 {
		tm := stats.GetTotalMs()
		if !isFiniteNonNeg(tm) || tm <= compileMs {
			return 0, 0, 0
		}
		execMs := tm - compileMs
		return totalCalls, execMs, execMs / float64(totalCalls)
	}
	execMs, meanMs := resolveExecAndMean(totalCalls, stats.GetTotalMs(), stats.GetMeanMs())
	return totalCalls, execMs, meanMs
}

func (t *functionHotnessTracker) getOrCreateLocked(key planFeedbackKey) *functionHotnessEntry {
	if e := t.entries[key]; e != nil {
		t.seq++
		e.lastUpdatedSeq = t.seq
		return e
	}
	if t.entries == nil {
		t.entries = make(map[planFeedbackKey]*functionHotnessEntry)
	}
	limit := cmp.Or(t.maxEntries, defaultMaxHotnessEntries)
	for len(t.entries) >= limit {
		var oldestKey planFeedbackKey
		var oldestSeq uint64
		first := true
		for k, v := range t.entries {
			if first || v.lastUpdatedSeq < oldestSeq {
				oldestKey, oldestSeq, first = k, v.lastUpdatedSeq, false
			}
		}
		delete(t.entries, oldestKey)
	}
	t.seq++
	e := &functionHotnessEntry{hotnessCandidate: hotnessCandidate{Key: key}, lastUpdatedSeq: t.seq}
	t.entries[key] = e
	return e
}

func (t *functionHotnessTracker) isEligibleLocked(e *functionHotnessEntry) bool {
	return e.TuningState != tuningStateInProgress && (e.TuningState != tuningStateTuned || e.TunedSeedGen < t.seedGen)
}

// Observe accumulates incremental execution time from one session handle stats
// poll under key without double-counting repeated or out-of-order polls.
func (t *functionHotnessTracker) Observe(sessionID string, key planFeedbackKey, stats *pb.FunctionStatsInfo) {
	if t == nil || sessionID == "" || key.graphSignature == "" || stats == nil {
		return
	}
	calls, execMs, meanMs := extractHotnessSample(stats)
	if calls == 0 && execMs == 0 {
		return
	}
	totalCalls, warmCalls := stats.GetCallCount(), stats.GetWarmCallCount()
	hKey := functionPlanKey{sessionID: sessionID, handle: stats.GetHandle()}

	t.mu.Lock()
	defer t.mu.Unlock()
	prev, seen := t.handles[hKey]
	if seen && (totalCalls < prev.totalCalls || warmCalls < prev.warmCalls || calls < prev.calls) {
		return
	}
	deltaCalls := calls - prev.calls
	deltaExecMs := max(0.0, execMs-prev.execMs)
	if seen && deltaCalls == 0 && deltaExecMs == 0 {
		return
	}
	if t.handles == nil {
		t.handles = make(map[functionPlanKey]hotnessHandleObservation)
	}
	t.handles[hKey] = hotnessHandleObservation{
		totalCalls: max(prev.totalCalls, totalCalls),
		warmCalls:  max(prev.warmCalls, warmCalls),
		calls:      calls,
		execMs:     max(prev.execMs, execMs),
	}
	e := t.getOrCreateLocked(key)
	e.CallCount += deltaCalls
	e.TotalExecMs += deltaExecMs
	if meanMs > 0 {
		e.MeanMs = meanMs
	}
}

// MarkSearchStarted transitions key to in-progress tuning when eligible at the
// current seed generation and reports whether the transition succeeded.
func (t *functionHotnessTracker) MarkSearchStarted(key planFeedbackKey) bool {
	if t == nil || key.graphSignature == "" {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	e := t.getOrCreateLocked(key)
	if !t.isEligibleLocked(e) {
		return false
	}
	e.TuningState, e.searchSeedGen = tuningStateInProgress, t.seedGen
	return true
}

// MarkSearchCompleted marks key as tuned at the seed generation active when its
// search began, or at the current generation if not marked in progress.
func (t *functionHotnessTracker) MarkSearchCompleted(key planFeedbackKey) {
	if t == nil || key.graphSignature == "" {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	e := t.getOrCreateLocked(key)
	gen := t.seedGen
	if e.TuningState == tuningStateInProgress {
		gen = e.searchSeedGen
	}
	e.TuningState, e.TunedSeedGen = tuningStateTuned, gen
}

// NotifySeedsUpdated increments the seed generation so previously tuned
// functions become eligible for re-evaluation against newly imported seeds.
func (t *functionHotnessTracker) NotifySeedsUpdated() uint64 {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.seedGen++
	return t.seedGen
}

// TopHotCandidates returns up to limit eligible entries with TotalExecMs at
// least minTotalMs, ordered by descending TotalExecMs.
func (t *functionHotnessTracker) TopHotCandidates(minTotalMs float64, limit int) []hotnessCandidate {
	if t == nil || limit <= 0 || math.IsNaN(minTotalMs) {
		return nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	out := make([]hotnessCandidate, 0, min(limit, len(t.entries)))
	for _, e := range t.entries {
		if e.TotalExecMs <= 0 || e.TotalExecMs < minTotalMs || !t.isEligibleLocked(e) {
			continue
		}
		out = append(out, e.hotnessCandidate)
	}
	slices.SortFunc(out, func(a, b hotnessCandidate) int {
		return cmp.Or(
			cmp.Compare(b.TotalExecMs, a.TotalExecMs),
			cmp.Compare(a.Key.device, b.Key.device),
			cmp.Compare(a.Key.graphSignature, b.Key.graphSignature),
		)
	})
	return out[:min(len(out), limit)]
}

func (t *functionHotnessTracker) forgetFunctions(sessionID string, handles []uint64) {
	if t == nil || sessionID == "" {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	for _, h := range handles {
		delete(t.handles, functionPlanKey{sessionID: sessionID, handle: h})
	}
}

func (t *functionHotnessTracker) forgetHandlesWhere(match func(functionPlanKey) bool) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	for k := range t.handles {
		if match(k) {
			delete(t.handles, k)
		}
	}
}
