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
	"math"
	"testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func TestFunctionHotnessTracker_AccumulationAndDedup(t *testing.T) {
	tr := &functionHotnessTracker{}
	key := planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "decode-sig"}

	// Cold compile-only poll does not count compile latency as hot execution time.
	tr.Observe("s1", key, &pb.FunctionStatsInfo{Handle: 1, CallCount: 1, CompileMs: 5000, TotalMs: 5000})
	if got := tr.TopHotCandidates(1, 5); len(got) != 0 {
		t.Fatalf("expected cold compile-only poll to yield no hot candidates, got %+v", got)
	}

	// Incremental warm polls, duplicate polls, out-of-order stale polls, and NaN timings on handle 1.
	tr.Observe("s1", key, &pb.FunctionStatsInfo{Handle: 1, CallCount: 6, WarmCallCount: 5, WarmMeanMs: 4.0})
	tr.Observe("s1", key, &pb.FunctionStatsInfo{Handle: 1, CallCount: 6, WarmCallCount: 5, WarmMeanMs: 4.0})
	tr.Observe("s1", key, &pb.FunctionStatsInfo{Handle: 1, CallCount: 11, WarmCallCount: 10, WarmMeanMs: 5.0})
	tr.Observe("s1", key, &pb.FunctionStatsInfo{Handle: 1, CallCount: 9, WarmCallCount: 8, WarmMeanMs: 4.5})
	tr.Observe("s1", key, &pb.FunctionStatsInfo{Handle: 1, CallCount: 11, WarmCallCount: 10, WarmMeanMs: 5.0})
	tr.Observe("s1", key, &pb.FunctionStatsInfo{Handle: 1, CallCount: 12, WarmCallCount: 11, WarmMeanMs: math.NaN()})

	// Additional handle in the same session and another handle in a second session accumulate into the same key.
	tr.Observe("s1", key, &pb.FunctionStatsInfo{Handle: 2, CallCount: 4, WarmCallCount: 4, WarmTotalMs: 24.0, WarmMeanMs: 6.0})
	tr.Observe("s2", key, &pb.FunctionStatsInfo{Handle: 1, CallCount: 3, TotalMs: 15.0, MeanMs: 5.0})

	got := tr.TopHotCandidates(1, 5)
	if len(got) != 1 {
		t.Fatalf("TopHotCandidates len = %d, want 1", len(got))
	}
	if got[0].Key != key || got[0].CallCount != 18 || math.Abs(got[0].TotalExecMs-89.0) > 1e-6 || got[0].MeanMs != 5.0 {
		t.Fatalf("candidate = %+v, want (key=%v, calls=18, total=89, mean=5)", got[0], key)
	}
}

func TestFunctionHotnessTracker_RankingTuningStateSeedsAndLRU(t *testing.T) {
	tr := &functionHotnessTracker{maxEntries: 3}
	hot := planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "hot"}
	mid := planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "mid"}
	cold := planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "cold"}

	tr.Observe("s1", cold, &pb.FunctionStatsInfo{Handle: 1, CallCount: 2, WarmCallCount: 2, WarmMeanMs: 2.0})
	tr.Observe("s1", mid, &pb.FunctionStatsInfo{Handle: 2, CallCount: 10, WarmCallCount: 10, WarmMeanMs: 5.0})
	tr.Observe("s1", hot, &pb.FunctionStatsInfo{Handle: 3, CallCount: 20, WarmCallCount: 20, WarmMeanMs: 6.0})

	got := tr.TopHotCandidates(10.0, 2)
	if len(got) != 2 || got[0].Key != hot || got[1].Key != mid {
		t.Fatalf("TopHotCandidates(10, 2) = %+v, want [hot, mid]", got)
	}

	// MarkSearchStarted excludes the function and rejects duplicate claims.
	if !tr.MarkSearchStarted(hot) || tr.MarkSearchStarted(hot) {
		t.Fatalf("expected first MarkSearchStarted(hot) true and second false")
	}
	if got = tr.TopHotCandidates(10.0, 5); len(got) != 1 || got[0].Key != mid {
		t.Fatalf("in-progress hot should be skipped, got %+v", got)
	}

	// MarkSearchCompleted keeps hot excluded at the current seed generation until NotifySeedsUpdated.
	tr.MarkSearchCompleted(hot)
	if tr.MarkSearchStarted(hot) {
		t.Fatalf("expected tuned hot to reject MarkSearchStarted at same seed generation")
	}
	if got = tr.TopHotCandidates(10.0, 5); len(got) != 1 || got[0].Key != mid {
		t.Fatalf("tuned hot should be skipped at current seed gen, got %+v", got)
	}

	// NotifySeedsUpdated while mid is in progress makes both hot and mid re-eligible after mid completes.
	if !tr.MarkSearchStarted(mid) {
		t.Fatalf("expected MarkSearchStarted(mid) to succeed")
	}
	if gen := tr.NotifySeedsUpdated(); gen != 1 {
		t.Fatalf("NotifySeedsUpdated() = %d, want 1", gen)
	}
	tr.MarkSearchCompleted(mid)
	got = tr.TopHotCandidates(10.0, 5)
	if len(got) != 2 || got[0].Key != hot || got[1].Key != mid {
		t.Fatalf("after NotifySeedsUpdated got %+v, want [hot, mid]", got)
	}

	// Adding a 4th distinct key evicts the least recently updated entry (cold).
	extra := planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "extra"}
	tr.Observe("s1", extra, &pb.FunctionStatsInfo{Handle: 4, CallCount: 5, WarmCallCount: 5, WarmMeanMs: 5.0})
	if len(tr.entries) != 3 {
		t.Fatalf("entries len = %d, want bounded cap 3", len(tr.entries))
	}
	if _, ok := tr.entries[cold]; ok {
		t.Fatalf("expected oldest entry cold to be LRU-evicted")
	}
}

func TestPlanFeedbackController_ObserveFeedsHotness(t *testing.T) {
	key := planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "sig-wired"}
	plan := DefinedFunctionPlan{Name: "decode", FeedbackKey: key, PlanVariant: planVariantBaseline}

	// Nil hotness tracker stays safe.
	nilCtrl := &planFeedbackController{}
	nilCtrl.observe("s1", plan, &pb.FunctionStatsInfo{Handle: 1, CallCount: 5, WarmCallCount: 5, WarmMeanMs: 3.0})

	// Configured hotness tracker accumulates across sessions and cleans up per-handle state on forgetSession.
	tr := &functionHotnessTracker{}
	ctrl := &planFeedbackController{hotness: tr}
	ctrl.observe("s1", plan, &pb.FunctionStatsInfo{Handle: 1, CallCount: 5, WarmCallCount: 5, WarmMeanMs: 3.0})
	ctrl.observe("s1", plan, &pb.FunctionStatsInfo{Handle: 1, CallCount: 5, WarmCallCount: 5, WarmMeanMs: 3.0})
	ctrl.forgetSession("s1")
	ctrl.observe("s2", plan, &pb.FunctionStatsInfo{Handle: 1, CallCount: 4, WarmCallCount: 4, WarmMeanMs: 5.0})

	got := tr.TopHotCandidates(1.0, 5)
	if len(got) != 1 || got[0].Key != key || got[0].CallCount != 9 || math.Abs(got[0].TotalExecMs-35.0) > 1e-6 {
		t.Fatalf("TopHotCandidates via planFeedbackController = %+v, want (calls=9, total=35)", got)
	}
	ctrl.forgetSession("s2")
	if len(tr.handles) != 0 {
		t.Fatalf("expected 0 tracked handles after forgetSession, got %d", len(tr.handles))
	}
}

func TestFunctionHotnessTracker_LRUPreservesInProgressAndClampsMaxEntries(t *testing.T) {
	tr := &functionHotnessTracker{maxEntries: 2}
	inProg := planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "in-progress"}
	idle := planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "idle"}
	fresh := planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "fresh"}

	tr.Observe("s1", inProg, &pb.FunctionStatsInfo{Handle: 1, CallCount: 10, WarmCallCount: 10, WarmMeanMs: 5.0})
	if !tr.MarkSearchStarted(inProg) {
		t.Fatalf("expected MarkSearchStarted(inProg) to succeed")
	}
	// Touch idle and insert fresh so inProg has the oldest lastUpdatedSeq.
	tr.Observe("s1", idle, &pb.FunctionStatsInfo{Handle: 2, CallCount: 5, WarmCallCount: 5, WarmMeanMs: 5.0})
	tr.Observe("s1", fresh, &pb.FunctionStatsInfo{Handle: 3, CallCount: 5, WarmCallCount: 5, WarmMeanMs: 5.0})

	if _, ok := tr.entries[inProg]; !ok {
		t.Fatalf("expected in-progress entry to survive LRU eviction")
	}
	if _, ok := tr.entries[idle]; ok {
		t.Fatalf("expected idle entry to be evicted instead of in-progress entry")
	}
	if tr.MarkSearchStarted(inProg) {
		t.Fatalf("expected duplicate MarkSearchStarted(inProg) to fail")
	}

	// NotifySeedsUpdated during search must still make inProg re-eligible after completion.
	tr.NotifySeedsUpdated()
	tr.MarkSearchCompleted(inProg)
	got := tr.TopHotCandidates(1.0, 5)
	if len(got) != 2 || got[0].Key != inProg {
		t.Fatalf("expected inProg re-eligible after mid-search NotifySeedsUpdated, got %+v", got)
	}

	// When every entry is in progress, inserting another entry terminates instead of spinning.
	if !tr.MarkSearchStarted(inProg) || !tr.MarkSearchStarted(fresh) {
		t.Fatalf("expected both entries to start search")
	}
	third := planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "third"}
	tr.Observe("s1", third, &pb.FunctionStatsInfo{Handle: 4, CallCount: 3, WarmCallCount: 3, WarmMeanMs: 4.0})
	if len(tr.entries) != 3 {
		t.Fatalf("entries len = %d, want 3 when all existing entries are in progress", len(tr.entries))
	}

	// Negative maxEntries falls back to defaultMaxHotnessEntries instead of looping forever.
	neg := &functionHotnessTracker{maxEntries: -1}
	neg.Observe("s1", fresh, &pb.FunctionStatsInfo{Handle: 1, CallCount: 2, WarmCallCount: 2, WarmMeanMs: 3.0})
	if got := neg.TopHotCandidates(1.0, 5); len(got) != 1 || got[0].Key != fresh {
		t.Fatalf("negative maxEntries tracker = %+v, want [fresh]", got)
	}
}

func TestFunctionHotnessTracker_OverflowAndNonFiniteInputs(t *testing.T) {
	tr := &functionHotnessTracker{}
	overflowKey := planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "overflow"}
	// Multiplying a large finite meanMs by calls overflows float64 to +Inf.
	// Repeated overflowing polls must not poison tracker state to +Inf or NaN.
	tr.Observe("s1", overflowKey, &pb.FunctionStatsInfo{Handle: 1, CallCount: 2, WarmCallCount: 2, WarmMeanMs: 1e308})
	tr.Observe("s1", overflowKey, &pb.FunctionStatsInfo{Handle: 1, CallCount: 4, WarmCallCount: 4, WarmMeanMs: 1e308})
	if got := tr.TopHotCandidates(1.0, 5); len(got) != 0 {
		t.Fatalf("expected overflowing mean*calls polls to yield no candidates, got %+v", got)
	}

	// Cumulative sum overflow across handles must not poison TotalExecMs or mutate handle watermarks.
	sumKey := planFeedbackKey{device: "cuda:NVIDIA L4", graphSignature: "sum-overflow"}
	tr.Observe("s1", sumKey, &pb.FunctionStatsInfo{Handle: 2, CallCount: 1, WarmCallCount: 1, WarmTotalMs: 1e308, WarmMeanMs: 1e308})
	tr.Observe("s1", sumKey, &pb.FunctionStatsInfo{Handle: 3, CallCount: 1, WarmCallCount: 1, WarmTotalMs: 1e308, WarmMeanMs: 1e308})
	got := tr.TopHotCandidates(1.0, 5)
	if len(got) != 1 || got[0].Key != sumKey || got[0].TotalExecMs != 1e308 || got[0].CallCount != 1 {
		t.Fatalf("expected finite TotalExecMs=1e308 after overflow guard, got %+v", got)
	}
	if _, ok := tr.handles[functionPlanKey{sessionID: "s1", handle: 3}]; ok {
		t.Fatalf("expected overflowing handle 3 not to be recorded in handle watermarks")
	}
}
