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
