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
	"encoding/json"
	"math"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/protobuf/proto"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	liveStatsWindowSeconds = 60
	liveStatsWindow        = liveStatsWindowSeconds * time.Second
	liveStatsMaxSamples    = 256
)

type instancePlanKey struct {
	// key is the reconciler or external instance key.
	key string
	// planHash is the physical execution plan identity.
	planHash string
}

type secondCounter struct {
	// sec is the Unix second this slot represents.
	sec int64
	// requests is the number of completed requests recorded in this second.
	requests int64
	// tokens is the number of generated tokens recorded in this second.
	tokens int64
}

// liveStatsStore tracks in-memory live serving statistics per physical model instance.
// Each bucket is keyed by (instance key, plan_hash) so late completions or races from
// a superseded physical plan can never clobber or mix into another physical plan's stats.
type liveStatsStore struct {
	// mu guards instances.
	mu sync.Mutex
	// now returns the current wall clock time (overridable in tests).
	now func() time.Time
	// telemetryEvery enables router-side telemetry sampling on every Nth request (0 disables).
	telemetryEvery atomic.Int64
	// telemetryCounter counts requests considered for live telemetry sampling.
	telemetryCounter atomic.Int64
	// instances maps each (instance key, plan_hash) to its live statistics bucket.
	instances map[instancePlanKey]*instanceLiveBucket
}

type instanceLiveBucket struct {
	// planHash is the physical execution plan identity for this bucket.
	planHash string
	// inFlight is the number of inference requests currently executing or queued under this plan.
	inFlight int32
	// totalRequests is the total completed requests observed under planHash.
	totalRequests int64
	// totalTokens is the total generated tokens observed under planHash.
	totalTokens int64
	// lastRequest is the completion time of the most recent request under planHash.
	lastRequest time.Time
	// window is a fixed 60-slot ring of 1-second counters for exact throughput at any load.
	window [liveStatsWindowSeconds]secondCounter
	// samples holds recent completed requests (bounded) for latency and segment medians.
	samples []liveRequestSample
}

type liveRequestSample struct {
	// at is the completion timestamp of this request.
	at time.Time
	// prefillMs is the prefill latency reported by the executor in milliseconds.
	prefillMs float64
	// hasPrefill reports whether prefillMs was recorded for this request.
	hasPrefill bool
	// msPerToken is the per-token latency reported by the executor in milliseconds.
	msPerToken float64
	// hasMsPerToken reports whether msPerToken was recorded for this request.
	hasMsPerToken bool
	// stepMs is the median decode step latency from telemetry in milliseconds.
	stepMs float64
	// hasStepMs reports whether stepMs was reported in telemetry for this request.
	hasStepMs bool
	// segments holds per-segment decode step timings from telemetry in segment order.
	segments []liveSegmentSample
}

type liveSegmentSample struct {
	// name is the decode segment identifier, such as "submod_0".
	name string
	// msPerStep is the measured segment execution time per decode step in milliseconds.
	msPerStep float64
}

type liveTelemetryDoc struct {
	// StepMs carries summary decode step latencies in milliseconds.
	StepMs *struct {
		// P50 is the median decode step latency in milliseconds.
		P50 *float64 `json:"p50"`
	} `json:"step_ms"`
	// Segments carries per-segment measured times per decode step in execution order.
	Segments []struct {
		// Name is the segment identifier, such as "submod_0".
		Name string `json:"name"`
		// MsPerStep is the measured time of this segment per decode step in milliseconds.
		MsPerStep float64 `json:"ms_per_step"`
	} `json:"segments"`
}

func newLiveStatsStore() *liveStatsStore {
	return &liveStatsStore{
		now:       time.Now,
		instances: make(map[instancePlanKey]*instanceLiveBucket),
	}
}

// SetTelemetryEvery configures live telemetry sampling on every Nth request (0 disables).
func (st *liveStatsStore) SetTelemetryEvery(n int) {
	if st == nil {
		return
	}
	st.telemetryEvery.Store(int64(n))
}

// SampleTelemetry reports whether the current request should request summary telemetry
// from the executor for live management statistics.
func (st *liveStatsStore) SampleTelemetry() bool {
	if st == nil {
		return false
	}
	every := st.telemetryEvery.Load()
	if every <= 0 {
		return false
	}
	return (st.telemetryCounter.Add(1)-1)%every == 0
}

// Begin marks one inference request as in flight on the physical instance identified by
// key and planHash, returning a cleanup function to call when the request completes.
func (st *liveStatsStore) Begin(key, planHash string) func() {
	if st == nil || key == "" {
		return func() {}
	}
	pk := instancePlanKey{key: key, planHash: planHash}
	st.mu.Lock()
	b := st.getOrCreateLocked(pk)
	b.inFlight++
	st.mu.Unlock()

	var once sync.Once
	return func() {
		once.Do(func() {
			st.mu.Lock()
			if cur, ok := st.instances[pk]; ok && cur.inFlight > 0 {
				cur.inFlight--
			}
			st.mu.Unlock()
		})
	}
}

// Record adds one completed inference request to the (key, planHash) live statistics bucket.
func (st *liveStatsStore) Record(key, planHash string, generated int32, prefillMs, msPerToken float32, telemetryJSON string) {
	if st == nil || key == "" {
		return
	}
	stepMs, hasStepMs, segs := parseLiveTelemetry(telemetryJSON)

	st.mu.Lock()
	defer st.mu.Unlock()

	now := st.now()
	pk := instancePlanKey{key: key, planHash: planHash}
	b := st.getOrCreateLocked(pk)
	b.totalRequests++
	if generated > 0 {
		b.totalTokens += int64(generated)
	}
	b.lastRequest = now
	b.addWindowCountLocked(now, generated)

	b.pruneLocked(now)
	b.samples = append(b.samples, liveRequestSample{
		at:            now,
		prefillMs:     float64(prefillMs),
		hasPrefill:    prefillMs > 0,
		msPerToken:    float64(msPerToken),
		hasMsPerToken: msPerToken > 0,
		stepMs:        stepMs,
		hasStepMs:     hasStepMs,
		segments:      segs,
	})
	if len(b.samples) > liveStatsMaxSamples {
		b.samples = b.samples[len(b.samples)-liveStatsMaxSamples:]
	}
	st.sweepExpiredIdleLocked(key, planHash, now)
}

// Snapshot returns the current live serving statistics for one physical instance,
// or nil when no requests or active work exist for currentPlanHash.
func (st *liveStatsStore) Snapshot(key, currentPlanHash string) *pb.InstanceLiveStats {
	if st == nil || key == "" {
		return nil
	}
	st.mu.Lock()
	defer st.mu.Unlock()

	if currentPlanHash != "" {
		st.sweepOtherIdleLocked(key, currentPlanHash)
	}
	b, ok := st.instances[instancePlanKey{key: key, planHash: currentPlanHash}]
	if !ok || (b.inFlight == 0 && b.totalRequests == 0) {
		return nil
	}

	now := st.now()
	b.pruneLocked(now)

	var queued int32
	if b.inFlight > 1 {
		queued = b.inFlight - 1
	}
	reqRate, tokRate := b.windowRatesLocked(now)
	msPerTok, stepMs, prefillMs, segTimes := summarizeLiveSamples(b.samples)

	out := &pb.InstanceLiveStats{
		PlanHash:          b.planHash,
		InFlight:          b.inFlight,
		Queued:            queued,
		TotalRequests:     b.totalRequests,
		TotalTokens:       b.totalTokens,
		WindowSeconds:     liveStatsWindow.Seconds(),
		RequestsPerSecond: reqRate,
		TokensPerSecond:   tokRate,
		MedianMsPerToken:  msPerTok,
		MedianStepMs:      stepMs,
		MedianPrefillMs:   prefillMs,
		SegmentTimes:      segTimes,
	}
	if !b.lastRequest.IsZero() {
		out.LastRequestRfc3339 = b.lastRequest.UTC().Format(time.RFC3339)
	}
	return out
}

// LiveRecord converts live step and segment timings for one instance into a PlanFile
// measurement record suitable for kernelplan.AttachPlan (EXPLAIN ANALYZE).
// It returns nil when no step or segment timing measurements exist for currentPlanHash.
func (st *liveStatsStore) LiveRecord(key, currentPlanHash string) *planpb.PlanFile {
	snap := st.Snapshot(key, currentPlanHash)
	if snap == nil || (len(snap.SegmentTimes) == 0 && snap.MedianStepMs == nil) {
		return nil
	}
	rec := &planpb.PlanFile{
		Stats: &planpb.PlanExecutionStats{
			MedianStepMs: snap.MedianStepMs,
		},
	}
	if snap.PlanHash != "" {
		rec.Stats.PlanHash = proto.String(snap.PlanHash)
	}
	if len(snap.SegmentTimes) > 0 {
		rec.Segments = make([]*planpb.Segment, 0, len(snap.SegmentTimes))
		for _, seg := range snap.SegmentTimes {
			rec.Segments = append(rec.Segments, &planpb.Segment{
				Name:                seg.Name,
				TotalMeasuredTimeUs: proto.Float64(seg.MsPerStep * 1000.0),
			})
		}
	}
	return rec
}

func (st *liveStatsStore) sweepOtherIdleLocked(key, keepPlanHash string) {
	for pk, b := range st.instances {
		if pk.key == key && pk.planHash != keepPlanHash && b.inFlight == 0 {
			delete(st.instances, pk)
		}
	}
}

func (st *liveStatsStore) sweepExpiredIdleLocked(key, keepPlanHash string, now time.Time) {
	cutoff := now.Add(-liveStatsWindow)
	for pk, b := range st.instances {
		if pk.key == key && pk.planHash != keepPlanHash && b.inFlight == 0 && b.lastRequest.Before(cutoff) {
			delete(st.instances, pk)
		}
	}
}

func (st *liveStatsStore) getOrCreateLocked(pk instancePlanKey) *instanceLiveBucket {
	b, ok := st.instances[pk]
	if !ok {
		b = &instanceLiveBucket{planHash: pk.planHash}
		st.instances[pk] = b
	}
	return b
}

func (b *instanceLiveBucket) addWindowCountLocked(now time.Time, generated int32) {
	sec := now.Unix()
	idx := ((sec % liveStatsWindowSeconds) + liveStatsWindowSeconds) % liveStatsWindowSeconds
	slot := &b.window[idx]
	if slot.sec != sec {
		*slot = secondCounter{sec: sec}
	}
	slot.requests++
	if generated > 0 {
		slot.tokens += int64(generated)
	}
}

func (b *instanceLiveBucket) windowRatesLocked(now time.Time) (float64, float64) {
	nowSec := now.Unix()
	cutoffSec := nowSec - liveStatsWindowSeconds
	var reqs, toks int64
	for i := range b.window {
		s := b.window[i]
		if s.sec > cutoffSec && s.sec <= nowSec {
			reqs += s.requests
			toks += s.tokens
		}
	}
	windowSec := liveStatsWindow.Seconds()
	return roundLive3(float64(reqs) / windowSec), roundLive3(float64(toks) / windowSec)
}

func (b *instanceLiveBucket) pruneLocked(now time.Time) {
	cutoff := now.Add(-liveStatsWindow)
	keep := 0
	for keep < len(b.samples) && b.samples[keep].at.Before(cutoff) {
		keep++
	}
	if keep > 0 {
		b.samples = append(b.samples[:0], b.samples[keep:]...)
	}
}

func summarizeLiveSamples(samples []liveRequestSample) (msPerTok, stepMs, prefillMs *float64, segTimes []*pb.SegmentLiveTiming) {
	var msPerTokenVals, stepMsVals, prefillMsVals []float64
	var segOrder []string
	segSamples := make(map[string][]float64)

	for _, s := range samples {
		if s.hasMsPerToken {
			msPerTokenVals = append(msPerTokenVals, s.msPerToken)
		}
		if s.hasStepMs {
			stepMsVals = append(stepMsVals, s.stepMs)
		}
		if s.hasPrefill {
			prefillMsVals = append(prefillMsVals, s.prefillMs)
		}
		if len(s.segments) > 0 {
			segOrder = segOrder[:0]
			for _, seg := range s.segments {
				segOrder = append(segOrder, seg.name)
				segSamples[seg.name] = append(segSamples[seg.name], seg.msPerStep)
			}
		}
	}

	if len(msPerTokenVals) > 0 {
		msPerTok = proto.Float64(roundLive3(medianFloat64(msPerTokenVals)))
	}
	if len(stepMsVals) > 0 {
		stepMs = proto.Float64(roundLive3(medianFloat64(stepMsVals)))
	}
	if len(prefillMsVals) > 0 {
		prefillMs = proto.Float64(roundLive3(medianFloat64(prefillMsVals)))
	}
	segTimes = aggregateSegmentTimes(segOrder, segSamples)
	return msPerTok, stepMs, prefillMs, segTimes
}

func aggregateSegmentTimes(segOrder []string, segSamples map[string][]float64) []*pb.SegmentLiveTiming {
	if len(segOrder) == 0 {
		return nil
	}
	var totalSegMs float64
	medians := make([]float64, len(segOrder))
	for i, name := range segOrder {
		m := medianFloat64(segSamples[name])
		medians[i] = m
		totalSegMs += m
	}
	out := make([]*pb.SegmentLiveTiming, len(segOrder))
	for i, name := range segOrder {
		var pct float64
		if totalSegMs > 0 {
			pct = roundLive1(medians[i] / totalSegMs * 100.0)
		}
		out[i] = &pb.SegmentLiveTiming{
			Name:      name,
			MsPerStep: roundLive4(medians[i]),
			Percent:   pct,
		}
	}
	return out
}

func parseLiveTelemetry(raw string) (float64, bool, []liveSegmentSample) {
	if raw == "" {
		return 0, false, nil
	}
	var doc liveTelemetryDoc
	if err := json.Unmarshal([]byte(raw), &doc); err != nil {
		return 0, false, nil
	}
	var stepMs float64
	var hasStepMs bool
	if doc.StepMs != nil && doc.StepMs.P50 != nil && *doc.StepMs.P50 > 0 {
		stepMs = *doc.StepMs.P50
		hasStepMs = true
	}
	var segs []liveSegmentSample
	for _, seg := range doc.Segments {
		if seg.Name == "" || seg.MsPerStep < 0 {
			continue
		}
		segs = append(segs, liveSegmentSample{name: seg.Name, msPerStep: seg.MsPerStep})
	}
	return stepMs, hasStepMs, segs
}

func medianFloat64(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := make([]float64, len(vals))
	copy(cp, vals)
	sort.Float64s(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2.0
}

func roundLive1(v float64) float64 { return math.Round(v*10) / 10 }
func roundLive3(v float64) float64 { return math.Round(v*1000) / 1000 }
func roundLive4(v float64) float64 { return math.Round(v*10000) / 10000 }
