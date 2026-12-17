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
	"encoding/json"
	stderrors "errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"k8s.io/client-go/util/workqueue"
	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

// errInstanceLoading indicates that asynchronous progress is underway (manifest
// weight caching or executor weight rehydration).
var errInstanceLoading = stderrors.New("instance is loading on executor")

// errFallbackUpgrading indicates that an instance is actively serving on its
// eager fallback plan while missing compiled packages build in the background
// or wait for in-flight turns to finish before hot-upgrading.
var errFallbackUpgrading = stderrors.New("instance serving eager fallback while upgrading")

// errRuntimeUpgrading indicates that an instance is actively serving on its
// previous vxpu-runtime image while the target runtime artifact compiles in
// the background or waits for in-flight turns to finish before cutting over.
var errRuntimeUpgrading = stderrors.New("instance serving previous runtime while upgrading")

// errRuntimeUpgradeBackoff indicates a transient error while polling or
// fetching a target runtime artifact for a live fallback instance. The loop
// retries with backoff without marking the live instance Failed.
var errRuntimeUpgradeBackoff = stderrors.New("transient error checking target runtime upgrade")

// allowFallbackEnabled reports whether an optional allow_fallback flag allows
// serving on the eager fallback plan (default true when unset).
func allowFallbackEnabled(v *bool) bool {
	return v == nil || *v
}

// desiredAllowFallback reports whether desired allows eager fallback loading.
func desiredAllowFallback(desired *InstanceDesired) bool {
	if desired == nil || desired.Request == nil {
		return true
	}
	return allowFallbackEnabled(desired.Request.AllowFallback)
}

// runtimeDeadError wraps an exit error reported by the agent process table.
type runtimeDeadError struct {
	err error
}

func (e *runtimeDeadError) Error() string { return e.err.Error() }
func (e *runtimeDeadError) Unwrap() error { return e.err }

// manifestRewrite tracks an asynchronous manifest rewrite (weight caching) for an instance.
type manifestRewrite struct {
	// generation is the desired generation this rewrite was started for.
	generation int64
	// cancel aborts the background rewrite if the instance changes generation or is deleted.
	cancel context.CancelFunc
	// done is true once the background rewrite has finished.
	done bool
	// manifest is the rewritten manifest JSON when err is nil.
	manifest string
	// err is the rewrite error, if any.
	err error
}

// InstancePhase is the lifecycle phase of an instance in the reconciler.
type InstancePhase string

const (
	InstancePhaseNotLoaded InstancePhase = "not loaded"
	InstancePhaseLoading   InstancePhase = "loading"
	InstancePhaseChecking  InstancePhase = "checking"
	InstancePhasePassed    InstancePhase = "passed"
	InstancePhaseRefused   InstancePhase = "refused"
	InstancePhaseFailed    InstancePhase = "failed"
)

// InstanceStatus records the lifecycle standing of an instance.
type InstanceStatus struct {
	// Phase is the current reconciliation phase of the instance.
	Phase InstancePhase

	// LastError is the last error encountered during reconciliation, if any.
	LastError error

	// NextAttempt is when the next reconciliation attempt is due if the instance failed.
	NextAttempt time.Time

	// ObservedGeneration is the generation of desired state this status reflects.
	ObservedGeneration int64

	// PlanHash is the identity of the plan the executor reported for the loaded instance.
	PlanHash string

	// ServingFallback reports whether the instance is currently serving on an
	// uncompiled eager fallback plan while optimal compiled packages build in
	// the background.
	ServingFallback bool

	// TargetPlanHash is the canonical plan_hash of the optimal compiled plan
	// while the instance is compiling packages, serving fallback, or upgrading.
	TargetPlanHash string

	// CompilingPackages reports whether the reconciler is waiting on background
	// package compilation without serving an eager fallback plan.
	CompilingPackages bool

	// Upgrading reports whether the reconciler is hot-upgrading the executor from
	// the eager fallback plan or cutting over to a new vxpu-runtime image.
	Upgrading bool

	// RuntimeImage is the vxpu-runtime image currently serving or loading for this instance.
	RuntimeImage string

	// TargetRuntimeImage is the target vxpu-runtime image when a background
	// runtime upgrade is compiling or cutting over.
	TargetRuntimeImage string

	// RuntimeUpgradeError records the last background target compile error while
	// this instance continues serving on its previous runtime image.
	RuntimeUpgradeError error
}

func (s InstanceStatus) String() string {
	if s.LastError != nil {
		return fmt.Sprintf("%s (%v)", s.Phase, s.LastError)
	}
	return string(s.Phase)
}

// InstanceDesired records the desired specification for one model instance on an executor.
type InstanceDesired struct {
	// Key is the unique identifier for this instance.
	Key string

	// Model is the model name or artifact key.
	Model string

	// Revision is the catalog model revision (branch, tag, or commit) for by-name models.
	Revision string

	// Commit is the resolved modelstore commit SHA for by-name models.
	Commit string

	// Artifact is the modelstore artifact reference ("repository:tag") when known.
	Artifact string

	// RuntimeImage is the vxpu-runtime image that should run this instance's pod.
	// When empty, the server's current target runtime image is used.
	RuntimeImage string

	// Request is the load request containing manifest, binding, graphs, and plan.
	Request *pb.LoadModelRequest

	// Golden is the optional golden verification reference file.
	Golden *planpb.GoldenFile

	// ByName reports whether the instance was loaded by catalog name and uses planLoad.
	ByName bool

	// Generation is the sequence number of this desired state.
	Generation int64
}

// instanceState holds everything the reconciler knows about one model instance.
// ModelReconciler.mu guards all fields except lastUsed (atomic) and the turn
// gate fields guarded by turnMu so request paths never acquire r.mu.
type instanceState struct {
	// desired holds the desired specification for this instance, or nil when none is set.
	desired *InstanceDesired
	// status holds the current observed lifecycle standing of this instance.
	status InstanceStatus
	// endpoint holds the last resolved primary (worker 0) executor endpoint for this instance.
	endpoint string
	// endpoints holds all resolved worker executor endpoints (0..N-1) for this instance.
	endpoints []string
	// agentHost holds the primary vxpu-agent host (pod IP or local-agent address) for this instance.
	agentHost string
	// placement holds the resolved pod placement for this instance's live runtime.
	placement Placement
	// plan holds the active execution plan loaded or emitted for this instance.
	plan *planpb.PlanFile
	// optimalPlan holds the optimal compiled plan before any eager fallback rewrite.
	optimalPlan *planpb.PlanFile
	// cachedInfo caches the probed executor hardware info for cachedInfoEndpoint.
	cachedInfo *executorInfo
	// cachedInfoEndpoint is the endpoint that cachedInfo was probed from.
	cachedInfoEndpoint string
	// loadedGen records the generation that finished loading on an executor.
	loadedGen int64
	// verifiedGen records the generation that passed verification checks.
	verifiedGen int64
	// passedGen records the latest generation that reached Passed.
	passedGen int64
	// fallbackActive reports whether loadedGen is serving the eager fallback plan.
	fallbackActive bool
	// upgrading reports whether loadedGen is hot-upgrading from eager fallback or cutting over runtimes.
	upgrading bool
	// fallbackBuildFailed records that background compilation terminally failed while serving fallback.
	fallbackBuildFailed bool
	// fallbackBuildErr records the terminal background compilation error when fallbackBuildFailed is true.
	fallbackBuildErr error
	// runtimeUpgradeTarget is the target runtime image associated with runtimeUpgradeErr.
	runtimeUpgradeTarget string
	// runtimeUpgradeErr records the last background target compile error while serving on a previous runtime.
	runtimeUpgradeErr error
	// lastUsed stores monotonic nanoseconds since the reconciler epoch for keep-alive tracking.
	lastUsed atomic.Int64
	// turnMu guards inFlight, upgradePending, and upgradeBlocked to coordinate
	// active inference turns with hot-upgrade swaps.
	turnMu sync.Mutex
	// inFlight counts active inference turns executing on this instance.
	inFlight int
	// upgradePending reports whether a hot-upgrade is waiting for inFlight to reach zero.
	upgradePending bool
	// upgradeBlocked prevents new turns from starting while a hot-upgrade swaps the executor plan.
	upgradeBlocked bool
	// rewrite tracks an in-flight or completed background manifest rewrite.
	rewrite *manifestRewrite
	// teardown reports whether the reconciler removed desired state and still needs to tear down this instance.
	teardown bool
	// notify wakes blocked Wait callers when status or desired state changes.
	notify chan struct{}
}

func (inst *instanceState) setUpgradeBlocked(blocked bool) {
	inst.turnMu.Lock()
	inst.upgradeBlocked = blocked
	if !blocked {
		inst.upgradePending = false
	}
	inst.turnMu.Unlock()
}

func (inst *instanceState) tryClaimUpgradeGate() bool {
	inst.turnMu.Lock()
	defer inst.turnMu.Unlock()
	if inst.inFlight > 0 {
		inst.upgradePending = true
		return false
	}
	inst.upgradePending = false
	inst.upgradeBlocked = true
	return true
}

func (inst *instanceState) notifyLocked() {
	if inst.notify != nil {
		close(inst.notify)
		inst.notify = nil
	}
}

func (inst *instanceState) cancelRewriteLocked() {
	if inst.rewrite != nil {
		if inst.rewrite.cancel != nil {
			inst.rewrite.cancel()
		}
		inst.rewrite = nil
	}
}

func (inst *instanceState) resetFallbackLocked() {
	inst.optimalPlan = nil
	inst.fallbackActive = false
	inst.upgrading = false
	inst.fallbackBuildFailed = false
	inst.fallbackBuildErr = nil
	inst.runtimeUpgradeTarget = ""
	inst.runtimeUpgradeErr = nil
	inst.setUpgradeBlocked(false)
}

func (inst *instanceState) deleteDesiredLocked() {
	inst.desired = nil
	inst.plan = nil
	inst.resetFallbackLocked()
	inst.loadedGen, inst.verifiedGen, inst.passedGen = 0, 0, 0
	inst.status = InstanceStatus{}
	inst.cancelRewriteLocked()
	inst.teardown = true
	inst.notifyLocked()
}

func (inst *instanceState) isExpiredLocked(keepAlive time.Duration, nowNanos int64) bool {
	if keepAlive <= 0 || inst.desired == nil || inst.passedGen != inst.desired.Generation {
		return false
	}
	if inst.status.Phase == InstancePhaseNotLoaded || inst.status.Phase == InstancePhaseLoading || inst.status.Phase == InstancePhaseChecking {
		return false
	}
	return time.Duration(nowNanos-inst.lastUsed.Load()) >= keepAlive
}

// ModelReconciler reconciles desired model instances with actual executor state.
type ModelReconciler struct {
	// server is the router server providing executor and agent connections.
	server *Server

	// mu guards writes to instances, all non-atomic fields of each instanceState, stopCancel, and stopped.
	mu sync.RWMutex

	// instances maps each instance key to its *instanceState.
	// Storing entries in a sync.Map lets Touch update lastUsed without acquiring mu.
	instances sync.Map

	// epoch is the monotonic time base for lastUsed timestamps.
	epoch time.Time

	// queue is the work queue of instance keys to reconcile.
	queue workqueue.TypedDelayingInterface[string]

	// limiter is the rate limiter used for backoff.
	limiter workqueue.TypedRateLimiter[string]

	// pollInterval is the fixed interval to poll when an instance is actively loading.
	pollInterval time.Duration

	// resyncPeriod is the interval between periodic resyncs of all desired instances.
	resyncPeriod time.Duration

	// keepAlive is how long an idle instance remains desired before removal.
	keepAlive time.Duration

	// localBuilds tracks asynchronous local-agent package compilations keyed by
	// their deterministic build identity. Guarded by mu.
	localBuilds map[string]*localPackageBuild

	// stopCancel cancels the loop context and any background rewrites when Stop runs.
	stopCancel context.CancelFunc

	// stopped reports whether Stop has run.
	stopped bool

	// wg tracks background goroutines started by the reconciler.
	wg sync.WaitGroup
}

// ReconcilerOption configures a ModelReconciler.
type ReconcilerOption func(*ModelReconciler)

// WithRateLimiter sets the rate limiter used for backoff.
func WithRateLimiter(limiter workqueue.TypedRateLimiter[string]) ReconcilerOption {
	return func(r *ModelReconciler) {
		r.limiter = limiter
	}
}

// WithPollInterval sets the polling interval used while an instance is loading.
func WithPollInterval(d time.Duration) ReconcilerOption {
	return func(r *ModelReconciler) {
		r.pollInterval = d
	}
}

// WithResyncPeriod sets the periodic resync interval for desired instances.
func WithResyncPeriod(d time.Duration) ReconcilerOption {
	return func(r *ModelReconciler) {
		r.resyncPeriod = d
	}
}

// WithKeepAlive sets how long an idle instance remains desired before removal.
// A non-positive duration disables idle expiry.
func WithKeepAlive(d time.Duration) ReconcilerOption {
	return func(r *ModelReconciler) {
		r.keepAlive = d
	}
}

// NewModelReconciler creates a reconciler for the given server.
func NewModelReconciler(s *Server, opts ...ReconcilerOption) *ModelReconciler {
	r := &ModelReconciler{
		server:       s,
		epoch:        time.Now(),
		queue:        workqueue.NewTypedDelayingQueue[string](),
		limiter:      workqueue.NewTypedItemExponentialFailureRateLimiter[string](100*time.Millisecond, 5*time.Second),
		pollInterval: 100 * time.Millisecond,
		resyncPeriod: 10 * time.Second,
		keepAlive:    time.Duration(executorKeepAliveSeconds()) * time.Second,
	}
	for _, opt := range opts {
		opt(r)
	}
	return r
}

func (r *ModelReconciler) get(key string) *instanceState {
	if v, ok := r.instances.Load(key); ok {
		return v.(*instanceState)
	}
	return nil
}

func (r *ModelReconciler) getOrCreateLocked(key string) *instanceState {
	if inst := r.get(key); inst != nil {
		return inst
	}
	inst := &instanceState{}
	r.instances.Store(key, inst)
	return inst
}

// Status reports the current status of an instance.
func (r *ModelReconciler) Status(key string) InstanceStatus {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if inst := r.get(key); inst != nil && inst.status.Phase != "" {
		return inst.status
	}
	return InstanceStatus{Phase: InstancePhaseNotLoaded}
}

// Desired reports the current desired state recorded for an instance.
func (r *ModelReconciler) Desired(key string) (InstanceDesired, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if inst := r.get(key); inst != nil && inst.desired != nil {
		return *inst.desired, true
	}
	return InstanceDesired{}, false
}

// ActiveByModelCommit returns the key and desired state of an active by-name
// instance matching model and commit, regardless of its current runtime image.
func (r *ModelReconciler) ActiveByModelCommit(model, commit string) (string, InstanceDesired, bool) {
	if model == "" || commit == "" {
		return "", InstanceDesired{}, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	var foundKey string
	var found InstanceDesired
	r.instances.Range(func(k, v any) bool {
		inst := v.(*instanceState)
		if inst.desired != nil && inst.desired.ByName && inst.desired.Request != nil &&
			inst.desired.Commit == commit && strings.EqualFold(inst.desired.Model, model) {
			foundKey = k.(string)
			found = *inst.desired
			return false
		}
		return true
	})
	return foundKey, found, foundKey != ""
}

// Endpoint returns the reconciler's last observed executor endpoint for key,
// or empty when none is recorded.
func (r *ModelReconciler) Endpoint(key string) string {
	inst := r.get(key)
	if inst == nil {
		return ""
	}
	r.mu.RLock()
	ep := inst.endpoint
	r.mu.RUnlock()
	return ep
}

// Touch records activity for an instance, extending its keep-alive window.
// Serving requests pay one lock-free sync.Map lookup and one atomic store without acquiring r.mu.
func (r *ModelReconciler) Touch(key string) {
	if inst := r.get(key); inst != nil {
		inst.lastUsed.Store(int64(time.Since(r.epoch)))
	}
}

// BeginRequest increments the active inference turn counter for key and returns
// a callback that decrements it. It returns (nil, false) when a hot-upgrade has
// claimed the upgrade gate so callers do not dispatch a turn mid-reload.
func (r *ModelReconciler) BeginRequest(key string) (func(), bool) {
	inst := r.get(key)
	if inst == nil {
		return func() {}, true
	}
	inst.turnMu.Lock()
	if inst.upgradeBlocked {
		inst.turnMu.Unlock()
		return nil, false
	}
	inst.inFlight++
	inst.turnMu.Unlock()
	return func() {
		inst.turnMu.Lock()
		inst.inFlight--
		wake := inst.inFlight == 0 && inst.upgradePending
		inst.turnMu.Unlock()
		if wake {
			r.queue.Add(key)
		}
	}, true
}

func (r *ModelReconciler) detachLocalBuildsLocked(key string) {
	for buildKey, b := range r.localBuilds {
		if b == nil {
			delete(r.localBuilds, buildKey)
			continue
		}
		delete(b.waiters, key)
		if len(b.waiters) == 0 {
			if b.cancel != nil {
				b.cancel()
			}
			delete(r.localBuilds, buildKey)
		}
	}
}

// DeleteDesired removes the desired state for an instance owned by the reconciler
// and enqueues it for teardown. Calling DeleteDesired for a key the reconciler
// never held does nothing.
func (r *ModelReconciler) DeleteDesired(key string) {
	r.mu.Lock()
	inst := r.get(key)
	if inst == nil || inst.desired == nil {
		r.mu.Unlock()
		return
	}
	inst.deleteDesiredLocked()
	r.detachLocalBuildsLocked(key)
	r.mu.Unlock()
	r.server.resetInstanceMetrics(key)
	r.limiter.Forget(key)
	r.queue.Add(key)
}

func (r *ModelReconciler) setStatus(ctx context.Context, key string, st InstanceStatus) {
	r.mu.Lock()
	defer r.mu.Unlock()
	inst := r.get(key)
	if inst == nil || inst.desired == nil || inst.desired.Generation != st.ObservedGeneration {
		return
	}
	prev := inst.status
	inst.status = st
	if st.Phase == InstancePhaseRefused || st.Phase == InstancePhaseFailed {
		inst.upgrading = false
		inst.setUpgradeBlocked(false)
	}
	if st.Phase == InstancePhasePassed && inst.passedGen != st.ObservedGeneration {
		inst.passedGen = st.ObservedGeneration
		inst.lastUsed.Store(int64(time.Since(r.epoch)))
	}
	inst.notifyLocked()
	if prev.Phase != st.Phase || prev.ObservedGeneration != st.ObservedGeneration || prev.LastError != st.LastError || prev.PlanHash != st.PlanHash || prev.ServingFallback != st.ServingFallback || prev.TargetPlanHash != st.TargetPlanHash || prev.Upgrading != st.Upgrading || prev.RuntimeImage != st.RuntimeImage || prev.TargetRuntimeImage != st.TargetRuntimeImage || prev.RuntimeUpgradeError != st.RuntimeUpgradeError {
		klog.FromContext(ctx).Info("Instance status changed",
			"key", key, "phase", st.Phase, "generation", st.ObservedGeneration,
			"plan_hash", st.PlanHash, "serving_fallback", st.ServingFallback,
			"target_plan_hash", st.TargetPlanHash, "runtime_image", st.RuntimeImage,
			"target_runtime_image", st.TargetRuntimeImage, "runtime_upgrade_error", st.RuntimeUpgradeError,
			"error", st.LastError)
	}
}

func desiredEqual(a, b InstanceDesired, alreadyCompiled bool) bool {
	if a.Key != b.Key || a.Model != b.Model || a.Commit != b.Commit || a.Artifact != b.Artifact || a.RuntimeImage != b.RuntimeImage || a.ByName != b.ByName || !proto.Equal(a.Golden, b.Golden) {
		return false
	}
	if proto.Equal(a.Request, b.Request) {
		return true
	}
	if a.Request == nil || b.Request == nil {
		return false
	}
	// Only bump generation for an AllowFallback change when transitioning from
	// false to true before the compiled plan is active.
	if alreadyCompiled || allowFallbackEnabled(a.Request.AllowFallback) || !allowFallbackEnabled(b.Request.AllowFallback) {
		aClone := proto.CloneOf(a.Request)
		bClone := proto.CloneOf(b.Request)
		aClone.AllowFallback = nil
		bClone.AllowFallback = nil
		return proto.Equal(aClone, bClone)
	}
	return false
}

// SetDesired registers or updates desired state for an instance and enqueues it.
// It returns the generation of the desired state.
func (r *ModelReconciler) SetDesired(desired InstanceDesired) int64 {
	localAgent := r.server.hasLocalAgent()
	targetRuntime := r.server.runtimeImage()
	var evicted []string

	r.mu.Lock()
	if r.stopped {
		r.mu.Unlock()
		return 0
	}
	if localAgent {
		// Local-agent mode runs one shared executor process, so switching to a
		// different model evicts any other active instance immediately.
		r.instances.Range(func(k, v any) bool {
			otherKey, other := k.(string), v.(*instanceState)
			if otherKey != desired.Key && other.desired != nil {
				other.deleteDesiredLocked()
				r.detachLocalBuildsLocked(otherKey)
				r.limiter.Forget(otherKey)
				r.queue.Add(otherKey)
				evicted = append(evicted, otherKey)
			}
			return true
		})
	}
	inst := r.getOrCreateLocked(desired.Key)
	inst.teardown = false
	desired.Generation = 1
	if inst.desired != nil {
		if inst.desired.ByName && desired.ByName &&
			inst.desired.Commit != "" && inst.desired.Commit == desired.Commit &&
			targetRuntime != "" && inst.desired.RuntimeImage == targetRuntime &&
			desired.RuntimeImage != "" && desired.RuntimeImage != targetRuntime {
			// A background cutover already moved this instance to the target
			// runtime; keep the upgraded desired state instead of downgrading.
			inst.lastUsed.Store(int64(time.Since(r.epoch)))
			gen := inst.desired.Generation
			r.mu.Unlock()
			for _, k := range evicted {
				r.server.forgetLocalModel(k)
			}
			return gen
		}
		alreadyCompiled := inst.status.Phase == InstancePhasePassed && !inst.status.ServingFallback
		if desiredEqual(*inst.desired, desired, alreadyCompiled) {
			inst.lastUsed.Store(int64(time.Since(r.epoch)))
			if inst.status.Phase != InstancePhasePassed && inst.status.Phase != InstancePhaseRefused {
				if inst.status.Phase == InstancePhaseFailed {
					inst.status = InstanceStatus{Phase: InstancePhaseNotLoaded, ObservedGeneration: inst.desired.Generation}
					inst.loadedGen = 0
					inst.notifyLocked()
				}
				r.queue.Add(desired.Key)
			}
			gen := inst.desired.Generation
			r.mu.Unlock()
			for _, k := range evicted {
				r.server.forgetLocalModel(k)
			}
			return gen
		}
		desired.Generation = inst.desired.Generation + 1
	}
	inst.desired = &desired
	inst.plan = nil
	inst.resetFallbackLocked()
	inst.cancelRewriteLocked()
	if inst.status.Phase != InstancePhaseLoading {
		inst.status = InstanceStatus{Phase: InstancePhaseNotLoaded, ObservedGeneration: desired.Generation}
	}
	inst.notifyLocked()
	r.queue.Add(desired.Key)
	r.mu.Unlock()
	if isSpeculativeLoadRequest(desired.Request) {
		r.server.resetInstanceLatencyMetrics(desired.Key)
	} else {
		r.server.resetInstanceMetrics(desired.Key)
	}
	for _, k := range evicted {
		r.server.forgetLocalModel(k)
	}
	return desired.Generation
}

func isSpeculativeLoadRequest(req *pb.LoadModelRequest) bool {
	if req == nil {
		return false
	}
	if req.GetPlanFile().GetSpeculation() != nil {
		return true
	}
	return len(req.GetVerifyGraph()) > 0 || len(req.GetDraftGraph()) > 0
}

// InstanceSnapshot holds a point-in-time copy of one reconciler instance's state
// for read-only inspection without holding the reconciler lock.
type InstanceSnapshot struct {
	// Key is the unique instance key in the reconciler.
	Key string
	// Model is the model name or repository recorded in desired state.
	Model string
	// Generation is the current desired generation.
	Generation int64
	// Status is the current observed lifecycle status of this instance.
	Status InstanceStatus
	// Endpoint is the last resolved executor runtime endpoint for this instance.
	Endpoint string
	// Endpoints lists all resolved worker endpoints when the instance spans a multi-host slice.
	Endpoints []string
	// AgentHost is the primary vxpu-agent host (pod IP or local-agent address) for this instance.
	AgentHost string
	// Placement is the resolved pod placement for this instance's live runtime.
	Placement Placement
	// HasPlan reports whether the reconciler holds an execution plan for this instance.
	HasPlan bool
	// HasEstimates reports whether the reconciler holds manifest and binding metadata for hardware estimates.
	HasEstimates bool
}

func instanceSnapshotLocked(key string, inst *instanceState) InstanceSnapshot {
	st := inst.status
	if st.Phase == "" {
		st.Phase = InstancePhaseNotLoaded
	}
	return InstanceSnapshot{
		Key:          key,
		Model:        inst.desired.Model,
		Generation:   inst.desired.Generation,
		Status:       st,
		Endpoint:     inst.endpoint,
		Endpoints:    slices.Clone(inst.endpoints),
		AgentHost:    inst.agentHost,
		Placement:    inst.placement,
		HasPlan:      inst.plan != nil || inst.desired.Request.GetPlanFile() != nil,
		HasEstimates: inst.desired.Request.GetManifestJson() != "" && inst.desired.Request.GetBindingJson() != "",
	}
}

// Instance returns a read-only snapshot of one active desired instance tracked
// by the reconciler, or false when key has no active desired state.
func (r *ModelReconciler) Instance(key string) (InstanceSnapshot, bool) {
	inst := r.get(key)
	if inst == nil {
		return InstanceSnapshot{}, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	if inst.desired == nil {
		return InstanceSnapshot{}, false
	}
	return instanceSnapshotLocked(key, inst), true
}

// InstancePlanData holds the execution plan and artifact inputs needed to render
// an instance's EXPLAIN model tree without holding the reconciler lock.
type InstancePlanData struct {
	// Key is the unique instance key in the reconciler.
	Key string
	// Model is the model name or repository recorded in desired state.
	Model string
	// Endpoint is the last resolved executor runtime endpoint for this instance.
	Endpoint string
	// Plan is a cloned copy of the execution plan emitted or supplied for this instance.
	Plan *planpb.PlanFile
	// DecodeGraph is the exported decode.pt2 archive bytes, if available.
	DecodeGraph []byte
	// VerifyGraph is the exported verify.pt2 archive bytes, if available.
	VerifyGraph []byte
	// ManifestJSON is the artifact manifest JSON, if available.
	ManifestJSON string
	// BindingJSON is the artifact binding JSON, if available.
	BindingJSON string
}

// Snapshot returns a read-only copy of every active desired instance tracked by
// the reconciler. It acquires only the reconciler read lock and performs no I/O.
func (r *ModelReconciler) Snapshot() []InstanceSnapshot {
	r.mu.RLock()
	defer r.mu.RUnlock()
	var out []InstanceSnapshot
	r.instances.Range(func(k, v any) bool {
		key, inst := k.(string), v.(*instanceState)
		if inst.desired == nil {
			return true
		}
		out = append(out, instanceSnapshotLocked(key, inst))
		return true
	})
	return out
}

// InstancePlan returns the execution plan and graph inputs for one instance key.
// It returns false when key is not an active desired instance in the reconciler.
func (r *ModelReconciler) InstancePlan(key string) (InstancePlanData, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	inst := r.get(key)
	if inst == nil || inst.desired == nil {
		return InstancePlanData{}, false
	}
	plan := inst.plan
	if plan == nil {
		plan = inst.desired.Request.GetPlanFile()
	}
	var planCopy *planpb.PlanFile
	if plan != nil {
		planCopy = proto.CloneOf(plan)
	}
	return InstancePlanData{
		Key:          key,
		Model:        inst.desired.Model,
		Endpoint:     inst.endpoint,
		Plan:         planCopy,
		DecodeGraph:  inst.desired.Request.GetDecodeGraph(),
		VerifyGraph:  inst.desired.Request.GetVerifyGraph(),
		ManifestJSON: inst.desired.Request.GetManifestJson(),
		BindingJSON:  inst.desired.Request.GetBindingJson(),
	}, true
}

func (r *ModelReconciler) waitUntil(ctx context.Context, key string, gen int64, ready func(InstanceStatus) bool) (InstanceStatus, error) {
	for {
		if ctx.Err() != nil {
			return InstanceStatus{}, ctx.Err()
		}
		r.mu.Lock()
		if r.stopped {
			r.mu.Unlock()
			return InstanceStatus{}, status.Error(codes.Unavailable, "router is shutting down")
		}
		inst := r.get(key)
		if inst == nil || inst.desired == nil {
			r.mu.Unlock()
			return InstanceStatus{Phase: InstancePhaseNotLoaded}, status.Error(codes.Aborted, "model instance was removed")
		}
		st := inst.status
		if st.ObservedGeneration >= gen && ready(st) {
			r.mu.Unlock()
			return st, nil
		}
		if inst.notify == nil {
			inst.notify = make(chan struct{})
		}
		ch := inst.notify
		r.mu.Unlock()

		select {
		case <-ctx.Done():
			return InstanceStatus{}, ctx.Err()
		case <-ch:
		}
	}
}

// Wait waits until the instance reaches a terminal phase (Passed, Refused, or Failed)
// for gen (or a newer generation), until desired state is removed, until the reconciler
// stops, or until ctx ends.
func (r *ModelReconciler) Wait(ctx context.Context, key string, gen int64) (InstanceStatus, error) {
	return r.waitUntil(ctx, key, gen, func(st InstanceStatus) bool {
		return st.Phase == InstancePhasePassed || st.Phase == InstancePhaseRefused || st.Phase == InstancePhaseFailed
	})
}

// WaitCompiled waits until the instance reaches a compiled Passed state
// (ServingFallback == false) for gen (or newer), fails/refuses, or encounters a
// terminal package compile failure while serving eager fallback.
func (r *ModelReconciler) WaitCompiled(ctx context.Context, key string, gen int64) (InstanceStatus, error) {
	return r.waitUntil(ctx, key, gen, func(st InstanceStatus) bool {
		if st.Phase == InstancePhaseRefused || st.Phase == InstancePhaseFailed {
			return true
		}
		return st.Phase == InstancePhasePassed && (!st.ServingFallback || st.LastError != nil)
	})
}

// Reconcile step outcomes fall into three categories for the loop:
//
//  1. Not ready yet (errInstanceLoading): work is in progress (the router is
//     caching manifest weights in the background or the executor is loading
//     weights). The loop requeues at the fixed pollInterval without advancing
//     exponential failure backoff, and callers keep waiting.
//  2. Refused (isRefusal): the request itself is wrong or cannot be satisfied as
//     it stands (InvalidArgument, FailedPrecondition, or TokenMismatchError). The
//     loop marks the instance Refused with LastError and stops retrying until
//     desired state changes; waiting callers receive the error immediately.
//  3. Failed (any other error): the step failed (runtime crash, executor
//     LOAD_STATE_FAILED, Internal or other RPC error, or infrastructure error).
//     The loop requeues with exponential backoff. Unless the error is a transient
//     Unavailable transport error on a live runtime (which leaves status
//     unchanged while retrying), the loop records InstancePhaseFailed with
//     LastError and NextAttempt so waiting callers receive the error immediately
//     while the loop retries behind them.
func isRefusal(err error) bool {
	if err == nil {
		return false
	}
	var mismatch *kernelplan.TokenMismatchError
	if stderrors.As(err, &mismatch) {
		return true
	}
	code := status.Code(err)
	return code == codes.InvalidArgument || code == codes.FailedPrecondition
}

// Enqueue adds an instance key to the reconciliation queue.
func (r *ModelReconciler) Enqueue(key string) {
	r.queue.Add(key)
}

// EnqueueAll enqueues every active desired instance for immediate reconciliation.
func (r *ModelReconciler) EnqueueAll() {
	r.mu.RLock()
	var keys []string
	r.instances.Range(func(k, v any) bool {
		key, inst := k.(string), v.(*instanceState)
		if inst.desired != nil {
			keys = append(keys, key)
		}
		return true
	})
	r.mu.RUnlock()
	for _, k := range keys {
		r.queue.Add(k)
	}
}

// Start runs the worker loop in the background until ctx is canceled or Stop is called.
func (r *ModelReconciler) Start(ctx context.Context) {
	r.mu.Lock()
	if r.stopped || r.stopCancel != nil {
		r.mu.Unlock()
		return
	}
	loopCtx, cancel := context.WithCancel(ctx)
	r.stopCancel = cancel
	r.wg.Add(2)
	r.mu.Unlock()

	go func() {
		defer r.wg.Done()
		for r.processNext(loopCtx) {
		}
	}()
	go func() {
		defer r.wg.Done()
		if r.resyncPeriod <= 0 {
			<-loopCtx.Done()
			r.markStopped()
			r.queue.ShutDown()
			return
		}
		ticker := time.NewTicker(r.resyncPeriod)
		defer ticker.Stop()
		for {
			select {
			case <-loopCtx.Done():
				r.markStopped()
				r.queue.ShutDown()
				return
			case <-ticker.C:
				r.resync(loopCtx)
			}
		}
	}()
}

func (r *ModelReconciler) markStopped() (alreadyStopped bool, remaining int, cancel context.CancelFunc) {
	r.mu.Lock()
	defer r.mu.Unlock()
	alreadyStopped = r.stopped
	r.stopped = true
	cancel = r.stopCancel
	r.instances.Range(func(_, v any) bool {
		inst := v.(*instanceState)
		if inst.desired != nil {
			remaining++
		}
		inst.cancelRewriteLocked()
		inst.notifyLocked()
		return true
	})
	for k, b := range r.localBuilds {
		if b != nil && b.cancel != nil {
			b.cancel()
		}
		delete(r.localBuilds, k)
	}
	return alreadyStopped, remaining, cancel
}

func (r *ModelReconciler) resync(ctx context.Context) {
	r.mu.Lock()
	nowNanos := int64(time.Since(r.epoch))
	var expired, active []string
	r.instances.Range(func(k, v any) bool {
		key, inst := k.(string), v.(*instanceState)
		if inst.desired != nil {
			if inst.isExpiredLocked(r.keepAlive, nowNanos) {
				inst.deleteDesiredLocked()
				r.detachLocalBuildsLocked(key)
				expired = append(expired, key)
			} else {
				active = append(active, key)
			}
		}
		return true
	})
	r.mu.Unlock()
	for _, k := range expired {
		r.server.resetInstanceMetrics(k)
		klog.FromContext(ctx).Info("Instance keep-alive expired; removing desired state", "key", k, "keep_alive", r.keepAlive)
		r.limiter.Forget(k)
		r.queue.Add(k)
	}
	for _, k := range active {
		r.queue.Add(k)
	}
}

// Stop shuts down the reconcile loop, cancels in-flight work, and waits for all
// loop goroutines to exit. Stop leaves executor pods running so a restarted
// router can adopt them without reloading models from scratch.
func (r *ModelReconciler) Stop() {
	alreadyStopped, remaining, cancel := r.markStopped()
	if cancel != nil {
		cancel()
	}
	r.queue.ShutDown()
	r.wg.Wait()
	if !alreadyStopped && remaining > 0 {
		klog.Background().Info("Reconcile loop stopped; leaving executor pods running for adoption after restart",
			"instances", remaining)
	}
}

// ProcessNext processes a single item from the work queue.
func (r *ModelReconciler) ProcessNext(ctx context.Context) bool {
	return r.processNext(ctx)
}

func (r *ModelReconciler) processNext(ctx context.Context) bool {
	key, shutdown := r.queue.Get()
	if shutdown {
		return false
	}
	defer r.queue.Done(key)
	if ctx.Err() != nil {
		return false
	}
	err := r.Reconcile(ctx, key)
	if ctx.Err() != nil {
		return false
	}
	r.handleResult(ctx, key, err)
	return true
}

func (r *ModelReconciler) handleResult(ctx context.Context, key string, err error) {
	st := r.Status(key)
	if st.Phase == InstancePhaseRefused {
		r.limiter.Forget(key)
		return
	}
	if err == nil {
		if st.Phase == InstancePhasePassed {
			r.limiter.Forget(key)
		}
		return
	}
	if stderrors.Is(err, errFallbackUpgrading) || stderrors.Is(err, errRuntimeUpgrading) {
		r.limiter.Forget(key)
		r.queue.AddAfter(key, r.pollInterval)
		return
	}
	if stderrors.Is(err, errRuntimeUpgradeBackoff) {
		delay := r.limiter.When(key)
		r.queue.AddAfter(key, delay)
		return
	}
	if stderrors.Is(err, errInstanceLoading) {
		r.queue.AddAfter(key, r.pollInterval)
		return
	}
	delay := r.limiter.When(key)
	r.queue.AddAfter(key, delay)
	if status.Code(err) != codes.Unavailable {
		if desired, ok := r.Desired(key); ok {
			r.setStatus(ctx, key, InstanceStatus{
				Phase:              InstancePhaseFailed,
				LastError:          err,
				NextAttempt:        time.Now().Add(delay),
				ObservedGeneration: desired.Generation,
			})
		}
	}
}

// Reconcile observes the actual state of an instance fresh and takes the next idempotent step.
func (r *ModelReconciler) Reconcile(ctx context.Context, key string) error {
	inst := r.get(key)
	if inst == nil {
		return nil
	}
	r.mu.RLock()
	desired, shouldTeardown, st, loadedGen, verifiedGen := inst.desired, inst.teardown, inst.status, inst.loadedGen, inst.verifiedGen
	r.mu.RUnlock()
	if desired == nil {
		if !shouldTeardown {
			return nil
		}
		if err := r.teardownInstance(ctx, key, inst); err != nil {
			return err
		}
		r.mu.Lock()
		inst.teardown = false
		if inst.desired == nil && inst.endpoint == "" && inst.rewrite == nil && inst.notify == nil && inst.status.Phase == "" {
			r.instances.Delete(key)
		}
		r.mu.Unlock()
		return nil
	}
	if st.Phase == InstancePhaseRefused && st.ObservedGeneration == desired.Generation {
		return nil
	}

	endpoint, agentClient, placement, err := r.resolveEndpoint(ctx, inst, desired)
	if err != nil {
		return err
	}
	conn, err := r.server.executorConn(endpoint)
	if err != nil {
		return err
	}
	execClient := pb.NewExecutorClient(conn)

	loadResp, err := execClient.GetLoad(ctx, &pb.GetLoadRequest{})
	if err != nil {
		return r.handleRPCErr(ctx, agentClient, inst, err)
	}

	if loadResp.State == pb.LoadState_LOAD_STATE_FAILED && loadedGen == desired.Generation {
		r.mu.Lock()
		inst.loadedGen = 0
		inst.fallbackActive = false
		inst.upgrading = false
		inst.setUpgradeBlocked(false)
		r.mu.Unlock()
		return fmt.Errorf("model load failed on executor: %s", loadResp.Error)
	}
	currentRuntime := r.server.instanceRuntimeImage(desired)
	targetRuntime := r.server.runtimeImage()
	upgradeTarget := ""
	if desired.ByName && desired.Commit != "" && r.server.weightStore != nil && !r.server.hasLocalAgent() &&
		targetRuntime != "" && currentRuntime != "" && currentRuntime != targetRuntime {
		upgradeTarget = targetRuntime
	}

	if loadResp.State == pb.LoadState_LOAD_STATE_LOADING {
		r.mu.RLock()
		upgrading := inst.upgrading
		targetHash := inst.optimalPlan.GetPlanHash()
		r.mu.RUnlock()
		r.setStatus(ctx, key, InstanceStatus{
			Phase:              InstancePhaseLoading,
			ObservedGeneration: desired.Generation,
			TargetPlanHash:     targetHash,
			Upgrading:          upgrading,
			RuntimeImage:       currentRuntime,
			TargetRuntimeImage: upgradeTarget,
		})
		return r.handleRPCErr(ctx, agentClient, inst, errInstanceLoading)
	}

	if loadResp.State != pb.LoadState_LOAD_STATE_READY || loadedGen != desired.Generation {
		r.mu.RLock()
		upgrading := inst.upgrading
		r.mu.RUnlock()
		if cur := r.Status(key); cur.Phase != InstancePhaseLoading || cur.ObservedGeneration != desired.Generation || cur.Upgrading != upgrading || cur.RuntimeImage != currentRuntime {
			r.setStatus(ctx, key, InstanceStatus{
				Phase:              InstancePhaseLoading,
				ObservedGeneration: desired.Generation,
				Upgrading:          upgrading,
				RuntimeImage:       currentRuntime,
				TargetRuntimeImage: upgradeTarget,
			})
		}
		reqCopy, err := r.prepareLoadRequest(ctx, inst, desired)
		if err != nil {
			return err
		}
		var info *executorInfo
		if desired.ByName || (desired.Request != nil && desired.Request.ManifestJson != "" && reqCopy.PlanFile == nil) {
			info, err = r.describeAndCacheExecutor(ctx, inst, execClient, endpoint)
			if err != nil {
				return r.handleRPCErr(ctx, agentClient, inst, err)
			}
		}
		if desired.Request != nil && desired.Request.ManifestJson != "" && reqCopy.PlanFile == nil {
			var store kernelplan.PackageStore
			if r.server.weightStore != nil {
				store = r.server.weightStore
			}
			planFile, err := emitPlanForExecutorInfo(ctx, info, agentClient, store, desired.Request)
			if err != nil {
				if isRefusal(err) {
					r.setStatus(ctx, key, InstanceStatus{Phase: InstancePhaseRefused, LastError: err, ObservedGeneration: desired.Generation})
					return nil
				}
				return err
			}
			reqCopy.PlanFile = planFile
		}
		if reqCopy.PlanFile != nil && reqCopy.PlanFile.GetPlanHash() == "" && len(planPackageKeys(reqCopy.PlanFile)) > 0 {
			if err := kernelplan.EnsurePlanIdentity(reqCopy.PlanFile); err != nil {
				r.setStatus(ctx, key, InstanceStatus{Phase: InstancePhaseRefused, LastError: status.Errorf(codes.InvalidArgument, "plan identity: %v", err), ObservedGeneration: desired.Generation})
				return nil
			}
		}
		if reqCopy.PlanFile != nil {
			r.mu.Lock()
			if inst.desired != nil && inst.desired.Generation == desired.Generation {
				inst.plan = proto.CloneOf(reqCopy.PlanFile)
				inst.optimalPlan = proto.CloneOf(reqCopy.PlanFile)
			}
			r.mu.Unlock()
		}
		if desired.ByName {
			r.applyByNamePlan(ctx, desired, reqCopy, info)
		}
		loadingFallback := false
		loadReq := reqCopy
		stageErr := r.stagePlanPackages(ctx, agentClient, execClient, endpoint, desired, reqCopy, &info, placement)
		r.cacheExecutorInfo(inst, endpoint, info)
		if stageErr != nil {
			if stderrors.Is(stageErr, errInstanceLoading) && desiredAllowFallback(desired) && len(planPackageKeys(reqCopy.GetPlanFile())) > 0 {
				fallbackPlan, err := kernelplan.EagerFallbackPlan(reqCopy.GetPlanFile())
				if err != nil {
					return status.Errorf(codes.Internal, "deriving eager fallback plan: %v", err)
				}
				fallbackReq := proto.CloneOf(reqCopy)
				fallbackReq.PlanFile = fallbackPlan
				if desired.ByName {
					fallbackReq.Plan = desired.Request.GetPlan()
					r.applyByNamePlan(ctx, desired, fallbackReq, info)
				}
				r.mu.Lock()
				if inst.desired != nil && inst.desired.Generation == desired.Generation {
					inst.plan = proto.CloneOf(fallbackPlan)
					inst.optimalPlan = proto.CloneOf(reqCopy.PlanFile)
				}
				r.mu.Unlock()
				loadingFallback = true
				loadReq = fallbackReq
				klog.FromContext(ctx).Info("Loading eager fallback plan on executor while compiled packages build",
					"key", key, "generation", desired.Generation, "model", desired.Model,
					"fallback_plan_hash", fallbackPlan.GetPlanHash(), "target_plan_hash", reqCopy.GetPlanFile().GetPlanHash())
			} else if stderrors.Is(stageErr, errInstanceLoading) {
				r.setStatus(ctx, key, InstanceStatus{
					Phase:              InstancePhaseLoading,
					ObservedGeneration: desired.Generation,
					TargetPlanHash:     reqCopy.GetPlanFile().GetPlanHash(),
					CompilingPackages:  true,
					Upgrading:          upgrading,
					RuntimeImage:       currentRuntime,
					TargetRuntimeImage: upgradeTarget,
				})
				return errInstanceLoading
			} else if isRefusal(stageErr) {
				r.setStatus(ctx, key, InstanceStatus{Phase: InstancePhaseRefused, LastError: stageErr, ObservedGeneration: desired.Generation})
				return nil
			} else {
				return stageErr
			}
		}
		if !loadingFallback {
			klog.FromContext(ctx).Info("Loading model on executor", "key", key, "generation", desired.Generation, "model", desired.Model, "plan_hash", loadReq.GetPlanFile().GetPlanHash())
		}
		if _, loadErr := execClient.LoadModel(ctx, loadReq); loadErr != nil {
			if isRefusal(loadErr) {
				r.setStatus(ctx, key, InstanceStatus{Phase: InstancePhaseRefused, LastError: loadErr, ObservedGeneration: desired.Generation})
				return nil
			}
			return r.handleRPCErr(ctx, agentClient, inst, loadErr)
		}
		r.mu.Lock()
		inst.loadedGen, inst.verifiedGen = desired.Generation, 0
		inst.fallbackActive = loadingFallback
		inst.fallbackBuildFailed = false
		inst.fallbackBuildErr = nil
		if !inst.upgrading {
			inst.setUpgradeBlocked(false)
		}
		r.mu.Unlock()
		return errInstanceLoading
	}

	r.mu.RLock()
	fallbackActive := inst.fallbackActive
	upgrading := inst.upgrading
	fallbackBuildFailed := inst.fallbackBuildFailed
	fallbackBuildErr := inst.fallbackBuildErr
	runtimeUpgradeErr := error(nil)
	if upgradeTarget != "" && inst.runtimeUpgradeTarget == upgradeTarget {
		runtimeUpgradeErr = inst.runtimeUpgradeErr
	}
	var optimalPlan *planpb.PlanFile
	if inst.optimalPlan != nil {
		optimalPlan = proto.CloneOf(inst.optimalPlan)
	}
	r.mu.RUnlock()

	reportedPlanHash := loadResp.GetPlanHash()
	targetPlanHash := ""
	if fallbackActive && optimalPlan != nil {
		targetPlanHash = optimalPlan.GetPlanHash()
	}
	if verifiedGen != desired.Generation {
		if desired.Golden != nil {
			r.setStatus(ctx, key, InstanceStatus{
				Phase:              InstancePhaseChecking,
				ObservedGeneration: desired.Generation,
				PlanHash:           reportedPlanHash,
				ServingFallback:    fallbackActive,
				TargetPlanHash:     targetPlanHash,
				Upgrading:          upgrading,
				RuntimeImage:       currentRuntime,
				TargetRuntimeImage: upgradeTarget,
			})
			klog.FromContext(ctx).Info("Running golden check", "key", key, "generation", desired.Generation, "model", desired.Model)
			if err := r.server.verifyGolden(ctx, execClient, key, desired.Golden); err != nil {
				if isRefusal(err) {
					klog.FromContext(ctx).Error(err, "Golden check failed", "key", key, "generation", desired.Generation, "model", desired.Model)
					r.mu.Lock()
					inst.upgrading = false
					inst.setUpgradeBlocked(false)
					r.mu.Unlock()
					r.setStatus(ctx, key, InstanceStatus{
						Phase:              InstancePhaseRefused,
						LastError:          err,
						ObservedGeneration: desired.Generation,
						PlanHash:           reportedPlanHash,
					})
					return nil
				}
				return r.handleRPCErr(ctx, agentClient, inst, err)
			}
			klog.FromContext(ctx).Info("Golden check passed", "key", key, "generation", desired.Generation, "model", desired.Model)
		} else {
			klog.FromContext(ctx).Info("No golden file for model; skipping verification", "key", key, "generation", desired.Generation, "model", desired.Model)
		}
		r.mu.Lock()
		inst.verifiedGen = desired.Generation
		inst.upgrading = false
		inst.setUpgradeBlocked(false)
		r.mu.Unlock()
	}

	r.setStatus(ctx, key, InstanceStatus{
		Phase:               InstancePhasePassed,
		ObservedGeneration:  desired.Generation,
		PlanHash:            reportedPlanHash,
		ServingFallback:     fallbackActive,
		TargetPlanHash:      targetPlanHash,
		RuntimeImage:        currentRuntime,
		TargetRuntimeImage:  upgradeTarget,
		LastError:           fallbackBuildErr,
		RuntimeUpgradeError: runtimeUpgradeErr,
	})
	var runtimeErr error
	if upgradeTarget != "" {
		var stop bool
		stop, runtimeErr = r.tryUpgradeRuntime(ctx, key, inst, desired, currentRuntime, upgradeTarget, reportedPlanHash)
		if stop {
			return runtimeErr
		}
	}
	if fallbackActive && !fallbackBuildFailed && optimalPlan != nil {
		if err := r.tryUpgradeFallback(ctx, key, inst, desired, agentClient, execClient, endpoint, placement, optimalPlan, reportedPlanHash); err != nil {
			return err
		}
	}
	return runtimeErr
}

func (r *ModelReconciler) prepareLoadRequest(ctx context.Context, inst *instanceState, desired *InstanceDesired) (*pb.LoadModelRequest, error) {
	reqCopy := &pb.LoadModelRequest{}
	if desired.Request == nil {
		return reqCopy, nil
	}
	reqCopy = proto.CloneOf(desired.Request)
	if reqCopy.ManifestJson != "" {
		rewritten, err := r.resolveRewrittenManifest(ctx, inst, desired)
		if err != nil {
			return nil, err
		}
		reqCopy.ManifestJson = rewritten
	}
	return reqCopy, nil
}

func (r *ModelReconciler) describeAndCacheExecutor(ctx context.Context, inst *instanceState, execClient pb.ExecutorClient, endpoint string) (*executorInfo, error) {
	info, err := r.server.describeExecutor(ctx, execClient, endpoint)
	if err != nil {
		return nil, err
	}
	r.cacheExecutorInfo(inst, endpoint, info)
	return info, nil
}

func (r *ModelReconciler) cacheExecutorInfo(inst *instanceState, endpoint string, info *executorInfo) {
	if info == nil {
		return
	}
	r.mu.Lock()
	inst.cachedInfo = info
	inst.cachedInfoEndpoint = endpoint
	r.mu.Unlock()
}

func (r *ModelReconciler) applyByNamePlan(ctx context.Context, desired *InstanceDesired, req *pb.LoadModelRequest, info *executorInfo) {
	req.Plan = stripPlanReplacedSwitches(
		r.server.planLoad(ctx, desired.Model, []byte(req.ManifestJson),
			[]byte(req.BindingJson), req.PrefillGraph, req.DecodeGraph, req.Plan, info, req.PlanFile),
		req.PlanFile,
	)
}

func (r *ModelReconciler) recordFallbackBuildFailure(ctx context.Context, key string, inst *instanceState, desired *InstanceDesired, optimalPlan *planpb.PlanFile, reportedPlanHash string, err error, msg string) {
	klog.FromContext(ctx).Error(err, msg,
		"key", key, "generation", desired.Generation, "model", desired.Model, "target_plan_hash", optimalPlan.GetPlanHash())
	r.mu.Lock()
	inst.fallbackBuildFailed = true
	inst.fallbackBuildErr = err
	inst.upgrading = false
	inst.setUpgradeBlocked(false)
	runtimeImg := inst.status.RuntimeImage
	targetRuntimeImg := inst.status.TargetRuntimeImage
	runtimeUpgradeErr := inst.status.RuntimeUpgradeError
	r.mu.Unlock()
	r.setStatus(ctx, key, InstanceStatus{
		Phase:               InstancePhasePassed,
		ObservedGeneration:  desired.Generation,
		PlanHash:            reportedPlanHash,
		ServingFallback:     true,
		TargetPlanHash:      optimalPlan.GetPlanHash(),
		RuntimeImage:        runtimeImg,
		TargetRuntimeImage:  targetRuntimeImg,
		LastError:           err,
		RuntimeUpgradeError: runtimeUpgradeErr,
	})
}

// tryUpgradeFallback checks whether the background package build for optimalPlan
// has completed. Once all required packages are staged and the upgrade request is
// prepared, it claims the turn gate (waiting if a turn is in flight), publishes
// Upgrading status, and loads optimalPlan to hot-upgrade out of eager fallback.
func (r *ModelReconciler) tryUpgradeFallback(ctx context.Context, key string, inst *instanceState, desired *InstanceDesired, agentClient pb.AgentClient, execClient pb.ExecutorClient, endpoint string, placement Placement, optimalPlan *planpb.PlanFile, reportedPlanHash string) error {
	upgradeReq, err := r.prepareLoadRequest(ctx, inst, desired)
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if stderrors.Is(err, errInstanceLoading) {
			return errFallbackUpgrading
		}
		if status.Code(err) == codes.Unavailable {
			klog.FromContext(ctx).V(1).Info("Transient error preparing upgrade request while serving eager fallback", "key", key, "error", err)
			return err
		}
		r.recordFallbackBuildFailure(ctx, key, inst, desired, optimalPlan, reportedPlanHash, err, "Preparing compiled upgrade request failed while serving eager fallback")
		return nil
	}
	upgradeReq.PlanFile = proto.CloneOf(optimalPlan)

	r.mu.RLock()
	var info *executorInfo
	if inst.cachedInfoEndpoint == endpoint {
		info = inst.cachedInfo
	}
	r.mu.RUnlock()

	stageErr := r.stagePlanPackages(ctx, agentClient, execClient, endpoint, desired, upgradeReq, &info, placement)
	r.cacheExecutorInfo(inst, endpoint, info)
	if stageErr != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if stderrors.Is(stageErr, errInstanceLoading) {
			return errFallbackUpgrading
		}
		if status.Code(stageErr) == codes.Unavailable {
			klog.FromContext(ctx).V(1).Info("Transient error checking compiled packages while serving eager fallback",
				"key", key, "model", desired.Model, "error", stageErr)
			return stageErr
		}
		r.recordFallbackBuildFailure(ctx, key, inst, desired, optimalPlan, reportedPlanHash, stageErr, "Background package compilation failed while serving eager fallback")
		return nil
	}

	// Prepare by-name switches before claiming the upgrade gate so no RPC runs
	// while turns are blocked.
	if desired.ByName {
		if info == nil {
			info, err = r.describeAndCacheExecutor(ctx, inst, execClient, endpoint)
			if err != nil {
				if ctx.Err() != nil {
					return ctx.Err()
				}
				klog.FromContext(ctx).V(1).Info("Transient error probing executor before fallback upgrade", "key", key, "error", err)
				if status.Code(err) == codes.Unavailable {
					return err
				}
				return r.handleRPCErr(ctx, agentClient, inst, err)
			}
		}
		r.applyByNamePlan(ctx, desired, upgradeReq, info)
	}

	if !inst.tryClaimUpgradeGate() {
		return errFallbackUpgrading
	}

	// Publish Upgrading before calling LoadModel so concurrent NewSession calls
	// wait cleanly across the reload instead of observing LOAD_STATE_LOADING.
	r.mu.Lock()
	inst.upgrading = true
	r.mu.Unlock()
	r.setStatus(ctx, key, InstanceStatus{
		Phase:              InstancePhaseLoading,
		ObservedGeneration: desired.Generation,
		TargetPlanHash:     optimalPlan.GetPlanHash(),
		Upgrading:          true,
	})

	klog.FromContext(ctx).Info("Upgrading executor from eager fallback to compiled plan",
		"key", key, "generation", desired.Generation, "model", desired.Model,
		"from_plan_hash", reportedPlanHash, "to_plan_hash", optimalPlan.GetPlanHash())
	if _, loadErr := execClient.LoadModel(ctx, upgradeReq); loadErr != nil {
		if isRefusal(loadErr) {
			r.recordFallbackBuildFailure(ctx, key, inst, desired, optimalPlan, reportedPlanHash, loadErr, "Executor refused compiled plan upgrade; continuing on eager fallback")
			return nil
		}
		r.mu.Lock()
		inst.upgrading = false
		inst.setUpgradeBlocked(false)
		r.mu.Unlock()
		return r.handleRPCErr(ctx, agentClient, inst, loadErr)
	}

	r.mu.Lock()
	if inst.desired != nil && inst.desired.Generation == desired.Generation {
		inst.plan = proto.CloneOf(optimalPlan)
	}
	inst.fallbackActive = false
	inst.fallbackBuildFailed = false
	inst.fallbackBuildErr = nil
	inst.verifiedGen = 0
	r.mu.Unlock()

	r.server.resetInstanceLatencyMetrics(key)
	return errInstanceLoading
}

// tryUpgradeRuntime keeps an actively loaded instance serving on currentRuntime
// while ensuring a background compile Job builds targetRuntime's artifact in
// modelstore. Once the target artifact appears, it fetches the artifact, drains
// in-flight turns, and cuts the instance over cleanly. When stop is true, the
// caller must return err without running fallback upgrades on the old state.
func (r *ModelReconciler) tryUpgradeRuntime(ctx context.Context, key string, inst *instanceState, desired *InstanceDesired, currentRuntime, targetRuntime, reportedPlanHash string) (bool, error) {
	repo := weightstore.ArtifactRepository(desired.Model)
	targetTag := artifactTag(desired.Commit, targetRuntime)
	exists, err := r.server.weightStore.ManifestExists(ctx, repo, targetTag)
	if err != nil {
		if ctx.Err() != nil {
			return true, ctx.Err()
		}
		klog.FromContext(ctx).V(1).Info("Transient error checking target runtime artifact; continuing on previous runtime",
			"key", key, "model", desired.Model, "runtime", currentRuntime, "target_runtime", targetRuntime, "error", err)
		return false, errRuntimeUpgradeBackoff
	}
	if !exists {
		return r.ensureTargetRuntimeCompile(ctx, key, inst, desired, repo, targetTag, currentRuntime, targetRuntime, reportedPlanHash)
	}

	// Fetch the target artifact and metadata while the previous runtime stays live.
	hints, err := r.server.getPlan(ctx, desired.Model)
	if err != nil {
		if ctx.Err() != nil {
			return true, ctx.Err()
		}
		klog.FromContext(ctx).V(1).Info("Transient error reading plan before runtime cutover; continuing on previous runtime",
			"key", key, "model", desired.Model, "target_runtime", targetRuntime, "error", err)
		return false, errRuntimeUpgradeBackoff
	}
	targetReq, err := r.server.fetchArtifactFiles(ctx, repo, targetTag, hints)
	if err != nil {
		if ctx.Err() != nil {
			return true, ctx.Err()
		}
		klog.FromContext(ctx).V(1).Info("Transient error fetching target runtime artifact; continuing on previous runtime",
			"key", key, "model", desired.Model, "target_runtime", targetRuntime, "error", err)
		return false, errRuntimeUpgradeBackoff
	}
	gf, err := r.server.getGolden(ctx, desired.Model)
	if err != nil {
		if ctx.Err() != nil {
			return true, ctx.Err()
		}
		klog.FromContext(ctx).V(1).Info("Transient error reading golden file before runtime cutover; continuing on previous runtime",
			"key", key, "model", desired.Model, "target_runtime", targetRuntime, "error", err)
		return false, errRuntimeUpgradeBackoff
	}
	if r.server.runtimeImage() != targetRuntime {
		return false, errRuntimeUpgrading
	}
	return r.commitRuntimeCutover(ctx, key, inst, desired, repo, targetTag, currentRuntime, targetRuntime, targetReq, gf)
}

func (r *ModelReconciler) ensureTargetRuntimeCompile(ctx context.Context, key string, inst *instanceState, desired *InstanceDesired, repo, targetTag, currentRuntime, targetRuntime, reportedPlanHash string) (bool, error) {
	_, compileErr := r.server.ensureCompileJobForRuntime(ctx, desired.Model, desired.Revision, desired.Commit, repo, targetTag, targetRuntime)
	if compileErr != nil {
		if ctx.Err() != nil {
			return true, ctx.Err()
		}
		klog.FromContext(ctx).Error(compileErr, "Background compile for target runtime failed; continuing on previous runtime",
			"key", key, "model", desired.Model, "runtime", currentRuntime, "target_runtime", targetRuntime)
		r.mu.Lock()
		inst.runtimeUpgradeTarget = targetRuntime
		inst.runtimeUpgradeErr = compileErr
		servingFallback := inst.fallbackActive
		fallbackErr := inst.fallbackBuildErr
		targetPlanHash := ""
		if servingFallback && inst.optimalPlan != nil {
			targetPlanHash = inst.optimalPlan.GetPlanHash()
		}
		r.mu.Unlock()
		r.setStatus(ctx, key, InstanceStatus{
			Phase:               InstancePhasePassed,
			ObservedGeneration:  desired.Generation,
			PlanHash:            reportedPlanHash,
			ServingFallback:     servingFallback,
			TargetPlanHash:      targetPlanHash,
			RuntimeImage:        currentRuntime,
			TargetRuntimeImage:  targetRuntime,
			LastError:           fallbackErr,
			RuntimeUpgradeError: compileErr,
		})
		return false, nil
	}
	r.mu.Lock()
	if inst.runtimeUpgradeTarget == targetRuntime && inst.runtimeUpgradeErr != nil {
		inst.runtimeUpgradeErr = nil
	}
	r.mu.Unlock()
	return false, errRuntimeUpgrading
}

func (r *ModelReconciler) commitRuntimeCutover(ctx context.Context, key string, inst *instanceState, desired *InstanceDesired, repo, targetTag, currentRuntime, targetRuntime string, targetReq *pb.LoadModelRequest, gf *planpb.GoldenFile) (bool, error) {
	if !inst.tryClaimUpgradeGate() {
		return true, errRuntimeUpgrading
	}

	targetArtifact := repo + ":" + targetTag
	oldTag := artifactTag(desired.Commit, currentRuntime)

	r.mu.Lock()
	if inst.desired == nil || inst.desired.Generation != desired.Generation {
		inst.setUpgradeBlocked(false)
		r.mu.Unlock()
		return true, nil
	}
	nextDesired := InstanceDesired{
		Key:          key,
		Model:        desired.Model,
		Revision:     desired.Revision,
		Commit:       desired.Commit,
		Artifact:     targetArtifact,
		RuntimeImage: targetRuntime,
		Request:      targetReq,
		Golden:       gf,
		ByName:       desired.ByName,
		Generation:   desired.Generation + 1,
	}
	inst.desired = &nextDesired
	inst.plan = nil
	inst.optimalPlan = nil
	inst.fallbackActive = false
	inst.fallbackBuildFailed = false
	inst.fallbackBuildErr = nil
	inst.runtimeUpgradeTarget = ""
	inst.runtimeUpgradeErr = nil
	inst.loadedGen = 0
	inst.verifiedGen = 0
	inst.cachedInfo = nil
	inst.cachedInfoEndpoint = ""
	inst.cancelRewriteLocked()
	inst.upgrading = true
	inst.status = InstanceStatus{
		Phase:              InstancePhaseLoading,
		ObservedGeneration: nextDesired.Generation,
		Upgrading:          true,
		RuntimeImage:       targetRuntime,
	}
	inst.notifyLocked()
	r.mu.Unlock()

	r.server.mu.Lock()
	r.server.loadedTags[targetTag] = key
	if oldTag != targetTag && r.server.loadedTags[oldTag] == key {
		delete(r.server.loadedTags, oldTag)
	}
	r.server.keyModel[key] = modelRef{Model: desired.Model, Commit: desired.Commit, Artifact: targetArtifact}
	r.server.mu.Unlock()
	r.server.resetInstanceLatencyMetrics(key)

	klog.FromContext(ctx).Info("Cutting over model instance to target runtime image",
		"key", key, "model", desired.Model, "generation", nextDesired.Generation,
		"from_runtime", currentRuntime, "to_runtime", targetRuntime, "artifact", targetArtifact)
	r.limiter.Forget(key)
	r.queue.Add(key)
	return true, nil
}

func (r *ModelReconciler) stagePlanPackages(ctx context.Context, agentClient pb.AgentClient, execClient pb.ExecutorClient, endpoint string, desired *InstanceDesired, req *pb.LoadModelRequest, info **executorInfo, placement Placement) error {
	defaultModel := desired.Model
	if defaultModel == "" {
		defaultModel = modelFromManifest(req.GetManifestJson())
	}
	var anyLoading bool
	for _, prog := range req.GetPlanFile().GetPrograms() {
		keys := programPackageKeys(prog)
		if len(keys) == 0 {
			continue
		}
		if agentClient == nil {
			return status.Error(codes.FailedPrecondition, "plan names compiled packages but executor has no agent to stage them")
		}
		model := strings.TrimSpace(prog.GetModel())
		if prog.GetArtifact() == "" && defaultModel != "" {
			model = defaultModel
		}
		if model == "" {
			model = defaultModel
		}
		_, err := agentClient.StagePackages(ctx, &pb.StagePackagesRequest{
			Model: model,
			Keys:  keys,
		})
		if err == nil {
			continue
		}
		if status.Code(err) != codes.FailedPrecondition || !r.server.canBuildPackages() {
			return err
		}

		missingKeys, checkErr := r.server.missingPackagesInStore(ctx, model, keys)
		if checkErr != nil {
			return checkErr
		}
		if len(missingKeys) == 0 {
			if _, retryErr := agentClient.StagePackages(ctx, &pb.StagePackagesRequest{
				Model: model,
				Keys:  keys,
			}); retryErr != nil {
				return retryErr
			}
			continue
		}
		buildErr := r.buildMissingProgramPackages(ctx, agentClient, execClient, endpoint, desired, req, prog, model, keys, missingKeys, info, placement)
		if stderrors.Is(buildErr, errInstanceLoading) {
			anyLoading = true
			continue
		}
		if buildErr != nil {
			return buildErr
		}
		if _, retryErr := agentClient.StagePackages(ctx, &pb.StagePackagesRequest{
			Model: model,
			Keys:  keys,
		}); retryErr != nil {
			return retryErr
		}
	}
	if anyLoading {
		return errInstanceLoading
	}
	return nil
}

func (r *ModelReconciler) buildMissingProgramPackages(ctx context.Context, agentClient pb.AgentClient, execClient pb.ExecutorClient, endpoint string, desired *InstanceDesired, req *pb.LoadModelRequest, prog *planpb.Program, model string, keys, missingKeys []string, info **executorInfo, placement Placement) error {
	if recErr := r.server.checkRecordedCompileFailures(ctx, model, missingKeys, ""); recErr != nil {
		return recErr
	}
	artifactRef, err := r.server.resolveProgramArtifactRef(ctx, desired, prog, model)
	if err != nil {
		return err
	}
	if *info == nil && execClient != nil && endpoint != "" {
		probed, probeErr := r.server.describeExecutor(ctx, execClient, endpoint)
		if probeErr != nil {
			return probeErr
		}
		*info = probed
	}
	var machineKind string
	if *info != nil {
		mk, mkErr := executorMachineKind(*info)
		if mkErr != nil {
			return mkErr
		}
		machineKind = mk
	}
	softwareVersion := strings.TrimSpace(req.GetPlanFile().GetTreeCommit())
	if softwareVersion == "" {
		sv, svErr := executorSoftwareVersion(ctx, agentClient, *info)
		if svErr != nil {
			return svErr
		}
		softwareVersion = sv
	}
	device, err := compileDevice(machineKind, placement)
	if err != nil {
		return status.Errorf(codes.FailedPrecondition, "resolving compile device for %s: %v", model, err)
	}
	compileReq := &pb.CompileRequest{
		Artifact:        artifactRef,
		Plan:            req.GetPlanFile(),
		MachineKind:     machineKind,
		SoftwareVersion: softwareVersion,
		Device:          device,
		Packages:        packagesForKeys(prog, missingKeys),
		Model:           model,
		Program:         prog.GetName(),
	}
	if r.server.hasLocalAgent() {
		return r.ensureLocalPackageBuild(ctx, desired.Key, agentClient, compileReq, keys)
	}
	return r.server.ensurePackageCompileJob(ctx, compileReq, keys, placement, r.server.instanceRuntimeImage(desired))
}

func programPackageKeys(prog *planpb.Program) []string {
	if prog == nil {
		return nil
	}
	var keys []string
	seen := make(map[string]bool)
	for _, seg := range prog.GetSegments() {
		k := seg.GetPackageKey()
		if k != "" && !seen[k] {
			seen[k] = true
			keys = append(keys, k)
		}
	}
	return keys
}

func planPackageKeys(pf *planpb.PlanFile) []string {
	if pf == nil {
		return nil
	}
	var keys []string
	seen := make(map[string]bool)
	for _, prog := range pf.GetPrograms() {
		for _, k := range programPackageKeys(prog) {
			if !seen[k] {
				seen[k] = true
				keys = append(keys, k)
			}
		}
	}
	return keys
}

// emitPlanForExecutorInfo derives a PlanFile for req targeting the probed
// executor described by info. It reads the software version from agentClient,
// or falls back to info.Probe when no agent is attached. When store is non-nil
// and the executor reports a software version, PlanArtifact consults recorded
// body compile outcomes in store.
func emitPlanForExecutorInfo(ctx context.Context, info *executorInfo, agentClient pb.AgentClient, store kernelplan.PackageStore, req *pb.LoadModelRequest) (*planpb.PlanFile, error) {
	machineKind, err := executorMachineKind(info)
	if err != nil {
		return nil, status.Errorf(codes.FailedPrecondition, "plan emit: %v", err)
	}
	softwareVersion, err := executorSoftwareVersion(ctx, agentClient, info)
	if err != nil {
		return nil, err
	}
	var planStore kernelplan.PackageStore
	if store != nil && softwareVersion != "" {
		planStore = store
	}
	sharding, err := planner.PlanTPUShardingFromJSON([]byte(req.ManifestJson), []byte(req.BindingJson), executorCatalogMachine(info))
	if err != nil {
		return nil, status.Errorf(codes.InvalidArgument, "plan emit: %v", err)
	}
	planFile, err := kernelplan.PlanArtifact(ctx, kernelplan.EmitOptions{
		ManifestBytes:  []byte(req.ManifestJson),
		BindingBytes:   []byte(req.BindingJson),
		DecodeGraph:    req.DecodeGraph,
		VerifyGraph:    req.VerifyGraph,
		TreeCommit:     softwareVersion,
		MachineKind:    machineKind,
		Goal:           req.Goal,
		Store:          planStore,
		Sharding:       sharding,
		GPUMemoryBytes: executorGPUMemoryBytes(info),
		RAMBytes:       executorRAMBytes(info),
	})
	if err != nil {
		if stderrors.Is(err, kernelplan.ErrSoftwareVersionRequired) {
			return nil, status.Error(codes.FailedPrecondition, "plan emit: the router does not yet know the executor's software version and so cannot name packages")
		}
		if stderrors.Is(err, kernelplan.ErrOutcomeStore) {
			return nil, status.Errorf(codes.Unavailable, "plan emit: %v", err)
		}
		return nil, status.Errorf(codes.InvalidArgument, "plan emit: %v", err)
	}
	return planFile, nil
}

// executorSoftwareVersion reads the software version the agent reports in its
// machine probe, falling back to the executor's hardware probe when no agent
// is attached. When neither reports a version, it returns an empty string so
// plans without packaged segments still succeed.
func executorSoftwareVersion(ctx context.Context, agentClient pb.AgentClient, info *executorInfo) (string, error) {
	if agentClient != nil {
		probe, err := agentClient.DescribeMachine(ctx, &pb.DescribeMachineRequest{})
		if err != nil {
			return "", err
		}
		return strings.TrimSpace(probe.GetSoftwareVersion()), nil
	}
	if info != nil && info.Probe != nil {
		return strings.TrimSpace(info.Probe.GetSoftwareVersion()), nil
	}
	return "", nil
}

func executorCatalogMachine(info *executorInfo) *machines.Machine {
	if info == nil {
		return nil
	}
	if info.Machine != nil {
		return info.Machine
	}
	return machines.Match(info.Probe)
}

// executorMachineKind derives the target hardware identifier for planning from
// an executor's matched catalog machine or hardware probe. It calls the same
// kernelplan.MachineKind function as `vxpu plan emit` whenever a catalog
// machine is known, and returns an error when the machine is not known.
func executorMachineKind(info *executorInfo) (string, error) {
	if info == nil {
		return "", stderrors.New("executor machine is not known: executor did not describe its hardware")
	}
	if info.Machine != nil {
		return kernelplan.MachineKind(info.Machine)
	}
	if info.Probe != nil {
		if strings.TrimSpace(info.Probe.Gpu) == "" && strings.TrimSpace(info.Probe.Cpu) == "" {
			return "", stderrors.New("executor machine is not known: hardware probe reported neither GPU nor CPU")
		}
		return kernelplan.MachineKindFromProbe(info.Probe)
	}
	return "", stderrors.New("executor machine is not known: executor reported neither catalog machine nor hardware probe")
}

// executorGPUMemoryBytes returns the per-device accelerator memory in bytes
// from the executor's matched catalog machine, falling back to its hardware
// probe when the machine is outside the catalog.
func executorGPUMemoryBytes(info *executorInfo) int64 {
	if info == nil {
		return 0
	}
	if info.Machine != nil && info.Machine.GPU != nil && info.Machine.GPU.MemoryBytes > 0 {
		return info.Machine.GPU.MemoryBytes
	}
	if info.Probe != nil && info.Probe.GpuMemoryBytes > 0 {
		return info.Probe.GpuMemoryBytes
	}
	return 0
}

// executorRAMBytes returns the host RAM in bytes from the executor's matched
// catalog machine, falling back to its hardware probe.
func executorRAMBytes(info *executorInfo) int64 {
	if info == nil {
		return 0
	}
	if info.Machine != nil && info.Machine.RAMBytes > 0 {
		return info.Machine.RAMBytes
	}
	if info.Probe != nil && info.Probe.RamBytes > 0 {
		return info.Probe.RamBytes
	}
	return 0
}

// resolveRewrittenManifest caches weights asynchronously so a multi-GB download
// never holds the reconcile worker. When a rewrite starts, it returns
// errInstanceLoading and enqueues the key as soon as the download completes.
func (r *ModelReconciler) resolveRewrittenManifest(ctx context.Context, inst *instanceState, desired *InstanceDesired) (string, error) {
	raw := desired.Request.ManifestJson
	if !r.manifestNeedsAsyncRewrite(raw) {
		return r.server.rewriteManifest(ctx, raw, false)
	}
	r.mu.Lock()
	if rw := inst.rewrite; rw != nil && rw.generation == desired.Generation {
		if !rw.done {
			r.mu.Unlock()
			return "", errInstanceLoading
		}
		manifest, err := rw.manifest, rw.err
		if err != nil {
			inst.rewrite = nil
		}
		r.mu.Unlock()
		return manifest, err
	}
	if r.stopped || ctx.Err() != nil {
		r.mu.Unlock()
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		return "", context.Canceled
	}
	inst.cancelRewriteLocked()
	rwCtx, cancel := context.WithCancel(ctx)
	rw := &manifestRewrite{generation: desired.Generation, cancel: cancel}
	inst.rewrite = rw
	r.wg.Add(1)
	r.mu.Unlock()

	klog.FromContext(ctx).Info("Starting background manifest weight rewrite", "key", desired.Key, "generation", desired.Generation, "model", desired.Model)
	go func(key, manifestJSON string) {
		defer r.wg.Done()
		defer cancel()
		rewritten, err := r.server.rewriteManifest(rwCtx, manifestJSON, false)
		r.mu.Lock()
		if inst.rewrite == rw {
			rw.done, rw.manifest, rw.err = true, rewritten, err
		}
		r.mu.Unlock()
		r.queue.Add(key)
	}(desired.Key, raw)
	return "", errInstanceLoading
}

func (r *ModelReconciler) manifestNeedsAsyncRewrite(manifestJSON string) bool {
	if r.server.weightStore == nil && r.server.blobServer == nil {
		return false
	}
	if r.server.weightStore == nil && r.server.hasLocalAgent() && manifestAllFileSources(manifestJSON) {
		return false
	}
	var m struct {
		Files map[string]json.RawMessage `json:"files"`
	}
	return json.Unmarshal([]byte(manifestJSON), &m) == nil && len(m.Files) > 0
}

func (r *ModelReconciler) teardownInstance(ctx context.Context, key string, inst *instanceState) error {
	if r.server.hasLocalAgent() {
		r.mu.Lock()
		inst.endpoint, inst.endpoints, inst.agentHost, inst.placement, inst.loadedGen, inst.verifiedGen = "", nil, "", Placement{}, 0, 0
		r.mu.Unlock()
		return nil
	}
	r.removeExecutorForInstance(ctx, inst)
	if r.server.clientset == nil {
		return nil
	}
	return r.server.deleteExecutorResources(ctx, key)
}

func (r *ModelReconciler) handleRPCErr(ctx context.Context, agentClient pb.AgentClient, inst *instanceState, origErr error) error {
	agentErr := r.checkRuntimeDied(ctx, agentClient, inst)
	if agentErr == nil {
		return origErr
	}
	var dead *runtimeDeadError
	if stderrors.As(agentErr, &dead) {
		return dead.err
	}
	return stderrors.Join(origErr, agentErr)
}

func (r *ModelReconciler) resolveEndpoint(ctx context.Context, inst *instanceState, desired *InstanceDesired) (string, pb.AgentClient, Placement, error) {
	manifest := ""
	if desired.Request != nil {
		manifest = desired.Request.ManifestJson
	}
	bytes, err := weightBytes(manifest)
	if err != nil && manifest != "" {
		invErr := status.Errorf(codes.InvalidArgument, "invalid manifest: %v", err)
		r.setStatus(ctx, desired.Key, InstanceStatus{Phase: InstancePhaseRefused, LastError: invErr, ObservedGeneration: desired.Generation})
		return "", nil, Placement{}, invErr
	}
	placement := PlanPlacement(r.server.accelerator, bytes)
	runtimeImg := r.server.instanceRuntimeImage(desired)
	podIPs, err := r.server.getOrStartPodsWithRuntime(ctx, desired.Key, &placement, runtimeImg)
	if err != nil {
		return "", nil, Placement{}, err
	}
	if len(podIPs) == 0 || podIPs[0] == "" {
		return "", nil, Placement{}, stderrors.New("pod has no IP assigned yet")
	}

	for i, ip := range podIPs {
		if ip == "" {
			return "", nil, Placement{}, fmt.Errorf("worker %d pod has no IP assigned yet", i)
		}
	}

	runningEndpoints, allRunning, err := r.checkSliceRuntime(ctx, inst, podIPs)
	if err != nil {
		return "", nil, Placement{}, err
	}
	if allRunning {
		r.setInstanceEndpoints(ctx, inst, podIPs[0], runningEndpoints, placement)
		aConn, err := r.server.agentConn(podIPs[0])
		if err != nil {
			return "", nil, Placement{}, err
		}
		return runningEndpoints[0], pb.NewAgentClient(aConn), placement, nil
	}

	r.mu.RLock()
	upgrading := inst.upgrading
	r.mu.RUnlock()
	r.setStatus(ctx, desired.Key, InstanceStatus{
		Phase:              InstancePhaseLoading,
		ObservedGeneration: desired.Generation,
		Upgrading:          upgrading,
		RuntimeImage:       runtimeImg,
	})
	endpoints, err := r.server.startRuntimeSlice(ctx, podIPs)
	if err != nil {
		return "", nil, Placement{}, err
	}
	r.setInstanceEndpoints(ctx, inst, podIPs[0], endpoints, placement)
	r.server.mu.Lock()
	delete(r.server.executors, endpoints[0])
	r.server.mu.Unlock()
	aConn, err := r.server.agentConn(podIPs[0])
	if err != nil {
		return "", nil, Placement{}, err
	}
	return endpoints[0], pb.NewAgentClient(aConn), placement, nil
}

func (r *ModelReconciler) checkSliceRuntime(ctx context.Context, inst *instanceState, podIPs []string) ([]string, bool, error) {
	st, err := r.server.inspectSliceProcess(ctx, podIPs, executorProcessName)
	if err != nil {
		return nil, false, err
	}
	if st.exited != nil {
		runErr := formatExitError(st.exited)
		stopErrs := r.server.stopSliceProcess(ctx, podIPs, executorProcessName)
		r.removeExecutorForInstance(ctx, inst)
		if len(stopErrs) > 0 {
			return nil, false, stderrors.Join(append([]error{runErr}, stopErrs...)...)
		}
		return nil, false, runErr
	}
	if st.allRunning {
		return st.endpoints, true, nil
	}
	if st.anyRunning {
		stopErrs := r.server.stopSliceProcess(ctx, podIPs, executorProcessName)
		r.removeExecutorForInstance(ctx, inst)
		if len(stopErrs) > 0 {
			return nil, false, stderrors.Join(stopErrs...)
		}
	}
	return nil, false, nil
}

func (r *ModelReconciler) setInstanceEndpoints(ctx context.Context, inst *instanceState, agentHost string, endpoints []string, placement Placement) {
	primary := endpoints[0]
	nextSet := make(map[string]bool, len(endpoints))
	for _, ep := range endpoints {
		nextSet[ep] = true
	}

	r.mu.Lock()
	prevPrimary := inst.endpoint
	prevEndpoints := inst.endpoints
	if prevPrimary != "" && len(prevEndpoints) == 0 {
		prevEndpoints = []string{prevPrimary}
	}
	changed := (prevPrimary != "" && prevPrimary != primary) ||
		(len(prevEndpoints) > 0 && !slices.Equal(prevEndpoints, endpoints))
	inst.endpoint = primary
	inst.endpoints = append([]string(nil), endpoints...)
	inst.agentHost = agentHost
	inst.placement = placement
	if changed {
		inst.loadedGen = 0
	}
	r.mu.Unlock()

	for _, prev := range prevEndpoints {
		if prev != "" && !nextSet[prev] {
			r.server.RemoveExecutor(ctx, prev)
		}
	}
}

func (r *ModelReconciler) removeExecutorForInstance(ctx context.Context, inst *instanceState) {
	r.mu.Lock()
	eps := inst.endpoints
	if inst.endpoint != "" && !slices.Contains(eps, inst.endpoint) {
		eps = append(eps, inst.endpoint)
	}
	inst.endpoint, inst.endpoints, inst.agentHost, inst.placement, inst.loadedGen, inst.verifiedGen = "", nil, "", Placement{}, 0, 0
	r.mu.Unlock()
	for _, ep := range eps {
		if ep != "" {
			r.server.RemoveExecutor(ctx, ep)
		}
	}
}

func (r *ModelReconciler) checkRuntimeDied(ctx context.Context, agentClient pb.AgentClient, inst *instanceState) error {
	if agentClient == nil {
		return nil
	}
	pResp, err := agentClient.GetProcess(ctx, &pb.GetProcessRequest{Id: executorProcessName})
	if err != nil {
		return fmt.Errorf("querying agent process table: %w", err)
	}
	if st := pResp.GetStatus(); st != nil && st.State != "" && st.State != "running" {
		runErr := formatExitError(st)
		_, stopErr := agentClient.StopProcess(ctx, &pb.StopProcessRequest{Id: executorProcessName})
		r.removeExecutorForInstance(ctx, inst)
		if stopErr != nil {
			return &runtimeDeadError{err: stderrors.Join(runErr, fmt.Errorf("stopping runtime on agent: %w", stopErr))}
		}
		return &runtimeDeadError{err: runErr}
	}
	return nil
}

func formatExitError(st *pb.ProcessStatus) error {
	if out := strings.TrimSpace(st.Output); out != "" {
		return fmt.Errorf("runtime %s: %s", st.State, out)
	}
	return fmt.Errorf("runtime %s", st.State)
}
