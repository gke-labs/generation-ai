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
	"context"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// WorkerMultiplexPolicy configures how vxpu-router packs TensorWorker sessions
// onto shared worker pods and when it scales out to additional worker pools.
type WorkerMultiplexPolicy struct {
	// MaxSessionsPerPod caps active and in-flight sessions per worker pod before spilling.
	MaxSessionsPerPod int
	// MaxPods caps the number of Kubernetes TensorWorker pools the router may create.
	MaxPods int
	// MemoryOvercommitRatio bounds total virtual tensor bytes as a multiple of reference memory.
	MemoryOvercommitRatio float64
}

// Validate reports an error if any multiplexing limit is negative, NaN, or infinite.
func (p WorkerMultiplexPolicy) Validate() error {
	if p.MaxSessionsPerPod < 0 {
		return fmt.Errorf("worker max sessions per pod must be non-negative, got %d", p.MaxSessionsPerPod)
	}
	if p.MaxPods < 0 {
		return fmt.Errorf("worker max pods must be non-negative, got %d", p.MaxPods)
	}
	if p.MemoryOvercommitRatio < 0 || math.IsNaN(p.MemoryOvercommitRatio) || math.IsInf(p.MemoryOvercommitRatio, 0) {
		return fmt.Errorf("worker memory overcommit ratio must be a non-negative finite number, got %v", p.MemoryOvercommitRatio)
	}
	return nil
}

func (p WorkerMultiplexPolicy) hasLimits() bool {
	return p.MaxSessionsPerPod > 0 || p.MemoryOvercommitRatio > 0
}

// UseWorkerMultiplexPolicy configures TensorWorker multiplexing and overcommit limits.
func (s *Server) UseWorkerMultiplexPolicy(policy WorkerMultiplexPolicy) error {
	if err := policy.Validate(); err != nil {
		return err
	}
	s.mu.Lock()
	s.workerMultiplexPolicy = policy
	s.mu.Unlock()
	return nil
}

type workerResStage int

const (
	workerResPreCreate workerResStage = iota
	workerResPendingPersist
	workerResCommitted
)

type workerPodReservation struct {
	// modelID is the getOrStartPods modelID ("worker" or "worker-p<N>"), or empty for local agent.
	modelID string
	// slotIndex is the numeric worker pool slot (0 for "worker", N for "worker-p<N>").
	slotIndex int
	// preCreate counts CreateSession calls not yet accepted by the backend worker.
	preCreate int
	// pendingPersist holds workerAcceptGen values for sessions accepted by the worker awaiting persistence.
	pendingPersist []uint64
}

type workerPlacement struct {
	// modelID is the getOrStartPods modelID in Kubernetes mode.
	modelID string
	// podName is the primary Kubernetes Pod name, or empty in local-agent mode.
	podName string
	// agentHosts holds ordered Running pod IPs (0..N-1), or nil when getOrStartPods must start the pool.
	agentHosts []string
	// reserveKey identifies the reservation bucket inside Server.workerReservations.
	reserveKey string
}

// workerPoolModelID returns "worker" for slot 0 and "worker-p<N>" for extra pools
// so names never collide with multi-host TPU slice peer pods ("worker-0..N-1").
func workerPoolModelID(slot int) string {
	if slot <= 0 {
		return workerPodID
	}
	return fmt.Sprintf("%s-p%d", workerPodID, slot)
}

func workerPrimaryPodName(modelID string, placement Placement) string {
	if placement.IsMultiHostTPU() {
		return executorWorkerPodName(modelID, 0)
	}
	return executorPodName(modelID)
}

func parseWorkerPoolModelID(modelID string) (int, bool) {
	if modelID == workerPodID {
		return 0, true
	}
	suffix, ok := strings.CutPrefix(modelID, workerPodID+"-p")
	n, err := strconv.Atoi(suffix)
	if !ok || suffix == "" || err != nil || n <= 0 || strconv.Itoa(n) != suffix {
		return 0, false
	}
	return n, true
}

func workerPodPoolIdentity(pod *corev1.Pod) (string, int, bool) {
	mid := pod.Labels["model-id"]
	if mid == "" {
		mid, _ = strings.CutPrefix(pod.Name, "vxpu-executor-")
	}
	slot, ok := parseWorkerPoolModelID(mid)
	return mid, slot, ok
}

// parseRequestedDevice validates a TensorWorker device string and returns its
// normalized family ("", "cpu", "cuda", "mps", or "xla").
func parseRequestedDevice(raw string) (string, error) {
	spec := strings.ToLower(strings.TrimSpace(raw))
	if spec == "" {
		return "", nil
	}
	kind, idxStr, hasColon := strings.Cut(spec, ":")
	if hasColon {
		if n, err := strconv.Atoi(idxStr); err != nil || n < 0 || strconv.Itoa(n) != idxStr {
			return "", status.Errorf(codes.InvalidArgument, "invalid device %q: index must be a non-negative integer", raw)
		}
	}
	switch kind {
	case "cpu", "cuda", "mps":
		return kind, nil
	case "xla", "tpu":
		return "xla", nil
	default:
		return "", status.Errorf(codes.InvalidArgument, "unsupported device %q; expected cpu, cuda, mps, xla, or tpu", raw)
	}
}

func workerDeviceCompatible(reqFamily, workerDevice string) bool {
	if reqFamily == "" || reqFamily == "cpu" {
		return true
	}
	devFamily, err := parseRequestedDevice(workerDevice)
	return err == nil && (devFamily == "" || reqFamily == devFamily)
}

// workerReferenceMemoryBytes prefers explicit worker device budget, then known
// accelerator memory, and falls back to pod MemoryLimit only on Kubernetes CPU pods.
func workerReferenceMemoryBytes(placement Placement, isUnmanaged bool, probe workerProbeResult) int64 {
	if probe.deviceBudgetBytes > 0 {
		return probe.deviceBudgetBytes
	}
	if placement.IsAccelerator() {
		return acceleratorMemoryBytes(placement.Accelerator)
	}
	if isUnmanaged {
		return 0
	}
	if devFamily, err := parseRequestedDevice(probe.device); err == nil && (devFamily == "cuda" || devFamily == "xla" || devFamily == "mps") {
		return 0
	}
	return max(placement.MemoryLimit.Value(), 0)
}

type workerProbeResult struct {
	// probed reports whether GetWorkerStatus succeeded.
	probed bool
	// err holds any non-recoverable probe error such as a timed-out running worker.
	err error
	// device is the worker's reported default PyTorch device.
	device string
	// activeSessions is the live session count reported by GetWorkerStatus.
	activeSessions int
	// committedBytes is total occupied tensor bytes across device, host, disk, and blob tiers.
	committedBytes int64
	// deviceBudgetBytes is MEMORY_TIER_DEVICE.budget_bytes when reported and positive.
	deviceBudgetBytes int64
}

func (s *Server) probeWorkerStatus(ctx context.Context, endpoint string) (workerProbeResult, error) {
	conn, err := s.workerConn(endpoint)
	if err != nil {
		return workerProbeResult{}, err
	}
	callCtx, cancel := context.WithTimeout(ctx, s.workerStatusRPCTimeout())
	defer cancel()
	resp, err := pb.NewTensorWorkerClient(conn).GetWorkerStatus(callCtx, &pb.GetWorkerStatusRequest{})
	if err != nil {
		return workerProbeResult{}, err
	}
	var committed, budget int64
	for _, tier := range resp.GetTiers() {
		if tier.GetTier() == pb.MemoryTier_MEMORY_TIER_DROPPED {
			continue
		}
		committed += max(tier.GetUsedBytes(), 0)
		if tier.GetTier() == pb.MemoryTier_MEMORY_TIER_DEVICE && tier.BudgetBytes != nil && tier.GetBudgetBytes() > 0 {
			budget = tier.GetBudgetBytes()
		}
	}
	return workerProbeResult{
		probed: true, device: resp.GetDevice(), activeSessions: int(resp.GetActiveSessions()),
		committedBytes: committed, deviceBudgetBytes: budget,
	}, nil
}

func (s *Server) probeWorkerEndpoint(ctx context.Context, agentHost, endpoint string) workerProbeResult {
	res, err := s.probeWorkerStatus(ctx, endpoint)
	if err != nil {
		return s.recoverOrFailWorkerProbe(ctx, agentHost, endpoint, err)
	}
	return res
}

// recoverOrFailWorkerProbe asks the supervising agent whether a failed worker
// endpoint's subprocess exited or moved; if so it drops the dead endpoint so
// startWorker can respawn it, otherwise it keeps the error so placement spills.
func (s *Server) recoverOrFailWorkerProbe(ctx context.Context, agentHost, endpoint string, probeErr error) workerProbeResult {
	if ctx.Err() != nil || agentHost == "" {
		return workerProbeResult{err: probeErr}
	}
	conn, err := s.agentConn(agentHost)
	if err != nil {
		return workerProbeResult{err: probeErr}
	}
	checkCtx, cancel := context.WithTimeout(ctx, s.workerStatusRPCTimeout())
	defer cancel()
	resp, err := pb.NewAgentClient(conn).GetProcess(checkCtx, &pb.GetProcessRequest{Id: executorProcessName})
	if err != nil {
		if status.Code(err) == codes.NotFound {
			s.dropWorkerEndpoint(ctx, agentHost, endpoint)
			return workerProbeResult{}
		}
		return workerProbeResult{err: probeErr}
	}
	st := resp.GetStatus()
	if st != nil && ((st.GetState() != "" && st.GetState() != "running") || (st.GetEndpoint() != "" && st.GetEndpoint() != endpoint)) {
		s.dropWorkerEndpoint(ctx, agentHost, endpoint)
		return workerProbeResult{}
	}
	return workerProbeResult{err: probeErr}
}

type workerPodCandidate struct {
	// podName is the primary Kubernetes Pod name for this worker pool.
	podName string
	// modelID is the getOrStartPods modelID for this worker pool.
	modelID string
	// slotIndex is the numeric worker pool slot.
	slotIndex int
	// agentHosts holds ordered Running pod IPs (0..N-1) when ready.
	agentHosts []string
	// endpoint is the known TensorWorker gRPC endpoint on the primary pod.
	endpoint string
	// ready reports whether all pods in the pool are Running with PodIPs.
	ready bool
	// compatible reports whether all pods in the pool match placement and are healthy.
	compatible bool
	// probe holds the live GetWorkerStatus result when endpoint was known.
	probe workerProbeResult
	// occupied is the computed session count used for bin-packing comparison.
	occupied int
}

func (s *Server) discoverWorkerPodCandidates(ctx context.Context, placement Placement) ([]workerPodCandidate, error) {
	if s.clientset == nil {
		return nil, fmt.Errorf("no Kubernetes clientset or local agent configured on router")
	}
	podList, err := s.clientset.CoreV1().Pods(s.namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, fmt.Errorf("listing worker pods: %w", err)
	}
	s.mu.RLock()
	known := maps.Clone(s.workerEndpoints)
	s.mu.RUnlock()

	type poolGroup struct {
		modelID string
		pods    []*corev1.Pod
	}
	groups := make(map[int]*poolGroup)
	for i := range podList.Items {
		pod := &podList.Items[i]
		if modelID, slot, ok := workerPodPoolIdentity(pod); ok {
			if groups[slot] == nil {
				groups[slot] = &poolGroup{modelID: modelID}
			}
			groups[slot].pods = append(groups[slot].pods, pod)
		}
	}

	runtimeImg, storeURL, agentMTLS := s.runtimeImage(), s.weightStoreURL(), s.agentCreds != nil
	candidates := make([]workerPodCandidate, 0, len(groups))
	for slot, g := range groups {
		candidates = append(candidates, s.buildWorkerPoolCandidate(g.modelID, slot, g.pods, placement, runtimeImg, storeURL, agentMTLS, known))
	}
	slices.SortFunc(candidates, func(a, b workerPodCandidate) int { return cmp.Compare(a.slotIndex, b.slotIndex) })

	var wg sync.WaitGroup
	for i := range candidates {
		if !candidates[i].ready || !candidates[i].compatible || candidates[i].endpoint == "" {
			continue
		}
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			candidates[idx].probe = s.probeWorkerEndpoint(ctx, candidates[idx].agentHosts[0], candidates[idx].endpoint)
		}(i)
	}
	wg.Wait()
	return candidates, nil
}

func (s *Server) buildWorkerPoolCandidate(modelID string, slot int, pods []*corev1.Pod, placement Placement, runtimeImg, storeURL string, agentMTLS bool, known map[string]workerEndpoint) workerPodCandidate {
	primaryName := workerPrimaryPodName(modelID, placement)
	byName := make(map[string]*corev1.Pod, len(pods))
	for _, p := range pods {
		byName[p.Name] = p
	}
	wantCount := placement.WorkerCount()
	ips := make([]string, wantCount)
	compatible, ready := true, true
	for i := range wantCount {
		wantName := primaryName
		if wantCount > 1 {
			wantName = executorWorkerPodName(modelID, i)
		}
		p := byName[wantName]
		if p == nil || podNeedsRecreation(p) || !s.executorPodMatches(p, placement, runtimeImg, storeURL, agentMTLS) || (wantCount == 1 && p.Labels[labelTPUWorkerID] != "") {
			compatible, ready = false, false
			break
		}
		if p.Status.Phase != corev1.PodRunning || p.Status.PodIP == "" {
			ready = false
		} else {
			ips[i] = p.Status.PodIP
		}
	}
	cand := workerPodCandidate{podName: primaryName, modelID: modelID, slotIndex: slot, compatible: compatible, ready: ready}
	if ready {
		cand.agentHosts = ips
		cand.endpoint = known[ips[0]].endpoint
	}
	return cand
}

type workerSessionCounts struct {
	// tracked is the count of non-expired router sessions on a worker target.
	tracked int
	// afterProbe is the count of non-expired sessions accepted after probeGen.
	afterProbe int
}

// snapshotLiveWorkerSessionCounts excludes idle-expired sessions and evicts
// them from workerSessions when CRD reconciliation is inactive.
func (s *Server) snapshotLiveWorkerSessionCounts(localAgent string, probeGen uint64) map[string]workerSessionCounts {
	now := s.workerSessionNowTime()
	evictExpired := s.getWorkerSessionStore() == nil
	counts := make(map[string]workerSessionCounts)
	var expired []string
	for sid, sess := range s.workerSessions.Snapshot() {
		if sess == nil {
			continue
		}
		if sess.keepAlive > 0 && !now.Before(sess.lastUsed().Add(sess.keepAlive)) {
			if evictExpired {
				expired = append(expired, sid)
			}
			continue
		}
		key := sess.podName
		if localAgent != "" {
			if sess.agentHost != localAgent {
				continue
			}
			key = localAgent
		} else if key == "" {
			key = sess.endpoint
		}
		if key == "" {
			continue
		}
		c := counts[key]
		c.tracked++
		if sess.acceptedGen > probeGen {
			c.afterProbe++
		}
		counts[key] = c
	}
	for _, sid := range expired {
		s.deleteCachedWorkerSession(sid)
	}
	return counts
}

func evaluateWorkerTarget(policy WorkerMultiplexPolicy, placement Placement, isLocalAgent bool, reqDevice, reqFamily string, probe workerProbeResult, probeGen uint64, counts workerSessionCounts, res *workerPodReservation) (int, codes.Code, string) {
	if probe.err != nil {
		return 0, codes.Unavailable, fmt.Sprintf("probing TensorWorker: %v", probe.err)
	}
	if probe.probed && !workerDeviceCompatible(reqFamily, probe.device) {
		return 0, codes.FailedPrecondition, fmt.Sprintf("TensorWorker device %q is incompatible with requested device %q", probe.device, reqDevice)
	}
	var preCreate, pendingTotal, pendingAfter int
	if res != nil {
		preCreate, pendingTotal = res.preCreate, len(res.pendingPersist)
		for _, g := range res.pendingPersist {
			if g > probeGen {
				pendingAfter++
			}
		}
	}
	occupied := counts.tracked + pendingTotal + preCreate
	if probe.probed {
		occupied = probe.activeSessions + counts.afterProbe + pendingAfter + preCreate
	}
	if policy.MaxSessionsPerPod > 0 && occupied >= policy.MaxSessionsPerPod {
		return occupied, codes.ResourceExhausted, fmt.Sprintf("TensorWorker is at session capacity (%d/%d)", occupied, policy.MaxSessionsPerPod)
	}
	if probe.probed && policy.MemoryOvercommitRatio > 0 {
		if ref := workerReferenceMemoryBytes(placement, isLocalAgent, probe); ref > 0 && float64(probe.committedBytes) >= float64(ref)*policy.MemoryOvercommitRatio {
			return occupied, codes.ResourceExhausted, fmt.Sprintf("TensorWorker reached memory overcommit limit (%d/%d bytes, ratio %g)", probe.committedBytes, ref, policy.MemoryOvercommitRatio)
		}
	}
	return occupied, codes.OK, ""
}

// reserveWorkerPlacement selects a compatible worker target with headroom and
// reserves a slot under workerPlacementMu without holding locks across RPCs.
func (s *Server) reserveWorkerPlacement(ctx context.Context, placement Placement, reqDevice string) (workerPlacement, error) {
	s.mu.RLock()
	policy, localAgent := s.workerMultiplexPolicy, s.localAgent
	s.mu.RUnlock()

	if !policy.hasLimits() {
		if localAgent != "" {
			return workerPlacement{agentHosts: []string{localAgent}}, nil
		}
		return workerPlacement{modelID: workerPodID, podName: workerPrimaryPodName(workerPodID, placement)}, nil
	}
	reqFamily, err := parseRequestedDevice(reqDevice)
	if err != nil {
		return workerPlacement{}, err
	}
	if localAgent != "" {
		return s.reserveLocalWorkerPlacement(ctx, policy, placement, localAgent, reqDevice, reqFamily)
	}
	if placement.IsAccelerator() && reqFamily != "" && reqFamily != "cpu" {
		wantFamily := "cuda"
		if spec, ok := placement.AcceleratorSpec(); ok {
			switch spec.Device {
			case "tpu":
				wantFamily = "xla"
			case "mps":
				wantFamily = "mps"
			}
		}
		if reqFamily != wantFamily {
			return workerPlacement{}, status.Errorf(codes.FailedPrecondition, "requested device %q is incompatible with router accelerator %q", reqDevice, placement.Accelerator)
		}
	}

	probeGen := s.workerAcceptGen.Load()
	candidates, err := s.discoverWorkerPodCandidates(ctx, placement)
	if err != nil {
		if ctx.Err() != nil {
			return workerPlacement{}, status.FromContextError(ctx.Err()).Err()
		}
		return workerPlacement{}, status.Errorf(codes.Internal, "placing worker: %v", err)
	}
	return s.selectAndReserveWorkerPod(policy, placement, reqDevice, reqFamily, probeGen, candidates)
}

func (s *Server) reserveLocalWorkerPlacement(ctx context.Context, policy WorkerMultiplexPolicy, placement Placement, localAgent, reqDevice, reqFamily string) (workerPlacement, error) {
	probeGen := s.workerAcceptGen.Load()
	var probe workerProbeResult
	if ep := s.currentWorkerEndpoint(localAgent); ep != "" {
		probe = s.probeWorkerEndpoint(ctx, localAgent, ep)
	}
	s.workerPlacementMu.Lock()
	defer s.workerPlacementMu.Unlock()

	counts := s.snapshotLiveWorkerSessionCounts(localAgent, probeGen)[localAgent]
	if _, code, reason := evaluateWorkerTarget(policy, placement, true, reqDevice, reqFamily, probe, probeGen, counts, s.workerReservations[localAgent]); code != codes.OK {
		return workerPlacement{}, status.Error(code, reason)
	}
	s.addWorkerReservationLocked(localAgent, "", 0)
	return workerPlacement{agentHosts: []string{localAgent}, reserveKey: localAgent}, nil
}

// tryReserveServingWorkerSlot checks whether a live serving pod is device-compatible
// and has headroom under WorkerMultiplexPolicy, reserving an in-flight slot under
// workerPlacementMu when limits are active. It returns ok=false on probe failure,
// incompatible device, or exhausted capacity so CreateSession falls back to
// standalone worker-pool placement.
func (s *Server) tryReserveServingWorkerSlot(ctx context.Context, target servingWorkerTarget, reqDevice, reqFamily string) (string, bool) {
	s.mu.RLock()
	policy := s.workerMultiplexPolicy
	s.mu.RUnlock()

	probeGen := s.workerAcceptGen.Load()
	probe, err := s.probeWorkerStatus(ctx, target.endpoint)
	if err != nil {
		return "", false
	}
	if !workerDeviceCompatible(reqFamily, probe.device) {
		return "", false
	}
	if !policy.hasLimits() {
		return "", true
	}

	reserveKey := target.reservationKey()
	localAgentKey := ""
	if target.isLocalAgent {
		localAgentKey = target.agentHost
	}

	s.workerPlacementMu.Lock()
	defer s.workerPlacementMu.Unlock()

	counts := s.snapshotLiveWorkerSessionCounts(localAgentKey, probeGen)[reserveKey]
	if _, code, _ := evaluateWorkerTarget(policy, target.placement, target.isUnmanaged(), reqDevice, reqFamily, probe, probeGen, counts, s.workerReservations[reserveKey]); code != codes.OK {
		return "", false
	}
	s.addWorkerReservationLocked(reserveKey, "", 0)
	return reserveKey, true
}

func betterWorkerCandidate(a, b workerPodCandidate) bool {
	if a.ready != b.ready {
		return a.ready
	}
	if a.occupied != b.occupied {
		return a.occupied > b.occupied
	}
	if a.probe.committedBytes != b.probe.committedBytes {
		return a.probe.committedBytes < b.probe.committedBytes
	}
	return a.slotIndex < b.slotIndex
}

func (s *Server) selectAndReserveWorkerPod(policy WorkerMultiplexPolicy, placement Placement, reqDevice, reqFamily string, probeGen uint64, candidates []workerPodCandidate) (workerPlacement, error) {
	s.workerPlacementMu.Lock()
	defer s.workerPlacementMu.Unlock()

	best, occupiedSlots, allProbedIncompat := s.pickWorkerCandidateLocked(policy, placement, reqDevice, reqFamily, probeGen, candidates)
	if best != nil {
		s.addWorkerReservationLocked(best.podName, best.modelID, best.slotIndex)
		return workerPlacement{modelID: best.modelID, podName: best.podName, agentHosts: best.agentHosts, reserveKey: best.podName}, nil
	}
	if allProbedIncompat {
		return workerPlacement{}, status.Errorf(codes.FailedPrecondition, "existing TensorWorker pods are incompatible with requested device %q", reqDevice)
	}
	if policy.MaxPods > 0 && len(occupiedSlots) >= policy.MaxPods {
		return workerPlacement{}, status.Errorf(codes.ResourceExhausted, "all %d TensorWorker pool(s) are at capacity (max_sessions_per_pod=%d, memory_overcommit_ratio=%g)",
			len(occupiedSlots), policy.MaxSessionsPerPod, policy.MemoryOvercommitRatio)
	}
	slot := 0
	for occupiedSlots[slot] {
		slot++
	}
	modelID := workerPoolModelID(slot)
	podName := workerPrimaryPodName(modelID, placement)
	s.addWorkerReservationLocked(podName, modelID, slot)
	return workerPlacement{modelID: modelID, podName: podName, reserveKey: podName}, nil
}

func (s *Server) pickWorkerCandidateLocked(policy WorkerMultiplexPolicy, placement Placement, reqDevice, reqFamily string, probeGen uint64, candidates []workerPodCandidate) (*workerPodCandidate, map[int]bool, bool) {
	countsByPod := s.snapshotLiveWorkerSessionCounts("", probeGen)
	seenPods := make(map[string]bool, len(candidates))
	occupiedSlots := make(map[int]bool, len(candidates))
	var best *workerPodCandidate
	var sawCompat, sawIncompat bool
	consider := func(c workerPodCandidate) {
		if best == nil || betterWorkerCandidate(c, *best) {
			cp := c
			best = &cp
		}
	}

	for _, c := range candidates {
		seenPods[c.podName] = true
		res, counts := s.workerReservations[c.podName], countsByPod[c.podName]
		if c.compatible || counts.tracked > 0 || (res != nil && (res.preCreate > 0 || len(res.pendingPersist) > 0)) {
			occupiedSlots[c.slotIndex] = true
		}
		if !c.compatible {
			continue
		}
		occupied, code, _ := evaluateWorkerTarget(policy, placement, false, reqDevice, reqFamily, c.probe, probeGen, counts, res)
		if code == codes.FailedPrecondition {
			sawIncompat = true
			continue
		}
		if c.probe.probed {
			sawCompat = true
		}
		if code == codes.OK {
			c.occupied = occupied
			consider(c)
		}
	}

	// Include pools reserved by concurrent bursts before Pods.List observes them.
	for podName, res := range s.workerReservations {
		if res == nil || res.modelID == "" || (res.preCreate == 0 && len(res.pendingPersist) == 0) {
			continue
		}
		occupiedSlots[res.slotIndex] = true
		if seenPods[podName] {
			continue
		}
		if occupied, code, _ := evaluateWorkerTarget(policy, placement, false, reqDevice, reqFamily, workerProbeResult{}, probeGen, countsByPod[podName], res); code == codes.OK {
			consider(workerPodCandidate{podName: podName, modelID: res.modelID, slotIndex: res.slotIndex, occupied: occupied})
		}
	}
	return best, occupiedSlots, sawIncompat && !sawCompat
}

func (s *Server) addWorkerReservationLocked(key, modelID string, slot int) {
	if s.workerReservations == nil {
		s.workerReservations = make(map[string]*workerPodReservation)
	}
	res := s.workerReservations[key]
	if res == nil {
		res = &workerPodReservation{modelID: modelID, slotIndex: slot}
		s.workerReservations[key] = res
	}
	res.preCreate++
}

func (s *Server) markWorkerReservationPendingPersist(key string) uint64 {
	gen := s.workerAcceptGen.Add(1)
	if key == "" {
		return gen
	}
	s.workerPlacementMu.Lock()
	if res := s.workerReservations[key]; res != nil {
		if res.preCreate > 0 {
			res.preCreate--
		}
		res.pendingPersist = append(res.pendingPersist, gen)
	}
	s.workerPlacementMu.Unlock()
	return gen
}

func (s *Server) releaseWorkerReservationLocked(key string, stage workerResStage, acceptGen uint64) {
	res := s.workerReservations[key]
	if res == nil {
		return
	}
	switch stage {
	case workerResPreCreate:
		res.preCreate--
	case workerResPendingPersist:
		if idx := slices.Index(res.pendingPersist, acceptGen); idx >= 0 {
			res.pendingPersist = slices.Delete(res.pendingPersist, idx, idx+1)
		}
	}
	if res.preCreate <= 0 && len(res.pendingPersist) == 0 {
		delete(s.workerReservations, key)
	}
}

func (s *Server) releaseWorkerReservation(key string, stage workerResStage, acceptGen uint64) {
	if key == "" || stage == workerResCommitted {
		return
	}
	s.workerPlacementMu.Lock()
	s.releaseWorkerReservationLocked(key, stage, acceptGen)
	s.workerPlacementMu.Unlock()
}

// commitWorkerSession inserts sessionID into workerSessions and removes its
// pendingPersist reservation atomically under workerPlacementMu.
func (s *Server) commitWorkerSession(reserveKey string, acceptGen uint64, sessionID string, sess *workerSession) {
	sess.acceptedGen = acceptGen
	sess.cachedGen = s.workerSessionGen.Add(1)
	if reserveKey == "" {
		s.workerSessions.Put(sessionID, sess)
		return
	}
	s.workerPlacementMu.Lock()
	s.workerSessions.Put(sessionID, sess)
	s.releaseWorkerReservationLocked(reserveKey, workerResPendingPersist, acceptGen)
	s.workerPlacementMu.Unlock()
}
