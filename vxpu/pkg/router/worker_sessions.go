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
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/dynamic"
	"k8s.io/klog/v2"

	k8sv1alpha1 "github.com/gke-labs/generation-ai/vxpu/pkg/apis/vxpu/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

const (
	// defaultWorkerSessionKeepAlive matches vxpu.worker_server.DEFAULT_KEEP_ALIVE_S (1 hour).
	defaultWorkerSessionKeepAlive = 3600 * time.Second

	// defaultWorkerSessionReconcileInterval controls how often the router reconciles
	// WorkerSession custom resources and prunes closed, expired, or dead-pod sessions.
	defaultWorkerSessionReconcileInterval = 30 * time.Second

	// defaultWorkerSessionTouchFlushInterval throttles status.lastUsedAt updates so
	// hot-path tensor RPCs do not write to the Kubernetes API server on every call.
	defaultWorkerSessionTouchFlushInterval = 60 * time.Second
)

// workerSessionObjectName returns the deterministic Kubernetes object name for sessionID.
func workerSessionObjectName(sessionID string) string {
	if isValidDNS1123Label(sessionID) && len(sessionID) <= 60 && !strings.HasPrefix(sessionID, "h-") {
		return "ws-" + sessionID
	}
	sum := sha256.Sum256([]byte(sessionID))
	return "ws-h-" + hex.EncodeToString(sum[:16])
}

// workerSessionStore persists WorkerSession custom resources through a Kubernetes dynamic client.
type workerSessionStore struct {
	// client is the Kubernetes dynamic client used for WorkerSession CRUD.
	client dynamic.Interface

	// namespace is the Kubernetes namespace holding WorkerSession objects.
	namespace string
}

func newWorkerSessionStore(client dynamic.Interface, namespace string) *workerSessionStore {
	return &workerSessionStore{
		client:    client,
		namespace: namespace,
	}
}

func (st *workerSessionStore) resource() dynamic.ResourceInterface {
	return st.client.Resource(k8sv1alpha1.WorkerSessionGVR).Namespace(st.namespace)
}

func workerSessionToUnstructured(ws *k8sv1alpha1.WorkerSession) (*unstructured.Unstructured, error) {
	copyObj := ws.DeepCopy()
	if copyObj.APIVersion == "" {
		copyObj.APIVersion = k8sv1alpha1.SchemeGroupVersion.String()
	}
	if copyObj.Kind == "" {
		copyObj.Kind = "WorkerSession"
	}
	raw, err := runtime.DefaultUnstructuredConverter.ToUnstructured(copyObj)
	if err != nil {
		return nil, fmt.Errorf("converting WorkerSession to unstructured: %w", err)
	}
	return &unstructured.Unstructured{Object: raw}, nil
}

func workerSessionFromUnstructured(u *unstructured.Unstructured) (*k8sv1alpha1.WorkerSession, error) {
	var ws k8sv1alpha1.WorkerSession
	if err := runtime.DefaultUnstructuredConverter.FromUnstructured(u.Object, &ws); err != nil {
		return nil, fmt.Errorf("converting unstructured to WorkerSession: %w", err)
	}
	return &ws, nil
}

func (st *workerSessionStore) Create(ctx context.Context, ws *k8sv1alpha1.WorkerSession) (*k8sv1alpha1.WorkerSession, error) {
	u, err := workerSessionToUnstructured(ws)
	if err != nil {
		return nil, err
	}
	created, err := st.resource().Create(ctx, u, metav1.CreateOptions{})
	if err != nil {
		return nil, err
	}
	return workerSessionFromUnstructured(created)
}

func (st *workerSessionStore) Get(ctx context.Context, sessionID string) (*k8sv1alpha1.WorkerSession, error) {
	u, err := st.resource().Get(ctx, workerSessionObjectName(sessionID), metav1.GetOptions{})
	if err != nil {
		return nil, err
	}
	return workerSessionFromUnstructured(u)
}

func (st *workerSessionStore) List(ctx context.Context) ([]k8sv1alpha1.WorkerSession, error) {
	list, err := st.resource().List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, err
	}
	out := make([]k8sv1alpha1.WorkerSession, 0, len(list.Items))
	for i := range list.Items {
		ws, err := workerSessionFromUnstructured(&list.Items[i])
		if err != nil {
			return nil, err
		}
		out = append(out, *ws)
	}
	return out, nil
}

func (st *workerSessionStore) UpdateStatus(ctx context.Context, ws *k8sv1alpha1.WorkerSession) (*k8sv1alpha1.WorkerSession, error) {
	u, err := workerSessionToUnstructured(ws)
	if err != nil {
		return nil, err
	}
	updated, err := st.resource().UpdateStatus(ctx, u, metav1.UpdateOptions{})
	if err != nil {
		return nil, err
	}
	return workerSessionFromUnstructured(updated)
}

func (st *workerSessionStore) Delete(ctx context.Context, sessionID string) error {
	return st.DeleteByName(ctx, workerSessionObjectName(sessionID))
}

func (st *workerSessionStore) DeleteByName(ctx context.Context, name string) error {
	err := st.resource().Delete(ctx, name, metav1.DeleteOptions{})
	if apierrors.IsNotFound(err) {
		return nil
	}
	return err
}

func (s *Server) workerSessionNowTime() time.Time {
	if s.workerSessionNow != nil {
		return s.workerSessionNow()
	}
	return time.Now()
}

func (s *Server) effectiveWorkerSessionKeepAlive() time.Duration {
	if s.workerSessionKeepAlive > 0 {
		return s.workerSessionKeepAlive
	}
	return defaultWorkerSessionKeepAlive
}

func (s *Server) effectiveWorkerSessionReconcileInterval() time.Duration {
	if s.workerSessionReconcileInterval > 0 {
		return s.workerSessionReconcileInterval
	}
	return defaultWorkerSessionReconcileInterval
}

func (s *Server) effectiveWorkerSessionTouchFlushInterval() time.Duration {
	if s.workerSessionTouchFlushInterval > 0 {
		return s.workerSessionTouchFlushInterval
	}
	return defaultWorkerSessionTouchFlushInterval
}

func (s *Server) getWorkerSessionStore() *workerSessionStore {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.workerSessionStore
}

// UseWorkerSessionClient configures Kubernetes CRD persistence for active
// TensorWorker sessions and starts the background reconciliation loop.
// When dynClient is nil or the server runs in local --agent mode, worker
// sessions remain in memory.
func (s *Server) UseWorkerSessionClient(dynClient dynamic.Interface) {
	if dynClient == nil || s.hasLocalAgent() {
		return
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.workerSessionStore = newWorkerSessionStore(dynClient, s.namespace)
	s.mu.Unlock()

	s.ensureWorkerSessionLoop()
}

// ReloadWorkerSessions runs a synchronous reconciliation pass that loads
// active TensorWorker sessions from Kubernetes WorkerSession custom resources
// and prunes closed, expired, or dead-pod sessions.
func (s *Server) ReloadWorkerSessions(ctx context.Context) error {
	return s.reconcileWorkerSessions(ctx)
}

func (s *Server) ensureWorkerSessionLoop() {
	s.mu.Lock()
	if s.closed || s.workerSessionLoopCancel != nil {
		wake := s.workerSessionWake
		s.mu.Unlock()
		if wake != nil {
			select {
			case wake <- struct{}{}:
			default:
			}
		}
		return
	}
	loopCtx, cancel := context.WithCancel(context.Background())
	done, wake := make(chan struct{}), make(chan struct{}, 1)
	s.workerSessionLoopCancel = cancel
	s.workerSessionLoopDone = done
	s.workerSessionWake = wake
	s.mu.Unlock()

	go func() {
		defer close(done)
		ticker := time.NewTicker(s.effectiveWorkerSessionReconcileInterval())
		defer ticker.Stop()
		for {
			select {
			case <-loopCtx.Done():
				return
			case <-wake:
			case <-ticker.C:
			}
			if err := s.reconcileWorkerSessions(loopCtx); err != nil && loopCtx.Err() == nil {
				klog.FromContext(loopCtx).Error(err, "reconciling WorkerSession custom resources")
			}
		}
	}()
}

func (s *Server) wakeWorkerSessionLoop() {
	s.mu.RLock()
	wake := s.workerSessionWake
	s.mu.RUnlock()
	if wake != nil {
		select {
		case wake <- struct{}{}:
		default:
		}
	}
}

func (s *Server) stopWorkerSessionLoop() {
	s.mu.Lock()
	cancel, done := s.workerSessionLoopCancel, s.workerSessionLoopDone
	s.workerSessionLoopCancel = nil
	s.workerSessionLoopDone = nil
	s.workerSessionWake = nil
	s.mu.Unlock()
	if cancel != nil {
		cancel()
		<-done
	}
}

func (s *Server) recordPendingWorkerSessionDelete(sessionID string) {
	s.mu.Lock()
	if s.workerSessionPendingDeletes == nil {
		s.workerSessionPendingDeletes = make(map[string]struct{})
	}
	s.workerSessionPendingDeletes[sessionID] = struct{}{}
	s.mu.Unlock()
	s.wakeWorkerSessionLoop()
}

func (s *Server) isPendingWorkerSessionDelete(sessionID string) bool {
	s.mu.RLock()
	_, pending := s.workerSessionPendingDeletes[sessionID]
	s.mu.RUnlock()
	return pending
}

func (s *Server) snapshotPendingWorkerSessionDeletes() []string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if len(s.workerSessionPendingDeletes) == 0 {
		return nil
	}
	ids := make([]string, 0, len(s.workerSessionPendingDeletes))
	for id := range s.workerSessionPendingDeletes {
		ids = append(ids, id)
	}
	return ids
}

func (s *Server) clearPendingWorkerSessionDelete(sessionID string) {
	s.mu.Lock()
	delete(s.workerSessionPendingDeletes, sessionID)
	s.mu.Unlock()
}

// persistWorkerSession writes a newly created TensorWorker session to its
// Kubernetes WorkerSession custom resource and initializes its status.
func (s *Server) persistWorkerSession(ctx context.Context, sessionID string, sess *workerSession) error {
	store := s.getWorkerSessionStore()
	if store == nil {
		return nil
	}
	s.clearPendingWorkerSessionDelete(sessionID)

	keepAliveSec := int64(sess.keepAlive / time.Second)
	if keepAliveSec <= 0 {
		keepAliveSec = int64(defaultWorkerSessionKeepAlive / time.Second)
	}
	obj := &k8sv1alpha1.WorkerSession{
		ObjectMeta: metav1.ObjectMeta{
			Name:      workerSessionObjectName(sessionID),
			Namespace: s.namespace,
			Labels: map[string]string{
				"app.kubernetes.io/part-of": "vxpu-router",
			},
		},
		Spec: k8sv1alpha1.WorkerSessionSpec{
			SessionID:        sessionID,
			Endpoint:         sess.endpoint,
			AgentHost:        sess.agentHost,
			PodName:          sess.podName,
			Device:           sess.device,
			KeepAliveSeconds: keepAliveSec,
		},
	}

	created, err := store.Create(ctx, obj)
	if apierrors.IsAlreadyExists(err) {
		existing, getErr := store.Get(ctx, sessionID)
		if getErr != nil {
			return getErr
		}
		if existing.Spec != obj.Spec {
			// Replace a stale CR with mismatched placement rather than adopting it.
			if delErr := store.DeleteByName(ctx, existing.Name); delErr != nil {
				return fmt.Errorf("deleting stale WorkerSession %q: %w", existing.Name, delErr)
			}
			created, err = store.Create(ctx, obj)
		} else {
			created, err = existing, nil
		}
	}
	if err != nil {
		return err
	}

	createdAt := metav1.NewTime(sess.createdAt.UTC())
	lastUsedAt := metav1.NewTime(sess.lastUsed().UTC())
	expiresAt := metav1.NewTime(sess.lastUsed().Add(sess.keepAlive).UTC())
	created.Status = k8sv1alpha1.WorkerSessionStatus{
		Phase:      k8sv1alpha1.WorkerSessionPhaseActive,
		CreatedAt:  &createdAt,
		LastUsedAt: &lastUsedAt,
		ExpiresAt:  &expiresAt,
	}
	if _, err := store.UpdateStatus(ctx, created); err != nil {
		// Spec is already durably stored; the background reconciler will populate status.
		klog.FromContext(ctx).Error(err, "updating initial WorkerSession status", "session_id", sessionID)
		s.wakeWorkerSessionLoop()
	}
	return nil
}

// deleteWorkerSession removes sessionID from memory and deletes its CRD object.
func (s *Server) deleteWorkerSession(ctx context.Context, sessionID string) {
	s.workerSessions.Delete(sessionID)
	s.deleteWorkerSessionCR(ctx, sessionID)
}

func (s *Server) deleteWorkerSessionCR(ctx context.Context, sessionID string) {
	store := s.getWorkerSessionStore()
	if store == nil {
		return
	}
	if err := store.Delete(ctx, sessionID); err != nil {
		klog.FromContext(ctx).Error(err, "deleting WorkerSession custom resource; deferring to reconciler", "session_id", sessionID)
		s.recordPendingWorkerSessionDelete(sessionID)
		return
	}
	s.clearPendingWorkerSessionDelete(sessionID)
}

// lookupWorkerSessionFromStore loads an active session directly from Kubernetes
// when it is not yet cached in memory.
func (s *Server) lookupWorkerSessionFromStore(ctx context.Context, sessionID string) (*workerSession, bool) {
	store := s.getWorkerSessionStore()
	if store == nil || s.isPendingWorkerSessionDelete(sessionID) {
		return nil, false
	}
	cr, err := store.Get(ctx, sessionID)
	if err != nil {
		if !apierrors.IsNotFound(err) {
			klog.FromContext(ctx).Error(err, "reading WorkerSession from Kubernetes", "session_id", sessionID)
		}
		return nil, false
	}
	if s.isPendingWorkerSessionDelete(sessionID) {
		return nil, false
	}
	if cr.Spec.SessionID != sessionID || cr.Spec.Endpoint == "" {
		return nil, false
	}
	if cr.Status.Phase == k8sv1alpha1.WorkerSessionPhaseClosed || cr.Status.Phase == k8sv1alpha1.WorkerSessionPhaseExpired {
		return nil, false
	}
	now := s.workerSessionNowTime()
	timing := s.workerSessionTimes(cr, nil, now)
	if !now.Before(timing.expiresAt) {
		return nil, false
	}
	sess := newWorkerSession(cr.Spec.Endpoint, cr.Spec.AgentHost, cr.Spec.PodName, cr.Spec.Device, timing.keepAlive, timing.createdAt, timing.lastUsed)
	sess.cachedGen = s.workerSessionGen.Add(1)
	s.workerSessions.Put(sessionID, sess)
	s.seedWorkerPodEndpoint(cr.Spec.AgentHost, cr.Spec.Endpoint, cr.Spec.PodName)
	return sess, true
}

// workerSessionTiming holds the resolved lifecycle timestamps for a WorkerSession.
type workerSessionTiming struct {
	// keepAlive is the idle expiry duration for the session.
	keepAlive time.Duration

	// createdAt is when the session was originally created.
	createdAt time.Time

	// lastUsed is the latest observed activity timestamp across memory and Kubernetes.
	lastUsed time.Time

	// expiresAt is the timestamp after which an idle session is considered expired.
	expiresAt time.Time
}

func (s *Server) workerSessionTimes(cr *k8sv1alpha1.WorkerSession, mem *workerSession, now time.Time) workerSessionTiming {
	keepAlive := s.effectiveWorkerSessionKeepAlive()
	if cr.Spec.KeepAliveSeconds > 0 {
		keepAlive = time.Duration(cr.Spec.KeepAliveSeconds) * time.Second
	}

	createdAt := now
	switch {
	case cr.Status.CreatedAt != nil && !cr.Status.CreatedAt.IsZero():
		createdAt = cr.Status.CreatedAt.Time
	case !cr.CreationTimestamp.IsZero():
		createdAt = cr.CreationTimestamp.Time
	}

	persistedLastUsed := createdAt
	if cr.Status.LastUsedAt != nil && !cr.Status.LastUsedAt.IsZero() {
		persistedLastUsed = cr.Status.LastUsedAt.Time
	}

	lastUsed := persistedLastUsed
	if mem != nil {
		if memLast := mem.lastUsed(); memLast.After(lastUsed) {
			lastUsed = memLast
		}
	}

	expiresAt := lastUsed.Add(keepAlive)
	if cr.Status.ExpiresAt != nil && !cr.Status.ExpiresAt.IsZero() && !lastUsed.After(persistedLastUsed) && cr.Status.ExpiresAt.Time.Before(expiresAt) {
		expiresAt = cr.Status.ExpiresAt.Time
	}
	return workerSessionTiming{
		keepAlive: keepAlive,
		createdAt: createdAt,
		lastUsed:  lastUsed,
		expiresAt: expiresAt,
	}
}

func (s *Server) currentWorkerEndpoint(agentHost string) string {
	if agentHost == "" {
		return ""
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.workerEndpoints[agentHost].endpoint
}

func (s *Server) seedWorkerPodEndpoint(agentHost, endpoint, podName string) {
	if agentHost == "" || endpoint == "" {
		return
	}
	s.mu.Lock()
	if s.workerEndpoints == nil {
		s.workerEndpoints = make(map[string]workerEndpoint)
	}
	entry := s.workerEndpoints[agentHost]
	if entry.endpoint == "" {
		entry.endpoint = endpoint
	}
	if entry.podName == "" && podName != "" {
		entry.podName = podName
	}
	s.workerEndpoints[agentHost] = entry
	s.mu.Unlock()
}

type workerPodLookup struct {
	// pod is the observed Kubernetes Pod when present.
	pod *corev1.Pod

	// missing reports whether the Pod returned NotFound.
	missing bool

	// err holds any non-NotFound lookup error.
	err error
}

// workerSessionPodCache memoizes per-pod GET calls across a single reconcile pass.
type workerSessionPodCache struct {
	// server supplies the Kubernetes clientset and namespace.
	server *Server

	// entries caches lookup results keyed by Pod name.
	entries map[string]workerPodLookup
}

func (c *workerSessionPodCache) lookup(ctx context.Context, podName string) workerPodLookup {
	if res, ok := c.entries[podName]; ok {
		return res
	}
	pod, err := c.server.clientset.CoreV1().Pods(c.server.namespace).Get(ctx, podName, metav1.GetOptions{})
	var res workerPodLookup
	if apierrors.IsNotFound(err) {
		res = workerPodLookup{missing: true}
	} else if err != nil {
		res = workerPodLookup{err: err}
	} else {
		res = workerPodLookup{pod: pod}
	}
	c.entries[podName] = res
	return res
}

func (s *Server) drainPendingWorkerSessionDeletes(ctx context.Context, store *workerSessionStore) {
	log := klog.FromContext(ctx)
	for _, sid := range s.snapshotPendingWorkerSessionDeletes() {
		if err := store.Delete(ctx, sid); err != nil {
			log.Error(err, "retrying WorkerSession delete", "session_id", sid)
			continue
		}
		s.clearPendingWorkerSessionDelete(sid)
	}
}

func (s *Server) workerSessionPruneReason(ctx context.Context, cr *k8sv1alpha1.WorkerSession, pods *workerSessionPodCache) (reason string, podDead bool) {
	sid := cr.Spec.SessionID
	if sid == "" || cr.Spec.Endpoint == "" {
		return "missing sessionID or endpoint", false
	}
	if cr.Status.Phase == k8sv1alpha1.WorkerSessionPhaseClosed {
		return "session closed", false
	}
	if cr.Status.Phase == k8sv1alpha1.WorkerSessionPhaseExpired {
		return "session expired", false
	}
	if cr.Spec.PodName != "" && s.clientset != nil {
		res := pods.lookup(ctx, cr.Spec.PodName)
		if res.err != nil {
			klog.FromContext(ctx).Error(res.err, "reading worker pod during WorkerSession reconciliation", "pod", cr.Spec.PodName, "session_id", sid)
		} else if res.missing {
			return "worker pod not found", true
		} else if res.pod.DeletionTimestamp != nil {
			return "worker pod terminating", true
		} else if res.pod.Status.Phase == corev1.PodFailed || res.pod.Status.Phase == corev1.PodSucceeded {
			return fmt.Sprintf("worker pod phase %s", res.pod.Status.Phase), true
		} else if res.pod.Status.PodIP != "" && cr.Spec.AgentHost != "" && res.pod.Status.PodIP != cr.Spec.AgentHost {
			return "worker pod IP changed", true
		} else if reason := s.workerSlicePeerPruneReason(ctx, cr, res.pod, pods); reason != "" {
			return reason, false
		}
	}
	if cur := s.currentWorkerEndpoint(cr.Spec.AgentHost); cur != "" && cur != cr.Spec.Endpoint {
		return "worker endpoint changed", false
	}
	return "", false
}

func (s *Server) workerSlicePeerPruneReason(ctx context.Context, cr *k8sv1alpha1.WorkerSession, worker0 *corev1.Pod, pods *workerSessionPodCache) string {
	if worker0 == nil {
		return ""
	}
	modelID := worker0.Labels["model-id"]
	if modelID == "" {
		modelID = workerPodID
	}
	if cr.Spec.PodName != executorWorkerPodName(modelID, 0) {
		return ""
	}
	spec, ok := machines.ParseAccelerator(worker0.Annotations[annotationAccelerator])
	if !ok || spec.Device != "tpu" || !spec.IsMultiHost() {
		return ""
	}
	for i := 1; i < spec.Hosts; i++ {
		peerName := executorWorkerPodName(modelID, i)
		peer := pods.lookup(ctx, peerName)
		if peer.err != nil {
			klog.FromContext(ctx).Error(peer.err, "reading slice worker pod during WorkerSession reconciliation", "pod", peerName, "session_id", cr.Spec.SessionID)
			continue
		}
		if peer.missing {
			return fmt.Sprintf("worker pod %s not found", peerName)
		}
		if peer.pod.DeletionTimestamp != nil {
			return fmt.Sprintf("worker pod %s terminating", peerName)
		}
		if peer.pod.Status.Phase == corev1.PodFailed || peer.pod.Status.Phase == corev1.PodSucceeded {
			return fmt.Sprintf("worker pod %s phase %s", peerName, peer.pod.Status.Phase)
		}
	}
	return ""
}

func (s *Server) pruneWorkerSessionCR(ctx context.Context, store *workerSessionStore, cr *k8sv1alpha1.WorkerSession, reason string) {
	log := klog.FromContext(ctx)
	if cr.Spec.SessionID != "" {
		s.workerSessions.Delete(cr.Spec.SessionID)
	}
	if err := store.DeleteByName(ctx, cr.Name); err != nil {
		log.Error(err, "pruning WorkerSession", "name", cr.Name, "session_id", cr.Spec.SessionID, "reason", reason)
		return
	}
	log.Info("Pruned WorkerSession", "name", cr.Name, "session_id", cr.Spec.SessionID, "reason", reason)
}

func (s *Server) syncWorkerSessionStatus(ctx context.Context, store *workerSessionStore, cr *k8sv1alpha1.WorkerSession, timing workerSessionTiming) {
	needsStatusInit := cr.Status.Phase != k8sv1alpha1.WorkerSessionPhaseActive ||
		cr.Status.CreatedAt == nil ||
		cr.Status.LastUsedAt == nil ||
		cr.Status.ExpiresAt == nil
	needsTouchFlush := cr.Status.LastUsedAt != nil &&
		timing.lastUsed.Sub(cr.Status.LastUsedAt.Time) >= s.effectiveWorkerSessionTouchFlushInterval()
	if !needsStatusInit && !needsTouchFlush {
		return
	}
	createdTime := metav1.NewTime(timing.createdAt.UTC())
	lastUsedTime := metav1.NewTime(timing.lastUsed.UTC())
	expiresTime := metav1.NewTime(timing.lastUsed.Add(timing.keepAlive).UTC())
	cr.Status = k8sv1alpha1.WorkerSessionStatus{
		Phase:      k8sv1alpha1.WorkerSessionPhaseActive,
		CreatedAt:  &createdTime,
		LastUsedAt: &lastUsedTime,
		ExpiresAt:  &expiresTime,
	}
	if _, err := store.UpdateStatus(ctx, cr); err != nil {
		klog.FromContext(ctx).Error(err, "updating WorkerSession status", "name", cr.Name, "session_id", cr.Spec.SessionID)
	}
}

func (s *Server) reconcileWorkerSessionCR(ctx context.Context, store *workerSessionStore, cr *k8sv1alpha1.WorkerSession, pods *workerSessionPodCache, now time.Time) bool {
	sid := cr.Spec.SessionID
	if sid != "" && s.isPendingWorkerSessionDelete(sid) {
		s.workerSessions.Delete(sid)
		return false
	}
	if reason, podDead := s.workerSessionPruneReason(ctx, cr, pods); reason != "" {
		if podDead {
			s.dropWorkerEndpointForHost(ctx, cr.Spec.AgentHost)
		}
		s.pruneWorkerSessionCR(ctx, store, cr, reason)
		return false
	}

	mem, inMem := s.workerSessions.Get(sid)
	timing := s.workerSessionTimes(cr, mem, now)
	if !now.Before(timing.expiresAt) {
		s.pruneWorkerSessionCR(ctx, store, cr, "idle keep-alive expired")
		return false
	}

	if !inMem {
		sess := newWorkerSession(cr.Spec.Endpoint, cr.Spec.AgentHost, cr.Spec.PodName, cr.Spec.Device, timing.keepAlive, timing.createdAt, timing.lastUsed)
		sess.cachedGen = s.workerSessionGen.Add(1)
		s.workerSessions.Put(sid, sess)
		s.seedWorkerPodEndpoint(cr.Spec.AgentHost, cr.Spec.Endpoint, cr.Spec.PodName)
		klog.FromContext(ctx).Info("Recovered TensorWorker session from CRD", "session_id", sid, "endpoint", cr.Spec.Endpoint, "agent", cr.Spec.AgentHost, "pod", cr.Spec.PodName)
	}
	s.syncWorkerSessionStatus(ctx, store, cr, timing)
	return true
}

// pruneStaleWorkerEndpoints removes cached Kubernetes worker endpoints when the
// backing worker pod is confirmed missing, terminating, terminated, or moved to
// another IP and no live session still references that host. Transient
// Kubernetes API errors leave tracked endpoints untouched.
func (s *Server) pruneStaleWorkerEndpoints(ctx context.Context, pods *workerSessionPodCache) {
	if s.hasLocalAgent() || s.clientset == nil {
		return
	}
	s.mu.RLock()
	tracked := make(map[string]workerEndpoint, len(s.workerEndpoints))
	for host, entry := range s.workerEndpoints {
		tracked[host] = entry
	}
	s.mu.RUnlock()
	if len(tracked) == 0 {
		return
	}

	liveHosts := make(map[string]bool)
	for _, sess := range s.workerSessions.Snapshot() {
		if sess != nil && sess.agentHost != "" {
			liveHosts[sess.agentHost] = true
		}
	}

	for host, entry := range tracked {
		if liveHosts[host] {
			continue
		}
		podName := entry.podName
		if podName == "" {
			podName = executorPodName(workerPodID)
		}
		res := pods.lookup(ctx, podName)
		if res.err != nil {
			klog.FromContext(ctx).Error(res.err, "reading worker pod while pruning stale worker endpoints", "pod", podName)
			continue
		}
		podDead := res.missing || res.pod.DeletionTimestamp != nil || res.pod.Status.Phase == corev1.PodFailed || res.pod.Status.Phase == corev1.PodSucceeded
		livePodIP := ""
		if !podDead {
			livePodIP = res.pod.Status.PodIP
		}
		if podDead || (livePodIP != "" && host != livePodIP) {
			s.dropWorkerEndpointForHost(ctx, host)
		}
	}
}

// reconcileWorkerSessions synchronizes in-memory workerSessions with Kubernetes
// WorkerSession objects, flushes updated activity timestamps, and prunes closed,
// expired, or dead-pod sessions.
func (s *Server) reconcileWorkerSessions(ctx context.Context) error {
	store := s.getWorkerSessionStore()
	if store == nil {
		return nil
	}

	s.drainPendingWorkerSessionDeletes(ctx, store)

	listGen := s.workerSessionGen.Add(1)
	items, err := store.List(ctx)
	if err != nil {
		return err
	}

	now := s.workerSessionNowTime()
	pods := &workerSessionPodCache{
		server:  s,
		entries: make(map[string]workerPodLookup),
	}
	seen := make(map[string]struct{}, len(items))
	for i := range items {
		cr := &items[i]
		if s.reconcileWorkerSessionCR(ctx, store, cr, pods, now) {
			seen[cr.Spec.SessionID] = struct{}{}
		}
	}

	// Evict any cached session whose CRD object was deleted externally.
	s.workerSessions.DeleteFunc(func(sid string, sess *workerSession) bool {
		if _, ok := seen[sid]; ok {
			return false
		}
		return sess.cachedGen < listGen
	})
	s.pruneStaleWorkerEndpoints(ctx, pods)
	return nil
}
