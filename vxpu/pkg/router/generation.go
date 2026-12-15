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
	stderrors "errors"
	"fmt"
	"sort"
	"strings"
	"sync/atomic"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

const (
	// labelGeneration scopes Kubernetes pods, jobs, and WorkerSession custom
	// resources to one vxpu-router generation when multiple generations share a
	// namespace during a rollout.
	labelGeneration = "vxpu.gke-labs.dev/generation"

	// maxGenerationLength bounds the generation identifier so prefixed executor
	// pod names ("vxpu-executor-<gen>-<32-hex-key>") stay within Kubernetes'
	// 63-character DNS-1123 label limit.
	maxGenerationLength = 16

	// warmKeyPrefix identifies reconciler entries that are waiting on a
	// background compile Job before the compiled artifact's digest key exists.
	warmKeyPrefix = "warm:"
)

// ParseGeneration trims and validates an optional router generation identifier.
// An empty value leaves single-router setups unscoped. A non-empty value must
// be a DNS-1123 label of at most 16 characters (for example, "v1" or "v2").
func ParseGeneration(raw string) (string, error) {
	gen := strings.TrimSpace(raw)
	if gen == "" {
		return "", nil
	}
	if !isValidDNS1123Label(gen) || len(gen) > maxGenerationLength {
		return "", fmt.Errorf("invalid generation %q: must be a DNS-1123 label of at most %d characters (lowercase alphanumeric and '-')", raw, maxGenerationLength)
	}
	return gen, nil
}

// UseGeneration configures the optional generation identifier that isolates
// Kubernetes pods, jobs, and WorkerSession custom resources owned by this
// router. Passing an empty string disables generation scoping.
func (s *Server) UseGeneration(raw string) error {
	gen, err := ParseGeneration(raw)
	if err != nil {
		return err
	}
	s.mu.Lock()
	s.generation = gen
	store := s.workerSessionStore
	s.mu.Unlock()
	if store != nil {
		store.setGeneration(gen)
	}
	return nil
}

// Generation returns the router's configured generation identifier, or empty
// when the router runs without generation scoping.
func (s *Server) Generation() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.generation
}

func (s *Server) applyGenerationLabel(labels map[string]string) {
	if gen := s.Generation(); gen != "" {
		labels[labelGeneration] = gen
	}
}

func generationLabelSelector(gen string) string {
	if gen != "" {
		return labelGeneration + "=" + gen
	}
	return "!" + labelGeneration
}

func ownsGenerationLabels(labels map[string]string, gen string) bool {
	return labels[labelGeneration] == gen
}

func (s *Server) executorPodName(modelID string) string {
	if gen := s.Generation(); gen != "" {
		return "vxpu-executor-" + gen + "-" + modelID
	}
	return "vxpu-executor-" + modelID
}

func compileJobPrefixForGeneration(gen string) string {
	if gen != "" {
		return "vxpu-compile-" + gen + "-"
	}
	return "vxpu-compile-"
}

func (s *Server) compileJobPrefix() string {
	return compileJobPrefixForGeneration(s.Generation())
}

func compileJobNameForGeneration(gen, repo, tag string) string {
	base := compileJobName(repo, tag)
	if gen == "" {
		return base
	}
	return "vxpu-compile-" + gen + "-" + strings.TrimPrefix(base, "vxpu-compile-")
}

func (s *Server) compileJobName(repo, tag string) string {
	return compileJobNameForGeneration(s.Generation(), repo, tag)
}

func (s *Server) compileJobListSelector() string {
	return "app=vxpu-compile," + generationLabelSelector(s.Generation())
}

func packageCompileJobNameForGeneration(gen string, req *pb.CompileRequest, requiredKeys []string, imageName string) string {
	base := packageCompileJobName(req, requiredKeys, imageName)
	if gen == "" {
		return base
	}
	return "vxpu-pkg-" + gen + "-" + strings.TrimPrefix(base, "vxpu-pkg-")
}

func (s *Server) packageCompileJobName(req *pb.CompileRequest, requiredKeys []string, imageName string) string {
	return packageCompileJobNameForGeneration(s.Generation(), req, requiredKeys, imageName)
}

func workerSessionObjectNameForGeneration(gen, sessionID string) string {
	if gen == "" {
		return workerSessionObjectName(sessionID)
	}
	prefix := "ws-" + gen + "-"
	if isValidDNS1123Label(sessionID) && len(prefix)+len(sessionID) <= 63 && !strings.HasPrefix(sessionID, "h-") {
		return prefix + sessionID
	}
	sum := sha256.Sum256([]byte(sessionID))
	return prefix + "h-" + hex.EncodeToString(sum[:16])
}

// inferenceSession tracks an open inference session created via NewSession so
// GetGenerationStatus can report active sessions and in-flight turns while
// draining an old router generation.
type inferenceSession struct {
	// modelKey is the model instance key backing this session.
	modelKey string
	// lastUsedNanos records the UnixNano timestamp of creation or the latest turn.
	lastUsedNanos atomic.Int64
	// inFlight counts Chat or Generate turns currently executing in this session.
	inFlight atomic.Int64
}

func (s *Server) inferenceSessionNowTime() time.Time {
	if s.inferenceSessionNow != nil {
		return s.inferenceSessionNow()
	}
	return time.Now()
}

func (s *Server) effectiveInferenceSessionKeepAlive() time.Duration {
	if s.inferenceSessionKeepAlive > 0 {
		return s.inferenceSessionKeepAlive
	}
	return time.Duration(executorKeepAliveSeconds()) * time.Second
}

func (s *Server) recordInferenceSession(wrappedSessionID, modelKey string) {
	if wrappedSessionID == "" || modelKey == "" {
		return
	}
	sess := &inferenceSession{modelKey: modelKey}
	sess.lastUsedNanos.Store(s.inferenceSessionNowTime().UnixNano())
	s.inferenceSessions.Put(wrappedSessionID, sess)
}

func (s *Server) beginInferenceSessionTurn(modelKey, backendSessionID string) func(err error) {
	wrappedID := fmt.Sprintf("%s:%s", modelKey, backendSessionID)
	sess, ok := s.inferenceSessions.Get(wrappedID)
	if !ok {
		sess = &inferenceSession{modelKey: modelKey}
		s.inferenceSessions.Put(wrappedID, sess)
	}
	sess.inFlight.Add(1)
	sess.lastUsedNanos.Store(s.inferenceSessionNowTime().UnixNano())
	return func(err error) {
		sess.lastUsedNanos.Store(s.inferenceSessionNowTime().UnixNano())
		sess.inFlight.Add(-1)
		if err != nil && status.Code(err) == codes.NotFound {
			s.inferenceSessions.Delete(wrappedID)
		}
	}
}

func (s *Server) forgetInferenceSessions(modelKey string) {
	if modelKey == "" {
		return
	}
	s.inferenceSessions.DeleteFunc(func(_ string, sess *inferenceSession) bool {
		return sess.modelKey == modelKey && sess.inFlight.Load() == 0
	})
}

func (s *Server) snapshotInferenceSessions() (int32, int32, map[string]int32, map[string]int32) {
	now := s.inferenceSessionNowTime()
	keepAlive := s.effectiveInferenceSessionKeepAlive()
	byKeySessions := make(map[string]int32)
	byKeyInFlight := make(map[string]int32)
	var totalSessions, totalInFlight int32
	var expired []string

	s.inferenceSessions.Range(func(id string, sess *inferenceSession) bool {
		inFlight := sess.inFlight.Load()
		lastUsed := time.Unix(0, sess.lastUsedNanos.Load())
		if inFlight <= 0 && keepAlive > 0 && !now.Before(lastUsed.Add(keepAlive)) {
			expired = append(expired, id)
			return true
		}
		totalSessions++
		byKeySessions[sess.modelKey]++
		if inFlight > 0 {
			totalInFlight += int32(inFlight)
			byKeyInFlight[sess.modelKey] += int32(inFlight)
		}
		return true
	})
	for _, id := range expired {
		s.inferenceSessions.DeleteFunc(func(k string, sess *inferenceSession) bool {
			if k != id || sess.inFlight.Load() > 0 {
				return false
			}
			lastUsed := time.Unix(0, sess.lastUsedNanos.Load())
			return !now.Before(lastUsed.Add(keepAlive))
		})
	}
	return totalSessions, totalInFlight, byKeySessions, byKeyInFlight
}

func (s *Server) countActiveWorkerSessions() int32 {
	now := s.workerSessionNowTime()
	var count int32
	s.workerSessions.Range(func(_ string, sess *workerSession) bool {
		keepAlive := sess.keepAlive
		if keepAlive <= 0 {
			keepAlive = s.effectiveWorkerSessionKeepAlive()
		}
		if now.Before(sess.lastUsed().Add(keepAlive)) {
			count++
		}
		return true
	})
	return count
}

func cloneBoolPtr(v *bool) *bool {
	if v == nil {
		return nil
	}
	return proto.Bool(*v)
}

// GetGenerationStatus returns a read-only rollout snapshot of this router
// generation's active/loading models and open inference and TensorWorker
// session counts without performing Kubernetes or modelstore I/O.
func (s *Server) GetGenerationStatus(_ context.Context, _ *pb.GetGenerationStatusRequest) (*pb.GetGenerationStatusResponse, error) {
	totalInf, totalInFlight, byKeySessions, byKeyInFlight := s.snapshotInferenceSessions()
	activeWorker := s.countActiveWorkerSessions()

	seen := make(map[string]struct{})
	var models []*pb.GenerationModelStatus

	s.mu.RLock()
	keyModelSnap := make(map[string]modelRef, len(s.keyModel))
	for k, ref := range s.keyModel {
		keyModelSnap[k] = ref
	}
	extEndpoints := make(map[string]string, len(s.modelEndpoint))
	for k, ep := range s.modelEndpoint {
		extEndpoints[k] = ep
	}
	extStanding := make(map[string]modelState, len(s.models))
	for k, st := range s.models {
		extStanding[k] = st
	}
	s.mu.RUnlock()

	if s.reconciler != nil {
		for _, snap := range s.reconciler.Snapshot() {
			seen[snap.Key] = struct{}{}
			ref := keyModelSnap[snap.Key]
			model := snap.Model
			if model == "" {
				model = ref.Model
			}
			commit := snap.Commit
			if commit == "" {
				commit = ref.Commit
			}
			artifact := snap.Artifact
			if artifact == "" {
				artifact = ref.Artifact
			}
			phase := instancePhaseProto(snap.Status.Phase)
			var lastErr string
			if snap.Status.LastError != nil {
				lastErr = snap.Status.LastError.Error()
			}
			models = append(models, &pb.GenerationModelStatus{
				Model:                     model,
				Revision:                  snap.Revision,
				Commit:                    commit,
				Artifact:                  artifact,
				Key:                       snap.Key,
				Phase:                     phase,
				Ready:                     snap.Status.Phase == InstancePhasePassed,
				ServingFallback:           snap.Status.ServingFallback,
				Compiling:                 snap.Status.CompilingArtifact || snap.Status.CompilingPackages || strings.HasPrefix(snap.Key, warmKeyPrefix),
				ActiveInferenceSessions:   byKeySessions[snap.Key],
				InFlightInferenceRequests: byKeyInFlight[snap.Key],
				LastError:                 lastErr,
			})
		}
	}

	for key := range extEndpoints {
		if _, ok := seen[key]; ok {
			continue
		}
		ref := keyModelSnap[key]
		st := extStanding[key]
		phase := pb.InstancePhase_INSTANCE_PHASE_LOADING
		switch st.standing {
		case standingPassed:
			phase = pb.InstancePhase_INSTANCE_PHASE_PASSED
		case standingRefused:
			phase = pb.InstancePhase_INSTANCE_PHASE_REFUSED
		}
		var lastErr string
		if st.err != nil {
			lastErr = st.err.Error()
		}
		models = append(models, &pb.GenerationModelStatus{
			Model:                     ref.Model,
			Commit:                    ref.Commit,
			Artifact:                  ref.Artifact,
			Key:                       key,
			Phase:                     phase,
			Ready:                     phase == pb.InstancePhase_INSTANCE_PHASE_PASSED,
			ActiveInferenceSessions:   byKeySessions[key],
			InFlightInferenceRequests: byKeyInFlight[key],
			LastError:                 lastErr,
		})
	}

	sort.Slice(models, func(i, j int) bool {
		if models[i].Model != models[j].Model {
			return models[i].Model < models[j].Model
		}
		if models[i].Revision != models[j].Revision {
			return models[i].Revision < models[j].Revision
		}
		return models[i].Key < models[j].Key
	})

	return &pb.GetGenerationStatusResponse{
		Generation:                s.Generation(),
		RuntimeImage:              s.runtimeImage(),
		Models:                    models,
		ActiveInferenceSessions:   totalInf,
		InFlightInferenceRequests: totalInFlight,
		ActiveWorkerSessions:      activeWorker,
	}, nil
}

// WarmModel starts compiling (when needed) and loading a registered model on
// this generation without waiting for compilation or loading to finish.
func (s *Server) WarmModel(ctx context.Context, req *pb.WarmModelRequest) (*pb.WarmModelResponse, error) {
	model := strings.TrimSpace(req.GetModel())
	if model == "" {
		return nil, status.Error(codes.InvalidArgument, "model is required")
	}
	if s.weightStore == nil {
		return nil, status.Error(codes.FailedPrecondition, "models by name need modelstore")
	}
	revision := strings.TrimSpace(req.GetRevision())
	if revision == "" {
		revision = "main"
	}

	commit, err := s.weightStore.ResolveCommit(ctx, model, revision)
	if err != nil {
		if stderrors.Is(err, weightstore.ErrNotFound) {
			return nil, status.Errorf(codes.FailedPrecondition, "%s@%s is not registered: call RegisterModel", model, revision)
		}
		return nil, status.Errorf(codes.Unavailable, "%v", err)
	}

	repo := weightstore.ArtifactRepository(model)
	runtimeImg := s.runtimeImage()
	tag := artifactTag(commit, runtimeImg)
	artifact := repo + ":" + tag
	warmKey := warmKeyPrefix + tag

	s.mu.RLock()
	hasExternal := len(s.externalExecutors) > 0
	s.mu.RUnlock()
	if hasExternal {
		s.mu.RLock()
		key, known := s.loadedTags[tag]
		_, hasEP := s.modelEndpoint[key]
		st := s.models[key]
		s.mu.RUnlock()
		if known && hasEP && st.standing == standingPassed {
			return &pb.WarmModelResponse{
				Model:    model,
				Revision: revision,
				Commit:   commit,
				Artifact: artifact,
				Key:      key,
				Phase:    pb.InstancePhase_INSTANCE_PHASE_PASSED,
				Ready:    true,
			}, nil
		}
		return nil, status.Error(codes.FailedPrecondition, "pre-warming is not supported with external executors")
	}

	if activeKey, prev, ok := s.activeLoadedInstance(tag); ok && s.instanceRuntimeImage(&prev) == runtimeImg {
		s.reconciler.Touch(activeKey)
		st := s.reconciler.Status(activeKey)
		if st.Phase == InstancePhaseFailed || st.Phase == InstancePhaseNotLoaded {
			s.reconciler.Enqueue(activeKey)
		}
		if st.Phase == "" {
			st.Phase = InstancePhaseNotLoaded
		}
		return &pb.WarmModelResponse{
			Model:     model,
			Revision:  revision,
			Commit:    commit,
			Artifact:  artifact,
			Key:       activeKey,
			Phase:     instancePhaseProto(st.Phase),
			Ready:     st.Phase == InstancePhasePassed,
			Compiling: st.CompilingPackages,
		}, nil
	}

	exists, err := s.weightStore.ManifestExists(ctx, repo, tag)
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "%v", err)
	}
	if !exists {
		inProgress, compileErr := s.ensureCompileJobForRuntime(ctx, model, revision, commit, repo, tag, runtimeImg)
		if compileErr != nil {
			return nil, compileErr
		}
		if !inProgress {
			exists, err = s.weightStore.ManifestExists(ctx, repo, tag)
			if err != nil {
				return nil, status.Errorf(codes.Unavailable, "%v", err)
			}
		}
		if !exists {
			s.reconciler.SetDesired(InstanceDesired{
				Key:           warmKey,
				Model:         model,
				Revision:      revision,
				Commit:        commit,
				Artifact:      artifact,
				RuntimeImage:  runtimeImg,
				AllowFallback: cloneBoolPtr(req.AllowFallback),
				ByName:        true,
			})
			return &pb.WarmModelResponse{
				Model:     model,
				Revision:  revision,
				Commit:    commit,
				Artifact:  artifact,
				Key:       warmKey,
				Phase:     pb.InstancePhase_INSTANCE_PHASE_LOADING,
				Ready:     false,
				Compiling: true,
			}, nil
		}
	}

	key, err := s.promoteWarmArtifact(ctx, model, revision, commit, repo, tag, runtimeImg, req.AllowFallback, warmKey)
	if err != nil {
		return nil, err
	}
	st := s.reconciler.Status(key)
	if st.Phase == "" {
		st.Phase = InstancePhaseNotLoaded
	}
	return &pb.WarmModelResponse{
		Model:     model,
		Revision:  revision,
		Commit:    commit,
		Artifact:  artifact,
		Key:       key,
		Phase:     instancePhaseProto(st.Phase),
		Ready:     st.Phase == InstancePhasePassed,
		Compiling: st.CompilingPackages,
	}, nil
}

// promoteWarmArtifact fetches a compiled artifact from modelstore, registers
// its real desired instance in ModelReconciler, and removes any pending warm
// placeholder key.
func (s *Server) promoteWarmArtifact(ctx context.Context, model, revision, commit, repo, tag, runtimeImg string, allowFallback *bool, warmKey string) (string, error) {
	hints, err := s.getPlan(ctx, model)
	if err != nil {
		return "", err
	}
	gf, err := s.getGolden(ctx, model)
	if err != nil {
		return "", err
	}
	loadReq, err := s.fetchArtifactFiles(ctx, repo, tag, hints)
	if err != nil {
		return "", err
	}
	if allowFallback != nil {
		loadReq.AllowFallback = proto.Bool(*allowFallback)
	}
	artifact := repo + ":" + tag
	key := artifactKey(loadReq.ManifestJson)
	s.mu.Lock()
	s.loadedTags[tag] = key
	s.keyModel[key] = modelRef{Model: model, Commit: commit, Artifact: artifact}
	s.mu.Unlock()

	s.reconciler.SetDesired(InstanceDesired{
		Key:          key,
		Model:        model,
		Revision:     revision,
		Commit:       commit,
		Artifact:     artifact,
		RuntimeImage: runtimeImg,
		Request:      loadReq,
		Golden:       gf,
		ByName:       true,
	})
	s.reconciler.deleteWarmPlaceholder(warmKey)
	return key, nil
}
