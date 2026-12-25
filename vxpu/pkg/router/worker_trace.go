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
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/fileutil"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

const maxTraceTokenLen = 48

var functionTraceJSONOptions = protojson.MarshalOptions{
	Multiline:     true,
	Indent:        "  ",
	UseProtoNames: true,
}

type capturedFunctionTrace struct {
	// mu serializes read-modify-write updates to path.
	mu sync.Mutex
	// path is the destination protojson file path for this function artifact.
	path string
}

type functionTraceCapture struct {
	// dir is the output directory where protojson artifacts are written.
	dir string
	// mu guards sessions map lookups, insertions, and deletions.
	mu sync.Mutex
	// sessions maps each active session ID to its captured function paths keyed by handle.
	sessions map[string]map[uint64]*capturedFunctionTrace
}

func newFunctionTraceCapture(dir string) *functionTraceCapture {
	trimmed := strings.TrimSpace(dir)
	if trimmed == "" {
		return nil
	}
	return &functionTraceCapture{
		dir:      trimmed,
		sessions: make(map[string]map[uint64]*capturedFunctionTrace),
	}
}

// UseFunctionTraceDir configures the directory where the router writes opt-in
// FunctionTraceArtifact protojson files for DefineFunction opstreams and
// observed GetSessionStats timings. Passing an empty string disables capture.
func (s *Server) UseFunctionTraceDir(dir string) {
	s.functionTracer.Store(newFunctionTraceCapture(dir))
}

func (c *functionTraceCapture) recordDefine(ctx context.Context, artifact *pb.FunctionTraceArtifact, isLive func() bool) {
	sessionID := artifact.GetSessionId()
	handle := artifact.GetFunctionHandle()
	path := c.artifactPath(sessionID, handle, artifact.GetName())
	if err := c.writeArtifact(path, artifact); err != nil {
		klog.FromContext(ctx).Error(err, "writing DefineFunction trace artifact", "session_id", sessionID, "function_handle", handle, "path", path)
		return
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if isLive != nil && !isLive() {
		return
	}
	byHandle, ok := c.sessions[sessionID]
	if !ok {
		byHandle = make(map[uint64]*capturedFunctionTrace)
		c.sessions[sessionID] = byHandle
	}
	byHandle[handle] = &capturedFunctionTrace{path: path}
}

func (c *functionTraceCapture) recordSessionStats(ctx context.Context, sessionID string, resp *pb.GetSessionStatsResponse, now time.Time) {
	if resp == nil || len(resp.GetFunctions()) == 0 {
		return
	}

	type statsUpdate struct {
		entry *capturedFunctionTrace
		stats *pb.FunctionStatsInfo
	}

	c.mu.Lock()
	byHandle := c.sessions[sessionID]
	if len(byHandle) == 0 {
		c.mu.Unlock()
		return
	}
	updates := make([]statsUpdate, 0, len(resp.GetFunctions()))
	for _, fnStats := range resp.GetFunctions() {
		if entry, ok := byHandle[fnStats.GetHandle()]; ok {
			updates = append(updates, statsUpdate{entry: entry, stats: fnStats})
		}
	}
	c.mu.Unlock()

	if len(updates) == 0 {
		return
	}
	stamp := now.UTC().Format(time.RFC3339Nano)
	device := resp.GetDevice()
	log := klog.FromContext(ctx)
	for _, upd := range updates {
		if err := c.updateArtifactStats(ctx, upd.entry, upd.stats, device, stamp); err != nil {
			log.Error(err, "updating DefineFunction trace artifact with session stats", "session_id", sessionID, "function_handle", upd.stats.GetHandle(), "path", upd.entry.path)
		}
	}
}

func (c *functionTraceCapture) updateArtifactStats(
	ctx context.Context,
	entry *capturedFunctionTrace,
	stats *pb.FunctionStatsInfo,
	device string,
	stamp string,
) error {
	entry.mu.Lock()
	defer entry.mu.Unlock()

	data, err := os.ReadFile(entry.path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			klog.FromContext(ctx).V(2).Info("Skipping stats update for removed DefineFunction trace artifact", "path", entry.path)
			return nil
		}
		return fmt.Errorf("reading trace artifact %s: %w", entry.path, err)
	}
	var artifact pb.FunctionTraceArtifact
	if err := protojson.Unmarshal(data, &artifact); err != nil {
		return fmt.Errorf("unmarshaling trace artifact %s: %w", entry.path, err)
	}
	artifact.Stats = proto.CloneOf(stats)
	artifact.StatsUpdatedAt = stamp
	if artifact.Device == "" && device != "" {
		artifact.Device = device
	}
	return c.writeArtifact(entry.path, &artifact)
}

func (c *functionTraceCapture) hasSession(sessionID string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.sessions[sessionID]) > 0
}

func (c *functionTraceCapture) releaseSession(sessionID string) {
	c.mu.Lock()
	delete(c.sessions, sessionID)
	c.mu.Unlock()
}

func (c *functionTraceCapture) releaseSessionPrefix(prefix string) {
	if prefix == "" {
		return
	}
	c.mu.Lock()
	for sid := range c.sessions {
		if strings.HasPrefix(sid, prefix) {
			delete(c.sessions, sid)
		}
	}
	c.mu.Unlock()
}

func (c *functionTraceCapture) writeArtifact(path string, artifact *pb.FunctionTraceArtifact) error {
	if err := os.MkdirAll(c.dir, 0o755); err != nil {
		return fmt.Errorf("creating trace directory %s: %w", c.dir, err)
	}
	data, err := functionTraceJSONOptions.Marshal(artifact)
	if err != nil {
		return fmt.Errorf("marshaling FunctionTraceArtifact: %w", err)
	}
	data = append(data, '\n')
	if err := fileutil.WriteAtomic(path, data, 0o644); err != nil {
		return fmt.Errorf("writing trace artifact %s: %w", path, err)
	}
	return nil
}

func (c *functionTraceCapture) artifactPath(sessionID string, handle uint64, name string) string {
	sessPart, modified := sanitizeTraceToken(sessionID, maxTraceTokenLen)
	if modified {
		sum := sha256.Sum256([]byte(sessionID))
		sessPart = fmt.Sprintf("%s_%x", sessPart, sum[:4])
	}
	base := fmt.Sprintf("%s_fn%d", sessPart, handle)
	if trimmed := strings.TrimSpace(name); trimmed != "" {
		namePart, _ := sanitizeTraceToken(trimmed, maxTraceTokenLen)
		base = fmt.Sprintf("%s_%s", base, namePart)
	}
	return filepath.Join(c.dir, base+".json")
}

func sanitizeTraceToken(raw string, maxLen int) (string, bool) {
	var b strings.Builder
	modified := false
	for _, r := range raw {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			if b.Len() < maxLen {
				b.WriteRune(r)
			} else {
				modified = true
			}
			continue
		}
		if b.Len() < maxLen {
			b.WriteByte('_')
		}
		modified = true
	}
	cleaned := strings.Trim(b.String(), "_")
	if cleaned == "" {
		return "unknown", true
	}
	if cleaned != raw {
		modified = true
	}
	return cleaned, modified
}

func (s *Server) recordDefineFunctionTrace(
	ctx context.Context,
	tracer *functionTraceCapture,
	sessionID string,
	rs resolvedWorkerSession,
	preReq *pb.DefineFunctionRequest,
	postReq *pb.DefineFunctionRequest,
	rewrites []*pb.FunctionRewriteRuleInfo,
	resp *pb.DefineFunctionResponse,
) {
	preClone := proto.CloneOf(preReq)
	postClone := proto.CloneOf(postReq)
	postClone.SessionId = sessionID

	artifact := &pb.FunctionTraceArtifact{
		SessionId:        sessionID,
		FunctionHandle:   resp.GetHandle(),
		Name:             preReq.GetName(),
		Device:           rs.device,
		Hardware:         s.resolveTraceHardware(ctx, rs),
		DeviceProperties: proto.CloneOf(rs.deviceProperties),
		Compile:          preReq.GetCompile(),
		CompileMode:      preReq.GetCompileMode(),
		PreRewrite:       preClone,
		PostRewrite:      postClone,
		Rewrites:         rewrites,
		CapturedAt:       s.workerSessionNowTime().UTC().Format(time.RFC3339Nano),
	}
	tracer.recordDefine(ctx, artifact, func() bool {
		return s.isTraceSessionLive(sessionID, rs)
	})
}

func (s *Server) isTraceSessionLive(sessionID string, rs resolvedWorkerSession) bool {
	if rs.isServingSession {
		s.mu.RLock()
		ids := s.instanceMetrics[rs.servingModelKey].recentSessionIDs
		live := slices.Contains(ids, rs.backendSessionID)
		s.mu.RUnlock()
		return live
	}
	_, ok := s.workerSessions.Get(sessionID)
	return ok
}

func (s *Server) resolveTraceHardware(ctx context.Context, rs resolvedWorkerSession) string {
	if name := strings.TrimSpace(rs.deviceProperties.GetName()); name != "" {
		return name
	}
	if rs.endpoint != "" {
		s.mu.RLock()
		info, ok := s.executors[rs.endpoint]
		s.mu.RUnlock()
		if ok {
			mk, err := executorMachineKind(&info)
			if err != nil {
				klog.FromContext(ctx).V(2).Info("Unable to derive trace hardware label from executor", "endpoint", rs.endpoint, "err", err)
			} else if trimmed := strings.TrimSpace(mk); trimmed != "" {
				return trimmed
			}
		}
	}
	if strings.TrimSpace(rs.device) != "" && kernelplan.NormalizeDeviceType(rs.device) == "cpu" {
		return ""
	}
	return strings.TrimSpace(s.accelerator)
}

func (s *Server) captureSessionStatsBeforeClose(ctx context.Context, sessionID string, client pb.TensorWorkerClient) {
	tracer := s.functionTracer.Load()
	if tracer == nil || !tracer.hasSession(sessionID) || ctx.Err() != nil {
		return
	}
	statsCtx, cancel := context.WithTimeout(ctx, workerDiagnosticTimeout)
	defer cancel()
	resp, err := client.GetSessionStats(statsCtx, &pb.GetSessionStatsRequest{SessionId: sessionID})
	if err != nil {
		klog.FromContext(ctx).V(1).Info("Skipping final trace stats capture before session close", "session_id", sessionID, "err", err)
		return
	}
	s.observeSessionPlanHealth(sessionID, resp.GetFunctions())
	s.annotateFunctionPlanStats(sessionID, resp.GetFunctions())
	tracer.recordSessionStats(ctx, sessionID, resp, s.workerSessionNowTime())
}
