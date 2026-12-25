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
	"bytes"
	"cmp"
	"context"
	_ "embed"
	stderrors "errors"
	"fmt"
	"html/template"
	"maps"
	"net/http"
	"net/url"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"
	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
)

//go:embed mgmtui/index.html
var mgmtIndexHTML string

func phaseLabel(p pb.InstancePhase) string {
	switch p {
	case pb.InstancePhase_INSTANCE_PHASE_NOT_LOADED:
		return "not loaded"
	case pb.InstancePhase_INSTANCE_PHASE_LOADING:
		return "loading"
	case pb.InstancePhase_INSTANCE_PHASE_CHECKING:
		return "checking"
	case pb.InstancePhase_INSTANCE_PHASE_PASSED:
		return "passed"
	case pb.InstancePhase_INSTANCE_PHASE_REFUSED:
		return "refused"
	case pb.InstancePhase_INSTANCE_PHASE_FAILED:
		return "failed"
	default:
		return "unknown"
	}
}

func phaseClass(p pb.InstancePhase) string {
	switch p {
	case pb.InstancePhase_INSTANCE_PHASE_PASSED:
		return "phase-passed"
	case pb.InstancePhase_INSTANCE_PHASE_LOADING, pb.InstancePhase_INSTANCE_PHASE_CHECKING:
		return "phase-active"
	case pb.InstancePhase_INSTANCE_PHASE_REFUSED:
		return "phase-refused"
	case pb.InstancePhase_INSTANCE_PHASE_FAILED:
		return "phase-failed"
	default:
		return "phase-idle"
	}
}

func formatMiB(b int64) string {
	if b <= 0 {
		return "0 MiB"
	}
	return fmt.Sprintf("%.1f MiB", float64(b)/(1024*1024))
}

func formatBytesHuman(b int64) string {
	switch {
	case b <= 0:
		return "0 B"
	case b < 1024:
		return fmt.Sprintf("%d B", b)
	case b < 1024*1024:
		return fmt.Sprintf("%.1f KiB", float64(b)/1024)
	case b < 1024*1024*1024:
		return fmt.Sprintf("%.1f MiB", float64(b)/(1024*1024))
	default:
		return fmt.Sprintf("%.2f GiB", float64(b)/(1024*1024*1024))
	}
}

func memoryTierLabel(tier pb.MemoryTier) string {
	switch tier {
	case pb.MemoryTier_MEMORY_TIER_DEVICE:
		return "Device"
	case pb.MemoryTier_MEMORY_TIER_HOST:
		return "Host RAM"
	case pb.MemoryTier_MEMORY_TIER_DISK:
		return "Local Disk"
	case pb.MemoryTier_MEMORY_TIER_BLOB:
		return "Shared Blobs"
	case pb.MemoryTier_MEMORY_TIER_DROPPED:
		return "Dropped Lineage"
	default:
		return "Unknown"
	}
}

func workerDeviceCategory(device string) string {
	dev := strings.ToLower(strings.TrimSpace(device))
	switch {
	case strings.HasPrefix(dev, "cuda"):
		return "cuda"
	case strings.HasPrefix(dev, "xla"), strings.HasPrefix(dev, "tpu"):
		return "tpu"
	case strings.HasPrefix(dev, "mps"):
		return "mps"
	case strings.HasPrefix(dev, "cpu"):
		return "cpu"
	default:
		return ""
	}
}

var mgmtIndexTemplate = template.Must(template.New("mgmt-index").Funcs(template.FuncMap{
	"formatPhase":          phaseLabel,
	"phaseClass":           phaseClass,
	"shortHash":            shortHash,
	"shortSessionID":       shortSessionID,
	"pathEscape":           url.PathEscape,
	"formatBytesGB":        formatBytesGB,
	"formatBytesHuman":     formatBytesHuman,
	"formatNum":            formatCompactFloat,
	"formatBytesMiB":       formatMiB,
	"deviceBadgeLabel":     deviceBadgeLabel,
	"deviceBadgeClass":     deviceBadgeClass,
	"hardwareLabel":        hardwareSummaryLabel,
	"instanceDevice":       instanceDevice,
	"memoryTierLabel":      memoryTierLabel,
	"workerDeviceCategory": workerDeviceCategory,
	"sessionTiers":         formatSessionTiersSummary,
	"sessionFunctions":     formatSessionFunctionsSummary,
	"formatFloat": func(v float64, decimals int) string {
		return fmt.Sprintf(fmt.Sprintf("%%.%df", decimals), v)
	},
}).Parse(mgmtIndexHTML))

type mgmtIndexModel struct {
	// FleetModel is embedded so protobuf fields resolve directly in templates.
	*pb.FleetModel
	// ModelHref is the live or relative static link to the model detail page.
	ModelHref string
	// ModelJSONHref is the relative static link to model.json in static export mode.
	ModelJSONHref string
	// TotalBytes is DenseBytes + ExpertBytes, including estimate fallbacks in static snapshots.
	TotalBytes int64
	// DisplayActiveBytes is the active decode bytes per token, including fallbacks.
	DisplayActiveBytes int64
	// DisplayExecutorCount is the number of active executor instances serving this model.
	DisplayExecutorCount int
	// BestTokPerSec is the highest measured throughput from live traffic or benchmarks.
	BestTokPerSec float64
	// BestPerfSource describes where BestTokPerSec came from ("live" or "bench").
	BestPerfSource string
}

type mgmtIndexInstance struct {
	// FleetInstance is embedded so protobuf fields resolve directly in templates.
	*pb.FleetInstance
	// ModelHref is the live or relative static link to the instance's model detail page.
	ModelHref string
	// PlanHref is the live or relative static link to the instance EXPLAIN plan page.
	PlanHref string
	// PlanJSONHref is the relative static link to the instance ModelTree JSON snapshot.
	PlanJSONHref string
	// EstimatesHref is the live or relative static link to the hardware estimates page.
	EstimatesHref string
	// EstimatesJSONHref is the relative static link to the InstanceEstimates JSON snapshot.
	EstimatesJSONHref string
	// DisplayTokPerSec is the live or benchmark-matched decode throughput for this executor.
	DisplayTokPerSec float64
	// DisplayMsPerToken is the live or benchmark-matched decode latency for this executor.
	DisplayMsPerToken float64
	// DisplayPerfSource describes whether DisplayTokPerSec came from "live" or "bench".
	DisplayPerfSource string
}

type mgmtIndexBenchmark struct {
	// BenchmarkSummary is embedded so protobuf fields resolve directly in templates.
	*pb.BenchmarkSummary
	// ModelHref links the benchmarked model to its model detail page when available.
	ModelHref string
}

type mgmtFunctionHealthRow struct {
	// FunctionPlanHealth holds the evaluated roofline metrics and optional BADPLAN link.
	FunctionPlanHealth
	// Device is the target device or generic accelerator label for the session.
	Device string
	// CompileStatus is the lowercase compilation state reported by the worker.
	CompileStatus string
	// HasUtilization reports whether roofline utilization was computed from warm calls.
	HasUtilization bool
}

type mgmtIndexView struct {
	// Status is the RouterStatus protobuf payload.
	Status *pb.RouterStatus
	// Models lists each FleetModel paired with weight summaries, active executor counts, best measured tok/s, and links.
	Models []mgmtIndexModel
	// Instances lists each FleetInstance paired with its resolved HTML and JSON links and measured performance.
	Instances []mgmtIndexInstance
	// Static holds read-only snapshot metadata in static export mode, or nil in live mode.
	Static *pb.StaticSnapshotMetadata
	// Benchmarks lists measured benchmark summaries attached to a static snapshot.
	Benchmarks []mgmtIndexBenchmark
	// StatusJSONHref is the relative static link to status.json in static export mode.
	StatusJSONHref string
	// SnapshotJSONHref is the relative static link to snapshot.json in static export mode.
	SnapshotJSONHref string
	// FunctionHealth lists evaluated roofline health and optional BADPLAN links for active DefineFunctions.
	FunctionHealth []mgmtFunctionHealthRow
}

func renderMgmtIndexHTML(view mgmtIndexView) ([]byte, error) {
	var buf bytes.Buffer
	if err := mgmtIndexTemplate.Execute(&buf, view); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func liveMgmtIndexView(st *pb.RouterStatus) mgmtIndexView {
	slugByModel := make(map[string]string, len(st.GetModels()))
	models := make([]mgmtIndexModel, 0, len(st.GetModels()))
	for _, m := range st.GetModels() {
		slug := m.GetSlug()
		if slug == "" && m.GetModel() != "" {
			slug = ModelSlug(m.GetModel())
		}
		if m.GetModel() != "" && slug != "" {
			slugByModel[m.GetModel()] = slug
		}
		row := mgmtIndexModel{
			FleetModel:           m,
			TotalBytes:           m.GetDenseBytes() + m.GetExpertBytes(),
			DisplayActiveBytes:   m.GetActiveDecodeBytes(),
			DisplayExecutorCount: int(m.GetActiveExecutorCount()),
			BestTokPerSec:        m.GetBestMeasuredTokPerSec(),
		}
		if row.BestTokPerSec > 0 {
			row.BestPerfSource = "live"
		}
		if slug != "" {
			row.ModelHref = "/models/" + url.PathEscape(slug)
		}
		models = append(models, row)
	}

	instances := make([]mgmtIndexInstance, 0, len(st.GetInstances()))
	for _, inst := range st.GetInstances() {
		row := mgmtIndexInstance{
			FleetInstance:     inst,
			DisplayTokPerSec:  inst.GetMeasuredTokPerSec(),
			DisplayMsPerToken: inst.GetMeasuredMsPerToken(),
		}
		if row.DisplayTokPerSec > 0 {
			row.DisplayPerfSource = "live"
		}
		slug := inst.GetModelSlug()
		if slug == "" {
			slug = slugByModel[inst.GetModel()]
		}
		if slug != "" {
			row.ModelHref = "/models/" + url.PathEscape(slug)
		}
		escapedKey := url.PathEscape(inst.GetKey())
		if inst.GetHasPlan() {
			row.PlanHref = "/instances/" + escapedKey + "/plan"
		}
		if inst.GetHasEstimates() {
			row.EstimatesHref = "/instances/" + escapedKey + "/estimates"
		}
		instances = append(instances, row)
	}
	return mgmtIndexView{
		Status:    st,
		Models:    models,
		Instances: instances,
	}
}

func shortHash(h string) string {
	if len(h) > 12 {
		return h[:12]
	}
	return h
}

var (
	errInstanceNotFound     = stderrors.New("instance not found")
	errPlanUnavailable      = stderrors.New("instance has no execution plan")
	errEstimatesUnavailable = stderrors.New("instance has no artifact metadata for hardware estimates")
)

// ManagementHandler returns a read-only HTTP handler for the router management UI.
// It serves the Models, Active Executors & Tensor Workers home page at GET /
// (querying active workers concurrently with a bounded timeout when present),
// each model's detail page (with predicted and measured benchmarks) at
// GET /models/{slug}, per-hardware execution plans at
// GET /models/{slug}/plans/{machine}, each instance's EXPLAIN plan tree at
// GET /instances/{key}/plan, and per-instance catalog hardware estimates at
// GET /instances/{key}/estimates. Every URL returns HTML by default and
// protobuf JSON when requested with Accept: application/json.
func (s *Server) ManagementHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", s.handleMgmtIndex)
	mux.HandleFunc("GET /models/{slug}", s.handleMgmtModelDetail)
	mux.HandleFunc("GET /models/{slug}/plans/{machine}", s.handleMgmtModelHardwarePlan)
	mux.HandleFunc("GET /models/{slug}/plans/{machine}/{$}", s.handleMgmtModelHardwarePlan)
	mux.HandleFunc("GET /instances/{key}/plan", s.handleMgmtInstancePlan)
	mux.HandleFunc("GET /instances/{key}/estimates", s.handleMgmtInstanceEstimates)
	return mux
}

func (s *Server) handleMgmtIndex(w http.ResponseWriter, r *http.Request) {
	st := s.routerStatus(r.Context())
	if acceptsJSON(r) {
		writeProtoJSON(w, r, st)
		return
	}
	view := liveMgmtIndexView(st)
	view.FunctionHealth = s.collectSessionFunctionHealth(st.GetSessions())
	htmlBytes, err := renderMgmtIndexHTML(view)
	if err != nil {
		klog.FromContext(r.Context()).Error(err, "Failed to render management index page")
		http.Error(w, "failed to render management page", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if _, err := w.Write(htmlBytes); err != nil {
		klog.FromContext(r.Context()).V(2).Info("Failed to write management index response", "error", err)
	}
}

func formatCompileStatus(st pb.FunctionCompileStatus) string {
	if st == pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_UNSPECIFIED {
		return ""
	}
	return strings.ToLower(strings.TrimPrefix(st.String(), "FUNCTION_COMPILE_STATUS_"))
}

func (s *Server) collectSessionFunctionHealth(sessions []*pb.SessionFunctionStats) []mgmtFunctionHealthRow {
	var rows []mgmtFunctionHealthRow
	for _, sess := range sessions {
		if sess == nil || sess.GetStatsUnavailable() {
			continue
		}
		for _, fn := range sess.GetFunctions() {
			if fn == nil {
				continue
			}
			plan, ok := s.functionPlans.Get(functionPlanKey{sessionID: sess.GetSessionId(), handle: fn.GetHandle()})
			if !ok && fn.GetCompileStatus() != pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK {
				continue
			}
			h := EvaluateFunctionPlanHealth(plan, fn)
			if h.BackoffReason == "" {
				if active, reason := s.planFeedback.activeBackoff(plan.FeedbackKey); active {
					h.BackoffReason = reason
				}
			}
			if h.Name == "" {
				h.Name = fmt.Sprintf("#%d", fn.GetHandle())
			}
			rows = append(rows, mgmtFunctionHealthRow{
				FunctionPlanHealth: h,
				Device:             cmp.Or(sess.GetDevice(), plan.Accelerator),
				CompileStatus:      formatCompileStatus(fn.GetCompileStatus()),
				HasUtilization:     h.PredictedMinMs > 0 && h.ActualWarmMs > 0 && fn.GetWarmCallCount() > 0,
			})
		}
	}
	return rows
}

func (s *Server) handleMgmtInstancePlan(w http.ResponseWriter, r *http.Request) {
	key := r.PathValue("key")
	tree, err := s.InstanceModelTree(key)
	if err != nil {
		if stderrors.Is(err, errInstanceNotFound) || stderrors.Is(err, errPlanUnavailable) {
			http.Error(w, err.Error(), http.StatusNotFound)
			return
		}
		klog.FromContext(r.Context()).Error(err, "Failed to build instance plan tree", "key", key)
		http.Error(w, fmt.Sprintf("failed to build instance plan tree: %v", err), http.StatusInternalServerError)
		return
	}
	if acceptsJSON(r) {
		writeProtoJSON(w, r, tree)
		return
	}
	opts := kernelplan.TreeHTMLOptions{FleetHref: "/"}
	if s.reconciler != nil {
		if data, ok := s.reconciler.InstancePlan(key); ok && data.ManifestJSON != "" && data.BindingJSON != "" {
			opts.EstimatesHref = "/instances/" + url.PathEscape(key) + "/estimates"
		}
	}
	if modelName := s.liveInstanceModelName(key); modelName != "" {
		opts.ModelHref = "/models/" + url.PathEscape(s.liveModelSlug(r.Context(), modelName))
	}
	htmlBytes, err := kernelplan.RenderTreeHTMLWithOptions(tree, opts)
	if err != nil {
		klog.FromContext(r.Context()).Error(err, "Failed to render instance plan tree HTML", "key", key)
		http.Error(w, "failed to render plan tree", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if _, err := w.Write(htmlBytes); err != nil {
		klog.FromContext(r.Context()).V(2).Info("Failed to write plan tree response", "key", key, "error", err)
	}
}

func (s *Server) liveInstanceModelName(key string) string {
	if s.reconciler != nil {
		if data, ok := s.reconciler.InstancePlan(key); ok && data.Model != "" {
			return data.Model
		}
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.keyModel[key].Model
}

func (s *Server) liveModelSlug(ctx context.Context, modelName string) string {
	for _, m := range s.fleetStatus(ctx).GetModels() {
		if m.GetModel() == modelName && m.GetSlug() != "" {
			return m.GetSlug()
		}
	}
	return ModelSlug(modelName)
}

// serverMgmtSnapshot holds point-in-time copies of the Server maps needed to
// render the management landing page without holding Server.mu.
type serverMgmtSnapshot struct {
	// registered holds the latest model reference recorded by RegisterModel per model name.
	registered map[string]modelRef
	// keyModel maps each model key to its named model reference.
	keyModel map[string]modelRef
	// executors maps each executor runtime endpoint to its probed hardware and catalog machine.
	executors map[string]executorInfo
	// extModels records verification standing for external executor models.
	extModels map[string]modelState
	// extEndpoints maps each external model key to its executor endpoint.
	extEndpoints map[string]string
	// metrics holds live per-instance decode latency and throughput observations.
	metrics map[string]instanceLiveMetrics
}

func (s *Server) snapshotMgmtState() serverMgmtSnapshot {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return serverMgmtSnapshot{
		registered:   maps.Clone(s.registeredModels),
		keyModel:     maps.Clone(s.keyModel),
		executors:    maps.Clone(s.executors),
		extModels:    maps.Clone(s.models),
		extEndpoints: maps.Clone(s.modelEndpoint),
		metrics:      maps.Clone(s.instanceMetrics),
	}
}

func (snap *serverMgmtSnapshot) hardwareInfo(ctx context.Context, endpoint string) (string, string, string, string) {
	if endpoint == "" {
		return "", "", "", ""
	}
	info, ok := snap.executors[endpoint]
	if !ok {
		return "", "", "", ""
	}
	var machineName, accelerator, device string
	m := info.Machine
	if m == nil && info.Probe != nil {
		m = machines.Match(info.Probe)
	}
	if m != nil {
		machineName = m.Name
		accelerator = catalogMachineAccelerator(m)
		device = m.AcceleratorDevice()
	} else if info.Probe != nil {
		accelerator = probeAccelerator(info.Probe)
		device = probeDevice(info.Probe)
	}
	mk, err := executorMachineKind(&info)
	if err != nil {
		klog.FromContext(ctx).V(2).Info("Executor machine kind unavailable", "endpoint", endpoint, "error", err)
		return machineName, accelerator, "", device
	}
	if device == "" {
		device = deviceFromMachineKind(mk)
	}
	return machineName, accelerator, mk, device
}

func catalogMachineAccelerator(m *machines.Machine) string {
	if m.GPU != nil && m.GPUCount > 0 {
		return fmt.Sprintf("%dx %s", m.GPUCount, m.GPU.Name)
	}
	if m.CPU.Model == "" {
		return ""
	}
	if m.CPU.Threads > 0 {
		return fmt.Sprintf("%d vCPU %s", m.CPU.Threads, m.CPU.Model)
	}
	return m.CPU.Model
}

func probeAccelerator(p *pb.Probe) string {
	if gpu := strings.TrimSpace(p.GetGpu()); gpu != "" {
		cnt := max(p.GetGpuCount(), 1)
		return fmt.Sprintf("%dx %s", cnt, gpu)
	}
	return strings.TrimSpace(p.GetCpu())
}

func probeDevice(p *pb.Probe) string {
	if p == nil {
		return ""
	}
	if dev := strings.ToLower(strings.TrimSpace(p.GetDevice())); dev != "" {
		return dev
	}
	if p.GetGpuCount() > 0 || strings.TrimSpace(p.GetGpu()) != "" {
		gpu := strings.ToLower(p.GetGpu())
		if strings.Contains(gpu, "tpu") {
			return "tpu"
		}
		if strings.Contains(gpu, "apple") || strings.Contains(gpu, "mps") || strings.Contains(gpu, "m4 pro") {
			return "mps"
		}
		return "cuda"
	}
	if strings.TrimSpace(p.GetCpu()) != "" || p.GetCpuThreads() > 0 {
		return "cpu"
	}
	return ""
}

// RouterStatus returns a point-in-time read-only snapshot of registered and active
// models, physical executor instances, active TensorWorker pods, and active
// serving and interactive sessions. It never holds Server.mu across network or
// Kubernetes API calls and queries active workers and sessions concurrently
// with bounded timeouts.
func (s *Server) RouterStatus() *pb.RouterStatus {
	return s.routerStatus(context.Background())
}

func shortSessionID(id string) string {
	if prefix, suffix, ok := strings.Cut(id, ":"); ok {
		return shortHash(prefix) + ":" + shortHash(suffix)
	}
	return shortHash(id)
}

func (s *Server) fleetStatus(ctx context.Context) *pb.RouterStatus {
	var reconcilerSnaps []InstanceSnapshot
	if s.reconciler != nil {
		reconcilerSnaps = s.reconciler.Snapshot()
	}
	srvSnap := s.snapshotMgmtState()
	instances := buildFleetInstances(ctx, reconcilerSnaps, &srvSnap)
	models := buildFleetModels(&srvSnap, instances)
	s.populateFleetModelSummaries(ctx, models, instances)
	return &pb.RouterStatus{
		Models:    models,
		Instances: instances,
	}
}

func (s *Server) routerStatus(ctx context.Context) *pb.RouterStatus {
	st := s.fleetStatus(ctx)
	st.Workers = s.queryWorkerStatuses(ctx)
	st.Sessions = s.collectSessionStats(ctx, st.GetInstances())
	return st
}

const (
	// defaultSessionStatsTimeout bounds best-effort GetSessionStats probes for
	// management status and EXPLAIN ANALYZE views.
	defaultSessionStatsTimeout = 500 * time.Millisecond
	// maxConcurrentSessionStatsProbes caps concurrent GetSessionStats fan-out.
	maxConcurrentSessionStatsProbes = 8
)

type sessionStatsTarget struct {
	// sessionID is the display session identifier (routed "key:sid" for serving, or worker sid).
	sessionID string
	// backendSessionID is the raw session identifier sent to TensorWorker.GetSessionStats.
	backendSessionID string
	// workload identifies whether the session is "serving" or "interactive".
	workload string
	// model names the served model for serving sessions, or is empty for interactive sessions.
	model string
	// instanceKey identifies the backing physical instance for serving sessions.
	instanceKey string
	// endpoint is the backend executor or worker gRPC address (host:port).
	endpoint string
	// device is the fallback device label when GetSessionStats fails or omits it.
	device string
	// useWorkerConn dials through workerConn instead of executorConn for interactive workers.
	useWorkerConn bool
}

func (s *Server) collectSessionStats(ctx context.Context, instances []*pb.FleetInstance) []*pb.SessionFunctionStats {
	var targets []sessionStatsTarget
	for _, inst := range instances {
		if inst.GetPhase() != pb.InstancePhase_INSTANCE_PHASE_PASSED || inst.GetExecutor() == "" {
			continue
		}
		for _, sid := range s.instanceSessionIDs(inst.GetKey()) {
			targets = append(targets, sessionStatsTarget{
				sessionID:        fmt.Sprintf("%s:%s", inst.GetKey(), sid),
				backendSessionID: sid,
				workload:         "serving",
				model:            inst.GetModel(),
				instanceKey:      inst.GetKey(),
				endpoint:         inst.GetExecutor(),
				device:           inst.GetDevice(),
			})
		}
	}
	for sid, sess := range s.workerSessions.Snapshot() {
		if sess == nil || sess.endpoint == "" {
			continue
		}
		targets = append(targets, sessionStatsTarget{
			sessionID:        sid,
			backendSessionID: sid,
			workload:         "interactive",
			endpoint:         sess.endpoint,
			device:           sess.device,
			useWorkerConn:    true,
		})
	}
	if len(targets) == 0 {
		return nil
	}
	slices.SortFunc(targets, func(a, b sessionStatsTarget) int {
		return cmp.Or(
			cmp.Compare(workloadSortOrder(a.workload), workloadSortOrder(b.workload)),
			cmp.Compare(a.model, b.model),
			cmp.Compare(a.sessionID, b.sessionID),
		)
	})

	results := s.probeSessionTargets(ctx, targets)
	out := make([]*pb.SessionFunctionStats, 0, len(results))
	for _, item := range results {
		if item != nil {
			out = append(out, item)
		}
	}
	return out
}

func (s *Server) probeSessionTargets(ctx context.Context, targets []sessionStatsTarget) []*pb.SessionFunctionStats {
	results := make([]*pb.SessionFunctionStats, len(targets))
	sem := make(chan struct{}, maxConcurrentSessionStatsProbes)
	var wg sync.WaitGroup
	for i, target := range targets {
		wg.Add(1)
		sem <- struct{}{}
		go func(idx int, tgt sessionStatsTarget) {
			defer wg.Done()
			defer func() { <-sem }()
			results[idx] = s.fetchSessionFunctionStats(ctx, tgt)
		}(i, target)
	}
	wg.Wait()
	return results
}

func workloadSortOrder(workload string) int {
	if workload == "serving" {
		return 0
	}
	return 1
}

func sessionHasCalledFunctions(sess *pb.SessionFunctionStats) bool {
	if sess == nil || sess.GetStatsUnavailable() {
		return false
	}
	for _, fn := range sess.GetFunctions() {
		if fn.GetCallCount() > 0 {
			return true
		}
	}
	return false
}

// pickBestSessionStats selects the most recent available session (earliest in
// MRU-ordered candidates) that has recorded function calls, falling back to the
// most recent available live session when none have calls yet.
func pickBestSessionStats(candidates []*pb.SessionFunctionStats) *pb.SessionFunctionStats {
	var fallback *pb.SessionFunctionStats
	for _, sess := range candidates {
		if sess == nil || sess.GetStatsUnavailable() {
			continue
		}
		if sessionHasCalledFunctions(sess) {
			return sess
		}
		if fallback == nil {
			fallback = sess
		}
	}
	return fallback
}

func (s *Server) fetchInstanceSessionStats(ctx context.Context, inst *pb.FleetInstance) *pb.SessionFunctionStats {
	if inst == nil || inst.GetExecutor() == "" || inst.GetPhase() != pb.InstancePhase_INSTANCE_PHASE_PASSED {
		return nil
	}
	sids := s.instanceSessionIDs(inst.GetKey())
	if len(sids) == 0 {
		return nil
	}
	targets := make([]sessionStatsTarget, 0, len(sids))
	for _, sid := range sids {
		targets = append(targets, sessionStatsTarget{
			sessionID:        fmt.Sprintf("%s:%s", inst.GetKey(), sid),
			backendSessionID: sid,
			workload:         "serving",
			model:            inst.GetModel(),
			instanceKey:      inst.GetKey(),
			endpoint:         inst.GetExecutor(),
			device:           inst.GetDevice(),
		})
	}
	return pickBestSessionStats(s.probeSessionTargets(ctx, targets))
}

func findSessionStatsForInstance(st *pb.RouterStatus, instanceKey string, mruSIDs []string) *pb.SessionFunctionStats {
	if st == nil || instanceKey == "" {
		return nil
	}
	byID := make(map[string]*pb.SessionFunctionStats)
	var unmatched []*pb.SessionFunctionStats
	var firstUnavailable *pb.SessionFunctionStats
	for _, sess := range st.GetSessions() {
		if sess.GetInstanceKey() != instanceKey {
			continue
		}
		if sess.GetStatsUnavailable() {
			if firstUnavailable == nil {
				firstUnavailable = sess
			}
			continue
		}
		byID[sess.GetSessionId()] = sess
		unmatched = append(unmatched, sess)
	}
	if len(unmatched) == 0 {
		return firstUnavailable
	}
	ordered := make([]*pb.SessionFunctionStats, 0, len(unmatched))
	seen := make(map[string]bool, len(mruSIDs))
	for _, sid := range mruSIDs {
		routed := fmt.Sprintf("%s:%s", instanceKey, sid)
		if sess, ok := byID[routed]; ok {
			ordered = append(ordered, sess)
			seen[routed] = true
		}
	}
	for _, sess := range unmatched {
		if !seen[sess.GetSessionId()] {
			ordered = append(ordered, sess)
		}
	}
	return pickBestSessionStats(ordered)
}

func (s *Server) fetchSessionFunctionStats(ctx context.Context, target sessionStatsTarget) *pb.SessionFunctionStats {
	out := &pb.SessionFunctionStats{
		SessionId:   target.sessionID,
		Workload:    target.workload,
		Model:       target.model,
		InstanceKey: target.instanceKey,
		Endpoint:    target.endpoint,
		Device:      target.device,
	}
	probeCtx, cancel := context.WithTimeout(ctx, defaultSessionStatsTimeout)
	defer cancel()

	var (
		conn *grpc.ClientConn
		err  error
	)
	if target.useWorkerConn {
		conn, err = s.workerConn(target.endpoint)
	} else {
		conn, err = s.executorConn(target.endpoint)
	}
	if err != nil {
		klog.FromContext(ctx).V(2).Info("Session stats probe could not connect", "session_id", target.sessionID, "endpoint", target.endpoint, "error", err)
		out.StatsUnavailable = true
		return out
	}

	resp, err := pb.NewTensorWorkerClient(conn).GetSessionStats(probeCtx, &pb.GetSessionStatsRequest{
		SessionId: target.backendSessionID,
	})
	if err != nil {
		code := status.Code(err)
		if code == codes.NotFound {
			if target.workload == "serving" {
				s.removeInstanceSession(target.instanceKey, target.backendSessionID)
			}
			return nil
		}
		if code == codes.Unimplemented && target.workload == "serving" {
			return nil
		}
		klog.FromContext(ctx).V(2).Info("Session stats probe failed", "session_id", target.sessionID, "endpoint", target.endpoint, "code", code, "error", err)
		out.StatsUnavailable = true
		return out
	}
	if resp.GetDevice() != "" {
		out.Device = resp.GetDevice()
	}
	out.LiveTensors = resp.GetLiveTensors()
	out.LiveFunctions = resp.GetLiveFunctions()
	out.Tiers = resp.GetTiers()
	out.Functions = resp.GetFunctions()
	s.observeSessionPlanHealth(target.sessionID, out.GetFunctions())
	s.annotateFunctionPlanStats(target.sessionID, out.GetFunctions())
	sanitizeSessionFunctionStatsInPlace(out)
	return out
}

func (s *Server) populateFleetModelSummaries(ctx context.Context, models []*pb.FleetModel, instances []*pb.FleetInstance) {
	allNames := make([]string, 0, len(models)+len(instances))
	for _, m := range models {
		allNames = append(allNames, m.GetModel())
	}
	for _, inst := range instances {
		allNames = append(allNames, inst.GetModel())
	}
	slugs := assignModelSlugs(allNames)

	type modelStats struct {
		denseBytes  int64
		expertBytes int64
		activeBytes int64
		execCount   int32
		bestTokSec  float64
		instances   []*pb.FleetInstance
	}
	statsByModel := make(map[string]*modelStats, len(models))
	for _, inst := range instances {
		if inst.Model == "" {
			continue
		}
		inst.ModelSlug = slugs[inst.Model]
		ms, ok := statsByModel[inst.Model]
		if !ok {
			ms = &modelStats{}
			statsByModel[inst.Model] = ms
		}
		ms.execCount++
		ms.instances = append(ms.instances, inst)
		if inst.MeasuredTokPerSec > ms.bestTokSec {
			ms.bestTokSec = inst.MeasuredTokPerSec
		}
		if ms.denseBytes == 0 && ms.activeBytes == 0 && inst.HasEstimates {
			ms.denseBytes, ms.expertBytes, ms.activeBytes = s.artifactWeightSummaryForInstance(ctx, inst.Key, inst.Model)
		}
	}
	for _, m := range models {
		m.Slug = slugs[m.Model]
		if ms, ok := statsByModel[m.Model]; ok {
			m.DenseBytes = ms.denseBytes
			m.ExpertBytes = ms.expertBytes
			m.ActiveDecodeBytes = ms.activeBytes
			m.ActiveExecutorCount = ms.execCount
			m.BestMeasuredTokPerSec = ms.bestTokSec
			m.ActiveHardware = summarizeModelHardware(ms.instances, nil)
		}
	}
}

func (s *Server) artifactWeightSummaryForInstance(ctx context.Context, key, model string) (int64, int64, int64) {
	if s.reconciler == nil {
		return 0, 0, 0
	}
	data, ok := s.reconciler.InstancePlan(key)
	if !ok || data.ManifestJSON == "" || data.BindingJSON == "" {
		return 0, 0, 0
	}
	art, err := planner.ReadArtifact([]byte(data.ManifestJSON), []byte(data.BindingJSON))
	if err != nil {
		klog.FromContext(ctx).V(2).Info("Skipping model weight summary for unreadable artifact", "key", key, "model", model, "error", err)
		return 0, 0, 0
	}
	return planner.ArtifactWeightSummary(art)
}

func reconcilerFleetInstance(ctx context.Context, snap InstanceSnapshot, srv *serverMgmtSnapshot) *pb.FleetInstance {
	model := snap.Model
	artifact := ""
	if ref, ok := srv.keyModel[snap.Key]; ok {
		if model == "" {
			model = ref.Model
		}
		artifact = ref.Artifact
	}
	var lastErr string
	if snap.Status.LastError != nil {
		lastErr = snap.Status.LastError.Error()
	}
	var nextAttempt string
	if !snap.Status.NextAttempt.IsZero() {
		nextAttempt = snap.Status.NextAttempt.UTC().Format(time.RFC3339)
	}
	machineName, accelerator, machineKind, device := srv.hardwareInfo(ctx, snap.Endpoint)
	live := srv.metrics[snap.Key]
	msPerTok, tokPerSec := live.averageLatency()
	return &pb.FleetInstance{
		Key:                snap.Key,
		Model:              model,
		Artifact:           artifact,
		Phase:              instancePhaseProto(snap.Status.Phase),
		Executor:           snap.Endpoint,
		MachineKind:        machineKind,
		Machine:            machineName,
		Accelerator:        accelerator,
		Device:             device,
		Generation:         snap.Generation,
		ObservedGeneration: snap.Status.ObservedGeneration,
		PlanHash:           snap.Status.PlanHash,
		HasPlan:            snap.HasPlan,
		HasEstimates:       snap.HasEstimates,
		LastError:          lastErr,
		NextAttemptRfc3339: nextAttempt,
		MeasuredTokPerSec:  tokPerSec,
		MeasuredMsPerToken: msPerTok,
		RequestsServed:     live.requests,
		ServingFallback:    snap.Status.ServingFallback,
		TargetPlanHash:     snap.Status.TargetPlanHash,
	}
}

func buildFleetInstances(ctx context.Context, reconcilerSnaps []InstanceSnapshot, srv *serverMgmtSnapshot) []*pb.FleetInstance {
	instances := make([]*pb.FleetInstance, 0, len(reconcilerSnaps))
	seen := make(map[string]bool, len(reconcilerSnaps))
	for _, snap := range reconcilerSnaps {
		seen[snap.Key] = true
		instances = append(instances, reconcilerFleetInstance(ctx, snap, srv))
	}

	// Include external executor instances that do not yet run through the reconciler.
	extKeys := make(map[string]bool, len(srv.extModels)+len(srv.extEndpoints))
	for k := range srv.extModels {
		if !seen[k] {
			extKeys[k] = true
		}
	}
	for k := range srv.extEndpoints {
		if !seen[k] {
			extKeys[k] = true
		}
	}
	for key := range extKeys {
		ms := srv.extModels[key]
		ep := srv.extEndpoints[key]
		ref := srv.keyModel[key]
		var lastErr string
		if ms.err != nil {
			lastErr = ms.err.Error()
		}
		machineName, accelerator, machineKind, device := srv.hardwareInfo(ctx, ep)
		live := srv.metrics[key]
		msPerTok, tokPerSec := live.averageLatency()
		instances = append(instances, &pb.FleetInstance{
			Key:                key,
			Model:              ref.Model,
			Artifact:           ref.Artifact,
			Phase:              standingPhaseProto(ms.standing),
			Executor:           ep,
			MachineKind:        machineKind,
			Machine:            machineName,
			Accelerator:        accelerator,
			Device:             device,
			LastError:          lastErr,
			MeasuredTokPerSec:  tokPerSec,
			MeasuredMsPerToken: msPerTok,
			RequestsServed:     live.requests,
		})
	}

	sort.Slice(instances, func(i, j int) bool {
		if instances[i].Model != instances[j].Model {
			return instances[i].Model < instances[j].Model
		}
		return instances[i].Key < instances[j].Key
	})
	return instances
}

func buildFleetModels(srv *serverMgmtSnapshot, instances []*pb.FleetInstance) []*pb.FleetModel {
	type modelIdentity struct {
		model    string
		artifact string
	}
	modelSet := make(map[modelIdentity]*pb.FleetModel)
	addModel := func(model, commit, artifact string) {
		if model == "" {
			return
		}
		id := modelIdentity{model: model, artifact: artifact}
		existing, ok := modelSet[id]
		if !ok {
			modelSet[id] = &pb.FleetModel{
				Model:    model,
				Commit:   commit,
				Artifact: artifact,
			}
			return
		}
		if existing.Commit == "" && commit != "" {
			existing.Commit = commit
		}
	}
	for _, ref := range srv.registered {
		addModel(ref.Model, ref.Commit, ref.Artifact)
	}
	for _, ref := range srv.keyModel {
		addModel(ref.Model, ref.Commit, ref.Artifact)
	}
	// Also list active models loaded by artifact that have no catalog registration.
	activeModelNames := make(map[string]bool, len(modelSet))
	for id := range modelSet {
		activeModelNames[id.model] = true
	}
	for _, inst := range instances {
		if inst.Model != "" && !activeModelNames[inst.Model] {
			addModel(inst.Model, "", inst.Artifact)
			activeModelNames[inst.Model] = true
		}
	}
	models := make([]*pb.FleetModel, 0, len(modelSet))
	for _, m := range modelSet {
		models = append(models, m)
	}
	sort.Slice(models, func(i, j int) bool {
		if models[i].Model != models[j].Model {
			return models[i].Model < models[j].Model
		}
		if models[i].Artifact != models[j].Artifact {
			return models[i].Artifact < models[j].Artifact
		}
		return models[i].Commit < models[j].Commit
	})
	return models
}

// InstanceModelTree builds the EXPLAIN ModelTree for one physical instance
// tracked by the reconciler without performing network or Kubernetes API calls.
func (s *Server) InstanceModelTree(key string) (*planpb.ModelTree, error) {
	if s.reconciler == nil {
		return nil, errInstanceNotFound
	}
	data, ok := s.reconciler.InstancePlan(key)
	if !ok {
		return nil, errInstanceNotFound
	}
	if data.Plan == nil {
		return nil, errPlanUnavailable
	}

	modelName := data.Model
	if modelName == "" {
		s.mu.RLock()
		modelName = s.keyModel[key].Model
		s.mu.RUnlock()
	}
	if modelName == "" {
		modelName = key
	}

	graphBytes := data.DecodeGraph
	if data.Plan.GetSpeculation() != nil {
		graphBytes = data.VerifyGraph
	}
	var segments []*planpb.Segment
	if len(graphBytes) > 0 {
		var err error
		segments, err = kernelplan.ReadSegmentsFromBytes(graphBytes, []byte(data.ManifestJSON), []byte(data.BindingJSON))
		if err != nil {
			return nil, fmt.Errorf("read graph segments: %w", err)
		}
	} else {
		for _, seg := range kernelplan.PrimaryProgram(data.Plan).GetSegments() {
			if seg != nil {
				segments = append(segments, proto.CloneOf(seg))
			}
		}
	}

	tree := kernelplan.BuildModelTree(modelName, segments)
	if err := kernelplan.AttachPlan(tree, "", data.Plan, nil); err != nil {
		return nil, fmt.Errorf("attach plan: %w", err)
	}
	return tree, nil
}

func instancePhaseProto(p InstancePhase) pb.InstancePhase {
	switch p {
	case InstancePhaseNotLoaded:
		return pb.InstancePhase_INSTANCE_PHASE_NOT_LOADED
	case InstancePhaseLoading:
		return pb.InstancePhase_INSTANCE_PHASE_LOADING
	case InstancePhaseChecking:
		return pb.InstancePhase_INSTANCE_PHASE_CHECKING
	case InstancePhasePassed:
		return pb.InstancePhase_INSTANCE_PHASE_PASSED
	case InstancePhaseRefused:
		return pb.InstancePhase_INSTANCE_PHASE_REFUSED
	case InstancePhaseFailed:
		return pb.InstancePhase_INSTANCE_PHASE_FAILED
	default:
		return pb.InstancePhase_INSTANCE_PHASE_UNSPECIFIED
	}
}

func standingPhaseProto(st modelStanding) pb.InstancePhase {
	switch st {
	case standingPassed:
		return pb.InstancePhase_INSTANCE_PHASE_PASSED
	case standingRefused:
		return pb.InstancePhase_INSTANCE_PHASE_REFUSED
	default:
		return pb.InstancePhase_INSTANCE_PHASE_NOT_LOADED
	}
}

func acceptsJSON(r *http.Request) bool {
	for _, part := range strings.Split(r.Header.Get("Accept"), ",") {
		mediaType, _, _ := strings.Cut(part, ";")
		switch strings.ToLower(strings.TrimSpace(mediaType)) {
		case "text/html":
			return false
		case "application/json":
			return true
		}
	}
	return false
}

func marshalProtoJSON(msg proto.Message) ([]byte, error) {
	b, err := protojson.MarshalOptions{
		Multiline:     true,
		Indent:        "  ",
		UseProtoNames: true,
	}.Marshal(msg)
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

func writeProtoJSON(w http.ResponseWriter, r *http.Request, msg proto.Message) {
	b, err := marshalProtoJSON(msg)
	if err != nil {
		klog.FromContext(r.Context()).Error(err, "Failed to marshal management JSON response")
		http.Error(w, "failed to marshal JSON", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	if _, err := w.Write(b); err != nil {
		klog.FromContext(r.Context()).V(2).Info("Failed to write management JSON response", "error", err)
	}
}
