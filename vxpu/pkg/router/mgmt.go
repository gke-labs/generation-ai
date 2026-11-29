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
	_ "embed"
	stderrors "errors"
	"fmt"
	"html/template"
	"maps"
	"net/http"
	"net/url"
	"sort"
	"strings"
	"time"

	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"
	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

//go:embed mgmtui/common.css
var mgmtCommonCSS string

//go:embed mgmtui/index.html
var mgmtIndexHTML string

//go:embed mgmtui/model.html
var mgmtModelHTML string

var mgmtTemplateFuncs = template.FuncMap{
	"commonCSS": func() template.CSS {
		return template.CSS(mgmtCommonCSS)
	},
	"formatPhase": func(p pb.InstancePhase) string {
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
	},
	"phaseClass": func(p pb.InstancePhase) string {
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
	},
	"shortHash": func(h string) string {
		if len(h) > 12 {
			return h[:12]
		}
		return h
	},
	"pathEscape":      url.PathEscape,
	"pathEscapeModel": escapeModelPath,
	"formatFloat": func(v float64, prec int) string {
		return fmt.Sprintf("%.*f", prec, v)
	},
	"join": strings.Join,
}

var (
	mgmtIndexTemplate = template.Must(template.New("mgmt-index").Funcs(mgmtTemplateFuncs).Parse(mgmtIndexHTML))
	mgmtModelTemplate = template.Must(template.New("mgmt-model").Funcs(mgmtTemplateFuncs).Parse(mgmtModelHTML))
	mgmtPlanNavTmpl   = template.Must(template.New("mgmt-plan-nav").Funcs(mgmtTemplateFuncs).Parse(
		`<nav style="padding:10px 24px;background:#161b22;border-bottom:1px solid #30363d;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;font-size:13px;color:#8b949e;display:flex;gap:8px;align-items:center;">` +
			`<a href="/" style="color:#58a6ff;text-decoration:none;">vXPU Router</a>` +
			`{{if .Model}}<span>/</span><a href="/models/{{pathEscapeModel .Model}}" style="color:#58a6ff;text-decoration:none;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;">{{.Model}}</a>{{end}}` +
			`<span>/</span><span style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:#c9d1d9;">instance {{shortHash .Key}}</span>` +
			`</nav>`))
)

var (
	errInstanceNotFound = stderrors.New("instance not found")
	errModelNotFound    = stderrors.New("model not found")
	errPlanUnavailable  = stderrors.New("instance has no execution plan")
)

func escapeModelPath(model string) string {
	parts := strings.Split(model, "/")
	for i, p := range parts {
		parts[i] = url.PathEscape(p)
	}
	return strings.Join(parts, "/")
}

// ManagementHandler returns a read-only HTTP handler for the router management UI.
// It serves the fleet status landing page at GET /, per-model logical plan and
// per-instance live statistics at GET /models/{model...}, and each instance's
// EXPLAIN / EXPLAIN ANALYZE plan tree at GET /instances/{key}/plan. Every URL
// returns HTML by default and protobuf JSON when requested with Accept: application/json.
func (s *Server) ManagementHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", s.handleMgmtIndex)
	mux.HandleFunc("GET /models/{model...}", s.handleMgmtModel)
	mux.HandleFunc("GET /instances/{key}/plan", s.handleMgmtInstancePlan)
	return mux
}

func (s *Server) handleMgmtIndex(w http.ResponseWriter, r *http.Request) {
	st := s.RouterStatus()
	if acceptsJSON(r) {
		writeProtoJSON(w, r, st)
		return
	}
	var buf bytes.Buffer
	if err := mgmtIndexTemplate.Execute(&buf, st); err != nil {
		klog.FromContext(r.Context()).Error(err, "Failed to render management index page")
		http.Error(w, "failed to render management page", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if _, err := w.Write(buf.Bytes()); err != nil {
		klog.FromContext(r.Context()).V(2).Info("Failed to write management index response", "error", err)
	}
}

func (s *Server) handleMgmtModel(w http.ResponseWriter, r *http.Request) {
	model := strings.TrimSuffix(r.PathValue("model"), "/")
	if model == "" {
		http.Error(w, errModelNotFound.Error(), http.StatusNotFound)
		return
	}
	st, err := s.FleetModelStatus(model)
	if err != nil {
		if stderrors.Is(err, errModelNotFound) {
			http.Error(w, err.Error(), http.StatusNotFound)
			return
		}
		klog.FromContext(r.Context()).Error(err, "Failed to build model management view", "model", model)
		http.Error(w, fmt.Sprintf("failed to build model management view: %v", err), http.StatusInternalServerError)
		return
	}
	if acceptsJSON(r) {
		writeProtoJSON(w, r, st)
		return
	}
	var buf bytes.Buffer
	if err := mgmtModelTemplate.Execute(&buf, st); err != nil {
		klog.FromContext(r.Context()).Error(err, "Failed to render model management page", "model", model)
		http.Error(w, "failed to render model page", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if _, err := w.Write(buf.Bytes()); err != nil {
		klog.FromContext(r.Context()).V(2).Info("Failed to write model page response", "model", model, "error", err)
	}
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
	htmlBytes, err := kernelplan.RenderTreeHTML(tree)
	if err != nil {
		klog.FromContext(r.Context()).Error(err, "Failed to render instance plan tree HTML", "key", key)
		http.Error(w, "failed to render plan tree", http.StatusInternalServerError)
		return
	}
	modelLink := tree.Model
	if modelLink == key {
		modelLink = ""
	}
	htmlBytes = injectPlanBreadcrumb(htmlBytes, modelLink, key)
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if _, err := w.Write(htmlBytes); err != nil {
		klog.FromContext(r.Context()).V(2).Info("Failed to write plan tree response", "key", key, "error", err)
	}
}

func injectPlanBreadcrumb(htmlBytes []byte, model, key string) []byte {
	var nav bytes.Buffer
	err := mgmtPlanNavTmpl.Execute(&nav, struct {
		Model string
		Key   string
	}{Model: model, Key: key})
	if err != nil {
		return htmlBytes
	}
	bodyTag := []byte("<body>")
	idx := bytes.Index(htmlBytes, bodyTag)
	if idx < 0 {
		return htmlBytes
	}
	insertAt := idx + len(bodyTag)
	out := make([]byte, 0, len(htmlBytes)+nav.Len()+1)
	out = append(out, htmlBytes[:insertAt]...)
	out = append(out, '\n')
	out = append(out, nav.Bytes()...)
	out = append(out, htmlBytes[insertAt:]...)
	return out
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
	}
}

func (snap *serverMgmtSnapshot) machineKind(endpoint string) string {
	if endpoint == "" {
		return ""
	}
	info, ok := snap.executors[endpoint]
	if !ok {
		return ""
	}
	mk, err := executorMachineKind(&info)
	if err != nil {
		return ""
	}
	return mk
}

// RouterStatus returns a point-in-time read-only snapshot of registered and active
// models alongside each physical instance's status and live statistics. It reads
// strictly from in-memory state and never holds locks across network or Kubernetes API calls.
func (s *Server) RouterStatus() *pb.RouterStatus {
	var reconcilerSnaps []InstanceSnapshot
	if s.reconciler != nil {
		reconcilerSnaps = s.reconciler.Snapshot()
	}
	srvSnap := s.snapshotMgmtState()
	instances := buildFleetInstances(reconcilerSnaps, &srvSnap, s.liveStats)
	models := buildFleetModels(&srvSnap, instances)
	return &pb.RouterStatus{
		Models:    models,
		Instances: instances,
	}
}

// FleetModelStatus returns the read-only management view for one model, separating
// plan-independent model metadata and its logical decode plan from each physical
// instance and its per-plan live statistics.
func (s *Server) FleetModelStatus(model string) (*pb.ModelStatus, error) {
	status := s.RouterStatus()

	var matchingInstances []*pb.FleetInstance
	for _, inst := range status.Instances {
		if inst.Model == model {
			matchingInstances = append(matchingInstances, inst)
		}
	}

	var matchedModel *pb.FleetModel
	for _, m := range status.Models {
		if m.Model != model {
			continue
		}
		if matchedModel == nil {
			matchedModel = proto.Clone(m).(*pb.FleetModel)
			continue
		}
		if matchedModel.Commit == "" && m.Commit != "" {
			matchedModel.Commit = m.Commit
		}
		if matchedModel.Artifact == "" && m.Artifact != "" {
			matchedModel.Artifact = m.Artifact
		}
	}
	if matchedModel == nil && len(matchingInstances) == 0 {
		return nil, errModelNotFound
	}
	if matchedModel == nil {
		matchedModel = &pb.FleetModel{Model: model}
	}
	populateModelCounts(matchedModel, matchingInstances, false)

	logicalPlan, err := s.modelLogicalPlan(matchedModel.Model, matchingInstances)
	if err != nil {
		return nil, err
	}

	return &pb.ModelStatus{
		Model:       matchedModel,
		LogicalPlan: logicalPlan,
		Instances:   matchingInstances,
	}, nil
}

func (s *Server) modelLogicalPlan(modelName string, instances []*pb.FleetInstance) (*planpb.ModelTree, error) {
	if s.reconciler == nil {
		return nil, nil
	}
	var fallbackPlan *planpb.PlanFile
	for _, inst := range instances {
		data, ok := s.reconciler.InstancePlan(inst.Key)
		if !ok {
			continue
		}
		if len(data.DecodeGraph) > 0 {
			segments, err := kernelplan.ReadSegmentsFromBytes(data.DecodeGraph, []byte(data.ManifestJSON), []byte(data.BindingJSON))
			if err != nil {
				return nil, fmt.Errorf("read decode graph segments: %w", err)
			}
			return kernelplan.BuildModelTree(modelName, segments), nil
		}
		if fallbackPlan == nil && data.Plan != nil && len(data.Plan.Segments) > 0 {
			fallbackPlan = data.Plan
		}
	}
	if fallbackPlan == nil {
		return nil, nil
	}
	segments := make([]*planpb.Segment, 0, len(fallbackPlan.Segments))
	for _, seg := range fallbackPlan.Segments {
		if seg == nil {
			continue
		}
		// Keep strictly logical structure (no physical Run mode, package key, or timings).
		logicalSeg := &planpb.Segment{
			Name: seg.Name,
			Host: seg.Host,
		}
		for _, r := range seg.Reads {
			logicalSeg.Reads = append(logicalSeg.Reads, proto.Clone(r).(*planpb.Value))
		}
		for _, w := range seg.Writes {
			logicalSeg.Writes = append(logicalSeg.Writes, proto.Clone(w).(*planpb.Value))
		}
		segments = append(segments, logicalSeg)
	}
	return kernelplan.BuildModelTree(modelName, segments), nil
}

func attachInstanceLiveStats(inst *pb.FleetInstance, live *liveStatsStore) {
	if live == nil || inst == nil {
		return
	}
	stats := live.Snapshot(inst.Key, inst.PlanHash)
	if stats == nil {
		return
	}
	inst.LiveStats = stats
	inst.HasLiveMeasurements = len(stats.SegmentTimes) > 0 || stats.MedianStepMs != nil
}

func reconcilerFleetInstance(snap InstanceSnapshot, srv *serverMgmtSnapshot, live *liveStatsStore) *pb.FleetInstance {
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
	inst := &pb.FleetInstance{
		Key:                snap.Key,
		Model:              model,
		Artifact:           artifact,
		Phase:              instancePhaseProto(snap.Status.Phase),
		Executor:           snap.Endpoint,
		MachineKind:        srv.machineKind(snap.Endpoint),
		Generation:         snap.Generation,
		ObservedGeneration: snap.Status.ObservedGeneration,
		PlanHash:           snap.Status.PlanHash,
		HasPlan:            snap.HasPlan,
		LastError:          lastErr,
		NextAttemptRfc3339: nextAttempt,
	}
	attachInstanceLiveStats(inst, live)
	return inst
}

func buildFleetInstances(reconcilerSnaps []InstanceSnapshot, srv *serverMgmtSnapshot, live *liveStatsStore) []*pb.FleetInstance {
	instances := make([]*pb.FleetInstance, 0, len(reconcilerSnaps))
	seen := make(map[string]bool, len(reconcilerSnaps))
	for _, snap := range reconcilerSnaps {
		seen[snap.Key] = true
		instances = append(instances, reconcilerFleetInstance(snap, srv, live))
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
		inst := &pb.FleetInstance{
			Key:         key,
			Model:       ref.Model,
			Artifact:    ref.Artifact,
			Phase:       standingPhaseProto(ms.standing),
			Executor:    ep,
			MachineKind: srv.machineKind(ep),
			LastError:   lastErr,
		}
		attachInstanceLiveStats(inst, live)
		instances = append(instances, inst)
	}

	sort.Slice(instances, func(i, j int) bool {
		if instances[i].Model != instances[j].Model {
			return instances[i].Model < instances[j].Model
		}
		return instances[i].Key < instances[j].Key
	})
	return instances
}

func populateModelCounts(m *pb.FleetModel, instances []*pb.FleetInstance, matchArtifact bool) {
	var count, serving int32
	machineSet := make(map[string]bool)
	for _, inst := range instances {
		if inst.Model != m.Model {
			continue
		}
		if matchArtifact && m.Artifact != "" && inst.Artifact != "" && inst.Artifact != m.Artifact {
			continue
		}
		count++
		if inst.Phase == pb.InstancePhase_INSTANCE_PHASE_PASSED {
			serving++
		}
		if inst.MachineKind != "" {
			machineSet[inst.MachineKind] = true
		}
	}
	m.InstanceCount = count
	m.ServingInstances = serving
	if len(machineSet) > 0 {
		kinds := make([]string, 0, len(machineSet))
		for k := range machineSet {
			kinds = append(kinds, k)
		}
		sort.Strings(kinds)
		m.MachineKinds = kinds
	} else {
		m.MachineKinds = nil
	}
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
		populateModelCounts(m, instances, true)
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

// InstanceModelTree builds the EXPLAIN or live EXPLAIN ANALYZE ModelTree for one
// physical instance tracked by the reconciler without performing network or
// Kubernetes API calls.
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

	var segments []*planpb.Segment
	if len(data.DecodeGraph) > 0 {
		var err error
		segments, err = kernelplan.ReadSegmentsFromBytes(data.DecodeGraph, []byte(data.ManifestJSON), []byte(data.BindingJSON))
		if err != nil {
			return nil, fmt.Errorf("read decode graph segments: %w", err)
		}
	} else {
		for _, seg := range data.Plan.GetSegments() {
			if seg != nil {
				segments = append(segments, proto.Clone(seg).(*planpb.Segment))
			}
		}
	}

	planHash := s.reconciler.PlanHash(key)
	if planHash == "" {
		planHash = data.Plan.GetPlanHash()
	}
	var liveRecord *planpb.PlanFile
	if s.liveStats != nil {
		liveRecord = s.liveStats.LiveRecord(key, planHash)
	}

	tree := kernelplan.BuildModelTree(modelName, segments)
	if err := kernelplan.AttachPlan(tree, "", data.Plan, liveRecord); err != nil {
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

func writeProtoJSON(w http.ResponseWriter, r *http.Request, msg proto.Message) {
	b, err := protojson.MarshalOptions{
		Multiline:     true,
		Indent:        "  ",
		UseProtoNames: true,
	}.Marshal(msg)
	if err != nil {
		klog.FromContext(r.Context()).Error(err, "Failed to marshal management JSON response")
		http.Error(w, "failed to marshal JSON", http.StatusInternalServerError)
		return
	}
	b = append(b, '\n')
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	if _, err := w.Write(b); err != nil {
		klog.FromContext(r.Context()).V(2).Info("Failed to write management JSON response", "error", err)
	}
}
