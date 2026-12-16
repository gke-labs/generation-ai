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
	stderrors "errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// ReadStaticSite loads a previously exported static management UI directory
// back into an in-memory StaticSiteSnapshot by reading its protobuf JSON files.
func ReadStaticSite(dir string) (*StaticSiteSnapshot, error) {
	status := &pb.RouterStatus{}
	if err := readProtoJSON(filepath.Join(dir, staticStatusJSONFile), status); err != nil {
		return nil, err
	}
	meta := &pb.StaticSnapshotMetadata{}
	if err := readProtoJSON(filepath.Join(dir, staticSnapshotJSONFile), meta); err != nil && !stderrors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	snap := &StaticSiteSnapshot{
		Status:        status,
		Metadata:      meta,
		Plans:         make(map[string]*planpb.ModelTree),
		Estimates:     make(map[string]*pb.InstanceEstimates),
		HardwarePlans: make(map[string]map[string]*pb.ModelHardwarePlan),
	}
	for _, inst := range status.GetInstances() {
		key := inst.GetKey()
		instDir := filepath.Join(dir, staticInstancesDir, StaticInstanceDir(key))
		if inst.GetHasPlan() {
			tree := &planpb.ModelTree{}
			if err := readProtoJSON(filepath.Join(instDir, staticPlanJSONFile), tree); err != nil {
				return nil, fmt.Errorf("reading plan for instance %q: %w", key, err)
			}
			snap.Plans[key] = tree
		}
		if inst.GetHasEstimates() {
			est := &pb.InstanceEstimates{}
			if err := readProtoJSON(filepath.Join(instDir, staticEstimatesJSONFile), est); err != nil {
				return nil, fmt.Errorf("reading estimates for instance %q: %w", key, err)
			}
			snap.Estimates[key] = est
		}
	}
	if err := readStaticHardwarePlans(dir, snap.HardwarePlans); err != nil {
		return nil, err
	}
	return snap, nil
}

func readStaticHardwarePlans(dir string, dst map[string]map[string]*pb.ModelHardwarePlan) error {
	modelsRoot := filepath.Join(dir, staticModelsDir)
	modelEntries, err := os.ReadDir(modelsRoot)
	if err != nil {
		if stderrors.Is(err, os.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("reading models directory %s: %w", modelsRoot, err)
	}
	for _, modelEntry := range modelEntries {
		if !modelEntry.IsDir() {
			continue
		}
		plansRoot := filepath.Join(modelsRoot, modelEntry.Name(), staticPlansDir)
		machineEntries, err := os.ReadDir(plansRoot)
		if err != nil {
			if stderrors.Is(err, os.ErrNotExist) {
				continue
			}
			return fmt.Errorf("reading hardware plans directory %s: %w", plansRoot, err)
		}
		for _, machineEntry := range machineEntries {
			if !machineEntry.IsDir() {
				continue
			}
			planPath := filepath.Join(plansRoot, machineEntry.Name(), staticPlanJSONFile)
			hwPlan := &pb.ModelHardwarePlan{}
			if err := readProtoJSON(planPath, hwPlan); err != nil {
				if stderrors.Is(err, os.ErrNotExist) {
					continue
				}
				return fmt.Errorf("reading hardware plan %s: %w", planPath, err)
			}
			if hwPlan.GetModel() == "" || hwPlan.GetMachine() == "" {
				continue
			}
			if dst[hwPlan.GetModel()] == nil {
				dst[hwPlan.GetModel()] = make(map[string]*pb.ModelHardwarePlan)
			}
			dst[hwPlan.GetModel()][hwPlan.GetMachine()] = hwPlan
		}
	}
	return nil
}

// MergeStaticSites combines multiple static management UI snapshots into one
// deterministic snapshot containing every model, instance, EXPLAIN plan,
// hardware estimate, per-machine hardware plan, and measured benchmark summary.
func MergeStaticSites(snaps ...*StaticSiteSnapshot) (*StaticSiteSnapshot, error) {
	if len(snaps) == 0 {
		return nil, stderrors.New("at least one static site snapshot is required")
	}
	for i, snap := range snaps {
		if snap == nil {
			return nil, fmt.Errorf("static site snapshot at index %d is nil", i)
		}
	}
	merged := &StaticSiteSnapshot{
		Status:        &pb.RouterStatus{},
		Plans:         make(map[string]*planpb.ModelTree),
		Estimates:     make(map[string]*pb.InstanceEstimates),
		HardwarePlans: make(map[string]map[string]*pb.ModelHardwarePlan),
	}
	merged.Status.Models = mergeFleetModels(snaps)
	var keyRemaps []map[string]string
	merged.Status.Instances, keyRemaps = mergeFleetInstances(snaps, merged.Plans, merged.Estimates)
	merged.Status.Workers = mergeWorkerPods(snaps)
	merged.Status.Sessions = mergeSessionFunctionStats(snaps, keyRemaps)
	merged.HardwarePlans = mergeHardwarePlans(snaps, keyRemaps)
	merged.Metadata = normalizeSnapshotMetadata(mergeSnapshotMetadata(snaps))
	reconcileMergedModelFields(merged.Status, merged.Metadata, merged.Estimates)
	return merged, nil
}

func reconcileMergedModelFields(status *pb.RouterStatus, meta *pb.StaticSnapshotMetadata, estimates map[string]*pb.InstanceEstimates) {
	applyResolvedSlugs(status, assignStaticModelSlugs(status, meta))
	aggByModel := summarizeStaticModelMetrics(status.GetInstances(), nil)
	instancesByModel := make(map[string][]*pb.FleetInstance)
	for _, inst := range status.GetInstances() {
		if inst.Device == "" {
			inst.Device = instanceDevice(inst)
		}
		if inst.GetModel() != "" {
			instancesByModel[inst.GetModel()] = append(instancesByModel[inst.GetModel()], inst)
		}
	}
	for _, m := range status.GetModels() {
		agg := aggByModel[m.GetModel()]
		m.ActiveExecutorCount = agg.execCount
		if agg.liveBestTok > m.BestMeasuredTokPerSec {
			m.BestMeasuredTokPerSec = agg.liveBestTok
		}
		est := bestEstimatesForModel(m.GetModel(), status.GetInstances(), estimates)
		var estList []*pb.HardwareEstimate
		if est != nil {
			estList = est.GetEstimates()
		}
		m.ActiveHardware = summarizeModelHardware(instancesByModel[m.GetModel()], estList)
		if m.DenseBytes == 0 && m.ActiveDecodeBytes == 0 && est != nil {
			m.DenseBytes = est.GetDenseBytes()
			m.ExpertBytes = est.GetExpertBytes()
			m.ActiveDecodeBytes = est.GetActiveDecodeBytes()
		}
	}
}

// MergeStaticSiteDirs reads each static management UI snapshot directory in
// inDirs, merges their payloads, and renders one unified static site into outDir.
func MergeStaticSiteDirs(outDir string, inDirs ...string) error {
	if len(inDirs) == 0 {
		return stderrors.New("at least one input snapshot directory is required")
	}
	snaps := make([]*StaticSiteSnapshot, 0, len(inDirs))
	for _, dir := range inDirs {
		snap, err := ReadStaticSite(dir)
		if err != nil {
			return fmt.Errorf("reading snapshot %s: %w", dir, err)
		}
		snaps = append(snaps, snap)
	}
	merged, err := MergeStaticSites(snaps...)
	if err != nil {
		return err
	}
	return WriteStaticSite(outDir, merged)
}

func mergeFleetModels(snaps []*StaticSiteSnapshot) []*pb.FleetModel {
	type modelKey struct{ model, artifact string }
	seen := make(map[modelKey]*pb.FleetModel)
	for _, snap := range snaps {
		for _, m := range snap.Status.GetModels() {
			id := modelKey{model: m.GetModel(), artifact: m.GetArtifact()}
			if existing, ok := seen[id]; ok {
				if existing.Commit == "" && m.GetCommit() != "" {
					existing.Commit = m.GetCommit()
				}
				if existing.DenseBytes == 0 && m.GetDenseBytes() > 0 {
					existing.DenseBytes = m.GetDenseBytes()
				}
				if existing.ExpertBytes == 0 && m.GetExpertBytes() > 0 {
					existing.ExpertBytes = m.GetExpertBytes()
				}
				if existing.ActiveDecodeBytes == 0 && m.GetActiveDecodeBytes() > 0 {
					existing.ActiveDecodeBytes = m.GetActiveDecodeBytes()
				}
				if m.GetBestMeasuredTokPerSec() > existing.BestMeasuredTokPerSec {
					existing.BestMeasuredTokPerSec = m.GetBestMeasuredTokPerSec()
				}
				continue
			}
			seen[id] = proto.CloneOf(m)
		}
	}
	models := make([]*pb.FleetModel, 0, len(seen))
	for _, m := range seen {
		models = append(models, m)
	}
	slices.SortFunc(models, func(a, b *pb.FleetModel) int {
		return cmp.Or(cmp.Compare(a.Model, b.Model), cmp.Compare(a.Artifact, b.Artifact), cmp.Compare(a.Commit, b.Commit))
	})
	return models
}

type workerPodMergeKey struct {
	// source identifies the snapshot cluster or producer metadata source.
	source string
	// podName identifies the worker's Kubernetes Pod name.
	podName string
	// endpoint identifies the worker's gRPC address.
	endpoint string
	// agentHost identifies the vxpu-agent host supervising the worker.
	agentHost string
}

func mergeWorkerPods(snaps []*StaticSiteSnapshot) []*pb.WorkerPodInfo {
	seen := make(map[workerPodMergeKey]*pb.WorkerPodInfo)
	for _, snap := range snaps {
		source := ""
		if snap.Metadata != nil {
			source = snap.Metadata.GetSource()
		}
		for _, w := range snap.Status.GetWorkers() {
			key := workerPodMergeKey{
				source:    source,
				podName:   w.GetPodName(),
				endpoint:  w.GetEndpoint(),
				agentHost: w.GetAgentHost(),
			}
			seen[key] = proto.CloneOf(w)
		}
	}
	if len(seen) == 0 {
		return nil
	}
	workers := make([]*pb.WorkerPodInfo, 0, len(seen))
	for _, w := range seen {
		workers = append(workers, w)
	}
	slices.SortFunc(workers, func(a, b *pb.WorkerPodInfo) int {
		return cmp.Or(
			cmp.Compare(a.GetPodName(), b.GetPodName()),
			cmp.Compare(a.GetEndpoint(), b.GetEndpoint()),
			cmp.Compare(a.GetAgentHost(), b.GetAgentHost()),
			cmp.Compare(a.GetDevice(), b.GetDevice()),
		)
	})
	return workers
}

func mergeFleetInstances(snaps []*StaticSiteSnapshot, plans map[string]*planpb.ModelTree, estimates map[string]*pb.InstanceEstimates) ([]*pb.FleetInstance, []map[string]string) {
	reserved := make(map[string]bool)
	for _, snap := range snaps {
		for _, inst := range snap.Status.GetInstances() {
			reserved[inst.GetKey()] = true
		}
	}

	type mergedInstance struct {
		// instance is the FleetInstance stored under this merged key.
		instance *pb.FleetInstance
		// keptOrigKey reports whether this entry kept its original snapshot key without renaming.
		keptOrigKey bool
	}
	byKey := make(map[string]mergedInstance)
	keyRemaps := make([]map[string]string, len(snaps))
	for i, snap := range snaps {
		keyRemaps[i] = make(map[string]string)
		for _, inst := range snap.Status.GetInstances() {
			origKey := inst.GetKey()
			instCopy := proto.CloneOf(inst)
			var treeCopy *planpb.ModelTree
			if tree := snap.Plans[origKey]; tree != nil {
				treeCopy = proto.CloneOf(tree)
			}
			var estCopy *pb.InstanceEstimates
			if est := snap.Estimates[origKey]; est != nil {
				estCopy = proto.CloneOf(est)
			}

			targetKey := origKey
			renamed := false
			if existing, exists := byKey[targetKey]; exists {
				same := existing.keptOrigKey &&
					existing.instance.GetModel() == instCopy.GetModel() &&
					existing.instance.GetMachine() == instCopy.GetMachine() &&
					existing.instance.GetMachineKind() == instCopy.GetMachineKind() &&
					existing.instance.GetPlanHash() == instCopy.GetPlanHash()
				if !same {
					for n := 2; ; n++ {
						candidate := fmt.Sprintf("%s-%d", origKey, n)
						if _, taken := byKey[candidate]; !taken && !reserved[candidate] {
							targetKey = candidate
							renamed = true
							break
						}
					}
					instCopy.Key = targetKey
					if estCopy != nil {
						estCopy.Key = targetKey
					}
				}
			}
			keyRemaps[i][origKey] = targetKey

			if treeCopy != nil {
				plans[targetKey] = treeCopy
			}
			if estCopy != nil {
				estimates[targetKey] = estCopy
			}
			instCopy.HasPlan = plans[targetKey] != nil
			instCopy.HasEstimates = estimates[targetKey] != nil
			byKey[targetKey] = mergedInstance{
				instance:    instCopy,
				keptOrigKey: !renamed,
			}
		}
	}

	instances := make([]*pb.FleetInstance, 0, len(byKey))
	for _, entry := range byKey {
		instances = append(instances, entry.instance)
	}
	slices.SortFunc(instances, func(a, b *pb.FleetInstance) int {
		return cmp.Or(cmp.Compare(a.Model, b.Model), cmp.Compare(a.Key, b.Key))
	})
	return instances, keyRemaps
}

func mergeHardwarePlans(snaps []*StaticSiteSnapshot, keyRemaps []map[string]string) map[string]map[string]*pb.ModelHardwarePlan {
	merged := make(map[string]map[string]*pb.ModelHardwarePlan)
	for i, snap := range snaps {
		for modelName, byMachine := range snap.HardwarePlans {
			for machine, plan := range byMachine {
				if plan == nil || modelName == "" || machine == "" {
					continue
				}
				planCopy := proto.CloneOf(plan)
				if origKey := planCopy.GetInstanceKey(); origKey != "" && i < len(keyRemaps) {
					if remapped, ok := keyRemaps[i][origKey]; ok {
						planCopy.InstanceKey = remapped
						remapSessionFunctionStatsKey(planCopy.GetExplainTree().GetFunctionStats(), origKey, remapped)
					}
				}
				if merged[modelName] == nil {
					merged[modelName] = make(map[string]*pb.ModelHardwarePlan)
				}
				existing := merged[modelName][machine]
				if existing == nil || isPreferredMergedHardwarePlan(planCopy, existing) {
					merged[modelName][machine] = planCopy
				}
			}
		}
	}
	return merged
}

func remapSessionFunctionStatsKey(fs *pb.SessionFunctionStats, origKey, remapped string) {
	if fs == nil || origKey == "" || remapped == "" || origKey == remapped {
		return
	}
	if fs.GetInstanceKey() == origKey {
		fs.InstanceKey = remapped
	}
	if prefix := origKey + ":"; strings.HasPrefix(fs.GetSessionId(), prefix) {
		fs.SessionId = remapped + ":" + strings.TrimPrefix(fs.GetSessionId(), prefix)
	}
}

func isPreferredMergedHardwarePlan(cand, existing *pb.ModelHardwarePlan) bool {
	candRank := hardwarePlanSourceRank(cand.GetSource())
	existingRank := hardwarePlanSourceRank(existing.GetSource())
	if candRank != existingRank {
		return candRank > existingRank
	}
	candHasInst := cand.GetInstanceKey() != ""
	existingHasInst := existing.GetInstanceKey() != ""
	if candHasInst != existingHasInst {
		return candHasInst
	}
	candTree := cand.GetTree() != nil
	existingTree := existing.GetTree() != nil
	if candTree != existingTree {
		return candTree
	}
	candExplain := cand.GetExplainTree() != nil
	existingExplain := existing.GetExplainTree() != nil
	if candExplain != existingExplain {
		return candExplain
	}
	candHasActuals := cand.GetExplainTree().GetHasActuals()
	existingHasActuals := existing.GetExplainTree().GetHasActuals()
	if candHasActuals != existingHasActuals {
		return candHasActuals
	}
	candHasFnStats := explainHasFunctionStats(cand.GetExplainTree())
	existingHasFnStats := explainHasFunctionStats(existing.GetExplainTree())
	if candHasFnStats != existingHasFnStats {
		return candHasFnStats
	}
	return len(cand.GetPlacementReasons()) > len(existing.GetPlacementReasons())
}

func mergeSessionFunctionStats(snaps []*StaticSiteSnapshot, keyRemaps []map[string]string) []*pb.SessionFunctionStats {
	type sessionMergeKey struct {
		sessionID   string
		instanceKey string
		endpoint    string
	}
	seen := make(map[sessionMergeKey]*pb.SessionFunctionStats)
	for i, snap := range snaps {
		for _, sess := range snap.Status.GetSessions() {
			if sess == nil || sess.GetSessionId() == "" {
				continue
			}
			cp := proto.CloneOf(sess)
			if origKey := cp.GetInstanceKey(); origKey != "" && i < len(keyRemaps) {
				if remapped, ok := keyRemaps[i][origKey]; ok {
					remapSessionFunctionStatsKey(cp, origKey, remapped)
				}
			}
			key := sessionMergeKey{
				sessionID:   cp.GetSessionId(),
				instanceKey: cp.GetInstanceKey(),
				endpoint:    cp.GetEndpoint(),
			}
			existing := seen[key]
			if existing == nil || (existing.GetStatsUnavailable() && !cp.GetStatsUnavailable()) {
				seen[key] = cp
			}
		}
	}
	if len(seen) == 0 {
		return nil
	}
	out := make([]*pb.SessionFunctionStats, 0, len(seen))
	for _, sess := range seen {
		out = append(out, sess)
	}
	slices.SortFunc(out, func(a, b *pb.SessionFunctionStats) int {
		return cmp.Or(
			cmp.Compare(workloadSortOrder(a.GetWorkload()), workloadSortOrder(b.GetWorkload())),
			cmp.Compare(a.GetModel(), b.GetModel()),
			cmp.Compare(a.GetSessionId(), b.GetSessionId()),
			cmp.Compare(a.GetInstanceKey(), b.GetInstanceKey()),
			cmp.Compare(a.GetEndpoint(), b.GetEndpoint()),
		)
	})
	return out
}

func hardwarePlanSourceRank(src pb.HardwarePlanSource) int {
	switch src {
	case pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MEASURED:
		return 3
	case pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_OBSERVED:
		return 2
	case pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MODELED:
		return 1
	default:
		return 0
	}
}

func mergeSnapshotMetadata(snaps []*StaticSiteSnapshot) *pb.StaticSnapshotMetadata {
	sources := make(map[string]struct{})
	hardware := make(map[string]struct{})
	var benchmarks []*pb.BenchmarkSummary
	var latestTime time.Time
	var latestTS, commit string

	for _, snap := range snaps {
		meta := snap.Metadata
		if meta == nil {
			continue
		}
		if s := strings.TrimSpace(meta.GetSource()); s != "" {
			sources[s] = struct{}{}
		}
		if hw := strings.TrimSpace(meta.GetHardware()); hw != "" {
			hardware[hw] = struct{}{}
		}
		for _, b := range meta.GetBenchmarks() {
			benchmarks = append(benchmarks, proto.CloneOf(b))
		}
		ts := strings.TrimSpace(meta.GetCapturedAtRfc3339())
		c := strings.TrimSpace(meta.GetCommit())
		if commit == "" && c != "" {
			commit = c
		}
		if parsed, err := time.Parse(time.RFC3339, ts); err == nil {
			if latestTime.IsZero() || parsed.After(latestTime) {
				latestTime = parsed
				latestTS = ts
				if c != "" {
					commit = c
				}
			}
		} else if latestTS == "" && ts != "" {
			latestTS = ts
		}
	}

	slices.SortStableFunc(benchmarks, func(a, b *pb.BenchmarkSummary) int {
		return cmp.Or(cmp.Compare(a.Model, b.Model), cmp.Compare(a.Machine, b.Machine), cmp.Compare(a.MachineKind, b.MachineKind))
	})
	return &pb.StaticSnapshotMetadata{
		Commit:            commit,
		CapturedAtRfc3339: latestTS,
		Source:            joinSortedSet(sources),
		Hardware:          joinSortedSet(hardware),
		Benchmarks:        benchmarks,
	}
}

func joinSortedSet(set map[string]struct{}) string {
	items := make([]string, 0, len(set))
	for item := range set {
		items = append(items, item)
	}
	slices.Sort(items)
	return strings.Join(items, ", ")
}

func readProtoJSON(path string, dst proto.Message) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := protojson.Unmarshal(raw, dst); err != nil {
		return fmt.Errorf("unmarshaling %s: %w", path, err)
	}
	return nil
}
