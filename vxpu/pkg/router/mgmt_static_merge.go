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
		Status:    status,
		Metadata:  meta,
		Plans:     make(map[string]*planpb.ModelTree),
		Estimates: make(map[string]*pb.InstanceEstimates),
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
	return snap, nil
}

// MergeStaticSites combines multiple static management UI snapshots into one
// deterministic snapshot containing every model, instance, EXPLAIN plan,
// hardware estimate, and measured benchmark summary.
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
		Status:    &pb.RouterStatus{},
		Plans:     make(map[string]*planpb.ModelTree),
		Estimates: make(map[string]*pb.InstanceEstimates),
	}
	merged.Status.Models = mergeFleetModels(snaps)
	merged.Status.Instances = mergeFleetInstances(snaps, merged.Plans, merged.Estimates)
	merged.Metadata = normalizeSnapshotMetadata(mergeSnapshotMetadata(snaps))
	reconcileMergedModelFields(merged.Status, merged.Estimates)
	return merged, nil
}

func reconcileMergedModelFields(status *pb.RouterStatus, estimates map[string]*pb.InstanceEstimates) {
	names := make([]string, 0, len(status.GetModels())+len(status.GetInstances()))
	for _, m := range status.GetModels() {
		names = append(names, m.GetModel())
	}
	for _, inst := range status.GetInstances() {
		names = append(names, inst.GetModel())
	}
	slugs := assignModelSlugs(names)

	execCounts := make(map[string]int32)
	bestTok := make(map[string]float64)
	for _, inst := range status.GetInstances() {
		if inst.GetModel() == "" {
			continue
		}
		inst.ModelSlug = slugs[inst.GetModel()]
		execCounts[inst.GetModel()]++
		if inst.GetMeasuredTokPerSec() > bestTok[inst.GetModel()] {
			bestTok[inst.GetModel()] = inst.GetMeasuredTokPerSec()
		}
	}
	for _, m := range status.GetModels() {
		m.Slug = slugs[m.GetModel()]
		m.ActiveExecutorCount = execCounts[m.GetModel()]
		if bestTok[m.GetModel()] > m.BestMeasuredTokPerSec {
			m.BestMeasuredTokPerSec = bestTok[m.GetModel()]
		}
		if m.DenseBytes == 0 && m.ActiveDecodeBytes == 0 {
			if est := bestEstimatesForModel(m.GetModel(), status.GetInstances(), estimates); est != nil {
				m.DenseBytes = est.GetDenseBytes()
				m.ExpertBytes = est.GetExpertBytes()
				m.ActiveDecodeBytes = est.GetActiveDecodeBytes()
			}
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
			seen[id] = proto.Clone(m).(*pb.FleetModel)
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

func mergeFleetInstances(snaps []*StaticSiteSnapshot, plans map[string]*planpb.ModelTree, estimates map[string]*pb.InstanceEstimates) []*pb.FleetInstance {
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
	for _, snap := range snaps {
		for _, inst := range snap.Status.GetInstances() {
			origKey := inst.GetKey()
			instCopy := proto.Clone(inst).(*pb.FleetInstance)
			var treeCopy *planpb.ModelTree
			if tree := snap.Plans[origKey]; tree != nil {
				treeCopy = proto.Clone(tree).(*planpb.ModelTree)
			}
			var estCopy *pb.InstanceEstimates
			if est := snap.Estimates[origKey]; est != nil {
				estCopy = proto.Clone(est).(*pb.InstanceEstimates)
			}

			targetKey := origKey
			renamed := false
			if existing, exists := byKey[targetKey]; exists {
				same := existing.keptOrigKey &&
					existing.instance.GetModel() == instCopy.GetModel() &&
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
	return instances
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
			benchmarks = append(benchmarks, proto.Clone(b).(*pb.BenchmarkSummary))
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
		return cmp.Or(cmp.Compare(a.Model, b.Model), cmp.Compare(a.MachineKind, b.MachineKind))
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
