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
	"fmt"
	"math"
	"slices"
	"strings"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
)

type explainTreeInput struct {
	// Model is the logical model name displayed at the root of the tree.
	Model string
	// Machine is the catalog machine name (such as "g2-standard-8").
	Machine string
	// Estimate holds the catalog machine fit and predicted decode latency summary.
	Estimate *pb.HardwareEstimate
	// TimingParts holds the planner's per-component predicted decode latencies.
	TimingParts []*pb.TimingPart
	// Tree holds the lowered segment and call-site ModelTree, when available.
	Tree *planpb.ModelTree
	// ManifestJSON is the artifact manifest.json content, when available.
	ManifestJSON string
	// BindingJSON is the artifact binding.json content, when available.
	BindingJSON string
	// CostModel holds the resolved hardware cost parameters from planner.EstimateMachineWithPlan.
	CostModel planner.StepCostModel
	// HasCostModel reports whether CostModel was computed for this machine and artifact.
	HasCostModel bool
}

type explainLayerContext struct {
	// config holds merged model configuration metadata.
	config explainModelConfig
	// totalLayersHint is the estimated total transformer layer count for variant derivation.
	totalLayersHint int
	// layerHasMoE records which layer indices contain MoE ops.
	layerHasMoE map[int]bool
	// layerHasEngram records which layer indices contain Engram ops.
	layerHasEngram map[int]bool
	// modelHasMixedMoE reports whether the model mixes dense MLP and MoE layers.
	modelHasMixedMoE bool
	// costModel holds the resolved hardware cost parameters.
	costModel planner.StepCostModel
}

// buildExplainTree builds a nested, profiler-style EXPLAIN execution plan tree
// from the lowered ModelTree (when present), artifact manifest/binding weights,
// and the planner's resolved hardware cost model.
func buildExplainTree(in explainTreeInput) *pb.ExplainTree {
	if in.Estimate != nil && !in.Estimate.GetFits() {
		return nil
	}
	art := parseExplainArtifact(in.ManifestJSON, in.BindingJSON)
	if !art.hasInventory && (in.Tree == nil || len(in.Tree.GetSegments()) == 0) {
		return nil
	}

	cm := resolveFallbackCostModel(in)
	segs := collectSegmentSpecs(in.Tree)
	if len(segs) == 0 {
		segs = []explainSegmentSpec{{
			name: "decode_step",
			run:  planpb.SegmentRun_SEGMENT_RUN_UNSPECIFIED,
		}}
	}

	ops, callSiteCount, manifestOpCount := collectExplainOps(in, art, segs, cm)
	overheadBySeg, rootOverheads := buildCostModelOverheads(art, segs, cm)

	layerCtx := buildExplainLayerContext(ops, art, cm)
	rootChildren, layerCount, collapsedGroups := assembleSegmentNodes(segs, ops, overheadBySeg, layerCtx)
	rootChildren = append(rootChildren, rootOverheads...)

	root := makeRootExplainNode(in, cm.DenseDevice, rootChildren)
	rollupExplainNode(root)
	totalMs := root.GetPredictedMs()
	if totalMs <= 0 && in.Estimate.GetMsPerToken() > 0 {
		totalMs = in.Estimate.GetMsPerToken()
		root.PredictedMs = totalMs
	}
	assignPercentOfStep(root, totalMs)

	return &pb.ExplainTree{
		Derivation:          classifyExplainDerivation(callSiteCount, manifestOpCount),
		TotalPredictedMs:    root.GetPredictedMs(),
		TotalActiveBytes:    root.GetActiveBytes(),
		TotalWeightBytes:    root.GetTotalBytes(),
		LayerCount:          int32(layerCount),
		CollapsedGroupCount: int32(collapsedGroups),
		Root:                root,
	}
}

func collectExplainOps(
	in explainTreeInput,
	art *explainArtifactData,
	segs []explainSegmentSpec,
	cm planner.StepCostModel,
) ([]explainOpEntry, int, int) {
	var ops []explainOpEntry
	layerSegIdx := make(map[int]int)
	var callSiteCount, manifestOpCount int

	if in.Tree != nil {
		for segIdx, seg := range in.Tree.GetSegments() {
			for csIdx, cs := range seg.GetCallSites() {
				entry := buildCallSiteOpEntry(segIdx, csIdx, seg, cs, art, cm)
				ops = append(ops, entry)
				callSiteCount++
				if entry.layerIdx >= 0 && !seg.GetHost() {
					if _, exists := layerSegIdx[entry.layerIdx]; !exists {
						layerSegIdx[entry.layerIdx] = segIdx
					}
				}
			}
		}
	}

	if art.hasInventory {
		firstDenseSeg, lastDenseSeg := denseSegmentBounds(segs)
		manifestOps := buildUnclaimedWeightOpEntries(art, segs, layerSegIdx, firstDenseSeg, lastDenseSeg, cm)
		manifestOpCount = len(manifestOps)
		ops = append(ops, manifestOps...)
	}

	// When no artifact weight inventory is available (such as a legacy snapshot
	// carrying only ModelTree + Estimate), distribute Estimate.MsPerToken evenly
	// across op leaves so parent and root timings still roll up cleanly.
	if !art.hasInventory && in.Estimate.GetMsPerToken() > 0 && len(ops) > 0 {
		perOp := in.Estimate.GetMsPerToken() / float64(len(ops))
		for i := range ops {
			ops[i].predictedMs = perOp
		}
	}
	return ops, callSiteCount, manifestOpCount
}

func buildExplainLayerContext(ops []explainOpEntry, art *explainArtifactData, cm planner.StepCostModel) explainLayerContext {
	layerHasMoE, layerHasEngram := detectLayerFeatures(ops, art)
	maxLayerIdx := detectMaxLayerIndex(ops, art)
	return explainLayerContext{
		config:           art.config,
		totalLayersHint:  max(art.config.NumHiddenLayers, maxLayerIdx+1),
		layerHasMoE:      layerHasMoE,
		layerHasEngram:   layerHasEngram,
		modelHasMixedMoE: hasMixedMoELayers(ops, layerHasMoE),
		costModel:        cm,
	}
}

func assembleSegmentNodes(
	segs []explainSegmentSpec,
	ops []explainOpEntry,
	overheadBySeg map[int][]*pb.ExplainNode,
	layerCtx explainLayerContext,
) ([]*pb.ExplainNode, int, int) {
	children := make([]*pb.ExplainNode, 0, len(segs))
	distinctLayers := make(map[int]bool)
	var collapsedGroups int
	for segIdx, seg := range segs {
		segOps := filterOpsBySegment(ops, segIdx)
		segOverheads := overheadBySeg[segIdx]
		if len(segOps) == 0 && len(segOverheads) == 0 && len(segs) > 1 {
			continue
		}
		segNode, segLayers, groupCount := buildSegmentExplainNode(segIdx, seg, segOps, segOverheads, layerCtx)
		children = append(children, segNode)
		for _, lIdx := range segLayers {
			distinctLayers[lIdx] = true
		}
		collapsedGroups += groupCount
	}
	return children, len(distinctLayers), collapsedGroups
}

func makeRootExplainNode(in explainTreeInput, device string, children []*pb.ExplainNode) *pb.ExplainNode {
	label := "Decode Step"
	if in.Model != "" && in.Machine != "" {
		label = fmt.Sprintf("Decode Step · %s on %s", in.Model, in.Machine)
	} else if in.Model != "" {
		label = fmt.Sprintf("Decode Step · %s", in.Model)
	}
	return &pb.ExplainNode{
		Id:          "root",
		Label:       label,
		Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_MODEL_STEP,
		Device:      device,
		LayerIndex:  -1,
		LayerStart:  -1,
		LayerEnd:    -1,
		RepeatCount: 1,
		Children:    children,
	}
}

func classifyExplainDerivation(callSites, manifestOps int) pb.ExplainDerivation {
	switch {
	case callSites > 0 && manifestOps > 0:
		return pb.ExplainDerivation_EXPLAIN_DERIVATION_HYBRID
	case callSites > 0:
		return pb.ExplainDerivation_EXPLAIN_DERIVATION_LOWERED_CALL_SITES
	case manifestOps > 0:
		return pb.ExplainDerivation_EXPLAIN_DERIVATION_MANIFEST_WEIGHTS
	default:
		return pb.ExplainDerivation_EXPLAIN_DERIVATION_UNSPECIFIED
	}
}

func resolveFallbackCostModel(in explainTreeInput) planner.StepCostModel {
	if in.HasCostModel {
		return in.CostModel
	}
	cm := planner.StepCostModel{
		IsGPU:        in.Estimate.GetIsGpu(),
		StepGraph:    in.Estimate.GetIsGpu(),
		ExpertDevice: "CPU",
		LayerExperts: map[int]planner.LayerExpertCost{},
	}
	if in.Estimate.GetIsGpu() {
		if acc := in.Estimate.GetAccelerator(); acc != "" {
			cm.DenseDevice = fmt.Sprintf("GPU (%s)", acc)
		} else {
			cm.DenseDevice = "GPU"
		}
	} else if threads := in.Estimate.GetCpuThreads(); threads > 0 {
		cm.DenseDevice = fmt.Sprintf("CPU (%d vCPU)", threads)
	} else {
		cm.DenseDevice = "CPU"
	}
	return cm
}

func collectSegmentSpecs(tree *planpb.ModelTree) []explainSegmentSpec {
	if tree == nil {
		return nil
	}
	out := make([]explainSegmentSpec, 0, len(tree.GetSegments()))
	for _, seg := range tree.GetSegments() {
		out = append(out, explainSegmentSpec{
			name:       seg.GetName(),
			host:       seg.GetHost(),
			run:        seg.GetRun(),
			packageKey: seg.GetPackageKey(),
		})
	}
	return out
}

func denseSegmentBounds(segs []explainSegmentSpec) (int, int) {
	first, last := 0, 0
	found := false
	for i, s := range segs {
		if !s.host {
			if !found {
				first = i
				found = true
			}
			last = i
		}
	}
	return first, last
}

type overheadSpec struct {
	// idPrefix distinguishes overhead nodes by kind.
	idPrefix string
	// perSegLabel is the node label when attached to individual segments.
	perSegLabel string
	// perSegDetail explains one per-segment overhead entry.
	perSegDetail string
	// rootLabelFmt formats the aggregate root node label given expectedCount.
	rootLabelFmt string
	// rootDetailFmt formats the aggregate root node detail given unitMs.
	rootDetailFmt string
	// device names the device incurring this overhead.
	device string
	// unitMs is the modeled latency per occurrence in milliseconds.
	unitMs float64
	// expectedCount is the number of occurrences priced by the cost model.
	expectedCount int
	// matchHost selects host segments when true and dense segments when false.
	matchHost bool
}

func buildCostModelOverheads(
	art *explainArtifactData,
	segs []explainSegmentSpec,
	cm planner.StepCostModel,
) (map[int][]*pb.ExplainNode, []*pb.ExplainNode) {
	bySeg := make(map[int][]*pb.ExplainNode)
	var rootOverheads []*pb.ExplainNode
	if !art.hasInventory {
		return bySeg, rootOverheads
	}

	hostOps := len(art.externalExperts) + len(art.externalEngram)
	if hostOps > 0 && cm.CrossingMs > 0 {
		rootOverheads = appendDistributedOverhead(bySeg, rootOverheads, segs, overheadSpec{
			idPrefix:      "crossing",
			perSegLabel:   "Host dispatch crossing",
			perSegDetail:  "GPU/host flag synchronization",
			rootLabelFmt:  "Host dispatch crossings (×%d)",
			rootDetailFmt: "%.3f ms per host op",
			device:        cm.ExpertDevice,
			unitMs:        cm.CrossingMs,
			expectedCount: hostOps,
			matchHost:     true,
		})
	}
	if !cm.StepGraph && cm.SegmentMs > 0 {
		rootOverheads = appendDistributedOverhead(bySeg, rootOverheads, segs, overheadSpec{
			idPrefix:      "launch",
			perSegLabel:   "Segment launch overhead",
			perSegDetail:  "eager/package segment dispatch (no step graph)",
			rootLabelFmt:  "Segment launch overhead (×%d)",
			rootDetailFmt: "%.2f ms per dense segment (no step graph)",
			device:        cm.DenseDevice,
			unitMs:        cm.SegmentMs,
			expectedCount: hostOps + 1,
			matchHost:     false,
		})
	}
	if cm.ICICollectiveMs > 0 {
		iciNode := newOverheadNode(
			"overhead-ici",
			fmt.Sprintf("TPU ICI collectives (%d-way TP)", cm.TensorParallelDegree),
			"inter-chip all_reduce and all_gather across TPU ICI mesh",
			cm.DenseDevice,
			cm.ICICollectiveMs,
		)
		iciNode.Bottleneck = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_NETWORK
		rootOverheads = append(rootOverheads, iciNode)
	}
	return bySeg, rootOverheads
}

func appendDistributedOverhead(
	bySeg map[int][]*pb.ExplainNode,
	rootOverheads []*pb.ExplainNode,
	segs []explainSegmentSpec,
	spec overheadSpec,
) []*pb.ExplainNode {
	var matching []int
	for i, s := range segs {
		if s.host == spec.matchHost {
			matching = append(matching, i)
		}
	}
	if len(matching) == spec.expectedCount {
		for _, segIdx := range matching {
			bySeg[segIdx] = append(bySeg[segIdx], newOverheadNode(
				fmt.Sprintf("seg-%d-%s", segIdx, spec.idPrefix),
				spec.perSegLabel,
				spec.perSegDetail,
				spec.device,
				spec.unitMs,
			))
		}
		return rootOverheads
	}
	return append(rootOverheads, newOverheadNode(
		"overhead-"+spec.idPrefix,
		fmt.Sprintf(spec.rootLabelFmt, spec.expectedCount),
		fmt.Sprintf(spec.rootDetailFmt, spec.unitMs),
		spec.device,
		float64(spec.expectedCount)*spec.unitMs,
	))
}

func newOverheadNode(id, label, detail, device string, predictedMs float64) *pb.ExplainNode {
	return &pb.ExplainNode{
		Id:          id,
		Label:       label,
		Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OVERHEAD,
		Detail:      detail,
		PredictedMs: predictedMs,
		Device:      device,
		Bottleneck:  pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH,
		LayerIndex:  -1,
		LayerStart:  -1,
		LayerEnd:    -1,
		RepeatCount: 1,
	}
}

func buildSegmentExplainNode(
	segIdx int,
	seg explainSegmentSpec,
	segOps []explainOpEntry,
	segOverheads []*pb.ExplainNode,
	ctx explainLayerContext,
) (*pb.ExplainNode, []int, int) {
	stageOps, layerOps := partitionSegmentOps(segOps)

	var children []*pb.ExplainNode
	for _, stageName := range []string{stageEmbeddings, stagePerLayerEmbedding} {
		if entries := stageOps[stageName]; len(entries) > 0 {
			children = append(children, buildStageNode(segIdx, stageName, entries))
		}
	}

	layerIndices := make([]int, 0, len(layerOps))
	for idx := range layerOps {
		layerIndices = append(layerIndices, idx)
	}
	slices.Sort(layerIndices)

	layerNodes := make([]*pb.ExplainNode, 0, len(layerIndices))
	for _, lIdx := range layerIndices {
		variant := deriveLayerVariant(lIdx, ctx)
		layerNodes = append(layerNodes, buildLayerNode(segIdx, lIdx, variant, ctx.layerHasMoE[lIdx], layerOps[lIdx]))
	}
	collapsed := collapseContiguousLayers(segIdx, layerNodes)
	children = append(children, collapsed...)

	for _, stageName := range []string{stageFinalNormLMHead, stageOther} {
		if entries := stageOps[stageName]; len(entries) > 0 {
			children = append(children, buildStageNode(segIdx, stageName, entries))
		}
	}
	children = append(children, segOverheads...)

	detail := formatSegmentDetail(seg)
	segNode := &pb.ExplainNode{
		Id:          fmt.Sprintf("seg-%d-%s", segIdx, seg.name),
		Label:       seg.name,
		Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_SEGMENT,
		Detail:      detail,
		SegmentRun:  seg.run,
		PackageKey:  seg.packageKey,
		LayerIndex:  -1,
		LayerStart:  -1,
		LayerEnd:    -1,
		RepeatCount: 1,
		Children:    children,
	}
	return segNode, layerIndices, len(collapsed)
}

func partitionSegmentOps(segOps []explainOpEntry) (map[string][]explainOpEntry, map[int][]explainOpEntry) {
	stageOps := make(map[string][]explainOpEntry)
	layerOps := make(map[int][]explainOpEntry)
	for _, entry := range segOps {
		if entry.layerIdx >= 0 {
			layerOps[entry.layerIdx] = append(layerOps[entry.layerIdx], entry)
		} else {
			stageOps[entry.stage] = append(stageOps[entry.stage], entry)
		}
	}
	return stageOps, layerOps
}

func formatSegmentDetail(seg explainSegmentSpec) string {
	detail := formatSegmentRunLabel(seg.run)
	if !seg.host {
		return detail
	}
	if detail != "" {
		return "host · " + detail
	}
	return "host"
}

func buildStageNode(segIdx int, stageName string, entries []explainOpEntry) *pb.ExplainNode {
	slices.SortFunc(entries, compareExplainOpEntries)
	opNodes := make([]*pb.ExplainNode, 0, len(entries))
	for i, e := range entries {
		opNodes = append(opNodes, makeOpLeafNode(fmt.Sprintf("seg-%d-stage-%s-op-%d", segIdx, slugToken(stageName), i), e))
	}
	return &pb.ExplainNode{
		Id:          fmt.Sprintf("seg-%d-stage-%s", segIdx, slugToken(stageName)),
		Label:       stageName,
		Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_STAGE,
		LayerIndex:  -1,
		LayerStart:  -1,
		LayerEnd:    -1,
		RepeatCount: 1,
		Children:    opNodes,
	}
}

func buildLayerNode(segIdx, layerIdx int, variant string, hasMoE bool, entries []explainOpEntry) *pb.ExplainNode {
	bySubBlock := make(map[string][]explainOpEntry)
	for _, e := range entries {
		sb := e.subBlock
		if sb == subBlockMLPMoE && !hasMoE {
			sb = subBlockMLP
		}
		bySubBlock[sb] = append(bySubBlock[sb], e)
	}

	var subBlocks []*pb.ExplainNode
	for _, sbName := range []string{
		subBlockSelfAttn,
		subBlockNorm,
		subBlockMLPMoE,
		subBlockMLP,
		subBlockPLE,
		subBlockEngram,
		subBlockOther,
	} {
		if sbOps := bySubBlock[sbName]; len(sbOps) > 0 {
			subBlocks = append(subBlocks, buildSubBlockNode(segIdx, layerIdx, sbName, sbOps))
		}
	}

	label := fmt.Sprintf("Layer %d", layerIdx)
	if variant != "" {
		label = fmt.Sprintf("Layer %d (%s)", layerIdx, variant)
	}
	layerNode := &pb.ExplainNode{
		Id:          fmt.Sprintf("seg-%d-layer-%d", segIdx, layerIdx),
		Label:       label,
		Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER,
		Site:        fmt.Sprintf("model.layers.%d", layerIdx),
		LayerIndex:  int32(layerIdx),
		LayerStart:  int32(layerIdx),
		LayerEnd:    int32(layerIdx),
		RepeatCount: 1,
		Variant:     variant,
		Children:    subBlocks,
	}
	rollupExplainNode(layerNode)
	return layerNode
}

func buildSubBlockNode(segIdx, layerIdx int, sbName string, sbOps []explainOpEntry) *pb.ExplainNode {
	slices.SortFunc(sbOps, compareExplainOpEntries)
	opNodes := make([]*pb.ExplainNode, 0, len(sbOps))
	for i, e := range sbOps {
		opNodes = append(opNodes, makeOpLeafNode(fmt.Sprintf("seg-%d-l%d-%s-%d", segIdx, layerIdx, slugToken(sbName), i), e))
	}
	sbNode := &pb.ExplainNode{
		Id:          fmt.Sprintf("seg-%d-l%d-%s", segIdx, layerIdx, slugToken(sbName)),
		Label:       sbName,
		Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_SUB_BLOCK,
		LayerIndex:  int32(layerIdx),
		LayerStart:  -1,
		LayerEnd:    -1,
		RepeatCount: 1,
		Children:    opNodes,
	}
	rollupExplainNode(sbNode)
	return sbNode
}

func makeOpLeafNode(id string, e explainOpEntry) *pb.ExplainNode {
	return &pb.ExplainNode{
		Id:          id,
		Label:       e.label,
		Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OP,
		Detail:      e.detail,
		PredictedMs: e.predictedMs,
		ActiveBytes: e.activeBytes,
		TotalBytes:  e.totalBytes,
		Op:          e.op,
		KernelBody:  e.kernelBody,
		Device:      e.device,
		Bottleneck:  e.bottleneck,
		Site:        e.site,
		LayerIndex:  int32(e.layerIdx),
		LayerStart:  -1,
		LayerEnd:    -1,
		RepeatCount: 1,
	}
}

func collapseContiguousLayers(segIdx int, layers []*pb.ExplainNode) []*pb.ExplainNode {
	if len(layers) == 0 {
		return nil
	}
	var out []*pb.ExplainNode
	for i := 0; i < len(layers); {
		sig := layerStructuralSignature(layers[i])
		j := i + 1
		for j < len(layers) &&
			layers[j].GetLayerIndex() == layers[j-1].GetLayerIndex()+1 &&
			layerStructuralSignature(layers[j]) == sig {
			j++
		}
		run := layers[i:j]
		if len(run) == 1 {
			out = append(out, run[0])
			i = j
			continue
		}

		first := run[0]
		last := run[len(run)-1]
		count := len(run)
		label := fmt.Sprintf("Layers %d–%d (×%d identical)", first.GetLayerIndex(), last.GetLayerIndex(), count)
		if v := first.GetVariant(); v != "" {
			label = fmt.Sprintf("Layers %d–%d (×%d identical · %s)", first.GetLayerIndex(), last.GetLayerIndex(), count, v)
		}

		templateChildren := scaleTemplateSubBlocks(segIdx, first.GetLayerIndex(), last.GetLayerIndex(), first.GetChildren(), count)
		group := &pb.ExplainNode{
			Id:           fmt.Sprintf("seg-%d-layers-%d-%d", segIdx, first.GetLayerIndex(), last.GetLayerIndex()),
			Label:        label,
			Kind:         pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER_GROUP,
			Detail:       fmt.Sprintf("%d identical layers", count),
			PerLayerMs:   first.GetPredictedMs(),
			Device:       first.GetDevice(),
			KernelBody:   first.GetKernelBody(),
			Bottleneck:   first.GetBottleneck(),
			Site:         fmt.Sprintf("model.layers.%d..%d", first.GetLayerIndex(), last.GetLayerIndex()),
			LayerIndex:   -1,
			LayerStart:   first.GetLayerIndex(),
			LayerEnd:     last.GetLayerIndex(),
			RepeatCount:  int32(count),
			Variant:      first.GetVariant(),
			Children:     templateChildren,
			MemberLayers: run,
		}
		rollupExplainNode(group)
		out = append(out, group)
		i = j
	}
	return out
}

func scaleTemplateSubBlocks(segIdx int, start, end int32, template []*pb.ExplainNode, count int) []*pb.ExplainNode {
	out := make([]*pb.ExplainNode, 0, len(template))
	for i, sb := range template {
		ops := make([]*pb.ExplainNode, 0, len(sb.GetChildren()))
		for j, op := range sb.GetChildren() {
			ops = append(ops, &pb.ExplainNode{
				Id:          fmt.Sprintf("seg-%d-g%d-%d-sb%d-op%d", segIdx, start, end, i, j),
				Label:       op.GetLabel(),
				Kind:        op.GetKind(),
				Detail:      op.GetDetail(),
				PerLayerMs:  op.GetPredictedMs(),
				PredictedMs: op.GetPredictedMs() * float64(count),
				ActiveBytes: op.GetActiveBytes() * int64(count),
				TotalBytes:  op.GetTotalBytes() * int64(count),
				Op:          op.GetOp(),
				KernelBody:  op.GetKernelBody(),
				Device:      op.GetDevice(),
				Bottleneck:  op.GetBottleneck(),
				Site:        templatizeLayerSite(op.GetSite()),
				LayerIndex:  -1,
				LayerStart:  start,
				LayerEnd:    end,
				RepeatCount: int32(count),
			})
		}
		sbNode := &pb.ExplainNode{
			Id:          fmt.Sprintf("seg-%d-g%d-%d-sb%d", segIdx, start, end, i),
			Label:       sb.GetLabel(),
			Kind:        sb.GetKind(),
			Detail:      sb.GetDetail(),
			PerLayerMs:  sb.GetPredictedMs(),
			Device:      sb.GetDevice(),
			KernelBody:  sb.GetKernelBody(),
			Bottleneck:  sb.GetBottleneck(),
			LayerIndex:  -1,
			LayerStart:  start,
			LayerEnd:    end,
			RepeatCount: int32(count),
			Children:    ops,
		}
		rollupExplainNode(sbNode)
		out = append(out, sbNode)
	}
	return out
}

func layerStructuralSignature(layer *pb.ExplainNode) string {
	var b strings.Builder
	fmt.Fprintf(&b, "v=%s|d=%s|bn=%d|", layer.GetVariant(), layer.GetDevice(), layer.GetBottleneck())
	for _, sb := range layer.GetChildren() {
		fmt.Fprintf(&b, "sb:%s[", sb.GetLabel())
		for _, op := range sb.GetChildren() {
			fmt.Fprintf(&b, "%s/%s/%s/%s/%d/%d/%d/%.6f/%s;",
				op.GetLabel(),
				op.GetOp(),
				op.GetKernelBody(),
				op.GetDevice(),
				op.GetBottleneck(),
				op.GetActiveBytes(),
				op.GetTotalBytes(),
				op.GetPredictedMs(),
				op.GetDetail(),
			)
		}
		b.WriteString("]")
	}
	return b.String()
}

func rollupExplainNode(n *pb.ExplainNode) {
	if n == nil || len(n.GetChildren()) == 0 {
		return
	}
	var sumMs float64
	var sumActive, sumTotal int64
	bnWeight := make(map[pb.ExplainBottleneck]float64)
	devices := make(map[string]float64)
	var firstDevice string
	var kernelBodies []string
	seenBodies := make(map[string]bool)

	for _, c := range n.GetChildren() {
		rollupExplainNode(c)
		sumMs += c.GetPredictedMs()
		sumActive += c.GetActiveBytes()
		sumTotal += c.GetTotalBytes()
		w := c.GetPredictedMs()
		if w <= 0 {
			w = 1e-9
		}
		if c.GetBottleneck() != pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_UNSPECIFIED {
			bnWeight[c.GetBottleneck()] += w
		}
		if d := c.GetDevice(); d != "" {
			if firstDevice == "" {
				firstDevice = d
			}
			devices[d] += w
		}
		if kb := c.GetKernelBody(); kb != "" && !seenBodies[kb] {
			seenBodies[kb] = true
			kernelBodies = append(kernelBodies, kb)
		}
	}

	n.PredictedMs = sumMs
	n.ActiveBytes = sumActive
	n.TotalBytes = sumTotal
	if n.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER_GROUP && n.GetRepeatCount() > 0 {
		n.PerLayerMs = sumMs / float64(n.GetRepeatCount())
	}
	n.Bottleneck = dominantBottleneck(bnWeight)
	if n.Device == "" {
		if len(devices) == 1 {
			n.Device = firstDevice
		} else if len(devices) > 1 {
			n.Device = dominantDevice(devices)
		}
	}
	if n.KernelBody == "" && len(kernelBodies) == 1 {
		n.KernelBody = kernelBodies[0]
	}
}

func assignPercentOfStep(n *pb.ExplainNode, totalMs float64) {
	if n == nil {
		return
	}
	if totalMs > 0 {
		n.PercentOfStep = 100.0 * n.GetPredictedMs() / totalMs
	} else {
		n.PercentOfStep = 0
	}
	for _, c := range n.GetChildren() {
		assignPercentOfStep(c, totalMs)
	}
	for _, m := range n.GetMemberLayers() {
		assignPercentOfStep(m, totalMs)
	}
}

func dominantBottleneck(weights map[pb.ExplainBottleneck]float64) pb.ExplainBottleneck {
	best := pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_UNSPECIFIED
	bestW := -1.0
	for bn, w := range weights {
		if w > bestW || (w == bestW && bn < best) {
			best = bn
			bestW = w
		}
	}
	return best
}

func dominantDevice(weights map[string]float64) string {
	var best string
	bestW := -1.0
	for dev, w := range weights {
		if w > bestW || (w == bestW && dev < best) {
			best = dev
			bestW = w
		}
	}
	return best
}

func deriveLayerVariant(layerIdx int, ctx explainLayerContext) string {
	var tags []string
	if layerIdx >= 0 && layerIdx < len(ctx.config.LayerTypes) {
		switch lt := strings.TrimSpace(ctx.config.LayerTypes[layerIdx]); lt {
		case "sliding_attention":
			tags = append(tags, "sliding-window")
		case "full_attention":
			tags = append(tags, "full-attention")
		default:
			if lt != "" {
				tags = append(tags, strings.ReplaceAll(lt, "_", "-"))
			}
		}
	}
	if ctx.config.NumKVSharedLayers > 0 && ctx.totalLayersHint > ctx.config.NumKVSharedLayers &&
		layerIdx >= ctx.totalLayersHint-ctx.config.NumKVSharedLayers {
		tags = append(tags, "kv-shared")
	}
	if ctx.modelHasMixedMoE {
		if ctx.layerHasMoE[layerIdx] {
			tags = append(tags, "moe")
		} else {
			tags = append(tags, "dense-mlp")
		}
	}
	if ctx.layerHasEngram[layerIdx] {
		tags = append(tags, "engram")
	}
	if expertCost, ok := ctx.costModel.LayerExperts[layerIdx]; ok {
		if expertCost.Remote {
			tags = append(tags, "remote-experts")
		} else if expertCost.OnGPU {
			tags = append(tags, "gpu-experts")
		}
	}
	return strings.Join(tags, " · ")
}

func detectLayerFeatures(ops []explainOpEntry, art *explainArtifactData) (map[int]bool, map[int]bool) {
	hasMoE := make(map[int]bool)
	hasEngram := make(map[int]bool)
	for l := range art.externalExperts {
		hasMoE[l] = true
	}
	for l := range art.externalEngram {
		hasEngram[l] = true
	}
	for _, op := range ops {
		if op.layerIdx < 0 {
			continue
		}
		if strings.Contains(strings.ToLower(op.site), "experts") || strings.Contains(strings.ToLower(op.op), "moe") {
			hasMoE[op.layerIdx] = true
		}
		if op.subBlock == subBlockEngram || op.op == "vxpu::engram_rows" {
			hasEngram[op.layerIdx] = true
		}
	}
	return hasMoE, hasEngram
}

func detectMaxLayerIndex(ops []explainOpEntry, art *explainArtifactData) int {
	maxIdx := -1
	for _, op := range ops {
		if op.layerIdx > maxIdx {
			maxIdx = op.layerIdx
		}
	}
	for l := range art.externalExperts {
		if l > maxIdx {
			maxIdx = l
		}
	}
	for l := range art.externalEngram {
		if l > maxIdx {
			maxIdx = l
		}
	}
	return maxIdx
}

func hasMixedMoELayers(ops []explainOpEntry, layerHasMoE map[int]bool) bool {
	if len(layerHasMoE) == 0 {
		return false
	}
	seenLayers := make(map[int]bool)
	for _, op := range ops {
		if op.layerIdx >= 0 {
			seenLayers[op.layerIdx] = true
		}
	}
	var withMoE, withoutMoE bool
	for l := range seenLayers {
		if layerHasMoE[l] {
			withMoE = true
		} else {
			withoutMoE = true
		}
	}
	return withMoE && withoutMoE
}

func filterOpsBySegment(ops []explainOpEntry, segIdx int) []explainOpEntry {
	var out []explainOpEntry
	for _, op := range ops {
		if op.segIdx == segIdx {
			out = append(out, op)
		}
	}
	return out
}

func slugToken(s string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(s) {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
		} else {
			b.WriteByte('-')
		}
	}
	out := strings.Trim(b.String(), "-")
	if out == "" {
		return "node"
	}
	return out
}

// formatExplainLatency formats a predicted latency in milliseconds cleanly as
// ms (>= 1 ms) or µs (< 1 ms) for display in the EXPLAIN tree.
func formatExplainLatency(ms float64) string {
	if math.IsNaN(ms) || math.IsInf(ms, 0) || ms <= 0 {
		return "0 µs"
	}
	if ms >= 100 {
		return fmt.Sprintf("%.1f ms", ms)
	}
	if ms >= 1.0 {
		return fmt.Sprintf("%.2f ms", ms)
	}
	us := ms * 1000.0
	if us >= 10 {
		return fmt.Sprintf("%.0f µs", us)
	}
	return fmt.Sprintf("%.1f µs", us)
}

// formatExplainBytes formats byte counts cleanly as GB, MB, KB, or B.
func formatExplainBytes(n int64) string {
	switch {
	case n <= 0:
		return "0 B"
	case n >= 1_000_000_000:
		return fmt.Sprintf("%.2f GB", float64(n)/1e9)
	case n >= 1_000_000:
		return fmt.Sprintf("%.1f MB", float64(n)/1e6)
	case n >= 1_000:
		return fmt.Sprintf("%.1f KB", float64(n)/1e3)
	default:
		return fmt.Sprintf("%d B", n)
	}
}

func formatBottleneckLabel(b pb.ExplainBottleneck) string {
	switch b {
	case pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH:
		return "mem-bw"
	case pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_COMPUTE:
		return "compute"
	case pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH:
		return "launch"
	case pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_NETWORK:
		return "network"
	default:
		return ""
	}
}

func bottleneckBadgeClass(b pb.ExplainBottleneck) string {
	switch b {
	case pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH:
		return "badge-blue"
	case pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_COMPUTE:
		return "badge-purple"
	case pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH:
		return "badge-orange"
	case pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_NETWORK:
		return "badge-red"
	default:
		return "badge-muted"
	}
}

func bottleneckBarClass(b pb.ExplainBottleneck) string {
	switch b {
	case pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH:
		return "bar-membw"
	case pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_COMPUTE:
		return "bar-compute"
	case pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH:
		return "bar-launch"
	case pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_NETWORK:
		return "bar-network"
	default:
		return "bar-membw"
	}
}

func formatExplainDerivationLabel(d pb.ExplainDerivation) string {
	switch d {
	case pb.ExplainDerivation_EXPLAIN_DERIVATION_LOWERED_CALL_SITES:
		return "Lowered Call Sites"
	case pb.ExplainDerivation_EXPLAIN_DERIVATION_MANIFEST_WEIGHTS:
		return "Manifest Weight Hierarchy (compiled segment)"
	case pb.ExplainDerivation_EXPLAIN_DERIVATION_HYBRID:
		return "Lowered Call Sites + Manifest Weights"
	default:
		return "Modeled"
	}
}
