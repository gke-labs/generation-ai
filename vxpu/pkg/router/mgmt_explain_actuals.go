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
	"sort"
	"strings"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	// actualSumEpsilonMs avoids creating spurious near-zero unattributed rows from floating-point rounding.
	actualSumEpsilonMs = 1e-4
	// maxSampleKernelNames bounds the sample kernel names attached to each ExplainNode.
	maxSampleKernelNames = 4
)

type kernelFamily int

const (
	kfOther kernelFamily = iota
	kfInt4Linear
	kfFusedAddRMSNorm
	kfFusedQKNormRope
	kfGQAAttention
	kfMoETopKSoftmax
	kfInt4MoESwiGLU
	kfInt4MoEDown
	kfFP8Linear
	kfHCSinkhorn
	kfGenericGEMM
	kfGenericAttention
	kfGenericNorm
	kfEmbedding
)

type kernelInvocation struct {
	family      kernelFamily
	segment     string
	durationMs  float64
	kernelCount int32
	names       []string
	firstOrder  int
	lastOrder   int
}

type opTarget struct {
	node       *pb.ExplainNode
	layerIndex int
	// stageRole classifies where this op appears relative to layers ("pre", "layer", or "post").
	stageRole     string
	customFamily  kernelFamily
	genericFamily kernelFamily
}

type nodeActualSample struct {
	durationsMs  []float64
	kernelCounts []int32
	method       pb.ExplainAttributionMethod
	confidence   float64
	kernelNames  []string
}

type stepOpAttribution struct {
	durationMs  float64
	kernelCount int32
	method      pb.ExplainAttributionMethod
	confidence  float64
	kernelNames []string
}

type unattributedBucket struct {
	durationMs  float64
	kernelCount int32
	kernelNames []string
}

type unattributedSamples struct {
	durationsMs  []float64
	kernelCounts []int32
	kernelNames  []string
}

type layerAnchorSpan struct {
	first int
	last  int
}

type stepSegmentAttribution struct {
	ops         map[string]*stepOpAttribution
	layerUnattr map[int]*unattributedBucket
	segUnattr   unattributedBucket
	segTotalMs  float64
	segTotalCnt int32
	segmentOnly bool
}

type stepSummaryTotals struct {
	totalKernelMs    float64
	totalKernelCount int32
	stepCudaMs       []float64
	stepWallMs       []float64
}

func isFinitePositive(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

func isFiniteNonNeg(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0
}

// profileHasKernelEvents reports whether profile contains at least one traced
// GPU kernel event with a finite positive duration.
func profileHasKernelEvents(profile *pb.DecodeKernelProfile) bool {
	if profile == nil {
		return false
	}
	for _, st := range profile.GetSteps() {
		for _, ev := range st.GetEvents() {
			if isFinitePositive(ev.GetDurationUs()) {
				return true
			}
		}
	}
	return false
}

// applyExplainActuals aligns raw GPU kernel traces from a live DecodeKernelProfile
// onto an existing modeled ExplainTree. It leaves tree untouched when profile has
// no traced GPU kernel events.
func applyExplainActuals(tree *pb.ExplainTree, profile *pb.DecodeKernelProfile, measuredStepMs float64) {
	if tree == nil || tree.GetRoot() == nil || !profileHasKernelEvents(profile) {
		return
	}

	root := tree.GetRoot()
	segments := collectSegmentNodes(root)
	if len(segments) == 0 {
		return
	}

	steps := profile.GetSteps()
	totals := collectStepTotals(steps)
	totalActualMs := resolveTotalActualMs(measuredStepMs, profile.GetMeasuredStepMs(), totals.stepCudaMs, totals.stepWallMs, totals.totalKernelMs)
	if !isFinitePositive(totalActualMs) {
		return
	}

	segSamples := attributeProfileSegments(steps, segments)
	var totalSegActualMs float64
	var totalSegKernelCnt int32
	for _, seg := range segments {
		applySegmentActuals(seg, segSamples[seg.GetId()])
		totalSegActualMs += seg.GetActualMs()
		totalSegKernelCnt += seg.GetActualKernelCount()
	}

	totalActualMs = appendRootOverheadRemainder(root, totalActualMs, totalSegActualMs, totals.totalKernelMs)
	finalizeExplainTreeActuals(tree, profile, totalActualMs, totals, totalSegKernelCnt)
}

func collectStepTotals(steps []*pb.DecodeStepTrace) stepSummaryTotals {
	stepKernelMs := make([]float64, 0, len(steps))
	stepKernelCounts := make([]int32, 0, len(steps))
	var stepCudaMs, stepWallMs []float64
	for _, st := range steps {
		kSumMs := stepKernelTotalMs(st)
		stepKernelMs = append(stepKernelMs, kSumMs)
		var validCount int32
		for _, ev := range st.GetEvents() {
			if isFinitePositive(ev.GetDurationUs()) {
				validCount++
			}
		}
		stepKernelCounts = append(stepKernelCounts, validCount)
		if isFinitePositive(st.GetCudaEventMs()) {
			stepCudaMs = append(stepCudaMs, st.GetCudaEventMs())
		}
		if isFinitePositive(st.GetWallMs()) {
			stepWallMs = append(stepWallMs, st.GetWallMs())
		}
	}
	return stepSummaryTotals{
		totalKernelMs:    medianFloat64(stepKernelMs),
		totalKernelCount: medianInt32(stepKernelCounts),
		stepCudaMs:       stepCudaMs,
		stepWallMs:       stepWallMs,
	}
}

func attributeProfileSegments(steps []*pb.DecodeStepTrace, segments []*pb.ExplainNode) map[string][]*stepSegmentAttribution {
	segSamples := make(map[string][]*stepSegmentAttribution, len(segments))
	for _, st := range steps {
		bySeg := partitionEventsBySegment(st.GetEvents(), segments)
		for _, seg := range segments {
			attr := attributeSegmentStep(seg, bySeg[seg.GetLabel()])
			segSamples[seg.GetId()] = append(segSamples[seg.GetId()], attr)
		}
	}
	return segSamples
}

func appendRootOverheadRemainder(root *pb.ExplainNode, totalActualMs, totalSegActualMs, totalKernelMs float64) float64 {
	var nonSegRootActualMs float64
	for _, child := range root.GetChildren() {
		if child.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_SEGMENT {
			continue
		}
		if child.ActualMs != nil && isFiniteNonNeg(child.GetActualMs()) {
			nonSegRootActualMs += child.GetActualMs()
		}
	}
	rootChildSum := totalSegActualMs + nonSegRootActualMs
	if rootChildSum > totalActualMs+actualSumEpsilonMs {
		// Defensive guard: if multi-stream overlap or median rounding pushed summed
		// GPU kernel durations slightly above measuredStepMs, raise totalActualMs
		// rather than emitting a negative remainder.
		totalActualMs = rootChildSum
	}
	rootGapMs := totalActualMs - rootChildSum
	if rootGapMs > actualSumEpsilonMs {
		detail := fmt.Sprintf("Gap between %.2f ms/tok measured step and %.2f ms traced GPU kernels (CUDA graph launch, inter-kernel gaps, host loop)", totalActualMs, totalKernelMs)
		root.Children = append(root.Children, &pb.ExplainNode{
			Id:                    root.GetId() + "/unattributed-overhead",
			Label:                 "Launch / Inter-Kernel Gaps & Host Overhead",
			Kind:                  pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED,
			Detail:                detail,
			Device:                root.GetDevice(),
			Bottleneck:            pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH,
			LayerIndex:            -1,
			LayerStart:            -1,
			LayerEnd:              -1,
			RepeatCount:           1,
			ActualMs:              proto.Float64(rootGapMs),
			ActualKernelCount:     0,
			AttributionMethod:     pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_UNATTRIBUTED_OVERHEAD,
			AttributionConfidence: proto.Float64(1.0),
		})
	}
	return totalActualMs
}

func finalizeExplainTreeActuals(
	tree *pb.ExplainTree,
	profile *pb.DecodeKernelProfile,
	totalActualMs float64,
	totals stepSummaryTotals,
	totalSegKernelCnt int32,
) {
	root := tree.GetRoot()
	root.ActualMs = proto.Float64(totalActualMs)
	root.ActualKernelCount = max(totalSegKernelCnt, totals.totalKernelCount)
	root.AttributionMethod = pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_ROLLED_UP
	root.AttributionConfidence = proto.Float64(aggregateConfidence(root.GetChildren()))

	populateActualDerivedFields(root, totalActualMs)

	tree.HasActuals = true
	tree.TotalActualMs = proto.Float64(totalActualMs)
	tree.TotalKernelMs = proto.Float64(totals.totalKernelMs)
	tree.UnattributedMs = proto.Float64(sumUnattributedMs(root))
	tree.TotalKernelCount = totals.totalKernelCount
	tree.ProfiledSteps = int32(len(profile.GetSteps()))
	tree.ProfileBackend = profile.GetBackend()
	tree.ProfileDevice = profile.GetDevice()
	if isFinitePositive(tree.GetTotalPredictedMs()) && tree.GetTotalPredictedMs() > 1e-6 {
		tree.ActualPredictedRatio = proto.Float64(totalActualMs / tree.GetTotalPredictedMs())
	}
}

func resolveTotalActualMs(measuredStepMs, profileMeasuredMs float64, stepCudaMs, stepWallMs []float64, totalKernelMs float64) float64 {
	var total float64
	switch {
	case isFinitePositive(measuredStepMs):
		total = measuredStepMs
	case isFinitePositive(profileMeasuredMs):
		total = profileMeasuredMs
	case len(stepCudaMs) > 0:
		total = medianFloat64(stepCudaMs)
	case len(stepWallMs) > 0:
		total = medianFloat64(stepWallMs)
	case isFinitePositive(totalKernelMs):
		total = totalKernelMs
	}
	if !isFinitePositive(total) {
		return 0
	}
	if isFinitePositive(totalKernelMs) && totalKernelMs > total {
		total = totalKernelMs
	}
	return total
}

func stepKernelTotalMs(st *pb.DecodeStepTrace) float64 {
	if st == nil {
		return 0
	}
	if isFinitePositive(st.GetKernelSumUs()) {
		return st.GetKernelSumUs() / 1000.0
	}
	var sumUs float64
	for _, ev := range st.GetEvents() {
		if isFinitePositive(ev.GetDurationUs()) {
			sumUs += ev.GetDurationUs()
		}
	}
	return sumUs / 1000.0
}

func collectSegmentNodes(root *pb.ExplainNode) []*pb.ExplainNode {
	var out []*pb.ExplainNode
	for _, child := range root.GetChildren() {
		if child.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_SEGMENT {
			out = append(out, child)
		}
	}
	return out
}

func partitionEventsBySegment(events []*pb.DecodeKernelEvent, segments []*pb.ExplainNode) map[string][]*pb.DecodeKernelEvent {
	out := make(map[string][]*pb.DecodeKernelEvent, len(segments))
	known := make(map[string]bool, len(segments))
	for _, seg := range segments {
		known[seg.GetLabel()] = true
	}
	defaultSeg := defaultGPUFallbackSegment(segments)

	for _, ev := range events {
		if !isFinitePositive(ev.GetDurationUs()) {
			continue
		}
		segName := ev.GetSegment()
		if !known[segName] {
			segName = defaultSeg
		}
		out[segName] = append(out[segName], ev)
	}
	return out
}

func defaultGPUFallbackSegment(segments []*pb.ExplainNode) string {
	if len(segments) == 1 {
		return segments[0].GetLabel()
	}
	for _, seg := range segments {
		if !strings.Contains(strings.ToLower(seg.GetDevice()), "cpu") {
			return seg.GetLabel()
		}
	}
	if len(segments) > 0 {
		return segments[0].GetLabel()
	}
	return ""
}

func attributeSegmentStep(seg *pb.ExplainNode, events []*pb.DecodeKernelEvent) *stepSegmentAttribution {
	res := &stepSegmentAttribution{
		ops:         make(map[string]*stepOpAttribution),
		layerUnattr: make(map[int]*unattributedBucket),
	}
	if len(events) == 0 {
		return res
	}
	for _, ev := range events {
		res.segTotalMs += ev.GetDurationUs() / 1000.0
		res.segTotalCnt++
	}

	targets := collectSegmentOpTargets(seg)
	hasSeparateMoESwiGLU, hasCustomTargets := inspectSegmentTargets(targets)
	if !hasCustomTargets {
		return markSegmentOnlyAttribution(res, events)
	}

	invocations := buildKernelInvocations(events, hasSeparateMoESwiGLU)
	matched := make([]bool, len(invocations))

	layerAnchors, matchedCustom := matchCustomCallSites(res, targets, invocations, matched)
	if matchedCustom == 0 {
		return markSegmentOnlyAttribution(res, events)
	}

	matchUnloweredStageAndLayerOps(res, targets, invocations, matched, layerAnchors)
	collectUnmatchedKernels(res, invocations, matched, layerAnchors)
	return res
}

func inspectSegmentTargets(targets []opTarget) (hasSeparateMoESwiGLU, hasCustomTargets bool) {
	for _, t := range targets {
		if t.customFamily == kfInt4MoESwiGLU {
			hasSeparateMoESwiGLU = true
		}
		if t.customFamily != kfOther {
			hasCustomTargets = true
		}
	}
	return hasSeparateMoESwiGLU, hasCustomTargets
}

func markSegmentOnlyAttribution(res *stepSegmentAttribution, events []*pb.DecodeKernelEvent) *stepSegmentAttribution {
	res.segmentOnly = true
	res.segUnattr = unattributedBucket{
		durationMs:  res.segTotalMs,
		kernelCount: res.segTotalCnt,
		kernelNames: topKernelNamesByDuration(events, maxSampleKernelNames),
	}
	return res
}

func matchCustomCallSites(
	res *stepSegmentAttribution,
	targets []opTarget,
	invocations []kernelInvocation,
	matched []bool,
) (map[int]layerAnchorSpan, int) {
	layerAnchors := make(map[int]layerAnchorSpan)
	cursorByFamily := make(map[kernelFamily]int)
	matchedCount := 0

	for _, target := range targets {
		if target.customFamily == kfOther {
			continue
		}
		idx := findNextInvocation(invocations, matched, target.customFamily, cursorByFamily[target.customFamily])
		if idx < 0 {
			continue
		}
		matched[idx] = true
		cursorByFamily[target.customFamily] = idx + 1
		matchedCount++
		addOpAttribution(res, target.node.GetId(), invocations[idx], pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_EXACT_KERNEL, 1.0)
		if target.layerIndex >= 0 {
			span, ok := layerAnchors[target.layerIndex]
			if !ok {
				span = layerAnchorSpan{first: idx, last: idx}
			} else {
				span.first = min(span.first, idx)
				span.last = max(span.last, idx)
			}
			layerAnchors[target.layerIndex] = span
		}
	}
	return layerAnchors, matchedCount
}

func computeLayerAnchorBounds(layerAnchors map[int]layerAnchorSpan) (firstAnchor, lastAnchor int) {
	firstAnchor = math.MaxInt
	lastAnchor = -1
	for _, span := range layerAnchors {
		if span.first < firstAnchor {
			firstAnchor = span.first
		}
		if span.last > lastAnchor {
			lastAnchor = span.last
		}
	}
	return firstAnchor, lastAnchor
}

func matchUnloweredStageAndLayerOps(
	res *stepSegmentAttribution,
	targets []opTarget,
	invocations []kernelInvocation,
	matched []bool,
	layerAnchors map[int]layerAnchorSpan,
) {
	firstLayerAnchor, lastLayerAnchor := computeLayerAnchorBounds(layerAnchors)

	if firstLayerAnchor > 0 && firstLayerAnchor < len(invocations) {
		for _, target := range targets {
			if target.stageRole != "pre" || target.customFamily != kfOther || target.genericFamily == kfOther {
				continue
			}
			if idx := findInvocationInRange(invocations, matched, target.genericFamily, 0, firstLayerAnchor-1); idx >= 0 {
				matched[idx] = true
				addOpAttribution(res, target.node.GetId(), invocations[idx], pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_ORDER_MATCHED, 0.85)
			}
		}
	}

	for _, target := range targets {
		if target.stageRole != "layer" || target.customFamily != kfOther || target.genericFamily == kfOther {
			continue
		}
		span, ok := layerAnchors[target.layerIndex]
		if !ok {
			continue
		}
		if idx := findInvocationInRange(invocations, matched, target.genericFamily, span.first, span.last); idx >= 0 {
			matched[idx] = true
			addOpAttribution(res, target.node.GetId(), invocations[idx], pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_ORDER_MATCHED, 0.85)
		}
	}

	if lastLayerAnchor >= 0 && lastLayerAnchor+1 < len(invocations) {
		postStart := lastLayerAnchor + 1
		postEnd := len(invocations) - 1
		for _, target := range targets {
			if target.stageRole != "post" || target.customFamily != kfOther || target.genericFamily == kfOther {
				continue
			}
			var idx int
			if target.genericFamily == kfGenericGEMM {
				idx = findLargestInvocationInRange(invocations, matched, kfGenericGEMM, postStart, postEnd)
			} else {
				idx = findInvocationInRange(invocations, matched, target.genericFamily, postStart, postEnd)
			}
			if idx >= 0 {
				matched[idx] = true
				addOpAttribution(res, target.node.GetId(), invocations[idx], pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_ORDER_MATCHED, 0.85)
			}
		}
	}
}

func collectUnmatchedKernels(
	res *stepSegmentAttribution,
	invocations []kernelInvocation,
	matched []bool,
	layerAnchors map[int]layerAnchorSpan,
) {
	orderedLayers := make([]int, 0, len(layerAnchors))
	for layerIdx := range layerAnchors {
		orderedLayers = append(orderedLayers, layerIdx)
	}
	sort.Ints(orderedLayers)

	for idx, inv := range invocations {
		if matched[idx] {
			continue
		}
		assignedLayer := -1
		for _, layerIdx := range orderedLayers {
			span := layerAnchors[layerIdx]
			if idx >= span.first && idx <= span.last {
				assignedLayer = layerIdx
				break
			}
		}
		if assignedLayer >= 0 {
			bucket := res.layerUnattr[assignedLayer]
			if bucket == nil {
				bucket = &unattributedBucket{}
				res.layerUnattr[assignedLayer] = bucket
			}
			bucket.durationMs += inv.durationMs
			bucket.kernelCount += inv.kernelCount
			bucket.kernelNames = appendUniqueNames(bucket.kernelNames, inv.names, maxSampleKernelNames)
		} else {
			res.segUnattr.durationMs += inv.durationMs
			res.segUnattr.kernelCount += inv.kernelCount
			res.segUnattr.kernelNames = appendUniqueNames(res.segUnattr.kernelNames, inv.names, maxSampleKernelNames)
		}
	}
}

func addOpAttribution(res *stepSegmentAttribution, nodeID string, inv kernelInvocation, method pb.ExplainAttributionMethod, confidence float64) {
	entry := res.ops[nodeID]
	if entry == nil {
		entry = &stepOpAttribution{}
		res.ops[nodeID] = entry
	}
	entry.durationMs += inv.durationMs
	entry.kernelCount += inv.kernelCount
	entry.method = method
	entry.confidence = confidence
	entry.kernelNames = appendUniqueNames(entry.kernelNames, inv.names, maxSampleKernelNames)
}

func collectSegmentOpTargets(seg *pb.ExplainNode) []opTarget {
	var out []opTarget
	seenLayer := false
	for _, child := range seg.GetChildren() {
		switch child.GetKind() {
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_STAGE:
			role := "pre"
			if seenLayer {
				role = "post"
			}
			collectStageOps(child, role, &out)
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER_GROUP:
			seenLayer = true
			for _, member := range child.GetMemberLayers() {
				collectLayerOps(member, &out)
			}
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER:
			seenLayer = true
			collectLayerOps(child, &out)
		}
	}
	return out
}

func collectStageOps(stage *pb.ExplainNode, role string, out *[]opTarget) {
	for _, child := range stage.GetChildren() {
		switch child.GetKind() {
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_SUB_BLOCK:
			for _, op := range child.GetChildren() {
				if op.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OP {
					*out = append(*out, makeOpTarget(op, -1, role))
				}
			}
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OP:
			*out = append(*out, makeOpTarget(child, -1, role))
		}
	}
}

func collectLayerOps(layer *pb.ExplainNode, out *[]opTarget) {
	layerIdx := int(layer.GetLayerIndex())
	for _, sub := range layer.GetChildren() {
		if sub.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_SUB_BLOCK {
			for _, op := range sub.GetChildren() {
				if op.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OP {
					*out = append(*out, makeOpTarget(op, layerIdx, "layer"))
				}
			}
		} else if sub.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OP {
			*out = append(*out, makeOpTarget(sub, layerIdx, "layer"))
		}
	}
}

func makeOpTarget(op *pb.ExplainNode, layerIdx int, role string) opTarget {
	return opTarget{
		node:          op,
		layerIndex:    layerIdx,
		stageRole:     role,
		customFamily:  customFamilyForOp(op),
		genericFamily: genericFamilyForOp(op),
	}
}

func customFamilyForOp(op *pb.ExplainNode) kernelFamily {
	name := strings.ToLower(strings.TrimSpace(op.GetOp()))
	switch name {
	case "vxpu::int4_linear":
		return kfInt4Linear
	case "vxpu::fused_add_rmsnorm", "vxpu::rms_norm", "vxpu::rmsnorm":
		return kfFusedAddRMSNorm
	case "vxpu::fused_qk_norm_rope":
		return kfFusedQKNormRope
	case "vxpu::gqa_attention":
		return kfGQAAttention
	case "vxpu::moe_topk_softmax":
		return kfMoETopKSoftmax
	case "vxpu::int4_moe_swiglu":
		return kfInt4MoESwiGLU
	case "vxpu::int4_moe":
		return kfInt4MoEDown
	case "vxpu::fp8_linear":
		return kfFP8Linear
	case "vxpu::hc_sinkhorn":
		return kfHCSinkhorn
	default:
		return kfOther
	}
}

func genericFamilyForOp(op *pb.ExplainNode) kernelFamily {
	opName := strings.ToLower(op.GetOp())
	label := strings.ToLower(op.GetLabel())
	site := strings.ToLower(op.GetSite())
	switch {
	case strings.Contains(opName, "embed") || strings.Contains(label, "embed") || strings.Contains(site, "embed_tokens"):
		return kfEmbedding
	case strings.Contains(opName, "norm") || strings.Contains(label, "norm") || strings.Contains(site, "layernorm"):
		return kfGenericNorm
	case strings.Contains(opName, "linear") || strings.Contains(opName, "lm_head") ||
		strings.Contains(label, "proj") || strings.Contains(label, "gate") || strings.Contains(label, "lm_head"):
		return kfGenericGEMM
	case strings.Contains(opName, "attn") || strings.Contains(label, "attention"):
		return kfGenericAttention
	default:
		return kfOther
	}
}

func classifyKernelSymbol(name string) kernelFamily {
	lower := strings.ToLower(name)
	switch {
	case strings.Contains(lower, "int4_gemv") || strings.Contains(lower, "int4_gemm") || strings.Contains(lower, "int4_linear"):
		return kfInt4Linear
	case strings.Contains(lower, "fused_add_rmsnorm"):
		return kfFusedAddRMSNorm
	case strings.Contains(lower, "fused_qk_norm_rope"):
		return kfFusedQKNormRope
	case strings.Contains(lower, "gqa_decode_") || strings.Contains(lower, "gqa_attention"):
		return kfGQAAttention
	case strings.Contains(lower, "moe_topk_softmax"):
		return kfMoETopKSoftmax
	case strings.Contains(lower, "int4_moe_swiglu"):
		return kfInt4MoESwiGLU
	case strings.Contains(lower, "int4_moe_down_proj") || strings.Contains(lower, "int4_moe_reduce"):
		return kfInt4MoEDown
	case strings.Contains(lower, "fp8_linear") || strings.Contains(lower, "fp8_gemv") || strings.Contains(lower, "fp8_gemm"):
		return kfFP8Linear
	case strings.Contains(lower, "hc_sinkhorn"):
		return kfHCSinkhorn
	case strings.Contains(lower, "flash_fwd") || strings.Contains(lower, "fmha") ||
		strings.Contains(lower, "efficient_attention") || strings.Contains(lower, "scaled_dot_product"):
		return kfGenericAttention
	case strings.Contains(lower, "nvjet_") || strings.Contains(lower, "ampere_") ||
		strings.Contains(lower, "ada_") || strings.Contains(lower, "hopper_") ||
		strings.Contains(lower, "sm80_") || strings.Contains(lower, "sm89_") ||
		strings.Contains(lower, "sm90_") || strings.Contains(lower, "cutlass_") ||
		strings.Contains(lower, "cublas") || strings.Contains(lower, "gemv") ||
		strings.Contains(lower, "gemm") || strings.Contains(lower, "triton_red_fused_mv") ||
		strings.Contains(lower, "triton_tem_fused_mm") || strings.Contains(lower, "triton_tem_fused_addmm"):
		return kfGenericGEMM
	case strings.Contains(lower, "rmsnorm") || strings.Contains(lower, "layernorm") || strings.Contains(lower, "layer_norm"):
		return kfGenericNorm
	case strings.Contains(lower, "embedding") || strings.Contains(lower, "index_elementwise"):
		return kfEmbedding
	default:
		return kfOther
	}
}

func buildKernelInvocations(events []*pb.DecodeKernelEvent, hasSeparateMoESwiGLU bool) []kernelInvocation {
	var out []kernelInvocation
	for i := 0; i < len(events); i++ {
		ev := events[i]
		fam := classifyKernelSymbol(ev.GetName())
		if !hasSeparateMoESwiGLU && fam == kfInt4MoESwiGLU {
			fam = kfInt4MoEDown
		}
		inv := kernelInvocation{
			family:      fam,
			segment:     ev.GetSegment(),
			durationMs:  ev.GetDurationUs() / 1000.0,
			kernelCount: 1,
			names:       []string{ev.GetName()},
			firstOrder:  int(ev.GetOrder()),
			lastOrder:   int(ev.GetOrder()),
		}
		for i+1 < len(events) && shouldMergeConsecutiveKernel(fam, ev.GetName(), events[i+1].GetName(), hasSeparateMoESwiGLU) {
			i++
			next := events[i]
			inv.durationMs += next.GetDurationUs() / 1000.0
			inv.kernelCount++
			inv.names = appendUniqueNames(inv.names, []string{next.GetName()}, maxSampleKernelNames)
			inv.lastOrder = int(next.GetOrder())
			ev = next
		}
		out = append(out, inv)
	}
	return out
}

func shouldMergeConsecutiveKernel(fam kernelFamily, prevName, nextName string, hasSeparateMoESwiGLU bool) bool {
	prevL := strings.ToLower(prevName)
	nextL := strings.ToLower(nextName)
	switch fam {
	case kfGQAAttention:
		return strings.Contains(prevL, "gqa_decode_split_kv_stage1") && strings.Contains(nextL, "gqa_decode_split_kv_reduce")
	case kfInt4MoEDown:
		if strings.Contains(prevL, "int4_moe_down_proj") && strings.Contains(nextL, "int4_moe_reduce") {
			return true
		}
		if !hasSeparateMoESwiGLU && strings.Contains(prevL, "int4_moe_swiglu") && strings.Contains(nextL, "int4_moe_down_proj") {
			return true
		}
		return false
	default:
		return false
	}
}

func findNextInvocation(invocations []kernelInvocation, matched []bool, fam kernelFamily, start int) int {
	for i := start; i < len(invocations); i++ {
		if !matched[i] && invocations[i].family == fam {
			return i
		}
	}
	return -1
}

func findInvocationInRange(invocations []kernelInvocation, matched []bool, fam kernelFamily, start, end int) int {
	if start < 0 {
		start = 0
	}
	if end >= len(invocations) {
		end = len(invocations) - 1
	}
	for i := start; i <= end; i++ {
		if !matched[i] && invocations[i].family == fam {
			return i
		}
	}
	return -1
}

func findLargestInvocationInRange(invocations []kernelInvocation, matched []bool, fam kernelFamily, start, end int) int {
	if start < 0 {
		start = 0
	}
	if end >= len(invocations) {
		end = len(invocations) - 1
	}
	bestIdx := -1
	bestDur := -1.0
	for i := start; i <= end; i++ {
		if !matched[i] && invocations[i].family == fam && invocations[i].durationMs > bestDur {
			bestIdx = i
			bestDur = invocations[i].durationMs
		}
	}
	return bestIdx
}

func applySegmentActuals(seg *pb.ExplainNode, samples []*stepSegmentAttribution) {
	if len(samples) == 0 {
		return
	}

	segTotalsMs := make([]float64, 0, len(samples))
	segTotalCnts := make([]int32, 0, len(samples))
	allSegmentOnly := true
	var segSampleNames []string
	for _, s := range samples {
		segTotalsMs = append(segTotalsMs, s.segTotalMs)
		segTotalCnts = append(segTotalCnts, s.segTotalCnt)
		if !s.segmentOnly {
			allSegmentOnly = false
		}
		segSampleNames = appendUniqueNames(segSampleNames, s.segUnattr.kernelNames, maxSampleKernelNames)
	}
	segMedianMs := medianFloat64(segTotalsMs)
	segMedianCnt := medianInt32(segTotalCnts)
	if !isFinitePositive(segMedianMs) && segMedianCnt == 0 {
		return
	}

	if allSegmentOnly {
		applyMonolithicSegmentActuals(seg, segMedianMs, segMedianCnt, segSampleNames)
		return
	}

	opAgg, layerUnattr, segUnattrCnts := aggregateSegmentSamples(samples)
	segChildActualSum, segChildKernelSum := applySegmentChildActuals(seg, opAgg, layerUnattr)
	segActualMs, segRemainderCnt := appendSegmentUnattributedRemainder(
		seg, segMedianMs, segMedianCnt, segChildActualSum, segChildKernelSum, segUnattrCnts, segSampleNames,
	)

	seg.ActualMs = proto.Float64(segActualMs)
	seg.ActualKernelCount = max(segMedianCnt, segChildKernelSum+max(segRemainderCnt, 0))
	seg.AttributionMethod = pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_ROLLED_UP
	seg.AttributionConfidence = proto.Float64(aggregateConfidence(seg.GetChildren()))
}

func applyMonolithicSegmentActuals(seg *pb.ExplainNode, segMedianMs float64, segMedianCnt int32, segSampleNames []string) {
	seg.ActualMs = proto.Float64(segMedianMs)
	seg.ActualKernelCount = segMedianCnt
	seg.AttributionMethod = pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_SEGMENT_LEVEL
	seg.AttributionConfidence = proto.Float64(1.0)
	seg.ActualKernelNames = segSampleNames
	detail := fmt.Sprintf("Monolithic compiled segment: %d GPU kernels traced (individual fused ops not separately attributed)", segMedianCnt)
	if len(segSampleNames) > 0 {
		detail += " · top: " + strings.Join(segSampleNames, ", ")
	}
	seg.Children = append(seg.Children, &pb.ExplainNode{
		Id:                    seg.GetId() + "/unattributed-compiled",
		Label:                 "Unattributed / Compiled Kernels",
		Kind:                  pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED,
		Detail:                detail,
		Device:                seg.GetDevice(),
		Bottleneck:            pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH,
		LayerIndex:            -1,
		LayerStart:            -1,
		LayerEnd:              -1,
		RepeatCount:           1,
		ActualMs:              proto.Float64(segMedianMs),
		ActualKernelCount:     segMedianCnt,
		AttributionMethod:     pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_SEGMENT_LEVEL,
		AttributionConfidence: proto.Float64(1.0),
		ActualKernelNames:     segSampleNames,
	})
}

func aggregateSegmentSamples(
	samples []*stepSegmentAttribution,
) (map[string]*nodeActualSample, map[int]*unattributedSamples, []int32) {
	opAgg := make(map[string]*nodeActualSample)
	layerUnattr := make(map[int]*unattributedSamples)
	segUnattrCnts := make([]int32, 0, len(samples))

	for _, s := range samples {
		for id, entry := range s.ops {
			agg := opAgg[id]
			if agg == nil {
				agg = &nodeActualSample{
					method:     entry.method,
					confidence: entry.confidence,
				}
				opAgg[id] = agg
			}
			agg.durationsMs = append(agg.durationsMs, entry.durationMs)
			agg.kernelCounts = append(agg.kernelCounts, entry.kernelCount)
			agg.kernelNames = appendUniqueNames(agg.kernelNames, entry.kernelNames, maxSampleKernelNames)
		}
		for layerIdx, bucket := range s.layerUnattr {
			ls := layerUnattr[layerIdx]
			if ls == nil {
				ls = &unattributedSamples{}
				layerUnattr[layerIdx] = ls
			}
			ls.durationsMs = append(ls.durationsMs, bucket.durationMs)
			ls.kernelCounts = append(ls.kernelCounts, bucket.kernelCount)
			ls.kernelNames = appendUniqueNames(ls.kernelNames, bucket.kernelNames, maxSampleKernelNames)
		}
		segUnattrCnts = append(segUnattrCnts, s.segUnattr.kernelCount)
	}
	return opAgg, layerUnattr, segUnattrCnts
}

func applySegmentChildActuals(
	seg *pb.ExplainNode,
	opAgg map[string]*nodeActualSample,
	layerUnattr map[int]*unattributedSamples,
) (float64, int32) {
	var segChildActualSum float64
	var segChildKernelSum int32
	for _, child := range seg.GetChildren() {
		switch child.GetKind() {
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_STAGE:
			applyStageActuals(child, opAgg)
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER:
			applyLayerActuals(child, opAgg, layerUnattr)
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER_GROUP:
			applyLayerGroupActuals(child, opAgg, layerUnattr)
		}
		if child.ActualMs != nil {
			segChildActualSum += child.GetActualMs()
			segChildKernelSum += child.GetActualKernelCount()
		}
	}
	return segChildActualSum, segChildKernelSum
}

func appendSegmentUnattributedRemainder(
	seg *pb.ExplainNode,
	segMedianMs float64,
	segMedianCnt int32,
	segChildActualSum float64,
	segChildKernelSum int32,
	segUnattrCnts []int32,
	segSampleNames []string,
) (float64, int32) {
	segActualMs := max(segMedianMs, segChildActualSum)
	segRemainderMs := segActualMs - segChildActualSum
	segRemainderCnt := max(medianInt32(segUnattrCnts), segMedianCnt-segChildKernelSum)
	if segRemainderMs > actualSumEpsilonMs {
		detail := fmt.Sprintf("Unmatched kernels outside layer anchors (%d kernels)", max(segRemainderCnt, 0))
		if len(segSampleNames) > 0 {
			detail += " · " + strings.Join(segSampleNames, ", ")
		}
		seg.Children = append(seg.Children, &pb.ExplainNode{
			Id:                    seg.GetId() + "/unattributed-kernels",
			Label:                 "Unattributed / Fused Kernels",
			Kind:                  pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED,
			Detail:                detail,
			Device:                seg.GetDevice(),
			Bottleneck:            pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH,
			LayerIndex:            -1,
			LayerStart:            -1,
			LayerEnd:              -1,
			RepeatCount:           1,
			ActualMs:              proto.Float64(segRemainderMs),
			ActualKernelCount:     max(segRemainderCnt, 0),
			AttributionMethod:     pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_UNATTRIBUTED_OVERHEAD,
			AttributionConfidence: proto.Float64(1.0),
			ActualKernelNames:     segSampleNames,
		})
	}
	return segActualMs, segRemainderCnt
}

func applyStageActuals(stage *pb.ExplainNode, opAgg map[string]*nodeActualSample) {
	var totalMs float64
	var totalCnt int32
	anySet := false
	for _, child := range stage.GetChildren() {
		switch child.GetKind() {
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_SUB_BLOCK:
			applySubBlockActuals(child, opAgg)
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OP:
			applyOpActuals(child, opAgg)
		}
		if child.ActualMs != nil {
			anySet = true
			totalMs += child.GetActualMs()
			totalCnt += child.GetActualKernelCount()
		}
	}
	if !anySet {
		return
	}
	stage.ActualMs = proto.Float64(totalMs)
	stage.ActualKernelCount = totalCnt
	stage.AttributionMethod = pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_ROLLED_UP
	stage.AttributionConfidence = proto.Float64(aggregateConfidence(stage.GetChildren()))
}

func applySubBlockActuals(sub *pb.ExplainNode, opAgg map[string]*nodeActualSample) {
	var totalMs float64
	var totalCnt int32
	anySet := false
	for _, op := range sub.GetChildren() {
		if op.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OP {
			applyOpActuals(op, opAgg)
		}
		if op.ActualMs != nil {
			anySet = true
			totalMs += op.GetActualMs()
			totalCnt += op.GetActualKernelCount()
		}
	}
	if !anySet {
		return
	}
	sub.ActualMs = proto.Float64(totalMs)
	sub.ActualKernelCount = totalCnt
	sub.AttributionMethod = pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_ROLLED_UP
	sub.AttributionConfidence = proto.Float64(aggregateConfidence(sub.GetChildren()))
}

func applyOpActuals(op *pb.ExplainNode, opAgg map[string]*nodeActualSample) {
	agg := opAgg[op.GetId()]
	if agg == nil || len(agg.durationsMs) == 0 {
		return
	}
	op.ActualMs = proto.Float64(medianFloat64(agg.durationsMs))
	op.ActualKernelCount = medianInt32(agg.kernelCounts)
	op.AttributionMethod = agg.method
	op.AttributionConfidence = proto.Float64(agg.confidence)
	op.ActualKernelNames = agg.kernelNames
}

func applyLayerActuals(
	layer *pb.ExplainNode,
	opAgg map[string]*nodeActualSample,
	layerUnattr map[int]*unattributedSamples,
) {
	var totalMs float64
	var totalCnt int32
	anySet := false
	for _, child := range layer.GetChildren() {
		switch child.GetKind() {
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_SUB_BLOCK:
			applySubBlockActuals(child, opAgg)
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OP:
			applyOpActuals(child, opAgg)
		}
		if child.ActualMs != nil {
			anySet = true
			totalMs += child.GetActualMs()
			totalCnt += child.GetActualKernelCount()
		}
	}
	layerIdx := int(layer.GetLayerIndex())
	if ls := layerUnattr[layerIdx]; ls != nil && len(ls.durationsMs) > 0 {
		unattrMs := medianFloat64(ls.durationsMs)
		unattrCnt := medianInt32(ls.kernelCounts)
		if unattrMs > actualSumEpsilonMs {
			anySet = true
			totalMs += unattrMs
			totalCnt += unattrCnt
			detail := fmt.Sprintf("Fused or auxiliary kernels inside Layer %d (%d kernels)", layerIdx, unattrCnt)
			if len(ls.kernelNames) > 0 {
				detail += " · " + strings.Join(ls.kernelNames, ", ")
			}
			layer.Children = append(layer.Children, &pb.ExplainNode{
				Id:                    layer.GetId() + "/unattributed-kernels",
				Label:                 "Unattributed / Fused Kernels",
				Kind:                  pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED,
				Detail:                detail,
				Device:                layer.GetDevice(),
				Bottleneck:            pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH,
				LayerIndex:            layer.GetLayerIndex(),
				LayerStart:            -1,
				LayerEnd:              -1,
				RepeatCount:           1,
				ActualMs:              proto.Float64(unattrMs),
				ActualKernelCount:     unattrCnt,
				AttributionMethod:     pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_UNATTRIBUTED_OVERHEAD,
				AttributionConfidence: proto.Float64(0.9),
				ActualKernelNames:     ls.kernelNames,
			})
		}
	}
	if !anySet {
		return
	}
	layer.ActualMs = proto.Float64(totalMs)
	layer.ActualKernelCount = totalCnt
	layer.AttributionMethod = pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_ROLLED_UP
	layer.AttributionConfidence = proto.Float64(aggregateConfidence(layer.GetChildren()))
}

func applyLayerGroupActuals(
	group *pb.ExplainNode,
	opAgg map[string]*nodeActualSample,
	layerUnattr map[int]*unattributedSamples,
) {
	members := group.GetMemberLayers()
	if len(members) == 0 {
		return
	}
	var groupTotalMs float64
	var groupTotalCnt int32
	anySet := false
	for _, member := range members {
		applyLayerActuals(member, opAgg, layerUnattr)
		if member.ActualMs != nil {
			anySet = true
			groupTotalMs += member.GetActualMs()
			groupTotalCnt += member.GetActualKernelCount()
		}
	}
	if !anySet {
		return
	}

	repeatCount := max(int(group.GetRepeatCount()), len(members))
	repF := float64(repeatCount)
	group.ActualMs = proto.Float64(groupTotalMs)
	group.ActualPerLayerMs = proto.Float64(groupTotalMs / repF)
	group.ActualKernelCount = groupTotalCnt
	group.AttributionMethod = pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_ROLLED_UP
	group.AttributionConfidence = proto.Float64(aggregateConfidence(members))

	rollupGroupTemplateChildren(group, members, repF)
	appendGroupUnattributedTemplate(group, members, repeatCount, repF)
}

func rollupGroupTemplateChildren(group *pb.ExplainNode, members []*pb.ExplainNode, repF float64) {
	for childIdx, tmplChild := range group.GetChildren() {
		switch tmplChild.GetKind() {
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_SUB_BLOCK:
			rollupGroupTemplateSubBlock(tmplChild, members, childIdx, repF)
		case pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OP:
			rollupGroupTemplateOp(tmplChild, members, func(member *pb.ExplainNode) *pb.ExplainNode {
				if childIdx < len(member.GetChildren()) {
					return member.GetChildren()[childIdx]
				}
				return nil
			}, repF)
		}
	}
}

func rollupGroupTemplateSubBlock(tmplSub *pb.ExplainNode, members []*pb.ExplainNode, subIdx int, repF float64) {
	var subActualMs float64
	var subKernelCnt int32
	subSet := false
	for opIdx, tmplOp := range tmplSub.GetChildren() {
		if rollupGroupTemplateOp(tmplOp, members, func(member *pb.ExplainNode) *pb.ExplainNode {
			if subIdx >= len(member.GetChildren()) {
				return nil
			}
			mSub := member.GetChildren()[subIdx]
			if opIdx >= len(mSub.GetChildren()) {
				return nil
			}
			return mSub.GetChildren()[opIdx]
		}, repF) {
			subSet = true
			subActualMs += tmplOp.GetActualMs()
			subKernelCnt += tmplOp.GetActualKernelCount()
		}
	}
	if !subSet {
		return
	}
	tmplSub.ActualMs = proto.Float64(subActualMs)
	tmplSub.ActualPerLayerMs = proto.Float64(subActualMs / repF)
	tmplSub.ActualKernelCount = subKernelCnt
	tmplSub.AttributionMethod = pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_ROLLED_UP
	tmplSub.AttributionConfidence = proto.Float64(aggregateConfidence(tmplSub.GetChildren()))
}

func rollupGroupTemplateOp(
	tmplOp *pb.ExplainNode,
	members []*pb.ExplainNode,
	selectOp func(*pb.ExplainNode) *pb.ExplainNode,
	repF float64,
) bool {
	var opSumMs float64
	var opSumCnt int32
	opSet := false
	var opMethod pb.ExplainAttributionMethod
	var confSum float64
	var confCount int
	var names []string

	for _, member := range members {
		mOp := selectOp(member)
		if mOp == nil || mOp.ActualMs == nil {
			continue
		}
		opSet = true
		opSumMs += mOp.GetActualMs()
		opSumCnt += mOp.GetActualKernelCount()
		if opMethod == pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_UNSPECIFIED {
			opMethod = mOp.GetAttributionMethod()
		}
		if mOp.AttributionConfidence != nil {
			confSum += mOp.GetAttributionConfidence()
			confCount++
		}
		names = appendUniqueNames(names, mOp.GetActualKernelNames(), maxSampleKernelNames)
	}
	if !opSet {
		return false
	}
	tmplOp.ActualMs = proto.Float64(opSumMs)
	tmplOp.ActualPerLayerMs = proto.Float64(opSumMs / repF)
	tmplOp.ActualKernelCount = opSumCnt
	tmplOp.AttributionMethod = opMethod
	if confCount > 0 {
		tmplOp.AttributionConfidence = proto.Float64(confSum / float64(confCount))
	}
	tmplOp.ActualKernelNames = names
	return true
}

func appendGroupUnattributedTemplate(group *pb.ExplainNode, members []*pb.ExplainNode, repeatCount int, repF float64) {
	var unattrSumMs float64
	var unattrSumCnt int32
	var unattrNames []string
	for _, member := range members {
		for _, child := range member.GetChildren() {
			if child.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED && child.ActualMs != nil {
				unattrSumMs += child.GetActualMs()
				unattrSumCnt += child.GetActualKernelCount()
				unattrNames = appendUniqueNames(unattrNames, child.GetActualKernelNames(), maxSampleKernelNames)
			}
		}
	}
	if unattrSumMs <= actualSumEpsilonMs {
		return
	}
	detail := fmt.Sprintf("Fused or auxiliary kernels inside %s (%d kernels total)", group.GetLabel(), unattrSumCnt)
	if len(unattrNames) > 0 {
		detail += " · " + strings.Join(unattrNames, ", ")
	}
	group.Children = append(group.Children, &pb.ExplainNode{
		Id:                    group.GetId() + "/unattributed-kernels",
		Label:                 "Unattributed / Fused Kernels",
		Kind:                  pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED,
		Detail:                detail,
		Device:                group.GetDevice(),
		Bottleneck:            pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH,
		LayerIndex:            -1,
		LayerStart:            group.GetLayerStart(),
		LayerEnd:              group.GetLayerEnd(),
		RepeatCount:           int32(repeatCount),
		ActualMs:              proto.Float64(unattrSumMs),
		ActualPerLayerMs:      proto.Float64(unattrSumMs / repF),
		ActualKernelCount:     unattrSumCnt,
		AttributionMethod:     pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_UNATTRIBUTED_OVERHEAD,
		AttributionConfidence: proto.Float64(0.9),
		ActualKernelNames:     unattrNames,
	})
}

func populateActualDerivedFields(n *pb.ExplainNode, totalActualMs float64) {
	if n == nil {
		return
	}
	if n.ActualMs != nil {
		actual := n.GetActualMs()
		if !isFiniteNonNeg(actual) {
			n.ActualMs = nil
		} else {
			if isFinitePositive(totalActualMs) {
				pct := actual / totalActualMs * 100.0
				if pct > 100.0 {
					pct = 100.0
				}
				n.ActualPercentOfStep = proto.Float64(pct)
			}
			pred := n.GetPredictedMs()
			if isFiniteNonNeg(pred) {
				n.ActualDeltaMs = proto.Float64(actual - pred)
				if pred > 1e-6 {
					n.ActualPredictedRatio = proto.Float64(actual / pred)
				}
			}
		}
	}
	for _, child := range n.GetChildren() {
		populateActualDerivedFields(child, totalActualMs)
	}
	for _, member := range n.GetMemberLayers() {
		populateActualDerivedFields(member, totalActualMs)
	}
}

// sumUnattributedMs returns the total ms accounted for by EXPLAIN_NODE_KIND_UNATTRIBUTED
// nodes across the tree, avoiding double-counting template Children and MemberLayers
// inside EXPLAIN_NODE_KIND_LAYER_GROUP nodes.
func sumUnattributedMs(n *pb.ExplainNode) float64 {
	if n == nil {
		return 0
	}
	if n.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED {
		return n.GetActualMs()
	}
	if n.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_LAYER_GROUP {
		var sum float64
		for _, member := range n.GetMemberLayers() {
			sum += sumUnattributedMs(member)
		}
		return sum
	}
	var sum float64
	for _, child := range n.GetChildren() {
		sum += sumUnattributedMs(child)
	}
	return sum
}

func aggregateConfidence(nodes []*pb.ExplainNode) float64 {
	var weightedSum, weightTotal float64
	for _, n := range nodes {
		if n.ActualMs == nil || n.AttributionConfidence == nil {
			continue
		}
		w := n.GetActualMs()
		if !isFinitePositive(w) {
			continue
		}
		weightedSum += w * n.GetAttributionConfidence()
		weightTotal += w
	}
	if weightTotal <= 0 {
		return 0
	}
	return weightedSum / weightTotal
}

func topKernelNamesByDuration(events []*pb.DecodeKernelEvent, limit int) []string {
	if len(events) == 0 || limit <= 0 {
		return nil
	}
	totals := make(map[string]float64)
	for _, ev := range events {
		name := strings.TrimSpace(ev.GetName())
		if name == "" || !isFinitePositive(ev.GetDurationUs()) {
			continue
		}
		totals[name] += ev.GetDurationUs()
	}
	type pair struct {
		name string
		us   float64
	}
	pairs := make([]pair, 0, len(totals))
	for name, us := range totals {
		pairs = append(pairs, pair{name: name, us: us})
	}
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i].us != pairs[j].us {
			return pairs[i].us > pairs[j].us
		}
		return pairs[i].name < pairs[j].name
	})
	if len(pairs) > limit {
		pairs = pairs[:limit]
	}
	out := make([]string, 0, len(pairs))
	for _, p := range pairs {
		out = append(out, compactKernelName(p.name))
	}
	return out
}

func appendUniqueNames(dst, src []string, limit int) []string {
	for _, s := range src {
		if len(dst) >= limit {
			break
		}
		s = compactKernelName(s)
		if s == "" || slices.Contains(dst, s) {
			continue
		}
		dst = append(dst, s)
	}
	return dst
}

// compactKernelName strips verbose C++ return/template signatures from CUPTI kernel
// names while keeping the recognizable kernel symbol readable in HTML and JSON.
func compactKernelName(name string) string {
	s := strings.TrimSpace(name)
	if s == "" {
		return ""
	}
	if idx := strings.Index(s, "type "); idx >= 0 && strings.Contains(s[:idx], "enable_if") {
		s = strings.TrimSpace(s[idx+len("type "):])
	}
	s = strings.TrimPrefix(s, "void ")
	if paren := strings.IndexByte(s, '('); paren > 0 && !strings.HasPrefix(s, "Memcpy") && !strings.HasPrefix(s, "Memset") {
		if strings.Contains(s[:paren], "::") || strings.Contains(s[:paren], " ") || strings.Contains(s[:paren], "<") {
			s = strings.TrimSpace(s[:paren])
		}
	}
	if angle := strings.IndexByte(s, '<'); angle > 0 {
		s = s[:angle] + "<...>"
	}
	if len(s) > 72 {
		s = s[:69] + "..."
	}
	return s
}

func medianFloat64(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := slices.Clone(vals)
	sort.Float64s(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2.0
}

func medianInt32(vals []int32) int32 {
	if len(vals) == 0 {
		return 0
	}
	cp := slices.Clone(vals)
	slices.Sort(cp)
	return cp[len(cp)/2]
}

// attributionMethodLabel returns a short human-readable label for an EXPLAIN ANALYZE attribution method.
func attributionMethodLabel(m pb.ExplainAttributionMethod) string {
	switch m {
	case pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_EXACT_KERNEL:
		return "exact"
	case pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_ORDER_MATCHED:
		return "order"
	case pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_ROLLED_UP:
		return "rolled up"
	case pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_SEGMENT_LEVEL:
		return "segment"
	case pb.ExplainAttributionMethod_EXPLAIN_ATTRIBUTION_METHOD_UNATTRIBUTED_OVERHEAD:
		return "unattributed"
	default:
		return ""
	}
}

const (
	maxCompileErrorRunes        = 256
	maxSummaryCompileErrorRunes = 96
)

func truncateCompileError(msg string, maxRunes int) string {
	if maxRunes <= 0 {
		return ""
	}
	collapsed := strings.Join(strings.Fields(msg), " ")
	runes := []rune(collapsed)
	if len(runes) <= maxRunes {
		return collapsed
	}
	if maxRunes <= 3 {
		return string(runes[:maxRunes])
	}
	return strings.TrimRight(string(runes[:maxRunes-3]), " ") + "..."
}

func sanitizeSessionFunctionStatsInPlace(stats *pb.SessionFunctionStats) {
	for _, fn := range stats.GetFunctions() {
		if fn == nil {
			continue
		}
		if !isFiniteNonNeg(fn.GetTotalMs()) {
			fn.TotalMs = 0
		}
		if !isFiniteNonNeg(fn.GetMeanMs()) {
			fn.MeanMs = 0
		}
		if !isFiniteNonNeg(fn.GetLastMs()) {
			fn.LastMs = 0
		}
		if !isFiniteNonNeg(fn.GetCompileMs()) {
			fn.CompileMs = 0
		}
		if !isFiniteNonNeg(fn.GetWarmTotalMs()) {
			fn.WarmTotalMs = 0
		}
		if !isFiniteNonNeg(fn.GetWarmMeanMs()) {
			fn.WarmMeanMs = 0
		}
		fn.CompileBackend = strings.TrimSpace(fn.GetCompileBackend())
		fn.CompileError = truncateCompileError(fn.GetCompileError(), maxCompileErrorRunes)
	}
}

func functionCompileStatusLabel(status pb.FunctionCompileStatus) string {
	switch status {
	case pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_DISABLED:
		return "disabled"
	case pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_UNCOMPILED:
		return "uncompiled"
	case pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED:
		return "compiled"
	case pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK:
		return "eager fallback"
	default:
		return ""
	}
}

func functionCompileStatusClass(status pb.FunctionCompileStatus) string {
	switch status {
	case pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_COMPILED:
		return "badge-green"
	case pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK:
		return "badge-red"
	case pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_UNCOMPILED:
		return "badge-orange"
	case pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_DISABLED:
		return "badge-muted"
	default:
		return "badge-muted"
	}
}

func sessionEagerFallbackCount(fns []*pb.FunctionStatsInfo) int {
	n := 0
	for _, fn := range fns {
		if fn.GetCompileStatus() == pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK {
			n++
		}
	}
	return n
}

// applyExplainFunctionStats attaches unified per-function execution statistics
// and handle occupancy from TensorWorker.GetSessionStats to tree. It degrades
// gracefully when stats are absent or unavailable and preserves any existing
// DecodeKernelProfile actuals on tree.
func applyExplainFunctionStats(tree *pb.ExplainTree, stats *pb.SessionFunctionStats) {
	if tree == nil || stats == nil || stats.GetStatsUnavailable() {
		return
	}
	cp := proto.CloneOf(stats)
	sanitizeSessionFunctionStatsInPlace(cp)
	tree.FunctionStats = cp
}

func explainHasFunctionStats(tree *pb.ExplainTree) bool {
	if tree == nil {
		return false
	}
	fs := tree.GetFunctionStats()
	return fs != nil && !fs.GetStatsUnavailable()
}

func formatSessionTiersSummary(tiers []*pb.TierOccupancyInfo) string {
	parts := make([]string, 0, len(tiers))
	for _, t := range tiers {
		if t == nil || (t.GetHandleCount() == 0 && t.GetBytes() == 0) {
			continue
		}
		b := t.GetBytes()
		if b > uint64(math.MaxInt64) {
			b = math.MaxInt64
		}
		parts = append(parts, fmt.Sprintf("%s: %d (%s)", t.GetTier(), t.GetHandleCount(), formatExplainBytes(int64(b))))
	}
	return strings.Join(parts, ", ")
}

func formatSessionFunctionsSummary(fns []*pb.FunctionStatsInfo) string {
	if len(fns) == 0 {
		return ""
	}
	parts := make([]string, 0, len(fns))
	for _, fn := range fns {
		if fn == nil {
			continue
		}
		name := fn.GetName()
		if name == "" {
			name = fmt.Sprintf("#%d", fn.GetHandle())
		}
		if fn.GetFreed() {
			name += " [freed]"
		}
		isFallback := fn.GetCompileStatus() == pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK
		if isFallback {
			if backend := fn.GetCompileBackend(); backend != "" {
				name += fmt.Sprintf(" [eager fallback: %s]", backend)
			} else {
				name += " [eager fallback]"
			}
		}
		var detail string
		switch {
		case fn.GetCallCount() == 0:
			detail = "0 calls"
		case fn.GetCompileMs() > 0 && isFallback && fn.GetWarmCallCount() > 0:
			detail = fmt.Sprintf("%dx, %s eager mean, %s failed compile", fn.GetCallCount(), formatExplainLatency(fn.GetWarmMeanMs()), formatExplainLatency(fn.GetCompileMs()))
		case fn.GetCompileMs() > 0 && isFallback:
			detail = fmt.Sprintf("%dx, %s failed compile", fn.GetCallCount(), formatExplainLatency(fn.GetCompileMs()))
		case fn.GetCompileMs() > 0 && fn.GetWarmCallCount() > 0:
			detail = fmt.Sprintf("%dx, %s warm mean, %s compile", fn.GetCallCount(), formatExplainLatency(fn.GetWarmMeanMs()), formatExplainLatency(fn.GetCompileMs()))
		case fn.GetCompileMs() > 0:
			detail = fmt.Sprintf("%dx, %s compile", fn.GetCallCount(), formatExplainLatency(fn.GetCompileMs()))
		default:
			detail = fmt.Sprintf("%dx, %s mean", fn.GetCallCount(), formatExplainLatency(fn.GetMeanMs()))
		}
		if isFallback && fn.GetCompileError() != "" {
			detail += ": " + truncateCompileError(fn.GetCompileError(), maxSummaryCompileErrorRunes)
		}
		parts = append(parts, fmt.Sprintf("%s (%s)", name, detail))
	}
	return strings.Join(parts, ", ")
}
