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
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
)

var explainLayerPathRE = regexp.MustCompile(`(?:^|\.)(?:layers|h|blocks)\.(\d+)(?:\.(.*))?$`)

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

type explainModelConfig struct {
	ModelType         string   `json:"model_type"`
	LayerTypes        []string `json:"layer_types"`
	NumHiddenLayers   int      `json:"num_hidden_layers"`
	NumKVSharedLayers int      `json:"num_kv_shared_layers"`
	UseDoubleWideMLP  bool     `json:"use_double_wide_mlp"`
	SlidingWindow     int      `json:"sliding_window"`
	NumExperts        int      `json:"num_experts"`
	NumLocalExperts   int      `json:"num_local_experts"`
	NumExpertsPerTok  int      `json:"num_experts_per_tok"`
	TopKExperts       int      `json:"top_k_experts"`
}

type artifactWeightEntry struct {
	rawKey        string
	modulePath    string
	activeBytes   int64
	totalBytes    int64
	dtype         string
	shape         []int
	isStackedMoE  bool
	numExperts    int
	topK          int
	isEmbedLookup bool
	claimed       bool
}

type artifactExternalExpert struct {
	layer       int
	experts     int
	activeBytes int64
	totalBytes  int64
	claimed     bool
}

type artifactExternalEngram struct {
	layer   int
	claimed bool
}

type explainArtifactData struct {
	config          explainModelConfig
	topK            int
	weights         []*artifactWeightEntry
	externalExperts map[int]*artifactExternalExpert
	externalEngram  map[int]*artifactExternalEngram
	hasInventory    bool
}

type explainOpEntry struct {
	segIdx       int
	stage        string
	layerIdx     int // -1 when belonging to a model-level stage rather than a transformer layer
	subBlock     string
	label        string
	site         string
	op           string
	kernelBody   string
	device       string
	detail       string
	bottleneck   pb.ExplainBottleneck
	predictedMs  float64
	activeBytes  int64
	totalBytes   int64
	fromCallSite bool
	orderHint    int
}

type explainSegmentSpec struct {
	name       string
	host       bool
	run        planpb.SegmentRun
	packageKey string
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

	var ops []explainOpEntry
	layerSegIdx := make(map[int]int)
	var callSiteCount, manifestOpCount int

	// 1. Place lowered custom operator call sites from ModelTree segments.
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

	// 2. Place remaining unclaimed artifact weights (e.g. Gemma 4's monolithic
	// compiled segment with 0 call sites, or unlowered embeddings / norms / LM head).
	if art.hasInventory {
		firstDenseSeg, lastDenseSeg := denseSegmentBounds(segs)
		manifestOps := buildUnclaimedWeightOpEntries(art, segs, layerSegIdx, firstDenseSeg, lastDenseSeg, cm)
		manifestOpCount = len(manifestOps)
		ops = append(ops, manifestOps...)
	}

	// 3. Attach fixed hardware cost-model overhead (host crossings and non-step-graph segment launches).
	overheadBySeg, rootOverheads := buildCostModelOverheads(art, segs, cm)

	// 4. When no artifact weight inventory is available (for example, a legacy
	// snapshot containing only ModelTree + Estimate), distribute Estimate.MsPerToken
	// across op leaves so parent/root timings still roll up cleanly.
	if !art.hasInventory && in.Estimate.GetMsPerToken() > 0 && len(ops) > 0 {
		perOp := in.Estimate.GetMsPerToken() / float64(len(ops))
		for i := range ops {
			ops[i].predictedMs = perOp
		}
	}

	// 5. Build nested Segment -> Stage / Layer -> Sub-block -> Op hierarchy.
	layerHasMoE, layerHasEngram := detectLayerFeatures(ops, art)
	maxLayerIdx := detectMaxLayerIndex(ops, art)
	totalLayersHint := max(art.config.NumHiddenLayers, maxLayerIdx+1)
	modelHasMixedMoE := hasMixedMoELayers(ops, layerHasMoE)

	rootChildren := make([]*pb.ExplainNode, 0, len(segs)+len(rootOverheads))
	distinctLayers := make(map[int]bool)
	var totalCollapsedGroups int
	for segIdx, seg := range segs {
		segOps := filterOpsBySegment(ops, segIdx)
		segOverheads := overheadBySeg[segIdx]
		if len(segOps) == 0 && len(segOverheads) == 0 && len(segs) > 1 {
			continue
		}
		segNode, segLayers, groupCount := buildSegmentExplainNode(
			segIdx, seg, segOps, segOverheads,
			art.config, totalLayersHint, layerHasMoE, layerHasEngram, modelHasMixedMoE, cm,
		)
		rootChildren = append(rootChildren, segNode)
		for _, lIdx := range segLayers {
			distinctLayers[lIdx] = true
		}
		totalCollapsedGroups += groupCount
	}
	rootChildren = append(rootChildren, rootOverheads...)

	rootLabel := "Decode Step"
	if in.Model != "" && in.Machine != "" {
		rootLabel = fmt.Sprintf("Decode Step · %s on %s", in.Model, in.Machine)
	} else if in.Model != "" {
		rootLabel = fmt.Sprintf("Decode Step · %s", in.Model)
	}
	root := &pb.ExplainNode{
		Id:          "root",
		Label:       rootLabel,
		Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_MODEL_STEP,
		Device:      cm.DenseDevice,
		LayerIndex:  -1,
		LayerStart:  -1,
		LayerEnd:    -1,
		RepeatCount: 1,
		Children:    rootChildren,
	}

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
		LayerCount:          int32(len(distinctLayers)),
		CollapsedGroupCount: int32(totalCollapsedGroups),
		Root:                root,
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
		IsGPU:                  in.Estimate.GetIsGpu(),
		StepGraph:              in.Estimate.GetIsGpu(),
		LayerExpertMs:          map[int]float64{},
		LayerExpertActiveBytes: map[int]int64{},
		LayerExpertTotalBytes:  map[int]int64{},
		LayerExpertDevice:      map[int]string{},
		LayerExpertRemote:      map[int]bool{},
		LayerExpertOnGPU:       map[int]bool{},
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
	cm.ExpertDevice = "CPU"
	return cm
}

func parseExplainArtifact(manifestJSON, bindingJSON string) *explainArtifactData {
	out := &explainArtifactData{
		externalExperts: make(map[int]*artifactExternalExpert),
		externalEngram:  make(map[int]*artifactExternalEngram),
	}
	if strings.TrimSpace(manifestJSON) == "" && strings.TrimSpace(bindingJSON) == "" {
		return out
	}

	var manifest struct {
		Tensors map[string]struct {
			Length int64  `json:"length"`
			DType  string `json:"dtype"`
			Shape  []int  `json:"shape"`
		} `json:"tensors"`
		Config struct {
			explainModelConfig
			TextConfig *explainModelConfig `json:"text_config"`
		} `json:"config"`
	}
	if strings.TrimSpace(manifestJSON) != "" {
		if err := json.Unmarshal([]byte(manifestJSON), &manifest); err != nil {
			return out
		}
	}

	cfg := manifest.Config.explainModelConfig
	if tc := manifest.Config.TextConfig; tc != nil {
		if len(cfg.LayerTypes) == 0 {
			cfg.LayerTypes = tc.LayerTypes
		}
		if cfg.NumHiddenLayers == 0 {
			cfg.NumHiddenLayers = tc.NumHiddenLayers
		}
		if cfg.NumKVSharedLayers == 0 {
			cfg.NumKVSharedLayers = tc.NumKVSharedLayers
		}
		if !cfg.UseDoubleWideMLP {
			cfg.UseDoubleWideMLP = tc.UseDoubleWideMLP
		}
		if cfg.SlidingWindow == 0 {
			cfg.SlidingWindow = tc.SlidingWindow
		}
		if cfg.NumExperts == 0 {
			cfg.NumExperts = tc.NumExperts
		}
		if cfg.NumLocalExperts == 0 {
			cfg.NumLocalExperts = tc.NumLocalExperts
		}
		if cfg.NumExpertsPerTok == 0 {
			cfg.NumExpertsPerTok = tc.NumExpertsPerTok
		}
		if cfg.TopKExperts == 0 {
			cfg.TopKExperts = tc.TopKExperts
		}
	}
	out.config = cfg
	// Match planner.ReadArtifact's TopK selection for stacked expert byte calculations.
	out.topK = manifest.Config.NumExpertsPerTok
	if manifest.Config.TextConfig != nil && manifest.Config.TextConfig.NumExpertsPerTok > out.topK {
		out.topK = manifest.Config.TextConfig.NumExpertsPerTok
	}

	var binding struct {
		Bound map[string]struct {
			Length int64  `json:"length"`
			DType  string `json:"dtype"`
			Shape  []int  `json:"shape"`
		} `json:"bound"`
		Stacked map[string]struct {
			Parts [][]string `json:"parts"`
			Stack bool       `json:"stack"`
		} `json:"stacked"`
		External struct {
			Experts map[string]map[string]struct {
				Parts [][]string `json:"parts"`
			} `json:"experts"`
			Engram map[string]json.RawMessage `json:"engram"`
		} `json:"external"`
	}
	if strings.TrimSpace(bindingJSON) != "" {
		if err := json.Unmarshal([]byte(bindingJSON), &binding); err != nil {
			return out
		}
	}

	if len(binding.Bound) == 0 && len(binding.Stacked) == 0 && len(binding.External.Experts) == 0 && len(binding.External.Engram) == 0 {
		return out
	}
	out.hasInventory = true

	boundKeys := make([]string, 0, len(binding.Bound))
	for k := range binding.Bound {
		boundKeys = append(boundKeys, k)
	}
	slices.Sort(boundKeys)
	for _, name := range boundKeys {
		t := binding.Bound[name]
		isEmbed := strings.Contains(name, ".embed.") || strings.Contains(name, "embed_tokens")
		active := t.Length
		if isEmbed {
			active = 0
		}
		out.weights = append(out.weights, &artifactWeightEntry{
			rawKey:        name,
			modulePath:    logicalModulePath(name),
			activeBytes:   active,
			totalBytes:    t.Length,
			dtype:         t.DType,
			shape:         t.Shape,
			isEmbedLookup: isEmbed,
		})
	}

	stackedKeys := make([]string, 0, len(binding.Stacked))
	for k := range binding.Stacked {
		stackedKeys = append(stackedKeys, k)
	}
	slices.Sort(stackedKeys)
	for _, name := range stackedKeys {
		s := binding.Stacked[name]
		var total int64
		var dtype string
		var shape []int
		for _, part := range s.Parts {
			for _, tName := range part {
				if mt, ok := manifest.Tensors[tName]; ok {
					total += mt.Length
					if dtype == "" && mt.DType != "" {
						dtype = mt.DType
					}
					if len(shape) == 0 && len(mt.Shape) > 0 {
						shape = mt.Shape
					}
				}
			}
		}
		active := total
		isStackedMoE := s.Stack && len(s.Parts) > 1 && out.topK > 0 && out.topK < len(s.Parts)
		if isStackedMoE {
			active = total * int64(out.topK) / int64(len(s.Parts))
		}
		out.weights = append(out.weights, &artifactWeightEntry{
			rawKey:       name,
			modulePath:   logicalModulePath(name),
			activeBytes:  active,
			totalBytes:   total,
			dtype:        dtype,
			shape:        shape,
			isStackedMoE: isStackedMoE,
			numExperts:   len(s.Parts),
			topK:         out.topK,
		})
	}

	for key, banks := range binding.External.Experts {
		layerIdx, err := strconv.Atoi(key)
		if err != nil {
			continue
		}
		var numExperts int
		var bytesPerExpert int64
		for _, spec := range banks {
			if len(spec.Parts) == 0 {
				continue
			}
			numExperts = len(spec.Parts)
			var bankTotal int64
			for _, part := range spec.Parts {
				for _, tName := range part {
					bankTotal += manifest.Tensors[tName].Length
				}
			}
			bytesPerExpert += bankTotal / int64(len(spec.Parts))
		}
		if numExperts > 0 {
			out.externalExperts[layerIdx] = &artifactExternalExpert{
				layer:       layerIdx,
				experts:     numExperts,
				activeBytes: int64(out.topK) * bytesPerExpert,
				totalBytes:  int64(numExperts) * bytesPerExpert,
			}
		}
	}

	for key := range binding.External.Engram {
		layerIdx, err := strconv.Atoi(key)
		if err != nil {
			continue
		}
		out.externalEngram[layerIdx] = &artifactExternalEngram{layer: layerIdx}
	}

	return out
}

func logicalModulePath(tensorKey string) string {
	// Collapse stacked INT4 expert parameter tensors (gate_qweight, up_scales, down_qzeros, etc.)
	// onto their enclosing experts module so one MoE expert block displays as one logical op.
	for _, suffix := range []string{
		".gate_qweight", ".gate_qzeros", ".gate_scales",
		".up_qweight", ".up_qzeros", ".up_scales",
		".down_qweight", ".down_qzeros", ".down_scales",
		".gate_up_proj", ".down_proj_weight",
	} {
		if strings.HasSuffix(tensorKey, suffix) {
			prefix := strings.TrimSuffix(tensorKey, suffix)
			if strings.HasSuffix(prefix, ".experts") || prefix == "experts" {
				return prefix
			}
		}
	}
	for _, suffix := range []string{
		".weight_scale_inv",
		".weight_scale",
		".input_scale",
		".scale_inv",
		".qweight",
		".qzeros",
		".scales",
		".g_idx",
		".weight",
		".bias",
	} {
		if strings.HasSuffix(tensorKey, suffix) {
			return strings.TrimSuffix(tensorKey, suffix)
		}
	}
	return tensorKey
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

func buildCallSiteOpEntry(
	segIdx int,
	csIdx int,
	seg *planpb.Segment,
	cs *planpb.CallSite,
	art *explainArtifactData,
	cm planner.StepCostModel,
) explainOpEntry {
	site := cs.GetSite()
	op := cs.GetOp()
	body := cs.GetBody()
	if body == "" {
		body = cs.GetPlanSite().GetBody()
	}
	if body == "" {
		body = "default"
	}

	layerIdx, stage, subBlock, shortLabel := classifySiteLocation(site, op, cs.GetNode())
	entry := explainOpEntry{
		segIdx:       segIdx,
		stage:        stage,
		layerIdx:     layerIdx,
		subBlock:     subBlock,
		label:        shortLabel,
		site:         site,
		op:           op,
		kernelBody:   body,
		device:       cm.DenseDevice,
		detail:       cs.GetShapes(),
		bottleneck:   denseBottleneck(cm, 0),
		fromCallSite: true,
		orderHint:    csIdx,
	}

	if op == "vxpu::moe_experts" && layerIdx >= 0 {
		if ext, ok := art.externalExperts[layerIdx]; ok && !ext.claimed {
			ext.claimed = true
			entry.activeBytes = ext.activeBytes
			entry.totalBytes = ext.totalBytes
			if msVal, ok := cm.LayerExpertMs[layerIdx]; ok {
				entry.predictedMs = msVal
			}
			if dev := cm.LayerExpertDevice[layerIdx]; dev != "" {
				entry.device = dev
			} else {
				entry.device = cm.ExpertDevice
			}
			if cm.LayerExpertRemote[layerIdx] {
				entry.bottleneck = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_NETWORK
			} else {
				entry.bottleneck = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH
			}
			if entry.detail == "" && ext.experts > 0 && art.topK > 0 {
				entry.detail = fmt.Sprintf("top-%d of %d experts", art.topK, ext.experts)
			}
			return entry
		}
	}

	if op == "vxpu::engram_rows" && layerIdx >= 0 {
		if eng, ok := art.externalEngram[layerIdx]; ok && !eng.claimed {
			eng.claimed = true
			entry.predictedMs = cm.EngramMs
			entry.device = cm.ExpertDevice
			entry.bottleneck = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH
			if entry.detail == "" {
				entry.detail = "host n-gram table gather"
			}
			return entry
		}
	}

	matched := claimWeightsForCallSite(art, site, op, layerIdx)
	var activeBytes, totalBytes int64
	var detailParts []string
	if entry.detail != "" {
		detailParts = append(detailParts, entry.detail)
	}
	var isMoE bool
	var numExperts, topK int
	for _, w := range matched {
		activeBytes += w.activeBytes
		totalBytes += w.totalBytes
		if w.isStackedMoE {
			isMoE = true
			numExperts = w.numExperts
			topK = w.topK
		}
	}
	if isMoE && numExperts > 0 && topK > 0 {
		detailParts = append(detailParts, fmt.Sprintf("top-%d of %d experts", topK, numExperts))
	}
	entry.activeBytes = activeBytes
	entry.totalBytes = totalBytes
	entry.detail = strings.Join(detailParts, " · ")
	if activeBytes > 0 && cm.DenseBytesPerSec > 0 {
		entry.predictedMs = bytesToMs(activeBytes, cm.DenseBytesPerSec)
		entry.bottleneck = denseBottleneck(cm, activeBytes)
	} else {
		entry.bottleneck = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_COMPUTE
		if entry.detail == "" && op == "vxpu::gqa_attention" {
			entry.detail = "dynamic KV cache"
		}
	}
	if seg.GetHost() && entry.device == cm.DenseDevice && cm.ExpertDevice != "" {
		entry.device = cm.ExpertDevice
	}
	return entry
}

func claimWeightsForCallSite(art *explainArtifactData, site, op string, layerIdx int) []*artifactWeightEntry {
	if !art.hasInventory || site == "" {
		return nil
	}
	var matched []*artifactWeightEntry

	switch op {
	case "vxpu::int4_moe":
		for _, w := range art.weights {
			if w.claimed {
				continue
			}
			if sameOrChildPath(w.rawKey, site) || sameOrChildPath(w.modulePath, site) ||
				(layerIdx >= 0 && strings.HasSuffix(site, ".mlp") && matchesLayerSubPath(w.rawKey, layerIdx, "mlp.experts")) {
				w.claimed = true
				matched = append(matched, w)
			}
		}
		return matched

	case "vxpu::int4_moe_swiglu":
		if layerIdx >= 0 {
			for _, w := range art.weights {
				if w.claimed {
					continue
				}
				if matchesLayerSubPath(w.modulePath, layerIdx, "mlp.gate_proj") || matchesLayerSubPath(w.modulePath, layerIdx, "mlp.up_proj") {
					w.claimed = true
					matched = append(matched, w)
				}
			}
		}
		return matched

	case "vxpu::fused_qk_norm_rope":
		if layerIdx >= 0 {
			for _, w := range art.weights {
				if w.claimed {
					continue
				}
				if matchesLayerSubPath(w.modulePath, layerIdx, "self_attn.q_norm") || matchesLayerSubPath(w.modulePath, layerIdx, "self_attn.k_norm") {
					w.claimed = true
					matched = append(matched, w)
				}
			}
		}
		return matched

	case "vxpu::gqa_attention", "vxpu::moe_topk_softmax":
		return nil
	}

	for _, w := range art.weights {
		if w.claimed {
			continue
		}
		if sameNormalizedPath(w.modulePath, site) || sameNormalizedPath(w.rawKey, site) {
			w.claimed = true
			matched = append(matched, w)
		}
	}
	return matched
}

func buildUnclaimedWeightOpEntries(
	art *explainArtifactData,
	segs []explainSegmentSpec,
	layerSegIdx map[int]int,
	firstDenseSeg int,
	lastDenseSeg int,
	cm planner.StepCostModel,
) []explainOpEntry {
	type groupedModule struct {
		modulePath    string
		activeBytes   int64
		totalBytes    int64
		dtype         string
		shape         []int
		isStackedMoE  bool
		numExperts    int
		topK          int
		isEmbedLookup bool
	}
	groups := make(map[string]*groupedModule)
	var moduleOrder []string

	for _, w := range art.weights {
		if w.claimed {
			continue
		}
		g, exists := groups[w.modulePath]
		if !exists {
			g = &groupedModule{
				modulePath:    w.modulePath,
				dtype:         w.dtype,
				shape:         w.shape,
				isEmbedLookup: w.isEmbedLookup,
			}
			groups[w.modulePath] = g
			moduleOrder = append(moduleOrder, w.modulePath)
		}
		g.activeBytes += w.activeBytes
		g.totalBytes += w.totalBytes
		if w.isStackedMoE {
			g.isStackedMoE = true
			g.numExperts = w.numExperts
			g.topK = w.topK
		}
		if g.dtype == "" && w.dtype != "" {
			g.dtype = w.dtype
		}
		if len(g.shape) == 0 && len(w.shape) > 0 {
			g.shape = w.shape
		}
	}
	slices.Sort(moduleOrder)

	var out []explainOpEntry
	for _, modPath := range moduleOrder {
		g := groups[modPath]
		op := inferLogicalOpName(modPath, g.isStackedMoE, g.isEmbedLookup)
		layerIdx, stage, subBlock, shortLabel := classifySiteLocation(modPath, op, modPath)

		segIdx := firstDenseSeg
		if layerIdx >= 0 {
			if mapped, ok := layerSegIdx[layerIdx]; ok {
				segIdx = mapped
			}
		} else if stage == stageFinalNormLMHead || stage == stageOther {
			segIdx = lastDenseSeg
		}

		var detailParts []string
		if len(g.shape) > 0 {
			detailParts = append(detailParts, formatShapeDetail(g.shape, g.dtype))
		} else if g.dtype != "" {
			detailParts = append(detailParts, g.dtype)
		}
		if g.isStackedMoE && g.numExperts > 0 && g.topK > 0 {
			detailParts = append(detailParts, fmt.Sprintf("top-%d of %d experts", g.topK, g.numExperts))
		}
		if g.isEmbedLookup {
			detailParts = append(detailParts, "indexed lookup (1 row/tok)")
		}

		predMs := bytesToMs(g.activeBytes, cm.DenseBytesPerSec)
		bottleneck := denseBottleneck(cm, g.activeBytes)
		if g.isEmbedLookup {
			bottleneck = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH
		}

		out = append(out, explainOpEntry{
			segIdx:      segIdx,
			stage:       stage,
			layerIdx:    layerIdx,
			subBlock:    subBlock,
			label:       shortLabel,
			site:        modPath,
			op:          op,
			kernelBody:  compiledKernelBodyLabel(segs[segIdx].run),
			device:      cm.DenseDevice,
			detail:      strings.Join(detailParts, " · "),
			bottleneck:  bottleneck,
			predictedMs: predMs,
			activeBytes: g.activeBytes,
			totalBytes:  g.totalBytes,
			orderHint:   canonicalOpOrder(shortLabel),
		})
	}

	// Unclaimed external routed experts (when no host call site claimed them).
	extLayers := make([]int, 0, len(art.externalExperts))
	for l, ext := range art.externalExperts {
		if !ext.claimed {
			extLayers = append(extLayers, l)
		}
	}
	slices.Sort(extLayers)
	for _, l := range extLayers {
		ext := art.externalExperts[l]
		segIdx := firstDenseSeg
		if mapped, ok := layerSegIdx[l]; ok {
			segIdx = mapped
		}
		dev := cm.LayerExpertDevice[l]
		if dev == "" {
			dev = cm.ExpertDevice
		}
		bn := pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH
		if cm.LayerExpertRemote[l] {
			bn = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_NETWORK
		}
		detail := fmt.Sprintf("top-%d of %d external experts", art.topK, ext.experts)
		out = append(out, explainOpEntry{
			segIdx:      segIdx,
			layerIdx:    l,
			subBlock:    subBlockMLPMoE,
			label:       "routed_experts",
			site:        fmt.Sprintf("model.layers.%d.mlp.experts", l),
			op:          "vxpu::moe_experts",
			kernelBody:  "external-expert",
			device:      dev,
			detail:      detail,
			bottleneck:  bn,
			predictedMs: cm.LayerExpertMs[l],
			activeBytes: ext.activeBytes,
			totalBytes:  ext.totalBytes,
			orderHint:   canonicalOpOrder("experts"),
		})
	}

	// Unclaimed external n-gram tables.
	engLayers := make([]int, 0, len(art.externalEngram))
	for l, eng := range art.externalEngram {
		if !eng.claimed {
			engLayers = append(engLayers, l)
		}
	}
	slices.Sort(engLayers)
	for _, l := range engLayers {
		segIdx := firstDenseSeg
		if mapped, ok := layerSegIdx[l]; ok {
			segIdx = mapped
		}
		out = append(out, explainOpEntry{
			segIdx:      segIdx,
			layerIdx:    l,
			subBlock:    subBlockEngram,
			label:       "engram_lookup",
			site:        fmt.Sprintf("model.layers.%d.engram", l),
			op:          "vxpu::engram_rows",
			kernelBody:  "host-engram",
			device:      cm.ExpertDevice,
			detail:      "host n-gram table gather",
			bottleneck:  pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH,
			predictedMs: cm.EngramMs,
			orderHint:   0,
		})
	}

	return out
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
		var hostSegIndices []int
		for i, s := range segs {
			if s.host {
				hostSegIndices = append(hostSegIndices, i)
			}
		}
		if len(hostSegIndices) == hostOps {
			for _, segIdx := range hostSegIndices {
				bySeg[segIdx] = append(bySeg[segIdx], &pb.ExplainNode{
					Id:          fmt.Sprintf("seg-%d-crossing", segIdx),
					Label:       "Host dispatch crossing",
					Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OVERHEAD,
					Detail:      "GPU/host flag synchronization",
					PredictedMs: cm.CrossingMs,
					Device:      cm.ExpertDevice,
					Bottleneck:  pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH,
					LayerIndex:  -1,
					LayerStart:  -1,
					LayerEnd:    -1,
					RepeatCount: 1,
				})
			}
		} else {
			rootOverheads = append(rootOverheads, &pb.ExplainNode{
				Id:          "overhead-crossings",
				Label:       fmt.Sprintf("Host dispatch crossings (×%d)", hostOps),
				Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OVERHEAD,
				Detail:      fmt.Sprintf("%.3f ms per host op", cm.CrossingMs),
				PredictedMs: float64(hostOps) * cm.CrossingMs,
				Device:      cm.ExpertDevice,
				Bottleneck:  pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH,
				LayerIndex:  -1,
				LayerStart:  -1,
				LayerEnd:    -1,
				RepeatCount: 1,
			})
		}
	}

	if !cm.StepGraph && cm.SegmentMs > 0 {
		expectedDenseSegs := hostOps + 1
		var denseSegIndices []int
		for i, s := range segs {
			if !s.host {
				denseSegIndices = append(denseSegIndices, i)
			}
		}
		if len(denseSegIndices) == expectedDenseSegs {
			for _, segIdx := range denseSegIndices {
				bySeg[segIdx] = append(bySeg[segIdx], &pb.ExplainNode{
					Id:          fmt.Sprintf("seg-%d-launch", segIdx),
					Label:       "Segment launch overhead",
					Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OVERHEAD,
					Detail:      "eager/package segment dispatch (no step graph)",
					PredictedMs: cm.SegmentMs,
					Device:      cm.DenseDevice,
					Bottleneck:  pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH,
					LayerIndex:  -1,
					LayerStart:  -1,
					LayerEnd:    -1,
					RepeatCount: 1,
				})
			}
		} else {
			rootOverheads = append(rootOverheads, &pb.ExplainNode{
				Id:          "overhead-segments",
				Label:       fmt.Sprintf("Segment launch overhead (×%d)", expectedDenseSegs),
				Kind:        pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OVERHEAD,
				Detail:      fmt.Sprintf("%.2f ms per dense segment (no step graph)", cm.SegmentMs),
				PredictedMs: float64(expectedDenseSegs) * cm.SegmentMs,
				Device:      cm.DenseDevice,
				Bottleneck:  pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH,
				LayerIndex:  -1,
				LayerStart:  -1,
				LayerEnd:    -1,
				RepeatCount: 1,
			})
		}
	}

	return bySeg, rootOverheads
}

const (
	stageEmbeddings        = "Embeddings"
	stagePerLayerEmbedding = "Per-Layer Embeddings (PLE)"
	stageFinalNormLMHead   = "Final Norm / LM Head"
	stageOther             = "Other / Auxiliary"

	subBlockSelfAttn = "Self-Attention"
	subBlockNorm     = "Norm / Residual"
	subBlockMLPMoE   = "MLP / MoE"
	subBlockMLP      = "MLP"
	subBlockPLE      = "Per-Layer Embedding (PLE)"
	subBlockEngram   = "Engram (N-gram)"
	subBlockOther    = "Other"
)

func parseLayerIndexAndRest(path string) (int, string, bool) {
	m := explainLayerPathRE.FindStringSubmatch(path)
	if m == nil {
		return -1, "", false
	}
	idx, err := strconv.Atoi(m[1])
	if err != nil {
		return -1, "", false
	}
	return idx, m[2], true
}

func classifySiteLocation(path, op, fallbackNode string) (layerIdx int, stage, subBlock, label string) {
	if idx, rest, ok := parseLayerIndexAndRest(path); ok {
		subBlock, label = classifyLayerRest(rest, op, fallbackNode)
		return idx, "", subBlock, label
	}

	lower := strings.ToLower(path)
	switch {
	case strings.Contains(lower, "embed_tokens_per_layer") || strings.Contains(lower, "per_layer_model_projection") || strings.Contains(lower, "per_layer_projection_norm"):
		stage = stagePerLayerEmbedding
	case strings.Contains(lower, "embed_tokens") || strings.Contains(lower, ".embed.") || strings.HasSuffix(lower, "embed") || strings.Contains(lower, "tok_embeddings") || strings.Contains(lower, "rotary_emb"):
		stage = stageEmbeddings
	case strings.Contains(lower, "lm_head") || strings.HasSuffix(lower, ".norm") || lower == "norm" || strings.Contains(lower, "final_layernorm") || strings.Contains(lower, "ln_f"):
		stage = stageFinalNormLMHead
	default:
		stage = stageOther
	}

	label = shortModuleLabel(path, op, fallbackNode)
	return -1, stage, "", label
}

func classifyLayerRest(rest, op, fallbackNode string) (subBlock, label string) {
	lower := strings.ToLower(rest)
	switch {
	case strings.Contains(lower, "engram") || op == "vxpu::engram_rows":
		subBlock = subBlockEngram
	case strings.Contains(lower, "per_layer_input") || strings.Contains(lower, "per_layer_projection") || strings.Contains(lower, "post_per_layer"):
		subBlock = subBlockPLE
	case strings.HasPrefix(lower, "self_attn") || strings.HasPrefix(lower, "attn") || strings.Contains(lower, "attention") ||
		op == "vxpu::gqa_attention" || op == "vxpu::fused_qk_norm_rope":
		subBlock = subBlockSelfAttn
	case strings.HasPrefix(lower, "mlp") || strings.HasPrefix(lower, "ffn") || strings.HasPrefix(lower, "moe") || strings.Contains(lower, "experts") ||
		op == "vxpu::int4_moe" || op == "vxpu::moe_experts" || op == "vxpu::moe_topk_softmax" || op == "vxpu::int4_moe_swiglu":
		subBlock = subBlockMLPMoE
	case strings.Contains(lower, "norm") || strings.Contains(lower, "layer_scalar") || strings.HasPrefix(lower, "ln_") || strings.HasPrefix(lower, "hc"):
		subBlock = subBlockNorm
	default:
		subBlock = subBlockOther
	}

	label = shortLayerOpLabel(rest, op, fallbackNode)
	return subBlock, label
}

func shortLayerOpLabel(rest, op, fallbackNode string) string {
	trimmed := strings.TrimSpace(rest)
	for _, prefix := range []string{"self_attn.", "attn.", "mlp.", "ffn.", "moe.", "engram."} {
		if strings.HasPrefix(trimmed, prefix) {
			trimmed = strings.TrimPrefix(trimmed, prefix)
			break
		}
	}
	// Disambiguate ops whose nn_module_stack points to the enclosing self_attn or mlp block.
	switch trimmed {
	case "", "self_attn", "attn", "mlp", "ffn", "moe":
		if opName := strings.TrimPrefix(op, "vxpu::"); opName != "" && opName != "op" {
			return opName
		}
		if fallbackNode != "" {
			return fallbackNode
		}
	}
	return trimmed
}

func shortModuleLabel(path, op, fallbackNode string) string {
	trimmed := strings.TrimSpace(path)
	if trimmed == "" {
		if opName := strings.TrimPrefix(op, "vxpu::"); opName != "" {
			return opName
		}
		return fallbackNode
	}
	parts := strings.Split(trimmed, ".")
	return parts[len(parts)-1]
}

func buildSegmentExplainNode(
	segIdx int,
	seg explainSegmentSpec,
	segOps []explainOpEntry,
	segOverheads []*pb.ExplainNode,
	cfg explainModelConfig,
	totalLayersHint int,
	layerHasMoE map[int]bool,
	layerHasEngram map[int]bool,
	modelHasMixedMoE bool,
	cm planner.StepCostModel,
) (*pb.ExplainNode, []int, int) {
	stageOps := make(map[string][]explainOpEntry)
	layerOps := make(map[int][]explainOpEntry)

	for _, entry := range segOps {
		if entry.layerIdx >= 0 {
			layerOps[entry.layerIdx] = append(layerOps[entry.layerIdx], entry)
		} else {
			stageOps[entry.stage] = append(stageOps[entry.stage], entry)
		}
	}

	var children []*pb.ExplainNode

	// Pre-layer stages.
	for _, stageName := range []string{stageEmbeddings, stagePerLayerEmbedding} {
		if entries := stageOps[stageName]; len(entries) > 0 {
			children = append(children, buildStageNode(segIdx, stageName, entries))
		}
	}

	// Transformer layers in ascending index order, collapsed when contiguous and identical.
	layerIndices := make([]int, 0, len(layerOps))
	for idx := range layerOps {
		layerIndices = append(layerIndices, idx)
	}
	slices.Sort(layerIndices)

	layerNodes := make([]*pb.ExplainNode, 0, len(layerIndices))
	for _, lIdx := range layerIndices {
		variant := deriveLayerVariant(lIdx, cfg, totalLayersHint, layerHasMoE[lIdx], layerHasEngram[lIdx], modelHasMixedMoE, cm)
		layerNodes = append(layerNodes, buildLayerNode(segIdx, lIdx, variant, layerHasMoE[lIdx], layerOps[lIdx]))
	}
	collapsed := collapseContiguousLayers(segIdx, layerNodes)
	children = append(children, collapsed...)

	// Post-layer stages.
	for _, stageName := range []string{stageFinalNormLMHead, stageOther} {
		if entries := stageOps[stageName]; len(entries) > 0 {
			children = append(children, buildStageNode(segIdx, stageName, entries))
		}
	}

	// Segment-local overhead nodes (such as host crossings or segment launch overhead).
	children = append(children, segOverheads...)

	detail := formatSegmentRunLabel(seg.run)
	if seg.host {
		if detail != "" {
			detail = "host · " + detail
		} else {
			detail = "host"
		}
	}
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

	subBlockOrder := []string{
		subBlockSelfAttn,
		subBlockNorm,
		subBlockMLPMoE,
		subBlockMLP,
		subBlockPLE,
		subBlockEngram,
		subBlockOther,
	}
	var subBlocks []*pb.ExplainNode
	for _, sbName := range subBlockOrder {
		sbOps := bySubBlock[sbName]
		if len(sbOps) == 0 {
			continue
		}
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
		subBlocks = append(subBlocks, sbNode)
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

func deriveLayerVariant(
	layerIdx int,
	cfg explainModelConfig,
	totalLayersHint int,
	hasMoE bool,
	hasEngram bool,
	modelHasMixedMoE bool,
	cm planner.StepCostModel,
) string {
	var tags []string
	if layerIdx >= 0 && layerIdx < len(cfg.LayerTypes) {
		lt := strings.TrimSpace(cfg.LayerTypes[layerIdx])
		switch lt {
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
	if cfg.NumKVSharedLayers > 0 && totalLayersHint > cfg.NumKVSharedLayers && layerIdx >= totalLayersHint-cfg.NumKVSharedLayers {
		tags = append(tags, "kv-shared")
	}
	if modelHasMixedMoE {
		if hasMoE {
			tags = append(tags, "moe")
		} else {
			tags = append(tags, "dense-mlp")
		}
	}
	if hasEngram {
		tags = append(tags, "engram")
	}
	if cm.LayerExpertRemote[layerIdx] {
		tags = append(tags, "remote-experts")
	} else if cm.LayerExpertOnGPU[layerIdx] {
		tags = append(tags, "gpu-experts")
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

func compareExplainOpEntries(a, b explainOpEntry) int {
	if a.fromCallSite && b.fromCallSite {
		return cmp.Compare(a.orderHint, b.orderHint)
	}
	return cmp.Or(
		cmp.Compare(canonicalOpOrder(a.label), canonicalOpOrder(b.label)),
		cmp.Compare(a.label, b.label),
		cmp.Compare(a.op, b.op),
	)
}

func canonicalOpOrder(label string) int {
	switch strings.ToLower(label) {
	case "embed_tokens":
		return 10
	case "embed_tokens_per_layer":
		return 11
	case "per_layer_model_projection":
		return 12
	case "per_layer_projection_norm":
		return 13
	case "input_layernorm":
		return 20
	case "q_proj", "wq_a", "wq_b":
		return 30
	case "k_proj", "wk":
		return 31
	case "v_proj", "wv":
		return 32
	case "q_norm":
		return 33
	case "k_norm":
		return 34
	case "fused_qk_norm_rope":
		return 35
	case "gqa_attention":
		return 36
	case "o_proj", "wo", "wo_a":
		return 37
	case "post_attention_layernorm":
		return 40
	case "pre_feedforward_layernorm":
		return 41
	case "gate", "router":
		return 50
	case "moe_topk_softmax":
		return 51
	case "gate_proj", "w1":
		return 52
	case "up_proj", "w3":
		return 53
	case "int4_moe_swiglu":
		return 54
	case "down_proj", "w2":
		return 55
	case "experts", "routed_experts", "int4_moe", "moe_experts":
		return 56
	case "post_feedforward_layernorm":
		return 60
	case "per_layer_input_gate":
		return 70
	case "per_layer_projection":
		return 71
	case "post_per_layer_input_norm":
		return 72
	case "layer_scalar":
		return 75
	case "norm", "final_layernorm", "ln_f":
		return 80
	case "lm_head":
		return 90
	default:
		return 500
	}
}

func inferLogicalOpName(modulePath string, isStackedMoE, isEmbedLookup bool) string {
	lower := strings.ToLower(modulePath)
	switch {
	case isEmbedLookup:
		return "embedding"
	case isStackedMoE || strings.HasSuffix(lower, ".experts") || lower == "experts":
		return "moe_experts"
	case strings.Contains(lower, "norm") || strings.HasPrefix(lower, "ln_"):
		return "rms_norm"
	case strings.Contains(lower, "layer_scalar"):
		return "residual_scale"
	case strings.Contains(lower, "proj") || strings.HasSuffix(lower, "lm_head") || strings.HasSuffix(lower, ".gate") ||
		strings.Contains(lower, ".wq") || strings.Contains(lower, ".wk") || strings.Contains(lower, ".wv") || strings.Contains(lower, ".wo"):
		return "linear"
	default:
		return "op"
	}
}

func compiledKernelBodyLabel(run planpb.SegmentRun) string {
	switch run {
	case planpb.SegmentRun_SEGMENT_RUN_CAPTURED:
		return "compiled (captured)"
	case planpb.SegmentRun_SEGMENT_RUN_PACKAGE:
		return "compiled (package)"
	case planpb.SegmentRun_SEGMENT_RUN_JIT:
		return "compiled (jit)"
	case planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH:
		return "eager (plain torch)"
	default:
		return "compiled"
	}
}

func denseBottleneck(cm planner.StepCostModel, activeBytes int64) pb.ExplainBottleneck {
	if activeBytes <= 0 {
		return pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_COMPUTE
	}
	if cm.IsGPU {
		return pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH
	}
	return pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_COMPUTE
}

func bytesToMs(n int64, bytesPerSec float64) float64 {
	if n <= 0 || bytesPerSec <= 0 {
		return 0
	}
	return 1e3 * float64(n) / bytesPerSec
}

func sameNormalizedPath(a, b string) bool {
	return normalizeSitePrefix(a) == normalizeSitePrefix(b)
}

func sameOrChildPath(candidate, prefix string) bool {
	ca := normalizeSitePrefix(candidate)
	cp := normalizeSitePrefix(prefix)
	return ca == cp || strings.HasPrefix(ca, cp+".")
}

func normalizeSitePrefix(p string) string {
	p = strings.TrimSpace(p)
	for _, pref := range []string{"model.model.language_model.", "model.language_model.", "language_model.model.", "model."} {
		if strings.HasPrefix(p, pref) {
			return strings.TrimPrefix(p, pref)
		}
	}
	return p
}

func matchesLayerSubPath(path string, layerIdx int, suffix string) bool {
	idx, rest, ok := parseLayerIndexAndRest(path)
	if !ok || idx != layerIdx {
		return false
	}
	return rest == suffix || strings.HasPrefix(rest, suffix+".")
}

func templatizeLayerSite(site string) string {
	if site == "" {
		return ""
	}
	loc := explainLayerPathRE.FindStringSubmatchIndex(site)
	if len(loc) < 4 || loc[2] < 0 || loc[3] < 0 {
		return site
	}
	return site[:loc[2]] + "{i}" + site[loc[3]:]
}

func formatShapeDetail(shape []int, dtype string) string {
	dims := make([]string, len(shape))
	for i, d := range shape {
		dims[i] = strconv.Itoa(d)
	}
	s := "[" + strings.Join(dims, "×") + "]"
	if dtype != "" {
		return s + " " + dtype
	}
	return s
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
