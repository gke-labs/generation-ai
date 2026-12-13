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
	"regexp"
	"slices"
	"strconv"
	"strings"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
)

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

var explainLayerPathRE = regexp.MustCompile(`(?:^|\.)(?:layers|h|blocks)\.(\d+)(?:\.(.*))?$`)

var canonicalOpOrderMap = map[string]int{
	"embed_tokens":               10,
	"embed_tokens_per_layer":     11,
	"per_layer_model_projection": 12,
	"per_layer_projection_norm":  13,
	"input_layernorm":            20,
	"q_proj":                     30,
	"wq_a":                       30,
	"wq_b":                       30,
	"k_proj":                     31,
	"wk":                         31,
	"v_proj":                     32,
	"wv":                         32,
	"q_norm":                     33,
	"k_norm":                     34,
	"fused_qk_norm_rope":         35,
	"paged_kv_write":             36,
	"gqa_attention":              36,
	"paged_gqa_attention":        36,
	"o_proj":                     37,
	"wo":                         37,
	"wo_a":                       37,
	"post_attention_layernorm":   40,
	"pre_feedforward_layernorm":  41,
	"gate":                       50,
	"router":                     50,
	"moe_topk_softmax":           51,
	"gate_proj":                  52,
	"w1":                         52,
	"up_proj":                    53,
	"w3":                         53,
	"int4_moe_swiglu":            54,
	"down_proj":                  55,
	"w2":                         55,
	"experts":                    56,
	"routed_experts":             56,
	"int4_moe":                   56,
	"moe_experts":                56,
	"post_feedforward_layernorm": 60,
	"per_layer_input_gate":       70,
	"per_layer_projection":       71,
	"post_per_layer_input_norm":  72,
	"layer_scalar":               75,
	"norm":                       80,
	"final_layernorm":            80,
	"ln_f":                       80,
	"lm_head":                    90,
}

type explainModelConfig struct {
	// ModelType identifies the architecture family from config.json.
	ModelType string `json:"model_type"`
	// LayerTypes lists per-layer attention kinds such as sliding_attention or full_attention.
	LayerTypes []string `json:"layer_types"`
	// NumHiddenLayers is the configured count of transformer decoder layers.
	NumHiddenLayers int `json:"num_hidden_layers"`
	// NumKVSharedLayers is the count of trailing layers that share KV projections.
	NumKVSharedLayers int `json:"num_kv_shared_layers"`
	// UseDoubleWideMLP reports whether KV-shared layers use double-wide MLPs.
	UseDoubleWideMLP bool `json:"use_double_wide_mlp"`
	// SlidingWindow is the configured sliding attention window length.
	SlidingWindow int `json:"sliding_window"`
	// NumExperts is the configured total routed expert count.
	NumExperts int `json:"num_experts"`
	// NumLocalExperts is the configured local routed expert count.
	NumLocalExperts int `json:"num_local_experts"`
	// NumExpertsPerTok is the number of active routed experts selected per token.
	NumExpertsPerTok int `json:"num_experts_per_tok"`
	// TopKExperts is an alternate config key for active routed experts per token.
	TopKExperts int `json:"top_k_experts"`
}

type manifestTensorMeta struct {
	// Length is the tensor size in bytes.
	Length int64 `json:"length"`
	// DType is the serialized data type name.
	DType string `json:"dtype"`
	// Shape holds the tensor dimensions.
	Shape []int `json:"shape"`
}

type bindingBoundSpec struct {
	// Length is the bound tensor size in bytes.
	Length int64 `json:"length"`
	// DType is the serialized data type name.
	DType string `json:"dtype"`
	// Shape holds the tensor dimensions.
	Shape []int `json:"shape"`
}

type bindingStackedSpec struct {
	// Parts lists tensor names grouped per expert or stacked slice.
	Parts [][]string `json:"parts"`
	// Stack reports whether Parts are stacked along an expert axis.
	Stack bool `json:"stack"`
}

type bindingExternalExpertBank struct {
	// Parts lists tensor names grouped per external routed expert.
	Parts [][]string `json:"parts"`
}

type artifactWeightEntry struct {
	// rawKey is the exact tensor key from binding.json.
	rawKey string
	// modulePath is the logical module path after collapsing parameter suffixes.
	modulePath string
	// activeBytes is the byte count read during one single-token decode step.
	activeBytes int64
	// totalBytes is the total resident byte count for this tensor.
	totalBytes int64
	// dtype is the serialized data type name.
	dtype string
	// shape holds the tensor dimensions.
	shape []int
	// isStackedMoE reports whether this entry is a stacked MoE bank with top-K routing.
	isStackedMoE bool
	// numExperts is the total number of experts in a stacked MoE bank.
	numExperts int
	// topK is the active expert count per token for a stacked MoE bank.
	topK int
	// isEmbedLookup reports whether this tensor is indexed by token ID rather than scanned whole.
	isEmbedLookup bool
	// claimed reports whether a lowered call site has already claimed this weight entry.
	claimed bool
}

type artifactExternalExpert struct {
	// layer is the zero-based transformer layer index.
	layer int
	// experts is the total number of external routed experts in this layer.
	experts int
	// activeBytes is the active weight bytes read per token for top-K routing.
	activeBytes int64
	// totalBytes is the total resident weight bytes across all experts in this layer.
	totalBytes int64
	// claimed reports whether a lowered call site has already claimed this external expert layer.
	claimed bool
}

type artifactExternalEngram struct {
	// layer is the zero-based transformer layer index hosting an n-gram table.
	layer int
	// claimed reports whether a lowered call site has already claimed this engram layer.
	claimed bool
}

type explainArtifactData struct {
	// config holds merged model config metadata from manifest.json.
	config explainModelConfig
	// topK is the active routed expert count matching planner.ReadArtifact.
	topK int
	// weights lists all bound and stacked weight entries in deterministic order.
	weights []*artifactWeightEntry
	// externalExperts maps layer indices to external routed expert metadata.
	externalExperts map[int]*artifactExternalExpert
	// externalEngram maps layer indices to external n-gram table metadata.
	externalEngram map[int]*artifactExternalEngram
	// hasInventory reports whether binding.json contained at least one weight entry.
	hasInventory bool
}

type explainOpEntry struct {
	// segIdx is the index of the owning segment in the plan's segment list.
	segIdx int
	// stage is the model-level stage name when layerIdx is negative.
	stage string
	// layerIdx is the zero-based transformer layer index, or -1 for a model-level stage.
	layerIdx int
	// subBlock is the functional sub-block name inside a transformer layer.
	subBlock string
	// label is the concise leaf display name.
	label string
	// site is the full module or tensor path associated with this op.
	site string
	// op is the canonical operator or logical operation name.
	op string
	// kernelBody is the selected kernel implementation body name.
	kernelBody string
	// device describes the hardware device executing this op.
	device string
	// detail holds secondary metadata such as tensor shapes or expert routing info.
	detail string
	// bottleneck classifies the dominant hardware cost driver for this op.
	bottleneck pb.ExplainBottleneck
	// predictedMs is the modeled single-token decode latency in milliseconds.
	predictedMs float64
	// activeBytes is the weight bytes read per token during decode.
	activeBytes int64
	// totalBytes is the resident weight bytes belonging to this op.
	totalBytes int64
	// fromCallSite reports whether this entry originated from a lowered ModelTree CallSite.
	fromCallSite bool
	// orderHint preserves graph order for lowered call sites or canonical order for manifest ops.
	orderHint int
}

type explainSegmentSpec struct {
	// name is the segment identifier from ModelTree.
	name string
	// host reports whether this segment executes on the host CPU.
	host bool
	// run is the segment execution mode (captured, package, jit, or plain torch).
	run planpb.SegmentRun
	// packageKey is the compiled package key attached to this segment, when present.
	packageKey string
}

type groupedUnclaimedModule struct {
	// modulePath is the logical module path shared by grouped tensors.
	modulePath string
	// activeBytes is the summed active decode bytes across grouped tensors.
	activeBytes int64
	// totalBytes is the summed resident weight bytes across grouped tensors.
	totalBytes int64
	// dtype is the first non-empty dtype seen among grouped tensors.
	dtype string
	// shape is the first non-empty shape seen among grouped tensors.
	shape []int
	// isStackedMoE reports whether any grouped tensor is a stacked MoE bank.
	isStackedMoE bool
	// numExperts is the total expert count for stacked MoE banks.
	numExperts int
	// topK is the active expert count for stacked MoE banks.
	topK int
	// isEmbedLookup reports whether the module is an indexed embedding table.
	isEmbedLookup bool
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
		Tensors map[string]manifestTensorMeta `json:"tensors"`
		Config  struct {
			explainModelConfig
			TextConfig *explainModelConfig `json:"text_config"`
		} `json:"config"`
	}
	if strings.TrimSpace(manifestJSON) != "" {
		if err := json.Unmarshal([]byte(manifestJSON), &manifest); err != nil {
			return out
		}
	}

	out.config = mergeExplainConfig(manifest.Config.explainModelConfig, manifest.Config.TextConfig)
	// Match planner.ReadArtifact's TopK selection for stacked expert byte calculations.
	out.topK = manifest.Config.NumExpertsPerTok
	if manifest.Config.TextConfig != nil && manifest.Config.TextConfig.NumExpertsPerTok > out.topK {
		out.topK = manifest.Config.TextConfig.NumExpertsPerTok
	}

	var binding struct {
		Bound    map[string]bindingBoundSpec   `json:"bound"`
		Stacked  map[string]bindingStackedSpec `json:"stacked"`
		External struct {
			Experts map[string]map[string]bindingExternalExpertBank `json:"experts"`
			Engram  map[string]json.RawMessage                      `json:"engram"`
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
	out.weights = append(out.weights, parseBoundWeights(binding.Bound)...)
	out.weights = append(out.weights, parseStackedWeights(binding.Stacked, manifest.Tensors, out.topK)...)
	out.externalExperts = parseExternalExperts(binding.External.Experts, manifest.Tensors, out.topK)
	out.externalEngram = parseExternalEngram(binding.External.Engram)
	return out
}

func mergeExplainConfig(cfg explainModelConfig, tc *explainModelConfig) explainModelConfig {
	if tc == nil {
		return cfg
	}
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
	return cfg
}

func parseBoundWeights(bound map[string]bindingBoundSpec) []*artifactWeightEntry {
	keys := make([]string, 0, len(bound))
	for k := range bound {
		keys = append(keys, k)
	}
	slices.Sort(keys)

	out := make([]*artifactWeightEntry, 0, len(keys))
	for _, name := range keys {
		t := bound[name]
		isEmbed := strings.Contains(name, ".embed.") || strings.Contains(name, "embed_tokens")
		active := t.Length
		if isEmbed {
			active = 0
		}
		out = append(out, &artifactWeightEntry{
			rawKey:        name,
			modulePath:    logicalModulePath(name),
			activeBytes:   active,
			totalBytes:    t.Length,
			dtype:         t.DType,
			shape:         t.Shape,
			isEmbedLookup: isEmbed,
		})
	}
	return out
}

func parseStackedWeights(stacked map[string]bindingStackedSpec, tensors map[string]manifestTensorMeta, topK int) []*artifactWeightEntry {
	keys := make([]string, 0, len(stacked))
	for k := range stacked {
		keys = append(keys, k)
	}
	slices.Sort(keys)

	out := make([]*artifactWeightEntry, 0, len(keys))
	for _, name := range keys {
		s := stacked[name]
		var total int64
		var dtype string
		var shape []int
		for _, part := range s.Parts {
			for _, tName := range part {
				if mt, ok := tensors[tName]; ok {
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
		isStackedMoE := s.Stack && len(s.Parts) > 1 && topK > 0 && topK < len(s.Parts)
		if isStackedMoE {
			active = total * int64(topK) / int64(len(s.Parts))
		}
		out = append(out, &artifactWeightEntry{
			rawKey:       name,
			modulePath:   logicalModulePath(name),
			activeBytes:  active,
			totalBytes:   total,
			dtype:        dtype,
			shape:        shape,
			isStackedMoE: isStackedMoE,
			numExperts:   len(s.Parts),
			topK:         topK,
		})
	}
	return out
}

func parseExternalExperts(
	experts map[string]map[string]bindingExternalExpertBank,
	tensors map[string]manifestTensorMeta,
	topK int,
) map[int]*artifactExternalExpert {
	out := make(map[int]*artifactExternalExpert, len(experts))
	for key, banks := range experts {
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
					bankTotal += tensors[tName].Length
				}
			}
			bytesPerExpert += bankTotal / int64(len(spec.Parts))
		}
		if numExperts > 0 {
			out[layerIdx] = &artifactExternalExpert{
				layer:       layerIdx,
				experts:     numExperts,
				activeBytes: int64(topK) * bytesPerExpert,
				totalBytes:  int64(numExperts) * bytesPerExpert,
			}
		}
	}
	return out
}

func parseExternalEngram(engram map[string]json.RawMessage) map[int]*artifactExternalEngram {
	out := make(map[int]*artifactExternalEngram, len(engram))
	for key := range engram {
		layerIdx, err := strconv.Atoi(key)
		if err != nil {
			continue
		}
		out[layerIdx] = &artifactExternalEngram{layer: layerIdx}
	}
	return out
}

func logicalModulePath(tensorKey string) string {
	for _, suffix := range []string{
		".weight_scale_inv",
		".weight_scale",
		".input_scale",
		".scale_inv",
		"_scale_inv",
		".qweight",
		".qzeros",
		".scales",
		".scale",
		".g_idx",
		".weight",
		".bias",
	} {
		if strings.HasSuffix(tensorKey, suffix) {
			tensorKey = strings.TrimSuffix(tensorKey, suffix)
			break
		}
	}
	// Collapse stacked expert parameter tensors (gate_qweight, up_scales, down_qzeros,
	// gate_up_proj, down_proj, etc.) onto their enclosing experts module so one MoE
	// expert block displays as one logical op.
	for _, suffix := range []string{
		".gate_qweight", ".gate_qzeros", ".gate_scales",
		".up_qweight", ".up_qzeros", ".up_scales",
		".down_qweight", ".down_qzeros", ".down_scales",
		".gate_up_proj", ".down_proj_weight", ".down_proj",
	} {
		if strings.HasSuffix(tensorKey, suffix) {
			prefix := strings.TrimSuffix(tensorKey, suffix)
			if strings.HasSuffix(prefix, ".experts") || prefix == "experts" {
				return prefix
			}
		}
	}
	return tensorKey
}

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

func classifySiteLocation(path, op, fallbackNode string) (int, string, string, string) {
	if idx, rest, ok := parseLayerIndexAndRest(path); ok {
		subBlock, label := classifyLayerRest(rest, op, fallbackNode)
		return idx, "", subBlock, label
	}

	lower := strings.ToLower(path)
	var stage string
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

	return -1, stage, "", shortModuleLabel(path, op, fallbackNode)
}

func classifyLayerRest(rest, op, fallbackNode string) (string, string) {
	lower := strings.ToLower(rest)
	var subBlock string
	switch {
	case strings.Contains(lower, "engram") || op == "vxpu::engram_rows":
		subBlock = subBlockEngram
	case strings.Contains(lower, "per_layer_input") || strings.Contains(lower, "per_layer_projection") || strings.Contains(lower, "post_per_layer"):
		subBlock = subBlockPLE
	case strings.HasPrefix(lower, "self_attn") || strings.HasPrefix(lower, "attn") || strings.Contains(lower, "attention") ||
		op == "vxpu::gqa_attention" || op == "vxpu::paged_gqa_attention" || op == "vxpu::paged_kv_write" || op == "vxpu::fused_qk_norm_rope":
		subBlock = subBlockSelfAttn
	case strings.HasPrefix(lower, "mlp") || strings.HasPrefix(lower, "ffn") || strings.HasPrefix(lower, "moe") || strings.Contains(lower, "experts") ||
		op == "vxpu::int4_moe" || op == "vxpu::moe_experts" || op == "vxpu::moe_topk_softmax" || op == "vxpu::int4_moe_swiglu":
		subBlock = subBlockMLPMoE
	case strings.Contains(lower, "norm") || strings.Contains(lower, "layer_scalar") || strings.HasPrefix(lower, "ln_") || strings.HasPrefix(lower, "hc") ||
		op == "vxpu::fused_add_rmsnorm" || op == "vxpu::rmsnorm" || op == "vxpu::rms_norm" || op == "vxpu::hc_sinkhorn":
		subBlock = subBlockNorm
	default:
		subBlock = subBlockOther
	}
	return subBlock, shortLayerOpLabel(rest, op, fallbackNode)
}

func shortLayerOpLabel(rest, op, fallbackNode string) string {
	trimmed := strings.TrimSpace(rest)
	for _, prefix := range []string{"self_attn.", "attn.", "mlp.", "ffn.", "moe.", "engram."} {
		if strings.HasPrefix(trimmed, prefix) {
			trimmed = strings.TrimPrefix(trimmed, prefix)
			break
		}
	}
	// Disambiguate ops whose nn_module_stack points to the enclosing layer, self_attn, or mlp block.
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

	if op == "vxpu::moe_experts" && applyExternalExpertCallSite(&entry, art, cm) {
		return entry
	}
	if op == "vxpu::engram_rows" && applyExternalEngramCallSite(&entry, art, cm) {
		return entry
	}
	applyDenseCallSiteWeights(&entry, seg, art, cm)
	return entry
}

func applyExternalExpertCallSite(entry *explainOpEntry, art *explainArtifactData, cm planner.StepCostModel) bool {
	if entry.layerIdx < 0 {
		return false
	}
	ext, ok := art.externalExperts[entry.layerIdx]
	if !ok || ext.claimed {
		return false
	}
	ext.claimed = true
	entry.activeBytes = ext.activeBytes
	entry.totalBytes = ext.totalBytes
	if cost, ok := cm.LayerExperts[entry.layerIdx]; ok {
		entry.predictedMs = cost.Ms
		if cost.Device != "" {
			entry.device = cost.Device
		} else {
			entry.device = cm.ExpertDevice
		}
		if cost.Remote {
			entry.bottleneck = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_NETWORK
		} else {
			entry.bottleneck = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH
		}
	} else {
		entry.device = cm.ExpertDevice
		entry.bottleneck = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH
	}
	if entry.detail == "" && ext.experts > 0 && art.topK > 0 {
		entry.detail = fmt.Sprintf("top-%d of %d experts", art.topK, ext.experts)
	}
	return true
}

func applyExternalEngramCallSite(entry *explainOpEntry, art *explainArtifactData, cm planner.StepCostModel) bool {
	if entry.layerIdx < 0 {
		return false
	}
	eng, ok := art.externalEngram[entry.layerIdx]
	if !ok || eng.claimed {
		return false
	}
	eng.claimed = true
	entry.predictedMs = cm.EngramMs
	entry.device = cm.ExpertDevice
	entry.bottleneck = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_LAUNCH
	if entry.detail == "" {
		entry.detail = "host n-gram table gather"
	}
	return true
}

func applyDenseCallSiteWeights(entry *explainOpEntry, seg *planpb.Segment, art *explainArtifactData, cm planner.StepCostModel) {
	matched := claimWeightsForCallSite(art, entry.site, entry.op, entry.layerIdx)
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
	if entry.op == "vxpu::fused_add_rmsnorm" && len(matched) > 0 && entry.detail == "" {
		detailParts = append(detailParts, shortModuleLabel(matched[0].modulePath, entry.op, ""))
	}
	entry.activeBytes = activeBytes
	entry.totalBytes = totalBytes
	entry.detail = strings.Join(detailParts, " · ")
	if activeBytes > 0 && cm.DenseBytesPerSec > 0 {
		entry.predictedMs = bytesToMs(activeBytes, cm.DenseBytesPerSec)
		entry.bottleneck = denseBottleneck(cm, activeBytes)
	} else {
		entry.bottleneck = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_COMPUTE
		if entry.detail == "" && (entry.op == "vxpu::gqa_attention" || entry.op == "vxpu::paged_gqa_attention" || entry.op == "vxpu::paged_kv_write") {
			entry.detail = "dynamic KV cache"
		}
	}
	if seg.GetHost() && entry.device == cm.DenseDevice && cm.ExpertDevice != "" {
		entry.device = cm.ExpertDevice
	}
}

func claimWeightsForCallSite(art *explainArtifactData, site, op string, layerIdx int) []*artifactWeightEntry {
	if !art.hasInventory || site == "" {
		return nil
	}
	switch op {
	case "vxpu::int4_moe":
		return claimWhere(art, func(w *artifactWeightEntry) bool {
			return sameOrChildPath(w.rawKey, site) || sameOrChildPath(w.modulePath, site) ||
				(layerIdx >= 0 && strings.HasSuffix(site, ".mlp") && matchesLayerSubPath(w.rawKey, layerIdx, "mlp.experts"))
		})
	case "vxpu::int4_moe_swiglu":
		return claimLayerSubPaths(art, layerIdx, "mlp.gate_proj", "mlp.up_proj")
	case "vxpu::fused_qk_norm_rope":
		return claimLayerSubPaths(art, layerIdx, "self_attn.q_norm", "self_attn.k_norm")
	case "vxpu::fused_add_rmsnorm":
		return claimFirstUnclaimedLayerNorm(art, layerIdx)
	case "vxpu::gqa_attention", "vxpu::paged_gqa_attention", "vxpu::paged_kv_write", "vxpu::moe_topk_softmax":
		return nil
	default:
		return claimWhere(art, func(w *artifactWeightEntry) bool {
			return sameNormalizedPath(w.modulePath, site) || sameNormalizedPath(w.rawKey, site)
		})
	}
}

func claimWhere(art *explainArtifactData, match func(*artifactWeightEntry) bool) []*artifactWeightEntry {
	var matched []*artifactWeightEntry
	for _, w := range art.weights {
		if w.claimed || !match(w) {
			continue
		}
		w.claimed = true
		matched = append(matched, w)
	}
	return matched
}

func claimLayerSubPaths(art *explainArtifactData, layerIdx int, suffixes ...string) []*artifactWeightEntry {
	if layerIdx < 0 {
		return nil
	}
	return claimWhere(art, func(w *artifactWeightEntry) bool {
		for _, suffix := range suffixes {
			if matchesLayerSubPath(w.modulePath, layerIdx, suffix) {
				return true
			}
		}
		return false
	})
}

func claimFirstUnclaimedLayerNorm(art *explainArtifactData, layerIdx int) []*artifactWeightEntry {
	if layerIdx < 0 {
		return nil
	}
	for _, normName := range []string{"input_layernorm", "post_attention_layernorm"} {
		if matched := claimLayerSubPaths(art, layerIdx, normName); len(matched) > 0 {
			return matched
		}
	}
	return nil
}

func buildUnclaimedWeightOpEntries(
	art *explainArtifactData,
	segs []explainSegmentSpec,
	layerSegIdx map[int]int,
	firstDenseSeg int,
	lastDenseSeg int,
	cm planner.StepCostModel,
) []explainOpEntry {
	grouped := groupUnclaimedModules(art.weights)
	out := make([]explainOpEntry, 0, len(grouped))
	for _, g := range grouped {
		out = append(out, buildUnclaimedDenseOpEntry(g, segs, layerSegIdx, firstDenseSeg, lastDenseSeg, cm))
	}
	out = append(out, buildUnclaimedExternalExpertOps(art, layerSegIdx, firstDenseSeg, cm)...)
	out = append(out, buildUnclaimedExternalEngramOps(art, layerSegIdx, firstDenseSeg, cm)...)
	return out
}

func groupUnclaimedModules(weights []*artifactWeightEntry) []*groupedUnclaimedModule {
	byPath := make(map[string]*groupedUnclaimedModule)
	var order []string
	for _, w := range weights {
		if w.claimed {
			continue
		}
		g, exists := byPath[w.modulePath]
		if !exists {
			g = &groupedUnclaimedModule{
				modulePath:    w.modulePath,
				dtype:         w.dtype,
				shape:         w.shape,
				isEmbedLookup: w.isEmbedLookup,
			}
			byPath[w.modulePath] = g
			order = append(order, w.modulePath)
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
	slices.Sort(order)
	out := make([]*groupedUnclaimedModule, 0, len(order))
	for _, p := range order {
		out = append(out, byPath[p])
	}
	return out
}

func buildUnclaimedDenseOpEntry(
	g *groupedUnclaimedModule,
	segs []explainSegmentSpec,
	layerSegIdx map[int]int,
	firstDenseSeg int,
	lastDenseSeg int,
	cm planner.StepCostModel,
) explainOpEntry {
	op := inferLogicalOpName(g.modulePath, g.isStackedMoE, g.isEmbedLookup)
	layerIdx, stage, subBlock, shortLabel := classifySiteLocation(g.modulePath, op, g.modulePath)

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

	bottleneck := denseBottleneck(cm, g.activeBytes)
	if g.isEmbedLookup {
		bottleneck = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH
	}
	return explainOpEntry{
		segIdx:      segIdx,
		stage:       stage,
		layerIdx:    layerIdx,
		subBlock:    subBlock,
		label:       shortLabel,
		site:        g.modulePath,
		op:          op,
		kernelBody:  compiledKernelBodyLabel(segs[segIdx].run),
		device:      cm.DenseDevice,
		detail:      strings.Join(detailParts, " · "),
		bottleneck:  bottleneck,
		predictedMs: bytesToMs(g.activeBytes, cm.DenseBytesPerSec),
		activeBytes: g.activeBytes,
		totalBytes:  g.totalBytes,
		orderHint:   canonicalOpOrder(shortLabel),
	}
}

func buildUnclaimedExternalExpertOps(
	art *explainArtifactData,
	layerSegIdx map[int]int,
	firstDenseSeg int,
	cm planner.StepCostModel,
) []explainOpEntry {
	layers := make([]int, 0, len(art.externalExperts))
	for l, ext := range art.externalExperts {
		if !ext.claimed {
			layers = append(layers, l)
		}
	}
	slices.Sort(layers)

	out := make([]explainOpEntry, 0, len(layers))
	for _, l := range layers {
		ext := art.externalExperts[l]
		segIdx := firstDenseSeg
		if mapped, ok := layerSegIdx[l]; ok {
			segIdx = mapped
		}
		cost := cm.LayerExperts[l]
		dev := cost.Device
		if dev == "" {
			dev = cm.ExpertDevice
		}
		bn := pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_MEMORY_BANDWIDTH
		if cost.Remote {
			bn = pb.ExplainBottleneck_EXPLAIN_BOTTLENECK_NETWORK
		}
		out = append(out, explainOpEntry{
			segIdx:      segIdx,
			layerIdx:    l,
			subBlock:    subBlockMLPMoE,
			label:       "routed_experts",
			site:        fmt.Sprintf("model.layers.%d.mlp.experts", l),
			op:          "vxpu::moe_experts",
			kernelBody:  "external-expert",
			device:      dev,
			detail:      fmt.Sprintf("top-%d of %d external experts", art.topK, ext.experts),
			bottleneck:  bn,
			predictedMs: cost.Ms,
			activeBytes: ext.activeBytes,
			totalBytes:  ext.totalBytes,
			orderHint:   canonicalOpOrder("experts"),
		})
	}
	return out
}

func buildUnclaimedExternalEngramOps(
	art *explainArtifactData,
	layerSegIdx map[int]int,
	firstDenseSeg int,
	cm planner.StepCostModel,
) []explainOpEntry {
	layers := make([]int, 0, len(art.externalEngram))
	for l, eng := range art.externalEngram {
		if !eng.claimed {
			layers = append(layers, l)
		}
	}
	slices.Sort(layers)

	out := make([]explainOpEntry, 0, len(layers))
	for _, l := range layers {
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
		})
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
	if order, ok := canonicalOpOrderMap[strings.ToLower(label)]; ok {
		return order
	}
	return 500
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
