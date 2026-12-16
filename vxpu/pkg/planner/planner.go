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

// Package planner chooses the physical plan the coordinator sends with a
// load (#394): from what the artifact holds, the machine the executor
// runs on and what the model's traffic selected, the switches the
// executor's plan reads, each choice with its reason.
//
// v0 chooses one thing: which routed experts the GPUs hold. It is
// expert_stats.placement moved into the coordinator, with the budgets
// derived from the machine instead of given by a person.
package planner

import (
	"encoding/json"
	"fmt"
	"maps"
	"sort"
	"strconv"
	"strings"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

const (
	// gpuHeadroomBytes is kept free on every GPU: activations, the KV
	// cache, CUDA's own allocations.
	gpuHeadroomBytes = 8 << 30
	// denseFactor is what the engine's GPU holds besides its experts, as
	// a multiple of the artifact's dense weight bytes: the weights, the
	// bf16 copies of the fp8 ones (the engine's bf16 weight cache), the KV
	// cache and the CUDA graph pools. Measured on DeepSeek-V4.1-Flash on
	// two RTX PRO 6000s (the hero run, 68 + 95 GB of experts): GPU0 used
	// 24 GiB besides its experts, for 9.8 GB of dense weights.
	denseFactor = 2.5
	// denseFP8Factor is the same without the bf16 copies prefill keeps of
	// the fp8 weights (decode reads the fp8 weights either way): the
	// weights, the KV cache and the graph pools (estimated, not yet
	// measured).
	denseFP8Factor = 1.5
	// ramFraction and ramHeadroomBytes give the RAM a machine's experts
	// may take: the rest is the process, the kernels' buffers, the page
	// cache the n-gram tables are read through (they are memory-mapped
	// and page in as used, #364, so they are not counted here).
	ramFraction      = 0.85
	ramHeadroomBytes = 16 << 30
)

// Artifact is what a compiled model holds, as the planner needs it.
type Artifact struct {
	// DenseBytes is the total size of weights bound into the compiled graphs.
	DenseBytes int64
	// Experts maps each layer index to the routed experts held outside the graphs.
	Experts map[int]Layer
	// DecodeFP8Bytes and DecodeOtherBytes record the dense weights read during
	// a decode step (excluding the embedding table), split between fp8 and other formats.
	DecodeFP8Bytes, DecodeOtherBytes int64
	// TopK is the count of routed experts each token selects in each layer.
	TopK int
	// EngramLayers is the number of layers with an n-gram table. Each engram layer runs as a host op, like the routed experts.
	EngramLayers int
	// Engram lists the layers that contain an n-gram table, when known.
	Engram []int
	// Cuts are the layers a range of whole layers may start at (#387: no
	// state a later layer reads crosses the cut), nil when not known (any);
	// Uncuttable says why a layer may not.
	Cuts       []int
	Uncuttable map[int]string
	// StepTokens is how many token rows a verify decode step takes in one pass.
	StepTokens int
	// DraftBlock is how many tokens the drafter proposes in one pass.
	DraftBlock int
	// NumLayers is the transformer decoder layer count from manifest config, or 0 when unspecified.
	NumLayers int
	// HiddenSize is the model hidden dimension from manifest config, or 0 when unspecified.
	HiddenSize int
	// VocabSize is the model vocabulary size from manifest config, or 0 when unspecified.
	VocabSize int
	// NumAttentionHeads is the query attention head count from manifest config, or 0 when unspecified.
	NumAttentionHeads int
	// NumKeyValueHeads is the key-value head count from manifest config, or 0 when unspecified.
	NumKeyValueHeads int
}

// CanStart reports whether a range of whole layers may start at layer
// (always at the first: the step's own boundary).
func (a Artifact) CanStart(layer int) bool {
	if a.Cuts == nil || layer == layersOf(a)[0] {
		return true
	}
	for _, c := range a.Cuts {
		if c == layer {
			return true
		}
	}
	return false
}

// ReadCuts adds the cuts `python -m vxpu.cuts` found to a.
func ReadCuts(a *Artifact, cutsJSON []byte) error {
	var doc struct {
		Legal  []int `json:"legal"`
		Decode map[string]struct {
			Legal bool     `json:"legal"`
			State []string `json:"state"`
		} `json:"decode"`
	}
	if err := json.Unmarshal(cutsJSON, &doc); err != nil {
		return fmt.Errorf("cuts: %w", err)
	}
	a.Cuts = append([]int{}, doc.Legal...)
	a.Uncuttable = map[int]string{}
	for key, c := range doc.Decode {
		layer, err := strconv.Atoi(key)
		if err != nil {
			return fmt.Errorf("cuts: layer %q: %w", key, err)
		}
		if !c.Legal {
			a.Uncuttable[layer] = "it would split " + strings.Join(c.State, ", ") + " from the layers that read it"
		}
	}
	return nil
}

// Layer is one layer's routed experts.
type Layer struct {
	Experts        int
	BytesPerExpert int64
}

// ReadArtifact takes the inventory of an artifact's manifest and binding.
func ReadArtifact(manifestJSON, bindingJSON []byte) (Artifact, error) {
	type modelCfg struct {
		NumExpertsPerTok  int `json:"num_experts_per_tok"`
		NumHiddenLayers   int `json:"num_hidden_layers"`
		HiddenSize        int `json:"hidden_size"`
		VocabSize         int `json:"vocab_size"`
		NumAttentionHeads int `json:"num_attention_heads"`
		NumKeyValueHeads  int `json:"num_key_value_heads"`
	}
	var manifest struct {
		Tensors map[string]struct {
			Length int64 `json:"length"`
		} `json:"tensors"`
		Config struct {
			modelCfg
			TextConfig modelCfg `json:"text_config"`
		} `json:"config"`
	}
	var binding struct {
		Bound map[string]struct {
			Length int64  `json:"length"`
			DType  string `json:"dtype"`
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
		StepTokens int `json:"step_tokens"`
		Draft      *struct {
			Block int `json:"block"`
		} `json:"draft"`
	}
	if err := json.Unmarshal(manifestJSON, &manifest); err != nil {
		return Artifact{}, fmt.Errorf("manifest: %w", err)
	}
	if err := json.Unmarshal(bindingJSON, &binding); err != nil {
		return Artifact{}, fmt.Errorf("binding: %w", err)
	}
	bytesOf := func(parts [][]string) (int64, error) {
		var n int64
		for _, part := range parts {
			for _, name := range part {
				t, ok := manifest.Tensors[name]
				if !ok {
					return 0, fmt.Errorf("binding names tensor %q, which the manifest lacks", name)
				}
				n += t.Length
			}
		}
		return n, nil
	}
	a := Artifact{
		Experts:           map[int]Layer{},
		TopK:              max(manifest.Config.NumExpertsPerTok, manifest.Config.TextConfig.NumExpertsPerTok),
		EngramLayers:      len(binding.External.Engram),
		StepTokens:        binding.StepTokens,
		NumLayers:         max(manifest.Config.NumHiddenLayers, manifest.Config.TextConfig.NumHiddenLayers),
		HiddenSize:        max(manifest.Config.HiddenSize, manifest.Config.TextConfig.HiddenSize),
		VocabSize:         max(manifest.Config.VocabSize, manifest.Config.TextConfig.VocabSize),
		NumAttentionHeads: max(manifest.Config.NumAttentionHeads, manifest.Config.TextConfig.NumAttentionHeads),
		NumKeyValueHeads:  max(manifest.Config.NumKeyValueHeads, manifest.Config.TextConfig.NumKeyValueHeads),
	}
	if binding.Draft != nil {
		a.DraftBlock = binding.Draft.Block
	}
	for key := range binding.External.Engram {
		layer, err := strconv.Atoi(key)
		if err != nil {
			return Artifact{}, fmt.Errorf("n-gram table of layer %q: %w", key, err)
		}
		a.Engram = append(a.Engram, layer)
	}
	sort.Ints(a.Engram)
	for name, t := range binding.Bound {
		a.DenseBytes += t.Length
		switch {
		case strings.Contains(name, ".embed.") || strings.Contains(name, "embed_tokens"): // indexed, not read whole
		case t.DType == "F8_E4M3":
			a.DecodeFP8Bytes += t.Length
		default:
			a.DecodeOtherBytes += t.Length
		}
	}
	for name, s := range binding.Stacked {
		n, err := bytesOf(s.Parts)
		if err != nil {
			return Artifact{}, fmt.Errorf("stacked %s: %w", name, err)
		}
		a.DenseBytes += n
		if s.Stack && len(s.Parts) > 1 && a.TopK > 0 && a.TopK < len(s.Parts) {
			a.DecodeOtherBytes += n * int64(a.TopK) / int64(len(s.Parts))
		} else {
			a.DecodeOtherBytes += n
		}
	}
	for key, banks := range binding.External.Experts {
		layer, err := strconv.Atoi(key)
		if err != nil {
			return Artifact{}, fmt.Errorf("experts of layer %q: %w", key, err)
		}
		var l Layer
		for bank, spec := range banks {
			if l.Experts != 0 && len(spec.Parts) != l.Experts {
				return Artifact{}, fmt.Errorf("layer %d: bank %s has %d experts, another %d", layer, bank, len(spec.Parts), l.Experts)
			}
			if len(spec.Parts) == 0 {
				return Artifact{}, fmt.Errorf("layer %d: bank %s has no experts", layer, bank)
			}
			l.Experts = len(spec.Parts)
			n, err := bytesOf(spec.Parts)
			if err != nil {
				return Artifact{}, fmt.Errorf("layer %d bank %s: %w", layer, bank, err)
			}
			l.BytesPerExpert += n / int64(len(spec.Parts))
		}
		a.Experts[layer] = l
	}
	return a, nil
}

// Plan is what the planner chose: the switches to send (LoadModelRequest
// plan), the layers other executors serve, and why.
type Plan struct {
	Switches map[string]string `json:"switches"`
	// ExpertExecutors is the layers each other executor (by address)
	// serves, as nodes of the decode step, to the engine's mailboxes
	// (ServeNodes).
	ExpertExecutors map[string][]int `json:"expert_executors,omitempty"`
	// Paged is the layers whose experts fit no machine's RAM: they stay
	// on the engine, paged from its disk (which the cost model does not
	// price).
	Paged []int `json:"paged_layers,omitempty"`
	// Sharding is the multi-chip tensor-sharding plan chosen for a multi-chip TPU host, or nil for single-device execution.
	Sharding   *planpb.ShardingPlan `json:"sharding,omitempty"`
	Reasons    []string             `json:"reasons"`
	Prediction Prediction           `json:"prediction"`
	// CostModel holds the resolved per-layer hardware cost parameters backing Prediction.
	CostModel StepCostModel `json:"-"`
}

// Executor is another executor the coordinator may give experts to.
type Executor struct {
	Address string
	Probe   *pb.Probe
}

func tpuPerChipWeightBudget(m *machines.Machine) int64 {
	if m == nil || m.GPU == nil {
		return 0
	}
	return int64(singleGPUFitFraction * float64(m.GPU.MemoryBytes))
}

func tpuHBMWeightBudget(m *machines.Machine) int64 {
	if m == nil || m.GPU == nil || m.GPUCount <= 0 {
		return 0
	}
	chips := 1
	if m.HasTPUInterconnect() {
		chips = m.GPUCount
	}
	return int64(chips) * tpuPerChipWeightBudget(m)
}

func defaultTPUTensorParallelRules() []*planpb.TensorShardingRule {
	return []*planpb.TensorShardingRule{
		{Pattern: "*.embed_tokens.weight", PartitionSpec: []string{"model", ""}},
		{Pattern: "*.q_proj.weight", PartitionSpec: []string{"model", ""}},
		{Pattern: "*.k_proj.weight", PartitionSpec: []string{"model", ""}},
		{Pattern: "*.v_proj.weight", PartitionSpec: []string{"model", ""}},
		{Pattern: "*.o_proj.weight", PartitionSpec: []string{"", "model"}},
		{Pattern: "*.gate_proj.weight", PartitionSpec: []string{"model", ""}},
		{Pattern: "*.up_proj.weight", PartitionSpec: []string{"model", ""}},
		{Pattern: "*.down_proj.weight", PartitionSpec: []string{"", "model"}},
		{Pattern: "lm_head.weight", PartitionSpec: []string{"model", ""}},
		{Pattern: "*.lm_head.weight", PartitionSpec: []string{"model", ""}},
		{Pattern: "key_cache_*", PartitionSpec: []string{"", "model", "", ""}},
		{Pattern: "value_cache_*", PartitionSpec: []string{"", "model", "", ""}},
		{Pattern: "*.key_cache_*", PartitionSpec: []string{"", "model", "", ""}},
		{Pattern: "*.value_cache_*", PartitionSpec: []string{"", "model", "", ""}},
		{Pattern: "k_pool", PartitionSpec: []string{"", "", "model", "", ""}},
		{Pattern: "v_pool", PartitionSpec: []string{"", "", "model", "", ""}},
	}
}

// PlanTPUSharding chooses a single-host multi-chip tensor-parallel sharding
// plan for artifact a on a multi-chip Cloud TPU machine m. It evaluates every
// power-of-two tensor-parallel degree dividing m.GPUCount (and dividing
// a.NumAttentionHeads and a.NumKeyValueHeads when known) whose aggregate HBM
// budget holds a.DenseBytes, prices each degree using the TPU HBM/BF16 roofline
// plus ICI collective cost, and returns nil when single-chip execution is best,
// when no valid degree fits, or when m has no TPU ICI interconnect.
func PlanTPUSharding(a Artifact, m *machines.Machine) *planpb.ShardingPlan {
	if m == nil || !m.HasTPUInterconnect() || m.GPU == nil {
		return nil
	}
	perChipBudget := tpuPerChipWeightBudget(m)
	bestTP := 0
	bestMs := 0.0
	for tp := 1; tp <= m.GPUCount; tp *= 2 {
		if m.GPUCount%tp != 0 {
			continue
		}
		if tp > 1 && a.NumAttentionHeads > 0 && a.NumAttentionHeads%tp != 0 {
			continue
		}
		if tp > 1 && a.NumKeyValueHeads > 0 && a.NumKeyValueHeads%tp != 0 {
			continue
		}
		if a.DenseBytes > int64(tp)*perChipBudget {
			continue
		}
		msVal := tpuDenseStepMs(a, m, tp)
		if bestTP == 0 || msVal < bestMs {
			bestTP = tp
			bestMs = msVal
		}
	}
	if bestTP <= 1 {
		return nil
	}
	meshShape := []int32{int32(bestTP)}
	meshAxes := []string{"model"}
	if replica := m.GPUCount / bestTP; replica > 1 {
		meshShape = []int32{int32(replica), int32(bestTP)}
		meshAxes = []string{"data", "model"}
	}
	return &planpb.ShardingPlan{
		Strategy:             planpb.ShardingStrategy_SHARDING_STRATEGY_TENSOR_PARALLEL,
		ChipCount:            int32(m.GPUCount),
		Topology:             m.Interconnect.Topology,
		MeshShape:            meshShape,
		MeshAxes:             meshAxes,
		TensorParallelDegree: int32(bestTP),
		TensorRules:          defaultTPUTensorParallelRules(),
	}
}

// PlanTPUShardingFromJSON reads artifact metadata from manifest and binding JSON
// and returns the planned multi-chip TPU sharding plan for m, or (nil, nil) when
// m has no TPU ICI interconnect or either payload is empty.
func PlanTPUShardingFromJSON(manifestJSON, bindingJSON []byte, m *machines.Machine) (*planpb.ShardingPlan, error) {
	if m == nil || !m.HasTPUInterconnect() || len(manifestJSON) == 0 || len(bindingJSON) == 0 {
		return nil, nil
	}
	art, err := ReadArtifact(manifestJSON, bindingJSON)
	if err != nil {
		return nil, fmt.Errorf("read artifact for TPU sharding: %w", err)
	}
	return PlanTPUSharding(art, m), nil
}

// Choose plans a load of artifact for an engine on the machine probe
// describes (nil: unknown), with others the free executors it may spread
// the experts over, given the model's recorded decode selections (layer
// -> expert -> count). The experts go to RAM first, the engine's and then
// the others' (spread), then the hottest of the engine's to its GPUs.
func Choose(a Artifact, probe *pb.Probe, others []Executor, counts map[int]map[int]int64,
	hints map[string]string) Plan {
	p := Plan{Switches: map[string]string{}}
	if probe != nil && probe.Gpu != "" && probe.GpuCount > 0 {
		if m := machines.Match(probe); m != nil && m.HasTPUInterconnect() {
			if sharding := PlanTPUSharding(a, m); sharding != nil {
				p.Sharding = sharding
				tp := int(sharding.TensorParallelDegree)
				p.Reasons = append(p.Reasons, fmt.Sprintf(
					"TPU sharding: %d-way tensor parallel across %dx %s (%s ICI mesh %v); %.1f GB dense weights across %.1f GB aggregate HBM budget",
					tp, m.GPUCount, m.GPU.Name, m.Interconnect.Topology, sharding.MeshShape,
					gb(a.DenseBytes), gb(int64(tp)*tpuPerChipWeightBudget(m))))
			}
		}
	}
	if len(a.Experts) == 0 {
		p.Reasons = append(p.Reasons, "experts: the model has no routed experts held outside its graphs")
		sent := Plan{Switches: maps.Clone(p.Switches), Sharding: p.Sharding}
		maps.Copy(sent.Switches, hints)
		p.Prediction, p.CostModel = PredictWithCostModel(a, sent, probe, nil, counts)
		return p
	}
	local := spread(&p, a, probe, others)
	engineCounts := map[int]map[int]int64{}
	for layer, c := range counts {
		if local[layer] { // the others' layers the engine's GPUs cannot hold
			engineCounts[layer] = c
		}
	}
	placeOnGPUs(&p, a, probe, engineCounts)
	machinesOf := map[string]*pb.Probe{}
	for _, o := range others {
		machinesOf[o.Address] = o.Probe
	}
	// predicted as the executor will run it: the registered plan's
	// switches (hints) win over the planner's, as the router applies them
	sent := Plan{Switches: maps.Clone(p.Switches), ExpertExecutors: p.ExpertExecutors, Sharding: p.Sharding}
	maps.Copy(sent.Switches, hints)
	p.Prediction, p.CostModel = PredictWithCostModel(a, sent, probe, machinesOf, counts)
	return p
}

// spread decides which layers' experts the engine holds in its RAM and
// which go to other executors' RAM: the engine keeps the layers that fit
// its budget, in order; the next layers fill each other executor's; any
// beyond every budget stay on the engine (paged from its disk). Returns
// the layers the engine holds.
func spread(p *Plan, a Artifact, probe *pb.Probe, others []Executor) map[int]bool {
	layers := make([]int, 0, len(a.Experts))
	var total int64
	for layer, l := range a.Experts {
		layers = append(layers, layer)
		total += int64(l.Experts) * l.BytesPerExpert
	}
	sort.Ints(layers)
	local := map[int]bool{}
	for _, layer := range layers {
		local[layer] = true
	}
	if probe == nil || probe.RamBytes == 0 {
		p.Reasons = append(p.Reasons, "experts: all on the engine (it did not say how much RAM it has)")
		return local
	}
	budget := ramBudget(probe.RamBytes)
	if probe.Gpu == "" {
		budget -= a.DenseBytes // the dense weights are in RAM too
	}
	next := 0 // the first layer not yet held in RAM
	take := func(budget int64) (held []int, bytes int64) {
		for ; next < len(layers); next++ {
			l := a.Experts[layers[next]]
			size := int64(l.Experts) * l.BytesPerExpert
			if bytes+size > budget {
				break
			}
			held, bytes = append(held, layers[next]), bytes+size
		}
		return held, bytes
	}
	kept, keptBytes := take(budget)
	if next == len(layers) {
		p.Reasons = append(p.Reasons, fmt.Sprintf("experts: all %d layers (%.1f GB) in the engine's RAM (budget %.1f GB of its %.1f GB)",
			len(layers), gb(total), gb(budget), gb(probe.RamBytes)))
		return local
	}
	p.Reasons = append(p.Reasons, fmt.Sprintf("experts: %d of %d layers (%.1f of %.1f GB) in the engine's RAM (budget %.1f GB of its %.1f GB)",
		len(kept), len(layers), gb(keptBytes), gb(total), gb(budget), gb(probe.RamBytes)))
	for _, other := range others {
		if next == len(layers) {
			break
		}
		held, bytes := take(ramBudget(other.Probe.RamBytes))
		if len(held) == 0 {
			continue
		}
		if p.ExpertExecutors == nil {
			p.ExpertExecutors = map[string][]int{}
		}
		p.ExpertExecutors[other.Address] = held
		for _, layer := range held {
			delete(local, layer)
		}
		p.Reasons = append(p.Reasons, fmt.Sprintf("experts: layers %d-%d (%.1f GB) on %s (%s, %.1f GB RAM), their nodes served there",
			held[0], held[len(held)-1], gb(bytes), other.Address, describe(other.Probe), gb(other.Probe.RamBytes)))
	}
	if next < len(layers) {
		p.Paged = layers[next:]
		var short int64
		for _, layer := range layers[next:] {
			short += int64(a.Experts[layer].Experts) * a.Experts[layer].BytesPerExpert
		}
		p.Reasons = append(p.Reasons, fmt.Sprintf("experts: %d layers (%.1f GB) fit no machine's RAM: they stay on the engine, paged from its disk",
			len(layers)-next, gb(short)))
	}
	return local
}

func ramBudget(ram int64) int64 { return int64(ramFraction*float64(ram)) - ramHeadroomBytes }

func describe(p *pb.Probe) string {
	if p == nil {
		return "unknown"
	}
	if m := machines.Match(p); m != nil {
		return m.Name
	}
	if p.Gpu != "" {
		return fmt.Sprintf("%dx %s", p.GpuCount, p.Gpu)
	}
	return p.Cpu
}

// placeOnGPUs chooses which of the engine's experts its GPUs hold: the
// hottest by counts (which hold only the engine's layers).
func isTPUProbe(probe *pb.Probe) bool {
	if probe == nil {
		return false
	}
	dev := strings.ToLower(strings.TrimSpace(strings.Split(probe.Device, ":")[0]))
	if dev == "tpu" || dev == "xla" {
		return true
	}
	if m := machines.Match(probe); m != nil && m.IsTPU() {
		return true
	}
	return false
}

func placeOnGPUs(p *Plan, a Artifact, probe *pb.Probe, counts map[int]map[int]int64) {
	switch {
	case probe == nil:
		p.Reasons = append(p.Reasons, "GPU experts: none (the executor did not describe its machine)")
		return
	case isTPUProbe(probe):
		p.Reasons = append(p.Reasons, "GPU experts: none (TPU targets XLA compilation rather than CUDA hot-expert caching)")
		return
	case probe.Gpu == "" || probe.GpuCount == 0:
		p.Reasons = append(p.Reasons, "GPU experts: none (the executor has no GPU)")
		return
	case len(counts) == 0:
		p.Reasons = append(p.Reasons, "GPU experts: none (no recorded selections for the engine's layers yet: "+
			"a placement needs its traffic; requests record it)")
		return
	}
	var perExpert int64 // the largest layer's: every placed expert must fit
	for _, l := range a.Experts {
		perExpert = max(perExpert, l.BytesPerExpert)
	}
	budgets := make([]int64, probe.GpuCount)
	for i := range budgets {
		budgets[i] = probe.GpuMemoryBytes - gpuHeadroomBytes
	}
	factor := denseFactor
	if budgets[0] < int64(denseFactor*float64(a.DenseBytes)) {
		// the bf16 copies prefill keeps do not fit beside the fp8 weights:
		// prefill dequantizes each weight as it uses it instead, and the
		// memory goes to experts (decode reads the fp8 weights either way)
		factor = denseFP8Factor
		p.Switches["VXPU_BF16_WEIGHT_CACHE"] = "0"
		p.Reasons = append(p.Reasons, fmt.Sprintf("dense: no bf16 copies for prefill (%.1fx the %.1f GB of dense weights "+
			"would not fit on a %.1f GB GPU); decode reads the fp8 weights either way", denseFactor, gb(a.DenseBytes), gb(probe.GpuMemoryBytes)))
	}
	budgets[0] -= int64(factor * float64(a.DenseBytes))
	for i := range budgets { // a GPU with less room than one expert (or none: the headroom) holds none
		if budgets[i] < perExpert {
			budgets[i] = 0
		}
	}
	placement, held, share := place(counts, perExpert, budgets)
	if held == 0 {
		p.Reasons = append(p.Reasons, fmt.Sprintf("GPU experts: none (no GPU has room for a %.2f GB expert)", gb(perExpert)))
		return
	}
	data, err := json.Marshal(placement)
	if err != nil {
		p.Reasons = append(p.Reasons, fmt.Sprintf("GPU experts: none (the placement did not encode: %v)", err))
		return
	}
	p.Switches["VXPU_GPU_EXPERTS"] = string(data)
	total := 0
	for _, l := range a.Experts {
		total += l.Experts
	}
	budgetText := ""
	for i, b := range budgets {
		budgetText += fmt.Sprintf(" GPU%d %.1f GB", i, gb(b))
	}
	p.Reasons = append(p.Reasons, fmt.Sprintf("GPU experts: %d of %d on %d %s GPU(s), serving %.0f%% of the recorded selections; "+
		"budgets%s (each GPU's %.1f GB, less %.1f GB headroom; GPU0 also less %.1fx the %.1f GB of dense weights)",
		held, total, probe.GpuCount, probe.Gpu, 100*share, budgetText, gb(probe.GpuMemoryBytes), gb(gpuHeadroomBytes),
		factor, gb(a.DenseBytes)))
}

// place is expert_stats.placement: the experts selected most, across
// layers, fill the budgets in order, the hottest on the engine's GPU
// (every expert costs the same, so the most selections per byte). The
// result is a vxpu-placement/2 document; held is how many experts it
// holds, share the fraction of the selections they served.
func place(counts map[int]map[int]int64, perExpert int64, budgets []int64) (map[string]any, int, float64) {
	type ranked struct {
		n             int64
		layer, expert int
	}
	var all []ranked
	var total int64
	for layer, c := range counts {
		for expert, n := range c {
			all = append(all, ranked{n, layer, expert})
			total += n
		}
	}
	sort.Slice(all, func(i, j int) bool { // as Python sorts (n, layer, expert) descending
		if all[i].n != all[j].n {
			return all[i].n > all[j].n
		}
		if all[i].layer != all[j].layer {
			return all[i].layer > all[j].layer
		}
		return all[i].expert > all[j].expert
	})
	var gpus []map[string]any
	start := 0
	var served int64
	for _, budget := range budgets {
		end := start
		if perExpert > 0 && budget > 0 {
			end = min(len(all), start+int(budget/perExpert))
		}
		layers := map[string][]int{}
		for _, r := range all[start:end] {
			key := strconv.Itoa(r.layer)
			layers[key] = append(layers[key], r.expert)
			served += r.n
		}
		for _, ids := range layers {
			sort.Ints(ids)
		}
		gpus = append(gpus, map[string]any{"experts": end - start, "layers": layers})
		start = end
	}
	history := map[string]map[string]int64{} // the engine's scores when experts move (experts_gpu.Mover)
	for layer, c := range counts {
		history[strconv.Itoa(layer)] = map[string]int64{}
		for expert, n := range c {
			history[strconv.Itoa(layer)][strconv.Itoa(expert)] = n
		}
	}
	share := 0.0
	if total > 0 {
		share = float64(served) / float64(total)
	}
	return map[string]any{"format": "vxpu-placement/2", "gpus": gpus, "counts": history}, start, share
}

func gb(n int64) float64 { return float64(n) / 1e9 }
