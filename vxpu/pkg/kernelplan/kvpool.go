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

package kernelplan

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

const (
	// MinKVPoolPages is the minimum physical KV page count required by exported
	// paged-KV graphs (torch.export.Dim("num_pages", min=2)).
	MinKVPoolPages = 2

	// kvPoolVRAMFraction is the share of per-device accelerator memory that
	// resident weights, runtime overhead, and the KV page pool may occupy.
	// The remaining 10% reserves space for the CUDA driver context, PyTorch
	// caching allocator fragmentation, and kernel workspaces.
	kvPoolVRAMFraction = 0.90

	// kvPoolCPURAMFraction is the share of host RAM that resident weights,
	// runtime overhead, and the KV page pool may occupy on CPU targets.
	kvPoolCPURAMFraction = 0.85

	// kvPoolRuntimeOverheadBytes reserves fixed device memory for CUDA graph
	// capture pools, resident block_table buffers, and step activations.
	kvPoolRuntimeOverheadBytes = int64(1) << 30

	// kvPoolWeightOverheadFraction reserves additional activation and scratch
	// headroom proportional to resident weights, such as prefill intermediate
	// tensors and temporary dequantization buffers.
	kvPoolWeightOverheadFraction = 0.05
)

// PagedKVSpec describes the paged KV cache geometry recorded in binding.json.
type PagedKVSpec struct {
	// PageSize is the number of token positions stored in each physical KV page.
	PageSize int `json:"page_size"`
	// NumLayers is the number of transformer layers backed by the KV page pool.
	NumLayers int `json:"num_layers"`
	// NumKVHeads is the number of key/value attention heads per layer.
	NumKVHeads int `json:"num_kv_heads"`
	// HeadDim is the dimension of each attention head.
	HeadDim int `json:"head_dim"`
	// DType is the tensor element type name for the KV cache (for example "bfloat16").
	DType string `json:"dtype"`
	// MaxBlocks is the number of pages needed for one full max_position_embeddings sequence.
	MaxBlocks int `json:"max_blocks"`
}

// BytesPerPage returns the exact device memory consumed by one physical KV page
// across both the K and V pools and every model layer.
func (s PagedKVSpec) BytesPerPage() (int64, error) {
	if s.PageSize <= 0 || s.NumLayers <= 0 || s.NumKVHeads <= 0 || s.HeadDim <= 0 {
		return 0, fmt.Errorf("paged_kv geometry fields must be positive, got %+v", s)
	}
	elemBytes, ok := kvDTypeBytes(s.DType)
	if !ok {
		return 0, fmt.Errorf("unsupported paged_kv dtype %q", s.DType)
	}
	// Each page occupies one slice in k_pool and one slice in v_pool of shape
	// [num_layers, num_pages, num_kv_heads, page_size, head_dim].
	return 2 * int64(s.NumLayers) * int64(s.NumKVHeads) * int64(s.PageSize) * int64(s.HeadDim) * elemBytes, nil
}

func kvDTypeBytes(dtype string) (int64, bool) {
	switch strings.ToLower(strings.TrimSpace(dtype)) {
	case "bfloat16", "bf16", "float16", "f16":
		return 2, true
	case "float32", "f32":
		return 4, true
	default:
		return 0, false
	}
}

func resolveMaxBlocks(b Binding) (int, error) {
	spec := b.PagedKV
	if spec == nil {
		return 0, nil
	}
	if spec.PageSize <= 0 {
		return 0, fmt.Errorf("paged_kv.page_size must be positive, got %d", spec.PageSize)
	}
	fromPos := 0
	if b.MaxPositionEmbeddings > 0 {
		fromPos = (b.MaxPositionEmbeddings + spec.PageSize - 1) / spec.PageSize
	}
	if spec.MaxBlocks > 0 && fromPos > 0 && spec.MaxBlocks != fromPos {
		return 0, fmt.Errorf("paged_kv.max_blocks (%d) disagrees with max_position_embeddings (%d) and page_size (%d)",
			spec.MaxBlocks, b.MaxPositionEmbeddings, spec.PageSize)
	}
	if spec.MaxBlocks > 0 {
		return spec.MaxBlocks, nil
	}
	if fromPos > 0 {
		return fromPos, nil
	}
	return 0, fmt.Errorf("paged_kv.max_blocks must be positive, got %d", spec.MaxBlocks)
}

func resolveCardMemoryBytes(device, machineKind string, override int64) (int64, error) {
	if override > 0 {
		return override, nil
	}
	card := strings.TrimSpace(machineKind)
	switch device {
	case "cuda":
		card = strings.TrimPrefix(card, "gpu:")
	case "tpu":
		card = strings.TrimPrefix(card, "tpu:")
	case "mps":
		card = strings.TrimPrefix(card, "mps:")
	default:
		return 0, nil
	}
	mem, err := machines.LookupCardMemoryBytes(card)
	if err != nil {
		return 0, fmt.Errorf("resolve accelerator memory for %q: %w", machineKind, err)
	}
	return mem, nil
}

func sizePoolForMemoryBudget(
	targetPages int64,
	totalBytes int64,
	usableFraction float64,
	residentBytes int64,
	overheadBytes int64,
	bytesPerPage int64,
	memKind string,
	machineKind string,
) (int64, error) {
	usableBytes := int64(usableFraction * float64(totalBytes))
	freeForKV := usableBytes - residentBytes - overheadBytes
	affordablePages := freeForKV / bytesPerPage
	if freeForKV <= 0 || affordablePages < MinKVPoolPages {
		return 0, fmt.Errorf(
			"insufficient %s on %s for paged KV pool: total_bytes=%d usable_bytes=%d resident_weight_bytes=%d overhead_bytes=%d bytes_per_page=%d (need at least %d pages)",
			memKind, machineKind, totalBytes, usableBytes, residentBytes, overheadBytes, bytesPerPage, MinKVPoolPages,
		)
	}
	return min(affordablePages, targetPages), nil
}

// planKVPagePool computes the planned physical KV page pool size for a paged-KV
// artifact from the target machine's free memory budget, resident weight and
// activation overhead estimates, and the paged KV geometry in binding.json.
// When binding.json does not declare paged_kv, it returns (nil, nil).
func planKVPagePool(
	manifestBytes []byte,
	bindingBytes []byte,
	draftManifestBytes []byte,
	draftBindingBytes []byte,
	device string,
	machineKind string,
	gpuMemoryBytes int64,
	ramBytes int64,
	concurrency int,
) (*planpb.KVPagePoolPlan, error) {
	if concurrency < 0 {
		return nil, fmt.Errorf("kv pool concurrency must be non-negative, got %d", concurrency)
	}
	if len(bindingBytes) == 0 {
		return nil, nil
	}
	var binding Binding
	if err := json.Unmarshal(bindingBytes, &binding); err != nil {
		return nil, fmt.Errorf("parse binding.json: %w", err)
	}
	if binding.PagedKV == nil {
		return nil, nil
	}
	var manifest manifestWeightInfo
	if len(manifestBytes) > 0 {
		if err := json.Unmarshal(manifestBytes, &manifest); err != nil {
			return nil, fmt.Errorf("parse manifest.json: %w", err)
		}
	}

	bytesPerPage, err := binding.PagedKV.BytesPerPage()
	if err != nil {
		return nil, err
	}
	maxBlocks, err := resolveMaxBlocks(binding)
	if err != nil {
		return nil, err
	}

	effectiveConcurrency := max(concurrency, 1)
	targetPages := max(int64(maxBlocks)*int64(effectiveConcurrency), MinKVPoolPages)
	residentBytes := artifactResidentWeightBytes(&manifest, &binding)
	totalBytesPerPage := bytesPerPage

	// Account for a co-resident separate draft model's weights and paged KV pool.
	if len(draftBindingBytes) > 0 {
		var draftBinding Binding
		if err := json.Unmarshal(draftBindingBytes, &draftBinding); err != nil {
			return nil, fmt.Errorf("parse draft binding.json: %w", err)
		}
		var draftManifest manifestWeightInfo
		if len(draftManifestBytes) > 0 {
			if err := json.Unmarshal(draftManifestBytes, &draftManifest); err != nil {
				return nil, fmt.Errorf("parse draft manifest.json: %w", err)
			}
		}
		residentBytes += artifactResidentWeightBytes(&draftManifest, &draftBinding)
		if draftBinding.PagedKV != nil {
			if draftBinding.PagedKV.PageSize != binding.PagedKV.PageSize {
				return nil, fmt.Errorf("draft paged_kv.page_size (%d) does not match target paged_kv.page_size (%d)",
					draftBinding.PagedKV.PageSize, binding.PagedKV.PageSize)
			}
			draftBytesPerPage, err := draftBinding.PagedKV.BytesPerPage()
			if err != nil {
				return nil, fmt.Errorf("draft %w", err)
			}
			totalBytesPerPage += draftBytesPerPage
		}
	}

	overheadBytes := kvPoolRuntimeOverheadBytes + int64(kvPoolWeightOverheadFraction*float64(residentBytes))
	numPages := targetPages

	switch device {
	case "cuda", "tpu", "mps":
		memBytes, err := resolveCardMemoryBytes(device, machineKind, gpuMemoryBytes)
		if err != nil {
			return nil, err
		}
		numPages, err = sizePoolForMemoryBudget(targetPages, memBytes, kvPoolVRAMFraction, residentBytes, overheadBytes, totalBytesPerPage, "accelerator memory", machineKind)
		if err != nil {
			return nil, err
		}
	case "cpu":
		if ramBytes > 0 {
			numPages, err = sizePoolForMemoryBudget(targetPages, ramBytes, kvPoolCPURAMFraction, residentBytes, overheadBytes, totalBytesPerPage, "host RAM", machineKind)
			if err != nil {
				return nil, err
			}
		}
	}

	if numPages > math.MaxInt32 {
		numPages = math.MaxInt32
	}
	return &planpb.KVPagePoolPlan{
		NumPages:       int32(numPages),
		PageSize:       int32(binding.PagedKV.PageSize),
		MaxConcurrency: int32(effectiveConcurrency),
	}, nil
}
