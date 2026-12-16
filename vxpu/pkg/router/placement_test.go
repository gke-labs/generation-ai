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
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
)

func TestPlanPlacement_FitsAccelerator(t *testing.T) {
	// Gemma-4-E4B: ~16 GB bf16 fits an L4 (24 GB * 0.85 = 20.4 GB).
	p := PlanPlacement("nvidia-l4", 16_000_000_000)
	if !p.IsAccelerator() || p.Accelerator != "nvidia-l4" {
		t.Fatalf("expected L4 placement, got %+v", p)
	}
	if p.Threads != 0 {
		t.Errorf("accelerator placement should not set threads, got %d", p.Threads)
	}
}

func TestPlanPlacement_SpillsToCPU(t *testing.T) {
	// Gemma-4-31B: 62.6 GB bf16 cannot be resident on a 24 GB L4.
	weights := int64(62_578_686_256)
	p := PlanPlacement("nvidia-l4", weights)
	if p.IsAccelerator() {
		t.Fatalf("expected CPU placement, got %+v", p)
	}
	minMem := weights + weights/4
	if p.Memory.Value() < minMem {
		t.Errorf("memory request %d below weights+25%% (%d)", p.Memory.Value(), minMem)
	}
	if p.MemoryLimit.Value() <= p.Memory.Value() {
		t.Errorf("memory limit %d should exceed request %d", p.MemoryLimit.Value(), p.Memory.Value())
	}
	if p.CPU.MilliValue() != int64(defaultMaxExecutorCPUs*1000) {
		t.Errorf("expected CPU request capped at %d, got %s", defaultMaxExecutorCPUs, p.CPU.String())
	}
	if p.Threads != defaultMaxExecutorCPUs {
		t.Errorf("expected %d threads, got %d", defaultMaxExecutorCPUs, p.Threads)
	}
}

func TestPlanPlacement_UnknownAcceleratorAssumesFit(t *testing.T) {
	p := PlanPlacement("nvidia-future-9000", 500_000_000_000)
	if !p.IsAccelerator() {
		t.Fatalf("unknown accelerator should be trusted, got %+v", p)
	}
}

func TestPlanPlacement_NoAcceleratorSmallModel(t *testing.T) {
	// A tiny test model on kind: stays well under 2 GiB so CI can
	// schedule it.
	p := PlanPlacement("none", 270_000_000)
	if p.IsAccelerator() {
		t.Fatalf("expected CPU placement, got %+v", p)
	}
	if p.Memory.Value() > 2*gib {
		t.Errorf("memory request %s too large for a 270 MB model", p.Memory.String())
	}
	if p.CPU.MilliValue() != 500 {
		t.Errorf("expected 500m CPU, got %s", p.CPU.String())
	}
	if p.Threads != 1 {
		t.Errorf("expected 1 thread, got %d", p.Threads)
	}
}

func TestPlanPlacement_EnvOverrides(t *testing.T) {
	t.Setenv("VXPU_ACCELERATOR_MEMORY_GIB", "96")
	p := PlanPlacement("nvidia-l4", 62_578_686_256)
	if !p.IsAccelerator() {
		t.Fatalf("with 96 GiB override the 31B should fit, got %+v", p)
	}

	t.Setenv("VXPU_ACCELERATOR_MEMORY_GIB", "")
	t.Setenv("VXPU_CPU_EXECUTOR_MAX_CPUS", "8")
	p = PlanPlacement("nvidia-l4", 62_578_686_256)
	if p.CPU.MilliValue() != 8000 || p.Threads != 8 {
		t.Errorf("expected 8 CPUs, got %s / %d threads", p.CPU.String(), p.Threads)
	}
}

func TestWeightBytes(t *testing.T) {
	manifest := `{"format":"vxpu-manifest/v1alpha1","files":{
		"a":{"size":100,"name":"a.safetensors","source":"http://x/a"},
		"b":{"size":250,"name":"b.safetensors","source":"http://x/b"}},
		"tensors":{},"config":{},"source":{}}`
	got, err := weightBytes(manifest)
	if err != nil {
		t.Fatal(err)
	}
	if got != 350 {
		t.Errorf("expected 350, got %d", got)
	}
	if _, err := weightBytes("not json"); err == nil {
		t.Error("expected error for invalid manifest")
	}
}

func TestPlanPlacement_TPU(t *testing.T) {
	// 12 GB fits a 1-chip TPU v5e (16 GB * 0.85 = 13.6 GB).
	p := PlanPlacement("tpu-v5-lite-podslice", 12_000_000_000)
	spec, ok := p.AcceleratorSpec()
	if !ok || !p.IsTPU() || p.Accelerator != "tpu-v5-lite-podslice" || spec.Count != 1 || spec.Topology != "1x1" {
		t.Fatalf("expected 1-chip v5e TPU placement, got %+v (spec=%+v)", p, spec)
	}

	// 16 GB exceeds 1-chip TPU v5e budget (13.6 GB) and spills to CPU.
	p = PlanPlacement("tpu-v5-lite-podslice", 16_000_000_000)
	if p.IsAccelerator() || p.IsTPU() {
		t.Fatalf("expected CPU spill for 16 GB on 1-chip v5e, got %+v", p)
	}

	// 48 GB fits a 4-chip TPU v5e slice (64 GB * 0.85 = 54.4 GB).
	p = PlanPlacement("tpu-v5-lite-podslice:2x2", 48_000_000_000)
	spec, ok = p.AcceleratorSpec()
	if !ok || !p.IsTPU() || spec.Count != 4 || spec.Topology != "2x2" {
		t.Fatalf("expected 4-chip v5e TPU placement, got %+v (spec=%+v)", p, spec)
	}

	// 25 GB fits a 1-chip TPU v6e (32 GB * 0.85 = 27.2 GB).
	p = PlanPlacement("tpu-v6e-slice", 25_000_000_000)
	spec, ok = p.AcceleratorSpec()
	if !ok || !p.IsTPU() || spec.Count != 1 || spec.Topology != "1x1" {
		t.Fatalf("expected 1-chip v6e TPU placement, got %+v (spec=%+v)", p, spec)
	}

	// 100 GB fits a 4-chip TPU v6e slice (128 GB * 0.85 = 108.8 GB).
	p = PlanPlacement("tpu-v6e-slice:2x2", 100_000_000_000)
	spec, ok = p.AcceleratorSpec()
	if !ok || !p.IsTPU() || spec.Count != 4 || spec.Topology != "2x2" {
		t.Fatalf("expected 4-chip v6e TPU placement, got %+v (spec=%+v)", p, spec)
	}

	// Unknown TPU accelerator assumes fit while preserving TPU device category.
	p = PlanPlacement("tpu-future-slice", 500_000_000_000)
	spec, ok = p.AcceleratorSpec()
	if !ok || !p.IsTPU() || spec.Count != 1 || spec.Topology != "1x1" {
		t.Fatalf("expected unknown TPU accelerator to assume fit, got %+v (spec=%+v)", p, spec)
	}

	// 400 GB fits a 16-chip multi-host TPU v6e 4x4 slice (512 GB * 0.85 = 435.2 GB).
	p = PlanPlacement("tpu-v6e-slice:4x4", 400_000_000_000)
	spec, ok = p.AcceleratorSpec()
	if !ok || !p.IsTPU() || !p.IsMultiHostTPU() || p.WorkerCount() != 4 || spec.Count != 4 || spec.Hosts != 4 || spec.Topology != "4x4" {
		t.Fatalf("expected 4-host v6e 4x4 TPU placement, got %+v (spec=%+v)", p, spec)
	}

	// 460 GB exceeds the v6e 4x4 HBM budget (435.2 GB) and spills to CPU.
	p = PlanPlacement("tpu-v6e-slice:4x4", 460_000_000_000)
	if p.IsAccelerator() || p.IsMultiHostTPU() || p.WorkerCount() != 1 {
		t.Fatalf("expected CPU spill for 460 GB on v6e 4x4, got %+v", p)
	}

	// Invalid TPU topologies and multi-host on tpu-v5-lite-device fall back to CPU.
	for _, invalid := range []string{"tpu-v6e-slice:3x3", "tpu-v5-lite-device:4x4"} {
		p = PlanPlacement(invalid, 12_000_000_000)
		if p.IsAccelerator() || p.IsTPU() {
			t.Fatalf("expected invalid TPU topology %q to fall back to CPU, got %+v", invalid, p)
		}
	}
}

func TestBuildAcceleratorPodSpec_TPUAndGPU(t *testing.T) {
	tpuSpec := buildAcceleratorPodSpec(PlanPlacement("tpu-v6e-slice:4x4", 300_000_000_000))
	if got := tpuSpec.NodeSelector[gkeTPUAcceleratorLabel]; got != "tpu-v6e-slice" {
		t.Errorf("TPU accelerator selector = %q, want tpu-v6e-slice", got)
	}
	if got := tpuSpec.NodeSelector[gkeTPUTopologyLabel]; got != "4x4" {
		t.Errorf("TPU topology selector = %q, want 4x4", got)
	}
	if _, hasGPUSelector := tpuSpec.NodeSelector[gkeGPUAcceleratorLabel]; hasGPUSelector {
		t.Errorf("TPU pod spec must not set %s", gkeGPUAcceleratorLabel)
	}
	if len(tpuSpec.Tolerations) != 1 || tpuSpec.Tolerations[0].Key != "google.com/tpu" || tpuSpec.Tolerations[0].Effect != corev1.TaintEffectNoSchedule {
		t.Errorf("TPU tolerations = %+v, want google.com/tpu NoSchedule", tpuSpec.Tolerations)
	}
	wantFour := resource.MustParse("4")
	if got := tpuSpec.Requests[googleTPUResource]; got.Cmp(wantFour) != 0 {
		t.Errorf("TPU per-host request = %v, want 4", got)
	}
	if got := tpuSpec.Limits[googleTPUResource]; got.Cmp(wantFour) != 0 {
		t.Errorf("TPU per-host limit = %v, want 4", got)
	}
	if _, hasGPU := tpuSpec.Limits[nvidiaGPUResource]; hasGPU {
		t.Errorf("TPU pod spec must not set %s", nvidiaGPUResource)
	}
	wantEnv := func(env []corev1.EnvVar, want map[string]string) {
		t.Helper()
		got := make(map[string]string, len(env))
		for _, e := range env {
			got[e.Name] = e.Value
		}
		if len(got) != len(want) {
			t.Errorf("pod env = %+v, want %+v", env, want)
			return
		}
		for k, v := range want {
			if got[k] != v {
				t.Errorf("pod env[%q] = %q, want %q", k, got[k], v)
			}
		}
	}
	wantEnv(tpuSpec.Env, map[string]string{
		"PJRT_DEVICE":  "TPU",
		"XLA_USE_SPMD": "1",
	})

	tpu8Spec := buildAcceleratorPodSpec(PlanPlacement("tpu-v5-lite-podslice:2x4", 80_000_000_000))
	wantEnv(tpu8Spec.Env, map[string]string{
		"PJRT_DEVICE":  "TPU",
		"XLA_USE_SPMD": "1",
	})

	tpu1Spec := buildAcceleratorPodSpec(PlanPlacement("tpu-v6e-slice", 16_000_000_000))
	wantEnv(tpu1Spec.Env, map[string]string{
		"PJRT_DEVICE": "TPU",
	})

	gpuSpec := buildAcceleratorPodSpec(PlanPlacement("nvidia-l4", 16_000_000_000))
	if got := gpuSpec.NodeSelector[gkeGPUAcceleratorLabel]; got != "nvidia-l4" {
		t.Errorf("GPU accelerator selector = %q, want nvidia-l4", got)
	}
	if len(gpuSpec.Tolerations) != 1 || gpuSpec.Tolerations[0].Key != "nvidia.com/gpu" {
		t.Errorf("GPU tolerations = %+v, want nvidia.com/gpu", gpuSpec.Tolerations)
	}
	wantOne := resource.MustParse("1")
	if got := gpuSpec.Limits[nvidiaGPUResource]; got.Cmp(wantOne) != 0 {
		t.Errorf("GPU limit = %v, want 1", got)
	}
	if len(gpuSpec.Env) != 2 {
		t.Errorf("GPU pod spec env = %+v, want LD_LIBRARY_PATH and LIBRARY_PATH", gpuSpec.Env)
	}
}
