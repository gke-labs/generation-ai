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
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"

	"github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

const (
	gib = int64(1) << 30

	// acceleratorFitFraction is the share of accelerator memory the
	// resident weights may occupy; the remainder is KV cache,
	// activations, and compile workspace.
	acceleratorFitFraction = 0.85

	// defaultMaxExecutorCPUs caps the CPU request of a CPU-placed
	// executor. Decode on CPU is memory-bandwidth bound, so more cores
	// help only up to the socket's bandwidth. Override with
	// VXPU_CPU_EXECUTOR_MAX_CPUS.
	defaultMaxExecutorCPUs = 30

	gkeGPUAcceleratorLabel = "cloud.google.com/gke-accelerator"
	gkeTPUAcceleratorLabel = "cloud.google.com/gke-tpu-accelerator"
	gkeTPUTopologyLabel    = "cloud.google.com/gke-tpu-topology"
	nvidiaGPUResource      = corev1.ResourceName("nvidia.com/gpu")
	googleTPUResource      = corev1.ResourceName("google.com/tpu")
)

// Placement is the router's decision of where an executor runs and
// how big it is. The artifact is hardware-agnostic; the router sizes
// the pod from the manifest's weight bytes and falls back to a CPU
// node when the model cannot be resident on the configured
// accelerator.
type Placement struct {
	// Accelerator is the GKE accelerator label (with an optional ":topology"
	// suffix for single-host or multi-host TPU slices such as
	// "tpu-v5-lite-podslice:2x2" or "tpu-v6e-slice:4x4"), or "" for CPU.
	Accelerator string
	// WeightBytes is the total size of the weights the executor will
	// rehydrate (0 when unknown).
	WeightBytes int64
	Reason      string

	CPU         resource.Quantity
	Memory      resource.Quantity
	MemoryLimit resource.Quantity
	// Threads is the CPU thread count hint for a CPU executor
	// (OMP_NUM_THREADS); 0 for accelerator placements.
	Threads int
}

func (p Placement) IsAccelerator() bool { return p.Accelerator != "" }

// AcceleratorSpec returns the parsed GKE accelerator configuration for p.
func (p Placement) AcceleratorSpec() (machines.AcceleratorSpec, bool) {
	return machines.ParseAccelerator(p.Accelerator)
}

// IsTPU reports whether the placement targets Cloud TPU accelerators.
func (p Placement) IsTPU() bool {
	return machines.IsTPUAccelerator(p.Accelerator)
}

// IsMultiHostTPU reports whether the placement targets a multi-host Cloud TPU slice.
func (p Placement) IsMultiHostTPU() bool {
	spec, ok := p.AcceleratorSpec()
	return ok && spec.Device == "tpu" && spec.IsMultiHost()
}

// WorkerCount returns the number of coordinated executor pods for p (1 for CPU,
// GPU, and single-host TPU placements; N > 1 for multi-host TPU slices).
func (p Placement) WorkerCount() int {
	if spec, ok := p.AcceleratorSpec(); ok && spec.Hosts > 1 {
		return spec.Hosts
	}
	return 1
}

// tpuWorkerHostnames formats the comma-separated TPU_WORKER_HOSTNAMES list for
// worker pods 0..workerCount-1 backed by headless serviceName in namespace.
func tpuWorkerHostnames(serviceName, namespace string, workerCount int) string {
	hosts := make([]string, workerCount)
	for i := 0; i < workerCount; i++ {
		hostname := fmt.Sprintf("%s-%d", serviceName, i)
		if namespace != "" {
			hosts[i] = fmt.Sprintf("%s.%s.%s.svc.cluster.local", hostname, serviceName, namespace)
		} else {
			hosts[i] = fmt.Sprintf("%s.%s", hostname, serviceName)
		}
	}
	return strings.Join(hosts, ",")
}

// tpuWorkerEnv returns the GKE multi-host TPU coordination environment
// variables for worker workerID in a slice of workerCount hosts.
func tpuWorkerEnv(serviceName, namespace string, workerID, workerCount int) []corev1.EnvVar {
	return []corev1.EnvVar{
		{
			Name:  "TPU_WORKER_HOSTNAMES",
			Value: tpuWorkerHostnames(serviceName, namespace, workerCount),
		},
		{
			Name:  "TPU_WORKER_ID",
			Value: strconv.Itoa(workerID),
		},
	}
}

type acceleratorPodSpec struct {
	// NodeSelector holds the GKE accelerator node selector labels for the pod.
	NodeSelector map[string]string
	// Tolerations holds the GKE accelerator taint tolerations for the pod.
	Tolerations []corev1.Toleration
	// Requests holds the accelerator resource requests for the container.
	Requests corev1.ResourceList
	// Limits holds the accelerator resource limits for the container.
	Limits corev1.ResourceList
	// Env holds accelerator-specific environment variables for the container.
	Env []corev1.EnvVar
}

// buildAcceleratorPodSpec translates a Placement into GKE pod scheduling
// selectors, taint tolerations, device resource requests/limits, and
// accelerator environment variables.
func buildAcceleratorPodSpec(placement Placement) acceleratorPodSpec {
	spec, ok := placement.AcceleratorSpec()
	if !ok {
		return acceleratorPodSpec{}
	}
	qty := resource.MustParse(strconv.Itoa(spec.Count))
	if spec.Device == "tpu" {
		env := []corev1.EnvVar{
			{Name: "PJRT_DEVICE", Value: "TPU"},
		}
		if spec.Count > 1 {
			env = append(env, corev1.EnvVar{Name: "XLA_USE_SPMD", Value: "1"})
		}
		return acceleratorPodSpec{
			NodeSelector: map[string]string{
				gkeTPUAcceleratorLabel: spec.Label,
				gkeTPUTopologyLabel:    spec.Topology,
			},
			Tolerations: []corev1.Toleration{{
				Key:      string(googleTPUResource),
				Operator: corev1.TolerationOpExists,
				Effect:   corev1.TaintEffectNoSchedule,
			}},
			Requests: corev1.ResourceList{googleTPUResource: qty},
			Limits:   corev1.ResourceList{googleTPUResource: qty.DeepCopy()},
			Env:      env,
		}
	}
	return acceleratorPodSpec{
		NodeSelector: map[string]string{gkeGPUAcceleratorLabel: spec.Label},
		Tolerations: []corev1.Toleration{{
			Key:      string(nvidiaGPUResource),
			Operator: corev1.TolerationOpExists,
			Effect:   corev1.TaintEffectNoSchedule,
		}},
		Limits: corev1.ResourceList{nvidiaGPUResource: qty},
		Env: []corev1.EnvVar{
			{Name: "LD_LIBRARY_PATH", Value: "/usr/local/nvidia/lib64"},
			{Name: "LIBRARY_PATH", Value: "/usr/local/nvidia/lib64"},
		},
	}
}

// acceleratorMemoryBytes returns the accelerator's memory, or 0 if
// unknown.
func acceleratorMemoryBytes(accelerator string) int64 {
	if v := os.Getenv("VXPU_ACCELERATOR_MEMORY_GIB"); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f > 0 {
			return int64(f * float64(gib))
		}
	}
	if gb, ok := machines.AcceleratorMemoryGB(accelerator); ok {
		return int64(gb * 1e9)
	}
	return 0
}

func maxExecutorCPUs() int {
	if v := os.Getenv("VXPU_CPU_EXECUTOR_MAX_CPUS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return defaultMaxExecutorCPUs
}

// weightBytes sums the sizes of the files a manifest references.
func weightBytes(manifestJSON string) (int64, error) {
	var manifest v1alpha1.Manifest
	if err := json.Unmarshal([]byte(manifestJSON), &manifest); err != nil {
		return 0, fmt.Errorf("parsing manifest: %w", err)
	}
	var total int64
	for _, f := range manifest.Files {
		total += f.Size
	}
	return total, nil
}

// PlanPlacement decides where an executor for a model of weightBytes
// runs when the router is configured for accelerator (possibly "" or
// "none").
//
// The weights go to the accelerator when they fit within
// acceleratorFitFraction of its memory (an accelerator of unknown
// size is assumed to fit, preserving explicit operator intent).
// Otherwise the executor is a CPU pod sized from the weights: memory
// for the resident bf16 tensors plus headroom, and CPUs proportional
// to the weights up to maxExecutorCPUs.
func PlanPlacement(accelerator string, weightBytes int64) Placement {
	if _, ok := machines.ParseAccelerator(accelerator); ok {
		capacity := acceleratorMemoryBytes(accelerator)
		budget := int64(float64(capacity) * acceleratorFitFraction)
		if capacity == 0 || weightBytes <= budget {
			reason := "accelerator memory unknown; assuming the model fits"
			if capacity != 0 {
				reason = fmt.Sprintf("%.1f GB of weights fit the %s budget of %.1f GB",
					float64(weightBytes)/1e9, accelerator, float64(budget)/1e9)
			}
			return Placement{
				Accelerator: accelerator,
				WeightBytes: weightBytes,
				Reason:      reason,
				CPU:         resource.MustParse("4"),
				Memory:      resource.MustParse("20Gi"),
				MemoryLimit: resource.MustParse("24Gi"),
			}
		}
		return cpuPlacement(weightBytes, fmt.Sprintf(
			"%.1f GB of weights exceed the %s budget of %.1f GB; placing on CPU",
			float64(weightBytes)/1e9, accelerator, float64(budget)/1e9))
	}
	return cpuPlacement(weightBytes, "no accelerator configured")
}

func cpuPlacement(weightBytes int64, reason string) Placement {
	request := weightBytes + weightBytes/4 + gib
	limit := weightBytes + weightBytes/2 + 2*gib

	// One CPU per 2 GiB of weights, at least half a core, capped.
	cpus := float64(weightBytes) / float64(2*gib)
	if cpus < 0.5 {
		cpus = 0.5
	} else {
		cpus = math.Ceil(cpus)
	}
	cpus = math.Min(cpus, float64(maxExecutorCPUs()))
	threads := int(math.Max(1, math.Floor(cpus)))

	return Placement{
		Accelerator: "",
		WeightBytes: weightBytes,
		Reason:      reason,
		CPU:         *resource.NewMilliQuantity(int64(cpus*1000), resource.DecimalSI),
		Memory:      *resource.NewQuantity(request, resource.BinarySI),
		MemoryLimit: *resource.NewQuantity(limit, resource.BinarySI),
		Threads:     threads,
	}
}
