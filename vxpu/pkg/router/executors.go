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
	"context"
	"encoding/json"
	stderrors "errors"
	"fmt"
	"net"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/pki"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
)

// AgentMountMode selects how the vxpu-agent overlay image is attached to
// executor and compile pods when a separate agent image is configured.
type AgentMountMode string

const (
	// AgentMountImage mounts the vxpu-agent image directly via a Kubernetes
	// OCI Image Volume Mount (KEP-4639).
	AgentMountImage AgentMountMode = "image"
	// AgentMountInit copies the vxpu-agent overlay into an emptyDir volume
	// via an initContainer for clusters without OCI image volume support.
	AgentMountInit AgentMountMode = "init"

	agentOverlayVolumeName    = "vxpu-agent"
	agentOverlayMountPath     = "/opt/vxpu-agent"
	agentOverlayBinaryPath    = agentOverlayMountPath + "/bin/vxpu-agent"
	agentOverlayPythonPath    = agentOverlayMountPath + "/python"
	agentOverlayExtensionsDir = "/tmp/vxpu/.torch_extensions"
	agentOverlayInitName      = "vxpu-agent-init"
)

// ParseAgentMountMode parses an agent mount mode string. An empty value
// defaults to AgentMountImage.
func ParseAgentMountMode(raw string) (AgentMountMode, error) {
	switch AgentMountMode(strings.TrimSpace(raw)) {
	case "", AgentMountImage:
		return AgentMountImage, nil
	case AgentMountInit:
		return AgentMountInit, nil
	default:
		return "", fmt.Errorf("invalid agent mount mode %q: must be %q or %q", raw, AgentMountImage, AgentMountInit)
	}
}

// UseAgentOverlay configures an optional lightweight vxpu-agent overlay image
// mounted into executor and compile pods alongside the stable runtime image.
// Compiled artifacts remain keyed solely by the runtime image identity.
func (s *Server) UseAgentOverlay(agentImage string, mode AgentMountMode) {
	s.mu.Lock()
	s.agentImage = strings.TrimSpace(agentImage)
	if mode == "" {
		mode = AgentMountImage
	}
	s.agentMountMode = mode
	s.mu.Unlock()
}

// UseFallbackRuntimeImage configures the previous vxpu-runtime image whose
// compiled artifacts already exist in modelstore. When a named model lacks a
// compiled artifact for the target runtime image, the router keeps serving it
// on the fallback runtime while compiling the target artifact in the background.
func (s *Server) UseFallbackRuntimeImage(image string) {
	s.mu.Lock()
	s.fallbackImageName = strings.TrimSpace(image)
	s.mu.Unlock()
}

// SetRuntimeImage updates the target and fallback vxpu-runtime images and
// enqueues active reconciler instances so actively loaded models compile for
// the new target runtime in the background and cut over once ready.
func (s *Server) SetRuntimeImage(target, fallback string) {
	s.mu.Lock()
	s.imageName = strings.TrimSpace(target)
	s.fallbackImageName = strings.TrimSpace(fallback)
	s.mu.Unlock()
	if s.reconciler != nil {
		s.reconciler.EnqueueAll()
	}
}

// runtimeImage returns the target stable runtime image (or combined executor
// image in single-image mode) used as the pod base image and compiled artifact
// cache key.
func (s *Server) runtimeImage() string {
	s.mu.RLock()
	img := s.imageName
	s.mu.RUnlock()
	return img
}

// fallbackRuntimeImage returns the previous vxpu-runtime image configured for
// zero-downtime upgrades, or empty when unset or identical to runtimeImage.
func (s *Server) fallbackRuntimeImage() string {
	s.mu.RLock()
	target := s.imageName
	fallback := s.fallbackImageName
	s.mu.RUnlock()
	if fallback == "" || fallback == target {
		return ""
	}
	return fallback
}

// instanceRuntimeImage returns the runtime image configured for desired,
// defaulting to the server's current target runtime image.
func (s *Server) instanceRuntimeImage(desired *InstanceDesired) string {
	if desired != nil && desired.RuntimeImage != "" {
		return desired.RuntimeImage
	}
	return s.runtimeImage()
}

func (s *Server) agentOverlayConfig() (string, AgentMountMode) {
	s.mu.RLock()
	img := s.agentImage
	mode := s.agentMountMode
	s.mu.RUnlock()
	if mode == "" {
		mode = AgentMountImage
	}
	return img, mode
}

// podImageIdentity identifies the full container image configuration for
// package compile job deduplication. When no agent overlay is configured, it
// equals the runtime image.
func (s *Server) podImageIdentity() string {
	return s.podImageIdentityFor(s.runtimeImage())
}

func (s *Server) podImageIdentityFor(runtimeImg string) string {
	if runtimeImg == "" {
		runtimeImg = s.runtimeImage()
	}
	agentImg, mode := s.agentOverlayConfig()
	if agentImg == "" {
		return runtimeImg
	}
	return runtimeImg + "+" + agentImg + "@" + string(mode)
}

// annotateAgentOverlay adds agent overlay annotations to a pod or job metadata
// map when a separate agent overlay image is configured.
func (s *Server) annotateAgentOverlay(annotations map[string]string) {
	agentImg, mode := s.agentOverlayConfig()
	if agentImg == "" {
		return
	}
	annotations[annotationAgentImage] = agentImg
	annotations[annotationAgentMountMode] = string(mode)
}

// applyAgentOverlay attaches the vxpu-agent overlay volume, environment
// variables, and optional initContainer to a pod spec when a separate agent
// image is configured. When useAgentBinary is true, it sets the container's
// command to the overlaid vxpu-agent binary path.
func (s *Server) applyAgentOverlay(spec *corev1.PodSpec, container *corev1.Container, useAgentBinary bool) {
	agentImg, mode := s.agentOverlayConfig()
	if agentImg == "" {
		return
	}
	if mode == AgentMountInit {
		spec.Volumes = append(spec.Volumes, corev1.Volume{
			Name: agentOverlayVolumeName,
			VolumeSource: corev1.VolumeSource{
				EmptyDir: &corev1.EmptyDirVolumeSource{},
			},
		})
		spec.InitContainers = append(spec.InitContainers, corev1.Container{
			Name:    agentOverlayInitName,
			Image:   agentImg,
			Command: []string{"/bin/vxpu-agent"},
			Args:    []string{"--copy-overlay=" + agentOverlayMountPath},
			VolumeMounts: []corev1.VolumeMount{{
				Name:      agentOverlayVolumeName,
				MountPath: agentOverlayMountPath,
			}},
		})
	} else {
		spec.Volumes = append(spec.Volumes, corev1.Volume{
			Name: agentOverlayVolumeName,
			VolumeSource: corev1.VolumeSource{
				Image: &corev1.ImageVolumeSource{
					Reference: agentImg,
				},
			},
		})
	}

	container.VolumeMounts = append(container.VolumeMounts, corev1.VolumeMount{
		Name:      agentOverlayVolumeName,
		MountPath: agentOverlayMountPath,
		ReadOnly:  true,
	})
	container.Env = append(container.Env,
		corev1.EnvVar{Name: "PYTHONPATH", Value: agentOverlayPythonPath},
		corev1.EnvVar{Name: "TORCH_EXTENSIONS_DIR", Value: agentOverlayExtensionsDir},
	)
	if useAgentBinary {
		container.Command = []string{agentOverlayBinaryPath}
	}
}

// executorInfo is what the coordinator knows about one executor (#394):
// what it runs on, as it described itself, and the catalog machine that
// matches (nil: none does). The planner reasons over it.
type executorInfo struct {
	Endpoint string
	Probe    *pb.Probe
	Machine  *machines.Machine
}

// describeExecutor asks an executor once what hardware it runs on and caches
// the parsed probe. It does not sleep or retry; the reconciler owns retries.
func (s *Server) describeExecutor(ctx context.Context, client pb.ExecutorClient, endpoint string) (*executorInfo, error) {
	s.mu.RLock()
	info, known := s.executors[endpoint]
	s.mu.RUnlock()
	if known {
		return &info, nil
	}
	resp, err := client.Describe(ctx, &pb.DescribeRequest{})
	if err != nil {
		if status.Code(err) == codes.Unimplemented {
			return nil, nil
		}
		return nil, err
	}
	log := klog.FromContext(ctx)
	var probe pb.Probe
	if err := json.Unmarshal([]byte(resp.HardwareJson), &probe); err != nil {
		log.Info("Executor described itself unreadably", "endpoint", endpoint, "error", err.Error())
		return nil, nil
	}
	info = executorInfo{Endpoint: endpoint, Probe: &probe, Machine: machines.Match(&probe)}
	s.mu.Lock()
	if s.executors == nil {
		s.executors = map[string]executorInfo{}
	}
	s.executors[endpoint] = info
	s.mu.Unlock()
	machine := "not in the catalog"
	if info.Machine != nil {
		machine = info.Machine.Name
	}
	log.Info("Executor described", "endpoint", endpoint, "machine", machine, "device", probe.Device, "cpu", probe.Cpu,
		"cpu_threads", probe.CpuThreads, "ram_bytes", probe.RamBytes, "accelerator", probe.Gpu, "accelerator_count", probe.GpuCount)
	return &info, nil
}

// waitForExecutor waits until an external executor at endpoint answers,
// bounded by ctx.
func (s *Server) waitForExecutor(ctx context.Context, client pb.ExecutorClient, endpoint string) (*executorInfo, error) {
	log := klog.FromContext(ctx)
	for attempt := 0; ; attempt++ {
		callCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
		info, err := s.describeExecutor(callCtx, client, endpoint)
		cancel()
		if err == nil {
			return info, nil
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		log.V(2).Info("Waiting for the executor to answer", "endpoint", endpoint, "attempt", attempt, "error", err.Error())
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(200 * time.Millisecond):
		}
	}
}

// freeExecutors describes the external executors the planner may give
// the experts of the engine at engine to: not engine itself, holding no
// model, and serving no other engine's experts. One that does not answer
// within describeWait is left out. With no engine address, none.
func (s *Server) freeExecutors(ctx context.Context, engine string) []planner.Executor {
	if engine == "" {
		return nil
	}
	var free []planner.Executor
	for _, addr := range s.externalExecutors {
		s.mu.RLock()
		_, busy := s.externalModel[addr]
		holder, serving := s.expertHolders[addr]
		info, known := s.executors[addr]
		s.mu.RUnlock()
		if addr == engine || busy || (serving && holder != engine) {
			continue
		}
		if !known {
			conn, err := s.executorConn(addr)
			if err != nil {
				continue
			}
			describeCtx, cancel := context.WithTimeout(ctx, describeWait)
			described, dErr := s.waitForExecutor(describeCtx, pb.NewExecutorClient(conn), addr)
			cancel()
			if dErr != nil || described == nil {
				continue
			}
			info = *described
		}
		free = append(free, planner.Executor{Address: addr, Probe: info.Probe})
	}
	return free
}

// describeWait is how long planning waits for an executor it has not
// heard from: the load it plans is waiting too.
const describeWait = 5 * time.Second

// claimHelper books the executor at addr for the experts of the engine at
// engine, before it is asked to load them, so two loads planning at once
// cannot both take it; false if another engine holds it.
func (s *Server) claimHelper(addr, engine string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if holder, ok := s.expertHolders[addr]; ok && holder != engine {
		return false
	}
	if s.expertHolders == nil {
		s.expertHolders = map[string]string{}
	}
	s.expertHolders[addr] = engine
	return true
}

// releaseHelpersLocked frees the executors holding experts for the engine
// at engine (re-planned, evicted or replaced). The caller holds s.mu.
func (s *Server) releaseHelpersLocked(engine string) {
	for addr, holder := range s.expertHolders {
		if holder == engine {
			delete(s.expertHolders, addr)
		}
	}
}

// remoteNodes is one executor's share of a model's nodes, as placed.
type remoteNodes struct {
	// address is the host:port where the remote executor answers.
	address string
	// layers lists the expert layers assigned to this executor.
	layers []int
	// entries lists the engine mailboxes for these nodes, formatted as name=tcp://host:port/index.
	entries []string
	reason  string
	err     error
}

// serveNodesOf has each executor (by address) serve the experts nodes of
// its layers: the decode step's nodes, as the engine's executor describes
// them (DescribeNodes), named by layer, then ServeNodes on each.
func (s *Server) serveNodesOf(ctx context.Context, model string, engine *executorInfo, manifest, binding, decode []byte,
	layersByExecutor map[string][]int) ([]remoteNodes, error) {
	if engine == nil {
		return nil, fmt.Errorf("the engine's executor did not describe itself")
	}
	conn, err := s.executorConn(engine.Endpoint)
	if err != nil {
		return nil, err
	}
	describeCtx, cancel := context.WithTimeout(ctx, 5*time.Minute) // it loads the decode graph, without weights
	described, err := pb.NewExecutorClient(conn).DescribeNodes(describeCtx, &pb.DescribeNodesRequest{
		ManifestJson: string(manifest), BindingJson: string(binding), DecodeGraph: decode})
	cancel()
	if err != nil {
		return nil, fmt.Errorf("DescribeNodes: %w", err)
	}
	var nodes []struct {
		Name       string `json:"name"`
		Collection string `json:"collection"`
		Index      int    `json:"index"`
	}
	if err := json.Unmarshal([]byte(described.NodesJson), &nodes); err != nil {
		return nil, fmt.Errorf("DescribeNodes: %w", err)
	}
	experts := map[int]string{} // layer -> its experts node
	for _, n := range nodes {
		if n.Collection == "experts" {
			experts[n.Index] = n.Name
		}
	}
	var out []remoteNodes
	for _, addr := range sortedKeys(layersByExecutor) {
		layers := layersByExecutor[addr]
		r := remoteNodes{layers: layers}
		var names []string
		for _, layer := range layers {
			name, ok := experts[layer]
			if !ok {
				r.err = fmt.Errorf("layer %d has no experts node", layer)
				break
			}
			names = append(names, name)
		}
		if r.err == nil {
			r.address, r.err = s.serveNodes(ctx, engine.Endpoint, addr, manifest, binding, decode, names)
		}
		if r.err != nil {
			r.reason = fmt.Sprintf("experts: %s could not serve layers %v (%v): the engine holds them", addr, layers, r.err)
		} else {
			for i, name := range names {
				r.entries = append(r.entries, fmt.Sprintf("%s=tcp://%s/%d", name, r.address, i))
			}
			r.reason = fmt.Sprintf("experts: %s serves the nodes of layers %d-%d at tcp://%s", addr, layers[0], layers[len(layers)-1], r.address)
		}
		out = append(out, r)
	}
	return out, nil
}

// serveNodes asks the executor at addr to serve nodes of the artifact to
// the engine at engine, and returns where (host:port). The executor is
// claimed for that engine first, and freed if it fails.
func (s *Server) serveNodes(ctx context.Context, engine, addr string, manifest, binding, decode []byte, names []string) (string, error) {
	if !s.claimHelper(addr, engine) {
		return "", fmt.Errorf("%s serves another engine's experts", addr)
	}
	served := false
	defer func() {
		if !served {
			s.mu.Lock()
			if s.expertHolders[addr] == engine {
				delete(s.expertHolders, addr)
			}
			s.mu.Unlock()
		}
	}()
	conn, err := s.executorConn(addr)
	if err != nil {
		return "", err
	}
	callCtx, cancel := context.WithTimeout(ctx, 30*time.Minute) // it loads the residents and builds the packages first
	defer cancel()
	resp, err := pb.NewExecutorClient(conn).ServeNodes(callCtx, &pb.ServeNodesRequest{
		ManifestJson: string(manifest), BindingJson: string(binding), DecodeGraph: decode, Nodes: names})
	if err != nil {
		return "", err
	}
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return "", err
	}
	served = true
	return net.JoinHostPort(host, strconv.Itoa(int(resp.Port))), nil
}

const executorServiceConfig = `{
	"methodConfig": [{
		"name": [
			{"service": "vxpu.Executor", "method": "TokenizeChat"},
			{"service": "vxpu.Executor", "method": "GetVocab"},
			{"service": "vxpu.Executor", "method": "NewSession"},
			{"service": "vxpu.Executor", "method": "Describe"},
			{"service": "vxpu.Executor", "method": "DescribeNodes"},
			{"service": "vxpu.Executor", "method": "GetLoad"},
			{"service": "vxpu.Executor", "method": "LoadModel"}
		],
		"waitForReady": true,
		"retryPolicy": {
			"maxAttempts": 5,
			"initialBackoff": "0.01s",
			"maxBackoff": "0.1s",
			"backoffMultiplier": 2.0,
			"retryableStatusCodes": ["UNAVAILABLE"]
		}
	}]
}`

// dialExecutor connects to the unified executor/worker server at addr using
// creds (or plaintext when creds is nil), with room for large model graphs and
// tensor transfers in one message. It configures retries only for idempotent
// Executor methods that are safe to repeat if the server restarts.
func dialExecutor(addr string, creds credentials.TransportCredentials) (*grpc.ClientConn, error) {
	if creds == nil {
		creds = insecure.NewCredentials()
	}
	return grpc.NewClient(
		addr,
		grpc.WithTransportCredentials(creds),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(workerMaxMsgSize),
			grpc.MaxCallSendMsgSize(workerMaxMsgSize),
		),
		grpc.WithDefaultServiceConfig(executorServiceConfig),
	)
}

const (
	// labelTPUWorkerID records a pod's 0-based worker index in a multi-host TPU slice.
	labelTPUWorkerID = "vxpu.gke-labs.dev/tpu-worker"

	// gkeNodePoolLabel is the GKE node label identifying a physical node pool (one TPU slice).
	gkeNodePoolLabel = "cloud.google.com/gke-nodepool"

	// tpuMeshPort is the default GKE Cloud TPU inter-worker mesh port exposed by the headless Service.
	tpuMeshPort = 8471
)

func executorPodName(modelID string) string {
	return "vxpu-executor-" + modelID
}

func executorSliceServiceName(modelID string) string {
	return "vxpu-executor-" + modelID
}

func executorWorkerPodName(modelID string, workerID int) string {
	return fmt.Sprintf("vxpu-executor-%s-%d", modelID, workerID)
}

func executorModelSelector(modelID string) string {
	return fmt.Sprintf("app=vxpu-executor,model-id=%s", modelID)
}

func (s *Server) hasMultiHostTPU() bool {
	return Placement{Accelerator: s.accelerator}.IsMultiHostTPU()
}

func podNeedsRecreation(pod *corev1.Pod) bool {
	return pod.DeletionTimestamp != nil ||
		pod.Status.Phase == corev1.PodFailed ||
		pod.Status.Phase == corev1.PodSucceeded ||
		pod.Status.Phase == corev1.PodUnknown
}

// buildExecutorHeadlessService constructs the headless Service that provides
// stable indexed DNS records for worker pods 0..N-1 in a multi-host TPU slice.
func (s *Server) buildExecutorHeadlessService(modelID string) *corev1.Service {
	return &corev1.Service{
		ObjectMeta: metav1.ObjectMeta{
			Name:      executorSliceServiceName(modelID),
			Namespace: s.namespace,
			Labels: map[string]string{
				"app":      "vxpu-executor",
				"model-id": modelID,
			},
		},
		Spec: corev1.ServiceSpec{
			ClusterIP:                corev1.ClusterIPNone,
			PublishNotReadyAddresses: true,
			Selector: map[string]string{
				"app":      "vxpu-executor",
				"model-id": modelID,
			},
			Ports: []corev1.ServicePort{
				{
					Name:       "executor",
					Port:       int32(s.executorPort),
					TargetPort: intstr.FromInt32(int32(s.executorPort)),
				},
				{
					Name:       "agent",
					Port:       int32(s.agentPort),
					TargetPort: intstr.FromInt32(int32(s.agentPort)),
				},
				{
					Name:       "tpu-mesh",
					Port:       tpuMeshPort,
					TargetPort: intstr.FromInt32(tpuMeshPort),
				},
			},
		},
	}
}

func headlessServiceMatches(svc *corev1.Service, modelID string) bool {
	return svc.DeletionTimestamp == nil &&
		svc.Spec.ClusterIP == corev1.ClusterIPNone &&
		svc.Spec.PublishNotReadyAddresses &&
		svc.Spec.Selector["app"] == "vxpu-executor" &&
		svc.Spec.Selector["model-id"] == modelID
}

func (s *Server) ensureExecutorHeadlessService(ctx context.Context, modelID string) error {
	svcName := executorSliceServiceName(modelID)
	existing, err := s.clientset.CoreV1().Services(s.namespace).Get(ctx, svcName, metav1.GetOptions{})
	if err != nil {
		if !apierrors.IsNotFound(err) {
			return fmt.Errorf("getting headless service %s: %w", svcName, err)
		}
		existing = nil
	}
	recreating := false
	if existing != nil {
		if headlessServiceMatches(existing, modelID) {
			return nil
		}
		recreating = true
		if existing.DeletionTimestamp == nil {
			if err := s.clientset.CoreV1().Services(s.namespace).Delete(ctx, svcName, metav1.DeleteOptions{}); err != nil && !apierrors.IsNotFound(err) {
				return fmt.Errorf("deleting mismatched headless service %s: %w", svcName, err)
			}
		}
	}
	want := s.buildExecutorHeadlessService(modelID)
	if _, err := s.clientset.CoreV1().Services(s.namespace).Create(ctx, want, metav1.CreateOptions{}); err != nil {
		if !recreating && apierrors.IsAlreadyExists(err) {
			return nil
		}
		return fmt.Errorf("creating headless service %s: %w", svcName, err)
	}
	return nil
}

// deleteExecutorHeadlessService removes the headless Service for modelID,
// ignoring NotFound and returning all other errors.
func (s *Server) deleteExecutorHeadlessService(ctx context.Context, modelID string) error {
	svcName := executorSliceServiceName(modelID)
	if err := s.clientset.CoreV1().Services(s.namespace).Delete(ctx, svcName, metav1.DeleteOptions{}); err != nil {
		if apierrors.IsNotFound(err) {
			return nil
		}
		return fmt.Errorf("deleting executor headless service %s: %w", svcName, err)
	}
	klog.FromContext(ctx).Info("Deleted executor headless service", "modelID", modelID, "service", svcName)
	return nil
}

// buildExecutorPod constructs a single-pod or indexed multi-host TPU worker Pod
// spec for modelID.
func (s *Server) buildExecutorPod(modelID string, placement Placement, runtimeImg, storeURL string, agentMTLS bool, workerID, workerCount int) *corev1.Pod {
	var nodeSelector map[string]string
	var tolerations []corev1.Toleration
	var resources corev1.ResourceRequirements
	var containerEnv []corev1.EnvVar

	if placement.IsAccelerator() {
		accelSpec := buildAcceleratorPodSpec(placement)
		nodeSelector = accelSpec.NodeSelector
		tolerations = accelSpec.Tolerations
		resources = corev1.ResourceRequirements{
			Requests: corev1.ResourceList{
				corev1.ResourceCPU:    placement.CPU,
				corev1.ResourceMemory: placement.Memory,
				// Request 4Gi of ephemeral storage so executor pods schedule on
				// standard 100 GB boot-disk accelerator nodes and pack onto multi-device nodes.
				// Executors stream weights into memory and stage only compact
				// compiled artifacts and compile scratch in /tmp/vxpu.
				// The work emptyDir still allows up to 80Gi on nodes with larger disks.
				corev1.ResourceEphemeralStorage: resource.MustParse("4Gi"),
			},
			Limits: corev1.ResourceList{
				corev1.ResourceMemory: placement.MemoryLimit,
			},
		}
		for k, v := range accelSpec.Requests {
			resources.Requests[k] = v.DeepCopy()
		}
		for k, v := range accelSpec.Limits {
			resources.Limits[k] = v.DeepCopy()
		}
		containerEnv = append(containerEnv, accelSpec.Env...)
	} else {
		// CPU executor: weights are resident in RAM, so memory is
		// sized from the manifest; no CPU limit so the bandwidth-
		// bound decode loop can use what the node has spare.
		resources = corev1.ResourceRequirements{
			Requests: corev1.ResourceList{
				corev1.ResourceCPU:    placement.CPU,
				corev1.ResourceMemory: placement.Memory,
			},
			Limits: corev1.ResourceList{
				corev1.ResourceMemory: placement.MemoryLimit,
			},
		}
		containerEnv = []corev1.EnvVar{
			{
				Name:  "OMP_NUM_THREADS",
				Value: fmt.Sprintf("%d", placement.Threads),
			},
		}
	}

	podName := executorPodName(modelID)
	labels := map[string]string{
		"app":      "vxpu-executor",
		"model-id": modelID,
	}
	var hostname, subdomain string
	var affinity *corev1.Affinity
	if workerCount > 1 {
		svcName := executorSliceServiceName(modelID)
		podName = executorWorkerPodName(modelID, workerID)
		labels[labelTPUWorkerID] = strconv.Itoa(workerID)
		hostname = podName
		subdomain = svcName
		containerEnv = append(containerEnv, tpuWorkerEnv(svcName, s.namespace, workerID, workerCount)...)
		affinity = &corev1.Affinity{
			PodAffinity: &corev1.PodAffinity{
				RequiredDuringSchedulingIgnoredDuringExecution: []corev1.PodAffinityTerm{
					{
						TopologyKey: gkeNodePoolLabel,
						LabelSelector: &metav1.LabelSelector{
							MatchLabels: map[string]string{
								"app":      "vxpu-executor",
								"model-id": modelID,
							},
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      labelTPUWorkerID,
									Operator: metav1.LabelSelectorOpExists,
								},
							},
						},
					},
				},
			},
		}
	}

	containerEnv = append(containerEnv, corev1.EnvVar{
		Name: "POD_IP",
		ValueFrom: &corev1.EnvVarSource{
			FieldRef: &corev1.ObjectFieldSelector{
				FieldPath: "status.podIP",
			},
		},
	})

	agentArgs := []string{"--host=$(POD_IP)"}
	if storeURL != "" {
		agentArgs = append(agentArgs, "--store="+storeURL)
	}

	workSizeLimit := resource.MustParse("80Gi")
	volumes := []corev1.Volume{
		{
			Name: "work",
			VolumeSource: corev1.VolumeSource{
				EmptyDir: &corev1.EmptyDirVolumeSource{
					SizeLimit: &workSizeLimit,
				},
			},
		},
	}
	volumeMounts := []corev1.VolumeMount{
		{
			Name:      "work",
			MountPath: "/tmp/vxpu",
		},
	}
	if agentMTLS {
		mode0400 := int32(0o400)
		volumes = append(volumes, corev1.Volume{
			Name: agentTLSVolumeName,
			VolumeSource: corev1.VolumeSource{
				Projected: &corev1.ProjectedVolumeSource{
					Sources: []corev1.VolumeProjection{
						{
							ConfigMap: &corev1.ConfigMapProjection{
								LocalObjectReference: corev1.LocalObjectReference{
									Name: pki.CABundleConfigMapName,
								},
								Items: []corev1.KeyToPath{
									{Key: "ca.crt", Path: "ca.crt"},
								},
							},
						},
						{
							Secret: &corev1.SecretProjection{
								LocalObjectReference: corev1.LocalObjectReference{
									Name: pki.AgentSecretName,
								},
								Items: []corev1.KeyToPath{
									{Key: corev1.TLSCertKey, Path: corev1.TLSCertKey, Mode: &mode0400},
									{Key: corev1.TLSPrivateKeyKey, Path: corev1.TLSPrivateKeyKey, Mode: &mode0400},
								},
							},
						},
					},
				},
			},
		})
		volumeMounts = append(volumeMounts, corev1.VolumeMount{
			Name:      agentTLSVolumeName,
			MountPath: agentTLSMountPath,
			ReadOnly:  true,
		})
		agentArgs = append(agentArgs, "--tls-dir="+agentTLSMountPath)
	}

	automountServiceAccountToken := false
	newPod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:        podName,
			Namespace:   s.namespace,
			Labels:      labels,
			Annotations: s.executorAnnotations(placement, runtimeImg, storeURL, agentMTLS),
		},
		Spec: corev1.PodSpec{
			ServiceAccountName:           agentServiceAccountName,
			AutomountServiceAccountToken: &automountServiceAccountToken,
			Hostname:                     hostname,
			Subdomain:                    subdomain,
			Affinity:                     affinity,
			NodeSelector:                 nodeSelector,
			Tolerations:                  tolerations,
			Volumes:                      volumes,
			Containers: []corev1.Container{
				{
					Name:  "executor",
					Image: runtimeImg,
					Args:  agentArgs,
					Ports: []corev1.ContainerPort{
						{
							Name:          "executor",
							ContainerPort: int32(s.executorPort),
						},
						{
							Name:          "agent",
							ContainerPort: int32(s.agentPort),
						},
					},
					ReadinessProbe: &corev1.Probe{
						ProbeHandler: corev1.ProbeHandler{
							TCPSocket: &corev1.TCPSocketAction{
								Port: intstr.FromInt32(int32(s.agentPort)),
							},
						},
						InitialDelaySeconds: 1,
						PeriodSeconds:       2,
					},
					VolumeMounts: volumeMounts,
					Env:          containerEnv,
					Resources:    resources,
				},
			},
			RestartPolicy: corev1.RestartPolicyNever,
		},
	}
	s.applyAgentOverlay(&newPod.Spec, &newPod.Spec.Containers[0], true)
	return newPod
}

func (s *Server) executorWorkerPodMatches(pod *corev1.Pod, modelID string, p Placement, runtimeImg, storeURL string, agentMTLS bool) bool {
	if !s.executorPodMatches(pod, p, runtimeImg, storeURL, agentMTLS) {
		return false
	}
	if p.IsMultiHostTPU() {
		if pod.Spec.Subdomain != executorSliceServiceName(modelID) || pod.Spec.Hostname != pod.Name {
			return false
		}
	}
	return true
}

// listExecutorPods returns all pods associated with modelID, combining labeled
// executor pods with an unlabeled single pod named vxpu-executor-<modelID>.
func (s *Server) listExecutorPods(ctx context.Context, modelID string) ([]*corev1.Pod, error) {
	list, err := s.clientset.CoreV1().Pods(s.namespace).List(ctx, metav1.ListOptions{
		LabelSelector: executorModelSelector(modelID),
	})
	if err != nil {
		return nil, fmt.Errorf("listing executor pods for %s: %w", modelID, err)
	}
	byName := make(map[string]*corev1.Pod, len(list.Items)+1)
	for i := range list.Items {
		p := list.Items[i].DeepCopy()
		byName[p.Name] = p
	}
	singleName := executorPodName(modelID)
	if _, seen := byName[singleName]; !seen {
		pod, err := s.clientset.CoreV1().Pods(s.namespace).Get(ctx, singleName, metav1.GetOptions{})
		if err != nil {
			if !apierrors.IsNotFound(err) {
				return nil, fmt.Errorf("getting executor pod %s: %w", singleName, err)
			}
			pod = nil
		}
		if pod != nil {
			byName[pod.Name] = pod
		}
	}
	pods := make([]*corev1.Pod, 0, len(byName))
	for _, p := range byName {
		pods = append(pods, p)
	}
	sort.Slice(pods, func(i, j int) bool { return pods[i].Name < pods[j].Name })
	return pods, nil
}

func (s *Server) waitPodsDeleted(ctx context.Context, podNames []string) error {
	remaining := append([]string(nil), podNames...)
	err := wait.PollUntilContextTimeout(ctx, time.Second, time.Minute, true, func(ctx context.Context) (bool, error) {
		var still []string
		for _, name := range remaining {
			_, err := s.clientset.CoreV1().Pods(s.namespace).Get(ctx, name, metav1.GetOptions{})
			if apierrors.IsNotFound(err) {
				continue
			}
			if err != nil && (apierrors.IsForbidden(err) || apierrors.IsUnauthorized(err)) {
				return false, fmt.Errorf("checking deleted pod %s: %w", name, err)
			}
			still = append(still, name)
		}
		remaining = still
		return len(remaining) == 0, nil
	})
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return fmt.Errorf("pods %v still exist after deletion: %w", remaining, err)
	}
	return nil
}

func (s *Server) deleteExecutorPods(ctx context.Context, pods []*corev1.Pod, waitForDeletion bool) error {
	log := klog.FromContext(ctx)
	var errs []error
	var deletedNames []string
	for _, pod := range pods {
		if pod.Status.PodIP != "" {
			s.RemoveExecutor(ctx, fmt.Sprintf("%s:%d", pod.Status.PodIP, s.executorPort))
			if ep := s.currentWorkerEndpoint(pod.Status.PodIP); ep != "" {
				s.dropWorkerEndpoint(ctx, pod.Status.PodIP, ep)
			}
		}
		err := s.clientset.CoreV1().Pods(s.namespace).Delete(ctx, pod.Name, metav1.DeleteOptions{})
		if err != nil {
			if apierrors.IsNotFound(err) {
				deletedNames = append(deletedNames, pod.Name)
				continue
			}
			errs = append(errs, fmt.Errorf("deleting executor pod %s: %w", pod.Name, err))
			continue
		}
		log.Info("Deleted executor pod", "pod", pod.Name)
		deletedNames = append(deletedNames, pod.Name)
	}
	if waitForDeletion && len(deletedNames) > 0 {
		if err := s.waitPodsDeleted(ctx, deletedNames); err != nil {
			errs = append(errs, err)
		}
	}
	return stderrors.Join(errs...)
}

// deleteExecutorResources deletes the headless Service (when multi-host
// resources exist or are configured) and all executor pods associated with
// modelID. When slice pods are present and deleting the headless Service fails,
// it returns early before removing the slice pods so retries still observe
// hadSlicePods even across a router downgrade.
func (s *Server) deleteExecutorResources(ctx context.Context, modelID string) error {
	pods, err := s.listExecutorPods(ctx, modelID)
	if err != nil {
		return err
	}
	singleName := executorPodName(modelID)
	hadSlicePods := false
	for _, p := range pods {
		if p.Name != singleName {
			hadSlicePods = true
			break
		}
	}
	var svcErr error
	if hadSlicePods || s.hasMultiHostTPU() {
		svcErr = s.deleteExecutorHeadlessService(ctx, modelID)
		if svcErr != nil && hadSlicePods {
			return svcErr
		}
	}
	podErr := s.deleteExecutorPods(ctx, pods, false)
	return stderrors.Join(svcErr, podErr)
}

// lookupRunningExecutorPods finds the running pod IP(s) for modelID without
// creating resources. For multi-host TPU slices, it returns worker IPs 0..N-1
// only when the entire slice is Running and consistent; otherwise errNoExecutor.
func (s *Server) lookupRunningExecutorPods(ctx context.Context, modelID string) ([]string, error) {
	pods, err := s.listExecutorPods(ctx, modelID)
	if err != nil {
		return nil, err
	}
	singleName := executorPodName(modelID)
	var singlePod *corev1.Pod
	var slicePods []*corev1.Pod
	for _, p := range pods {
		if p.Name == singleName {
			singlePod = p
		} else {
			slicePods = append(slicePods, p)
		}
	}
	if singlePod != nil && len(slicePods) == 0 {
		if singlePod.DeletionTimestamp == nil && singlePod.Status.Phase == corev1.PodRunning && singlePod.Status.PodIP != "" {
			return []string{singlePod.Status.PodIP}, nil
		}
		return nil, errNoExecutor
	}
	if singlePod != nil || len(slicePods) == 0 {
		return nil, errNoExecutor
	}
	accel := slicePods[0].Annotations[annotationAccelerator]
	spec, ok := machines.ParseAccelerator(accel)
	if !ok || spec.Device != "tpu" || !spec.IsMultiHost() || len(slicePods) != spec.Hosts {
		return nil, errNoExecutor
	}
	byName := make(map[string]*corev1.Pod, len(slicePods))
	for _, p := range slicePods {
		if p.Annotations[annotationAccelerator] != accel || p.DeletionTimestamp != nil {
			return nil, errNoExecutor
		}
		byName[p.Name] = p
	}
	ips := make([]string, spec.Hosts)
	for i := 0; i < spec.Hosts; i++ {
		p, exists := byName[executorWorkerPodName(modelID, i)]
		if !exists || p.Status.Phase != corev1.PodRunning || p.Status.PodIP == "" {
			return nil, errNoExecutor
		}
		ips[i] = p.Status.PodIP
	}
	return ips, nil
}

func (s *Server) classifyTPUSlicePods(existing []*corev1.Pod, modelID string, placement Placement, runtimeImg, storeURL string, agentMTLS bool) (map[int]*corev1.Pod, []*corev1.Pod, bool) {
	workerCount := placement.WorkerCount()
	wantNames := make(map[string]int, workerCount)
	for i := 0; i < workerCount; i++ {
		wantNames[executorWorkerPodName(modelID, i)] = i
	}
	present := make(map[int]*corev1.Pod, workerCount)
	var stale []*corev1.Pod
	recreate := false
	anyRunning := false
	for _, p := range existing {
		idx, expected := wantNames[p.Name]
		if !expected {
			stale = append(stale, p)
			continue
		}
		if !s.executorWorkerPodMatches(p, modelID, placement, runtimeImg, storeURL, agentMTLS) || podNeedsRecreation(p) {
			recreate = true
		}
		if p.Status.Phase == corev1.PodRunning {
			anyRunning = true
		}
		present[idx] = p
	}
	// If a worker pod disappeared while peers are already Running, recreate the
	// entire slice so all workers re-enter lockstep SPMD startup together.
	if len(present) > 0 && len(present) < workerCount && anyRunning {
		recreate = true
	}
	return present, stale, recreate
}

func sliceRunningIPs(present map[int]*corev1.Pod, workerCount int) ([]string, bool) {
	if len(present) != workerCount {
		return nil, false
	}
	ips := make([]string, workerCount)
	for i := 0; i < workerCount; i++ {
		p := present[i]
		if p == nil || p.Status.Phase != corev1.PodRunning || p.Status.PodIP == "" {
			return nil, false
		}
		ips[i] = p.Status.PodIP
	}
	return ips, true
}

// getOrStartTPUSlice provisions or reconciles a coordinated multi-host GKE TPU
// slice (headless Service + worker pods 0..N-1) and returns all worker pod IPs
// ordered by worker index.
func (s *Server) getOrStartTPUSlice(ctx context.Context, modelID string, placement Placement, runtimeImg string) ([]string, error) {
	log := klog.FromContext(ctx)
	workerCount := placement.WorkerCount()
	storeURL := s.weightStoreURL()
	agentMTLS := s.agentCreds != nil

	existingPods, err := s.listExecutorPods(ctx, modelID)
	if err != nil {
		return nil, err
	}

	present, stalePods, recreateSlice := s.classifyTPUSlicePods(existingPods, modelID, placement, runtimeImg, storeURL, agentMTLS)
	if recreateSlice {
		log.Info("Recreating multi-host TPU slice pods", "modelID", modelID, "workers", workerCount, "existing", len(existingPods))
		if err := s.deleteExecutorPods(ctx, existingPods, true); err != nil {
			return nil, err
		}
		clear(present)
	} else if len(stalePods) > 0 {
		log.Info("Deleting stale executor pods before multi-host TPU slice creation", "modelID", modelID, "stale", len(stalePods))
		if err := s.deleteExecutorPods(ctx, stalePods, true); err != nil {
			return nil, err
		}
	}

	if err := s.ensureExecutorHeadlessService(ctx, modelID); err != nil {
		return nil, err
	}

	if ips, ok := sliceRunningIPs(present, workerCount); ok {
		return ips, nil
	}

	podNames := make([]string, workerCount)
	agentImg, _ := s.agentOverlayConfig()
	for i := 0; i < workerCount; i++ {
		podNames[i] = executorWorkerPodName(modelID, i)
		if _, ok := present[i]; ok {
			continue
		}
		pod := s.buildExecutorPod(modelID, placement, runtimeImg, storeURL, agentMTLS, i, workerCount)
		log.Info("Creating multi-host TPU executor pod", "pod", pod.Name, "workerID", i, "workers", workerCount,
			"image", runtimeImg, "agentImage", agentImg, "accelerator", placement.Accelerator,
			"weightBytes", placement.WeightBytes, "reason", placement.Reason)
		if _, err := s.clientset.CoreV1().Pods(s.namespace).Create(ctx, pod, metav1.CreateOptions{}); err != nil && !apierrors.IsAlreadyExists(err) {
			return nil, fmt.Errorf("failed to create pod %s: %w", pod.Name, err)
		}
	}
	return s.waitForPodIPs(ctx, modelID, podNames)
}

func (s *Server) waitForPodIPs(ctx context.Context, modelID string, podNames []string) ([]string, error) {
	log := klog.FromContext(ctx)
	log.Info("Waiting for executor pods to be running and get IPs", "pods", podNames)
	var ips []string
	err := wait.PollUntilContextTimeout(ctx, 2*time.Second, 10*time.Minute, true, func(ctx context.Context) (bool, error) {
		pods, err := s.listExecutorPods(ctx, modelID)
		if err != nil {
			if apierrors.IsForbidden(err) || apierrors.IsUnauthorized(err) {
				return false, err
			}
			log.Error(err, "failed to list executor pods while waiting for IPs, retrying", "modelID", modelID)
			return false, nil
		}
		byName := make(map[string]*corev1.Pod, len(pods))
		for _, p := range pods {
			byName[p.Name] = p
		}
		tickIPs := make([]string, len(podNames))
		for idx, podName := range podNames {
			pod, ok := byName[podName]
			if !ok {
				return false, fmt.Errorf("pod %s was deleted while starting", podName)
			}
			if pod.DeletionTimestamp != nil {
				return false, fmt.Errorf("pod %s is terminating while starting", podName)
			}
			if pod.Status.Phase == corev1.PodFailed || pod.Status.Phase == corev1.PodSucceeded || pod.Status.Phase == corev1.PodUnknown {
				return false, fmt.Errorf("pod %s exited with phase %s", podName, pod.Status.Phase)
			}
			if pod.Status.Phase != corev1.PodRunning || pod.Status.PodIP == "" {
				return false, nil
			}
			tickIPs[idx] = pod.Status.PodIP
		}
		ips = tickIPs
		return true, nil
	})
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, err
	}
	return ips, nil
}

// sliceProcessState summarizes the observed GetProcess state of a process
// across every host in an executor or worker slice.
type sliceProcessState struct {
	// endpoints holds the reported endpoint for each running host, indexed 0..N-1.
	endpoints []string
	// allRunning reports whether every host in the slice reported state "running" with a non-empty endpoint.
	allRunning bool
	// anyRunning reports whether at least one host in the slice reported state "running".
	anyRunning bool
	// exited holds the first non-running terminal ProcessStatus observed across the slice, if any.
	exited *pb.ProcessStatus
}

// inspectSliceProcess queries GetProcess(processID) across every host in hosts.
// It returns non-NotFound RPC errors directly without disturbing peer processes.
func (s *Server) inspectSliceProcess(ctx context.Context, hosts []string, processID string, callOpts ...grpc.CallOption) (sliceProcessState, error) {
	st := sliceProcessState{
		endpoints:  make([]string, len(hosts)),
		allRunning: len(hosts) > 0,
	}
	for i, host := range hosts {
		conn, err := s.agentConn(host)
		if err != nil {
			return sliceProcessState{}, err
		}
		resp, err := pb.NewAgentClient(conn).GetProcess(ctx, &pb.GetProcessRequest{Id: processID}, callOpts...)
		if err != nil {
			if status.Code(err) == codes.NotFound {
				st.allRunning = false
				continue
			}
			return sliceProcessState{}, err
		}
		pst := resp.GetStatus()
		if pst == nil {
			st.allRunning = false
			continue
		}
		if pst.State != "" && pst.State != "running" {
			st.allRunning = false
			if st.exited == nil {
				st.exited = pst
			}
			continue
		}
		if pst.State != "running" {
			st.allRunning = false
			continue
		}
		if pst.Endpoint == "" {
			return sliceProcessState{}, fmt.Errorf("agent reported running process %q with empty endpoint", processID)
		}
		st.endpoints[i] = pst.Endpoint
		st.anyRunning = true
	}
	return st, nil
}

// stopSliceProcess sends StopProcess(processID) to every host in hosts,
// ignoring NotFound on multi-host slices and returning any remaining errors.
func (s *Server) stopSliceProcess(ctx context.Context, hosts []string, processID string) []error {
	var stopErrs []error
	for i, host := range hosts {
		conn, err := s.agentConn(host)
		if err != nil {
			stopErrs = append(stopErrs, err)
			continue
		}
		_, stopErr := pb.NewAgentClient(conn).StopProcess(ctx, &pb.StopProcessRequest{Id: processID})
		if stopErr == nil {
			continue
		}
		if len(hosts) == 1 {
			stopErrs = append(stopErrs, fmt.Errorf("stopping runtime on agent: %w", stopErr))
			continue
		}
		if status.Code(stopErr) != codes.NotFound {
			stopErrs = append(stopErrs, fmt.Errorf("stopping %s on worker %d agent: %w", processID, i, stopErr))
		}
	}
	return stopErrs
}

// startProcessSlice invokes start across all hosts concurrently so multi-host
// TPU workers enter lockstep SPMD initialization together. On partial failure,
// when ctx is still active, it performs best-effort StopProcess(processID)
// across the slice and invokes onAbort (if non-nil) for any host that already
// returned an endpoint.
func (s *Server) startProcessSlice(ctx context.Context, hosts []string, processID string, start func(context.Context, string) (string, error), onAbort func(context.Context, string, string)) ([]string, error) {
	if len(hosts) == 0 {
		return nil, status.Error(codes.InvalidArgument, "no executor hosts provided")
	}
	if len(hosts) == 1 {
		ep, err := start(ctx, hosts[0])
		if err != nil {
			return nil, err
		}
		return []string{ep}, nil
	}
	sliceCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	endpoints := make([]string, len(hosts))
	errs := make([]error, len(hosts))
	var wg sync.WaitGroup
	for i, host := range hosts {
		wg.Add(1)
		go func(idx int, h string) {
			defer wg.Done()
			ep, err := start(sliceCtx, h)
			if err != nil {
				errs[idx] = fmt.Errorf("worker %d (%s): %w", idx, h, err)
				cancel()
				return
			}
			endpoints[idx] = ep
		}(i, host)
	}
	wg.Wait()
	err := stderrors.Join(errs...)
	if err == nil {
		return endpoints, nil
	}
	if ctx.Err() == nil {
		s.stopProcessSliceBestEffort(ctx, hosts, endpoints, processID, onAbort)
	}
	return nil, err
}

func (s *Server) stopProcessSliceBestEffort(ctx context.Context, hosts, endpoints []string, processID string, onAbort func(context.Context, string, string)) {
	log := klog.FromContext(ctx)
	stopCtx, cancel := context.WithTimeout(ctx, workerDiagnosticTimeout)
	defer cancel()
	var wg sync.WaitGroup
	for i, host := range hosts {
		wg.Add(1)
		go func(idx int, h string) {
			defer wg.Done()
			if onAbort != nil && endpoints[idx] != "" {
				onAbort(stopCtx, h, endpoints[idx])
			}
			conn, err := s.agentConn(h)
			if err != nil {
				log.Error(err, "connecting to agent to stop orphaned process after slice failure", "host", h, "process", processID)
				return
			}
			if _, err := pb.NewAgentClient(conn).StopProcess(stopCtx, &pb.StopProcessRequest{Id: processID}); err != nil && status.Code(err) != codes.NotFound {
				log.Error(err, "stopping orphaned process after slice failure", "host", h, "process", processID)
			}
		}(i, host)
	}
	wg.Wait()
}

// startRuntimeSlice starts the executor runtime across all worker hosts
// concurrently and returns their endpoints ordered 0..N-1.
func (s *Server) startRuntimeSlice(ctx context.Context, hosts []string) ([]string, error) {
	return s.startProcessSlice(ctx, hosts, executorProcessName, s.startRuntime, s.dropWorkerEndpoint)
}
