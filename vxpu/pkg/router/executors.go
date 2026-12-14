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
	"fmt"
	"net"
	"strconv"
	"strings"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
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

// dialExecutor connects to the executor at addr using creds (or plaintext when
// creds is nil), with room for an artifact's graphs in one message. It
// configures retries for methods that are safe to repeat if an executor
// restarts.
func dialExecutor(addr string, creds credentials.TransportCredentials) (*grpc.ClientConn, error) {
	if creds == nil {
		creds = insecure.NewCredentials()
	}
	maxMsgSize := 128 * 1024 * 1024
	return grpc.NewClient(
		addr,
		grpc.WithTransportCredentials(creds),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(maxMsgSize),
			grpc.MaxCallSendMsgSize(maxMsgSize),
		),
		grpc.WithDefaultServiceConfig(executorServiceConfig),
	)
}
