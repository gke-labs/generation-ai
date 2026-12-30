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

package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/keepalive"
	"k8s.io/client-go/dynamic"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"
	"k8s.io/client-go/util/homedir"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/mtls"
	"github.com/gke-labs/generation-ai/vxpu/pkg/options"
	"github.com/gke-labs/generation-ai/vxpu/pkg/router"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

type routerOptions struct {
	// Port is the gRPC server port.
	Port int `desc:"The server port"`
	// AdminPort is the admin gRPC port for the Executor service (0 to disable).
	AdminPort int `desc:"The admin port for Executor service (0 to disable)"`
	// MgmtPort is the HTTP port for the read-only management UI (0 to disable).
	MgmtPort int `desc:"HTTP port for the read-only management UI (0 to disable)"`
	// Image is the executor container image to run.
	Image string `desc:"The executor image to run"`
	// RuntimeImage is the stable ML runtime image (vxpu-runtime) to run and key compiled artifacts by.
	RuntimeImage string `desc:"The stable runtime image (vxpu-runtime) to run and key compiled artifacts by; defaults to --image"`
	// FallbackRuntimeImage is an optional previous vxpu-runtime image whose compiled artifacts keep serving while target runtime artifacts compile in the background.
	FallbackRuntimeImage string `desc:"Optional previous vxpu-runtime image whose compiled artifacts keep serving while target runtime artifacts compile in the background"`
	// AgentImage is the optional lightweight vxpu-agent overlay image mounted into executor and compile pods.
	AgentImage string `desc:"Optional lightweight vxpu-agent overlay image mounted into executor and compile pods alongside the runtime image"`
	// AgentMountMode selects how AgentImage is mounted into pods ("image" for OCI image volume mount, "init" for initContainer copy).
	AgentMountMode string `desc:"How to attach --agent-image to pods: image (OCI image volume mount, default) or init (initContainer copy into emptyDir)"`
	// Namespace is the Kubernetes namespace to use.
	Namespace string `desc:"The Kubernetes namespace to use"`
	// Accelerator is the GKE accelerator label for the executor pod.
	Accelerator string `desc:"GKE accelerator label for the executor pod (e.g., nvidia-l4, tpu-v5-lite-podslice, tpu-v6e-slice:2x2)"`
	// Modelstore is the modelstore URL used to keep weights.
	Modelstore string `desc:"modelstore URL to keep weights in (default: VXPU_MODELSTORE_URL, else http://modelstore.modelstore if it resolves, else the router caches weights itself)"`
	// ModelstoreExternalURL is the modelstore address for external executors.
	ModelstoreExternalURL string `desc:"modelstore's address for external executors, which cannot resolve its in-cluster Service (default: VXPU_MODELSTORE_EXTERNAL_URL; unset, they get --modelstore's URL)"`
	// TelemetryEvery controls how often execution telemetry is recorded for models served by name.
	TelemetryEvery int `desc:"for models served by name, record execution telemetry on every Nth request (0: none); every request's statistics are recorded"`
	// ExternalExecutor lists host:port addresses of executors outside Kubernetes.
	ExternalExecutor []string `desc:"comma-separated host:port of executors outside Kubernetes (GPU VMs, Macs) that models registered by name are placed on (default: VXPU_EXTERNAL_EXECUTORS)"`
	// Agent is the host:port of a local vxpu-agent used to run without Kubernetes.
	Agent string `desc:"host:port of a local vxpu-agent to run without Kubernetes (default: VXPU_AGENT)"`
	// WorkerMaxSessionsPerPod caps active TensorWorker sessions per worker pod before spilling to another pool.
	WorkerMaxSessionsPerPod int `desc:"maximum concurrent TensorWorker sessions per worker pod before scaling out; 0 disables the per-pod limit (default: VXPU_WORKER_MAX_SESSIONS_PER_POD, else 0)"`
	// WorkerMaxPods caps the total number of Kubernetes TensorWorker pools the router may create.
	WorkerMaxPods int `desc:"maximum Kubernetes TensorWorker pools the router may create; 0 defaults to 1 without per-pod limits and uncapped when scaling out (default: VXPU_WORKER_MAX_PODS, else 0)"`
	// WorkerMemoryOvercommitRatio caps total virtual tensor bytes per worker pod as a multiple of pod reference memory capacity.
	WorkerMemoryOvercommitRatio float64 `desc:"maximum ratio of TensorWorker virtual tensor bytes across tiers to pod reference memory before scaling out; 0 disables memory spill-over (default: VXPU_WORKER_MEMORY_OVERCOMMIT_RATIO, else 0)"`
	// TLSDir is the directory containing coordinator mTLS credentials.
	TLSDir string `desc:"directory containing ca.crt, tls.crt, and tls.key for coordinator mTLS when dialing agents and executors; empty dials plaintext"`
	// FunctionTraceDir is the optional directory where opt-in DefineFunction opstreams and session stats are written as protojson.
	FunctionTraceDir string `desc:"optional directory where DefineFunction opstreams and observed session stats are captured as protojson; empty disables capture (default: VXPU_FUNCTION_TRACE_DIR)"`
	// PagedKVPageSize is the optional KV cache page size in tokens that enables opt-in paged KV rewriting on DefineFunction graphs.
	PagedKVPageSize int64 `desc:"optional KV cache page size in tokens to enable opt-in paged KV rewriting; 0 disables paged KV (default: VXPU_PAGED_KV_PAGE_SIZE)"`
	// RecipeFile is the optional JSON file containing verified optimization recipes replayed during DefineFunction.
	RecipeFile string `desc:"optional JSON file containing verified optimization recipes to replay during DefineFunction; empty disables recipe replay (default: VXPU_RECIPE_FILE)"`

	machines.HardwarePricingOptions
}

// InitDefaults sets the default router ports and telemetry cadence.
func (o *routerOptions) InitDefaults() {
	o.Port = 50051
	o.MgmtPort = 8081
	o.TelemetryEvery = 1
}

// routerEnvAliases maps option-derived VXPU_* names to the existing environment
// variable names where the CLI flag name differs from the environment variable name.
var routerEnvAliases = map[string]string{
	options.DefaultEnvPrefix + "IMAGE":             "VXPU_EXECUTOR_IMAGE",
	options.DefaultEnvPrefix + "MODELSTORE":        "VXPU_MODELSTORE_URL",
	options.DefaultEnvPrefix + "EXTERNAL_EXECUTOR": "VXPU_EXTERNAL_EXECUTORS",
}

func routerLookupEnv(lookup func(string) (string, bool)) func(string) (string, bool) {
	if lookup == nil {
		lookup = os.LookupEnv
	}
	return func(key string) (string, bool) {
		if value, found := lookup(key); found && strings.TrimSpace(value) != "" {
			return value, true
		}
		if alias, ok := routerEnvAliases[key]; ok {
			if value, found := lookup(alias); found && strings.TrimSpace(value) != "" {
				return value, true
			}
		}
		return "", false
	}
}

// effectiveRuntimeImage returns the runtime image configured explicitly via
// --runtime-image, falling back to --image for single-image deployments.
func (o routerOptions) effectiveRuntimeImage() string {
	if o.RuntimeImage != "" {
		return o.RuntimeImage
	}
	return o.Image
}

func (o routerOptions) workerMultiplexPolicy() router.WorkerMultiplexPolicy {
	return router.WorkerMultiplexPolicy{
		MaxSessionsPerPod:     o.WorkerMaxSessionsPerPod,
		MaxPods:               o.WorkerMaxPods,
		MemoryOvercommitRatio: o.WorkerMemoryOvercommitRatio,
	}
}

func parseRouterOptions(flagSet *flag.FlagSet, args []string, lookupEnv func(string) (string, bool)) (routerOptions, machines.PricingOptions, error) {
	var opts routerOptions
	if err := options.Parse(flagSet, args, &opts, options.WithLookupEnv(routerLookupEnv(lookupEnv))); err != nil {
		return routerOptions{}, machines.PricingOptions{}, err
	}
	pricingOpts, err := opts.PricingOptions()
	if err != nil {
		return routerOptions{}, machines.PricingOptions{}, err
	}
	if err := opts.workerMultiplexPolicy().Validate(); err != nil {
		return routerOptions{}, machines.PricingOptions{}, err
	}
	opts.Image = strings.TrimSpace(opts.Image)
	opts.RuntimeImage = strings.TrimSpace(opts.RuntimeImage)
	opts.FallbackRuntimeImage = strings.TrimSpace(opts.FallbackRuntimeImage)
	opts.AgentImage = strings.TrimSpace(opts.AgentImage)
	opts.AgentMountMode = strings.TrimSpace(opts.AgentMountMode)
	opts.Agent = strings.TrimSpace(opts.Agent)
	opts.FunctionTraceDir = strings.TrimSpace(opts.FunctionTraceDir)
	opts.RecipeFile = strings.TrimSpace(opts.RecipeFile)
	mode, err := router.ParseAgentMountMode(opts.AgentMountMode)
	if err != nil {
		return routerOptions{}, machines.PricingOptions{}, err
	}
	opts.AgentMountMode = string(mode)
	if opts.effectiveRuntimeImage() == "" && opts.Agent == "" {
		return routerOptions{}, machines.PricingOptions{}, errors.New("no executor image configured; set --image or VXPU_EXECUTOR_IMAGE (or --runtime-image)")
	}
	return opts, pricingOpts, nil
}

func main() {
	klog.InitFlags(nil)
	defer klog.Flush()

	ctx := context.Background()
	if err := run(ctx); err != nil {
		klog.FromContext(ctx).Error(err, "vxpu-router failed")
		os.Exit(1)
	}
}

func loadKubernetesConfig() (*rest.Config, error) {
	if kubeconfig := os.Getenv("KUBECONFIG"); kubeconfig != "" {
		return clientcmd.BuildConfigFromFlags("", kubeconfig)
	}
	config, inClusterErr := rest.InClusterConfig()
	if inClusterErr != nil {
		home := homedir.HomeDir()
		if home == "" {
			return nil, fmt.Errorf("in-cluster config failed (%w) and no home directory found for local kubeconfig", inClusterErr)
		}
		return clientcmd.BuildConfigFromFlags("", filepath.Join(home, ".kube", "config"))
	}
	return config, nil
}

func resolveNamespace(flagNamespace string) string {
	if flagNamespace != "" {
		return flagNamespace
	}
	nsBytes, err := os.ReadFile("/var/run/secrets/kubernetes.io/serviceaccount/namespace")
	if err != nil {
		return "default"
	}
	return string(nsBytes)
}

func loadOptimizationRecipeStore(path string) (*router.OptimizationRecipeStore, error) {
	if path == "" {
		return nil, nil
	}
	store := router.NewOptimizationRecipeStore()
	if err := store.LoadJSON(path); err != nil {
		return nil, fmt.Errorf("loading optimization recipes from %q: %w", path, err)
	}
	return store, nil
}

func run(ctx context.Context) error {
	opts, pricingOpts, err := parseRouterOptions(flag.CommandLine, os.Args[1:], os.LookupEnv)
	if err != nil {
		return err
	}
	recipeStore, err := loadOptimizationRecipeStore(opts.RecipeFile)
	if err != nil {
		return err
	}

	log := klog.FromContext(ctx)

	var clientset kubernetes.Interface
	var dynamicClient dynamic.Interface
	namespace := opts.Namespace
	if opts.Agent == "" {
		config, err := loadKubernetesConfig()
		if err != nil {
			return fmt.Errorf("failed to load kubeconfig: %w", err)
		}
		clientset, err = kubernetes.NewForConfig(config)
		if err != nil {
			return fmt.Errorf("failed to create kubernetes clientset: %w", err)
		}
		dynamicClient, err = dynamic.NewForConfig(config)
		if err != nil {
			return fmt.Errorf("failed to create kubernetes dynamic client: %w", err)
		}
		namespace = resolveNamespace(namespace)
	}

	var agentCreds credentials.TransportCredentials
	if opts.TLSDir != "" {
		var err error
		agentCreds, err = mtls.LoadCoordinatorClientCredentials(ctx, opts.TLSDir)
		if err != nil {
			return fmt.Errorf("loading coordinator mTLS credentials: %w", err)
		}
	}

	lis, err := net.Listen("tcp", fmt.Sprintf(":%d", opts.Port))
	if err != nil {
		return fmt.Errorf("failed to listen: %w", err)
	}

	maxMsgSize := 1024 * 1024 * 1024
	s := grpc.NewServer(
		grpc.MaxRecvMsgSize(maxMsgSize),
		grpc.MaxSendMsgSize(maxMsgSize),
		// LoadModel can run for minutes (caching tens of GB) and
		// clients often sit behind kubectl port-forward; let them ping
		// to keep the tunnel alive instead of closing with GOAWAY
		// too_many_pings (the executor accepts the same cadence).
		grpc.KeepaliveEnforcementPolicy(keepalive.EnforcementPolicy{
			MinTime:             10 * time.Second,
			PermitWithoutStream: true,
		}),
	)

	runtimeImage := opts.effectiveRuntimeImage()
	srv := router.NewServer(clientset, namespace, runtimeImage, opts.Accelerator)
	if opts.FallbackRuntimeImage != "" {
		srv.UseFallbackRuntimeImage(opts.FallbackRuntimeImage)
	}
	if opts.AgentImage != "" {
		mode, err := router.ParseAgentMountMode(opts.AgentMountMode)
		if err != nil {
			return err
		}
		srv.UseAgentOverlay(opts.AgentImage, mode)
	}
	srv.UsePricingOptions(pricingOpts)
	if err := srv.UseWorkerMultiplexPolicy(opts.workerMultiplexPolicy()); err != nil {
		return err
	}
	if opts.Agent != "" {
		srv.UseLocalAgent(opts.Agent)
	}
	if opts.FunctionTraceDir != "" {
		srv.UseFunctionTraceDir(opts.FunctionTraceDir)
	}
	if opts.PagedKVPageSize > 0 {
		srv.UsePagedKVPageSize(opts.PagedKVPageSize)
	}
	if recipeStore != nil {
		srv.UseOptimizationRecipeStore(recipeStore)
	}
	srv.UseAgentCredentials(agentCreds)
	if dynamicClient != nil {
		srv.UseWorkerSessionClient(dynamicClient)
		if err := srv.ReloadWorkerSessions(ctx); err != nil {
			log.Error(err, "initial WorkerSession reload failed; background reconciliation will retry")
		}
	}
	srv.UseWeightStore(weightstore.Discover(ctx, opts.Modelstore))
	srv.UseExternalExecutors(ctx, opts.ExternalExecutor)
	srv.UseExternalModelstoreURL(opts.ModelstoreExternalURL)
	if runtimeImage != "" && !router.PinnedByDigest(runtimeImage) {
		log.Info("The runtime image is not pinned by digest: compiled artifacts are keyed by its tag, so a rebuilt "+
			"tag reuses artifacts the previous build compiled", "runtimeImage", runtimeImage)
	}
	srv.UseStats(opts.TelemetryEvery)
	pb.RegisterEngineServer(s, srv)
	pb.RegisterTensorWorkerServer(s, srv)

	if opts.AdminPort != 0 {
		adminLis, err := net.Listen("tcp", fmt.Sprintf(":%d", opts.AdminPort))
		if err != nil {
			return fmt.Errorf("failed to listen on admin port %d: %w", opts.AdminPort, err)
		}
		adminServer := grpc.NewServer(
			grpc.MaxRecvMsgSize(maxMsgSize),
			grpc.MaxSendMsgSize(maxMsgSize),
			grpc.KeepaliveEnforcementPolicy(keepalive.EnforcementPolicy{
				MinTime:             10 * time.Second,
				PermitWithoutStream: true,
			}),
		)
		pb.RegisterExecutorServer(adminServer, srv)
		go func() {
			log.Info("Starting vxpu-router admin gRPC server", "port", opts.AdminPort)
			if err := adminServer.Serve(adminLis); err != nil {
				log.Error(err, "admin server failed")
			}
		}()
	}

	var mgmtServer *http.Server
	if opts.MgmtPort != 0 {
		mgmtLis, err := net.Listen("tcp", fmt.Sprintf(":%d", opts.MgmtPort))
		if err != nil {
			return fmt.Errorf("failed to listen on management port %d: %w", opts.MgmtPort, err)
		}
		mgmtServer = &http.Server{
			Handler:           srv.ManagementHandler(),
			ReadHeaderTimeout: 10 * time.Second,
		}
		go func() {
			log.Info("Starting vxpu-router management HTTP server", "port", opts.MgmtPort)
			if err := mgmtServer.Serve(mgmtLis); err != nil && !errors.Is(err, http.ErrServerClosed) {
				log.Error(err, "management HTTP server failed")
			}
		}()
	}

	// On SIGTERM (a pod being deleted or redeployed) write the buffered
	// statistics before exiting, within the pod's grace period.
	stopping, stopSignals := signal.NotifyContext(ctx, syscall.SIGTERM, os.Interrupt)
	defer stopSignals()
	go func() {
		<-stopping.Done()
		flushCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		if mgmtServer != nil {
			if err := mgmtServer.Shutdown(flushCtx); err != nil {
				log.Error(err, "shutting down management HTTP server")
			}
		}
		if err := srv.FlushStats(flushCtx); err != nil {
			log.Error(err, "flushing statistics on shutdown")
		}
		if err := srv.Close(); err != nil {
			log.Error(err, "closing router executor connections on shutdown")
		}
		s.Stop()
	}()

	log.Info("Starting vxpu-router gRPC server", "port", opts.Port, "namespace", namespace,
		"runtimeImage", runtimeImage, "fallbackRuntimeImage", opts.FallbackRuntimeImage, "agentImage", opts.AgentImage, "agentMountMode", opts.AgentMountMode,
		"accelerator", opts.Accelerator, "localAgent", opts.Agent, "externalExecutors", opts.ExternalExecutor, "agentMTLS", agentCreds != nil,
		"functionTraceDir", opts.FunctionTraceDir, "recipeFile", opts.RecipeFile)
	if err := s.Serve(lis); err != nil {
		return fmt.Errorf("failed to serve: %w", err)
	}
	return nil
}
