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
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"
	"k8s.io/client-go/util/homedir"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/mtls"
	"github.com/gke-labs/generation-ai/vxpu/pkg/router"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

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

func run(ctx context.Context) error {
	portFlag := flag.Int("port", 50051, "The server port")
	adminPortFlag := flag.Int("admin-port", 0, "The admin port for Executor service (0 to disable)")
	mgmtPortFlag := flag.Int("mgmt-port", 8081, "HTTP port for the read-only management UI (0 to disable)")
	imageFlag := flag.String("image", "", "The executor image to run")
	nsFlag := flag.String("namespace", "", "The Kubernetes namespace to use")
	acceleratorFlag := flag.String("accelerator", "", "GKE accelerator label for the executor pod (e.g., nvidia-l4)")
	modelstoreFlag := flag.String("modelstore", "",
		"modelstore URL to keep weights in (default: VXPU_MODELSTORE_URL, else http://modelstore.modelstore if it resolves, else the router caches weights itself)")
	externalModelstoreFlag := flag.String("modelstore-external-url", "",
		"modelstore's address for external executors, which cannot resolve its in-cluster Service (default: VXPU_MODELSTORE_EXTERNAL_URL; unset, they get --modelstore's URL)")
	telemetryEvery := flag.Int("telemetry-every", 1,
		"for models served by name, record execution telemetry on every Nth request (0: none); every request's statistics are recorded")
	externalFlag := flag.String("external-executor", "",
		"comma-separated host:port of executors outside Kubernetes (GPU VMs, Macs) that models registered by name are placed on (default: VXPU_EXTERNAL_EXECUTORS)")
	agentFlag := flag.String("agent", "",
		"host:port of a local vxpu-agent to run without Kubernetes (default: VXPU_AGENT)")
	tlsDirFlag := flag.String("tls-dir", "",
		"directory containing ca.crt, tls.crt, and tls.key for coordinator mTLS when dialing agents and executors; empty dials plaintext")
	hardwareLifetimeYearsFlag := flag.Float64("hardware-lifetime-years", 0,
		"default amortization lifetime in years for owned or leased hardware (default: VXPU_HARDWARE_LIFETIME_YEARS, else 3)")
	electricityUSDPerKWhFlag := flag.Float64("electricity-usd-per-kwh", 0,
		"default electricity price in USD per kWh for owned or leased hardware (default: VXPU_ELECTRICITY_USD_PER_KWH, else 0.20)")
	flag.Parse()

	var lifetimeSet, electricitySet bool
	flag.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "hardware-lifetime-years":
			lifetimeSet = true
		case "electricity-usd-per-kwh":
			electricitySet = true
		}
	})
	pricingOpts, err := machines.ResolvePricingOptions(os.Getenv, lifetimeSet, *hardwareLifetimeYearsFlag, electricitySet, *electricityUSDPerKWhFlag)
	if err != nil {
		return err
	}

	log := klog.FromContext(ctx)

	localAgent := strings.TrimSpace(*agentFlag)
	if localAgent == "" {
		localAgent = strings.TrimSpace(os.Getenv("VXPU_AGENT"))
	}

	imageName := *imageFlag
	if imageName == "" {
		imageName = os.Getenv("VXPU_EXECUTOR_IMAGE")
	}
	if imageName == "" && localAgent == "" {
		return errors.New("no executor image configured; set --image or VXPU_EXECUTOR_IMAGE")
	}

	accelerator := *acceleratorFlag
	if accelerator == "" {
		accelerator = os.Getenv("VXPU_ACCELERATOR")
	}
	modelstoreURL := *modelstoreFlag
	if modelstoreURL == "" {
		modelstoreURL = os.Getenv("VXPU_MODELSTORE_URL")
	}

	var clientset kubernetes.Interface
	namespace := *nsFlag
	if localAgent == "" {
		config, err := loadKubernetesConfig()
		if err != nil {
			return fmt.Errorf("failed to load kubeconfig: %w", err)
		}
		clientset, err = kubernetes.NewForConfig(config)
		if err != nil {
			return fmt.Errorf("failed to create kubernetes clientset: %w", err)
		}
		namespace = resolveNamespace(namespace)
	}

	var agentCreds credentials.TransportCredentials
	if *tlsDirFlag != "" {
		var err error
		agentCreds, err = mtls.LoadCoordinatorClientCredentials(ctx, *tlsDirFlag)
		if err != nil {
			return fmt.Errorf("loading coordinator mTLS credentials: %w", err)
		}
	}

	lis, err := net.Listen("tcp", fmt.Sprintf(":%d", *portFlag))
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

	srv := router.NewServer(clientset, namespace, imageName, accelerator)
	srv.UsePricingOptions(pricingOpts)
	if localAgent != "" {
		srv.UseLocalAgent(localAgent)
	}
	srv.UseAgentCredentials(agentCreds)
	srv.UseWeightStore(weightstore.Discover(ctx, modelstoreURL))
	external := *externalFlag
	if external == "" {
		external = os.Getenv("VXPU_EXTERNAL_EXECUTORS")
	}
	var externalAddrs []string
	for _, addr := range strings.Split(external, ",") {
		if addr = strings.TrimSpace(addr); addr != "" {
			externalAddrs = append(externalAddrs, addr)
		}
	}
	srv.UseExternalExecutors(ctx, externalAddrs)
	externalMS := *externalModelstoreFlag
	if externalMS == "" {
		externalMS = os.Getenv("VXPU_MODELSTORE_EXTERNAL_URL")
	}
	srv.UseExternalModelstoreURL(externalMS)
	if imageName != "" && !router.PinnedByDigest(imageName) {
		log.Info("The executor image is not pinned by digest: compiled artifacts are keyed by its tag, so a rebuilt "+
			"tag reuses artifacts the previous build compiled", "image", imageName)
	}
	srv.UseStats(*telemetryEvery)
	pb.RegisterEngineServer(s, srv)
	pb.RegisterTensorWorkerServer(s, srv)

	if *adminPortFlag != 0 {
		adminLis, err := net.Listen("tcp", fmt.Sprintf(":%d", *adminPortFlag))
		if err != nil {
			return fmt.Errorf("failed to listen on admin port %d: %w", *adminPortFlag, err)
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
			log.Info("Starting vxpu-router admin gRPC server", "port", *adminPortFlag)
			if err := adminServer.Serve(adminLis); err != nil {
				log.Error(err, "admin server failed")
			}
		}()
	}

	var mgmtServer *http.Server
	if *mgmtPortFlag != 0 {
		mgmtLis, err := net.Listen("tcp", fmt.Sprintf(":%d", *mgmtPortFlag))
		if err != nil {
			log.Error(err, "failed to listen on management port", "port", *mgmtPortFlag)
			os.Exit(1)
		}
		mgmtServer = &http.Server{
			Handler:           srv.ManagementHandler(),
			ReadHeaderTimeout: 10 * time.Second,
		}
		go func() {
			log.Info("Starting vxpu-router management HTTP server", "port", *mgmtPortFlag)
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

	log.Info("Starting vxpu-router gRPC server", "port", *portFlag, "namespace", namespace, "image", imageName,
		"accelerator", accelerator, "localAgent", localAgent, "externalExecutors", externalAddrs, "agentMTLS", agentCreds != nil)
	if err := s.Serve(lis); err != nil {
		return fmt.Errorf("failed to serve: %w", err)
	}
	return nil
}
