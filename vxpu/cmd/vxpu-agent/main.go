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

// vxpu-agent is the per-machine agent (#384). It runs as root on each
// machine the coordinator uses, and serves the Agent gRPC service
// (pkg/agent). It mounts weights disks (#407), supervises processes
// (#657), and reports what its machine is (#663).
//
//	vxpu-agent --port 50052
package main

import (
	"context"
	"flag"
	"fmt"
	"net"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"k8s.io/klog/v2"

	"github.com/gke-labs/generation-ai/vxpu/pkg/agent"
	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/mtls"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

// softwareVersion is stamped at build time via -ldflags "-X main.softwareVersion=...".
var softwareVersion string

type agentOptions struct {
	// port is the TCP port where the Agent gRPC server listens.
	port int
	// host is the hostname or IP address published in serving process endpoints.
	host string
	// mountRoot is the directory where weights disks are mounted.
	mountRoot string
	// workRoot is the root directory for process work directories and staged blobs.
	workRoot string
	// maxBlobCacheBytes is the maximum total size in bytes of staged blobs retained in BlobDir, or 0 for no explicit byte cap.
	maxBlobCacheBytes int64
	// storeURL is the URL of the content-addressed store (modelstore).
	storeURL string
	// tlsDir is the directory containing ca.crt, tls.crt, and tls.key for mTLS, or empty for plaintext.
	tlsDir string
	// compileRequest is a modelstore reference (repository:tag) of a CompileRequest to execute once and exit.
	compileRequest string
	// copyOverlay copies the agent overlay (/bin and /python) into this directory and exits.
	copyOverlay string
}

func main() {
	ctx := context.Background()
	log := klog.FromContext(ctx)
	var opts agentOptions
	flag.IntVar(&opts.port, "port", 50052, "port to serve the Agent service on")
	flag.StringVar(&opts.host, "host", "", "hostname or IP address published in process endpoints")
	flag.StringVar(&opts.mountRoot, "mount-root", "/mnt/vxpu-weights", "where weights disks are mounted, one directory per device name")
	flag.StringVar(&opts.workRoot, "work-root", "/mnt/ssd", "root directory for process work directories and plan files")
	flag.Int64Var(&opts.maxBlobCacheBytes, "max-blob-cache-bytes", 0, "maximum total bytes of staged blobs retained in <work-root>/blobs; 0 disables the explicit byte cap")
	flag.StringVar(&opts.storeURL, "store", "", "URL of the content-addressed store (modelstore)")
	flag.StringVar(&opts.tlsDir, "tls-dir", "", "directory containing ca.crt, tls.crt, and tls.key for agent mTLS; empty serves plaintext")
	flag.StringVar(&opts.compileRequest, "compile-request", "", "modelstore reference (repository:tag) of a CompileRequest to build once and exit")
	flag.StringVar(&opts.copyOverlay, "copy-overlay", "", "copy the agent overlay (/bin and /python) into this directory and exit")
	klog.InitFlags(nil)
	flag.Parse()
	if err := run(ctx, opts); err != nil {
		log.Error(err, "vxpu-agent failed")
		klog.Flush()
		os.Exit(1)
	}
	klog.Flush()
}

func run(ctx context.Context, opts agentOptions) error {
	if opts.copyOverlay != "" {
		return copyOverlay("/", opts.copyOverlay)
	}

	ctx, cancel := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer cancel()

	if opts.compileRequest != "" {
		return runCompile(ctx, opts)
	}

	log := klog.FromContext(ctx)
	var serverOpts []grpc.ServerOption
	if opts.tlsDir != "" {
		creds, err := mtls.LoadAgentServerCredentials(ctx, opts.tlsDir)
		if err != nil {
			return fmt.Errorf("loading agent mTLS credentials: %w", err)
		}
		serverOpts = append(serverOpts, grpc.Creds(creds))
	}

	lis, err := net.Listen("tcp", fmt.Sprintf(":%d", opts.port))
	if err != nil {
		return err
	}
	s := grpc.NewServer(serverOpts...)
	var store *weightstore.Client
	if opts.storeURL != "" {
		store = weightstore.New(opts.storeURL)
	}
	version := strings.TrimSpace(softwareVersion)
	if version == "" {
		log.Info("vxpu-agent has no software version stamped; plans with packaged segments will be refused")
	}
	srv, err := agent.NewServer(opts.mountRoot, opts.workRoot, store)
	if err != nil {
		return err
	}
	srv.Host = opts.host
	srv.SoftwareVersion = version
	srv.TLSDir = opts.tlsDir
	srv.MaxBlobCacheBytes = opts.maxBlobCacheBytes
	if err := srv.Start(); err != nil {
		return err
	}
	defer srv.Stop()
	pb.RegisterAgentServer(s, srv)

	go func() {
		<-ctx.Done()
		srv.Stop()
		s.GracefulStop()
	}()

	srv.StartReaper()

	log.Info("vxpu-agent serving", "address", lis.Addr().String(), "mountRoot", opts.mountRoot, "workRoot", srv.WorkRoot, "maxBlobCacheBytes", srv.MaxBlobCacheBytes, "softwareVersion", version, "mtls", opts.tlsDir != "")
	return s.Serve(lis)
}

func runCompile(ctx context.Context, opts agentOptions) error {
	if opts.storeURL == "" {
		return fmt.Errorf("--store is required with --compile-request")
	}
	store := weightstore.New(opts.storeURL)
	srv, err := agent.NewServer(opts.mountRoot, opts.workRoot, store)
	if err != nil {
		return err
	}
	srv.Host = "127.0.0.1"
	srv.SoftwareVersion = strings.TrimSpace(softwareVersion)
	srv.MaxBlobCacheBytes = opts.maxBlobCacheBytes
	if err := srv.Start(); err != nil {
		return err
	}
	defer srv.Stop()
	srv.StartReaper()
	return runCompileRequest(ctx, srv, store, opts.compileRequest)
}

func runCompileRequest(ctx context.Context, srv *agent.Server, store *weightstore.Client, ref string) error {
	log := klog.FromContext(ctx)
	req, err := store.GetCompileRequest(ctx, ref)
	if err != nil {
		return fmt.Errorf("reading compile request %s: %w", ref, err)
	}
	if req.GetModel() == "" || req.GetArtifact() == "" || len(req.GetPackages()) == 0 {
		return fmt.Errorf("compile request %s requires model, artifact, and packages", ref)
	}

	var missing []*planpb.Package
	for _, pkg := range req.GetPackages() {
		present, checkErr := store.HasPackage(ctx, req.GetModel(), pkg.GetKey())
		if checkErr != nil {
			return fmt.Errorf("checking package %s for %s in modelstore: %w", pkg.GetKey(), req.GetModel(), checkErr)
		}
		if !present {
			missing = append(missing, pkg)
		}
	}
	if len(missing) == 0 {
		log.Info("All requested packages already exist in modelstore", "model", req.GetModel(), "artifact", req.GetArtifact())
		return nil
	}
	req.Packages = missing

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return fmt.Errorf("listening on loopback for local agent: %w", err)
	}
	s := grpc.NewServer()
	pb.RegisterAgentServer(s, srv)
	go func() {
		if serveErr := s.Serve(lis); serveErr != nil {
			log.Error(serveErr, "local agent gRPC server exited")
		}
	}()
	defer s.Stop()

	conn, err := grpc.NewClient(lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return fmt.Errorf("dialing local agent: %w", err)
	}
	defer func() {
		if closeErr := conn.Close(); closeErr != nil {
			log.Error(closeErr, "closing local agent connection")
		}
	}()

	compiler := kernelplan.NewCompilerClient(pb.NewAgentClient(conn), store)
	rep, err := compiler.Compile(ctx, req.GetModel(), req)
	if err != nil {
		return fmt.Errorf("compiling packages for %s: %w", req.GetModel(), err)
	}
	if len(rep.GetFailed()) > 0 {
		var parts []string
		for _, f := range rep.GetFailed() {
			parts = append(parts, fmt.Sprintf("%s (%s): %s", f.GetPackage().GetName(), f.GetPackage().GetKey(), f.GetReason()))
		}
		return fmt.Errorf("package compilation failed for %s: %s", req.GetModel(), strings.Join(parts, "; "))
	}
	log.Info("Compiled packages", "model", req.GetModel(), "artifact", req.GetArtifact(), "present", len(rep.GetPresent()))
	return nil
}
