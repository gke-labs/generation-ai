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

// Package testenv provides shared local test-environment helpers for vxpu Go
// tests, including repository root discovery, Python lookup, fixture artifact
// generation, CUDA detection, and an in-process vxpu-agent gRPC server.
package testenv

import (
	"bytes"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"k8s.io/klog/v2"

	"github.com/gke-labs/generation-ai/vxpu/pkg/agent"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

func pathExists(path string) bool {
	if _, err := os.Stat(path); err != nil {
		return false
	}
	return true
}

// FindGitRoot walks upward from the working directory until it finds a .git
// entry and returns that directory. It returns an empty string if no git root
// exists above the current directory.
func FindGitRoot() string {
	dir, err := os.Getwd()
	if err != nil {
		return ""
	}
	for {
		if pathExists(filepath.Join(dir, ".git")) {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}

// FindPythonBin locates the Python executable for vxpu tests. It checks
// VXPU_PYTHON, VIRTUAL_ENV, the repository .venv under root, and PATH in that
// order before falling back to "python3".
func FindPythonBin(root string) string {
	if py := os.Getenv("VXPU_PYTHON"); py != "" {
		return py
	}
	if venv := os.Getenv("VIRTUAL_ENV"); venv != "" {
		py := filepath.Join(venv, "bin/python")
		if pathExists(py) {
			return py
		}
	}
	if root != "" {
		venvPy := filepath.Join(root, ".venv/bin/python")
		if pathExists(venvPy) {
			return venvPy
		}
	}
	py, err := exec.LookPath("python3")
	if err != nil {
		return "python3"
	}
	return py
}

// PythonProcessEnv returns the PYTHONPATH and optional .venv PATH overrides
// needed for a vxpu Python subprocess under root.
func PythonProcessEnv(root string) []string {
	if root == "" {
		return nil
	}
	env := []string{"PYTHONPATH=" + filepath.Join(root, "vxpu/python")}
	venvBin := filepath.Join(root, ".venv/bin")
	if pathExists(venvBin) {
		env = append(env, "PATH="+venvBin+":"+os.Getenv("PATH"))
	}
	return env
}

// PythonEnv returns os.Environ combined with PythonProcessEnv(root).
func PythonEnv(root string) []string {
	return append(os.Environ(), PythonProcessEnv(root)...)
}

var (
	tinyDeepSeekArtifactOnce sync.Once
	tinyDeepSeekArtifactDir  string
	tinyDeepSeekArtifactErr  string
)

// TinyDeepSeekArtifactDir returns a directory containing the tiny DeepSeek
// test artifact. It checks TINY_DEEPSEEK_ARTIFACT first and otherwise invokes
// the Python fixture generator once per test process, skipping the test if the
// artifact cannot be produced.
func TinyDeepSeekArtifactDir(t *testing.T) string {
	t.Helper()
	if dir := os.Getenv("TINY_DEEPSEEK_ARTIFACT"); dir != "" {
		if pathExists(filepath.Join(dir, "decode.pt2")) {
			return dir
		}
	}
	tinyDeepSeekArtifactOnce.Do(func() {
		root := FindGitRoot()
		pyBin := FindPythonBin(root)
		cmd := exec.Command(pyBin, "-c", "import sys; from vxpu.fixtures import tiny_deepseek_v41; sys.stdout.write(tiny_deepseek_v41.get_artifact_dir(max_cache_len=64))")
		cmd.Env = PythonEnv(root)
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			tinyDeepSeekArtifactErr = fmt.Sprintf("tiny DeepSeek artifact unavailable: %v (stderr: %s)", err, stderr.String())
			return
		}
		dir := strings.TrimSpace(stdout.String())
		if _, err := os.Stat(filepath.Join(dir, "decode.pt2")); err != nil {
			tinyDeepSeekArtifactErr = fmt.Sprintf("decode.pt2 not found in generated artifact dir %s: %v", dir, err)
			return
		}
		tinyDeepSeekArtifactDir = dir
	})
	if tinyDeepSeekArtifactErr != "" {
		t.Skip(tinyDeepSeekArtifactErr)
	}
	return tinyDeepSeekArtifactDir
}

// TinyLlamaArtifactDir returns a directory containing the tiny Llama test
// artifact. It reuses TINY_LLAMA_ARTIFACT or an existing temp export when
// present, and otherwise exports one with Python, skipping the test on failure.
func TinyLlamaArtifactDir(t *testing.T) string {
	t.Helper()
	if dir := os.Getenv("TINY_LLAMA_ARTIFACT"); dir != "" {
		if pathExists(filepath.Join(dir, "decode.pt2")) {
			return dir
		}
	}
	if matches, err := filepath.Glob(filepath.Join(os.TempDir(), "tiny-llama-artifact-*", "decode.pt2")); err != nil {
		t.Logf("glob tiny-llama artifacts: %v", err)
	} else if len(matches) > 0 {
		return filepath.Dir(matches[len(matches)-1])
	}
	root := FindGitRoot()
	pyBin := FindPythonBin(root)
	stagingDir, err := os.MkdirTemp(os.TempDir(), "staging-tiny-llama-*")
	if err != nil {
		t.Skipf("cannot create staging temp dir: %v", err)
	}
	removeStaging := func() {
		if err := os.RemoveAll(stagingDir); err != nil && !errors.Is(err, os.ErrNotExist) {
			t.Logf("remove staging dir %s: %v", stagingDir, err)
		}
	}
	keepStaging := false
	defer func() {
		if !keepStaging {
			removeStaging()
		}
	}()

	cmd := exec.Command(pyBin, "-c", fmt.Sprintf("import sys; from vxpu.export import export_artifact; export_artifact('trl-internal-testing/tiny-random-LlamaForCausalLM', %q, max_cache_len=64)", stagingDir))
	cmd.Env = PythonEnv(root)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Skipf("tiny Llama artifact unavailable: %v (stderr: %s)", err, stderr.String())
	}
	if _, err := os.Stat(filepath.Join(stagingDir, "decode.pt2")); err != nil {
		t.Skipf("decode.pt2 not found in generated artifact dir %s: %v", stagingDir, err)
	}

	returnStaging := func() string {
		keepStaging = true
		t.Cleanup(removeStaging)
		return stagingDir
	}
	finalDir, err := os.MkdirTemp(os.TempDir(), "tiny-llama-artifact-*")
	if err != nil {
		return returnStaging()
	}
	if err := os.Remove(finalDir); err != nil {
		t.Logf("remove placeholder dir %s: %v", finalDir, err)
		return returnStaging()
	}
	if err := os.Rename(stagingDir, finalDir); err != nil {
		return returnStaging()
	}
	return finalDir
}

// IsCUDASupported reports whether pyBin can import torch and see an available
// CUDA device.
func IsCUDASupported(pyBin string) bool {
	cmd := exec.Command(pyBin, "-c", "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)")
	return cmd.Run() == nil
}

// RealAgent holds a running in-process vxpu-agent gRPC server and client for
// tests.
type RealAgent struct {
	// Addr is the TCP address on which the agent gRPC server listens.
	Addr string
	// Client is a gRPC client connected to Addr.
	Client pb.AgentClient
	// Server is the underlying agent server instance.
	Server *agent.Server
}

// StartRealAgentServer starts an in-process agent gRPC server backed by a fresh
// temporary work directory and registers its shutdown with t.Cleanup. When
// customProcs is nil, it configures the default compiler process using pyBin
// and the repository Python environment under root.
func StartRealAgentServer(t *testing.T, root, pyBin string, store *weightstore.Client, customProcs map[string]agent.ProcessConfig, softwareVersion string) *RealAgent {
	t.Helper()
	workDir := t.TempDir()
	procs := customProcs
	if procs == nil {
		procs = agent.DefaultProcesses()
		cfg := procs["compiler"]
		cfg.Binary = pyBin
		cfg.Env = append(cfg.Env, PythonProcessEnv(root)...)
		procs["compiler"] = cfg
	}

	srv, err := agent.NewServer("", workDir, store)
	if err != nil {
		t.Fatalf("agent.NewServer: %v", err)
	}
	srv.Host = "127.0.0.1"
	srv.SoftwareVersion = softwareVersion
	srv.Processes = procs

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen failed: %v", err)
	}
	ctx := t.Context()
	grpcSrv := grpc.NewServer()
	pb.RegisterAgentServer(grpcSrv, srv)
	go func() {
		if err := grpcSrv.Serve(lis); err != nil && !errors.Is(err, grpc.ErrServerStopped) {
			klog.FromContext(ctx).V(2).Info("agent gRPC server stopped", "err", err)
		}
	}()

	conn, err := grpc.NewClient(lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		srv.Stop()
		grpcSrv.Stop()
		if closeErr := lis.Close(); closeErr != nil && !errors.Is(closeErr, net.ErrClosed) {
			t.Logf("close agent listener: %v", closeErr)
		}
		t.Fatalf("dial agent failed: %v", err)
	}

	t.Cleanup(func() {
		if err := conn.Close(); err != nil {
			t.Logf("close agent client connection: %v", err)
		}
		srv.Stop()
		grpcSrv.Stop()
		if err := lis.Close(); err != nil && !errors.Is(err, net.ErrClosed) {
			t.Logf("close agent listener: %v", err)
		}
	})

	return &RealAgent{
		Addr:   lis.Addr().String(),
		Client: pb.NewAgentClient(conn),
		Server: srv,
	}
}
