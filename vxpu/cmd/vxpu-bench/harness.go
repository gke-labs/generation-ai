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
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"k8s.io/klog/v2"

	"github.com/gke-labs/generation-ai/vxpu/pkg/agent"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

const (
	uvVersion            = "0.13.8"
	uvSHA256             = "5acfd9177cfecf0bf87578f059728215ccc884388988f55f7a65041b57387d91"
	uvDownloadURL        = "https://github.com/astral-sh/uv/releases/download/" + uvVersion + "/uv-x86_64-unknown-linux-gnu.tar.gz"
	uvTarEntry           = "uv-x86_64-unknown-linux-gnu/uv"
	artifactMediaType    = "application/vnd.gke-labs.vxpu.artifact.v1+json"
	ociManifestMediaType = "application/vnd.oci.image.manifest.v1+json"
	defaultBinDir        = "/tmp/bin"
	tinyTargetModelID    = "tiny/qwen3-moe-awq-3shard"
	tinyDraftModelID     = "tiny/qwen3-draft"
	serviceReadyTimeout  = 30 * time.Second
	processShutdownWait  = 5 * time.Second
	failureLogTailLines  = 60
	nvidiaBinDir         = "/usr/local/nvidia/bin"
	nvidiaLibDir         = "/usr/local/nvidia/lib64"
)

var torchVersionRe = regexp.MustCompile(`torch==([0-9]+\.[0-9]+\.[0-9]+)`)

// Config holds all parameters for a benchmark run.
type Config struct {
	// Model is the Hugging Face repository ID or tiny fixture label to benchmark.
	Model string
	// DraftModel is the optional draft model repository ID (or "tiny") for speculative decoding.
	DraftModel string
	// SpecStepTokens is the step-tokens count exported for speculative verification.
	SpecStepTokens int
	// Tiny runs against the synthetic 3-shard AWQ fixture served by a local HF mirror.
	Tiny bool
	// BaselineTokens is the number of greedy decode tokens for the --plain-torch run.
	BaselineTokens int
	// OptimizedTokens is the number of greedy decode tokens for compiled, speed, and speculative runs.
	OptimizedTokens int
	// WarmupTokens is the number of warmup decode tokens run before timing.
	WarmupTokens int
	// ProfileDecodeSteps is the number of post-warmup decode steps traced for EXPLAIN ANALYZE after the timed optimized run (0 disables).
	ProfileDecodeSteps int
	// MaxCacheLen is the maximum KV cache length passed to vxpu.export.
	MaxCacheLen int
	// MachineKind overrides the auto-detected target machine kind when non-empty.
	MachineKind string
	// BandwidthGBs is the assumed HBM bandwidth in GB/s for computing the latency floor.
	BandwidthGBs float64
	// Device selects the execution device ("cuda" or "cpu").
	Device string
	// SkipSetup skips Python venv creation, package installation, and prebuilt binary recompilation.
	SkipSetup bool
	// CacheDir is the persistent cache directory for venvs, HF cache, and scratch run dirs.
	CacheDir string
	// PackageStoreDir is the persistent modelstore directory for compiled .pt2 packages (default: <CacheDir>/packages).
	PackageStoreDir string
	// OutputDir is the directory where reports and service logs are written.
	OutputDir string
	// MgmtSiteDir is the directory where the read-only static management UI snapshot is written.
	MgmtSiteDir string
	// Prompt is the text prompt tokenized with the model tokenizer when Prompts is unset.
	Prompt string
	// Prompts is the optional comma-separated list of raw prompt token IDs passed to vxpu ask.
	Prompts string
	// StepSummary is the optional path (such as GITHUB_STEP_SUMMARY) to append the Markdown summary to.
	StepSummary string
}

type managedProcess struct {
	// name identifies the service in logs and errors.
	name string
	// cmd is the started child process.
	cmd *exec.Cmd
	// logPath is the file capturing combined stdout and stderr.
	logPath string
	// logFile is closed after the child exits.
	logFile *os.File
	// done closes when cmd.Wait returns.
	done chan error
}

// Harness manages the environment, temporary directories, services, and commands for a benchmark run.
type Harness struct {
	// cfg holds the resolved benchmark configuration.
	cfg Config
	// repoRoot is the top-level git repository directory.
	repoRoot string
	// treeCommit is the current git HEAD commit hash used for snapshot provenance metadata.
	treeCommit string
	// compilerVersion is the content-addressed software version hashed from compiler input files.
	compilerVersion string
	// workDir is the per-run temporary directory under CacheDir.
	workDir string
	// blobsDir is the temporary modelstore blob directory under /tmp.
	blobsDir string
	// packageStoreDir is the persistent modelstore directory for compiled .pt2 packages.
	packageStoreDir string
	// binDir holds the compiled vxpu, vxpu-router, and modelstore binaries.
	binDir string
	// agentBin is the path to the run-local vxpu-agent binary stamped with compilerVersion.
	agentBin string
	// venvDir is the active Python virtual environment directory, if any.
	venvDir string
	// pythonBin is the path to the Python interpreter used for export, fixtures, and hf_mirror.
	pythonBin string
	// cudaHome is the detected CUDA toolkit directory for Inductor compilation.
	cudaHome string
	// hfHome is the Hugging Face cache directory passed to child processes.
	hfHome string
	// hfEndpoint is the optional Hugging Face endpoint URL forwarded to modelstore and child commands.
	hfEndpoint string
	// modelstoreURL is the HTTP base URL of the managed modelstore server.
	modelstoreURL string
	// agentAddr is the host:port address of the managed vxpu-agent server.
	agentAddr string
	// routerAddr is the host:port address of the managed vxpu-router server.
	routerAddr string
	// routerAdminAddr is the host:port address of the managed vxpu-router admin Executor gRPC server.
	routerAdminAddr string
	// routerMgmtURL is the HTTP base URL of the managed vxpu-router management server.
	routerMgmtURL string
	// detectedMachine is the matched catalog machine name (such as "g2-standard-8"), when known.
	detectedMachine string
	// procs tracks started background services in start order.
	procs []*managedProcess
}

// NewHarness initializes work directories and locates the git repository and HEAD commit.
func NewHarness(ctx context.Context, cfg Config) (*Harness, error) {
	repoRoot, err := gitOutput(ctx, "", "rev-parse", "--show-toplevel")
	if err != nil {
		return nil, fmt.Errorf("finding git repo root: %w", err)
	}
	treeCommit, err := gitOutput(ctx, repoRoot, "rev-parse", "HEAD")
	if err != nil {
		return nil, fmt.Errorf("reading git HEAD commit: %w", err)
	}
	compilerVersion, err := compilerSoftwareVersion(repoRoot)
	if err != nil {
		return nil, fmt.Errorf("computing compiler software version: %w", err)
	}
	if cfg.CacheDir == "" {
		cfg.CacheDir = filepath.Join(repoRoot, ".cache", "bench")
	}
	if cfg.PackageStoreDir == "" {
		cfg.PackageStoreDir = filepath.Join(cfg.CacheDir, "packages")
	} else if !filepath.IsAbs(cfg.PackageStoreDir) {
		abs, err := filepath.Abs(cfg.PackageStoreDir)
		if err != nil {
			return nil, fmt.Errorf("resolving package store directory %s: %w", cfg.PackageStoreDir, err)
		}
		cfg.PackageStoreDir = abs
	}
	if err := os.MkdirAll(cfg.PackageStoreDir, 0o755); err != nil {
		return nil, fmt.Errorf("creating package store directory %s: %w", cfg.PackageStoreDir, err)
	}
	workDir, blobsDir, hfHome, err := initWorkDirs(ctx, cfg.CacheDir, cfg.OutputDir)
	if err != nil {
		return nil, err
	}
	return &Harness{
		cfg:             cfg,
		repoRoot:        repoRoot,
		treeCommit:      treeCommit,
		compilerVersion: compilerVersion,
		workDir:         workDir,
		blobsDir:        blobsDir,
		packageStoreDir: cfg.PackageStoreDir,
		binDir:          defaultBinDir,
		agentBin:        filepath.Join(workDir, "vxpu-agent"),
		hfHome:          hfHome,
		hfEndpoint:      os.Getenv("HF_ENDPOINT"),
	}, nil
}

func initWorkDirs(ctx context.Context, cacheDir, outputDir string) (string, string, string, error) {
	log := klog.FromContext(ctx)
	for _, dir := range []string{cacheDir, outputDir, defaultBinDir} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return "", "", "", fmt.Errorf("creating directory %s: %w", dir, err)
		}
	}
	workDir, err := os.MkdirTemp(cacheDir, "run.")
	if err != nil {
		return "", "", "", fmt.Errorf("creating work directory: %w", err)
	}
	blobsDir, err := os.MkdirTemp("", "vxpu-bench-blobs.")
	if err != nil {
		if rmErr := os.RemoveAll(workDir); rmErr != nil {
			log.Error(rmErr, "removing work directory after blobs dir error", "path", workDir)
		}
		return "", "", "", fmt.Errorf("creating blobs directory: %w", err)
	}
	hfHome := filepath.Join(cacheDir, "hf-home")
	for _, dir := range []string{filepath.Join(workDir, "mounts"), filepath.Join(workDir, "agent-work"), hfHome} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			if rmErr := os.RemoveAll(workDir); rmErr != nil {
				log.Error(rmErr, "removing work directory after init error", "path", workDir)
			}
			if rmErr := os.RemoveAll(blobsDir); rmErr != nil {
				log.Error(rmErr, "removing blobs directory after init error", "path", blobsDir)
			}
			return "", "", "", fmt.Errorf("creating directory %s: %w", dir, err)
		}
	}
	return workDir, blobsDir, hfHome, nil
}

// Close stops all background processes, dumps recent service logs on failure, and removes temp directories.
func (h *Harness) Close(ctx context.Context, failed bool) {
	log := klog.FromContext(ctx)
	if failed {
		for _, name := range []string{"modelstore.log", "agent.log", "router.log"} {
			logPath := filepath.Join(h.cfg.OutputDir, name)
			if tail := readLastLines(logPath, failureLogTailLines); tail != "" {
				if _, err := fmt.Fprintf(os.Stderr, "=== %s ===\n%s\n", logPath, tail); err != nil {
					log.Error(err, "writing failure log tail", "path", logPath)
				}
			}
		}
	}
	for i := len(h.procs) - 1; i >= 0; i-- {
		p := h.procs[i]
		if p.cmd.Process != nil {
			if err := p.cmd.Process.Signal(syscall.SIGTERM); err != nil && !errors.Is(err, os.ErrProcessDone) {
				log.V(2).Info("sending SIGTERM to process", "process", p.name, "error", err)
			}
			select {
			case <-p.done:
			case <-time.After(processShutdownWait):
				if err := p.cmd.Process.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
					log.V(2).Info("killing process", "process", p.name, "error", err)
				}
				<-p.done
			}
		}
		if p.logFile != nil {
			if err := p.logFile.Close(); err != nil {
				log.Error(err, "closing process log", "process", p.name)
			}
		}
	}
	h.procs = nil
	if err := os.RemoveAll(h.workDir); err != nil {
		log.Error(err, "removing work directory", "path", h.workDir)
	}
	if err := os.RemoveAll(h.blobsDir); err != nil {
		log.Error(err, "removing blobs directory", "path", h.blobsDir)
	}
}

// Setup prepares the Python virtual environment and CUDA pre-flight checks unless SkipSetup is set.
func (h *Harness) Setup(ctx context.Context) error {
	if h.cfg.SkipSetup {
		return h.resolveExistingPython(ctx)
	}
	torchVersion, err := readTorchVersion(filepath.Join(h.repoRoot, "vxpu", "images", "executor", "Dockerfile"))
	if err != nil {
		return err
	}
	if h.cfg.Device == "cuda" {
		if err := h.preflightGPU(ctx); err != nil {
			return err
		}
	}
	return h.installPythonEnv(ctx, torchVersion)
}

func (h *Harness) preflightGPU(ctx context.Context) error {
	if err := checkGPUDevicePresent(); err != nil {
		return err
	}
	nvidiaSMI, err := findNvidiaSMI()
	if err != nil {
		return err
	}
	if nvidiaSMI == "" {
		return nil
	}
	return runLoggedCommand(ctx, h.repoRoot, h.cmdEnv(), nvidiaSMI)
}

func (h *Harness) installPythonEnv(ctx context.Context, torchVersion string) error {
	cacheRoot := filepath.Join(h.repoRoot, ".cache")
	uvCacheDir := filepath.Join(cacheRoot, "uv")
	uvPythonDir := filepath.Join(cacheRoot, "python")
	xdgCacheDir := filepath.Join(cacheRoot, "xdg")
	uvBinDir := filepath.Join(cacheRoot, "bin")
	for _, dir := range []string{uvCacheDir, uvPythonDir, xdgCacheDir, uvBinDir} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("creating cache directory %s: %w", dir, err)
		}
	}
	uvPath := filepath.Join(uvBinDir, "uv")
	if err := ensureUV(ctx, uvPath); err != nil {
		return err
	}

	uvEnv := append(h.cmdEnv(),
		"UV_CACHE_DIR="+uvCacheDir,
		"UV_PYTHON_INSTALL_DIR="+uvPythonDir,
		"XDG_CACHE_HOME="+xdgCacheDir,
	)
	venvDir := filepath.Join(h.cfg.CacheDir, "venv")
	if err := runLoggedCommand(ctx, h.repoRoot, uvEnv, uvPath, "venv", "--clear", "--python", "3.13", venvDir); err != nil {
		return fmt.Errorf("creating Python virtual environment: %w", err)
	}
	h.venvDir = venvDir
	h.pythonBin = filepath.Join(venvDir, "bin", "python")

	vxpuPyDir := filepath.Join(h.repoRoot, "vxpu", "python")
	if h.cfg.Device == "cuda" {
		if err := runLoggedCommand(ctx, h.repoRoot, uvEnv, uvPath, "pip", "install", "--python", h.pythonBin, "torch=="+torchVersion); err != nil {
			return fmt.Errorf("installing CUDA torch: %w", err)
		}
		if err := runLoggedCommand(ctx, h.repoRoot, uvEnv, uvPath, "pip", "install", "--python", h.pythonBin, "-e", vxpuPyDir, "cuda-toolkit[all]"); err != nil {
			return fmt.Errorf("installing vxpu and cuda-toolkit: %w", err)
		}
		h.cudaHome = detectCUDAHome(ctx, venvDir)
		return h.verifyTorchCUDA(ctx)
	}
	if err := runLoggedCommand(ctx, h.repoRoot, uvEnv, uvPath, "pip", "install", "--python", h.pythonBin, "torch=="+torchVersion, "--index-url", "https://download.pytorch.org/whl/cpu"); err != nil {
		return fmt.Errorf("installing CPU torch: %w", err)
	}
	if err := runLoggedCommand(ctx, h.repoRoot, uvEnv, uvPath, "pip", "install", "--python", h.pythonBin, "-e", vxpuPyDir); err != nil {
		return fmt.Errorf("installing vxpu: %w", err)
	}
	return nil
}

func (h *Harness) verifyTorchCUDA(ctx context.Context) error {
	cmd := exec.CommandContext(ctx, h.pythonBin, "-c", "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)")
	cmd.Dir = h.repoRoot
	cmd.Env = h.cmdEnv()
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("CUDA pre-flight check failed: torch.cuda.is_available() returned false: %w", err)
	}
	return nil
}

func (h *Harness) resolveExistingPython(ctx context.Context) error {
	candidates := []string{
		os.Getenv("VIRTUAL_ENV"),
		filepath.Join(h.repoRoot, ".venv"),
		filepath.Join(h.cfg.CacheDir, "venv"),
	}
	for _, venv := range candidates {
		if venv == "" {
			continue
		}
		cand := filepath.Join(venv, "bin", "python")
		if isExecutable(cand) {
			h.venvDir = venv
			h.pythonBin = cand
			h.cudaHome = detectCUDAHome(ctx, venv)
			return nil
		}
	}
	for _, name := range []string{"python", "python3"} {
		p, err := exec.LookPath(name)
		if err == nil {
			h.pythonBin = p
			h.cudaHome = detectCUDAHome(ctx, "")
			return nil
		}
		if !errors.Is(err, exec.ErrNotFound) {
			return fmt.Errorf("looking up %s: %w", name, err)
		}
	}
	return fmt.Errorf("no python interpreter found in PATH or virtual environment")
}

// EnsureBinaries compiles vxpu, vxpu-router, and modelstore into binDir unless
// SkipSetup is true and all three already exist. It always builds vxpu-agent
// stamped with compilerVersion into a run-local path under workDir so SkipSetup
// never reuses an agent stamped with another version or overwrites binDir/vxpu-agent.
func (h *Harness) EnsureBinaries(ctx context.Context) error {
	if h.agentBin == "" {
		h.agentBin = filepath.Join(h.workDir, "vxpu-agent")
	}
	vxpuDir := filepath.Join(h.repoRoot, "vxpu")
	env := h.cmdEnv()
	type goBuild struct {
		dir  string
		args []string
	}
	builds := []goBuild{
		{dir: vxpuDir, args: []string{"build", "-buildvcs=false", "-ldflags", "-X main.softwareVersion=" + h.compilerVersion, "-o", h.agentBin, "./cmd/vxpu-agent"}},
	}

	skipShared := false
	if h.cfg.SkipSetup {
		skipShared = true
		for _, name := range []string{"vxpu", "vxpu-router", "modelstore"} {
			if !isExecutable(filepath.Join(h.binDir, name)) {
				skipShared = false
				break
			}
		}
	}
	if !skipShared {
		builds = append(builds,
			goBuild{dir: vxpuDir, args: []string{"build", "-buildvcs=false", "-o", filepath.Join(h.binDir, "vxpu"), "./cmd/vxpu"}},
			goBuild{dir: vxpuDir, args: []string{"build", "-buildvcs=false", "-o", filepath.Join(h.binDir, "vxpu-router"), "./cmd/vxpu-router"}},
			goBuild{dir: filepath.Join(h.repoRoot, "modelstore"), args: []string{"build", "-buildvcs=false", "-o", filepath.Join(h.binDir, "modelstore"), "./cmd/modelstore"}},
		)
	}

	klog.FromContext(ctx).Info("Building benchmark binaries", "binDir", h.binDir, "agentBin", h.agentBin, "skipShared", skipShared)
	for _, b := range builds {
		if err := runLoggedCommand(ctx, b.dir, env, "go", b.args...); err != nil {
			return fmt.Errorf("go %s: %w", strings.Join(b.args, " "), err)
		}
	}
	return nil
}

// DetectMachineKind returns the configured machine kind or probes the local machine.
func (h *Harness) DetectMachineKind(ctx context.Context) (string, error) {
	if h.cfg.MachineKind != "" {
		return h.cfg.MachineKind, nil
	}
	if h.cfg.Device != "cuda" {
		return "cpu:generic:avx2", nil
	}
	probeSrv := &agent.Server{
		MetadataFunc: func(context.Context, string) (string, error) {
			return "", errors.New("metadata skipped")
		},
	}
	probe, err := probeSrv.DescribeMachine(ctx, &pb.DescribeMachineRequest{})
	if err == nil {
		if m := machines.Match(probe); m != nil {
			h.detectedMachine = m.Name
		}
		if strings.TrimSpace(probe.GetGpu()) != "" {
			return "gpu:" + strings.ToLower(strings.TrimSpace(probe.GetGpu())), nil
		}
	}

	nvidiaSMI, err := findNvidiaSMI()
	if err != nil {
		return "", err
	}
	if nvidiaSMI == "" {
		return "", fmt.Errorf("detecting GPU machine kind: agent probe found no GPU and nvidia-smi not found")
	}
	cmd := exec.CommandContext(ctx, nvidiaSMI, "--query-gpu=name", "--format=csv,noheader")
	cmd.Env = h.cmdEnv()
	out, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("detecting GPU machine kind via nvidia-smi: %w", err)
	}
	for _, line := range strings.Split(string(out), "\n") {
		if name := strings.TrimSpace(line); name != "" {
			return "gpu:" + strings.ToLower(name), nil
		}
	}
	return "", fmt.Errorf("nvidia-smi returned no GPU names")
}

func findNvidiaSMI() (string, error) {
	if p, err := exec.LookPath("nvidia-smi"); err == nil {
		return p, nil
	} else if !errors.Is(err, exec.ErrNotFound) {
		return "", fmt.Errorf("looking up nvidia-smi: %w", err)
	}
	cand := filepath.Join(nvidiaBinDir, "nvidia-smi")
	if isExecutable(cand) {
		return cand, nil
	}
	return "", nil
}

// StartTinyMirror generates synthetic Qwen3-MoE (and optional draft) checkpoints and serves them via hf_mirror.py.
func (h *Harness) StartTinyMirror(ctx context.Context) (string, string, error) {
	model := tinyTargetModelID
	draftModel := h.cfg.DraftModel

	mirrorDir := filepath.Join(h.workDir, "hf-mirror")
	repoDir := filepath.Join(mirrorDir, "repos", filepath.FromSlash(model))
	if err := runLoggedCommand(ctx, h.repoRoot, h.cmdEnv(), h.pythonBin, "-m", "vxpu.fixtures.tiny_qwen3_moe", repoDir, "awq", "--shards", "3"); err != nil {
		return "", "", fmt.Errorf("generating tiny target fixture: %w", err)
	}
	if err := prepareTinyMirrorRepo(repoDir, model); err != nil {
		return "", "", fmt.Errorf("preparing tiny target mirror repo: %w", err)
	}

	if draftModel == "tiny" || draftModel == tinyDraftModelID {
		draftModel = tinyDraftModelID
		draftRepoDir := filepath.Join(mirrorDir, "repos", filepath.FromSlash(draftModel))
		if err := runLoggedCommand(ctx, h.repoRoot, h.cmdEnv(), h.pythonBin, "-m", "vxpu.fixtures.tiny_qwen3_moe", draftRepoDir, "--draft"); err != nil {
			return "", "", fmt.Errorf("generating tiny draft fixture: %w", err)
		}
		if err := prepareTinyMirrorRepo(draftRepoDir, draftModel); err != nil {
			return "", "", fmt.Errorf("preparing tiny draft mirror repo: %w", err)
		}
	}

	ports, err := pickFreePorts(1)
	if err != nil {
		return "", "", fmt.Errorf("picking tiny mirror port: %w", err)
	}
	port := ports[0]
	logPath := filepath.Join(h.workDir, "tiny-http.log")
	mirrorScript := filepath.Join(h.repoRoot, "dev", "ci", "hf_mirror.py")
	if err := h.startService(ctx, "hf-mirror", port, logPath, h.pythonBin, mirrorScript, "serve", "--cache-dir", mirrorDir, "--port", strconv.Itoa(port)); err != nil {
		return "", "", err
	}
	h.hfEndpoint = fmt.Sprintf("http://127.0.0.1:%d", port)
	return model, draftModel, nil
}

// StartServices starts modelstore, vxpu-agent, and vxpu-router and waits for each TCP port to accept connections.
func (h *Harness) StartServices(ctx context.Context) error {
	seeded, err := syncPackageStore(ctx, h.packageStoreDir, h.blobsDir)
	if err != nil {
		return fmt.Errorf("seeding modelstore from package store %s: %w", h.packageStoreDir, err)
	}
	klog.FromContext(ctx).Info("Seeded modelstore from package store", "packageStoreDir", h.packageStoreDir, "tags", seeded, "compilerVersion", h.compilerVersion)

	ports, err := pickFreePorts(5)
	if err != nil {
		return fmt.Errorf("picking service ports: %w", err)
	}
	msPort, agentPort, routerPort, adminPort, mgmtPort := ports[0], ports[1], ports[2], ports[3], ports[4]
	h.modelstoreURL = fmt.Sprintf("http://127.0.0.1:%d", msPort)
	h.agentAddr = fmt.Sprintf("127.0.0.1:%d", agentPort)
	h.routerAddr = fmt.Sprintf("127.0.0.1:%d", routerPort)
	h.routerAdminAddr = fmt.Sprintf("127.0.0.1:%d", adminPort)
	h.routerMgmtURL = fmt.Sprintf("http://127.0.0.1:%d", mgmtPort)

	msArgs := []string{"serve", "--port", strconv.Itoa(msPort), "--blob-store", h.blobsDir}
	if h.hfEndpoint != "" {
		msArgs = append(msArgs, "--hf-endpoint", h.hfEndpoint)
	}
	if err := h.startService(ctx, "modelstore", msPort, filepath.Join(h.cfg.OutputDir, "modelstore.log"), filepath.Join(h.binDir, "modelstore"), msArgs...); err != nil {
		return err
	}

	agentArgs := []string{
		"--port", strconv.Itoa(agentPort),
		"--host", "127.0.0.1",
		"--mount-root", filepath.Join(h.workDir, "mounts"),
		"--work-root", filepath.Join(h.workDir, "agent-work"),
		"--store", h.modelstoreURL,
	}
	agentBin := h.agentBin
	if agentBin == "" {
		agentBin = filepath.Join(h.binDir, "vxpu-agent")
	}
	if err := h.startService(ctx, "vxpu-agent", agentPort, filepath.Join(h.cfg.OutputDir, "agent.log"), agentBin, agentArgs...); err != nil {
		return err
	}

	routerArgs := []string{
		"--port", strconv.Itoa(routerPort),
		"--admin-port", strconv.Itoa(adminPort),
		"--mgmt-port", strconv.Itoa(mgmtPort),
		"--agent", h.agentAddr,
		"--modelstore", h.modelstoreURL,
	}
	if h.cfg.Device == "cuda" {
		routerArgs = append(routerArgs, "--accelerator", "nvidia-l4")
	}
	return h.startService(ctx, "vxpu-router", routerPort, filepath.Join(h.cfg.OutputDir, "router.log"), filepath.Join(h.binDir, "vxpu-router"), routerArgs...)
}

// PersistPackages copies compiled package artifacts from the ephemeral modelstore
// directory into the persistent package store, leaving Hugging Face weight blobs behind.
func (h *Harness) PersistPackages(ctx context.Context) error {
	synced, err := syncPackageStore(ctx, h.blobsDir, h.packageStoreDir)
	if err != nil {
		return fmt.Errorf("persisting compiled packages to %s: %w", h.packageStoreDir, err)
	}
	klog.FromContext(ctx).Info("Persisted compiled packages to package store", "packageStoreDir", h.packageStoreDir, "tags", synced, "compilerVersion", h.compilerVersion)
	return nil
}

// ExportArtifact invokes python -m vxpu.export to write a weightless artifact into outDir.
func (h *Harness) ExportArtifact(ctx context.Context, model, outDir string, stepTokens int) error {
	args := []string{"-m", "vxpu.export", model, "-o", outDir, "--max-cache-len", strconv.Itoa(h.cfg.MaxCacheLen)}
	if stepTokens > 0 {
		args = append(args, "--step-tokens", strconv.Itoa(stepTokens))
	}
	return runLoggedCommand(ctx, h.repoRoot, h.cmdEnv(), h.pythonBin, args...)
}

const tokenizePromptScript = `import json, sys
from transformers import AutoTokenizer

repo, rev, prompt = sys.argv[1], sys.argv[2], sys.argv[3]
kwargs = {"revision": rev} if rev else {}
tok = AutoTokenizer.from_pretrained(repo, **kwargs)
if getattr(tok, "chat_template", None):
    res = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_tensors=None,
    )
    if hasattr(res, "get") and "input_ids" in res:
        res = res["input_ids"]
    if hasattr(res, "tolist"):
        res = res.tolist()
    if res and isinstance(res[0], (list, tuple)):
        res = res[0]
    ids = [int(x) for x in res]
else:
    ids = [int(x) for x in tok(prompt)["input_ids"]]
print(json.dumps(ids))
`

// TokenizePrompt tokenizes prompt using the exported artifact's tokenizer and returns token IDs.
func (h *Harness) TokenizePrompt(ctx context.Context, artDir, prompt string) ([]int32, error) {
	repo, revision, err := resolveTokenizerSource(artDir, h.cfg.Model)
	if err != nil {
		return nil, err
	}
	cmd := exec.CommandContext(ctx, h.pythonBin, "-c", tokenizePromptScript, repo, revision, prompt)
	cmd.Dir = h.repoRoot
	cmd.Env = h.cmdEnv()
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		if msg := strings.TrimSpace(stderr.String()); msg != "" {
			return nil, fmt.Errorf("tokenizing prompt with %s: %w\n%s", repo, err, msg)
		}
		return nil, fmt.Errorf("tokenizing prompt with %s: %w", repo, err)
	}
	var ids []int32
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &ids); err != nil {
		return nil, fmt.Errorf("parsing tokenized prompt IDs from %s: %w\nraw output: %s", repo, err, stdout.String())
	}
	return ids, nil
}

// RunVxpu runs a vxpu CLI subcommand streaming output to stdout and stderr.
func (h *Harness) RunVxpu(ctx context.Context, args ...string) error {
	return runLoggedCommand(ctx, h.repoRoot, h.cmdEnv(), filepath.Join(h.binDir, "vxpu"), args...)
}

// Ask invokes vxpu ask with --json and decodes the structured response.
func (h *Harness) Ask(ctx context.Context, artDir, planPath, promptIDs string, maxNewTokens int) (AskRun, error) {
	return h.AskWithProfile(ctx, artDir, planPath, promptIDs, maxNewTokens, 0)
}

// AskWithProfile invokes vxpu ask with --json and an optional post-timed-turn
// decode kernel profiling window for EXPLAIN ANALYZE.
func (h *Harness) AskWithProfile(ctx context.Context, artDir, planPath, promptIDs string, maxNewTokens, profileDecodeSteps int) (AskRun, error) {
	args := []string{
		"ask",
		"--router", h.routerAddr,
		"--artifact", artDir,
		"--plan", planPath,
		"--prompt-ids", promptIDs,
		"--warmup", strconv.Itoa(h.cfg.WarmupTokens),
		"--max-new-tokens", strconv.Itoa(maxNewTokens),
		"--json",
	}
	if profileDecodeSteps > 0 {
		args = append(args, "--profile-decode-steps", strconv.Itoa(profileDecodeSteps))
		if h.routerAdminAddr != "" {
			args = append(args, "--admin-router", h.routerAdminAddr)
		}
	}
	cmd := exec.CommandContext(ctx, filepath.Join(h.binDir, "vxpu"), args...)
	cmd.Dir = h.repoRoot
	cmd.Env = h.cmdEnv()
	var stdout bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return AskRun{}, fmt.Errorf("vxpu ask (%s): %w", filepath.Base(planPath), err)
	}
	var res AskRun
	if err := json.Unmarshal(stdout.Bytes(), &res); err != nil {
		return AskRun{}, fmt.Errorf("parsing vxpu ask JSON (%s): %w\nraw output: %s", filepath.Base(planPath), err, stdout.String())
	}
	return res, nil
}

// PushArtifact uploads the named artifact files from artDir into modelstore and returns the repo:tag reference.
func (h *Harness) PushArtifact(ctx context.Context, artDir, modelID, tag string, names []string) (string, error) {
	store := weightstore.New(h.modelstoreURL)
	repo := weightstore.ArtifactRepository(modelID)
	var layers []weightstore.Layer
	for _, name := range names {
		path := filepath.Join(artDir, name)
		data, err := os.ReadFile(path)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return "", fmt.Errorf("reading artifact file %s: %w", path, err)
		}
		digest, err := store.PutBlob(ctx, repo, data)
		if err != nil {
			return "", fmt.Errorf("uploading artifact blob %s: %w", name, err)
		}
		layers = append(layers, weightstore.Layer{
			MediaType:   weightstore.MediaTypeFile,
			Digest:      digest,
			Size:        int64(len(data)),
			Annotations: map[string]string{"org.opencontainers.image.title": name},
		})
	}
	if len(layers) == 0 {
		return "", fmt.Errorf("no artifact files found in %s", artDir)
	}
	sort.Slice(layers, func(i, j int) bool {
		return layers[i].Annotations["org.opencontainers.image.title"] < layers[j].Annotations["org.opencontainers.image.title"]
	})
	manifest := &weightstore.Manifest{
		SchemaVersion: 2,
		MediaType:     ociManifestMediaType,
		ArtifactType:  artifactMediaType,
		Config:        weightstore.EmptyConfig,
		Layers:        layers,
	}
	if err := store.PutManifest(ctx, repo, tag, manifest); err != nil {
		return "", fmt.Errorf("writing artifact manifest %s:%s: %w", repo, tag, err)
	}
	return repo + ":" + tag, nil
}

func (h *Harness) startService(ctx context.Context, name string, port int, logPath, bin string, args ...string) error {
	logFile, err := os.Create(logPath)
	if err != nil {
		return fmt.Errorf("creating log file %s: %w", logPath, err)
	}
	cmd := exec.CommandContext(ctx, bin, args...)
	cmd.Dir = h.repoRoot
	cmd.Env = h.cmdEnv()
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	cmd.Cancel = func() error {
		return cmd.Process.Signal(syscall.SIGTERM)
	}
	cmd.WaitDelay = processShutdownWait
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("starting %s: %w", name, errors.Join(err, logFile.Close()))
	}
	done := make(chan error, 1)
	go func() {
		done <- cmd.Wait()
		close(done)
	}()
	proc := &managedProcess{
		name:    name,
		cmd:     cmd,
		logPath: logPath,
		logFile: logFile,
		done:    done,
	}
	h.procs = append(h.procs, proc)
	return waitForTCP(ctx, name, fmt.Sprintf("127.0.0.1:%d", port), proc)
}

func waitForTCP(ctx context.Context, name, addr string, proc *managedProcess) error {
	deadline := time.Now().Add(serviceReadyTimeout)
	ticker := time.NewTicker(200 * time.Millisecond)
	defer ticker.Stop()

	var lastErr error
	for {
		conn, err := net.DialTimeout("tcp", addr, 200*time.Millisecond)
		if err == nil {
			if closeErr := conn.Close(); closeErr != nil {
				klog.FromContext(ctx).V(2).Info("closing readiness probe connection", "service", name, "error", closeErr)
			}
			return nil
		}
		lastErr = err
		if time.Now().After(deadline) {
			logTail := readLastLines(proc.logPath, failureLogTailLines)
			return fmt.Errorf("%s did not listen on %s within %s (last dial error: %v)\n%s", name, addr, serviceReadyTimeout, lastErr, logTail)
		}
		select {
		case exitErr := <-proc.done:
			logTail := readLastLines(proc.logPath, failureLogTailLines)
			return fmt.Errorf("%s exited before listening on %s (%v)\n%s", name, addr, exitErr, logTail)
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}

func (h *Harness) cmdEnv() []string {
	return buildCmdEnv(os.Environ(), h.binDir, h.venvDir, h.cudaHome, h.hfHome, h.hfEndpoint)
}

func buildCmdEnv(baseEnv []string, binDir, venvDir, cudaHome, hfHome, hfEndpoint string) []string {
	envMap := make(map[string]string, len(baseEnv)+6)
	for _, entry := range baseEnv {
		if k, v, ok := strings.Cut(entry, "="); ok {
			envMap[k] = v
		}
	}

	var pathParts []string
	if binDir != "" {
		pathParts = append(pathParts, binDir)
	}
	if venvDir != "" {
		pathParts = append(pathParts, filepath.Join(venvDir, "bin"))
		envMap["VIRTUAL_ENV"] = venvDir
	}
	pathParts = append(pathParts, nvidiaBinDir)
	if existing := envMap["PATH"]; existing != "" {
		pathParts = append(pathParts, existing)
	}
	envMap["PATH"] = strings.Join(pathParts, string(os.PathListSeparator))

	for _, key := range []string{"LD_LIBRARY_PATH", "LIBRARY_PATH"} {
		existing := envMap[key]
		if existing == "" {
			envMap[key] = nvidiaLibDir
		} else if !slices.Contains(filepath.SplitList(existing), nvidiaLibDir) {
			envMap[key] = nvidiaLibDir + string(os.PathListSeparator) + existing
		}
	}

	if cudaHome != "" {
		envMap["CUDA_HOME"] = cudaHome
	}
	if hfHome != "" {
		envMap["HF_HOME"] = hfHome
	}
	if hfEndpoint != "" {
		envMap["HF_ENDPOINT"] = hfEndpoint
	}

	keys := make([]string, 0, len(envMap))
	for k := range envMap {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]string, 0, len(keys))
	for _, k := range keys {
		out = append(out, k+"="+envMap[k])
	}
	return out
}

func planHasPackages(planPath string) (bool, error) {
	pf, err := kernelplan.ReadPlan(planPath)
	if err != nil {
		return false, fmt.Errorf("reading plan %s: %w", planPath, err)
	}
	for _, prog := range pf.GetPrograms() {
		for _, seg := range prog.GetSegments() {
			if seg != nil && (kernelplan.SaysPackage(seg.GetRun()) || seg.GetPackageKey() != "") {
				return true, nil
			}
		}
	}
	return false, nil
}

func resolveTokenizerSource(artDir, fallbackRepo string) (string, string, error) {
	for _, name := range []string{"tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json", "spiece.model"} {
		if info, err := os.Stat(filepath.Join(artDir, name)); err == nil && !info.IsDir() {
			return artDir, "", nil
		}
	}
	return readArtifactSource(filepath.Join(artDir, "manifest.json"), fallbackRepo)
}

func readArtifactSource(manifestPath, fallback string) (string, string, error) {
	var m struct {
		Source struct {
			Repo         string `json:"repo"`
			Revision     string `json:"revision"`
			CommitSHA    string `json:"commit_sha"`
			CommitPinned bool   `json:"commit_pinned"`
		} `json:"source"`
		Model string `json:"model"`
	}
	if err := readJSONFile(manifestPath, &m); err != nil {
		return "", "", err
	}
	repo := fallback
	if m.Source.Repo != "" {
		repo = m.Source.Repo
	} else if m.Model != "" {
		repo = m.Model
	}
	if info, err := os.Stat(repo); err == nil && info.IsDir() {
		return repo, "", nil
	}
	var revision string
	if m.Source.CommitPinned && m.Source.CommitSHA != "" {
		revision = m.Source.CommitSHA
	} else if m.Source.Revision != "" && m.Source.Revision != "local" {
		revision = m.Source.Revision
	}
	return repo, revision, nil
}

func readModelID(manifestPath, fallback string) (string, error) {
	repo, _, err := readArtifactSource(manifestPath, fallback)
	return repo, err
}

func prepareTinyMirrorRepo(repoDir, repoID string) error {
	if err := writeTinyTokenizer(repoDir); err != nil {
		return err
	}
	entries, err := os.ReadDir(repoDir)
	if err != nil {
		return fmt.Errorf("listing mirror repo %s: %w", repoDir, err)
	}
	type mirrorFile struct {
		RFilename string `json:"rfilename"`
		Size      int    `json:"size"`
		SHA256    string `json:"sha256"`
	}
	var files []mirrorFile
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || name == ".mirror-meta.json" {
			continue
		}
		data, err := os.ReadFile(filepath.Join(repoDir, name))
		if err != nil {
			return fmt.Errorf("reading mirror file %s: %w", name, err)
		}
		sum := sha256.Sum256(data)
		files = append(files, mirrorFile{
			RFilename: name,
			Size:      len(data),
			SHA256:    hex.EncodeToString(sum[:]),
		})
	}
	meta := map[string]any{
		"repo_id":      repoID,
		"revision":     "main",
		"upstream_sha": strings.Repeat("0", 40),
		"files":        files,
	}
	return writeJSONFile(filepath.Join(repoDir, ".mirror-meta.json"), meta, true)
}

func writeTinyTokenizer(repoDir string) error {
	vocab := make(map[string]int, 256)
	for i := range 256 {
		vocab[fmt.Sprintf("t%d", i)] = i
	}
	tokenizer := map[string]any{
		"version":        "1.0",
		"truncation":     nil,
		"padding":        nil,
		"added_tokens":   []any{},
		"normalizer":     nil,
		"pre_tokenizer":  map[string]string{"type": "Whitespace"},
		"post_processor": nil,
		"decoder":        nil,
		"model": map[string]any{
			"type":      "WordLevel",
			"vocab":     vocab,
			"unk_token": "t0",
		},
	}
	if err := writeJSONFile(filepath.Join(repoDir, "tokenizer.json"), tokenizer, false); err != nil {
		return err
	}
	tokenizerConfig := map[string]string{
		"tokenizer_class": "PreTrainedTokenizerFast",
		"bos_token":       "t1",
		"eos_token":       "t2",
		"unk_token":       "t0",
	}
	return writeJSONFile(filepath.Join(repoDir, "tokenizer_config.json"), tokenizerConfig, false)
}

func writeJSONFile(path string, v any, indent bool) error {
	var data []byte
	var err error
	if indent {
		data, err = json.MarshalIndent(v, "", "  ")
	} else {
		data, err = json.Marshal(v)
	}
	if err != nil {
		return fmt.Errorf("marshaling %s: %w", path, err)
	}
	return os.WriteFile(path, data, 0o644)
}

func ensureUV(ctx context.Context, uvPath string) error {
	if isExecutable(uvPath) {
		return nil
	}
	tarball, err := downloadUVTarball(ctx)
	if err != nil {
		return err
	}
	binData, err := extractUVBinary(ctx, tarball)
	if err != nil {
		return err
	}
	return writeExecutableAtomically(ctx, uvPath, binData)
}

func downloadUVTarball(ctx context.Context) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, uvDownloadURL, nil)
	if err != nil {
		return nil, fmt.Errorf("creating uv download request: %w", err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("downloading uv: %w", err)
	}
	defer func() {
		if closeErr := resp.Body.Close(); closeErr != nil {
			klog.FromContext(ctx).Error(closeErr, "closing uv download response")
		}
	}()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("downloading uv: HTTP %s", resp.Status)
	}
	tarball, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("reading uv tarball: %w", err)
	}
	sum := sha256.Sum256(tarball)
	if got := hex.EncodeToString(sum[:]); got != uvSHA256 {
		return nil, fmt.Errorf("uv tarball sha256 mismatch: got %s, want %s", got, uvSHA256)
	}
	return tarball, nil
}

func extractUVBinary(ctx context.Context, tarball []byte) ([]byte, error) {
	gz, err := gzip.NewReader(bytes.NewReader(tarball))
	if err != nil {
		return nil, fmt.Errorf("decompressing uv tarball: %w", err)
	}
	defer func() {
		if closeErr := gz.Close(); closeErr != nil {
			klog.FromContext(ctx).Error(closeErr, "closing uv gzip reader")
		}
	}()
	tr := tar.NewReader(gz)
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("reading uv tarball: %w", err)
		}
		if hdr.Name == uvTarEntry {
			return io.ReadAll(tr)
		}
	}
	return nil, fmt.Errorf("uv binary entry %q not found in tarball", uvTarEntry)
}

func writeExecutableAtomically(ctx context.Context, dstPath string, data []byte) error {
	tmpFile, err := os.CreateTemp(filepath.Dir(dstPath), "uv-*.tmp")
	if err != nil {
		return fmt.Errorf("creating temp file for %s: %w", dstPath, err)
	}
	tmpPath := tmpFile.Name()
	committed := false
	defer func() {
		if !committed {
			if rmErr := os.Remove(tmpPath); rmErr != nil && !errors.Is(rmErr, os.ErrNotExist) {
				klog.FromContext(ctx).Error(rmErr, "removing temp file", "path", tmpPath)
			}
		}
	}()
	_, writeErr := tmpFile.Write(data)
	chmodErr := tmpFile.Chmod(0o755)
	closeErr := tmpFile.Close()
	if err := errors.Join(writeErr, chmodErr, closeErr); err != nil {
		return fmt.Errorf("writing %s: %w", dstPath, err)
	}
	if err := os.Rename(tmpPath, dstPath); err != nil {
		return fmt.Errorf("renaming %s to %s: %w", tmpPath, dstPath, err)
	}
	committed = true
	return nil
}

func readTorchVersion(dockerfilePath string) (string, error) {
	data, err := os.ReadFile(dockerfilePath)
	if err != nil {
		return "", fmt.Errorf("reading %s: %w", dockerfilePath, err)
	}
	m := torchVersionRe.FindSubmatch(data)
	if len(m) < 2 {
		return "", fmt.Errorf("failed to extract torch version from %s", dockerfilePath)
	}
	return string(m[1]), nil
}

func checkGPUDevicePresent() error {
	for _, dev := range []string{"/dev/nvidia0", "/dev/nvidiactl"} {
		_, err := os.Stat(dev)
		if err == nil {
			return nil
		}
		if !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("checking GPU device %s: %w", dev, err)
		}
	}
	return fmt.Errorf("GPU pre-flight check failed: /dev/nvidia0 not present in container")
}

func detectCUDAHome(ctx context.Context, venvDir string) string {
	if venvDir != "" {
		matches, err := filepath.Glob(filepath.Join(venvDir, "lib", "python*", "site-packages", "nvidia", "cu13"))
		if err != nil {
			klog.FromContext(ctx).Error(err, "searching venv for nvidia cu13", "venv", venvDir)
		}
		for _, m := range matches {
			if info, err := os.Stat(m); err == nil && info.IsDir() {
				return m
			}
		}
	}
	if existing := os.Getenv("CUDA_HOME"); existing != "" {
		return existing
	}
	if info, err := os.Stat("/usr/local/cuda"); err == nil && info.IsDir() {
		return "/usr/local/cuda"
	}
	return ""
}

func pickFreePorts(n int) ([]int, error) {
	listeners := make([]net.Listener, 0, n)
	ports := make([]int, 0, n)
	var closeErrs []error
	closeAll := func() error {
		for _, lis := range listeners {
			closeErrs = append(closeErrs, lis.Close())
		}
		return errors.Join(closeErrs...)
	}
	for range n {
		lis, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			return nil, errors.Join(err, closeAll())
		}
		listeners = append(listeners, lis)
		addr, ok := lis.Addr().(*net.TCPAddr)
		if !ok {
			return nil, errors.Join(fmt.Errorf("unexpected listener address %v", lis.Addr()), closeAll())
		}
		ports = append(ports, addr.Port)
	}
	if err := closeAll(); err != nil {
		return nil, err
	}
	return ports, nil
}

func gitOutput(ctx context.Context, dir string, args ...string) (string, error) {
	cmd := exec.CommandContext(ctx, "git", args...)
	cmd.Dir = dir
	out, err := cmd.Output()
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}

func runLoggedCommand(ctx context.Context, dir string, env []string, name string, args ...string) error {
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Dir = dir
	cmd.Env = env
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func isExecutable(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir() && info.Mode()&0o111 != 0
}

func readLastLines(path string, maxLines int) string {
	data, err := os.ReadFile(path)
	if err != nil || len(data) == 0 {
		return ""
	}
	lines := strings.Split(strings.TrimRight(string(data), "\n"), "\n")
	if len(lines) > maxLines {
		lines = lines[len(lines)-maxLines:]
	}
	return strings.Join(lines, "\n")
}
