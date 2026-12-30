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
	"flag"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"k8s.io/klog/v2"

	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

func envLookup(values map[string]string) func(string) (string, bool) {
	return func(key string) (string, bool) {
		val, ok := values[key]
		return val, ok
	}
}

func newTestFlagSet() *flag.FlagSet {
	fs := flag.NewFlagSet("vxpu-router", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	klog.InitFlags(fs)
	return fs
}

func TestParseRouterOptionsDefaults(t *testing.T) {
	opts, pricing, err := parseRouterOptions(newTestFlagSet(), []string{"--image=gcr.io/test/exec:v1"}, envLookup(nil))
	if err != nil {
		t.Fatalf("parseRouterOptions(defaults): %v", err)
	}
	if opts.Port != 50051 {
		t.Errorf("Port = %d, want 50051", opts.Port)
	}
	if opts.AdminPort != 0 {
		t.Errorf("AdminPort = %d, want 0", opts.AdminPort)
	}
	if opts.MgmtPort != 8081 {
		t.Errorf("MgmtPort = %d, want 8081", opts.MgmtPort)
	}
	if opts.TelemetryEvery != 1 {
		t.Errorf("TelemetryEvery = %d, want 1", opts.TelemetryEvery)
	}
	if opts.Image != "gcr.io/test/exec:v1" {
		t.Errorf("Image = %q, want %q", opts.Image, "gcr.io/test/exec:v1")
	}
	if opts.FunctionTraceDir != "" {
		t.Errorf("FunctionTraceDir = %q, want empty", opts.FunctionTraceDir)
	}
	if opts.RecipeFile != "" {
		t.Errorf("RecipeFile = %q, want empty", opts.RecipeFile)
	}
	if pricing != machines.DefaultPricingOptions() {
		t.Errorf("pricing = %+v, want %+v", pricing, machines.DefaultPricingOptions())
	}
}

func TestParseRouterOptionsEnv(t *testing.T) {
	env := map[string]string{
		"VXPU_PORT":                    "51051",
		"VXPU_ADMIN_PORT":              "51052",
		"VXPU_MGMT_PORT":               "8181",
		"VXPU_EXECUTOR_IMAGE":          "gcr.io/test/exec:env",
		"VXPU_NAMESPACE":               "ml",
		"VXPU_ACCELERATOR":             "nvidia-l4",
		"VXPU_MODELSTORE_URL":          "http://modelstore.ml",
		"VXPU_MODELSTORE_EXTERNAL_URL": "https://modelstore.example.com",
		"VXPU_TELEMETRY_EVERY":         "5",
		"VXPU_EXTERNAL_EXECUTORS":      "host1:50051, , host2:50051 ",
		"VXPU_AGENT":                   "  127.0.0.1:60051  ",
		"VXPU_TLS_DIR":                 "/var/run/vxpu/tls",
		"VXPU_FUNCTION_TRACE_DIR":      "  /var/lib/vxpu/traces  ",
		"VXPU_RECIPE_FILE":             "  /var/lib/vxpu/recipes.json  ",
		"VXPU_HARDWARE_LIFETIME_YEARS": "4.5",
		"VXPU_ELECTRICITY_USD_PER_KWH": "0.15",
	}

	opts, pricing, err := parseRouterOptions(newTestFlagSet(), nil, envLookup(env))
	if err != nil {
		t.Fatalf("parseRouterOptions(env): %v", err)
	}
	if opts.Port != 51051 || opts.AdminPort != 51052 || opts.MgmtPort != 8181 {
		t.Errorf("ports = (%d, %d, %d), want (51051, 51052, 8181)", opts.Port, opts.AdminPort, opts.MgmtPort)
	}
	if opts.Image != "gcr.io/test/exec:env" {
		t.Errorf("Image = %q, want %q", opts.Image, "gcr.io/test/exec:env")
	}
	if opts.Namespace != "ml" {
		t.Errorf("Namespace = %q, want %q", opts.Namespace, "ml")
	}
	if opts.Accelerator != "nvidia-l4" {
		t.Errorf("Accelerator = %q, want %q", opts.Accelerator, "nvidia-l4")
	}
	if opts.Modelstore != "http://modelstore.ml" {
		t.Errorf("Modelstore = %q, want %q", opts.Modelstore, "http://modelstore.ml")
	}
	if opts.ModelstoreExternalURL != "https://modelstore.example.com" {
		t.Errorf("ModelstoreExternalURL = %q, want %q", opts.ModelstoreExternalURL, "https://modelstore.example.com")
	}
	if opts.TelemetryEvery != 5 {
		t.Errorf("TelemetryEvery = %d, want 5", opts.TelemetryEvery)
	}
	if !slices.Equal(opts.ExternalExecutor, []string{"host1:50051", "host2:50051"}) {
		t.Errorf("ExternalExecutor = %v, want [host1:50051 host2:50051]", opts.ExternalExecutor)
	}
	if opts.Agent != "127.0.0.1:60051" {
		t.Errorf("Agent = %q, want %q", opts.Agent, "127.0.0.1:60051")
	}
	if opts.TLSDir != "/var/run/vxpu/tls" {
		t.Errorf("TLSDir = %q, want %q", opts.TLSDir, "/var/run/vxpu/tls")
	}
	if opts.FunctionTraceDir != "/var/lib/vxpu/traces" {
		t.Errorf("FunctionTraceDir = %q, want %q", opts.FunctionTraceDir, "/var/lib/vxpu/traces")
	}
	if opts.RecipeFile != "/var/lib/vxpu/recipes.json" {
		t.Errorf("RecipeFile = %q, want %q", opts.RecipeFile, "/var/lib/vxpu/recipes.json")
	}
	if pricing.LifetimeYears != 4.5 || pricing.ElectricityUSDPerKWh != 0.15 {
		t.Errorf("pricing = %+v, want {LifetimeYears:4.5 ElectricityUSDPerKWh:0.15}", pricing)
	}
}

func TestParseRouterOptionsPrecedence(t *testing.T) {
	env := map[string]string{
		"VXPU_PORT":                    "59999",
		"VXPU_ADMIN_PORT":              "59998",
		"VXPU_MGMT_PORT":               "8999",
		"VXPU_EXECUTOR_IMAGE":          "gcr.io/test/exec:env",
		"VXPU_NAMESPACE":               "env-ns",
		"VXPU_ACCELERATOR":             "nvidia-l4",
		"VXPU_MODELSTORE_URL":          "http://env-modelstore",
		"VXPU_MODELSTORE_EXTERNAL_URL": "https://env-external",
		"VXPU_TELEMETRY_EVERY":         "10",
		"VXPU_EXTERNAL_EXECUTORS":      "env-host:50051",
		"VXPU_AGENT":                   "env-agent:50051",
		"VXPU_TLS_DIR":                 "/env/tls",
		"VXPU_FUNCTION_TRACE_DIR":      "/env/traces",
		"VXPU_RECIPE_FILE":             "/env/recipes.json",
		"VXPU_HARDWARE_LIFETIME_YEARS": "5",
		"VXPU_ELECTRICITY_USD_PER_KWH": "0.35",
	}

	// Pass explicit CLI flags, including values equal to built-in defaults,
	// to verify explicit CLI flags always override VXPU_* environment variables.
	args := []string{
		"--port=50051",
		"--admin-port=0",
		"--mgmt-port=8081",
		"--image=gcr.io/test/exec:cli",
		"--namespace=cli-ns",
		"--accelerator=nvidia-h100-80gb",
		"--modelstore=http://cli-modelstore",
		"--modelstore-external-url=https://cli-external",
		"--telemetry-every=1",
		"--external-executor=cli1:50051, cli2:50051",
		"--agent=cli-agent:50051",
		"--tls-dir=/cli/tls",
		"--function-trace-dir=/cli/traces",
		"--recipe-file=/cli/recipes.json",
		"--hardware-lifetime-years=3",
		"--electricity-usd-per-kwh=0.2",
	}

	opts, pricing, err := parseRouterOptions(newTestFlagSet(), args, envLookup(env))
	if err != nil {
		t.Fatalf("parseRouterOptions(precedence): %v", err)
	}
	if opts.Port != 50051 || opts.AdminPort != 0 || opts.MgmtPort != 8081 {
		t.Errorf("ports = (%d, %d, %d), want (50051, 0, 8081)", opts.Port, opts.AdminPort, opts.MgmtPort)
	}
	if opts.Image != "gcr.io/test/exec:cli" {
		t.Errorf("Image = %q, want %q", opts.Image, "gcr.io/test/exec:cli")
	}
	if opts.Namespace != "cli-ns" {
		t.Errorf("Namespace = %q, want %q", opts.Namespace, "cli-ns")
	}
	if opts.Accelerator != "nvidia-h100-80gb" {
		t.Errorf("Accelerator = %q, want %q", opts.Accelerator, "nvidia-h100-80gb")
	}
	if opts.Modelstore != "http://cli-modelstore" {
		t.Errorf("Modelstore = %q, want %q", opts.Modelstore, "http://cli-modelstore")
	}
	if opts.ModelstoreExternalURL != "https://cli-external" {
		t.Errorf("ModelstoreExternalURL = %q, want %q", opts.ModelstoreExternalURL, "https://cli-external")
	}
	if opts.TelemetryEvery != 1 {
		t.Errorf("TelemetryEvery = %d, want 1", opts.TelemetryEvery)
	}
	if !slices.Equal(opts.ExternalExecutor, []string{"cli1:50051", "cli2:50051"}) {
		t.Errorf("ExternalExecutor = %v, want [cli1:50051 cli2:50051]", opts.ExternalExecutor)
	}
	if opts.Agent != "cli-agent:50051" {
		t.Errorf("Agent = %q, want %q", opts.Agent, "cli-agent:50051")
	}
	if opts.TLSDir != "/cli/tls" {
		t.Errorf("TLSDir = %q, want %q", opts.TLSDir, "/cli/tls")
	}
	if opts.FunctionTraceDir != "/cli/traces" {
		t.Errorf("FunctionTraceDir = %q, want %q", opts.FunctionTraceDir, "/cli/traces")
	}
	if opts.RecipeFile != "/cli/recipes.json" {
		t.Errorf("RecipeFile = %q, want %q", opts.RecipeFile, "/cli/recipes.json")
	}
	if pricing != machines.DefaultPricingOptions() {
		t.Errorf("pricing = %+v, want %+v (explicit default CLI flags must override env)", pricing, machines.DefaultPricingOptions())
	}
}

func TestParseRouterOptionsEmptyEnvVarsFallBackToDefaults(t *testing.T) {
	// Kubernetes manifests such as router.yaml populate optional VXPU_* env
	// vars with empty strings when unset.
	env := map[string]string{
		"VXPU_EXECUTOR_IMAGE":          "gcr.io/test/exec:v1",
		"VXPU_ACCELERATOR":             "",
		"VXPU_MODELSTORE_URL":          "",
		"VXPU_EXTERNAL_EXECUTORS":      "",
		"VXPU_MODELSTORE_EXTERNAL_URL": "",
		"VXPU_HARDWARE_LIFETIME_YEARS": "  ",
		"VXPU_ELECTRICITY_USD_PER_KWH": "",
	}

	opts, pricing, err := parseRouterOptions(newTestFlagSet(), nil, envLookup(env))
	if err != nil {
		t.Fatalf("parseRouterOptions(empty env vars): %v", err)
	}
	if opts.Image != "gcr.io/test/exec:v1" {
		t.Errorf("Image = %q, want %q", opts.Image, "gcr.io/test/exec:v1")
	}
	if len(opts.ExternalExecutor) != 0 {
		t.Errorf("ExternalExecutor = %v, want empty", opts.ExternalExecutor)
	}
	if pricing != machines.DefaultPricingOptions() {
		t.Errorf("pricing = %+v, want %+v", pricing, machines.DefaultPricingOptions())
	}
}

func TestParseRouterOptionsValidation(t *testing.T) {
	cases := []struct {
		name    string
		args    []string
		env     map[string]string
		wantErr string
	}{
		{
			name:    "missing image and agent",
			wantErr: "no executor image configured; set --image or VXPU_EXECUTOR_IMAGE",
		},
		{
			name:    "whitespace-only agent without image",
			args:    []string{"--agent=   "},
			wantErr: "no executor image configured; set --image or VXPU_EXECUTOR_IMAGE",
		},
		{
			name:    "zero lifetime CLI flag",
			args:    []string{"--image=exec:v1", "--hardware-lifetime-years=0"},
			wantErr: "lifetime years must be a positive finite number",
		},
		{
			name:    "negative lifetime CLI flag",
			args:    []string{"--image=exec:v1", "--hardware-lifetime-years=-2"},
			wantErr: "lifetime years must be a positive finite number",
		},
		{
			name:    "NaN lifetime CLI flag",
			args:    []string{"--image=exec:v1", "--hardware-lifetime-years=NaN"},
			wantErr: "lifetime years must be a positive finite number",
		},
		{
			name:    "negative electricity CLI flag",
			args:    []string{"--image=exec:v1", "--electricity-usd-per-kwh=-0.1"},
			wantErr: "electricity USD/kWh must be a positive finite number",
		},
		{
			name: "zero lifetime env var",
			env: map[string]string{
				"VXPU_EXECUTOR_IMAGE":          "exec:v1",
				"VXPU_HARDWARE_LIFETIME_YEARS": "0",
			},
			wantErr: "lifetime years must be a positive finite number",
		},
		{
			name: "non-numeric lifetime env var",
			env: map[string]string{
				"VXPU_EXECUTOR_IMAGE":          "exec:v1",
				"VXPU_HARDWARE_LIFETIME_YEARS": "not-a-number",
			},
			wantErr: "VXPU_HARDWARE_LIFETIME_YEARS",
		},
		{
			name: "non-numeric electricity env var",
			env: map[string]string{
				"VXPU_EXECUTOR_IMAGE":          "exec:v1",
				"VXPU_ELECTRICITY_USD_PER_KWH": "free",
			},
			wantErr: "VXPU_ELECTRICITY_USD_PER_KWH",
		},
		{
			name: "Inf electricity env var",
			env: map[string]string{
				"VXPU_EXECUTOR_IMAGE":          "exec:v1",
				"VXPU_ELECTRICITY_USD_PER_KWH": "+Inf",
			},
			wantErr: "electricity USD/kWh must be a positive finite number",
		},
		{
			name:    "invalid agent mount mode flag",
			args:    []string{"--runtime-image=rt:v1", "--agent-image=ag:v1", "--agent-mount-mode=hostpath"},
			wantErr: "invalid agent mount mode",
		},
		{
			name: "invalid agent mount mode env var",
			env: map[string]string{
				"VXPU_RUNTIME_IMAGE":    "rt:v1",
				"VXPU_AGENT_IMAGE":      "ag:v1",
				"VXPU_AGENT_MOUNT_MODE": "bogus",
			},
			wantErr: "invalid agent mount mode",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, _, err := parseRouterOptions(newTestFlagSet(), tc.args, envLookup(tc.env))
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("error = %q, want substring %q", err.Error(), tc.wantErr)
			}
		})
	}
}

func TestParseRouterOptionsSplitImages(t *testing.T) {
	env := map[string]string{
		"VXPU_EXECUTOR_IMAGE":         "gcr.io/test/vxpu-executor:legacy",
		"VXPU_RUNTIME_IMAGE":          "gcr.io/test/vxpu-runtime:v2",
		"VXPU_FALLBACK_RUNTIME_IMAGE": "gcr.io/test/vxpu-runtime:v1",
		"VXPU_AGENT_IMAGE":            "gcr.io/test/vxpu-agent:v7",
		"VXPU_AGENT_MOUNT_MODE":       "init",
	}
	opts, _, err := parseRouterOptions(newTestFlagSet(), nil, envLookup(env))
	if err != nil {
		t.Fatalf("parseRouterOptions(split env): %v", err)
	}
	if opts.effectiveRuntimeImage() != "gcr.io/test/vxpu-runtime:v2" {
		t.Errorf("effectiveRuntimeImage = %q, want %q", opts.effectiveRuntimeImage(), "gcr.io/test/vxpu-runtime:v2")
	}
	if opts.FallbackRuntimeImage != "gcr.io/test/vxpu-runtime:v1" {
		t.Errorf("FallbackRuntimeImage = %q, want %q", opts.FallbackRuntimeImage, "gcr.io/test/vxpu-runtime:v1")
	}
	if opts.AgentImage != "gcr.io/test/vxpu-agent:v7" {
		t.Errorf("AgentImage = %q, want %q", opts.AgentImage, "gcr.io/test/vxpu-agent:v7")
	}
	if opts.AgentMountMode != "init" {
		t.Errorf("AgentMountMode = %q, want %q", opts.AgentMountMode, "init")
	}

	// RuntimeImage alone satisfies image configuration and defaults mount mode to "image".
	optsFlag, _, err := parseRouterOptions(newTestFlagSet(), []string{
		"--runtime-image=gcr.io/test/vxpu-runtime:v3",
		"--fallback-runtime-image=gcr.io/test/vxpu-runtime:v2",
		"--agent-image=gcr.io/test/vxpu-agent:v8",
	}, envLookup(nil))
	if err != nil {
		t.Fatalf("parseRouterOptions(split flags): %v", err)
	}
	if optsFlag.effectiveRuntimeImage() != "gcr.io/test/vxpu-runtime:v3" {
		t.Errorf("effectiveRuntimeImage = %q, want %q", optsFlag.effectiveRuntimeImage(), "gcr.io/test/vxpu-runtime:v3")
	}
	if optsFlag.FallbackRuntimeImage != "gcr.io/test/vxpu-runtime:v2" {
		t.Errorf("FallbackRuntimeImage = %q, want %q", optsFlag.FallbackRuntimeImage, "gcr.io/test/vxpu-runtime:v2")
	}
	if optsFlag.AgentMountMode != "image" {
		t.Errorf("AgentMountMode = %q, want %q", optsFlag.AgentMountMode, "image")
	}
}

func TestParseRouterOptions_WorkerMultiplexPolicy(t *testing.T) {
	env := map[string]string{
		"VXPU_EXECUTOR_IMAGE":                 "gcr.io/test/vxpu-runtime:v1",
		"VXPU_WORKER_MAX_SESSIONS_PER_POD":    "4",
		"VXPU_WORKER_MAX_PODS":                "3",
		"VXPU_WORKER_MEMORY_OVERCOMMIT_RATIO": "2.5",
	}
	opts, _, err := parseRouterOptions(newTestFlagSet(), nil, envLookup(env))
	if err != nil {
		t.Fatalf("parseRouterOptions(env): %v", err)
	}
	got := opts.workerMultiplexPolicy()
	if got.MaxSessionsPerPod != 4 || got.MaxPods != 3 || got.MemoryOvercommitRatio != 2.5 {
		t.Fatalf("env policy = %+v, want {MaxSessionsPerPod:4 MaxPods:3 MemoryOvercommitRatio:2.5}", got)
	}

	optsFlag, _, err := parseRouterOptions(newTestFlagSet(), []string{
		"--worker-max-sessions-per-pod=2",
		"--worker-max-pods=5",
		"--worker-memory-overcommit-ratio=1.5",
	}, envLookup(env))
	if err != nil {
		t.Fatalf("parseRouterOptions(flags): %v", err)
	}
	gotFlag := optsFlag.workerMultiplexPolicy()
	if gotFlag.MaxSessionsPerPod != 2 || gotFlag.MaxPods != 5 || gotFlag.MemoryOvercommitRatio != 1.5 {
		t.Fatalf("flag policy = %+v, want {MaxSessionsPerPod:2 MaxPods:5 MemoryOvercommitRatio:1.5}", gotFlag)
	}

	for _, badArgs := range [][]string{
		{"--worker-max-sessions-per-pod=-1"},
		{"--worker-max-pods=-2"},
		{"--worker-memory-overcommit-ratio=-0.5"},
	} {
		if _, _, err := parseRouterOptions(newTestFlagSet(), badArgs, envLookup(map[string]string{
			"VXPU_EXECUTOR_IMAGE": "gcr.io/test/vxpu-runtime:v1",
		})); err == nil {
			t.Errorf("parseRouterOptions(%v) unexpectedly succeeded, want validation error", badArgs)
		}
	}
}

func TestLoadOptimizationRecipeStore(t *testing.T) {
	if store, err := loadOptimizationRecipeStore(""); err != nil || store != nil {
		t.Fatalf("loadOptimizationRecipeStore(empty) = (%v, %v), want (nil, nil)", store, err)
	}
	dir := t.TempDir()
	validPath := filepath.Join(dir, "recipes.json")
	if err := os.WriteFile(validPath, []byte(`[{"graph_fingerprint":"abc123","device":"cuda","steps":[{"rule":"fused_add_rmsnorm","enabled":true}]}]`), 0o644); err != nil {
		t.Fatalf("WriteFile(valid): %v", err)
	}
	store, err := loadOptimizationRecipeStore(validPath)
	if err != nil {
		t.Fatalf("loadOptimizationRecipeStore(valid): %v", err)
	}
	if _, ok := store.Get("abc123", "cuda:0"); !ok {
		t.Fatalf("loaded store missing expected recipe")
	}
	if _, err := loadOptimizationRecipeStore(filepath.Join(dir, "missing.json")); err == nil {
		t.Fatalf("loadOptimizationRecipeStore(missing) succeeded, want error")
	}
	badPath := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(badPath, []byte(`[{"graph_fingerprint":"abc123","device":"cuda","unknown_field":1}]`), 0o644); err != nil {
		t.Fatalf("WriteFile(bad): %v", err)
	}
	if _, err := loadOptimizationRecipeStore(badPath); err == nil {
		t.Fatalf("loadOptimizationRecipeStore(bad JSON) succeeded, want error")
	}
}
