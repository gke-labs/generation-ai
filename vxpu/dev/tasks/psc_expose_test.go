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

package tasks_test

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func runPSCExpose(t *testing.T, args ...string) (string, string, error) {
	t.Helper()
	return runPSCExposeWithPath(t, "", args...)
}

func runPSCExposeWithPath(t *testing.T, binDir string, args ...string) (string, string, error) {
	t.Helper()
	cmd := exec.Command("./psc-expose", args...)
	if binDir != "" {
		cmd.Env = append(os.Environ(), "PATH="+binDir+string(os.PathListSeparator)+os.Getenv("PATH"))
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	return stdout.String(), stderr.String(), err
}

func writeStub(t *testing.T, dir, name, script string) {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte("#!/bin/bash\nset -euo pipefail\n"+script+"\n"), 0o755); err != nil {
		t.Fatalf("write stub %s: %v", name, err)
	}
}

func TestPSCExposeHelp(t *testing.T) {
	cases := [][]string{
		{"--help"},
		{"help"},
		{"publish", "--help"},
		{"bind", "--help"},
		{"status", "--help"},
		{"cleanup", "--help"},
	}
	for _, args := range cases {
		stdout, stderr, err := runPSCExpose(t, args...)
		if err != nil {
			t.Fatalf("psc-expose %v failed: %v (stderr: %s)", args, err, stderr)
		}
		if !strings.Contains(stdout, "Usage:") {
			t.Errorf("psc-expose %v output missing Usage header: %s", args, stdout)
		}
	}
}

func TestPSCExposeValidationErrors(t *testing.T) {
	cases := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{
			name:    "unknown_subcommand",
			args:    []string{"bogus"},
			wantErr: "unknown subcommand",
		},
		{
			name:    "publish_missing_producer_project",
			args:    []string{"publish", "--region", "us-central1", "--accept-all"},
			wantErr: "--producer-project is required",
		},
		{
			name:    "publish_missing_region",
			args:    []string{"publish", "--producer-project", "my-gpu-project", "--accept-all"},
			wantErr: "--region is required",
		},
		{
			name:    "publish_missing_accept_policy",
			args:    []string{"publish", "--producer-project", "my-gpu-project", "--region", "us-central1"},
			wantErr: "specify --accept-projects",
		},
		{
			name:    "publish_conflicting_accept_flags",
			args:    []string{"publish", "--producer-project", "my-gpu-project", "--region", "us-central1", "--accept-projects", "my-app-project", "--accept-all"},
			wantErr: "cannot combine --accept-projects and --accept-all",
		},
		{
			name:    "publish_invalid_connection_limit",
			args:    []string{"publish", "--producer-project", "my-gpu-project", "--region", "us-central1", "--accept-projects", "my-app-project", "--connection-limit", "0"},
			wantErr: "--connection-limit must be a positive integer",
		},
		{
			name:    "publish_invalid_project_uppercase",
			args:    []string{"publish", "--producer-project", "My-GPU-Project", "--region", "us-central1", "--accept-all"},
			wantErr: "invalid project identifier",
		},
		{
			name:    "publish_invalid_project_trailing_hyphen",
			args:    []string{"publish", "--producer-project", "my-gpu-project-", "--region", "us-central1", "--accept-all"},
			wantErr: "invalid project identifier",
		},
		{
			name:    "publish_multiline_accept_projects",
			args:    []string{"publish", "--producer-project", "my-gpu-project", "--region", "us-central1", "--accept-projects", "proj-a\nproj-b"},
			wantErr: "--accept-projects must not contain newlines",
		},
		{
			name:    "publish_trailing_comma_accept_projects",
			args:    []string{"publish", "--producer-project", "my-gpu-project", "--region", "us-central1", "--accept-projects", "proj-a,"},
			wantErr: "--accept-projects must not end with a trailing comma",
		},
		{
			name:    "publish_multiline_selector",
			args:    []string{"publish", "--producer-project", "my-gpu-project", "--region", "us-central1", "--accept-all", "--router-selector", "app=vxpu-router\ntier=gpu"},
			wantErr: "--router-selector must not contain newlines",
		},
		{
			name:    "publish_trailing_comma_selector",
			args:    []string{"publish", "--producer-project", "my-gpu-project", "--region", "us-central1", "--accept-all", "--router-selector", "app=vxpu-router,"},
			wantErr: "--router-selector must not end with a trailing comma",
		},
		{
			name:    "publish_hash_comment_selector",
			args:    []string{"publish", "--producer-project", "my-gpu-project", "--region", "us-central1", "--accept-all", "--router-selector", "#app=vxpu-router"},
			wantErr: "not a valid Kubernetes label key",
		},
		{
			name:    "publish_colon_selector_key",
			args:    []string{"publish", "--producer-project", "my-gpu-project", "--region", "us-central1", "--accept-all", "--router-selector", "a:b=c"},
			wantErr: "not a valid Kubernetes label key",
		},
		{
			name:    "publish_equals_in_selector_value",
			args:    []string{"publish", "--producer-project", "my-gpu-project", "--region", "us-central1", "--accept-all", "--router-selector", "app=foo=bar"},
			wantErr: "not a valid Kubernetes label value",
		},
		{
			name:    "publish_invalid_service_name",
			args:    []string{"publish", "--producer-project", "my-gpu-project", "--region", "us-central1", "--accept-all", "--service-name", "bad_name"},
			wantErr: "--service-name must be a valid DNS label name",
		},
		{
			name:    "publish_invalid_nat_subnet",
			args:    []string{"publish", "--producer-project", "my-gpu-project", "--region", "us-central1", "--accept-all", "--nat-subnet", "Bad_Subnet"},
			wantErr: "--nat-subnet must be a valid GCE resource name",
		},
		{
			name:    "bind_missing_consumer_project",
			args:    []string{"bind", "--region", "us-central1", "--service-attachment", "projects/my-gpu-project/regions/us-central1/serviceAttachments/sa-1"},
			wantErr: "--consumer-project is required",
		},
		{
			name:    "bind_missing_service_attachment",
			args:    []string{"bind", "--consumer-project", "my-app-project", "--region", "us-central1"},
			wantErr: "--service-attachment is required",
		},
		{
			name:    "bind_invalid_service_attachment",
			args:    []string{"bind", "--consumer-project", "my-app-project", "--region", "us-central1", "--service-attachment", "not-a-uri"},
			wantErr: "--service-attachment must match",
		},
		{
			name:    "status_missing_projects",
			args:    []string{"status"},
			wantErr: "specify --producer-project and/or --consumer-project",
		},
		{
			name:    "status_consumer_missing_region",
			args:    []string{"status", "--consumer-project", "my-app-project"},
			wantErr: "--region is required",
		},
		{
			name:    "cleanup_missing_projects",
			args:    []string{"cleanup"},
			wantErr: "specify --consumer-project and/or --producer-project",
		},
		{
			name:    "cleanup_delete_nat_missing_region",
			args:    []string{"cleanup", "--producer-project", "my-gpu-project", "--delete-nat-subnet"},
			wantErr: "--region is required",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, stderr, err := runPSCExpose(t, tc.args...)
			if err == nil {
				t.Fatalf("psc-expose %v succeeded, expected error containing %q", tc.args, tc.wantErr)
			}
			if !strings.Contains(stderr, tc.wantErr) {
				t.Errorf("psc-expose %v stderr = %q, want substring %q", tc.args, stderr, tc.wantErr)
			}
		})
	}
}

func TestPSCExposeDomainScopedProjects(t *testing.T) {
	const (
		producer = "example.com:my-gpu-project"
		consumer = "sub.example.com:my-app-project"
		saURI    = "projects/example.com:my-gpu-project/regions/us-central1/serviceAttachments/gke-router-1"
	)

	cases := [][]string{
		{"publish", "--producer-project", producer, "--region", "us-central1", "--accept-projects", consumer, "--dry-run"},
		{"bind", "--consumer-project", consumer, "--region", "us-central1", "--service-attachment", saURI, "--dry-run"},
		{"status", "--producer-project", producer, "--consumer-project", consumer, "--region", "us-central1", "--dry-run"},
		{"cleanup", "--producer-project", producer, "--consumer-project", consumer, "--region", "us-central1", "--dry-run"},
	}
	for _, args := range cases {
		stdout, stderr, err := runPSCExpose(t, args...)
		if err != nil {
			t.Fatalf("psc-expose %v failed: %v (stderr: %s)", args, err, stderr)
		}
		if !strings.Contains(stdout, "example.com:") {
			t.Errorf("psc-expose %v missing domain-scoped project in output:\n%s", args, stdout)
		}
	}
}

func TestPSCExposePublishDryRunAcceptProjects(t *testing.T) {
	stdout, stderr, err := runPSCExpose(t,
		"publish",
		"--producer-project", "my-gpu-project",
		"--region", "us-central1",
		"--network", "gpu-vpc",
		"--nat-subnet", "custom-psc-nat",
		"--nat-subnet-cidr", "10.251.0.0/24",
		"--namespace", "serving",
		"--router-selector", "app=vxpu-router,tier=gpu",
		"--service-name", "router-ilb",
		"--attachment-name", "router-psc",
		"--accept-projects", "my-app-project,123456789012",
		"--connection-limit", "5",
		"--kubeconfig", "/tmp/test-kubeconfig",
		"--context", "gpu-cluster",
		"--dry-run",
	)
	if err != nil {
		t.Fatalf("publish --dry-run failed: %v (stderr: %s)", err, stderr)
	}

	wantSubstrings := []string{
		"gcloud compute networks subnets create custom-psc-nat --project=my-gpu-project --region=us-central1 --network=gpu-vpc --range=10.251.0.0/24 --purpose=PRIVATE_SERVICE_CONNECT",
		"kubectl --kubeconfig=/tmp/test-kubeconfig --context=gpu-cluster apply -f -",
		`networking.gke.io/load-balancer-type: "Internal"`,
		"name: router-ilb",
		"namespace: serving",
		`app: "vxpu-router"`,
		`tier: "gpu"`,
		"port: 50051",
		"apiVersion: networking.gke.io/v1",
		"kind: ServiceAttachment",
		"name: router-psc",
		"connectionPreference: ACCEPT_MANUAL",
		"- custom-psc-nat",
		"proxyProtocol: false",
		"consumerAllowList:",
		`- project: "my-app-project"`,
		`- project: "123456789012"`,
		"connectionLimit: 5",
		"--consumer-project my-app-project",
	}
	for _, want := range wantSubstrings {
		if !strings.Contains(stdout, want) {
			t.Errorf("publish --dry-run output missing %q; full output:\n%s", want, stdout)
		}
	}
	for _, forbidden := range []string{"port: 8080", "port: 8081"} {
		if strings.Contains(stdout, forbidden) {
			t.Errorf("default publish --dry-run must not expose %q; full output:\n%s", forbidden, stdout)
		}
	}
}

func TestPSCExposePublishDryRunAcceptAllAndManagementOptIn(t *testing.T) {
	stdout, stderr, err := runPSCExpose(t,
		"publish",
		"--producer-project", "my-gpu-project",
		"--region", "us-central1",
		"--accept-all",
		"--expose-management-ui",
		"--dry-run",
	)
	if err != nil {
		t.Fatalf("publish --accept-all --expose-management-ui --dry-run failed: %v (stderr: %s)", err, stderr)
	}

	if !strings.Contains(stdout, "connectionPreference: ACCEPT_AUTOMATIC") {
		t.Errorf("expected ACCEPT_AUTOMATIC in output:\n%s", stdout)
	}
	if strings.Contains(stdout, "consumerAllowList:") {
		t.Errorf("unexpected consumerAllowList with --accept-all:\n%s", stdout)
	}
	if !strings.Contains(stdout, "port: 8081") {
		t.Errorf("expected port 8081 with --expose-management-ui:\n%s", stdout)
	}
	if strings.Contains(stdout, "port: 8080") {
		t.Errorf("blobserver port 8080 must never be exposed:\n%s", stdout)
	}
}

func TestPSCExposeBindDryRun(t *testing.T) {
	const saURI = "projects/my-gpu-project/regions/us-central1/serviceAttachments/gke-router-123"

	t.Run("default_regional", func(t *testing.T) {
		stdout, stderr, err := runPSCExpose(t,
			"bind",
			"--consumer-project", "my-app-project",
			"--region", "us-central1",
			"--service-attachment", saURI,
			"--dry-run",
		)
		if err != nil {
			t.Fatalf("bind --dry-run failed: %v (stderr: %s)", err, stderr)
		}

		wantSubstrings := []string{
			"gcloud compute addresses create vxpu-router-psc-endpoint-ip --project=my-app-project --region=us-central1 --subnet=default --purpose=GCE_ENDPOINT",
			"gcloud compute forwarding-rules create vxpu-router-psc-endpoint --project=my-app-project --region=us-central1 --network=default --address=vxpu-router-psc-endpoint-ip --target-service-attachment=" + saURI,
			"VXPU_SERVER=<endpoint-ip>:50051",
		}
		for _, want := range wantSubstrings {
			if !strings.Contains(stdout, want) {
				t.Errorf("bind --dry-run missing %q; output:\n%s", want, stdout)
			}
		}
		for _, forbidden := range []string{"--allow-psc-global-access", "--load-balancing-scheme", ":8080", ":8081"} {
			if strings.Contains(stdout, forbidden) {
				t.Errorf("bind --dry-run must not contain %q:\n%s", forbidden, stdout)
			}
		}
	})

	t.Run("global_access_custom_names", func(t *testing.T) {
		stdout, stderr, err := runPSCExpose(t,
			"bind",
			"--consumer-project", "my-app-project",
			"--region", "us-central1",
			"--network", "app-vpc",
			"--subnet", "app-subnet",
			"--endpoint-name", "vxpu-ep",
			"--address-name", "vxpu-static-ip",
			"--service-attachment", saURI,
			"--global-access",
			"--dry-run",
		)
		if err != nil {
			t.Fatalf("bind --global-access --dry-run failed: %v (stderr: %s)", err, stderr)
		}

		wantSubstrings := []string{
			"gcloud compute addresses create vxpu-static-ip --project=my-app-project --region=us-central1 --subnet=app-subnet --purpose=GCE_ENDPOINT",
			"gcloud compute forwarding-rules create vxpu-ep --project=my-app-project --region=us-central1 --network=app-vpc --address=vxpu-static-ip --target-service-attachment=" + saURI + " --allow-psc-global-access",
		}
		for _, want := range wantSubstrings {
			if !strings.Contains(stdout, want) {
				t.Errorf("bind --global-access --dry-run missing %q; output:\n%s", want, stdout)
			}
		}
	})
}

func TestPSCExposeStatusDryRun(t *testing.T) {
	stdout, stderr, err := runPSCExpose(t,
		"status",
		"--producer-project", "my-gpu-project",
		"--consumer-project", "my-app-project",
		"--region", "us-central1",
		"--context", "gpu-cluster",
		"--dry-run",
	)
	if err != nil {
		t.Fatalf("status --dry-run failed: %v (stderr: %s)", err, stderr)
	}

	wantSubstrings := []string{
		"kubectl --context=gpu-cluster -n default get service vxpu-router-ilb",
		"kubectl --context=gpu-cluster -n default get serviceattachment vxpu-router-psc",
		"consumerForwardingRules",
		"gcloud compute forwarding-rules describe vxpu-router-psc-endpoint --project=my-app-project --region=us-central1",
		"pscConnectionStatus",
	}
	for _, want := range wantSubstrings {
		if !strings.Contains(stdout, want) {
			t.Errorf("status --dry-run missing %q; output:\n%s", want, stdout)
		}
	}
}

func TestPSCExposeCleanupDryRun(t *testing.T) {
	t.Run("keep_nat_subnet_by_default", func(t *testing.T) {
		stdout, stderr, err := runPSCExpose(t,
			"cleanup",
			"--consumer-project", "my-app-project",
			"--producer-project", "my-gpu-project",
			"--region", "us-central1",
			"--dry-run",
		)
		if err != nil {
			t.Fatalf("cleanup --dry-run failed: %v (stderr: %s)", err, stderr)
		}

		fwdIdx := strings.Index(stdout, "gcloud compute forwarding-rules delete vxpu-router-psc-endpoint --project=my-app-project --region=us-central1 --quiet")
		addrIdx := strings.Index(stdout, "gcloud compute addresses delete vxpu-router-psc-endpoint-ip --project=my-app-project --region=us-central1 --quiet")
		saIdx := strings.Index(stdout, "kubectl -n default delete serviceattachment vxpu-router-psc --ignore-not-found=true")
		svcIdx := strings.Index(stdout, "kubectl -n default delete service vxpu-router-ilb --ignore-not-found=true")
		if fwdIdx < 0 || addrIdx < 0 || saIdx < 0 || svcIdx < 0 {
			t.Fatalf("cleanup --dry-run missing expected deletion commands; output:\n%s", stdout)
		}
		if !(fwdIdx < addrIdx && addrIdx < saIdx && saIdx < svcIdx) {
			t.Errorf("cleanup deletion order wrong (want forwarding-rule -> address -> serviceattachment -> service); output:\n%s", stdout)
		}
		if strings.Contains(stdout, "gcloud compute networks subnets delete") {
			t.Errorf("NAT subnet should not be deleted without --delete-nat-subnet:\n%s", stdout)
		}
	})

	t.Run("delete_nat_subnet", func(t *testing.T) {
		stdout, stderr, err := runPSCExpose(t,
			"cleanup",
			"--producer-project", "my-gpu-project",
			"--region", "us-central1",
			"--delete-nat-subnet",
			"--dry-run",
		)
		if err != nil {
			t.Fatalf("cleanup --delete-nat-subnet --dry-run failed: %v (stderr: %s)", err, stderr)
		}

		want := "gcloud compute networks subnets delete vxpu-psc-nat --project=my-gpu-project --region=us-central1 --quiet"
		if !strings.Contains(stdout, want) {
			t.Errorf("cleanup --delete-nat-subnet --dry-run missing %q; output:\n%s", want, stdout)
		}
	})
}

func TestPSCExposeLiveCleanupErrorDistinction(t *testing.T) {
	t.Run("not_found_succeeds_idempotently", func(t *testing.T) {
		dir := t.TempDir()
		writeStub(t, dir, "gcloud", `
echo "ERROR: (gcloud.compute.$2.describe) Could not fetch resource:" >&2
echo " - The resource 'projects/my-app-project/regions/us-central1/$2/$4' was not found" >&2
exit 1
`)
		stdout, stderr, err := runPSCExposeWithPath(t, dir,
			"cleanup", "--consumer-project", "my-app-project", "--region", "us-central1",
		)
		if err != nil {
			t.Fatalf("cleanup on 404 failed: %v (stderr: %s)", err, stderr)
		}
		if !strings.Contains(stdout, "already absent") {
			t.Errorf("expected 'already absent' in stdout:\n%s", stdout)
		}
	})

	t.Run("non_404_error_fails_without_continuing_to_producer", func(t *testing.T) {
		dir := t.TempDir()
		kubectlMarker := filepath.Join(dir, "kubectl-called")
		writeStub(t, dir, "gcloud", `
echo "ERROR: (gcloud.compute.forwarding-rules.describe) PERMISSION_DENIED: missing compute.forwardingRules.get" >&2
exit 1
`)
		writeStub(t, dir, "kubectl", `touch `+kubectlMarker)

		_, stderr, err := runPSCExposeWithPath(t, dir,
			"cleanup",
			"--consumer-project", "my-app-project",
			"--producer-project", "my-gpu-project",
			"--region", "us-central1",
		)
		if err == nil {
			t.Fatal("cleanup succeeded despite gcloud PERMISSION_DENIED")
		}
		if !strings.Contains(stderr, "PERMISSION_DENIED") {
			t.Errorf("stderr = %q, want PERMISSION_DENIED", stderr)
		}
		if _, statErr := os.Stat(kubectlMarker); statErr == nil {
			t.Error("cleanup proceeded to call kubectl after consumer gcloud failure")
		}
	})
}

func TestPSCExposeLiveBindReuseValidation(t *testing.T) {
	const saURI = "projects/my-gpu-project/regions/us-central1/serviceAttachments/sa-new"

	t.Run("matching_existing_resources_succeed", func(t *testing.T) {
		dir := t.TempDir()
		writeStub(t, dir, "gcloud", `
case "$2:$3" in
  addresses:describe)
    echo "GCE_ENDPOINT|https://www.googleapis.com/compute/v1/projects/my-app-project/regions/us-central1/subnetworks/default"
    ;;
  forwarding-rules:describe)
    if [[ "$*" == *"IPAddress"* ]]; then
      echo "10.128.0.42|ACCEPTED"
    else
      echo "https://www.googleapis.com/compute/v1/`+saURI+`|True|https://www.googleapis.com/compute/v1/projects/my-app-project/global/networks/default"
    fi
    ;;
  *)
    echo "unexpected gcloud call: $*" >&2
    exit 1
    ;;
esac
`)
		stdout, stderr, err := runPSCExposeWithPath(t, dir,
			"bind",
			"--consumer-project", "my-app-project",
			"--region", "us-central1",
			"--service-attachment", saURI,
			"--global-access",
		)
		if err != nil {
			t.Fatalf("bind with matching existing resources failed: %v (stderr: %s)", err, stderr)
		}
		if !strings.Contains(stdout, "export VXPU_SERVER=10.128.0.42:50051") {
			t.Errorf("expected VXPU_SERVER in output:\n%s", stdout)
		}
		if strings.Contains(stdout, ":8080") || strings.Contains(stdout, ":8081") {
			t.Errorf("bind output must not advertise 8080 or 8081:\n%s", stdout)
		}
	})

	t.Run("mismatched_target_fails", func(t *testing.T) {
		dir := t.TempDir()
		writeStub(t, dir, "gcloud", `
case "$2:$3" in
  addresses:describe)
    echo "GCE_ENDPOINT|https://www.googleapis.com/compute/v1/projects/my-app-project/regions/us-central1/subnetworks/default"
    ;;
  forwarding-rules:describe)
    echo "https://www.googleapis.com/compute/v1/projects/my-gpu-project/regions/us-central1/serviceAttachments/sa-old||https://www.googleapis.com/compute/v1/projects/my-app-project/global/networks/default"
    ;;
esac
`)
		_, stderr, err := runPSCExposeWithPath(t, dir,
			"bind", "--consumer-project", "my-app-project", "--region", "us-central1", "--service-attachment", saURI,
		)
		if err == nil || !strings.Contains(stderr, "targeting") {
			t.Fatalf("expected target mismatch error, got err=%v stderr=%q", err, stderr)
		}
	})

	t.Run("mismatched_global_access_fails", func(t *testing.T) {
		dir := t.TempDir()
		writeStub(t, dir, "gcloud", `
case "$2:$3" in
  addresses:describe)
    echo "GCE_ENDPOINT|https://www.googleapis.com/compute/v1/projects/my-app-project/regions/us-central1/subnetworks/default"
    ;;
  forwarding-rules:describe)
    echo "https://www.googleapis.com/compute/v1/`+saURI+`||https://www.googleapis.com/compute/v1/projects/my-app-project/global/networks/default"
    ;;
esac
`)
		_, stderr, err := runPSCExposeWithPath(t, dir,
			"bind", "--consumer-project", "my-app-project", "--region", "us-central1", "--service-attachment", saURI, "--global-access",
		)
		if err == nil || !strings.Contains(stderr, "allowPscGlobalAccess=false, expected true") {
			t.Fatalf("expected allowPscGlobalAccess mismatch error, got err=%v stderr=%q", err, stderr)
		}
	})

	t.Run("mismatched_address_subnet_fails", func(t *testing.T) {
		dir := t.TempDir()
		writeStub(t, dir, "gcloud", `
echo "GCE_ENDPOINT|https://www.googleapis.com/compute/v1/projects/my-app-project/regions/us-central1/subnetworks/other-subnet"
`)
		_, stderr, err := runPSCExposeWithPath(t, dir,
			"bind", "--consumer-project", "my-app-project", "--region", "us-central1", "--subnet", "app-subnet", "--service-attachment", saURI,
		)
		if err == nil || !strings.Contains(stderr, "in subnet") {
			t.Fatalf("expected subnet mismatch error, got err=%v stderr=%q", err, stderr)
		}
	})
}

func TestPSCExposeLivePublishAndStatusErrors(t *testing.T) {
	t.Run("publish_rejects_nat_subnet_on_wrong_network", func(t *testing.T) {
		dir := t.TempDir()
		writeStub(t, dir, "gcloud", `
echo "PRIVATE_SERVICE_CONNECT|https://www.googleapis.com/compute/v1/projects/my-gpu-project/global/networks/other-vpc"
`)
		writeStub(t, dir, "kubectl", `exit 0`)

		_, stderr, err := runPSCExposeWithPath(t, dir,
			"publish", "--producer-project", "my-gpu-project", "--region", "us-central1", "--network", "gpu-vpc", "--accept-all",
		)
		if err == nil || !strings.Contains(stderr, "on network") {
			t.Fatalf("expected NAT subnet network mismatch error, got err=%v stderr=%q", err, stderr)
		}
	})

	t.Run("status_propagates_non_404_kubectl_error", func(t *testing.T) {
		dir := t.TempDir()
		writeStub(t, dir, "kubectl", `
echo "Unable to connect to the server: dial tcp 127.0.0.1:6443: connect: connection refused" >&2
exit 1
`)
		_, stderr, err := runPSCExposeWithPath(t, dir,
			"status", "--producer-project", "my-gpu-project",
		)
		if err == nil || !strings.Contains(stderr, "connection refused") {
			t.Fatalf("expected kubectl error propagation, got err=%v stderr=%q", err, stderr)
		}
	})

	t.Run("status_reports_not_found_on_404", func(t *testing.T) {
		dir := t.TempDir()
		writeStub(t, dir, "kubectl", `
echo 'Error from server (NotFound): resource not found' >&2
exit 1
`)
		writeStub(t, dir, "gcloud", `
echo "ERROR: The resource 'projects/my-app-project/regions/us-central1/forwardingRules/vxpu-router-psc-endpoint' was not found" >&2
exit 1
`)
		stdout, stderr, err := runPSCExposeWithPath(t, dir,
			"status", "--producer-project", "my-gpu-project", "--consumer-project", "my-app-project", "--region", "us-central1",
		)
		if err != nil {
			t.Fatalf("status on 404 failed: %v (stderr: %s)", err, stderr)
		}
		if strings.Count(stdout, "<not found>") != 3 {
			t.Errorf("expected 3 '<not found>' markers in stdout:\n%s", stdout)
		}
	})
}
