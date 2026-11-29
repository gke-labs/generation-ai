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
	"crypto/x509"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gke-labs/generation-ai/vxpu/pkg/pki"
)

func TestRunOutDir(t *testing.T) {
	// Setting KUBECONFIG to a nonexistent file verifies --out-dir never touches Kubernetes.
	t.Setenv("KUBECONFIG", filepath.Join(t.TempDir(), "does-not-exist"))
	outDir := filepath.Join(t.TempDir(), "tls")

	if err := run(t.Context(), []string{"--out-dir", outDir}, io.Discard); err != nil {
		t.Fatalf("first run --out-dir: %v", err)
	}

	caCertPEM, err := os.ReadFile(filepath.Join(outDir, "ca/ca.crt"))
	if err != nil {
		t.Fatalf("reading ca.crt: %v", err)
	}
	caKeyPEM, err := os.ReadFile(filepath.Join(outDir, "ca/ca.key"))
	if err != nil {
		t.Fatalf("reading ca.key: %v", err)
	}
	ca, err := pki.ParseKeyPair(caCertPEM, caKeyPEM)
	if err != nil {
		t.Fatalf("parsing CA: %v", err)
	}

	coordCertPEM, err := os.ReadFile(filepath.Join(outDir, "coordinator/tls.crt"))
	if err != nil {
		t.Fatalf("reading coordinator/tls.crt: %v", err)
	}
	coordKeyPEM, err := os.ReadFile(filepath.Join(outDir, "coordinator/tls.key"))
	if err != nil {
		t.Fatalf("reading coordinator/tls.key: %v", err)
	}
	if _, err := pki.VerifyLeaf(ca.Cert, coordCertPEM, coordKeyPEM,
		pki.CoordinatorSPIFFEID(pki.DefaultTrustDomain, pki.DefaultWorkloadNamespace),
		x509.ExtKeyUsageClientAuth, time.Now().UTC()); err != nil {
		t.Fatalf("verifying coordinator leaf: %v", err)
	}

	if err := run(t.Context(), []string{"--out-dir", outDir}, io.Discard); err != nil {
		t.Fatalf("second run --out-dir: %v", err)
	}
	coordCertPEM2, err := os.ReadFile(filepath.Join(outDir, "coordinator/tls.crt"))
	if err != nil {
		t.Fatalf("reading coordinator/tls.crt after second run: %v", err)
	}
	if !bytes.Equal(coordCertPEM, coordCertPEM2) {
		t.Errorf("second run changed coordinator/tls.crt")
	}
}

func TestRunMintVMFromCADir(t *testing.T) {
	t.Setenv("KUBECONFIG", filepath.Join(t.TempDir(), "does-not-exist"))
	pkiDir := filepath.Join(t.TempDir(), "pki")
	if err := run(t.Context(), []string{"--out-dir", pkiDir}, io.Discard); err != nil {
		t.Fatalf("bootstrapping local CA: %v", err)
	}
	ca, err := pki.ReadCAFromDir(filepath.Join(pkiDir, "ca"))
	if err != nil {
		t.Fatalf("ReadCAFromDir: %v", err)
	}

	// 1. Mint per-VM bundle into a directory with 0600 permissions.
	vmDir := filepath.Join(t.TempDir(), "vm-tls")
	if err := run(t.Context(), []string{"--vm", "vxpu-dev", "--ca-dir", filepath.Join(pkiDir, "ca"), "--out-dir", vmDir}, io.Discard); err != nil {
		t.Fatalf("run --vm --out-dir: %v", err)
	}
	for _, name := range []string{"ca.crt", "tls.crt", "tls.key"} {
		info, err := os.Stat(filepath.Join(vmDir, name))
		if err != nil {
			t.Fatalf("stat %s: %v", name, err)
		}
		if got := info.Mode().Perm(); got != 0o600 {
			t.Errorf("%s perm = %#o, want 0600", name, got)
		}
	}
	certPEM, err := os.ReadFile(filepath.Join(vmDir, "tls.crt"))
	if err != nil {
		t.Fatalf("reading tls.crt: %v", err)
	}
	keyPEM, err := os.ReadFile(filepath.Join(vmDir, "tls.key"))
	if err != nil {
		t.Fatalf("reading tls.key: %v", err)
	}
	if _, err := pki.VerifyLeaf(ca.Cert, certPEM, keyPEM,
		"spiffe://cluster.local/ns/default/vm/vxpu-dev", x509.ExtKeyUsageServerAuth, time.Now().UTC()); err != nil {
		t.Fatalf("verifying minted VM leaf: %v", err)
	}

	// 2. Mint per-VM bundle as a tar stream to stdout.
	var tarBuf bytes.Buffer
	if err := run(t.Context(), []string{"--vm", "gpu-vm-9", "--ca-dir", filepath.Join(pkiDir, "ca"), "--out-tar"}, &tarBuf); err != nil {
		t.Fatalf("run --vm --out-tar: %v", err)
	}
	entries := map[string][]byte{}
	tr := tar.NewReader(&tarBuf)
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatalf("reading tar header: %v", err)
		}
		if hdr.Mode != 0o600 {
			t.Errorf("tar entry %s mode = %#o, want 0600", hdr.Name, hdr.Mode)
		}
		data, err := io.ReadAll(tr)
		if err != nil {
			t.Fatalf("reading tar entry %s: %v", hdr.Name, err)
		}
		entries[hdr.Name] = data
	}
	if !bytes.Equal(entries["ca.crt"], ca.CertPEM) {
		t.Errorf("tar ca.crt does not match CA")
	}
	if _, err := pki.VerifyLeaf(ca.Cert, entries["tls.crt"], entries["tls.key"],
		"spiffe://cluster.local/ns/default/vm/gpu-vm-9", x509.ExtKeyUsageServerAuth, time.Now().UTC()); err != nil {
		t.Fatalf("verifying tar VM leaf: %v", err)
	}
}

func TestRunRejectsInvalidFlagCombinations(t *testing.T) {
	t.Setenv("KUBECONFIG", filepath.Join(t.TempDir(), "does-not-exist"))

	for _, args := range [][]string{
		{"--out-dir", ""},
		{"--out-dir="},
	} {
		err := run(t.Context(), args, io.Discard)
		if err == nil {
			t.Errorf("run(%v): expected error for empty --out-dir", args)
		} else if !strings.Contains(err.Error(), "output directory must not be empty") {
			t.Errorf("run(%v): got %q, want empty output directory error (must not fall through to Kubernetes)", args, err)
		}
	}

	if err := run(t.Context(), []string{"--out-dir", "", "--kubeconfig", "/tmp/kc"}, io.Discard); err == nil || !strings.Contains(err.Error(), "cannot be used together") {
		t.Errorf("expected conflicting-flags error for empty --out-dir with --kubeconfig, got %v", err)
	}
	if err := run(t.Context(), []string{"--out-dir", t.TempDir(), "--kubeconfig", "/tmp/kc"}, io.Discard); err == nil {
		t.Errorf("expected error when both --out-dir and --kubeconfig are set")
	}
	if err := run(t.Context(), []string{"unexpected-arg"}, io.Discard); err == nil {
		t.Errorf("expected error for unexpected positional argument")
	}
	for _, args := range [][]string{
		{"--vm", ""},
		{"--vm", "../escape", "--out-tar"},
		{"--vm", "vxpu-dev"},
		{"--vm", "vxpu-dev", "--out-dir", t.TempDir(), "--out-tar"},
		{"--vm", "vxpu-dev", "--out-dir", ""},
		{"--vm", "vxpu-dev", "--ca-dir", t.TempDir(), "--kubeconfig", "/tmp/kc", "--out-tar"},
		{"--ca-dir", t.TempDir()},
		{"--out-tar"},
	} {
		if err := run(t.Context(), args, io.Discard); err == nil {
			t.Errorf("run(%v): expected error for invalid VM flag combination", args)
		}
	}
}
