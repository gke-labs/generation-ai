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

package pki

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

	"k8s.io/client-go/kubernetes/fake"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/textlogger"
)

func TestMintVMLeafFromK8sAndDir(t *testing.T) {
	client := fake.NewClientset()
	if err := EnsureK8s(t.Context(), client, Options{}); err != nil {
		t.Fatalf("EnsureK8s: %v", err)
	}

	ca, err := ReadCAFromK8s(t.Context(), client, DefaultCANamespace)
	if err != nil {
		t.Fatalf("ReadCAFromK8s: %v", err)
	}

	var logBuf bytes.Buffer
	ctx := klog.NewContext(t.Context(), textlogger.NewLogger(textlogger.NewConfig(textlogger.Output(&logBuf))))

	leaf, err := MintVMLeaf(ctx, ca, "gpu-vm-01", Options{})
	if err != nil {
		t.Fatalf("MintVMLeaf: %v", err)
	}
	wantID := "spiffe://cluster.local/ns/default/vm/gpu-vm-01"
	verifyLeafStrict(t, ca.Cert, leaf.CertPEM, leaf.KeyPEM, wantID, x509.ExtKeyUsageServerAuth)

	if _, err := VerifyLeaf(ca.Cert, leaf.CertPEM, leaf.KeyPEM,
		"spiffe://cluster.local/ns/default/vm/gpu-vm-02", x509.ExtKeyUsageServerAuth, time.Now().UTC()); err == nil {
		t.Errorf("VerifyLeaf accepted wrong VM name")
	}
	if _, err := VerifyLeaf(ca.Cert, leaf.CertPEM, leaf.KeyPEM,
		wantID, x509.ExtKeyUsageClientAuth, time.Now().UTC()); err == nil {
		t.Errorf("VerifyLeaf accepted ClientAuth EKU for ServerAuth VM leaf")
	}
	if strings.Contains(logBuf.String(), "PRIVATE KEY") {
		t.Errorf("MintVMLeaf logged private key material")
	}
	if !strings.Contains(logBuf.String(), wantID) {
		t.Errorf("MintVMLeaf log missing SPIFFE ID %s: %s", wantID, logBuf.String())
	}

	// Mint from a local CA directory created by EnsureDir.
	pkiDir := t.TempDir()
	if err := EnsureDir(t.Context(), pkiDir, Options{TrustDomain: "example.org", WorkloadNamespace: "prod"}); err != nil {
		t.Fatalf("EnsureDir: %v", err)
	}
	dirCA, err := ReadCAFromDir(filepath.Join(pkiDir, "ca"))
	if err != nil {
		t.Fatalf("ReadCAFromDir: %v", err)
	}
	dirLeaf, err := MintVMLeaf(ctx, dirCA, "dev-vm-02", Options{TrustDomain: "example.org", WorkloadNamespace: "prod"})
	if err != nil {
		t.Fatalf("MintVMLeaf(dirCA): %v", err)
	}
	verifyLeafStrict(t, dirCA.Cert, dirLeaf.CertPEM, dirLeaf.KeyPEM,
		"spiffe://example.org/ns/prod/vm/dev-vm-02", x509.ExtKeyUsageServerAuth)

	// WriteVMBundleDir writes all three files with mode 0600 and no ca.key.
	bundleDir := filepath.Join(t.TempDir(), "vm-tls")
	if err := WriteVMBundleDir(bundleDir, dirCA.CertPEM, dirLeaf); err != nil {
		t.Fatalf("WriteVMBundleDir: %v", err)
	}
	for _, name := range []string{"ca.crt", "tls.crt", "tls.key"} {
		info, err := os.Stat(filepath.Join(bundleDir, name))
		if err != nil {
			t.Fatalf("stat %s: %v", name, err)
		}
		if got := info.Mode().Perm(); got != 0o600 {
			t.Errorf("%s perm = %#o, want 0600", name, got)
		}
	}
	if _, err := os.Stat(filepath.Join(bundleDir, "ca.key")); !os.IsNotExist(err) {
		t.Errorf("VM bundle dir must not contain ca.key")
	}

	// WriteVMBundleTar writes ca.crt, tls.crt, and tls.key with mode 0600.
	var tarBuf bytes.Buffer
	if err := WriteVMBundleTar(&tarBuf, dirCA.CertPEM, dirLeaf); err != nil {
		t.Fatalf("WriteVMBundleTar: %v", err)
	}
	gotEntries := map[string][]byte{}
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
		gotEntries[hdr.Name] = data
	}
	if len(gotEntries) != 3 {
		t.Fatalf("tar entry count = %d, want 3", len(gotEntries))
	}
	if !bytes.Equal(gotEntries["ca.crt"], dirCA.CertPEM) ||
		!bytes.Equal(gotEntries["tls.crt"], dirLeaf.CertPEM) ||
		!bytes.Equal(gotEntries["tls.key"], dirLeaf.KeyPEM) {
		t.Errorf("tar entry contents do not match minted VM bundle")
	}
}

func TestMintVMLeafValidationErrors(t *testing.T) {
	ca, err := MintCA(time.Hour)
	if err != nil {
		t.Fatalf("MintCA: %v", err)
	}
	for _, bad := range []string{"", ".", "..", "a/b", "vm name", "vm?x=1", "vm#frag"} {
		if _, err := MintVMLeaf(t.Context(), ca, bad, Options{}); err == nil {
			t.Errorf("MintVMLeaf accepted invalid VM name %q", bad)
		}
	}
	if _, err := ReadCAFromDir(filepath.Join(t.TempDir(), "missing")); err == nil {
		t.Errorf("ReadCAFromDir accepted missing directory")
	}
	if _, err := ReadCAFromK8s(t.Context(), fake.NewClientset(), DefaultCANamespace); err == nil {
		t.Errorf("ReadCAFromK8s accepted missing vxpu-ca Secret")
	}
}
