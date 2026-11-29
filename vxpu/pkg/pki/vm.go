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
	"cmp"
	"context"
	"crypto/x509"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"

	"github.com/gke-labs/generation-ai/vxpu/pkg/fileutil"
)

// ValidateVMName reports an error if vmName is not a safe single SPIFFE path segment.
func ValidateVMName(vmName string) error {
	if vmName == "" || vmName == "." || vmName == ".." {
		return fmt.Errorf("invalid VM name %q", vmName)
	}
	for i := 0; i < len(vmName); i++ {
		c := vmName[i]
		ok := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.'
		if !ok {
			return fmt.Errorf("invalid VM name %q: unsupported character %q", vmName, c)
		}
	}
	return nil
}

// VMSPIFFEID returns the SPIFFE URI for a VM agent in the given trust domain and namespace.
func VMSPIFFEID(trustDomain, namespace, vmName string) string {
	return fmt.Sprintf("spiffe://%s/ns/%s/vm/%s", trustDomain, namespace, vmName)
}

// ReadCAFromDir loads and validates an existing CA certificate and private key from caDir.
func ReadCAFromDir(caDir string) (*KeyPair, error) {
	if caDir == "" {
		return nil, fmt.Errorf("CA directory must not be empty")
	}
	certPath := filepath.Join(caDir, "ca.crt")
	keyPath := filepath.Join(caDir, "ca.key")
	certPEM, err := os.ReadFile(certPath)
	if err != nil {
		return nil, fmt.Errorf("reading %s: %w", certPath, err)
	}
	keyPEM, err := os.ReadFile(keyPath)
	if err != nil {
		return nil, fmt.Errorf("reading %s: %w", keyPath, err)
	}
	ca, err := ParseKeyPair(certPEM, keyPEM)
	if err != nil {
		return nil, fmt.Errorf("parsing CA in %s: %w", caDir, err)
	}
	if !ca.Cert.IsCA || time.Now().UTC().After(ca.Cert.NotAfter) {
		return nil, fmt.Errorf("CA in %s is not a valid unexpired CA", caDir)
	}
	return ca, nil
}

// ReadCAFromK8s loads and validates the existing vxpu-ca Secret from caNamespace.
func ReadCAFromK8s(ctx context.Context, client kubernetes.Interface, caNamespace string) (*KeyPair, error) {
	caNamespace = cmp.Or(caNamespace, DefaultCANamespace)
	sec, err := client.CoreV1().Secrets(caNamespace).Get(ctx, CASecretName, metav1.GetOptions{})
	if err != nil {
		return nil, fmt.Errorf("getting Secret %s/%s: %w", caNamespace, CASecretName, err)
	}
	ca, err := ParseKeyPair(sec.Data["ca.crt"], sec.Data["ca.key"])
	if err != nil {
		return nil, fmt.Errorf("parsing Secret %s/%s: %w", caNamespace, CASecretName, err)
	}
	if !ca.Cert.IsCA || time.Now().UTC().After(ca.Cert.NotAfter) {
		return nil, fmt.Errorf("Secret %s/%s is not a valid unexpired CA", caNamespace, CASecretName)
	}
	return ca, nil
}

// MintVMLeaf signs a per-VM ServerAuth leaf certificate with SPIFFE URI
// spiffe://<trust-domain>/ns/<workload-namespace>/vm/<vmName>.
func MintVMLeaf(ctx context.Context, ca *KeyPair, vmName string, opts Options) (*KeyPair, error) {
	if ca == nil || ca.Cert == nil || ca.Key == nil {
		return nil, fmt.Errorf("CA key pair must not be nil")
	}
	if err := ValidateVMName(vmName); err != nil {
		return nil, err
	}
	opts = opts.withDefaults()
	leaf, err := MintLeaf(ca, VMSPIFFEID(opts.TrustDomain, opts.WorkloadNamespace, vmName), x509.ExtKeyUsageServerAuth, opts.LeafTTL)
	if err != nil {
		return nil, err
	}
	logCert(ctx, "vm/"+vmName, leaf.Cert, "minted", "")
	return leaf, nil
}

// WriteVMBundleDir writes ca.crt, tls.crt, and tls.key atomically into dir with mode 0600.
func WriteVMBundleDir(dir string, caCertPEM []byte, leaf *KeyPair) error {
	if dir == "" {
		return fmt.Errorf("output directory must not be empty")
	}
	if leaf == nil {
		return fmt.Errorf("leaf key pair must not be nil")
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("creating directory %s: %w", dir, err)
	}
	for _, f := range vmBundleFiles(caCertPEM, leaf) {
		if err := fileutil.WriteAtomic(filepath.Join(dir, f.name), f.data, 0o600); err != nil {
			return err
		}
	}
	return nil
}

// WriteVMBundleTar writes ca.crt, tls.crt, and tls.key as a mode-0600 tar archive to w.
func WriteVMBundleTar(w io.Writer, caCertPEM []byte, leaf *KeyPair) error {
	if leaf == nil {
		return fmt.Errorf("leaf key pair must not be nil")
	}
	tw := tar.NewWriter(w)
	now := time.Now().UTC().Truncate(time.Second)
	for _, f := range vmBundleFiles(caCertPEM, leaf) {
		hdr := &tar.Header{
			Name:     f.name,
			Mode:     0o600,
			Size:     int64(len(f.data)),
			ModTime:  now,
			Typeflag: tar.TypeReg,
		}
		if err := tw.WriteHeader(hdr); err != nil {
			return fmt.Errorf("writing tar header for %s: %w", f.name, err)
		}
		if _, err := tw.Write(f.data); err != nil {
			return fmt.Errorf("writing tar entry %s: %w", f.name, err)
		}
	}
	if err := tw.Close(); err != nil {
		return fmt.Errorf("closing tar archive: %w", err)
	}
	return nil
}

type bundleFile struct {
	// name is the filename written inside the TLS directory or tar archive.
	name string
	// data is the PEM payload for the file.
	data []byte
}

func vmBundleFiles(caCertPEM []byte, leaf *KeyPair) []bundleFile {
	return []bundleFile{
		{name: "ca.crt", data: caCertPEM},
		{name: "tls.crt", data: leaf.CertPEM},
		{name: "tls.key", data: leaf.KeyPEM},
	}
}
