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

// vxpu-pki-init mints the vXPU mutual TLS certificate authority and the
// coordinator and agent SPIFFE certificates. By default it runs as a
// Kubernetes Job that reconciles Secrets and ConfigMaps. With --out-dir, it
// writes the certificates to a local directory for a single machine with no
// cluster. With --vm, it mints a per-VM agent leaf certificate from an existing
// CA and writes ca.crt, tls.crt, and tls.key (mode 0600) to --out-dir or as a
// tar archive on stdout with --out-tar.
package main

import (
	"cmp"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"
	"k8s.io/klog/v2"

	"github.com/gke-labs/generation-ai/vxpu/pkg/pki"
)

func main() {
	ctx := context.Background()
	if err := run(ctx, os.Args[1:], os.Stdout); err != nil {
		klog.FromContext(ctx).Error(err, "vxpu-pki-init failed")
		klog.Flush()
		os.Exit(1)
	}
	klog.Flush()
}

func run(ctx context.Context, args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("vxpu-pki-init", flag.ContinueOnError)
	klog.InitFlags(fs)

	var opts pki.Options
	fs.StringVar(&opts.CANamespace, "ca-namespace", pki.DefaultCANamespace, "Kubernetes namespace holding the vxpu-ca Secret")
	fs.StringVar(&opts.WorkloadNamespace, "workload-namespace", pki.DefaultWorkloadNamespace, "Kubernetes namespace holding the CA bundle and workload Secrets")
	fs.StringVar(&opts.TrustDomain, "trust-domain", pki.DefaultTrustDomain, "SPIFFE trust domain for leaf certificates")
	fs.DurationVar(&opts.CATTL, "ca-ttl", pki.DefaultCATTL, "lifetime of a newly minted CA certificate")
	fs.DurationVar(&opts.LeafTTL, "leaf-ttl", pki.DefaultLeafTTL, "lifetime of newly minted leaf certificates")
	outDir := fs.String("out-dir", "", "write certificates to this local directory (CA, coordinator, and agent without --vm; VM bundle with --vm)")
	outTar := fs.Bool("out-tar", false, "write a per-VM certificate bundle (ca.crt, tls.crt, tls.key) as a tar stream to stdout (requires --vm)")
	vmName := fs.String("vm", "", "mint a per-VM agent leaf certificate for this VM name from an existing CA")
	caDir := fs.String("ca-dir", "", "directory containing existing ca.crt and ca.key for --vm (such as <out-dir>/ca)")
	kubeconfig := fs.String("kubeconfig", "", "path to a kubeconfig file (uses in-cluster config when empty)")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("unexpected arguments: %v", fs.Args())
	}

	setFlags := map[string]bool{}
	fs.Visit(func(f *flag.Flag) {
		setFlags[f.Name] = true
	})

	if setFlags["vm"] {
		return runMintVM(ctx, *vmName, *caDir, *outDir, *kubeconfig, setFlags["ca-dir"], setFlags["out-dir"], *outTar, opts, stdout)
	}
	if setFlags["ca-dir"] {
		return fmt.Errorf("--ca-dir requires --vm")
	}
	if *outTar {
		return fmt.Errorf("--out-tar requires --vm")
	}

	if setFlags["out-dir"] {
		if *kubeconfig != "" {
			return fmt.Errorf("--out-dir and --kubeconfig cannot be used together")
		}
		return pki.EnsureDir(ctx, *outDir, opts)
	}

	client, err := newK8sClient(*kubeconfig)
	if err != nil {
		return err
	}
	return pki.EnsureK8s(ctx, client, opts)
}

func runMintVM(ctx context.Context, vmName, caDir, outDir, kubeconfig string, caDirSet, outDirSet, outTar bool, opts pki.Options, stdout io.Writer) error {
	if err := pki.ValidateVMName(vmName); err != nil {
		return err
	}
	if outDirSet && outTar {
		return fmt.Errorf("--out-dir and --out-tar cannot be used together")
	}
	if !outDirSet && !outTar {
		return fmt.Errorf("--vm requires --out-dir or --out-tar")
	}
	if outDirSet && outDir == "" {
		return fmt.Errorf("output directory must not be empty")
	}

	var ca *pki.KeyPair
	var err error
	if caDirSet {
		if kubeconfig != "" {
			return fmt.Errorf("--ca-dir and --kubeconfig cannot be used together")
		}
		ca, err = pki.ReadCAFromDir(caDir)
	} else {
		var client kubernetes.Interface
		client, err = newK8sClient(kubeconfig)
		if err != nil {
			return err
		}
		ca, err = pki.ReadCAFromK8s(ctx, client, opts.CANamespace)
	}
	if err != nil {
		return err
	}

	leaf, err := pki.MintVMLeaf(ctx, ca, vmName, opts)
	if err != nil {
		return err
	}
	if outTar {
		return pki.WriteVMBundleTar(stdout, ca.CertPEM, leaf)
	}
	return pki.WriteVMBundleDir(outDir, ca.CertPEM, leaf)
}

func newK8sClient(kubeconfig string) (kubernetes.Interface, error) {
	cfg, err := loadRestConfig(kubeconfig)
	if err != nil {
		return nil, err
	}
	client, err := kubernetes.NewForConfig(cfg)
	if err != nil {
		return nil, fmt.Errorf("creating Kubernetes client: %w", err)
	}
	return client, nil
}

func loadRestConfig(kubeconfig string) (*rest.Config, error) {
	if kc := cmp.Or(kubeconfig, os.Getenv("KUBECONFIG")); kc != "" {
		return clientcmd.BuildConfigFromFlags("", kc)
	}
	return rest.InClusterConfig()
}
