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

package e2e

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/status"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/mtls"
	"github.com/gke-labs/generation-ai/vxpu/pkg/pki"
)

// testPKIInit exercises the vxpu-pki-init Job in kind: minting the CA and
// coordinator/agent certificates, verifying chains, SPIFFE identities, EKUs,
// CA key isolation from router and executor service accounts, non-secret logs,
// idempotency with deleted-leaf recreation, and consistency after CA replacement.
func testPKIInit(t *testing.T, h *Harness, vxpuRoot string) {
	manifestPath := filepath.Join(vxpuRoot, "k8s/pki-init.yaml")
	rawManifest, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatalf("reading %s: %v", manifestPath, err)
	}
	manifest := strings.ReplaceAll(string(rawManifest), "image: vxpu-pki-init:latest", "image: vxpu-pki-init:e2e")
	manifest = strings.ReplaceAll(manifest, "imagePullPolicy: IfNotPresent", "imagePullPolicy: Never")

	// Clean any Job left over from a previous run on a reused cluster.
	_ = exec.Command("kubectl", "delete", "job", "vxpu-pki-init", "-n", pki.DefaultCANamespace, "--ignore-not-found=true", "--wait=true").Run()

	// Run 1: apply the manifest and wait for the Job to finish.
	h.KubectlApplyContent("vxpu-pki-init-run1", manifest)
	waitForJobComplete(t, h, "vxpu-pki-init", pki.DefaultCANamespace)

	logs1 := jobLogs(t, "vxpu-pki-init", pki.DefaultCANamespace)
	t.Logf("vxpu-pki-init run 1 logs: %s", logs1)

	caData1 := getSecretData(t, pki.DefaultCANamespace, pki.CASecretName)
	bundleData1 := getConfigMapData(t, pki.DefaultWorkloadNamespace, pki.CABundleConfigMapName)
	coordData1 := getSecretData(t, pki.DefaultWorkloadNamespace, pki.CoordinatorSecretName)
	agentData1 := getSecretData(t, pki.DefaultWorkloadNamespace, pki.AgentSecretName)

	if len(bundleData1) != 1 || bundleData1["ca.crt"] != string(caData1["ca.crt"]) {
		t.Fatalf("vxpu-ca-bundle must contain only ca.crt matching vxpu-ca, got keys=%v", mapKeys(bundleData1))
	}
	if strings.Contains(bundleData1["ca.crt"], "PRIVATE KEY") {
		t.Fatalf("vxpu-ca-bundle contains private key material")
	}

	caCert := checkCACert(t, caData1["ca.crt"], caData1["ca.key"])
	coordCert := checkLeafCert(t, caCert, coordData1["tls.crt"], coordData1["tls.key"],
		"spiffe://cluster.local/ns/default/sa/vxpu-router", x509.ExtKeyUsageClientAuth)
	agentCert := checkLeafCert(t, caCert, agentData1["tls.crt"], agentData1["tls.key"],
		"spiffe://cluster.local/ns/default/sa/vxpu-agent", x509.ExtKeyUsageServerAuth)
	checkPKILogs(t, logs1, caCert, coordCert, agentCert)

	// Confirm the CA private key lives in a separate namespace that workloads cannot
	// mount Secrets from, and that neither the router nor executor service accounts
	// can read vxpu-ca through Kubernetes RBAC.
	if pki.DefaultCANamespace == pki.DefaultWorkloadNamespace {
		t.Fatalf("CA namespace must differ from workload namespace")
	}
	for _, sa := range []string{
		"system:serviceaccount:default:vxpu-router",
		"system:serviceaccount:default:vxpu-agent",
		"system:serviceaccount:default:default",
	} {
		if canReadCASecret(t, sa) {
			t.Errorf("%s can read secret/%s in %s; expected RBAC denial", sa, pki.CASecretName, pki.DefaultCANamespace)
		}
	}
	if !canReadCASecret(t, "system:serviceaccount:vxpu-pki:vxpu-pki-init") {
		t.Errorf("vxpu-pki-init service account cannot read secret/%s in %s", pki.CASecretName, pki.DefaultCANamespace)
	}

	// Run 2: delete one leaf Secret and re-run; existing certs stay unchanged, deleted leaf is re-created.
	h.RunCommand("kubectl", "delete", "secret", pki.AgentSecretName, "-n", pki.DefaultWorkloadNamespace)
	h.RunCommand("kubectl", "delete", "job", "vxpu-pki-init", "-n", pki.DefaultCANamespace, "--wait=true")
	h.KubectlApplyContent("vxpu-pki-init-run2", manifest)
	waitForJobComplete(t, h, "vxpu-pki-init", pki.DefaultCANamespace)

	logs2 := jobLogs(t, "vxpu-pki-init", pki.DefaultCANamespace)
	t.Logf("vxpu-pki-init run 2 logs: %s", logs2)

	caData2 := getSecretData(t, pki.DefaultCANamespace, pki.CASecretName)
	bundleData2 := getConfigMapData(t, pki.DefaultWorkloadNamespace, pki.CABundleConfigMapName)
	coordData2 := getSecretData(t, pki.DefaultWorkloadNamespace, pki.CoordinatorSecretName)
	agentData2 := getSecretData(t, pki.DefaultWorkloadNamespace, pki.AgentSecretName)

	if !bytes.Equal(caData1["ca.crt"], caData2["ca.crt"]) || !bytes.Equal(caData1["ca.key"], caData2["ca.key"]) {
		t.Errorf("second run changed vxpu-ca")
	}
	if bundleData1["ca.crt"] != bundleData2["ca.crt"] {
		t.Errorf("second run changed vxpu-ca-bundle")
	}
	if !bytes.Equal(coordData1["tls.crt"], coordData2["tls.crt"]) || !bytes.Equal(coordData1["tls.key"], coordData2["tls.key"]) {
		t.Errorf("second run changed vxpu-coordinator-tls")
	}
	if bytes.Equal(agentData1["tls.crt"], agentData2["tls.crt"]) {
		t.Errorf("second run did not mint a new certificate for deleted vxpu-agent-tls")
	}
	agentCert2 := checkLeafCert(t, caCert, agentData2["tls.crt"], agentData2["tls.key"],
		"spiffe://cluster.local/ns/default/sa/vxpu-agent", x509.ExtKeyUsageServerAuth)
	checkPKILogs(t, logs2, caCert, coordCert, agentCert2)

	// Run 3: delete vxpu-ca while old bundle and leaves remain; re-running must update
	// the bundle and re-mint both leaves so everything chains to the new CA.
	h.RunCommand("kubectl", "delete", "secret", pki.CASecretName, "-n", pki.DefaultCANamespace)
	h.RunCommand("kubectl", "delete", "job", "vxpu-pki-init", "-n", pki.DefaultCANamespace, "--wait=true")
	h.KubectlApplyContent("vxpu-pki-init-run3", manifest)
	waitForJobComplete(t, h, "vxpu-pki-init", pki.DefaultCANamespace)

	logs3 := jobLogs(t, "vxpu-pki-init", pki.DefaultCANamespace)
	t.Logf("vxpu-pki-init run 3 logs: %s", logs3)

	caData3 := getSecretData(t, pki.DefaultCANamespace, pki.CASecretName)
	bundleData3 := getConfigMapData(t, pki.DefaultWorkloadNamespace, pki.CABundleConfigMapName)
	coordData3 := getSecretData(t, pki.DefaultWorkloadNamespace, pki.CoordinatorSecretName)
	agentData3 := getSecretData(t, pki.DefaultWorkloadNamespace, pki.AgentSecretName)

	if bytes.Equal(caData1["ca.crt"], caData3["ca.crt"]) {
		t.Errorf("third run did not mint a new CA after deleting vxpu-ca")
	}
	if len(bundleData3) != 1 || bundleData3["ca.crt"] != string(caData3["ca.crt"]) {
		t.Errorf("third run did not update vxpu-ca-bundle to the new CA")
	}
	caCert3 := checkCACert(t, caData3["ca.crt"], caData3["ca.key"])
	coordCert3 := checkLeafCert(t, caCert3, coordData3["tls.crt"], coordData3["tls.key"],
		"spiffe://cluster.local/ns/default/sa/vxpu-router", x509.ExtKeyUsageClientAuth)
	agentCert3 := checkLeafCert(t, caCert3, agentData3["tls.crt"], agentData3["tls.key"],
		"spiffe://cluster.local/ns/default/sa/vxpu-agent", x509.ExtKeyUsageServerAuth)
	if !strings.Contains(logs3, `status="re-minted"`) {
		t.Errorf("third run logs missing status=re-minted: %s", logs3)
	}
	checkPKILogs(t, logs3, caCert3, coordCert3, agentCert3)
}

func waitForJobComplete(t *testing.T, h *Harness, name, namespace string) {
	t.Helper()
	cmd := exec.Command("kubectl", "wait", "--for=condition=complete", "job/"+name, "-n", namespace, "--timeout=2m")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Logf("Job logs: %s", h.GetPodLogs("job-name="+name, namespace))
		t.Logf("Events: %s", h.GetEvents(namespace))
		t.Fatalf("waiting for job %s/%s: %v (%s)", namespace, name, err, out)
	}
}

func jobLogs(t *testing.T, name, namespace string) string {
	t.Helper()
	out, err := exec.Command("kubectl", "logs", "job/"+name, "-n", namespace).CombinedOutput()
	if err != nil {
		t.Fatalf("getting logs for job %s/%s: %v (%s)", namespace, name, err, out)
	}
	return string(out)
}

func getSecretData(t *testing.T, namespace, name string) map[string][]byte {
	t.Helper()
	out, err := exec.Command("kubectl", "get", "secret", name, "-n", namespace, "-o", "json").CombinedOutput()
	if err != nil {
		t.Fatalf("getting secret %s/%s: %v (%s)", namespace, name, err, out)
	}
	var obj struct {
		Data map[string]string `json:"data"`
	}
	if err := json.Unmarshal(out, &obj); err != nil {
		t.Fatalf("unmarshaling secret %s/%s: %v", namespace, name, err)
	}
	decoded := make(map[string][]byte, len(obj.Data))
	for k, v := range obj.Data {
		b, err := base64.StdEncoding.DecodeString(v)
		if err != nil {
			t.Fatalf("decoding secret %s/%s key %q: %v", namespace, name, k, err)
		}
		decoded[k] = b
	}
	return decoded
}

func getConfigMapData(t *testing.T, namespace, name string) map[string]string {
	t.Helper()
	out, err := exec.Command("kubectl", "get", "configmap", name, "-n", namespace, "-o", "json").CombinedOutput()
	if err != nil {
		t.Fatalf("getting configmap %s/%s: %v (%s)", namespace, name, err, out)
	}
	var obj struct {
		Data map[string]string `json:"data"`
	}
	if err := json.Unmarshal(out, &obj); err != nil {
		t.Fatalf("unmarshaling configmap %s/%s: %v", namespace, name, err)
	}
	return obj.Data
}

func canReadCASecret(t *testing.T, subject string) bool {
	t.Helper()
	cmd := exec.Command("kubectl", "auth", "can-i", "get", "secret/"+pki.CASecretName,
		"-n", pki.DefaultCANamespace, "--as", subject)
	out, err := cmd.CombinedOutput()
	ans := strings.TrimSpace(string(out))
	if err == nil && ans == "yes" {
		return true
	}
	if ans == "no" {
		return false
	}
	t.Fatalf("unexpected kubectl auth can-i output for %s: err=%v out=%q", subject, err, ans)
	return false
}

func checkCACert(t *testing.T, certPEM, keyPEM []byte) *x509.Certificate {
	t.Helper()
	kp, err := pki.ParseKeyPair(certPEM, keyPEM)
	if err != nil {
		t.Fatalf("parsing CA key pair: %v", err)
	}
	if !kp.Cert.IsCA || !kp.Cert.BasicConstraintsValid || !kp.Cert.MaxPathLenZero || kp.Cert.MaxPathLen != 0 {
		t.Errorf("CA cert missing expected basic constraints")
	}
	if kp.Cert.KeyUsage != (x509.KeyUsageCertSign | x509.KeyUsageCRLSign) {
		t.Errorf("CA KeyUsage = %v, want CertSign|CRLSign", kp.Cert.KeyUsage)
	}
	return kp.Cert
}

func checkLeafCert(t *testing.T, ca *x509.Certificate, certPEM, keyPEM []byte, wantSPIFFE string, wantEKU x509.ExtKeyUsage) *x509.Certificate {
	t.Helper()
	cert, err := pki.VerifyLeaf(ca, certPEM, keyPEM, wantSPIFFE, wantEKU, time.Now().UTC())
	if err != nil {
		t.Fatalf("VerifyLeaf failed: %v", err)
	}
	wrongEKU := x509.ExtKeyUsageServerAuth
	if wantEKU == x509.ExtKeyUsageServerAuth {
		wrongEKU = x509.ExtKeyUsageClientAuth
	}
	if _, err := pki.VerifyLeaf(ca, certPEM, keyPEM, wantSPIFFE, wrongEKU, time.Now().UTC()); err == nil {
		t.Errorf("leaf unexpectedly verified for wrong EKU %v", wrongEKU)
	}
	return cert
}

func checkPKILogs(t *testing.T, logs string, certs ...*x509.Certificate) {
	t.Helper()
	if strings.Contains(logs, "PRIVATE KEY") {
		t.Errorf("Job logs contain private key material: %s", logs)
	}
	for _, c := range certs {
		id := c.Subject.CommonName
		if len(c.URIs) > 0 {
			id = c.URIs[0].String()
		}
		if !strings.Contains(logs, id) {
			t.Errorf("Job logs missing identity %q: %s", id, logs)
		}
		exp := c.NotAfter.UTC().Format(time.RFC3339)
		if !strings.Contains(logs, exp) {
			t.Errorf("Job logs missing expiry %q for %s: %s", exp, id, logs)
		}
	}
}

func mapKeys(m map[string]string) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	return keys
}

// writeCoordinatorTLSDir fetches ca.crt from vxpu-ca-bundle and tls.crt/tls.key
// from vxpu-coordinator-tls into a temporary directory for host-side test clients.
func writeCoordinatorTLSDir(t *testing.T) string {
	t.Helper()
	bundle := getConfigMapData(t, pki.DefaultWorkloadNamespace, pki.CABundleConfigMapName)
	coord := getSecretData(t, pki.DefaultWorkloadNamespace, pki.CoordinatorSecretName)

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "ca.crt"), []byte(bundle["ca.crt"]), 0o644); err != nil {
		t.Fatalf("writing ca.crt: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tls.crt"), coord["tls.crt"], 0o400); err != nil {
		t.Fatalf("writing tls.crt: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tls.key"), coord["tls.key"], 0o400); err != nil {
		t.Fatalf("writing tls.key: %v", err)
	}
	return dir
}

// testAgentMTLS verifies the executor pod binds the zero-RBAC vxpu-agent
// ServiceAccount with /var/run/vxpu/tls mounted read-only (key mode 0400),
// refuses unauthenticated plaintext and client-certless TLS connections to the
// agent port, and accepts authenticated coordinator mTLS calls.
func testAgentMTLS(t *testing.T, podName, coordTLSDir string) {
	t.Helper()

	saOut, err := exec.Command("kubectl", "get", "pod", podName, "-o", "jsonpath={.spec.serviceAccountName}|{.spec.automountServiceAccountToken}").CombinedOutput()
	if err != nil {
		t.Fatalf("inspecting executor pod %s serviceAccount: %v (%s)", podName, err, saOut)
	}
	if got := strings.TrimSpace(string(saOut)); got != "vxpu-agent|false" {
		t.Errorf("executor pod %s serviceAccount|automount = %q, want %q", podName, got, "vxpu-agent|false")
	}

	modeOut, err := exec.Command("kubectl", "exec", podName, "--", "stat", "-L", "-c", "%a", "/var/run/vxpu/tls/tls.key").CombinedOutput()
	if err != nil {
		t.Fatalf("stat /var/run/vxpu/tls/tls.key in %s: %v (%s)", podName, err, modeOut)
	}
	if got := strings.TrimSpace(string(modeOut)); got != "400" {
		t.Errorf("executor pod %s /var/run/vxpu/tls/tls.key mode = %q, want 400", podName, got)
	}

	if exec.Command("kubectl", "exec", podName, "--", "test", "-e", "/var/run/secrets/kubernetes.io/serviceaccount/token").Run() == nil {
		t.Errorf("executor pod %s unexpectedly mounted a Kubernetes service account token", podName)
	}

	// Authenticated coordinator caller must succeed.
	authAddr, stopAuth := startPortForward(t, "default", "pod/"+podName, 50052)
	coordCreds, err := mtls.LoadCoordinatorClientCredentials(t.Context(), coordTLSDir)
	if err != nil {
		stopAuth()
		t.Fatalf("LoadCoordinatorClientCredentials: %v", err)
	}
	authConn, err := grpc.NewClient(authAddr, grpc.WithTransportCredentials(coordCreds))
	if err != nil {
		stopAuth()
		t.Fatalf("creating coordinator mTLS agent client: %v", err)
	}
	authCtx, authCancel := context.WithTimeout(t.Context(), 10*time.Second)
	_, authErr := pb.NewAgentClient(authConn).DescribeMachine(authCtx, &pb.DescribeMachineRequest{})
	authCancel()
	_ = authConn.Close()
	stopAuth()
	if authErr != nil {
		t.Fatalf("authenticated coordinator DescribeMachine on %s failed: %v", podName, authErr)
	}

	// Plaintext caller to agent port must be refused by vxpu-agent (not by a dropped port-forward).
	plainAddr, stopPlain := startPortForward(t, "default", "pod/"+podName, 50052)
	plainConn, err := grpc.NewClient(plainAddr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		stopPlain()
		t.Fatalf("creating plaintext agent client: %v", err)
	}
	plainCtx, plainCancel := context.WithTimeout(t.Context(), 5*time.Second)
	_, plainErr := pb.NewAgentClient(plainConn).DescribeMachine(plainCtx, &pb.DescribeMachineRequest{})
	plainCancel()
	_ = plainConn.Close()
	stopPlain()
	if plainErr == nil {
		t.Fatalf("unauthenticated plaintext DescribeMachine on %s succeeded; want refusal", podName)
	}
	if strings.Contains(plainErr.Error(), "connection refused") {
		t.Fatalf("plaintext call failed at TCP dial instead of reaching agent TLS: %v", plainErr)
	}
	t.Logf("Plaintext call to agent %s refused as expected: %v", podName, plainErr)

	// TLS caller without a client certificate must be refused with certificate required.
	tlsAddr, stopTLS := startPortForward(t, "default", "pod/"+podName, 50052)
	noCertCreds := credentials.NewTLS(&tls.Config{
		MinVersion:         tls.VersionTLS13,
		InsecureSkipVerify: true,
	})
	tlsConn, err := grpc.NewClient(tlsAddr, grpc.WithTransportCredentials(noCertCreds))
	if err != nil {
		stopTLS()
		t.Fatalf("creating client-certless TLS agent client: %v", err)
	}
	tlsCtx, tlsCancel := context.WithTimeout(t.Context(), 5*time.Second)
	_, tlsErr := pb.NewAgentClient(tlsConn).DescribeMachine(tlsCtx, &pb.DescribeMachineRequest{})
	tlsCancel()
	_ = tlsConn.Close()
	stopTLS()
	if tlsErr == nil {
		t.Fatalf("TLS DescribeMachine without client certificate on %s succeeded; want refusal", podName)
	}
	if !strings.Contains(tlsErr.Error(), "certificate required") {
		t.Errorf("client-certless TLS error = %v, want tls: certificate required", tlsErr)
	}
	t.Logf("Client-certless TLS call to agent %s refused as expected: %v", podName, tlsErr)

	// Verify the agent logged both active mTLS and refused unauthenticated handshakes.
	podLogs, err := exec.Command("kubectl", "logs", podName).CombinedOutput()
	if err != nil {
		t.Fatalf("reading executor pod logs: %v (%s)", err, podLogs)
	}
	logsStr := string(podLogs)
	for _, want := range []string{"Loaded agent mTLS credentials", "Refused agent mTLS connection", "client didn't provide a certificate"} {
		if !strings.Contains(logsStr, want) {
			t.Errorf("executor pod %s logs missing %q:\n%s", podName, want, logsStr)
		}
	}
}

// mintAgentIdentityClientCreds mints a CA-signed ClientAuth certificate carrying
// the agent SPIFFE identity (not the coordinator identity) so tests can prove
// that Python serving children reject wrong-identity callers in the interceptor.
func mintAgentIdentityClientCreds(t *testing.T) credentials.TransportCredentials {
	t.Helper()
	caData := getSecretData(t, pki.DefaultCANamespace, pki.CASecretName)
	ca, err := pki.ParseKeyPair(caData["ca.crt"], caData["ca.key"])
	if err != nil {
		t.Fatalf("parsing cluster CA key pair: %v", err)
	}
	wrongLeaf, err := pki.MintLeaf(
		ca,
		pki.AgentSPIFFEID(pki.DefaultTrustDomain, pki.DefaultWorkloadNamespace),
		x509.ExtKeyUsageClientAuth,
		time.Hour,
	)
	if err != nil {
		t.Fatalf("minting wrong-identity ClientAuth leaf: %v", err)
	}
	pair, err := tls.X509KeyPair(wrongLeaf.CertPEM, wrongLeaf.KeyPEM)
	if err != nil {
		t.Fatalf("loading wrong-identity X509KeyPair: %v", err)
	}
	return credentials.NewTLS(&tls.Config{
		MinVersion:         tls.VersionTLS13,
		Certificates:       []tls.Certificate{pair},
		InsecureSkipVerify: true,
	})
}

const podTCPBridgeScript = `import os, socket, sys, threading
s = socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=10)
os.write(1, b"\x00")
def pump_in():
    try:
        while data := os.read(0, 65536):
            s.sendall(data)
    except OSError:
        pass
    try:
        s.shutdown(socket.SHUT_WR)
    except OSError:
        pass
threading.Thread(target=pump_in, daemon=True).start()
try:
    while data := s.recv(65536):
        mv = memoryview(data)
        while mv:
            n = os.write(1, mv)
            mv = mv[n:]
except OSError:
    pass
s.close()
`

type execAddr string

func (a execAddr) Network() string { return "kubectl-exec" }
func (a execAddr) String() string  { return string(a) }

// execConn adapts a kubectl exec -i TCP tunnel to net.Conn so Go gRPC clients
// can dial pod-IP-bound serving children (which bind POD_IP rather than
// loopback and therefore cannot be reached via kubectl port-forward).
type execConn struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout io.ReadCloser
	addr   execAddr
	once   sync.Once
}

func (c *execConn) Read(b []byte) (int, error)       { return c.stdout.Read(b) }
func (c *execConn) Write(b []byte) (int, error)      { return c.stdin.Write(b) }
func (c *execConn) LocalAddr() net.Addr              { return execAddr("local") }
func (c *execConn) RemoteAddr() net.Addr             { return c.addr }
func (c *execConn) SetDeadline(time.Time) error      { return nil }
func (c *execConn) SetReadDeadline(time.Time) error  { return nil }
func (c *execConn) SetWriteDeadline(time.Time) error { return nil }

func (c *execConn) Close() error {
	c.once.Do(func() {
		_ = c.stdin.Close()
		_ = c.stdout.Close()
		if c.cmd.Process != nil {
			_ = c.cmd.Process.Kill()
		}
		_ = c.cmd.Wait()
	})
	return nil
}

// dialPodEndpoint opens a gRPC client connection to endpoint (host:port, such
// as POD_IP:port) inside podName over a binary-clean kubectl exec TCP tunnel.
func dialPodEndpoint(podName, endpoint string, creds credentials.TransportCredentials) (*grpc.ClientConn, error) {
	host, port, err := net.SplitHostPort(endpoint)
	if err != nil {
		return nil, fmt.Errorf("parsing endpoint %q: %w", endpoint, err)
	}
	dialer := func(ctx context.Context, _ string) (net.Conn, error) {
		cmd := exec.Command("kubectl", "exec", "-i", podName, "--", "python3", "-u", "-c", podTCPBridgeScript, host, port)
		stdin, err := cmd.StdinPipe()
		if err != nil {
			return nil, err
		}
		stdout, err := cmd.StdoutPipe()
		if err != nil {
			_ = stdin.Close()
			return nil, err
		}
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		if err := cmd.Start(); err != nil {
			return nil, err
		}
		conn := &execConn{cmd: cmd, stdin: stdin, stdout: stdout, addr: execAddr(endpoint)}

		// Wait for the 1-byte sentinel written after socket.create_connection succeeds.
		readyCh := make(chan error, 1)
		go func() {
			var b [1]byte
			_, readErr := io.ReadFull(stdout, b[:])
			readyCh <- readErr
		}()
		select {
		case readErr := <-readyCh:
			if readErr != nil {
				_ = conn.Close()
				return nil, fmt.Errorf("connecting to %s in pod %s: %w (stderr: %s)", endpoint, podName, readErr, strings.TrimSpace(stderr.String()))
			}
			return conn, nil
		case <-ctx.Done():
			_ = conn.Close()
			return nil, ctx.Err()
		}
	}
	return grpc.NewClient(
		"passthrough:///"+endpoint,
		grpc.WithTransportCredentials(creds),
		grpc.WithContextDialer(dialer),
	)
}

// testExecutorMTLS verifies that the running vxpu.server child process inside
// podName accepts coordinator mTLS and rejects plaintext, client-certless TLS,
// and CA-signed wrong-identity (agent-identity) callers.
func testExecutorMTLS(t *testing.T, podName, coordTLSDir string) {
	t.Helper()
	coordCreds, err := mtls.LoadCoordinatorClientCredentials(t.Context(), coordTLSDir)
	if err != nil {
		t.Fatalf("LoadCoordinatorClientCredentials: %v", err)
	}

	agentAddr, stopAgent := startPortForward(t, "default", "pod/"+podName, 50052)
	agentConn, err := grpc.NewClient(agentAddr, grpc.WithTransportCredentials(coordCreds))
	if err != nil {
		stopAgent()
		t.Fatalf("dialing agent on %s: %v", podName, err)
	}
	listCtx, listCancel := context.WithTimeout(t.Context(), 10*time.Second)
	listResp, err := pb.NewAgentClient(agentConn).ListProcesses(listCtx, &pb.ListProcessesRequest{})
	listCancel()
	_ = agentConn.Close()
	stopAgent()
	if err != nil {
		t.Fatalf("ListProcesses on %s: %v", podName, err)
	}

	var execEndpoint string
	for _, p := range listResp.GetProcesses() {
		if p.GetProcess() == "executor" && p.GetState() == "running" && p.GetEndpoint() != "" {
			execEndpoint = p.GetEndpoint()
			break
		}
	}
	if execEndpoint == "" {
		t.Fatalf("no running executor process with endpoint found on %s: %+v", podName, listResp.GetProcesses())
	}

	callDescribe := func(creds credentials.TransportCredentials) error {
		conn, err := dialPodEndpoint(podName, execEndpoint, creds)
		if err != nil {
			return err
		}
		defer conn.Close()
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()
		_, err = pb.NewExecutorClient(conn).Describe(ctx, &pb.DescribeRequest{})
		return err
	}

	// Coordinator cert succeeds.
	if err := callDescribe(coordCreds); err != nil {
		t.Fatalf("coordinator mTLS Describe on executor %s (%s) failed: %v", podName, execEndpoint, err)
	}

	// Plaintext is rejected.
	if err := callDescribe(insecure.NewCredentials()); err == nil {
		t.Fatalf("plaintext Describe on executor %s (%s) succeeded; want refusal", podName, execEndpoint)
	}

	// TLS without client cert is rejected.
	noCertCreds := credentials.NewTLS(&tls.Config{
		MinVersion:         tls.VersionTLS13,
		InsecureSkipVerify: true,
	})
	if err := callDescribe(noCertCreds); err == nil {
		t.Fatalf("client-certless TLS Describe on executor %s (%s) succeeded; want refusal", podName, execEndpoint)
	}

	// CA-signed wrong-identity (agent-identity) ClientAuth cert is rejected by the Python interceptor.
	wrongErr := callDescribe(mintAgentIdentityClientCreds(t))
	if status.Code(wrongErr) != codes.PermissionDenied {
		t.Fatalf("wrong-identity Describe on executor %s (%s) err = %v (code %v), want PermissionDenied", podName, execEndpoint, wrongErr, status.Code(wrongErr))
	}
}

// testCompilerMTLS starts a compiler child process on podName via vxpu-agent
// and verifies its gRPC port accepts coordinator mTLS and rejects plaintext,
// client-certless TLS, and CA-signed wrong-identity (agent-identity) callers.
func testCompilerMTLS(t *testing.T, podName, coordTLSDir, artifactRef string) {
	t.Helper()
	coordCreds, err := mtls.LoadCoordinatorClientCredentials(t.Context(), coordTLSDir)
	if err != nil {
		t.Fatalf("LoadCoordinatorClientCredentials: %v", err)
	}

	agentAddr, stopAgent := startPortForward(t, "default", "pod/"+podName, 50052)
	defer stopAgent()
	agentConn, err := grpc.NewClient(agentAddr, grpc.WithTransportCredentials(coordCreds))
	if err != nil {
		t.Fatalf("dialing agent on %s: %v", podName, err)
	}
	defer agentConn.Close()
	agentClient := pb.NewAgentClient(agentConn)

	procID := "compiler-mtls-e2e"
	startCtx, startCancel := context.WithTimeout(t.Context(), 30*time.Second)
	_, err = agentClient.StartProcess(startCtx, &pb.StartProcessRequest{
		Id:       procID,
		Process:  "compiler",
		Artifact: artifactRef,
	})
	startCancel()
	if err != nil {
		t.Fatalf("StartProcess(compiler) on %s failed: %v", podName, err)
	}
	defer func() {
		stopCtx, stopCancel := context.WithTimeout(context.WithoutCancel(t.Context()), 10*time.Second)
		defer stopCancel()
		_, _ = agentClient.StopProcess(stopCtx, &pb.StopProcessRequest{Id: procID})
	}()

	getCtx, getCancel := context.WithTimeout(t.Context(), 10*time.Second)
	stResp, err := agentClient.GetProcess(getCtx, &pb.GetProcessRequest{Id: procID})
	getCancel()
	if err != nil {
		t.Fatalf("GetProcess(%s) on %s failed: %v", procID, podName, err)
	}
	compEndpoint := stResp.GetStatus().GetEndpoint()
	if compEndpoint == "" {
		t.Fatalf("compiler process %s published empty endpoint: %+v", procID, stResp.GetStatus())
	}

	callHealth := func(creds credentials.TransportCredentials) error {
		conn, err := dialPodEndpoint(podName, compEndpoint, creds)
		if err != nil {
			return err
		}
		defer conn.Close()
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()
		resp, err := grpc_health_v1.NewHealthClient(conn).Check(ctx, &grpc_health_v1.HealthCheckRequest{})
		if err != nil {
			return err
		}
		if resp.GetStatus() != grpc_health_v1.HealthCheckResponse_SERVING {
			return fmt.Errorf("unexpected health status %v", resp.GetStatus())
		}
		return nil
	}

	// Wait for the compiler server to serve Health.Check over coordinator mTLS.
	var ready bool
	var lastErr error
	deadline := time.Now().Add(30 * time.Second)
	for time.Now().Before(deadline) {
		if lastErr = callHealth(coordCreds); lastErr == nil {
			ready = true
			break
		}
		time.Sleep(250 * time.Millisecond)
	}
	if !ready {
		stCtx, stCancel := context.WithTimeout(t.Context(), 5*time.Second)
		st, _ := agentClient.GetProcess(stCtx, &pb.GetProcessRequest{Id: procID})
		stCancel()
		t.Fatalf("compiler on %s (%s) never became SERVING over coordinator mTLS (lastErr=%v, status=%+v)", podName, compEndpoint, lastErr, st.GetStatus())
	}

	// Plaintext is rejected.
	if err := callHealth(insecure.NewCredentials()); err == nil {
		t.Fatalf("plaintext Health.Check on compiler %s (%s) succeeded; want refusal", podName, compEndpoint)
	}

	// TLS without client cert is rejected.
	noCertCreds := credentials.NewTLS(&tls.Config{
		MinVersion:         tls.VersionTLS13,
		InsecureSkipVerify: true,
	})
	if err := callHealth(noCertCreds); err == nil {
		t.Fatalf("client-certless TLS Health.Check on compiler %s (%s) succeeded; want refusal", podName, compEndpoint)
	}

	// CA-signed wrong-identity (agent-identity) ClientAuth cert is rejected by the Python interceptor.
	wrongErr := callHealth(mintAgentIdentityClientCreds(t))
	if status.Code(wrongErr) != codes.PermissionDenied {
		t.Fatalf("wrong-identity Health.Check on compiler %s (%s) err = %v (code %v), want PermissionDenied", podName, compEndpoint, wrongErr, status.Code(wrongErr))
	}
}
