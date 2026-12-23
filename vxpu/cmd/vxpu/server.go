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
	"context"
	"fmt"
	"net"
	"net/url"
	"os"
	"strconv"
	"strings"
	"unicode"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/apimachinery/pkg/util/validation"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	serverEnvVar         = "VXPU_SERVER"
	k8sServiceHostEnvVar = "KUBERNETES_SERVICE_HOST"
	kubeconfigEnvVar     = "KUBECONFIG"
	serviceAccountNSPath = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"
	defaultRouterName    = "vxpu-router"
	defaultRouterPort    = 50051
	routerFlagUsage      = "vxpu-router target (host:port, grpc://host:port, or k8s://[namespace/][svc|pod/]name[:port][?context=CTX]; defaults to $VXPU_SERVER)"
)

// serverTargetKind identifies how the CLI connects to vxpu-router.
type serverTargetKind int

const (
	// serverTargetDirect dials a router gRPC endpoint directly.
	serverTargetDirect serverTargetKind = iota + 1
	// serverTargetK8s port-forwards to an existing Kubernetes Service or Pod.
	serverTargetK8s
)

// k8sResourceKind selects which Kubernetes resource type a k8s:// URI targets.
type k8sResourceKind int

const (
	// k8sResourceAuto tries a Service first and falls back to a Pod if the Service is not found.
	k8sResourceAuto k8sResourceKind = iota
	// k8sResourceService targets a Kubernetes Service.
	k8sResourceService
	// k8sResourcePod targets a Kubernetes Pod.
	k8sResourcePod
)

// serverTarget describes a parsed vxpu-router connection target from --router or VXPU_SERVER.
type serverTarget struct {
	// Kind selects direct gRPC dialing or Kubernetes port-forwarding.
	Kind serverTargetKind
	// Address is the host:port to dial when Kind is serverTargetDirect.
	Address string
	// Context is the kubeconfig context name for k8s:// targets, or empty for the current context.
	Context string
	// Namespace is the Kubernetes namespace for k8s:// targets, or empty for the context default.
	Namespace string
	// ResourceKind selects Service, Pod, or auto fallback for k8s:// targets.
	ResourceKind k8sResourceKind
	// Name is the Kubernetes Service or Pod name for k8s:// targets.
	Name string
	// Port is the target Service or Pod port for k8s:// targets.
	Port int
}

// k8sForwardTarget holds the resolved Kubernetes pod and container port for port-forwarding.
type k8sForwardTarget struct {
	// Namespace is the Kubernetes namespace containing the target pod.
	Namespace string
	// Pod is the Kubernetes pod name to port-forward to.
	Pod string
	// Port is the container port on the target pod.
	Port int
}

// startPortForward establishes a port-forward tunnel to a Kubernetes pod.
// Tests replace this hook to verify target resolution and cleanup without SPDY.
var startPortForward = portForwardPod

// inClusterNamespacePath is the mounted service-account namespace file read when running in-cluster.
// Tests replace this path to exercise namespace lookup without depending on the host filesystem.
var inClusterNamespacePath = serviceAccountNSPath

// resolveServerSpec chooses the effective router target specification.
// An explicit --router value takes precedence over VXPU_SERVER.
// It returns an empty string when neither is set.
func resolveServerSpec(routerFlag, envServer string) string {
	if v := strings.TrimSpace(routerFlag); v != "" {
		return v
	}
	return strings.TrimSpace(envServer)
}

// parseServerTarget parses a router target from --router or VXPU_SERVER.
// Supported forms are k8s://[namespace/][svc|pod/]name[:port][?context=CTX],
// grpc://host:port, and host:port.
func parseServerTarget(raw string) (serverTarget, error) {
	spec := strings.TrimSpace(raw)
	if spec == "" {
		return serverTarget{}, fmt.Errorf("empty server target")
	}
	if scheme, rest, ok := strings.Cut(spec, "://"); ok {
		switch strings.ToLower(scheme) {
		case "k8s":
			return parseK8sServerTarget(rest, spec)
		case "grpc":
			return parseDirectServerTarget(rest, spec)
		default:
			return serverTarget{}, fmt.Errorf("unsupported server URI scheme %q in %q (supported: k8s://, grpc://, or host:port)", scheme, spec)
		}
	}
	lower := strings.ToLower(spec)
	if strings.HasPrefix(lower, "k8s:") {
		return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: expected k8s://[namespace/][svc|pod/]name[:port][?context=CTX]", spec)
	}
	if strings.HasPrefix(lower, "grpc:") {
		return serverTarget{}, fmt.Errorf("invalid grpc server URI %q: expected grpc://host:port", spec)
	}
	return parseDirectServerTarget(spec, spec)
}

func parseDirectServerTarget(hostPort, orig string) (serverTarget, error) {
	if hostPort == "" {
		return serverTarget{}, fmt.Errorf("invalid server target %q: missing host:port", orig)
	}
	if strings.ContainsAny(hostPort, "/?#@") || strings.ContainsFunc(hostPort, unicode.IsSpace) {
		return serverTarget{}, fmt.Errorf("invalid server target %q: expected host:port without path, query, fragment, userinfo, or whitespace", orig)
	}
	host, portStr, err := net.SplitHostPort(hostPort)
	if err != nil {
		return serverTarget{}, fmt.Errorf("invalid server target %q: %w (expected host:port)", orig, err)
	}
	if host == "" {
		return serverTarget{}, fmt.Errorf("invalid server target %q: missing host", orig)
	}
	port, err := parseTCPPort(portStr)
	if err != nil {
		return serverTarget{}, fmt.Errorf("invalid server target %q: %w", orig, err)
	}
	return serverTarget{
		Kind:    serverTargetDirect,
		Address: net.JoinHostPort(host, strconv.Itoa(port)),
	}, nil
}

func parseK8sServerTarget(rest, orig string) (serverTarget, error) {
	target := serverTarget{
		Kind:         serverTargetK8s,
		ResourceKind: k8sResourceAuto,
		Name:         defaultRouterName,
		Port:         defaultRouterPort,
	}
	if strings.Contains(rest, "#") {
		return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: fragments are not supported", orig)
	}
	pathPart, queryPart, hasQuery := strings.Cut(rest, "?")
	if hasQuery {
		if queryPart == "" {
			return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: empty query string", orig)
		}
		vals, err := url.ParseQuery(queryPart)
		if err != nil {
			return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: parsing query: %w", orig, err)
		}
		for key, list := range vals {
			if key != "context" {
				return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: unknown query parameter %q (supported: context)", orig, key)
			}
			if len(list) != 1 {
				return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: duplicate context query parameter", orig)
			}
			ctxName := strings.TrimSpace(list[0])
			if ctxName == "" {
				return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: context query parameter must not be empty", orig)
			}
			target.Context = ctxName
		}
	}
	if pathPart == "" {
		return target, nil
	}
	if strings.Contains(pathPart, "@") || strings.ContainsFunc(pathPart, unicode.IsSpace) {
		return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: unexpected whitespace or userinfo", orig)
	}
	segs := strings.Split(pathPart, "/")
	for _, seg := range segs {
		if seg == "" {
			return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: empty path segment", orig)
		}
	}
	var namePort string
	switch len(segs) {
	case 1:
		namePort = segs[0]
	case 2:
		if rk, ok := parseK8sResourceKind(segs[0]); ok {
			target.ResourceKind = rk
			namePort = segs[1]
		} else {
			target.Namespace = segs[0]
			namePort = segs[1]
		}
	case 3:
		target.Namespace = segs[0]
		rk, ok := parseK8sResourceKind(segs[1])
		if !ok {
			return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: unknown resource kind %q (expected svc or pod)", orig, segs[1])
		}
		target.ResourceKind = rk
		namePort = segs[2]
	default:
		return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: too many path segments (expected k8s://[namespace/][svc|pod/]name[:port])", orig)
	}
	if target.Namespace != "" {
		if errs := validation.IsDNS1123Label(target.Namespace); len(errs) > 0 {
			return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: invalid namespace %q: %s", orig, target.Namespace, errs[0])
		}
	}
	name, portStr, hasPort := strings.Cut(namePort, ":")
	if name == "" {
		return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: missing target name", orig)
	}
	if errs := validation.IsDNS1123Subdomain(name); len(errs) > 0 {
		return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: invalid target name %q: %s", orig, name, errs[0])
	}
	target.Name = name
	if hasPort {
		port, err := parseTCPPort(portStr)
		if err != nil {
			return serverTarget{}, fmt.Errorf("invalid k8s server URI %q: %w", orig, err)
		}
		target.Port = port
	}
	return target, nil
}

func parseK8sResourceKind(s string) (k8sResourceKind, bool) {
	switch strings.ToLower(s) {
	case "svc", "service", "services":
		return k8sResourceService, true
	case "pod", "pods":
		return k8sResourcePod, true
	default:
		return k8sResourceAuto, false
	}
}

func parseTCPPort(s string) (int, error) {
	if s == "" {
		return 0, fmt.Errorf("missing port")
	}
	p, err := strconv.ParseUint(s, 10, 16)
	if err != nil || p == 0 {
		return 0, fmt.Errorf("invalid port %q (must be an integer from 1 to 65535)", s)
	}
	return int(p), nil
}

// inCluster reports whether the CLI should use in-cluster Kubernetes defaults.
// It returns true when KUBERNETES_SERVICE_HOST is set and KUBECONFIG is empty,
// so an explicit kubeconfig targeting another cluster takes precedence.
func inCluster() bool {
	return strings.TrimSpace(os.Getenv(k8sServiceHostEnvVar)) != "" &&
		strings.TrimSpace(os.Getenv(kubeconfigEnvVar)) == ""
}

// inClusterNamespace reads the pod's namespace from inClusterNamespacePath.
// It returns an empty string when the file is absent or unreadable.
func inClusterNamespace() string {
	data, err := os.ReadFile(inClusterNamespacePath)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(data))
}

// inClusterServiceAddress returns the Kubernetes Service DNS address for target
// when running inside a cluster pod with no explicit context or KUBECONFIG override
// and an auto or Service resource kind. It returns ("", false) when port-forwarding is required.
func inClusterServiceAddress(target serverTarget) (string, bool) {
	if target.Kind != serverTargetK8s || target.Context != "" || !inCluster() {
		return "", false
	}
	if target.ResourceKind != k8sResourceAuto && target.ResourceKind != k8sResourceService {
		return "", false
	}
	name := target.Name
	if name == "" {
		name = defaultRouterName
	}
	port := target.Port
	if port == 0 {
		port = defaultRouterPort
	}
	namespace := target.Namespace
	if namespace == "" {
		namespace = inClusterNamespace()
	}
	host := name
	if namespace != "" {
		host = fmt.Sprintf("%s.%s.svc", name, namespace)
	}
	return net.JoinHostPort(host, strconv.Itoa(port)), true
}

// openServerTarget resolves routerFlag, VXPU_SERVER, or the default router into
// a dialable host:port and a stop callback for any active port-forward tunnel.
// Inside a Kubernetes pod, default resolution and k8s:// auto or svc targets
// without ?context= dial the Service DNS directly without port-forwarding.
func openServerTarget(ctx context.Context, routerFlag, pod string, settings routerSettings) (string, func(), error) {
	log := klog.FromContext(ctx)
	spec := resolveServerSpec(routerFlag, os.Getenv(serverEnvVar))
	if spec != "" {
		target, err := parseServerTarget(spec)
		if err != nil {
			return "", nil, err
		}
		switch target.Kind {
		case serverTargetDirect:
			return target.Address, func() {}, nil
		case serverTargetK8s:
			if addr, ok := inClusterServiceAddress(target); ok {
				log.V(1).Info("dialing in-cluster vxpu-router Service", "address", addr)
				return addr, func() {}, nil
			}
			return connectK8sTarget(ctx, target)
		}
	}
	name := strings.TrimSpace(pod)
	if name == "" {
		name = defaultRouterName
	}
	defaultTarget := serverTarget{
		Kind:         serverTargetK8s,
		ResourceKind: k8sResourceAuto,
		Name:         name,
		Port:         defaultRouterPort,
	}
	if addr, ok := inClusterServiceAddress(defaultTarget); ok {
		log.V(1).Info("dialing in-cluster vxpu-router Service", "address", addr)
		return addr, func() {}, nil
	}
	// A running router is used as it is: its settings were decided
	// by `vxpu up`; these only apply when the router has to be created.
	if err := ensurePod(ctx, pod, settings, false); err != nil {
		return "", nil, fmt.Errorf("ensuring router pod: %w", err)
	}
	addr, stop, err := portForward(ctx, pod)
	if err != nil {
		return "", nil, fmt.Errorf("port-forward: %w", err)
	}
	return addr, stop, nil
}

// connectRouterConn dials vxpu-router using --router or VXPU_SERVER when set.
// When neither is set, it dials the in-cluster router Service directly inside a
// Kubernetes pod, or ensures the router pod exists and port-forwards to it out of cluster.
// The returned done callback closes the gRPC connection and stops any active port-forward.
func connectRouterConn(ctx context.Context, routerFlag, pod string, settings routerSettings) (*grpc.ClientConn, func(), error) {
	log := klog.FromContext(ctx)
	addr, stop, err := openServerTarget(ctx, routerFlag, pod, settings)
	if err != nil {
		return nil, nil, err
	}

	conn, err := grpc.NewClient(addr,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallSendMsgSize(maxMessageBytes),
			grpc.MaxCallRecvMsgSize(maxMessageBytes)))
	if err != nil {
		stop()
		return nil, nil, fmt.Errorf("dialing %s: %w", addr, err)
	}
	return conn, func() {
		if err := conn.Close(); err != nil {
			log.Error(err, "closing router connection", "address", addr)
		}
		stop()
	}, nil
}

// connectRouter dials vxpu-router using --router or VXPU_SERVER when set.
// When neither is set, it dials the in-cluster router Service directly inside a
// Kubernetes pod, or ensures the router pod exists and port-forwards to it out of cluster.
// The returned done callback closes the gRPC connection and stops any active port-forward.
func connectRouter(ctx context.Context, routerFlag, pod string, settings routerSettings) (pb.EngineClient, func(), error) {
	conn, done, err := connectRouterConn(ctx, routerFlag, pod, settings)
	if err != nil {
		return nil, nil, err
	}
	return pb.NewEngineClient(conn), done, nil
}

// connectK8sTarget resolves an existing Kubernetes Service or Pod target and
// opens an in-process port-forward to it without creating or modifying cluster resources.
func connectK8sTarget(ctx context.Context, target serverTarget) (string, func(), error) {
	client, err := getK8sClientForContext(target.Context)
	if err != nil {
		return "", nil, err
	}
	fwd, err := resolveK8sForwardTarget(ctx, client, target)
	if err != nil {
		return "", nil, err
	}
	addr, stop, err := startPortForward(ctx, client, fwd.Namespace, fwd.Pod, fwd.Port)
	if err != nil {
		return "", nil, fmt.Errorf("port-forward to %s/%s:%d: %w", fwd.Namespace, fwd.Pod, fwd.Port, err)
	}
	klog.FromContext(ctx).V(1).Info("port-forwarding to vxpu-router",
		"namespace", fwd.Namespace, "pod", fwd.Pod, "remotePort", fwd.Port, "localAddr", addr)
	return addr, stop, nil
}

// resolveK8sForwardTarget locates the existing ready pod and container port for a k8s:// target.
func resolveK8sForwardTarget(ctx context.Context, client *k8sClient, target serverTarget) (k8sForwardTarget, error) {
	namespace := target.Namespace
	if namespace == "" {
		namespace = client.namespace
	}
	if namespace == "" {
		namespace = "default"
	}

	switch target.ResourceKind {
	case k8sResourcePod:
		return resolvePodForwardTarget(ctx, client, namespace, target.Name, target.Port)
	case k8sResourceService:
		return resolveServiceForwardTarget(ctx, client, namespace, target.Name, target.Port)
	default:
		svc, err := client.clientset.CoreV1().Services(namespace).Get(ctx, target.Name, metav1.GetOptions{})
		if err != nil {
			if !apierrors.IsNotFound(err) {
				return k8sForwardTarget{}, fmt.Errorf("getting service %s/%s: %w", namespace, target.Name, err)
			}
			fwd, podErr := resolvePodForwardTarget(ctx, client, namespace, target.Name, target.Port)
			if podErr != nil {
				if apierrors.IsNotFound(podErr) {
					return k8sForwardTarget{}, fmt.Errorf("router %s/%s not found as a Service or Pod; start it with `vxpu up` or check %s", namespace, target.Name, serverEnvVar)
				}
				return k8sForwardTarget{}, podErr
			}
			return fwd, nil
		}
		return resolveForwardTargetFromService(ctx, client, namespace, svc, target.Port)
	}
}

func resolvePodForwardTarget(ctx context.Context, client *k8sClient, namespace, name string, port int) (k8sForwardTarget, error) {
	p, err := client.clientset.CoreV1().Pods(namespace).Get(ctx, name, metav1.GetOptions{})
	if err != nil {
		return k8sForwardTarget{}, fmt.Errorf("getting pod %s/%s: %w", namespace, name, err)
	}
	if p.DeletionTimestamp != nil {
		return k8sForwardTarget{}, fmt.Errorf("pod %s/%s is terminating", namespace, name)
	}
	if p.Status.Phase != corev1.PodRunning {
		return k8sForwardTarget{}, fmt.Errorf("pod %s/%s is not running (phase: %s)", namespace, name, p.Status.Phase)
	}
	if !isPodReady(p) {
		return k8sForwardTarget{}, fmt.Errorf("pod %s/%s is not ready", namespace, name)
	}
	return k8sForwardTarget{
		Namespace: namespace,
		Pod:       p.Name,
		Port:      port,
	}, nil
}

func resolveServiceForwardTarget(ctx context.Context, client *k8sClient, namespace, service string, port int) (k8sForwardTarget, error) {
	svc, err := client.clientset.CoreV1().Services(namespace).Get(ctx, service, metav1.GetOptions{})
	if err != nil {
		return k8sForwardTarget{}, fmt.Errorf("getting service %s/%s: %w", namespace, service, err)
	}
	return resolveForwardTargetFromService(ctx, client, namespace, svc, port)
}

func resolveForwardTargetFromService(ctx context.Context, client *k8sClient, namespace string, svc *corev1.Service, port int) (k8sForwardTarget, error) {
	if len(svc.Spec.Selector) == 0 {
		return k8sForwardTarget{}, fmt.Errorf("service %s/%s has no selector", namespace, svc.Name)
	}
	var targetPort intstr.IntOrString
	var foundPort bool
	for _, sp := range svc.Spec.Ports {
		if int(sp.Port) == port {
			targetPort = sp.TargetPort
			foundPort = true
			break
		}
	}
	if !foundPort {
		return k8sForwardTarget{}, fmt.Errorf("service %s/%s has no port %d", namespace, svc.Name, port)
	}
	selector := labels.SelectorFromSet(svc.Spec.Selector).String()
	pods, err := client.clientset.CoreV1().Pods(namespace).List(ctx, metav1.ListOptions{LabelSelector: selector})
	if err != nil {
		return k8sForwardTarget{}, fmt.Errorf("listing pods for service %s/%s: %w", namespace, svc.Name, err)
	}
	if len(pods.Items) == 0 {
		return k8sForwardTarget{}, fmt.Errorf("service %s/%s has no backing pods", namespace, svc.Name)
	}
	var targetPod *corev1.Pod
	for i := range pods.Items {
		p := &pods.Items[i]
		if isPodReady(p) {
			targetPod = p
			break
		}
	}
	if targetPod == nil {
		return k8sForwardTarget{}, fmt.Errorf("service %s/%s has no ready pods (%d backing)", namespace, svc.Name, len(pods.Items))
	}
	remotePort, err := resolveTargetPort(targetPod, port, targetPort)
	if err != nil {
		return k8sForwardTarget{}, fmt.Errorf("service %s/%s: %w", namespace, svc.Name, err)
	}
	return k8sForwardTarget{
		Namespace: namespace,
		Pod:       targetPod.Name,
		Port:      remotePort,
	}, nil
}
