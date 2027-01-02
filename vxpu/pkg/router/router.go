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

package router

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	stderrors "errors"
	"fmt"
	"io"
	"net"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/blobserver"
	"github.com/gke-labs/generation-ai/vxpu/pkg/collections"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

type Server struct {
	pb.UnimplementedEngineServer
	pb.UnimplementedExecutorServer
	pb.UnimplementedTensorWorkerServer
	clientset kubernetes.Interface
	namespace string
	imageName string
	// fallbackImageName is an optional previous vxpu-runtime image whose
	// compiled artifacts already exist in modelstore and keep serving while
	// artifacts compile for imageName in the background.
	fallbackImageName string
	// agentImage is the optional lightweight vxpu-agent overlay image mounted
	// into executor and compile pods alongside imageName (the runtime image).
	agentImage string
	// agentMountMode selects how agentImage is attached to pods (image volume or initContainer).
	agentMountMode AgentMountMode
	accelerator    string
	blobServer     *blobserver.Server
	// weightStore, when set, holds the weights (modelstore in a
	// bucket) and executors read it directly; otherwise the router
	// caches weights itself and serves them through blobServer.
	weightStore *weightstore.Client
	// executorPort is the executor pods' gRPC port (overridable for tests).
	executorPort int
	// agentPort is the agent pods' gRPC port (overridable for tests).
	agentPort int
	// agentDialer customizes gRPC dialing to the agent for tests.
	agentDialer func(addr string) (*grpc.ClientConn, error)
	// agentCreds holds the gRPC transport credentials used to dial agents, or nil for plaintext.
	agentCreds credentials.TransportCredentials

	mu sync.RWMutex
	// localAgent is the host:port of a pre-started vxpu-agent used when the
	// router runs without Kubernetes.
	localAgent string
	// peerToModel maps each client peer address (IP:port) to its active model key.
	peerToModel map[string]string

	// conns holds pooled connections to executors, keyed by address (host:port).
	conns map[string]*grpc.ClientConn

	// externalExecutors are executor addresses on machines the router
	// does not manage (#357: GPU VMs, Macs); models loaded by name go
	// there when any are configured (external.go).
	externalExecutors []string

	// The fields below hold catalog state for models served by name (catalog.go), guarded by mu.

	// externalModel maps each external executor address to the model key it holds.
	externalModel map[string]string
	// modelEndpoint maps each model key to its external executor address.
	modelEndpoint map[string]string
	// loadedTags maps each compiled artifact tag to the model key loaded from it.
	loadedTags map[string]string
	// hints maps each model's statistics key to its registered plan, encoded as one comparable string by hintsKey, as last stored or read.
	hints map[string]string
	// keyModel maps each model key to the named model reference it serves.
	keyModel map[string]modelRef
	// registeredModels maps each registered model name to its latest RegisterModel reference.
	registeredModels map[string]modelRef
	// executors maps each executor's endpoint to what it runs on: its probe and the catalog machine the probe matched.
	executors map[string]executorInfo
	// expertHolders maps each external executor address to the address of the engine whose experts it serves.
	expertHolders map[string]string
	// plans maps each model's statistics key to the plan chosen for its last load.
	plans map[string]modelPlan
	// goldens maps each model's statistics key to its registered golden reference file.
	goldens map[string]*planpb.GoldenFile
	// vocabs maps each model key to its cached vocabulary response.
	vocabs map[string]*pb.GetVocabResponse
	// stats records statistics for models served by name, or is nil when modelstore is not configured.
	stats *statsStore
	// externalModelstoreURL is modelstore's address for external executors
	// (VMs outside the cluster, which cannot resolve its Service).
	externalModelstoreURL string
	// flights deduplicates concurrent model registrations and model loads.
	flights *collections.Deduplicator[string, string]
	// models records the verification standing, refusal reason, and registered plan and golden facts for each modelKey.
	models map[string]modelState
	// instanceMetrics records lightweight in-memory decode latency and throughput per instance key.
	instanceMetrics map[string]instanceLiveMetrics
	// compileResources specifies the resource requests and limits for compilation pods.
	compileResources corev1.ResourceRequirements
	// compilePoll is how often RegisterModel polls a compilation job.
	compilePoll time.Duration
	// weightImportPoll is how often LoadModelWeights polls modelstore while
	// waiting for an auto-triggered Hub import.
	weightImportPoll time.Duration
	// weightStageChunkSize overrides the maximum number of weight shard blobs
	// staged and loaded per chunk in LoadModelWeights when positive.
	weightStageChunkSize int
	// compileUnschedulable is how long a compile pod may stay unschedulable
	// before RegisterModel gives up and says why.
	compileUnschedulable time.Duration
	// compileFailureTTL is the duration for which loadByName reports a failed
	// compile Job before replacing it.
	compileFailureTTL time.Duration
	// reconciler drives model loading through reconciliation.
	reconciler *ModelReconciler
	// workerEndpoints maps each agent host to its active TensorWorker endpoint and pod identity.
	workerEndpoints map[string]workerEndpoint
	// workerMultiplexPolicy configures multi-session GPU pod multiplexing and overcommit limits.
	workerMultiplexPolicy WorkerMultiplexPolicy
	// workerPlacementMu serializes in-memory TensorWorker placement and slot reservations without ever being held across RPCs.
	workerPlacementMu sync.Mutex
	// workerReservations tracks in-flight CreateSession placements per worker target.
	workerReservations map[string]*workerPodReservation
	// workerAcceptGen orders worker-accepted sessions against live GetWorkerStatus probes.
	workerAcceptGen atomic.Uint64
	// workerCreateTimeout bounds CreateSession calls that lack a caller deadline;
	// zero defaults to defaultWorkerCreateTimeout.
	workerCreateTimeout time.Duration
	// workerStatusTimeout bounds GetWorkerStatus queries from the management UI;
	// zero defaults to defaultWorkerStatusTimeout.
	workerStatusTimeout time.Duration
	// workerSessions maps each active TensorWorker session ID to its backend worker target.
	workerSessions collections.ConcurrentHashMap[string, *workerSession]
	// tpSessions maps each logical multi-rank TP session ID to its TPSessionGroup coordinator.
	tpSessions collections.ConcurrentHashMap[string, *TPSessionGroup]
	// workerSessionStore persists active TensorWorker sessions as Kubernetes WorkerSession objects.
	workerSessionStore *workerSessionStore
	// workerSessionKeepAlive overrides the idle expiry duration for WorkerSession objects when positive.
	workerSessionKeepAlive time.Duration
	// workerSessionReconcileInterval overrides the background WorkerSession reconcile interval when positive.
	workerSessionReconcileInterval time.Duration
	// workerSessionTouchFlushInterval overrides how often status.lastUsedAt is flushed to Kubernetes when positive.
	workerSessionTouchFlushInterval time.Duration
	// workerSessionNow supplies the current time for WorkerSession lifecycle calculations (defaults to time.Now).
	workerSessionNow func() time.Time
	// workerSessionPendingDeletes tracks session IDs whose CRD deletion failed transiently and must be retried.
	workerSessionPendingDeletes map[string]struct{}
	// workerSessionGen is a monotonic sequence counter ordering post-persist cache insertions against reconcile lists.
	workerSessionGen atomic.Uint64
	// workerSessionLoop runs the periodic background WorkerSession reconciliation loop.
	workerSessionLoop reconcileLoop
	// functionTracer captures opt-in DefineFunction opstreams and session stats when non-nil.
	functionTracer atomic.Pointer[functionTraceCapture]
	// functionPlans caches analytical roofline estimates and rewrite summaries for active DefineFunction handles.
	functionPlans functionPlanCache
	// costCalibrator calibrates per-hardware LatencyCostModel parameters online from warm function timings.
	costCalibrator CostModelCalibrator
	// functionHotness accumulates per-function execution time to prioritize background optimization.
	functionHotness functionHotnessTracker
	// planFeedback tracks BADPLAN observations, automatic rewrite backoff, and online cost calibration.
	planFeedback planFeedbackController
	// speculativeLoops tracks live acceptance counts and chooses draft depths in Go for speculative WhileLoopOp functions.
	speculativeLoops speculativeLoopController
	// pagedKVPageSize enables opt-in paged KV rewriting on DefineFunction when positive.
	pagedKVPageSize atomic.Int64
	// pagedKV tracks router-managed paged KV pools, block allocators, and block tables per session.
	pagedKV pagedKVManager
	// recipeStore holds verified optimization recipes replayed in DefineFunction when non-nil.
	recipeStore atomic.Pointer[OptimizationRecipeStore]
	// pricingOptions holds the default owned-hardware pricing assumptions used in hardware estimates.
	pricingOptions machines.PricingOptions
	// pkgBuildDedup deduplicates concurrent local-agent package compilations.
	pkgBuildDedup *collections.Deduplicator[string, struct{}]
	// pendingImports tracks active modelstore weight imports awaiting Kubernetes compile handoff.
	pendingImports map[string]pendingImport
	// localJobs holds fallback Job snapshots for non-Kubernetes mode, weights-only imports, and cached artifacts.
	localJobs map[string]*pb.Job
	// jobLoop runs the periodic background import-job reconciliation loop.
	jobLoop reconcileLoop
	// closed reports whether Server.Close has been called.
	closed bool
}

// UsePricingOptions sets the default owned-hardware pricing assumptions used
// when computing hardware cost estimates for the management UI and static site.
func (s *Server) UsePricingOptions(opts machines.PricingOptions) {
	s.mu.Lock()
	s.pricingOptions = opts
	s.mu.Unlock()
}

// UsePagedKVPageSize configures the opt-in physical page size in tokens for
// automatic paged KV rewriting and pool management on DefineFunction graphs.
// A non-positive value disables paged KV rewriting.
func (s *Server) UsePagedKVPageSize(pageSize int64) {
	if pageSize < 0 {
		pageSize = 0
	}
	s.pagedKVPageSize.Store(pageSize)
}

// UseOptimizationRecipeStore configures the store consulted during
// DefineFunction to replay verified optimization recipes. Passing nil disables
// recipe replay.
func (s *Server) UseOptimizationRecipeStore(store *OptimizationRecipeStore) {
	s.recipeStore.Store(store)
}

// CostModelCalibrator returns the router's shared per-hardware LatencyCostModel calibrator.
func (s *Server) CostModelCalibrator() *CostModelCalibrator {
	return &s.costCalibrator
}

func (s *Server) pricingOptionsSnapshot() machines.PricingOptions {
	s.mu.RLock()
	opts := s.pricingOptions
	s.mu.RUnlock()
	return opts
}

// errNoExecutor: no executor pod exists for the model on this router
// and the caller may not create one (only LoadModel, which knows the
// model's size, creates pods).
var errNoExecutor = stderrors.New("no executor for this model; call LoadModel")

const (
	annotationWeightBytes    = "vxpu.gke-labs.dev/weight-bytes"
	annotationAccelerator    = "vxpu.gke-labs.dev/accelerator"
	annotationImage          = "vxpu.gke-labs.dev/image"
	annotationAgentImage     = "vxpu.gke-labs.dev/agent-image"
	annotationAgentMountMode = "vxpu.gke-labs.dev/agent-mount-mode"
	annotationStore          = "vxpu.gke-labs.dev/store"
	annotationAgentMTLS      = "vxpu.gke-labs.dev/agent-mtls"

	agentServiceAccountName = "vxpu-agent"
	agentTLSVolumeName      = "vxpu-tls"
	agentTLSMountPath       = "/var/run/vxpu/tls"
)

func NewServer(clientset kubernetes.Interface, namespace, imageName, accelerator string) *Server {
	bs, err := blobserver.NewServer("/tmp/vxpu-cache", 8080)
	if err != nil {
		klog.Errorf("Failed to initialize blobserver: %v", err)
	} else {
		bs.Start()
	}

	s := &Server{
		clientset:            clientset,
		namespace:            namespace,
		imageName:            imageName,
		accelerator:          accelerator,
		peerToModel:          make(map[string]string),
		conns:                make(map[string]*grpc.ClientConn),
		blobServer:           bs,
		executorPort:         50051,
		agentPort:            50052,
		externalModel:        make(map[string]string),
		modelEndpoint:        make(map[string]string),
		loadedTags:           make(map[string]string),
		keyModel:             make(map[string]modelRef),
		registeredModels:     make(map[string]modelRef),
		models:               make(map[string]modelState),
		instanceMetrics:      make(map[string]instanceLiveMetrics),
		vocabs:               make(map[string]*pb.GetVocabResponse),
		flights:              collections.NewDeduplicator[string, string](),
		compileResources:     defaultCompileResources(),
		compilePoll:          5 * time.Second,
		compileUnschedulable: 5 * time.Minute,
		compileFailureTTL:    defaultCompileFailureTTL,
		workerEndpoints:      make(map[string]workerEndpoint),
		workerReservations:   make(map[string]*workerPodReservation),
		workerCreateTimeout:  defaultWorkerCreateTimeout,
		pricingOptions:       machines.DefaultPricingOptions(),
		pkgBuildDedup:        collections.NewDeduplicator[string, struct{}](),
		pendingImports:       make(map[string]pendingImport),
		localJobs:            make(map[string]*pb.Job),
	}
	s.planFeedback.calibrator = &s.costCalibrator
	s.planFeedback.hotness = &s.functionHotness
	s.reconciler = NewModelReconciler(s)
	s.reconciler.Start(context.Background())
	return s
}

// modelStanding is the verification standing of a model on the router.
type modelStanding int

const (
	standingUnchecked modelStanding = iota
	standingPassed
	standingRefused
)

func (s modelStanding) String() string {
	switch s {
	case standingPassed:
		return "passed"
	case standingRefused:
		return "refused"
	default:
		return "unchecked"
	}
}

// modelState records a model's verification standing, refusal reason, and registered plan and golden facts.
type modelState struct {
	// standing is the verification standing of the model.
	standing modelStanding

	// err is the token mismatch error recorded when standing is standingRefused.
	err error

	// hints is the registered plan key used when the model was loaded.
	hints string

	// golden is the golden file digest used when the model was loaded.
	golden string
}

func (s *Server) modelStanding(modelKey string) modelState {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.models[modelKey]
}

func (s *Server) setModelStanding(modelKey string, standing modelStanding, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.models == nil {
		s.models = make(map[string]modelState)
	}
	st := s.models[modelKey]
	st.standing = standing
	st.err = err
	s.models[modelKey] = st
}

// UseWeightStore makes the router keep weights in modelstore instead of
// its own cache; nil keeps the router's cache.
func (s *Server) UseWeightStore(ws *weightstore.Client) {
	s.weightStore = ws
}

// UseLocalAgent directs reconciler-managed loads to a pre-started vxpu-agent
// at addr (host:port) instead of creating Kubernetes executor pods.
func (s *Server) UseLocalAgent(addr string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.localAgent = strings.TrimSpace(addr)
}

func (s *Server) hasLocalAgent() bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.localAgent != ""
}

func (s *Server) forgetLocalModel(modelKey string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.vocabs, modelKey)
	delete(s.instanceMetrics, modelKey)
	for tag, key := range s.loadedTags {
		if key == modelKey {
			delete(s.loadedTags, tag)
		}
	}
}

// UseAgentCredentials sets the gRPC transport credentials used when dialing
// vxpu-agent and executor gRPC servers. When creds is nil, the router dials
// agents and executors over plaintext.
func (s *Server) UseAgentCredentials(creds credentials.TransportCredentials) {
	s.agentCreds = creds
}

// rewriteViaWeightStore makes every file of the manifest present in
// modelstore (which fetches what it lacks from the manifest's sources)
// and points the sources at modelstore's blob URLs. Files are handled
// concurrently; modelstore de-duplicates and serializes the actual
// downloads. The manifest goes through the typed Manifest, whose config
// and tensors are raw JSON, so every byte the router does not touch is
// reproduced verbatim (a generic decode would turn 30.0 into 30, which
// transformers rejects where it expects a float).
func (s *Server) rewriteViaWeightStore(ctx context.Context, manifestJSON string, external bool) (string, error) {
	var manifest pb.Manifest
	if err := json.Unmarshal([]byte(manifestJSON), &manifest); err != nil {
		return "", fmt.Errorf("parsing manifest: %w", err)
	}
	if len(manifest.Files) == 0 {
		return "", fmt.Errorf("manifest has no files")
	}
	type result struct {
		sha, url string
		err      error
	}
	results := make(chan result, len(manifest.Files))
	for sha, file := range manifest.Files {
		go func(sha, src string) {
			url, err := s.weightStore.Ensure(ctx, sha, src)
			results <- result{sha, url, err}
		}(sha, file.Source)
	}
	var errs []string
	for range manifest.Files {
		r := <-results
		if r.err != nil {
			errs = append(errs, r.err.Error())
			continue
		}
		url := r.url
		if external && s.externalModelstoreURL != "" {
			// an executor outside the cluster cannot reach modelstore's
			// Service: the same blob at the address it can reach
			url = s.externalModelstoreURL + strings.TrimPrefix(url, s.weightStore.URL())
		}
		file := manifest.Files[r.sha]
		file.Source = url
		manifest.Files[r.sha] = file
	}
	if len(errs) > 0 {
		return "", fmt.Errorf("weight store: %s", strings.Join(errs, "; "))
	}
	out, err := json.Marshal(manifest)
	if err != nil {
		return "", fmt.Errorf("serializing manifest: %w", err)
	}
	return string(out), nil
}

// executorConn returns a pooled connection to the executor at endpoint.
func (s *Server) executorConn(endpoint string) (*grpc.ClientConn, error) {
	if endpoint == "" {
		return nil, status.Errorf(codes.InvalidArgument, "executor address cannot be empty")
	}
	s.mu.RLock()
	conn, ok := s.conns[endpoint]
	s.mu.RUnlock()
	if ok {
		return conn, nil
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if conn, ok := s.conns[endpoint]; ok {
		return conn, nil
	}
	conn, err := dialExecutor(endpoint, s.agentCreds)
	if err != nil {
		return nil, status.Errorf(codes.Internal, "failed to connect to executor: %v", err)
	}
	if s.conns == nil {
		s.conns = make(map[string]*grpc.ClientConn)
	}
	s.conns[endpoint] = conn
	return conn, nil
}

// executorClient returns an ExecutorClient for the executor serving modelKey,
// reusing the router's pooled connection.
func (s *Server) executorClient(ctx context.Context, modelKey string) (pb.ExecutorClient, error) {
	endpoint, err := s.executorEndpoint(ctx, modelKey)
	if err != nil {
		return nil, err
	}
	conn, err := s.executorConn(endpoint)
	if err != nil {
		return nil, err
	}
	return pb.NewExecutorClient(conn), nil
}

// agentEndpoint resolves an agent target to host:port. When host already
// includes a port, agentEndpoint returns it unchanged; otherwise it appends
// agentPort.
func (s *Server) agentEndpoint(host string) string {
	_, _, err := net.SplitHostPort(host)
	if err != nil {
		return net.JoinHostPort(host, strconv.Itoa(s.agentPort))
	}
	return host
}

// agentConn returns a pooled connection to the agent on the pod or host.
func (s *Server) agentConn(host string) (*grpc.ClientConn, error) {
	if host == "" {
		return nil, status.Errorf(codes.InvalidArgument, "agent host cannot be empty")
	}
	endpoint := s.agentEndpoint(host)
	s.mu.RLock()
	conn, ok := s.conns[endpoint]
	s.mu.RUnlock()
	if ok {
		return conn, nil
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if conn, ok := s.conns[endpoint]; ok {
		return conn, nil
	}
	conn, err := s.dialAgent(endpoint)
	if err != nil {
		return nil, status.Errorf(codes.Internal, "failed to connect to agent at %s: %v", endpoint, err)
	}
	if s.conns == nil {
		s.conns = make(map[string]*grpc.ClientConn)
	}
	s.conns[endpoint] = conn
	return conn, nil
}

func (s *Server) dialAgent(endpoint string) (*grpc.ClientConn, error) {
	if s.agentDialer != nil {
		return s.agentDialer(endpoint)
	}
	creds := s.agentCreds
	if creds == nil {
		creds = insecure.NewCredentials()
	}
	return grpc.NewClient(
		endpoint,
		grpc.WithTransportCredentials(creds),
	)
}

// executorKeepAliveSeconds returns how long an executor keeps an idle model
// loaded (seconds, default 3600), read from VXPU_EXECUTOR_KEEP_ALIVE.
func executorKeepAliveSeconds() int32 {
	if v := os.Getenv("VXPU_EXECUTOR_KEEP_ALIVE"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return int32(n)
		}
	}
	return 3600
}

// executorProcessName is the unified runtime process name registered on
// vxpu-agent serving both Executor and TensorWorker over one endpoint.
const executorProcessName = "executor"

// startRuntime asks the agent at host to start the unified executor runtime,
// syncs any already-tracked TensorWorker endpoint for that host if its port
// changed, and returns the published endpoint (host:port) from the process table.
func (s *Server) startRuntime(ctx context.Context, host string) (string, error) {
	endpoint, err := s.startAgentProcess(ctx, host, executorProcessName)
	if err != nil {
		return "", err
	}
	s.syncWorkerEndpointIfTracked(ctx, host, endpoint)
	return endpoint, nil
}

// startAgentProcess asks the agent at host to start process and returns its
// published endpoint (host:port) from the process table.
func (s *Server) startAgentProcess(ctx context.Context, host, process string, opts ...grpc.CallOption) (string, error) {
	conn, err := s.agentConn(host)
	if err != nil {
		return "", err
	}
	client := pb.NewAgentClient(conn)
	keepAlive := executorKeepAliveSeconds()
	resp, err := client.StartProcess(ctx, &pb.StartProcessRequest{
		Id:               process,
		Process:          process,
		KeepAliveSeconds: &keepAlive,
	}, opts...)
	if err != nil {
		return "", err
	}
	endpoint := resp.GetStatus().GetEndpoint()
	if endpoint == "" {
		return "", status.Errorf(codes.Internal, "agent at %s started serving process %q but published an empty endpoint", host, process)
	}
	return endpoint, nil
}

// RemoveExecutor closes the connection to the executor at endpoint and drops
// what the router knows about it, including any worker endpoints and sessions
// bound to that runtime.
func (s *Server) RemoveExecutor(ctx context.Context, endpoint string) {
	s.mu.Lock()
	s.removeExecutorLocked(ctx, endpoint)
	s.mu.Unlock()
	s.pruneWorkerSessionsForEndpoint(ctx, "", endpoint)
}

func (s *Server) removeExecutorLocked(ctx context.Context, endpoint string) {
	if conn, ok := s.conns[endpoint]; ok {
		if err := conn.Close(); err != nil {
			klog.FromContext(ctx).Error(err, "closing executor connection", "endpoint", endpoint)
		}
		delete(s.conns, endpoint)
	}
	if s.localAgent == "" {
		host, _, err := net.SplitHostPort(endpoint)
		if err != nil {
			host = endpoint
		}
		agentEndpoint := net.JoinHostPort(host, strconv.Itoa(s.agentPort))
		if aConn, ok := s.conns[agentEndpoint]; ok {
			if err := aConn.Close(); err != nil {
				klog.FromContext(ctx).Error(err, "closing agent connection", "endpoint", agentEndpoint)
			}
			delete(s.conns, agentEndpoint)
		}
	}
	for host, ep := range s.workerEndpoints {
		if ep.endpoint == endpoint {
			delete(s.workerEndpoints, host)
		}
	}
	delete(s.executors, endpoint)
	delete(s.expertHolders, endpoint)
}

// Close stops the reconcile loops, closes all pooled connections to executors,
// and closes the local blob server. Close leaves executor pods running so a
// restarted router can adopt them.
func (s *Server) Close() error {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
	s.jobLoop.stop()
	s.workerSessionLoop.stop()
	if s.reconciler != nil {
		s.reconciler.Stop()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	var errs []error
	for endpoint, conn := range s.conns {
		if err := conn.Close(); err != nil {
			errs = append(errs, fmt.Errorf("closing executor connection to %s: %w", endpoint, err))
		}
		delete(s.conns, endpoint)
	}
	if s.blobServer != nil {
		if err := s.blobServer.Close(); err != nil && !stderrors.Is(err, net.ErrClosed) {
			errs = append(errs, fmt.Errorf("closing blobserver: %w", err))
		}
	}
	return stderrors.Join(errs...)
}

// Reconciler returns the model reconciler managing loading for this server.
func (s *Server) Reconciler() *ModelReconciler {
	return s.reconciler
}

// InstanceStatus reports the current reconciliation status of an instance key.
func (s *Server) InstanceStatus(key string) InstanceStatus {
	if s.reconciler == nil {
		return InstanceStatus{Phase: InstancePhaseNotLoaded}
	}
	return s.reconciler.Status(key)
}

// ModelStatus reports the current reconciliation status of modelKey.
func (s *Server) ModelStatus(modelKey string) InstanceStatus {
	return s.InstanceStatus(modelKey)
}

// splitSessionID parses the routed "modelKey:backendSessionID" form.
func splitSessionID(sessionID string) (string, string, error) {
	parts := strings.SplitN(sessionID, ":", 2)
	if len(parts) != 2 {
		return "", "", status.Errorf(codes.InvalidArgument, "invalid routed session ID format; expected 'modelKey:sessionID'")
	}
	return parts[0], parts[1], nil
}

func getPeerKey(ctx context.Context) string {
	if p, ok := peer.FromContext(ctx); ok {
		return p.Addr.String()
	}
	return "unknown"
}

// placementAnnotations records what a pod was sized for, so a later
// LoadModel can tell whether an existing pod fits the model and runs the expected image, store, and mTLS mode.
func placementAnnotations(p Placement, image, storeURL string, agentMTLS bool) map[string]string {
	m := map[string]string{
		annotationWeightBytes: strconv.FormatInt(p.WeightBytes, 10),
		annotationAccelerator: p.Accelerator,
	}
	if image != "" {
		m[annotationImage] = image
	}
	if storeURL != "" {
		m[annotationStore] = storeURL
	}
	if agentMTLS {
		m[annotationAgentMTLS] = "true"
	}
	return m
}

// placementMatches reports whether an existing pod was created for
// this placement, image, modelstore URL, and mTLS mode. Pods without annotations
// (created before they were recorded) are kept.
func placementMatches(pod *corev1.Pod, p Placement, image, storeURL string, agentMTLS bool) bool {
	weight, ok := pod.Annotations[annotationWeightBytes]
	if !ok {
		return true
	}
	if weight != strconv.FormatInt(p.WeightBytes, 10) ||
		pod.Annotations[annotationAccelerator] != p.Accelerator {
		return false
	}
	if image != "" {
		recordedImage, ok := pod.Annotations[annotationImage]
		if !ok || recordedImage != image {
			return false
		}
	}
	if pod.Annotations[annotationStore] != storeURL {
		return false
	}
	wantMTLS := ""
	if agentMTLS {
		wantMTLS = "true"
	}
	if pod.Annotations[annotationAgentMTLS] != wantMTLS {
		return false
	}
	return true
}

func (s *Server) executorAnnotations(p Placement, runtimeImg, storeURL string, agentMTLS bool) map[string]string {
	m := placementAnnotations(p, runtimeImg, storeURL, agentMTLS)
	s.annotateAgentOverlay(m)
	return m
}

func (s *Server) executorPodMatches(pod *corev1.Pod, p Placement, runtimeImg, storeURL string, agentMTLS bool) bool {
	if !placementMatches(pod, p, runtimeImg, storeURL, agentMTLS) {
		return false
	}
	if _, ok := pod.Annotations[annotationWeightBytes]; !ok {
		return true
	}
	agentImg, mode := s.agentOverlayConfig()
	wantMode := ""
	if agentImg != "" {
		wantMode = string(mode)
	}
	return pod.Annotations[annotationAgentImage] == agentImg &&
		pod.Annotations[annotationAgentMountMode] == wantMode
}

func (s *Server) weightStoreURL() string {
	if s.weightStore == nil {
		return ""
	}
	return s.weightStore.URL()
}

// getOrStartPods returns the pod IPs (ordered worker 0..N-1) of the executor
// pod or multi-host TPU slice serving modelID using the server's target
// runtime image. With a placement (LoadModel) it creates the pod or multi-host
// slice if absent and recreates it if existing pods were sized for a different
// placement or image; without one (NewSession/Chat) it only finds existing
// running pods and otherwise returns errNoExecutor.
func (s *Server) getOrStartPods(ctx context.Context, modelID string, want *Placement) ([]string, error) {
	return s.getOrStartPodsWithRuntime(ctx, modelID, want, s.runtimeImage())
}

// getOrStartPodsWithRuntime returns the pod IPs (ordered worker 0..N-1) for
// modelID using runtimeImg, managing either a single pod or a coordinated
// multi-host TPU slice and cleaning up stale resources across transitions.
func (s *Server) getOrStartPodsWithRuntime(ctx context.Context, modelID string, want *Placement, runtimeImg string) ([]string, error) {
	log := klog.FromContext(ctx)
	if modelID == "" {
		return nil, fmt.Errorf("modelID cannot be empty")
	}

	s.mu.RLock()
	localAgent := s.localAgent
	s.mu.RUnlock()
	if localAgent != "" {
		return []string{localAgent}, nil
	}

	if s.clientset == nil {
		return nil, fmt.Errorf("no Kubernetes clientset or local agent configured on router")
	}
	if runtimeImg == "" {
		runtimeImg = s.runtimeImage()
	}
	if runtimeImg == "" {
		return nil, fmt.Errorf("no executor image configured on router")
	}

	if want == nil {
		return s.lookupRunningExecutorPods(ctx, modelID)
	}
	if want.IsMultiHostTPU() {
		return s.getOrStartTPUSlice(ctx, modelID, *want, runtimeImg)
	}

	// Single-pod placement: remove any stale multi-host slice pods and headless
	// Service left over from a previous multi-host TPU placement.
	existingPods, err := s.listExecutorPods(ctx, modelID)
	if err != nil {
		return nil, err
	}
	podName := executorPodName(modelID)
	var pod *corev1.Pod
	var staleSlicePods []*corev1.Pod
	for _, p := range existingPods {
		if p.Name == podName {
			pod = p
		} else {
			staleSlicePods = append(staleSlicePods, p)
		}
	}
	if len(staleSlicePods) > 0 {
		log.Info("Deleting stale multi-host slice resources before single-pod placement", "modelID", modelID, "count", len(staleSlicePods))
		// Delete the headless Service before slice pods so a transient Service
		// delete failure still finds staleSlicePods on retry instead of leaking.
		if err := s.deleteExecutorHeadlessService(ctx, modelID); err != nil {
			return nil, err
		}
		if err := s.deleteExecutorPods(ctx, staleSlicePods, true); err != nil {
			return nil, err
		}
	}

	storeURL := s.weightStoreURL()
	agentMTLS := s.agentCreds != nil
	if pod != nil {
		log.Info("Found existing pod", "pod", podName, "phase", pod.Status.Phase)
		recreate := ""
		switch {
		case !s.executorPodMatches(pod, *want, runtimeImg, storeURL, agentMTLS):
			recreate = "existing pod was sized for a different placement, image, agent overlay, store, or mTLS mode"
		case podNeedsRecreation(pod):
			recreate = "existing pod is in bad state"
		case pod.Status.Phase == corev1.PodRunning && pod.Status.PodIP != "":
			return []string{pod.Status.PodIP}, nil
		}
		if recreate != "" {
			log.Info("Deleting executor pod", "pod", podName, "phase", pod.Status.Phase, "reason", recreate)
			if err := s.deleteExecutorPods(ctx, []*corev1.Pod{pod}, true); err != nil {
				return nil, err
			}
			pod = nil
		}
	}

	// Create a new Pod if it didn't exist or was deleted.
	if pod == nil {
		if len(staleSlicePods) == 0 && s.hasMultiHostTPU() {
			if err := s.deleteExecutorHeadlessService(ctx, modelID); err != nil {
				return nil, err
			}
		}
		placement := *want
		agentImg, _ := s.agentOverlayConfig()
		log.Info("Creating a new executor pod", "pod", podName, "image", runtimeImg, "agentImage", agentImg,
			"accelerator", placement.Accelerator, "weightBytes", placement.WeightBytes,
			"cpu", placement.CPU.String(), "memory", placement.Memory.String(),
			"reason", placement.Reason)

		newPod := s.buildExecutorPod(modelID, placement, runtimeImg, storeURL, agentMTLS, 0, 1)
		if _, err := s.clientset.CoreV1().Pods(s.namespace).Create(ctx, newPod, metav1.CreateOptions{}); err != nil && !errors.IsAlreadyExists(err) {
			return nil, fmt.Errorf("failed to create pod: %w", err)
		}
	}

	return s.waitForPodIPs(ctx, modelID, []string{podName})
}

func grpcError(err error) error {
	if status.Code(err) != codes.Unknown {
		return err
	}
	return status.FromContextError(err).Err()
}

func fallbackFailureError(err error) error {
	if status.Code(err) != codes.Unknown {
		return err
	}
	return status.Errorf(codes.FailedPrecondition, "%v", err)
}

func strictFallbackError(model string, st InstanceStatus) error {
	if st.LastError != nil {
		return fallbackFailureError(st.LastError)
	}
	return status.Errorf(codes.FailedPrecondition, "model %s is still loading (compiling AOTInductor packages for compiled plan)", model)
}

func statusToError(st InstanceStatus, waitErr error, allowFallback bool) error {
	if waitErr != nil {
		return grpcError(waitErr)
	}
	if st.Phase == InstancePhaseRefused || st.Phase == InstancePhaseFailed {
		if st.LastError != nil && status.Code(st.LastError) != codes.Unknown {
			return st.LastError
		}
		if st.Phase == InstancePhaseRefused {
			return status.Errorf(codes.FailedPrecondition, "golden check failed: %v", st.LastError)
		}
		return status.Errorf(codes.Internal, "%v", st.LastError)
	}
	if !allowFallback && st.ServingFallback && st.LastError != nil {
		return fallbackFailureError(st.LastError)
	}
	return nil
}

// reconcileAndWait records desired state with the reconciler and waits within
// ctx until the instance reaches Passed, Refused, or Failed. When allowFallback
// is false, it waits until the optimal compiled plan is active (or compilation
// fails).
func (s *Server) reconcileAndWait(ctx context.Context, desired InstanceDesired, allowFallback bool) (InstanceStatus, error) {
	gen := s.reconciler.SetDesired(desired)
	var (
		st  InstanceStatus
		err error
	)
	if allowFallback {
		st, err = s.reconciler.Wait(ctx, desired.Key, gen)
	} else {
		st, err = s.reconciler.WaitCompiled(ctx, desired.Key, gen)
	}
	if err := statusToError(st, err, allowFallback); err != nil {
		return st, err
	}
	return st, nil
}

func (s *Server) LoadModel(ctx context.Context, req *pb.LoadModelRequest) (*pb.LoadModelResponse, error) {
	for _, owned := range routerOwnedSwitches {
		if _, set := req.Plan[owned]; set {
			return nil, status.Errorf(codes.InvalidArgument, "%s is the router's to set (it wires the executors it starts), not a client's to set", owned)
		}
	}
	if len(req.Plan) > 0 { // sessions find their executor by the artifact alone (modelKey), so one plan per artifact
		return nil, status.Error(codes.InvalidArgument, "a plan comes with a model loaded by name (vxpu import --plan), not with an artifact")
	}
	if err := kernelplan.ValidatePlanGoal(req.Goal); err != nil {
		return nil, status.Errorf(codes.InvalidArgument, "%v", err)
	}
	if req.PlanFile != nil {
		if err := kernelplan.EnsurePlanIdentity(req.PlanFile); err != nil {
			return nil, status.Errorf(codes.InvalidArgument, "plan identity: %v", err)
		}
	}
	modelKey := artifactKey(req.ManifestJson)
	if peerKey := getPeerKey(ctx); peerKey != "unknown" {
		s.mu.Lock()
		s.peerToModel[peerKey] = modelKey
		s.mu.Unlock()
	}
	modelName := modelFromManifest(req.ManifestJson)
	golden, err := s.getGolden(ctx, modelName)
	if err != nil {
		return nil, status.Errorf(codes.Unavailable, "reading golden file for %s: %v", modelName, err)
	}
	allowFallback := allowFallbackEnabled(req.AllowFallback)
	st, err := s.reconcileAndWait(ctx, InstanceDesired{Key: modelKey, Model: modelName, Request: req, Golden: golden}, allowFallback)
	if err != nil {
		return nil, err
	}
	return &pb.LoadModelResponse{Success: true, ServingFallback: st.ServingFallback}, nil
}

// artifactKey identifies an artifact by its manifest (as shipped).
func artifactKey(manifestJSON string) string {
	h := sha256.Sum256([]byte(manifestJSON))
	return hex.EncodeToString(h[:16])
}

// manifestAllFileSources reports whether manifestJSON declares at least one
// file entry and every file entry uses a local file:// source URL.
func manifestAllFileSources(manifestJSON string) bool {
	var m struct {
		Files map[string]struct {
			Source string `json:"source"`
		} `json:"files"`
	}
	if err := json.Unmarshal([]byte(manifestJSON), &m); err != nil || len(m.Files) == 0 {
		return false
	}
	for _, f := range m.Files {
		if !strings.HasPrefix(f.Source, "file://") {
			return false
		}
	}
	return true
}

// rewriteManifest rewrites weight URLs in manifestJSON to local storage (weightstore or blobserver).
func (s *Server) rewriteManifest(ctx context.Context, manifestJSON string, external bool) (string, error) {
	if s.weightStore != nil {
		rewritten, err := s.rewriteViaWeightStore(ctx, manifestJSON, external && len(s.externalExecutors) > 0)
		if err != nil {
			return "", status.Errorf(codes.Internal, "weight store: %v", err)
		}
		return rewritten, nil
	}
	if s.blobServer == nil || (s.hasLocalAgent() && manifestAllFileSources(manifestJSON)) {
		return manifestJSON, nil
	}
	rewritten, err := s.blobServer.CacheAndRewriteManifest(ctx, manifestJSON, getRouterIP())
	if err != nil {
		return "", status.Errorf(codes.Internal, "failed to cache and rewrite manifest: %v", err)
	}
	return rewritten, nil
}

// loadExternalArtifact places an artifact on an external executor (#357),
// runs planFor when set, ships the rewritten manifest, and verifies golden output.
func (s *Server) loadExternalArtifact(ctx context.Context, req *pb.LoadModelRequest,
	planFor func(context.Context, *executorInfo, string, *planpb.PlanFile) map[string]string) (string, error) {
	log := klog.FromContext(ctx)
	modelKey := artifactKey(req.ManifestJson)

	log.Info("Loading artifact", "model_key", modelKey, "external", true, "plan", planSwitches(req.Plan))

	rewrittenManifestJSON, err := s.rewriteManifest(ctx, req.ManifestJson, true)
	if err != nil {
		return "", err
	}

	reqCopy := proto.CloneOf(req)
	reqCopy.ManifestJson = rewrittenManifestJSON

	endpoint := s.pickExternalExecutor(modelKey)
	log.Info("Placing on an external executor", "model_key", modelKey, "address", endpoint)
	s.mu.RLock()
	previous := s.externalModel[endpoint]
	s.mu.RUnlock()
	if previous != "" && previous != modelKey {
		log.Info("Evicting previous model from external executor", "previous", previous, "new_model", modelKey, "address", endpoint)
		s.forgetModel(previous, endpoint)
	}

	conn, err := s.executorConn(endpoint)
	if err != nil {
		return "", status.Errorf(codes.Internal, "failed to connect to executor: %v", err)
	}

	client := pb.NewExecutorClient(conn)
	info, err := s.waitForExecutor(ctx, client, endpoint)
	if err != nil {
		return "", err
	}
	if req.ManifestJson != "" && reqCopy.PlanFile == nil {
		var store kernelplan.PackageStore
		if s.weightStore != nil {
			store = s.weightStore
		}
		planFile, err := emitPlanForExecutorInfo(ctx, info, nil, store, req)
		if err != nil {
			return "", err
		}
		reqCopy.PlanFile = planFile
	}
	if len(planPackageKeys(reqCopy.GetPlanFile())) > 0 {
		return "", status.Error(codes.FailedPrecondition, "plan names compiled packages but executor has no agent to stage them")
	}
	if planFor != nil {
		reqCopy.Plan = stripPlanReplacedSwitches(planFor(ctx, info, reqCopy.ManifestJson, reqCopy.PlanFile), reqCopy.PlanFile)
	} else {
		reqCopy.Plan = stripPlanReplacedSwitches(reqCopy.Plan, reqCopy.PlanFile)
	}

	log.Info("Loading model on external executor", "model_key", modelKey, "endpoint", endpoint, "plan_hash", reqCopy.GetPlanFile().GetPlanHash())
	if _, loadErr := client.LoadModel(ctx, reqCopy); loadErr != nil {
		return "", loadErr
	}

	modelName := modelFromManifest(req.ManifestJson)
	golden, err := s.getGolden(ctx, modelName)
	if err != nil {
		return "", status.Errorf(codes.Unavailable, "reading golden file for %s: %v", modelName, err)
	}
	if golden != nil {
		if err := s.verifyGolden(ctx, client, modelKey, golden); err != nil {
			if ctx.Err() != nil {
				return "", status.FromContextError(ctx.Err()).Err()
			}
			var mismatch *kernelplan.TokenMismatchError
			if stderrors.As(err, &mismatch) {
				log.Error(err, "Golden check failed", "model", modelName)
				s.setModelStanding(modelKey, standingRefused, err)
				return "", status.Errorf(codes.FailedPrecondition, "golden check failed: %v", err)
			}
			log.Error(err, "Golden check execution error", "model", modelName)
			return "", status.Errorf(codes.Unavailable, "running golden check: %v", err)
		}
		log.Info("Golden check passed", "model", modelName)
	} else {
		log.Info("No golden file for model; skipping verification", "model", modelName)
	}

	s.setModelStanding(modelKey, standingPassed, nil)
	s.placedExternally(modelKey, endpoint)
	log.Info("Successfully loaded model on executor", "model_key", modelKey, "endpoint", endpoint)
	return modelKey, nil
}

// modelFromManifest extracts the model name or repository from a manifest JSON.
func modelFromManifest(manifestJSON string) string {
	var m struct {
		Source struct {
			Repo string `json:"repo"`
		} `json:"source"`
		Model string `json:"model"`
	}
	if err := json.Unmarshal([]byte(manifestJSON), &m); err != nil {
		return ""
	}
	if m.Source.Repo != "" {
		return m.Source.Repo
	}
	return m.Model
}

// waitForReady waits until client.GetLoad reports LOAD_STATE_READY or failure.
func (s *Server) waitForReady(ctx context.Context, client pb.ExecutorClient) error {
	log := klog.FromContext(ctx)
	deadline := time.Now().Add(10 * time.Minute)
	for time.Now().Before(deadline) {
		resp, err := client.GetLoad(ctx, &pb.GetLoadRequest{})
		if err != nil {
			log.V(2).Info("Waiting for executor GetLoad", "error", err)
		} else {
			switch resp.State {
			case pb.LoadState_LOAD_STATE_READY:
				return nil
			case pb.LoadState_LOAD_STATE_FAILED:
				return fmt.Errorf("model load failed on executor: %s", resp.Error)
			}
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(200 * time.Millisecond):
		}
	}
	return fmt.Errorf("timed out waiting for executor to become ready")
}

// verifyGolden sends each golden prompt through the executor's ordinary serving
// call (NewSession and streaming Execute), collects the produced tokens, and compares
// them against golden. A mismatch returns an error naming the prompt and position.
func (s *Server) verifyGolden(ctx context.Context, client pb.ExecutorClient, modelKey string, golden *planpb.GoldenFile) error {
	if err := s.waitForReady(ctx, client); err != nil {
		return err
	}
	var produced [][]int32
	for i, prompt := range golden.Prompts {
		sessResp, err := client.NewSession(ctx, &pb.NewSessionRequest{})
		if err != nil {
			return fmt.Errorf("golden prompt %d: new session: %w", i, err)
		}
		n := int32(golden.TokensPerPrompt)
		if n <= 0 {
			n = 32
		}
		doSample := false
		temp := float32(0)
		stream, err := client.Execute(ctx, &pb.ExecuteRequest{
			Request: &pb.GenerateRequest{
				SessionId:    sessResp.GetSessionId(),
				InputIds:     prompt.Ids,
				MaxNewTokens: &n,
				DoSample:     &doSample,
				Temperature:  &temp,
			},
		})
		if err != nil {
			return fmt.Errorf("golden prompt %d: execute: %w", i, err)
		}
		var tokens []int32
		for {
			resp, err := stream.Recv()
			if err != nil {
				if stderrors.Is(err, io.EOF) {
					break
				}
				return fmt.Errorf("golden prompt %d: stream: %w", i, err)
			}
			if r := resp.GetResponse(); r != nil {
				tokens = append(tokens, r.GetTokenIds()...)
				if r.GetDone() {
					break
				}
			}
		}
		produced = append(produced, tokens)
	}
	return kernelplan.CompareTokens(golden, produced)
}

func (s *Server) modelLabel(modelKey, requestedModel string) string {
	if requestedModel != "" {
		return requestedModel
	}
	s.mu.RLock()
	name := s.keyModel[modelKey].Model
	s.mu.RUnlock()
	if name != "" {
		return name
	}
	if s.reconciler != nil {
		if d, ok := s.reconciler.Desired(modelKey); ok && d.Model != "" {
			return d.Model
		}
	}
	return modelKey
}

func (s *Server) isExternalModel(modelKey string) bool {
	s.mu.RLock()
	_, isExt := s.modelEndpoint[modelKey]
	s.mu.RUnlock()
	return isExt
}

func (s *Server) NewSession(ctx context.Context, req *pb.NewSessionRequest) (*pb.NewSessionResponse, error) {
	log := klog.FromContext(ctx)
	allowFallback := allowFallbackEnabled(req.AllowFallback)
	var modelKey string
	if req.Model != "" {
		key, err := s.loadByName(ctx, req.Model, req.Revision, allowFallback)
		if err != nil {
			return nil, err
		}
		modelKey = key
	} else {
		peerKey := getPeerKey(ctx)
		s.mu.RLock()
		key, exists := s.peerToModel[peerKey]
		s.mu.RUnlock()
		if !exists {
			return nil, status.Errorf(codes.FailedPrecondition, "no model has been loaded for this connection")
		}
		modelKey = key
		if s.reconciler != nil && !s.isExternalModel(modelKey) {
			st := s.reconciler.Status(modelKey)
			if st.Upgrading {
				var waitErr error
				st, waitErr = s.reconciler.Wait(ctx, modelKey, st.ObservedGeneration)
				if err := statusToError(st, waitErr, allowFallback); err != nil {
					return nil, err
				}
			}
			if !allowFallback {
				label := s.modelLabel(modelKey, req.Model)
				if (st.Phase == InstancePhaseLoading && st.CompilingPackages) || (st.Phase == InstancePhasePassed && st.ServingFallback) {
					return nil, strictFallbackError(label, st)
				}
			}
		}
	}

	log.Info("NewSession request for", "model_key", modelKey, "model", req.Model)

	endpoint, err := s.executorEndpoint(ctx, modelKey)
	if err != nil {
		return nil, err
	}
	conn, err := s.executorConn(endpoint)
	if err != nil {
		return nil, err
	}

	backendReq := &pb.NewSessionRequest{
		IncludeWorkerHandles: req.GetIncludeWorkerHandles(),
	}
	client := pb.NewExecutorClient(conn)
	sessResp, err := client.NewSession(ctx, backendReq)
	if err != nil && s.reconciler != nil && !s.isExternal(endpoint) {
		st := s.reconciler.Status(modelKey)
		moved := false
		if st.Upgrading {
			waited, waitErr := s.reconciler.Wait(ctx, modelKey, st.ObservedGeneration)
			if err := statusToError(waited, waitErr, allowFallback); err != nil {
				return nil, err
			}
			moved = true
		} else if cur := s.reconciler.Endpoint(modelKey); cur != "" && cur != endpoint {
			moved = true
		}
		if moved {
			endpoint, err = s.executorEndpoint(ctx, modelKey)
			if err != nil {
				return nil, err
			}
			conn, err = s.executorConn(endpoint)
			if err != nil {
				return nil, err
			}
			client = pb.NewExecutorClient(conn)
			sessResp, err = client.NewSession(ctx, backendReq)
		}
	}
	if err != nil {
		loadResp, loadErr := client.GetLoad(ctx, &pb.GetLoadRequest{})
		if loadErr != nil {
			log.Info("Failed to get load state after NewSession failure", "error", loadErr.Error())
			return nil, err
		}
		switch loadResp.State {
		case pb.LoadState_LOAD_STATE_NONE:
			if s.isExternal(endpoint) {
				s.forgetModel(modelKey, endpoint)
				return nil, status.Errorf(codes.FailedPrecondition, "%s is being reloaded (the executor no longer holds it)", req.Model)
			}
			// Reconciler-owned instance: a request observation never edits desired state.
			s.reconciler.Enqueue(modelKey)
			return nil, status.Errorf(codes.FailedPrecondition, "model is being reloaded (the executor no longer holds it)")
		case pb.LoadState_LOAD_STATE_LOADING:
			if req.Model != "" {
				return nil, status.Errorf(codes.FailedPrecondition, "%s is still loading", req.Model)
			}
			return nil, status.Errorf(codes.FailedPrecondition, "model still loading")
		case pb.LoadState_LOAD_STATE_FAILED:
			if s.isExternal(endpoint) {
				s.forgetModel(modelKey, endpoint)
				return nil, status.Errorf(codes.Unavailable, "%s failed to load on its executor; the next request loads it again: %s",
					req.Model, loadResp.Error)
			}
			// Reconciler-owned instance: a request observation never edits desired state.
			s.reconciler.Enqueue(modelKey)
			return nil, status.Errorf(codes.Internal, "model load failed: %s", loadResp.Error)
		case pb.LoadState_LOAD_STATE_READY:
			// The model finished loading between NewSession and GetLoad: retry once.
			if sessResp, err = client.NewSession(ctx, backendReq); err != nil {
				return nil, err
			}
		default:
			return nil, err
		}
	}

	servingFallback := false
	if s.reconciler != nil && !s.isExternal(endpoint) {
		st := s.reconciler.Status(modelKey)
		servingFallback = st.ServingFallback
		if !allowFallback && servingFallback {
			return nil, strictFallbackError(s.modelLabel(modelKey, req.Model), st)
		}
	}

	s.recordInstanceSession(modelKey, sessResp.SessionId)
	wrappedSessionID := fmt.Sprintf("%s:%s", modelKey, sessResp.SessionId)
	log.Info("Successfully created routed session", "wrapped_session_id", wrappedSessionID, "serving_fallback", servingFallback)
	resp := proto.CloneOf(sessResp)
	resp.SessionId = wrappedSessionID
	resp.ServingFallback = servingFallback
	return resp, nil
}

// proxyChat forwards a ChatRequest to the executor via ExecuteChat, sampling telemetry
// for stats if configured.
func (s *Server) proxyChat(ctx context.Context, modelKey, backendSessionID string, chatReq *pb.ChatRequest, telemetry pb.Telemetry) (*pb.ExecuteChatResponse, error) {
	if s.reconciler != nil && !s.isExternalModel(modelKey) {
		endTurn, ok := s.reconciler.BeginRequest(modelKey)
		if !ok {
			return nil, status.Error(codes.FailedPrecondition, "model is being reloaded (upgrading to compiled plan)")
		}
		defer endTurn()
	}
	endpoint, err := s.executorEndpoint(ctx, modelKey)
	if err != nil {
		return nil, err
	}
	conn, err := s.executorConn(endpoint)
	if err != nil {
		return nil, err
	}
	client := pb.NewExecutorClient(conn)

	backend := &pb.ExecuteChatRequest{
		Request:   proto.CloneOf(chatReq),
		Telemetry: telemetry,
	}
	backend.Request.SessionId = backendSessionID
	ref, executor, recorded := s.statsTarget(modelKey)
	asked := backend.GetTelemetry() != pb.Telemetry_TELEMETRY_NONE
	if recorded && !asked && s.stats.sampleTelemetry() {
		backend.Telemetry = pb.Telemetry_TELEMETRY_SUMMARY
	}
	resp, err := client.ExecuteChat(ctx, backend)
	if err != nil {
		return nil, err
	}
	if s.reconciler != nil {
		s.reconciler.Touch(modelKey)
	}
	s.recordInstanceSession(modelKey, backendSessionID)
	innerResp := resp.GetResponse()
	if innerResp != nil {
		s.recordInstanceMetrics(modelKey, innerResp.Generated, float64(innerResp.MsPerToken))
	}
	if !recorded {
		return resp, nil
	}
	r := newRecord(ref, executor, "chat")
	if innerResp != nil {
		r.PromptTokens, r.PrefilledTokens = innerResp.SessionTokens-innerResp.Generated, innerResp.NewPromptTokens
		r.Generated, r.PrefillMs, r.MsPerToken = innerResp.Generated, innerResp.PrefillMs, innerResp.MsPerToken
		r.FinishReason = innerResp.GetFinishReason().Label()
		r.PeakGPUBytes = innerResp.PeakGpuBytes
	}
	if resp.TelemetryJson != "" {
		r.Telemetry = json.RawMessage(resp.TelemetryJson)
	}
	s.stats.record(ctx, r)
	return resp, nil
}

// Chat runs one conversation turn in a session (Engine service).
func (s *Server) Chat(ctx context.Context, req *pb.ChatRequest) (*pb.ChatResponse, error) {
	log := klog.FromContext(ctx)
	log.Info("Chat request received", "session_id", req.SessionId)

	modelKey, backendSessionID, err := splitSessionID(req.SessionId)
	if err != nil {
		return nil, err
	}
	resp, err := s.proxyChat(ctx, modelKey, backendSessionID, req, pb.Telemetry_TELEMETRY_NONE)
	if err != nil {
		return nil, err
	}
	return resp.GetResponse(), nil
}

// ExecuteChat runs one conversation turn on the router's admin port (Executor service),
// allowing internal/admin callers to receive telemetry.
func (s *Server) ExecuteChat(ctx context.Context, req *pb.ExecuteChatRequest) (*pb.ExecuteChatResponse, error) {
	log := klog.FromContext(ctx)
	reqInner := req.GetRequest()
	if reqInner == nil {
		return nil, status.Error(codes.InvalidArgument, "missing request in ExecuteChatRequest")
	}
	log.Info("ExecuteChat request received", "session_id", reqInner.SessionId)

	modelKey, backendSessionID, err := splitSessionID(reqInner.SessionId)
	if err != nil {
		return nil, err
	}
	resp, err := s.proxyChat(ctx, modelKey, backendSessionID, reqInner, req.Telemetry)
	if err != nil {
		return nil, err
	}
	if req.GetTelemetry() == pb.Telemetry_TELEMETRY_NONE {
		resp.TelemetryJson = ""
	}
	return resp, nil
}

// proxyGenerate forwards a GenerateRequest to the executor via Execute, sampling telemetry
// for stats if configured, and yielding each ExecuteResponse to send.
func (s *Server) proxyGenerate(ctx context.Context, modelKey, backendSessionID string, genReq *pb.GenerateRequest, telemetry pb.Telemetry, recordRun bool, profileDecodeSteps int32, send func(*pb.ExecuteResponse) error) error {
	if s.reconciler != nil && !s.isExternalModel(modelKey) {
		endTurn, ok := s.reconciler.BeginRequest(modelKey)
		if !ok {
			return status.Error(codes.FailedPrecondition, "model is being reloaded (upgrading to compiled plan)")
		}
		defer endTurn()
	}
	endpoint, err := s.executorEndpoint(ctx, modelKey)
	if err != nil {
		return err
	}
	conn, err := s.executorConn(endpoint)
	if err != nil {
		return err
	}
	client := pb.NewExecutorClient(conn)

	backend := &pb.ExecuteRequest{
		Request:            proto.CloneOf(genReq),
		Telemetry:          telemetry,
		RecordRun:          recordRun,
		ProfileDecodeSteps: profileDecodeSteps,
	}
	backend.Request.SessionId = backendSessionID
	ref, executor, recorded := s.statsTarget(modelKey)
	asked := backend.GetTelemetry() != pb.Telemetry_TELEMETRY_NONE
	if recorded && !asked && profileDecodeSteps <= 0 && s.stats.sampleTelemetry() {
		backend.Telemetry = pb.Telemetry_TELEMETRY_SUMMARY
	}
	upstream, err := client.Execute(ctx, backend)
	if err != nil {
		return err
	}
	for {
		resp, err := upstream.Recv()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		if s.reconciler != nil {
			s.reconciler.Touch(modelKey)
		}
		innerResp := resp.GetResponse()
		if innerResp != nil && innerResp.Done {
			s.recordInstanceSession(modelKey, backendSessionID)
			if profileDecodeSteps > 0 {
				if resp.GetDecodeProfile() != nil {
					s.recordInstanceProfile(modelKey, resp.GetDecodeProfile())
				}
			} else {
				s.recordInstanceMetrics(modelKey, innerResp.Generated, float64(innerResp.MsPerToken))
				if recorded {
					r := newRecord(ref, executor, "generate")
					r.PromptTokens, r.PrefilledTokens, r.Generated = innerResp.PromptTokens, innerResp.PrefilledTokens, innerResp.Generated
					r.PrefillMs, r.MsPerToken, r.FinishReason = innerResp.PrefillMs, innerResp.MsPerToken, innerResp.GetFinishReason().Label()
					r.PeakGPUBytes = innerResp.PeakGpuBytes
					if resp.TelemetryJson != "" {
						r.Telemetry = json.RawMessage(resp.TelemetryJson)
					}
					s.stats.record(ctx, r)
				}
			}
		}
		if err := send(resp); err != nil {
			return err
		}
	}
}

// Generate implements the Engine service: proxies the executor's token stream to the client.
func (s *Server) Generate(req *pb.GenerateRequest, stream grpc.ServerStreamingServer[pb.GenerateResponse]) error {
	ctx := stream.Context()
	log := klog.FromContext(ctx)
	log.Info("Generate request received", "session_id", req.SessionId, "prompt_tokens", len(req.InputIds))

	modelKey, backendSessionID, err := splitSessionID(req.SessionId)
	if err != nil {
		return err
	}
	return s.proxyGenerate(ctx, modelKey, backendSessionID, req, pb.Telemetry_TELEMETRY_NONE, false, 0, func(resp *pb.ExecuteResponse) error {
		return stream.Send(resp.GetResponse())
	})
}

// Execute implements the Executor service on the router for internal or
// admin callers (e.g. vectors_test record --producer vxpu-router) needing telemetry.
func (s *Server) Execute(req *pb.ExecuteRequest, stream grpc.ServerStreamingServer[pb.ExecuteResponse]) error {
	ctx := stream.Context()
	log := klog.FromContext(ctx)
	reqInner := req.GetRequest()
	if reqInner == nil {
		return status.Error(codes.InvalidArgument, "missing request in ExecuteRequest")
	}
	log.Info("Execute request received", "session_id", reqInner.SessionId, "prompt_tokens", len(reqInner.InputIds))

	modelKey, backendSessionID, err := splitSessionID(reqInner.SessionId)
	if err != nil {
		return err
	}
	asked := req.GetTelemetry() != pb.Telemetry_TELEMETRY_NONE
	return s.proxyGenerate(ctx, modelKey, backendSessionID, reqInner, req.Telemetry, req.RecordRun, req.ProfileDecodeSteps, func(resp *pb.ExecuteResponse) error {
		if !asked {
			resp.TelemetryJson = ""
		}
		return stream.Send(resp)
	})
}

// instanceLiveMetrics accumulates lightweight in-memory decode observations and
// the latest captured EXPLAIN ANALYZE GPU kernel profile for one physical instance.
type instanceLiveMetrics struct {
	// requests is the total number of completed inference requests observed on this instance.
	requests int64
	// weightedDecodeMs sums decode milliseconds weighted by generated tokens (or 1 when count is 0).
	weightedDecodeMs float64
	// weightedTokens sums the token weights corresponding to weightedDecodeMs.
	weightedTokens int64
	// lastMsPerToken is the unprofiled decode ms/tok reported by the most recent multi-token request.
	lastMsPerToken float64
	// decodeProfile holds the latest raw GPU kernel trace captured for single-token decode on this instance.
	decodeProfile *pb.DecodeKernelProfile
	// profilePlanHash identifies the execution plan active when decodeProfile was captured.
	profilePlanHash string
	// profileMeasuredStepMs records the unprofiled decode ms/tok observed on this instance when decodeProfile was captured.
	profileMeasuredStepMs float64
	// profileTree snapshots the ModelTree of the profiled decode plan so later plan switches preserve single-token attribution.
	profileTree *planpb.ModelTree
	// recentSessionIDs tracks active backend serving session IDs on this instance
	// in most-recently-used order (index 0 is most recent), bounded by
	// maxTrackedServingSessions.
	recentSessionIDs []string
}

const maxTrackedServingSessions = 16

func (m instanceLiveMetrics) averageLatency() (float64, float64) {
	if m.weightedTokens <= 0 || m.weightedDecodeMs <= 0 {
		return 0, 0
	}
	msPerTok := m.weightedDecodeMs / float64(m.weightedTokens)
	if msPerTok <= 0 {
		return 0, 0
	}
	return msPerTok, 1000.0 / msPerTok
}

func (s *Server) recordInstanceSession(key, backendSessionID string) {
	if key == "" || backendSessionID == "" {
		return
	}
	var evicted []string
	s.mu.Lock()
	if s.instanceMetrics == nil {
		s.instanceMetrics = make(map[string]instanceLiveMetrics)
	}
	m := s.instanceMetrics[key]
	next := make([]string, 0, min(len(m.recentSessionIDs)+1, maxTrackedServingSessions))
	next = append(next, backendSessionID)
	for _, existing := range m.recentSessionIDs {
		if existing == backendSessionID {
			continue
		}
		if len(next) >= maxTrackedServingSessions {
			evicted = append(evicted, existing)
			continue
		}
		next = append(next, existing)
	}
	m.recentSessionIDs = next
	s.instanceMetrics[key] = m
	s.mu.Unlock()
	for _, sid := range evicted {
		s.releaseSessionState(key + ":" + sid)
	}
}

func (s *Server) removeInstanceSession(key, backendSessionID string) {
	if key == "" || backendSessionID == "" {
		return
	}
	s.mu.Lock()
	m, ok := s.instanceMetrics[key]
	if ok && len(m.recentSessionIDs) > 0 {
		next := make([]string, 0, len(m.recentSessionIDs))
		removed := false
		for _, existing := range m.recentSessionIDs {
			if existing == backendSessionID {
				removed = true
				continue
			}
			next = append(next, existing)
		}
		if removed {
			if len(next) == 0 {
				next = nil
			}
			m.recentSessionIDs = next
			s.instanceMetrics[key] = m
		}
	}
	s.mu.Unlock()
	s.releaseSessionState(key + ":" + backendSessionID)
}

func (s *Server) instanceSessionIDs(key string) []string {
	if key == "" {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	ids := s.instanceMetrics[key].recentSessionIDs
	if len(ids) == 0 {
		return nil
	}
	out := make([]string, len(ids))
	copy(out, ids)
	return out
}

func (s *Server) recordInstanceMetrics(key string, generated int32, msPerToken float64) {
	if key == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.instanceMetrics == nil {
		s.instanceMetrics = make(map[string]instanceLiveMetrics)
	}
	m := s.instanceMetrics[key]
	m.requests++
	if generated > 1 && msPerToken > 0 {
		weight := int64(generated)
		m.weightedDecodeMs += msPerToken * float64(weight)
		m.weightedTokens += weight
		m.lastMsPerToken = msPerToken
	}
	s.instanceMetrics[key] = m
}

func (s *Server) recordInstanceProfile(key string, profile *pb.DecodeKernelProfile) {
	if key == "" || !profileHasKernelEvents(profile) {
		return
	}
	var treeSnap *planpb.ModelTree
	if tree, err := s.InstanceModelTree(key); err == nil && tree != nil {
		treeSnap = proto.CloneOf(tree)
	}
	planHash := profile.GetPlanHash()
	if planHash == "" && s.reconciler != nil {
		if data, ok := s.reconciler.InstancePlan(key); ok && data.Plan != nil {
			planHash = data.Plan.GetPlanHash()
		}
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if s.instanceMetrics == nil {
		s.instanceMetrics = make(map[string]instanceLiveMetrics)
	}
	m := s.instanceMetrics[key]
	m.decodeProfile = proto.CloneOf(profile)
	m.profilePlanHash = planHash
	if m.lastMsPerToken > 0 {
		m.profileMeasuredStepMs = m.lastMsPerToken
	} else if unprofMs, _ := m.averageLatency(); unprofMs > 0 {
		m.profileMeasuredStepMs = unprofMs
	} else {
		m.profileMeasuredStepMs = profile.GetMeasuredStepMs()
	}
	if treeSnap != nil {
		m.profileTree = treeSnap
	}
	s.instanceMetrics[key] = m
}

func (s *Server) instanceDecodeProfile(key string) (*pb.DecodeKernelProfile, string, float64, *planpb.ModelTree) {
	if key == "" {
		return nil, "", 0, nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	m, ok := s.instanceMetrics[key]
	if !ok || m.decodeProfile == nil {
		return nil, "", 0, nil
	}
	var treeCopy *planpb.ModelTree
	if m.profileTree != nil {
		treeCopy = proto.CloneOf(m.profileTree)
	}
	return proto.CloneOf(m.decodeProfile), m.profilePlanHash, m.profileMeasuredStepMs, treeCopy
}

// resetInstanceLatencyMetrics clears unprofiled request latency counters when an
// instance switches execution plans while preserving any captured single-token
// decode kernel profile for EXPLAIN ANALYZE rendering.
func (s *Server) resetInstanceLatencyMetrics(key string) {
	if key == "" {
		return
	}
	s.mu.Lock()
	m, ok := s.instanceMetrics[key]
	if ok {
		m.requests = 0
		m.weightedDecodeMs = 0
		m.weightedTokens = 0
		m.lastMsPerToken = 0
		m.recentSessionIDs = nil
		s.instanceMetrics[key] = m
	}
	s.mu.Unlock()
	s.releaseSessionStatePrefix(key + ":")
}

func (s *Server) resetInstanceMetrics(key string) {
	if key == "" {
		return
	}
	s.mu.Lock()
	delete(s.instanceMetrics, key)
	s.mu.Unlock()
	s.releaseSessionStatePrefix(key + ":")
}

// PeerMappingMethods helper for tests to directly query and inject mapping
func (s *Server) GetPeerToModel(peerKey string) (string, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	modelKey, exists := s.peerToModel[peerKey]
	return modelKey, exists
}

func (s *Server) SetPeerToModel(peerKey, modelKey string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.peerToModel[peerKey] = modelKey
}

func getRouterIP() string {
	if ip := os.Getenv("POD_IP"); ip != "" {
		return ip
	}
	addrs, err := net.InterfaceAddrs()
	if err != nil {
		klog.Warningf("listing interface addresses (falling back to loopback): %v", err)
		return "127.0.0.1"
	}
	for _, addr := range addrs {
		if ipnet, ok := addr.(*net.IPNet); ok && !ipnet.IP.IsLoopback() {
			if ipnet.IP.To4() != nil {
				return ipnet.IP.String()
			}
		}
	}
	return "127.0.0.1"
}
