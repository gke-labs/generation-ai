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

package v1alpha1

import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// WorkerSessionPhase is the observed lifecycle phase of a TensorWorker session.
// +kubebuilder:validation:Enum=Active;Closed;Expired
type WorkerSessionPhase string

const (
	// WorkerSessionPhaseActive indicates the session is active on its backend worker.
	WorkerSessionPhaseActive WorkerSessionPhase = "Active"

	// WorkerSessionPhaseClosed indicates the session was closed or is no longer present on its worker.
	WorkerSessionPhaseClosed WorkerSessionPhase = "Closed"

	// WorkerSessionPhaseExpired indicates the session exceeded its idle keep-alive window.
	WorkerSessionPhaseExpired WorkerSessionPhase = "Expired"
)

// WorkerSessionSpec defines the placement and identity of a TensorWorker session.
type WorkerSessionSpec struct {
	// SessionID is the opaque session identifier returned by TensorWorker.CreateSession.
	SessionID string `json:"sessionID"`

	// Endpoint is the host:port gRPC address of the backend TensorWorker process.
	Endpoint string `json:"endpoint"`

	// AgentHost is the host or host:port of the vxpu-agent supervising the worker process.
	AgentHost string `json:"agentHost"`

	// PodName is the Kubernetes Pod hosting the worker agent when placed in Kubernetes.
	PodName string `json:"podName,omitempty"`

	// Device is the resolved PyTorch device assigned to the session (for example "cuda:0" or "cpu").
	Device string `json:"device,omitempty"`

	// KeepAliveSeconds is the idle timeout in seconds after which the router expires the session.
	KeepAliveSeconds int64 `json:"keepAliveSeconds,omitempty"`
}

// WorkerSessionStatus records the observed lifecycle phase and activity timestamps of a session.
type WorkerSessionStatus struct {
	// Phase is the observed lifecycle phase of the session (Active, Closed, or Expired).
	Phase WorkerSessionPhase `json:"phase,omitempty"`

	// CreatedAt is the timestamp when the router recorded the session.
	CreatedAt *metav1.Time `json:"createdAt,omitempty"`

	// LastUsedAt is the timestamp of the most recent observed RPC activity for the session.
	LastUsedAt *metav1.Time `json:"lastUsedAt,omitempty"`

	// ExpiresAt is the timestamp after which an idle session is considered expired.
	ExpiresAt *metav1.Time `json:"expiresAt,omitempty"`

	// Message provides human-readable context when a session is Closed or Expired.
	Message string `json:"message,omitempty"`
}

// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:resource:path=workersessions,scope=Namespaced
// +kubebuilder:printcolumn:name="Session",type=string,JSONPath=`.spec.sessionID`
// +kubebuilder:printcolumn:name="Device",type=string,JSONPath=`.spec.device`
// +kubebuilder:printcolumn:name="Endpoint",type=string,JSONPath=`.spec.endpoint`
// +kubebuilder:printcolumn:name="Phase",type=string,JSONPath=`.status.phase`
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`

// WorkerSession persists routing and lifecycle state for an active TensorWorker
// session so vxpu-router can recover active sessions across restarts.
type WorkerSession struct {
	metav1.TypeMeta `json:",inline"`

	// ObjectMeta holds standard Kubernetes object metadata.
	metav1.ObjectMeta `json:"metadata,omitempty"`

	// Spec holds the session identity and backend worker binding.
	Spec WorkerSessionSpec `json:"spec,omitempty"`

	// Status holds the observed lifecycle phase and activity timestamps.
	Status WorkerSessionStatus `json:"status,omitempty"`
}

// +kubebuilder:object:root=true

// WorkerSessionList contains a list of WorkerSession objects.
type WorkerSessionList struct {
	metav1.TypeMeta `json:",inline"`

	// ListMeta holds standard Kubernetes list metadata.
	metav1.ListMeta `json:"metadata,omitempty"`

	// Items holds the WorkerSession objects in the namespace.
	Items []WorkerSession `json:"items"`
}
