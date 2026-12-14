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
	"slices"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/gke-labs/generation-ai/vxpu/pkg/weightstore"
)

func TestApplyAgentOverlay(t *testing.T) {
	s := &Server{imageName: "gcr.io/test/vxpu-runtime:v1"}
	s.UseAgentOverlay("gcr.io/test/vxpu-agent:v1", AgentMountImage)

	var imgSpec corev1.PodSpec
	imgContainer := corev1.Container{Image: s.runtimeImage()}
	s.applyAgentOverlay(&imgSpec, &imgContainer, true)
	if len(imgSpec.InitContainers) != 0 || len(imgSpec.Volumes) != 1 || imgSpec.Volumes[0].Image == nil || imgSpec.Volumes[0].Image.Reference != "gcr.io/test/vxpu-agent:v1" {
		t.Errorf("image mode spec = %+v, want OCI image volume and no initContainers", imgSpec)
	}
	if !slices.Equal(imgContainer.Command, []string{agentOverlayBinaryPath}) {
		t.Errorf("image mode command = %v, want [%s]", imgContainer.Command, agentOverlayBinaryPath)
	}

	s.UseAgentOverlay("gcr.io/test/vxpu-agent:v2", AgentMountInit)
	var initSpec corev1.PodSpec
	initContainer := corev1.Container{Image: s.runtimeImage(), Command: []string{"python", "-m", "vxpu.compile"}}
	s.applyAgentOverlay(&initSpec, &initContainer, false)
	if len(initSpec.Volumes) != 1 || initSpec.Volumes[0].EmptyDir == nil || len(initSpec.InitContainers) != 1 ||
		!slices.Equal(initSpec.InitContainers[0].Args, []string{"--copy-overlay=" + agentOverlayMountPath}) {
		t.Errorf("init mode spec = %+v, want emptyDir volume and --copy-overlay initContainer", initSpec)
	}
	if !slices.Equal(initContainer.Command, []string{"python", "-m", "vxpu.compile"}) {
		t.Errorf("useAgentBinary=false overwrote command to %v", initContainer.Command)
	}
}

func TestExecutorPodMatchesAgentOverlay(t *testing.T) {
	p := PlanPlacement("nvidia-l4", 16_000_000_000)
	s := &Server{imageName: "gcr.io/test/vxpu-runtime:v1"}
	s.UseAgentOverlay("gcr.io/test/vxpu-agent:v1", AgentMountImage)
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Annotations: s.executorAnnotations(p, s.runtimeImage(), "", false)}}

	if !s.executorPodMatches(pod, p, s.runtimeImage(), "", false) {
		t.Error("unchanged overlay should match")
	}
	s.UseAgentOverlay("gcr.io/test/vxpu-agent:v2", AgentMountImage)
	if s.executorPodMatches(pod, p, s.runtimeImage(), "", false) {
		t.Error("updated agent image should not match")
	}
	s.UseAgentOverlay("gcr.io/test/vxpu-agent:v1", AgentMountInit)
	if s.executorPodMatches(pod, p, s.runtimeImage(), "", false) {
		t.Error("changed mount mode should not match")
	}
}

func TestArtifactTagStableAcrossAgentUpdates(t *testing.T) {
	runtimeV1, runtimeV2 := "gcr.io/test/vxpu-runtime:v1", "gcr.io/test/vxpu-runtime:v2"
	repo := weightstore.ArtifactRepository("org/M")
	store := weightstore.New("http://modelstore.ns")

	s1 := &Server{namespace: "ns", imageName: runtimeV1, weightStore: store}
	s1.UseAgentOverlay("gcr.io/test/vxpu-agent:v1", AgentMountImage)
	s2 := &Server{namespace: "ns", imageName: runtimeV1, weightStore: store}
	s2.UseAgentOverlay("gcr.io/test/vxpu-agent:v2", AgentMountInit)
	s3 := &Server{namespace: "ns", imageName: runtimeV2, weightStore: store}
	s3.UseAgentOverlay("gcr.io/test/vxpu-agent:v2", AgentMountImage)

	tag1, tag2, tag3 := artifactTag(testCommit, s1.runtimeImage()), artifactTag(testCommit, s2.runtimeImage()), artifactTag(testCommit, s3.runtimeImage())
	if tag1 != tag2 {
		t.Fatalf("agent-only update changed artifactTag: %q != %q", tag1, tag2)
	}
	if tag1 == tag3 {
		t.Fatalf("runtime update kept artifactTag %q", tag1)
	}
	j1, j2 := s1.compileJob("org/M", "main", testCommit, repo, tag1), s2.compileJob("org/M", "main", testCommit, repo, tag2)
	if j1.Name != j2.Name || j1.Annotations[annotationArtifact] != j2.Annotations[annotationArtifact] {
		t.Errorf("agent-only update changed compile job identity: (%s, %s) != (%s, %s)",
			j1.Name, j1.Annotations[annotationArtifact], j2.Name, j2.Annotations[annotationArtifact])
	}
}
