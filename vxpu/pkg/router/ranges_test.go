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
	"strings"
	"testing"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
)

func deepseekArtifact() planner.Artifact {
	a := planner.Artifact{DenseBytes: 9_800_000_000, Experts: map[int]planner.Layer{}, TopK: 6, EngramLayers: 2,
		Engram: []int{1, 14}, DecodeFP8Bytes: 6_836_715_520, DecodeOtherBytes: 1_686_144_448, Cuts: []int{1, 2, 8, 14, 20}}
	for layer := range 40 {
		a.Experts[layer] = planner.Layer{Experts: 384, BytesPerExpert: 18_800_000}
	}
	return a
}

// On two g2-standard-48s the cheapest layout runs layers 0-19 on the
// engine and 20-39 on the other: the router loads the other with its
// range, waits for it to serve, and wires the engine to it.
func TestChooseRanges_LoadsAndWiresTheOtherRange(t *testing.T) {
	ctx := t.Context()
	var served int
	var other *fakeExecutor
	other = &fakeExecutor{
		onLoad: func(req *pb.LoadModelRequest) error {
			if req.PlanFile == nil {
				return status.Error(codes.InvalidArgument, "LoadModel requires plan_file")
			}
			return nil
		},
		onServeRange: func(*pb.ServeRangeRequest) (*pb.ServeRangeResponse, error) {
			other.mu.Lock()
			defer other.mu.Unlock()
			if served++; served == 1 {
				return &pb.ServeRangeResponse{State: pb.LoadState_LOAD_STATE_LOADING}, nil
			}
			return &pb.ServeRangeResponse{Port: 7100, LayerRange: other.lastPlan["VXPU_LAYER_RANGE"], State: pb.LoadState_LOAD_STATE_READY}, nil
		},
	}
	otherAddr := startExecutor(t, other)

	g2, err := machines.Lookup("g2-standard-48")
	if err != nil {
		t.Fatal(err)
	}
	s := &Server{}
	mp := modelPlan{}
	pf := &planpb.PlanFile{PlanHash: "test-range-plan"}
	sw, _ := s.chooseRanges(ctx, "m", deepseekArtifact(), &executorInfo{Endpoint: "10.0.0.1:50051", Probe: machines.ProbeOf(g2)},
		[]planner.Executor{{Address: otherAddr, Probe: machines.ProbeOf(g2)}}, nil,
		map[string]string{"VXPU_SEGMENT_RUNTIME": "aoti"}, []byte("{}"), []byte("{}"), nil, nil, pf, &mp)
	if sw == nil {
		t.Fatalf("no layer ranges: %v (candidates %+v)", mp.Reasons, mp.Candidates)
	}
	if sw["VXPU_LAYER_RANGE"] != "0:20" || sw["VXPU_REMOTE_RANGES"] != "20:=tcp://127.0.0.1:7100" || sw["VXPU_DATAFLOW"] != "1" {
		t.Errorf("engine switches %v", sw)
	}
	if other.lastPlan["VXPU_LAYER_RANGE"] != "20:" || other.lastPlan["VXPU_DATAFLOW"] != "1" ||
		other.lastPlan["VXPU_STEP_GRAPH"] != "1" {
		t.Errorf("the other range's plan %v", other.lastPlan)
	}
	if _, has := other.lastPlan["VXPU_SEGMENT_RUNTIME"]; has {
		t.Errorf("the other range's plan must not send removed VXPU_SEGMENT_RUNTIME: %v", other.lastPlan)
	}
	if other.lastPlanFile == nil || other.lastPlanFile.PlanHash != pf.PlanHash {
		t.Errorf("the other range's plan_file = %v, want hash %q", other.lastPlanFile, pf.PlanHash)
	}
	if s.expertHolders[otherAddr] != "10.0.0.1:50051" {
		t.Errorf("the other executor is not claimed for the engine: %v", s.expertHolders)
	}
	if len(mp.Candidates) < 2 || mp.Candidates[0].Kind != "layer-ranges" {
		t.Errorf("candidates %+v", mp.Candidates)
	}
}

// Without knowing where the step can be cut, the router never ranges.
func TestChooseRanges_NotWithoutCuts(t *testing.T) {
	g2, err := machines.Lookup("g2-standard-48")
	if err != nil {
		t.Fatal(err)
	}
	a := deepseekArtifact()
	a.Cuts = nil
	s := &Server{}
	if sw, _ := s.chooseRanges(t.Context(), "m", a, &executorInfo{Endpoint: "e", Probe: machines.ProbeOf(g2)},
		[]planner.Executor{{Address: "o", Probe: machines.ProbeOf(g2)}}, nil, nil, nil, nil, nil, nil, nil, &modelPlan{}); sw != nil {
		t.Errorf("ranged without cuts: %v", sw)
	}
}

// An unexpected ServeRange response returns an error immediately.
func TestLoadRange_UnexpectedResponseReturnsError(t *testing.T) {
	ctx := t.Context()
	addr := startExecutor(t, &fakeExecutor{
		onServeRange: func(*pb.ServeRangeRequest) (*pb.ServeRangeResponse, error) {
			return &pb.ServeRangeResponse{State: pb.LoadState_LOAD_STATE_NONE, Port: 0}, nil
		},
	})

	s := &Server{}
	_, err := s.loadRange(ctx, addr, map[string]string{"VXPU_LAYER_RANGE": "20:"}, nil, nil, nil, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "unexpected response") {
		t.Errorf("got %v, want unexpected response error", err)
	}
}
