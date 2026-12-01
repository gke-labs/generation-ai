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
	"bytes"
	"encoding/json"
	"strings"
	"testing"
	"time"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
)

func TestAskHelpers(t *testing.T) {
	ids, err := parseAskPromptIDs("3, 11, 27, 42")
	if err != nil || len(ids) != 4 || ids[0] != 3 || ids[3] != 42 {
		t.Fatalf("parseAskPromptIDs = %v, %v", ids, err)
	}
	if _, err := parseAskPromptIDs("not-an-int"); err == nil {
		t.Fatalf("expected error on invalid token id")
	}

	_, goal, err := resolveAskPlan("", "speed")
	if err != nil || goal != planpb.PlanGoal_PLAN_GOAL_SPEED {
		t.Fatalf("resolveAskPlan(speed) = %v, %v", goal, err)
	}
	if _, _, err := resolveAskPlan("/tmp/p.pb", "speed"); err == nil {
		t.Fatalf("expected error when both --plan and --goal are set")
	}

	res := askResult{
		PlanHash: "abc123", TokenIDs: []int32{221, 52}, Generated: 2,
		PrefillMs: 5.0, MsPerToken: 10.0, TokPerSec: 100.0, PeakGPUBytes: 16 * 1024 * 1024,
	}
	var jsonBuf bytes.Buffer
	if err := writeAskResult(&jsonBuf, "", res, time.Second, true); err != nil {
		t.Fatalf("writeAskResult(json): %v", err)
	}
	var decoded askResult
	if err := json.Unmarshal(jsonBuf.Bytes(), &decoded); err != nil || decoded.TokPerSec != 100.0 || decoded.PeakGPUBytes != 16*1024*1024 {
		t.Fatalf("decoded askResult = %+v (err=%v)", decoded, err)
	}

	var textBuf bytes.Buffer
	if err := writeAskResult(&textBuf, "", res, time.Second, false); err != nil {
		t.Fatalf("writeAskResult(text): %v", err)
	}
	if !strings.Contains(textBuf.String(), "100.00 tok/s") || !strings.Contains(textBuf.String(), "16.0 MiB peak VRAM") {
		t.Fatalf("unexpected text output: %s", textBuf.String())
	}
}
