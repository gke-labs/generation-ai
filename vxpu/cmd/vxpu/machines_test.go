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
	"math"
	"strings"
	"testing"

	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

func TestWriteMachines(t *testing.T) {
	emptyEnv := func(string) string { return "" }

	// Table output includes EFFECTIVE $/H and renders owned hardware with non-zero hourly cost and "-" spot.
	var tableBuf bytes.Buffer
	if err := writeMachines(&tableBuf, nil, emptyEnv); err != nil {
		t.Fatalf("writeMachines(table): %v", err)
	}
	table := tableBuf.String()
	if !strings.Contains(table, "EFFECTIVE $/H") {
		t.Errorf("table missing EFFECTIVE $/H header:\n%s", table)
	}
	var macLine string
	for _, line := range strings.Split(table, "\n") {
		if strings.HasPrefix(line, "mac-m4-pro") {
			macLine = line
			break
		}
	}
	if macLine == "" {
		t.Fatalf("table missing mac-m4-pro row:\n%s", table)
	}
	fields := strings.Fields(macLine)
	if len(fields) < 2 || fields[len(fields)-1] != "-" || fields[len(fields)-2] == "-" || fields[len(fields)-2] == "0.00" {
		t.Errorf("unexpected mac-m4-pro pricing columns in %q", macLine)
	}

	// Single-machine JSON includes computed effective_usd_per_hour and honors CLI/env overrides.
	var jsonBuf bytes.Buffer
	if err := writeMachines(&jsonBuf, []string{"--lifetime-years", "5", "--electricity-usd-per-kwh", "0.15", "mac-m4-pro"}, emptyEnv); err != nil {
		t.Fatalf("writeMachines(mac-m4-pro): %v", err)
	}
	var detail machineDetailJSON
	if err := json.Unmarshal(jsonBuf.Bytes(), &detail); err != nil {
		t.Fatalf("json.Unmarshal: %v\n%s", err, jsonBuf.String())
	}
	wantEff := detail.Price.PurchaseUSD/(5.0*machines.HoursPerYear) + (detail.Price.MaxPowerWatts/1000.0)*0.15
	if math.Abs(detail.EffectiveUSDPerHour-wantEff) > 1e-9 {
		t.Errorf("effective_usd_per_hour = %v, want %v", detail.EffectiveUSDPerHour, wantEff)
	}
	if detail.PriceBasis != "owned (5y + 155W @ $0.15/kWh)" {
		t.Errorf("price_basis = %q, want %q", detail.PriceBasis, "owned (5y + 155W @ $0.15/kWh)")
	}

	// --card output stays unchanged.
	var cardBuf bytes.Buffer
	if err := writeMachines(&cardBuf, []string{"--card", "NVIDIA L4"}, emptyEnv); err != nil {
		t.Fatalf("writeMachines(--card): %v", err)
	}
	if got := strings.TrimSpace(cardBuf.String()); got != "258 measured" {
		t.Errorf("writeMachines(--card NVIDIA L4) = %q, want %q", got, "258 measured")
	}
}
