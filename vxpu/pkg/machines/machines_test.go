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

package machines

import (
	"flag"
	"io"
	"math"
	"strings"
	"testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/options"
)

// TestCatalog checks the embedded catalog's entries are complete and in
// the units the planner assumes (bytes, bytes/s, counts).
func TestCatalog(t *testing.T) {
	for _, name := range Names() {
		m, err := Lookup(name)
		if err != nil {
			t.Fatal(err)
		}
		bad := func(what string, v float64, min float64) {
			if v < min {
				t.Errorf("%s: %s = %g, want at least %g", name, what, v, min)
			}
		}
		if m.Name != name || m.CPU.Model == "" || m.CPU.Cores <= 0 || m.CPU.Threads < m.CPU.Cores {
			t.Errorf("%s: name or CPU incomplete: %+v", name, m)
		}
		if (m.GPU == nil) != (m.GPUCount == 0) {
			t.Errorf("%s: gpu and gpu_count disagree", name)
		}
		bad("ram_bytes", float64(m.RAMBytes), 1<<30)
		if m.CPU.MemoryBandwidthBytesPerSec != 0 {
			bad("cpu memory bandwidth", m.CPU.MemoryBandwidthBytesPerSec, 1e9)
		}
		if m.GPU != nil {
			bad("gpu memory_bytes", float64(m.GPU.MemoryBytes), 1<<30)
			bad("gpu memory bandwidth", m.GPU.MemoryBandwidthBytesPerSec, 1e9)
			if m.GPU.MeasuredRead != nil {
				bad("gpu measured read bytes per sec", m.GPU.MeasuredRead.BytesPerSec, 1e9)
				if m.GPU.MeasuredRead.When == "" || m.GPU.MeasuredRead.Where == "" || m.GPU.MeasuredRead.How == "" {
					t.Errorf("%s: gpu measured_read provenance incomplete: %+v", name, m.GPU.MeasuredRead)
				}
			}
		}
		if m.IsTPU() {
			if m.GPUCount > 1 {
				if !m.HasTPUInterconnect() {
					t.Errorf("%s: multi-chip TPU missing ICI interconnect", name)
				} else {
					ic := m.Interconnect
					if ic.Topology == "" {
						t.Errorf("%s: interconnect missing topology", name)
					}
					bad("interconnect hop_latency_ns", ic.HopLatencyNs, 1)
					if ic.BisectionBandwidthBytesPerSec < ic.LinkBandwidthBytesPerSec {
						t.Errorf("%s: bisection bandwidth %g < link bandwidth %g",
							name, ic.BisectionBandwidthBytesPerSec, ic.LinkBandwidthBytesPerSec)
					}
				}
			} else if m.Interconnect != nil || m.HasTPUInterconnect() {
				t.Errorf("%s: 1-chip TPU should not define interconnect: %+v", name, m.Interconnect)
			}
		}
		if m.Storage != nil {
			bad("storage read bandwidth", m.Storage.ReadBandwidthBytesPerSec, 1e6)
		}
		if m.Price == nil {
			t.Errorf("%s: missing price section", name)
		} else {
			bad("price on_demand_usd_per_hour", m.Price.OnDemandUSDPerHour, 0)
			bad("price spot_usd_per_hour", m.Price.SpotUSDPerHour, 0)
			bad("price purchase_usd", m.Price.PurchaseUSD, 0)
			bad("price max_power_watts", m.Price.MaxPowerWatts, 0)
			bad("price lifetime_years", m.Price.LifetimeYears, 0)
			bad("price electricity_usd_per_kwh", m.Price.ElectricityUSDPerKWh, 0)
			if eff := m.EffectiveUSDPerHour(); eff <= 0 {
				t.Errorf("%s: EffectiveUSDPerHour() = %g, want > 0", name, eff)
			}
		}
		for k, v := range m.Measured {
			if f, ok := v.(float64); ok && f <= 0 {
				t.Errorf("%s: measured %s = %g, want positive", name, k, f)
			}
		}

		// Every catalog machine must match its own ProbeOf (Item 3).
		probe := ProbeOf(m)
		if got := Match(probe); got == nil || got.Name != m.Name {
			t.Errorf("%s: Match(ProbeOf(m)) = %v, want %s", name, got, m.Name)
		}
		if diffs := Compare(m, probe); len(diffs) > 0 {
			t.Errorf("%s: Compare(m, ProbeOf(m)) reported differences: %v", name, diffs)
		}
		if got := MatchExact(probe); got == nil || got.Name != m.Name {
			t.Errorf("%s: MatchExact(ProbeOf(m)) = %v, want %s", name, got, m.Name)
		}
		if _, err := Check(name, probe); err != nil {
			t.Errorf("%s: Check(name, ProbeOf(m)) failed: %v", name, err)
		}
	}
	for _, alias := range []string{"mac", "apple-m4-pro", "m3-ultra", "apple-m3-ultra", "m4-max", "apple-m4-max", "A2", "a3-highgpu"} {
		if _, err := Lookup(alias); err != nil {
			t.Errorf("alias %q: %v", alias, err)
		}
	}
	if _, err := Lookup("no-such-machine"); err == nil {
		t.Error("an unknown machine should not be found")
	}
}

func TestMatch(t *testing.T) {
	for _, c := range []struct {
		probe *pb.Probe
		want  string
	}{
		{&pb.Probe{Cpu: "AMD EPYC 9B14 64-Core Processor", CpuThreads: 16}, "c3d-standard-16"},
		{&pb.Probe{Cpu: "AMD EPYC 9B14 64-Core Processor", CpuThreads: 60}, "c3d-standard-60"},
		{&pb.Probe{Cpu: "AMD EPYC 9B14 64-Core Processor", CpuThreads: 180}, "c3d-standard-180"},
		{&pb.Probe{Cpu: "AMD EPYC 9B14 64-Core Processor", CpuThreads: 180, RamBytes: 1400 << 30}, "c3d-highmem-180"},
		{&pb.Probe{Cpu: "AMD EPYC 9B45 48-Core Processor", CpuThreads: 48}, "g4-standard-48"},
		{&pb.Probe{Cpu: "AMD EPYC 9B45 48-Core Processor", CpuThreads: 96}, "g4-standard-96"},
		{&pb.Probe{Cpu: "Apple M3 Ultra", CpuThreads: 32}, "mac-m3-ultra"},
		{&pb.Probe{Cpu: "Apple M3 Ultra", CpuThreads: 32, RamBytes: 512 << 30}, "mac-m3-ultra"},
		{&pb.Probe{Cpu: "Apple M3 Ultra", CpuThreads: 28, RamBytes: 96 << 30}, ""},
		{&pb.Probe{Cpu: "mac-m3-ultra"}, "mac-m3-ultra"},
		{&pb.Probe{Cpu: "m3-ultra"}, "mac-m3-ultra"},
		{&pb.Probe{Cpu: "apple-m3-ultra"}, "mac-m3-ultra"},
		{&pb.Probe{Cpu: "Apple M4 Max", CpuThreads: 16}, "mac-m4-max"},
		{&pb.Probe{Cpu: "Apple M4 Max", CpuThreads: 16, RamBytes: 128 << 30}, "mac-m4-max"},
		{&pb.Probe{Cpu: "Apple M4 Max", CpuThreads: 14, RamBytes: 36 << 30}, ""},
		{&pb.Probe{Cpu: "mac-m4-max"}, "mac-m4-max"},
		{&pb.Probe{Cpu: "m4-max"}, "mac-m4-max"},
		{&pb.Probe{Cpu: "apple-m4-max"}, "mac-m4-max"},
		{&pb.Probe{Cpu: "Apple M4 Pro", CpuThreads: 14}, "mac-m4-pro"},
		{&pb.Probe{Cpu: "Apple M4 Pro", CpuThreads: 14, RamBytes: 48 << 30}, "mac-m4-pro"},
		{&pb.Probe{Cpu: "Apple M4 Pro", CpuThreads: 12, RamBytes: 24 << 30}, ""},
		{&pb.Probe{Cpu: "Apple M4", CpuThreads: 10}, ""},                        // unlisted base M4 must not borrow M4 Pro
		{&pb.Probe{Cpu: "AMD EPYC 7B13 64-Core Processor", CpuThreads: 32}, ""}, // Milan: not in the catalog
		{&pb.Probe{Cpu: "Apple M1", CpuThreads: 8}, ""},
		{&pb.Probe{Cpu: "Intel(R) Xeon(R) Platinum 8281 CPU @ 2.70GHz", CpuThreads: 32}, ""},
		{&pb.Probe{Gpu: "Apple M3 Ultra GPU", GpuCount: 1, Device: "mps", GpuMemoryBytes: 512 << 30}, "mac-m3-ultra"},
		{&pb.Probe{Gpu: "mac-m3-ultra", Device: "mps:0"}, "mac-m3-ultra"},
		{&pb.Probe{Gpu: "m3-ultra", Device: "mps"}, "mac-m3-ultra"},
		{&pb.Probe{Gpu: "apple-m3-ultra", Device: "mps"}, "mac-m3-ultra"},
		{&pb.Probe{Gpu: "Apple M3 Ultra GPU", GpuCount: 1, Device: "mps", GpuMemoryBytes: 96 << 30}, ""},
		{&pb.Probe{Gpu: "Apple M3 Ultra GPU", GpuCount: 1, Device: "cuda"}, ""},
		{&pb.Probe{Gpu: "Apple M4 Max GPU", GpuCount: 1, Device: "mps", GpuMemoryBytes: 128 << 30}, "mac-m4-max"},
		{&pb.Probe{Gpu: "mac-m4-max", Device: "mps:0"}, "mac-m4-max"},
		{&pb.Probe{Gpu: "m4-max", Device: "mps"}, "mac-m4-max"},
		{&pb.Probe{Gpu: "apple-m4-max", Device: "mps"}, "mac-m4-max"},
		{&pb.Probe{Gpu: "Apple M4 Max GPU", GpuCount: 1, Device: "mps", GpuMemoryBytes: 36 << 30}, ""},
		{&pb.Probe{Gpu: "Apple M4 Max GPU", GpuCount: 1, Device: "cuda"}, ""},
		{&pb.Probe{Gpu: "Apple M4 GPU", GpuCount: 1, Device: "mps"}, ""},
		{&pb.Probe{Gpu: "NVIDIA RTX PRO 6000", GpuCount: 2}, "g4-standard-96"},
		{&pb.Probe{Gpu: "NVIDIA RTX PRO 6000", GpuCount: 1}, "g4-standard-48"},
		{&pb.Probe{Gpu: "NVIDIA H100 80GB HBM3", GpuCount: 8}, "a3-highgpu-8g"},
		{&pb.Probe{Gpu: "NVIDIA H100 80GB HBM3", GpuCount: 1}, ""},
		{&pb.Probe{Gpu: "NVIDIA A100-SXM4-40GB", GpuCount: 1}, "a2-highgpu-1g"},
		{&pb.Probe{Gpu: "NVIDIA A100-SXM4-40GB", GpuCount: 8}, ""},
		{&pb.Probe{Gpu: "NVIDIA L4", GpuCount: 1}, "g2-standard-8"},
		{&pb.Probe{Gpu: "NVIDIA L4", GpuCount: 2, Cpu: "AMD EPYC 9B45"}, "g2-standard-24"}, // a GPU decides, not the CPU
		{&pb.Probe{Gpu: "NVIDIA L4", GpuCount: 4, GpuMemoryBytes: 23_659_151_360}, "g2-standard-48"},
		{&pb.Probe{Gpu: "NVIDIA L4", GpuCount: 8}, ""},
		{&pb.Probe{Gpu: "NVIDIA Tesla T4", GpuCount: 1}, "n1-standard-8-t4"},
		{&pb.Probe{Gpu: "NVIDIA RTX A6000", GpuCount: 1}, ""},
		// the memory tells apart siblings the name matches
		{&pb.Probe{Gpu: "NVIDIA RTX PRO 6000 Blackwell Server Edition", GpuCount: 2, GpuMemoryBytes: 102_005_473_280}, "g4-standard-96"},
		{&pb.Probe{Gpu: "NVIDIA A100-SXM4-80GB", GpuCount: 1, GpuMemoryBytes: 85_100_000_000}, ""},
		{&pb.Probe{Gpu: "NVIDIA A100-SXM4-40GB", GpuCount: 1, GpuMemoryBytes: 42_500_000_000}, "a2-highgpu-1g"},
	} {
		got := ""
		if m := Match(c.probe); m != nil {
			got = m.Name
		}
		if got != c.want {
			t.Errorf("Match(%+v) = %q, want %q", c.probe, got, c.want)
		}
	}
}

func TestGPUMemoryBandwidthGBs(t *testing.T) {
	for _, c := range []struct {
		machine string
		want    float64
	}{
		{"g2-standard-24", 300},
		{"mac-m3-ultra", 800},
		{"mac-m4-max", 546},
		{"c3d-standard-60", 0},
	} {
		m, err := Lookup(c.machine)
		if err != nil {
			t.Fatalf("Lookup(%q): %v", c.machine, err)
		}
		if got := m.GPUMemoryBandwidthGBs(); got != c.want {
			t.Errorf("%s: GPUMemoryBandwidthGBs() = %g, want %g", c.machine, got, c.want)
		}
	}
}

func TestLookupCardReadRate(t *testing.T) {
	for _, c := range []struct {
		card         string
		wantGBs      float64
		wantMeasured bool
		wantErr      bool
	}{
		{"NVIDIA L4", 258, true, false},
		{"nvidia l4", 258, true, false},
		{"L4", 258, true, false},
		{"NVIDIA A100-SXM4-40GB", 1555, false, false},
		{"a100-40gb", 1555, false, false},
		{"a100-sxm4-40gb", 1555, false, false},
		{"Apple M3 Ultra GPU", 800, false, false},
		{"m3 ultra", 800, false, false},
		{"m3-ultra", 800, false, false},
		{"Apple M4 Max GPU", 546, false, false},
		{"m4 max", 546, false, false},
		{"m4-max", 546, false, false},
		{"Apple M4 Pro GPU", 273, false, false},
		{"m4 pro", 273, false, false},
		{"nonexistent-gpu", 0, false, true},
		{"a100", 0, false, true},
		{"", 0, false, true},
	} {
		rate, err := LookupCardReadRate(c.card)
		if (err != nil) != c.wantErr {
			t.Errorf("LookupCardReadRate(%q) err = %v, wantErr = %v", c.card, err, c.wantErr)
		}
		if rate.RateGBs != c.wantGBs || rate.Measured != c.wantMeasured {
			t.Errorf("LookupCardReadRate(%q) = %+v, want GBs=%g Measured=%v", c.card, rate, c.wantGBs, c.wantMeasured)
		}
	}
}

func TestCardConsistency(t *testing.T) {
	byCard := make(map[string][]*Machine)
	for _, m := range catalog.Machines {
		if m.GPU != nil {
			cardName := strings.ToLower(strings.TrimSpace(m.GPU.Name))
			byCard[cardName] = append(byCard[cardName], m)
		}
	}

	for card, machines := range byCard {
		if len(machines) < 2 {
			continue
		}
		ref := machines[0].GPU
		for _, m := range machines[1:] {
			gpu := m.GPU
			if gpu.MemoryBytes != ref.MemoryBytes {
				t.Errorf("card %q on %s has memory_bytes %d, want %d from %s", card, m.Name, gpu.MemoryBytes, ref.MemoryBytes, machines[0].Name)
			}
			if gpu.MemoryBandwidthBytesPerSec != ref.MemoryBandwidthBytesPerSec {
				t.Errorf("card %q on %s has bandwidth %g, want %g from %s", card, m.Name, gpu.MemoryBandwidthBytesPerSec, ref.MemoryBandwidthBytesPerSec, machines[0].Name)
			}
			if (gpu.MeasuredRead == nil) != (ref.MeasuredRead == nil) {
				t.Errorf("card %q on %s has measured_read %v, want %v from %s", card, m.Name, gpu.MeasuredRead != nil, ref.MeasuredRead != nil, machines[0].Name)
			} else if gpu.MeasuredRead != nil && ref.MeasuredRead != nil {
				if *gpu.MeasuredRead != *ref.MeasuredRead {
					t.Errorf("card %q on %s has measured_read %+v, want %+v from %s", card, m.Name, *gpu.MeasuredRead, *ref.MeasuredRead, machines[0].Name)
				}
			}
		}
	}
}

// TestCheck tests the coordinator matching an agent's reported probe facts
// against the machine catalog, refusing one that differs from what was planned
// with each difference named using the reported values, and reporting unknown
// machines with facts instead of matching to the nearest entry (#663).
func TestCheck(t *testing.T) {
	// 1. Matching a known machine in the catalog.
	g4Probe := &pb.Probe{
		Cpu:            "AMD EPYC 9B45",
		CpuThreads:     48,
		RamBytes:       193273528320,
		Gpu:            "NVIDIA RTX PRO 6000",
		GpuCount:       1,
		StorageDevices: 4,
	}

	m := MatchExact(g4Probe)
	if m == nil || m.Name != "g4-standard-48" {
		t.Fatalf("MatchExact(g4Probe) = %v, want g4-standard-48", m)
	}

	// 2. Successful check when machine matches the plan.
	checked, err := Check("g4-standard-48", g4Probe)
	if err != nil {
		t.Fatalf("Check(g4-standard-48, g4Probe): %v", err)
	}
	if checked.Name != "g4-standard-48" {
		t.Errorf("checked machine: got %q, want g4-standard-48", checked.Name)
	}

	// 3. Coordinator refuses a machine that differs from what was planned, naming each difference.
	_, err = Check("g4-standard-96", g4Probe)
	if err == nil {
		t.Fatal("Check(g4-standard-96, g4Probe): expected error refusing differing machine, got nil")
	}
	errStr := err.Error()
	for _, want := range []string{
		"planned for g4-standard-96",
		"got g4-standard-48",
		"cards: expected 2x NVIDIA RTX PRO 6000, got 1x NVIDIA RTX PRO 6000",
		"CPU threads: expected 96, got 48",
		"RAM: expected 387 GB, got 193 GB",
	} {
		if !strings.Contains(errStr, want) {
			t.Errorf("error message %q missing expected part %q", errStr, want)
		}
	}

	// 4. EPYC 9B14 with 180 threads and 8 GB of RAM must not match c3d-standard-180 (Item 7).
	epycSmallRAM := &pb.Probe{
		Cpu:        "AMD EPYC 9B14 64-Core Processor",
		CpuThreads: 180,
		RamBytes:   8e9,
	}
	if got := MatchExact(epycSmallRAM); got != nil {
		t.Errorf("MatchExact(epycSmallRAM) = %v, want nil", got)
	}
	if _, err := Check("c3d-standard-180", epycSmallRAM); err == nil {
		t.Error("Check(c3d-standard-180, epycSmallRAM) expected error for 8 GB RAM, got nil")
	} else if !strings.Contains(err.Error(), "got 8 GB") {
		t.Errorf("Check error %q missing RAM difference", err.Error())
	}

	// 5. Four L4 cards with threads unreported and 1 GiB of RAM must not match g2-standard-48 (Item 7).
	l4SmallRAM := &pb.Probe{
		Gpu:      "NVIDIA L4",
		GpuCount: 4,
		RamBytes: 1e9,
	}
	if got := MatchExact(l4SmallRAM); got != nil {
		t.Errorf("MatchExact(l4SmallRAM) = %v, want nil", got)
	}
	if _, err := Check("g2-standard-48", l4SmallRAM); err == nil {
		t.Error("Check(g2-standard-48, l4SmallRAM) expected error, got nil")
	} else if !strings.Contains(err.Error(), "CPU threads: not reported") || !strings.Contains(err.Error(), "RAM: expected 206 GB, got 1 GB") {
		t.Errorf("Check error %q missing threads/RAM differences", err.Error())
	}

	// 6. Two NVIDIA L40S cards must not match g2-standard-24 (Item 7).
	l40sProbe := &pb.Probe{
		Gpu:        "NVIDIA L40S",
		GpuCount:   2,
		CpuThreads: 24,
		RamBytes:   101236568064,
	}
	if got := MatchExact(l40sProbe); got != nil {
		t.Errorf("MatchExact(l40sProbe) = %v, want nil", got)
	}
	if _, err := Check("g2-standard-24", l40sProbe); err == nil {
		t.Error("Check(g2-standard-24, l40sProbe) expected error for L40S, got nil")
	} else if !strings.Contains(err.Error(), "card model: expected NVIDIA L4, got NVIDIA L40S") {
		t.Errorf("Check error %q missing card model difference", err.Error())
	}

	// 7. Pod on g4-standard-48 node with no GPU must not match g4-standard-48 (kube-agents-bot finding).
	podNoGPU := &pb.Probe{
		Cpu:        "AMD EPYC 9B45 (Turin)",
		CpuThreads: 48,
		RamBytes:   193273528320,
		GpuCount:   0,
	}
	if got := MatchExact(podNoGPU); got != nil {
		t.Errorf("MatchExact(podNoGPU) = %v, want nil", got)
	}
	if _, err := Check("g4-standard-48", podNoGPU); err == nil {
		t.Error("Check(g4-standard-48, podNoGPU) expected error for missing GPU, got nil")
	} else if !strings.Contains(err.Error(), "cards: expected 1x NVIDIA RTX PRO 6000, got no GPU") {
		t.Errorf("Check error %q missing GPU difference", err.Error())
	}

	// 8. Pod with a smaller share (1x L4, 4 threads, 16 GB RAM) reported as unknown machine with facts.
	podShareProbe := &pb.Probe{
		Cpu:        "Intel(R) Xeon(R) CPU @ 2.20GHz",
		CpuThreads: 4,
		RamBytes:   16e9,
		Gpu:        "NVIDIA L4",
		GpuCount:   1,
	}
	if got := MatchExact(podShareProbe); got != nil {
		t.Errorf("MatchExact(podShareProbe) = %v, want nil", got)
	}
	if _, err := Check("g2-standard-24", podShareProbe); err == nil {
		t.Fatal("Check(g2-standard-24, podShareProbe): expected error, got nil")
	} else {
		errStr := err.Error()
		for _, want := range []string{
			"unknown machine (1x NVIDIA L4, Intel(R) Xeon(R) CPU @ 2.20GHz (4 threads), 16 GB RAM)",
			"cards: expected 2x NVIDIA L4, got 1x NVIDIA L4",
			"CPU threads: expected 24, got 4",
			"RAM: expected 101 GB, got 16 GB",
		} {
			if !strings.Contains(errStr, want) {
				t.Errorf("Check error %q missing %q", errStr, want)
			}
		}
	}

	// 9. Unread placement fact (such as zone in a pod) does not refuse matching hardware (Item 4).
	unreadProbe := &pb.Probe{
		Cpu:            "AMD EPYC 9B45",
		CpuThreads:     48,
		RamBytes:       193273528320,
		Gpu:            "NVIDIA RTX PRO 6000",
		GpuCount:       1,
		StorageDevices: 4,
		Unread:         []string{"zone: metadata server unreachable"},
	}
	if got := MatchExact(unreadProbe); got == nil || got.Name != "g4-standard-48" {
		t.Errorf("MatchExact(unreadProbe) = %v, want g4-standard-48", got)
	}
	if _, err := Check("g4-standard-48", unreadProbe); err != nil {
		t.Errorf("Check with unread zone fact should accept matching hardware, got: %v", err)
	}
}

func TestEffectiveUSDPerHour(t *testing.T) {
	approxEqual := func(got, want float64) bool {
		return math.Abs(got-want) <= 1e-9
	}

	// Cloud machines return OnDemandUSDPerHour unchanged even when custom options are passed.
	l4, err := Lookup("g2-standard-8")
	if err != nil {
		t.Fatalf("Lookup(g2-standard-8): %v", err)
	}
	if got := l4.EffectiveUSDPerHour(); !approxEqual(got, 0.848) {
		t.Errorf("g2-standard-8 EffectiveUSDPerHour() = %v, want 0.848", got)
	}
	if got := l4.EffectiveUSDPerHour(PricingOptions{LifetimeYears: 5, ElectricityUSDPerKWh: 0.50}); !approxEqual(got, 0.848) {
		t.Errorf("g2-standard-8 EffectiveUSDPerHour(custom) = %v, want 0.848", got)
	}
	if got := l4.PriceBasis(); got != "" {
		t.Errorf("g2-standard-8 PriceBasis() = %q, want empty", got)
	}

	// mac-m4-pro computes amortized capital + max power using the 3-year and $0.20/kWh defaults.
	mac, err := Lookup("mac-m4-pro")
	if err != nil {
		t.Fatalf("Lookup(mac-m4-pro): %v", err)
	}
	wantMacDefault := mac.Price.PurchaseUSD/(DefaultLifetimeYears*HoursPerYear) +
		(mac.Price.MaxPowerWatts/1000.0)*DefaultElectricityUSDPerKWh
	if got := mac.EffectiveUSDPerHour(); !approxEqual(got, wantMacDefault) || got <= 0 {
		t.Errorf("mac-m4-pro EffectiveUSDPerHour() = %v, want %v (> 0)", got, wantMacDefault)
	}
	if got := mac.PriceBasis(); got != "owned (3y + 155W @ $0.20/kWh)" {
		t.Errorf("mac-m4-pro PriceBasis() = %q, want %q", got, "owned (3y + 155W @ $0.20/kWh)")
	}

	// Custom PricingOptions adjust machines without per-machine overrides.
	customOpts := PricingOptions{LifetimeYears: 5, ElectricityUSDPerKWh: 0.15}
	wantMacCustom := mac.Price.PurchaseUSD/(5.0*HoursPerYear) + (mac.Price.MaxPowerWatts/1000.0)*0.15
	if got := mac.EffectiveUSDPerHour(customOpts); !approxEqual(got, wantMacCustom) {
		t.Errorf("mac-m4-pro EffectiveUSDPerHour(custom) = %v, want %v", got, wantMacCustom)
	}
	if got := mac.PriceBasis(customOpts); got != "owned (5y + 155W @ $0.15/kWh)" {
		t.Errorf("mac-m4-pro PriceBasis(custom) = %q, want %q", got, "owned (5y + 155W @ $0.15/kWh)")
	}

	// Per-machine overrides take precedence over default PricingOptions.
	perMachine := &Price{
		PurchaseUSD:          4380,
		MaxPowerWatts:        200,
		LifetimeYears:        5,
		ElectricityUSDPerKWh: 0.12,
	}
	wantPerMachine := 4380.0/(5.0*HoursPerYear) + (200.0/1000.0)*0.12
	if got := perMachine.EffectiveUSDPerHour(PricingOptions{LifetimeYears: 2, ElectricityUSDPerKWh: 0.40}); !approxEqual(got, wantPerMachine) {
		t.Errorf("per-machine override EffectiveUSDPerHour() = %v, want %v", got, wantPerMachine)
	}
	if got := perMachine.PriceBasis(); got != "owned (5y + 200W @ $0.12/kWh)" {
		t.Errorf("per-machine PriceBasis() = %q, want %q", got, "owned (5y + 200W @ $0.12/kWh)")
	}

	// Unpriced or nil prices return 0 and an empty basis.
	var nilPrice *Price
	if got := nilPrice.EffectiveUSDPerHour(); got != 0 {
		t.Errorf("nil Price.EffectiveUSDPerHour() = %v, want 0", got)
	}
	if got := (&Price{}).EffectiveUSDPerHour(); got != 0 {
		t.Errorf("empty Price.EffectiveUSDPerHour() = %v, want 0", got)
	}
	if got := (&Price{}).PriceBasis(); got != "" {
		t.Errorf("empty Price.PriceBasis() = %q, want empty", got)
	}

	// Negative, NaN, and +Inf values are ignored rather than producing NaN, +Inf, or "owned ()".
	nan, posInf := math.NaN(), math.Inf(1)
	for _, tc := range []struct {
		name  string
		price *Price
	}{
		{"negative", &Price{OnDemandUSDPerHour: -1, PurchaseUSD: -100, MaxPowerWatts: -50}},
		{"nan", &Price{OnDemandUSDPerHour: nan, PurchaseUSD: nan, MaxPowerWatts: nan}},
		{"posInf", &Price{OnDemandUSDPerHour: posInf, PurchaseUSD: posInf, MaxPowerWatts: posInf}},
	} {
		if got := tc.price.EffectiveUSDPerHour(); got != 0 {
			t.Errorf("%s: EffectiveUSDPerHour() = %v, want 0", tc.name, got)
		}
		if got := tc.price.PriceBasis(); got != "" {
			t.Errorf("%s: PriceBasis() = %q, want empty", tc.name, got)
		}
	}
	// Invalid PricingOptions fall back to defaults rather than poisoning owned-hardware math.
	badOpts := PricingOptions{LifetimeYears: posInf, ElectricityUSDPerKWh: nan}
	if got := mac.EffectiveUSDPerHour(badOpts); !approxEqual(got, wantMacDefault) {
		t.Errorf("mac-m4-pro EffectiveUSDPerHour(badOpts) = %v, want %v", got, wantMacDefault)
	}
	if got := mac.PriceBasis(badOpts); got != "owned (3y + 155W @ $0.20/kWh)" {
		t.Errorf("mac-m4-pro PriceBasis(badOpts) = %q, want default basis", got)
	}
}

func TestResolvePricingOptions(t *testing.T) {
	emptyEnv := func(string) string { return "" }
	opts, err := ParsePricingOptions(emptyEnv)
	if err != nil {
		t.Fatalf("ParsePricingOptions(empty): %v", err)
	}
	if opts != DefaultPricingOptions() {
		t.Errorf("ParsePricingOptions(empty) = %+v, want %+v", opts, DefaultPricingOptions())
	}

	env := map[string]string{
		EnvHardwareLifetimeYears: "4",
		EnvElectricityUSDPerKWh:  "0.125",
	}
	getenv := func(k string) string { return env[k] }
	opts, err = ParsePricingOptions(getenv)
	if err != nil {
		t.Fatalf("ParsePricingOptions(env): %v", err)
	}
	if opts.LifetimeYears != 4 || opts.ElectricityUSDPerKWh != 0.125 {
		t.Errorf("ParsePricingOptions(env) = %+v, want {4, 0.125}", opts)
	}

	// Explicit CLI flag overrides environment variable.
	opts, err = ResolvePricingOptions(getenv, true, 5, false, 0)
	if err != nil {
		t.Fatalf("ResolvePricingOptions(cli override): %v", err)
	}
	if opts.LifetimeYears != 5 || opts.ElectricityUSDPerKWh != 0.125 {
		t.Errorf("ResolvePricingOptions(cli override) = %+v, want {5, 0.125}", opts)
	}

	// Invalid values fail clearly.
	if _, err := ResolvePricingOptions(emptyEnv, true, 0, false, 0); err == nil {
		t.Error("expected error for zero lifetime years")
	}
	if _, err := ResolvePricingOptions(emptyEnv, false, 0, true, -0.1); err == nil {
		t.Error("expected error for negative electricity rate")
	}
	badEnv := func(k string) string {
		if k == EnvHardwareLifetimeYears {
			return "not-a-number"
		}
		return ""
	}
	if _, err := ParsePricingOptions(badEnv); err == nil {
		t.Error("expected error for non-numeric env var")
	}
}

func TestMachineFamily(t *testing.T) {
	wantByCatalog := map[string]string{
		"a2-highgpu-1g":    "a2",
		"a3-highgpu-8g":    "a3",
		"c3d-highmem-180":  "c3d",
		"c3d-standard-16":  "c3d",
		"c3d-standard-60":  "c3d",
		"c3d-standard-180": "c3d",
		"ct5lp-hightpu-1t": "ct5lp",
		"ct5lp-hightpu-4t": "ct5lp",
		"ct5lp-hightpu-8t": "ct5lp",
		"ct6e-standard-1t": "ct6e",
		"ct6e-standard-4t": "ct6e",
		"ct6e-standard-8t": "ct6e",
		"g2-standard-8":    "g2",
		"g2-standard-24":   "g2",
		"g2-standard-48":   "g2",
		"g4-standard-48":   "g4",
		"g4-standard-96":   "g4",
		"mac-m3-ultra":     "mac",
		"mac-m4-max":       "mac",
		"mac-m4-pro":       "mac",
		"n1-standard-8-t4": "n1",
	}

	for _, name := range Names() {
		m, err := Lookup(name)
		if err != nil {
			t.Fatalf("Lookup(%q): %v", name, err)
		}
		got := Family(name)
		if got == "" {
			t.Errorf("Family(%q) is empty", name)
		}
		if got != m.InstanceFamily() {
			t.Errorf("Family(%q) = %q, InstanceFamily() = %q", name, got, m.InstanceFamily())
		}
		if want, ok := wantByCatalog[name]; ok && got != want {
			t.Errorf("Family(%q) = %q, want %q", name, got, want)
		}
	}

	// Aliases (including prefixes that differ from the canonical family), mixed case,
	// and non-catalog machine names resolve cleanly.
	cases := []struct {
		input string
		want  string
	}{
		{"dev-mac", "mac"},
		{"DEV-MAC", "mac"},
		{"m3-ultra", "mac"},
		{"apple-m3-ultra", "mac"},
		{"m4-max", "mac"},
		{"apple-m4-max", "mac"},
		{"m4-pro", "mac"},
		{"a3-highgpu", "a3"},
		{"G2-Standard-24", "g2"},
		{"a3-megagpu-8g", "a3"},
		{"custom", "custom"},
		{"  ", ""},
	}
	for _, tc := range cases {
		if got := Family(tc.input); got != tc.want {
			t.Errorf("Family(%q) = %q, want %q", tc.input, got, tc.want)
		}
	}

	// Explicit Family override on Machine takes precedence over Name prefix.
	override := &Machine{Name: "dev-workstation-1", Family: "Blackwell"}
	if got := override.InstanceFamily(); got != "blackwell" {
		t.Errorf("override.InstanceFamily() = %q, want blackwell", got)
	}
	var nilMachine *Machine
	if got := nilMachine.InstanceFamily(); got != "" {
		t.Errorf("nilMachine.InstanceFamily() = %q, want empty", got)
	}
}

func TestHardwarePricingOptions(t *testing.T) {
	lookup := func(values map[string]string) func(string) (string, bool) {
		return func(key string) (string, bool) {
			v, ok := values[key]
			return v, ok
		}
	}

	var cfg HardwarePricingOptions
	fs := flag.NewFlagSet("test", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	err := options.Parse(fs, []string{"--hardware-lifetime-years=5"}, &cfg, options.WithLookupEnv(lookup(map[string]string{
		EnvHardwareLifetimeYears: "4",
		EnvElectricityUSDPerKWh:  "0.125",
	})))
	if err != nil {
		t.Fatalf("options.Parse: %v", err)
	}
	got, err := cfg.PricingOptions()
	if err != nil {
		t.Fatalf("PricingOptions(): %v", err)
	}
	if got.LifetimeYears != 5 || got.ElectricityUSDPerKWh != 0.125 {
		t.Errorf("PricingOptions() = %+v, want {LifetimeYears:5 ElectricityUSDPerKWh:0.125}", got)
	}
}

func TestTPUCatalogAndProbeMatching(t *testing.T) {
	// Verify v5e and v6e alias resolution and AcceleratorDevice classification.
	v5e, err := Lookup("tpu-v5e-1")
	if err != nil {
		t.Fatalf("Lookup(tpu-v5e-1): %v", err)
	}
	if v5e.Name != "ct5lp-hightpu-1t" || !v5e.IsTPU() || v5e.AcceleratorDevice() != "tpu" {
		t.Fatalf("unexpected v5e entry: %+v", v5e)
	}

	v6e4, err := Lookup("v6e-4")
	if err != nil {
		t.Fatalf("Lookup(v6e-4): %v", err)
	}
	if v6e4.Name != "ct6e-standard-4t" || !v6e4.IsTPU() || v6e4.GPUCount != 4 {
		t.Fatalf("unexpected v6e-4 entry: %+v", v6e4)
	}

	// Probe matching and Check for a 4-chip TPU v6e host.
	v6eProbe := &pb.Probe{
		Device:         "tpu",
		Cpu:            "Intel Xeon Scalable (Emerald Rapids)",
		CpuThreads:     180,
		RamBytes:       773094113280,
		Gpu:            "Cloud TPU v6e",
		GpuMemoryBytes: 32 << 30,
		GpuCount:       4,
	}
	if got := Match(v6eProbe); got == nil || got.Name != "ct6e-standard-4t" {
		t.Fatalf("Match(v6eProbe) = %v, want ct6e-standard-4t", got)
	}
	if got := MatchExact(v6eProbe); got == nil || got.Name != "ct6e-standard-4t" {
		t.Fatalf("MatchExact(v6eProbe) = %v, want ct6e-standard-4t", got)
	}
	if _, err := Check("ct6e-standard-4t", v6eProbe); err != nil {
		t.Errorf("Check(ct6e-standard-4t, v6eProbe): %v", err)
	}

	// Device category mismatch (cuda vs tpu) must fail both Match and Check.
	wrongDevice := &pb.Probe{
		Device:         "cuda",
		Cpu:            "Intel Xeon Scalable (Emerald Rapids)",
		CpuThreads:     180,
		RamBytes:       773094113280,
		Gpu:            "Cloud TPU v6e",
		GpuMemoryBytes: 32 << 30,
		GpuCount:       4,
	}
	if got := Match(wrongDevice); got != nil {
		t.Errorf("Match(wrongDevice) = %v, want nil", got)
	}
	if _, err := Check("ct6e-standard-4t", wrongDevice); err == nil || !strings.Contains(err.Error(), "device: expected tpu, got cuda") {
		t.Errorf("Check(ct6e-standard-4t, wrongDevice) = %v, want device mismatch error", err)
	}

	// Chip count mismatch must fail Check cleanly.
	if _, err := Check("ct6e-standard-8t", v6eProbe); err == nil || !strings.Contains(err.Error(), "cards: expected 8x Cloud TPU v6e, got 4x Cloud TPU v6e") {
		t.Errorf("Check(ct6e-standard-8t, v6eProbe) = %v, want card count mismatch error", err)
	}

	// ParseAccelerator and AcceleratorMemoryGB for GKE TPU and GPU labels.
	for _, tc := range []struct {
		probe *pb.Probe
		want  string
	}{
		{&pb.Probe{Gpu: "tpu-v5-lite-podslice"}, "ct5lp-hightpu-1t"},
		{&pb.Probe{Gpu: "tpu-v5-lite-podslice", GpuCount: 1}, "ct5lp-hightpu-1t"},
		{&pb.Probe{Gpu: "tpu-v5-lite-podslice:1x1"}, "ct5lp-hightpu-1t"},
		{&pb.Probe{Gpu: "tpu-v5-lite-podslice:2x2"}, "ct5lp-hightpu-4t"},
		{&pb.Probe{Gpu: "tpu-v5-lite-podslice:2x2", GpuCount: 4}, "ct5lp-hightpu-4t"},
		{&pb.Probe{Gpu: "tpu-v5-lite-podslice:2x4"}, "ct5lp-hightpu-8t"},
		{&pb.Probe{Gpu: "tpu-v5-lite-device"}, "ct5lp-hightpu-1t"},
		{&pb.Probe{Gpu: "tpu-v5-lite-device:2x2"}, "ct5lp-hightpu-4t"},
		{&pb.Probe{Gpu: "tpu-v5-lite-device:4x4"}, ""},
		{&pb.Probe{Gpu: "tpu-v5-lite-podslice:3x3"}, ""},
		{&pb.Probe{Gpu: "tpu-v5-lite-podslice", Device: "cuda"}, ""},
		{&pb.Probe{Gpu: "tpu-v6e-slice"}, "ct6e-standard-1t"},
		{&pb.Probe{Gpu: "tpu-v6e-slice:2x2"}, "ct6e-standard-4t"},
		{&pb.Probe{Gpu: "tpu-v6e-slice:2x4"}, "ct6e-standard-8t"},
	} {
		got := ""
		if m := Match(tc.probe); m != nil {
			got = m.Name
		}
		if got != tc.want {
			t.Errorf("Match(%+v) = %q, want %q", tc.probe, got, tc.want)
		}
	}
	for _, tc := range []struct {
		label string
		want  string
	}{
		{"tpu-v5-lite-podslice", "cloud tpu v5e"},
		{"tpu-v5-lite-podslice:2x2", "cloud tpu v5e"},
		{"tpu-v5-lite-device", "cloud tpu v5e"},
		{"tpu-v5-lite-device:1x1", "cloud tpu v5e"},
		{"tpu-v6e-slice", "cloud tpu v6e"},
		{"tpu-v6e-slice:2x2", "cloud tpu v6e"},
	} {
		if got := NormalizeCardName(tc.label); got != tc.want {
			t.Errorf("NormalizeCardName(%q) = %q, want %q", tc.label, got, tc.want)
		}
	}
	if rate, err := LookupCardReadRate("tpu-v5-lite-podslice"); err != nil || rate.RateGBs != 819 {
		t.Errorf("LookupCardReadRate(tpu-v5-lite-podslice) = (%+v, %v), want 819 GB/s", rate, err)
	}
	if mem, err := LookupCardMemoryBytes("tpu-v5-lite-podslice:2x2"); err != nil || mem != 16<<30 {
		t.Errorf("LookupCardMemoryBytes(tpu-v5-lite-podslice:2x2) = (%d, %v), want %d", mem, err, int64(16<<30))
	}

	accelCases := []struct {
		raw       string
		wantOK    bool
		wantDev   string
		wantLbl   string
		wantTopo  string
		wantCnt   int
		wantHosts int
		wantGB    float64
	}{
		{"", false, "", "", "", 0, 0, 0},
		{"none", false, "", "", "", 0, 0, 0},
		{"nvidia-l4", true, "cuda", "nvidia-l4", "", 1, 1, 24},
		{"NVIDIA-H200-141GB", true, "cuda", "nvidia-h200-141gb", "", 1, 1, 141},
		{"tpu-v5-lite-podslice", true, "tpu", "tpu-v5-lite-podslice", "1x1", 1, 1, 16},
		{"tpu-v5-lite-device", true, "tpu", "tpu-v5-lite-device", "1x1", 1, 1, 16},
		{"tpu-v5-lite-podslice:2x2", true, "tpu", "tpu-v5-lite-podslice", "2x2", 4, 1, 64},
		{"TPU-V5-LITE-PODSLICE:2X2", true, "tpu", "tpu-v5-lite-podslice", "2x2", 4, 1, 64},
		{"tpu-v5-lite-podslice:2x4", true, "tpu", "tpu-v5-lite-podslice", "2x4", 8, 1, 128},
		{"tpu-v5-lite-podslice:4x4", true, "tpu", "tpu-v5-lite-podslice", "4x4", 4, 4, 256},
		{"tpu-v5-lite-podslice:4x8", true, "tpu", "tpu-v5-lite-podslice", "4x8", 4, 8, 512},
		{"tpu-v6e-slice", true, "tpu", "tpu-v6e-slice", "1x1", 1, 1, 32},
		{"tpu-v6e-slice:2X2", true, "tpu", "tpu-v6e-slice", "2x2", 4, 1, 128},
		{"tpu-v6e-slice:2x4", true, "tpu", "tpu-v6e-slice", "2x4", 8, 1, 256},
		{"tpu-v6e-slice:4x4", true, "tpu", "tpu-v6e-slice", "4x4", 4, 4, 512},
		{"tpu-v6e-slice:4X8", true, "tpu", "tpu-v6e-slice", "4x8", 4, 8, 1024},
		{"tpu-v6e-slice:8x8", true, "tpu", "tpu-v6e-slice", "8x8", 4, 16, 2048},
		{"tpu-v6e-slice:8x16", true, "tpu", "tpu-v6e-slice", "8x16", 4, 32, 4096},
		{"tpu-v6e-slice:16x16", true, "tpu", "tpu-v6e-slice", "16x16", 4, 64, 8192},
		{"tpu-future-slice", true, "tpu", "tpu-future-slice", "1x1", 1, 1, 0},
		{"tpu-v5-lite-device:4x4", false, "", "", "", 0, 0, 0},
		{"TPU-V5-LITE-DEVICE:4x4", false, "", "", "", 0, 0, 0},
		{"tpu-v6e-slice:3x3", false, "", "", "", 0, 0, 0},
		{"tpu-v6e-slice:2x8", false, "", "", "", 0, 0, 0},
		{"tpu-v6e-slice:2x2x2", false, "", "", "", 0, 0, 0},
		{"tpu-v6e-slice:bogus", false, "", "", "", 0, 0, 0},
		{"tpu-v6e-slice:", false, "", "", "", 0, 0, 0},
	}
	for _, tc := range accelCases {
		spec, ok := ParseAccelerator(tc.raw)
		if ok != tc.wantOK {
			t.Errorf("ParseAccelerator(%q) ok = %v, want %v", tc.raw, ok, tc.wantOK)
			continue
		}
		if !ok {
			continue
		}
		if spec.Device != tc.wantDev || spec.Label != tc.wantLbl || spec.Topology != tc.wantTopo ||
			spec.Count != tc.wantCnt || spec.Hosts != tc.wantHosts || spec.MemoryGB != tc.wantGB {
			t.Errorf("ParseAccelerator(%q) = %+v, want {Label:%q Device:%q Topology:%q Count:%d Hosts:%d MemoryGB:%v}",
				tc.raw, spec, tc.wantLbl, tc.wantDev, tc.wantTopo, tc.wantCnt, tc.wantHosts, tc.wantGB)
		}
		if spec.IsMultiHost() != (tc.wantHosts > 1) {
			t.Errorf("ParseAccelerator(%q).IsMultiHost() = %v, want %v", tc.raw, spec.IsMultiHost(), tc.wantHosts > 1)
		}
		gb, memOK := AcceleratorMemoryGB(tc.raw)
		if memOK != (tc.wantGB > 0) || gb != tc.wantGB {
			t.Errorf("AcceleratorMemoryGB(%q) = (%v, %v), want (%v, %v)", tc.raw, gb, memOK, tc.wantGB, tc.wantGB > 0)
		}
		if gotTPU := IsTPUAccelerator(tc.raw); gotTPU != (tc.wantDev == "tpu") {
			t.Errorf("IsTPUAccelerator(%q) = %v, want %v", tc.raw, gotTPU, tc.wantDev == "tpu")
		}
	}
}

func TestLookupCardMemoryBytes(t *testing.T) {
	mustMachineVRAM := func(machine string) int64 {
		t.Helper()
		m, err := Lookup(machine)
		if err != nil || m.GPU == nil {
			t.Fatalf("Lookup(%q): m=%v err=%v", machine, m, err)
		}
		return m.GPU.MemoryBytes
	}
	h200GB, ok := AcceleratorMemoryGB("nvidia-h200-141gb")
	if !ok {
		t.Fatal("AcceleratorMemoryGB(nvidia-h200-141gb) not found")
	}
	cases := []struct {
		name      string
		wantBytes int64
		wantErr   bool
	}{
		{name: "NVIDIA L4", wantBytes: mustMachineVRAM("g2-standard-8")},
		{name: "l4", wantBytes: mustMachineVRAM("g2-standard-8")},
		{name: "NVIDIA RTX PRO 6000 Blackwell Server Edition", wantBytes: mustMachineVRAM("g4-standard-48")},
		{name: "NVIDIA H100 80GB HBM3", wantBytes: mustMachineVRAM("a3-highgpu-8g")},
		{name: "nvidia a100-sxm4-40gb", wantBytes: mustMachineVRAM("a2-highgpu-1g")},
		{name: "Apple M3 Ultra GPU", wantBytes: mustMachineVRAM("mac-m3-ultra")},
		{name: "m3-ultra", wantBytes: mustMachineVRAM("mac-m3-ultra")},
		{name: "Apple M4 Max GPU", wantBytes: mustMachineVRAM("mac-m4-max")},
		{name: "m4-max", wantBytes: mustMachineVRAM("mac-m4-max")},
		{name: "nvidia h200 141gb", wantBytes: int64(h200GB * float64(int64(1)<<30))},
		{name: "a100", wantErr: true},
		{name: "unknown-gpu-9999", wantErr: true},
		{name: "", wantErr: true},
	}
	for _, tc := range cases {
		got, err := LookupCardMemoryBytes(tc.name)
		if tc.wantErr {
			if err == nil {
				t.Errorf("LookupCardMemoryBytes(%q) = %d, want error", tc.name, got)
			}
			continue
		}
		if err != nil {
			t.Errorf("LookupCardMemoryBytes(%q) error = %v, want %d", tc.name, err, tc.wantBytes)
			continue
		}
		if got != tc.wantBytes {
			t.Errorf("LookupCardMemoryBytes(%q) = %d, want %d", tc.name, got, tc.wantBytes)
		}
	}
}

func TestParseAcceleratorMPS(t *testing.T) {
	for _, tc := range []struct {
		raw        string
		wantOK     bool
		wantDevice string
		wantMemGB  float64
	}{
		{"mac-m3-ultra", true, "mps", 512},
		{"m3-ultra", true, "mps", 512},
		{"apple-m3-ultra", true, "mps", 512},
		{"m3-ultra-96gb", true, "mps", 0},
		{"apple-m3-ultra-96gb", true, "mps", 0},
		{"mac-m4-max", true, "mps", 128},
		{"m4-max", true, "mps", 128},
		{"apple-m4-max", true, "mps", 128},
		{"m4-max-36gb", true, "mps", 0},
		{"apple-m4-max-36gb", true, "mps", 0},
		{"mac-m4-pro", true, "mps", 48},
		{"m4-pro", true, "mps", 48},
		{"apple-m4-pro", true, "mps", 48},
		{"apple-m4-pro-24gb", true, "mps", 0},
		{"apple-m3-max", true, "mps", 0},
		{"apple-m4", true, "mps", 0},
		{"apple-m4-ultra", true, "mps", 0},
		{"mps", true, "mps", 0},
		{"mps:2x2", false, "", 0},
		{"mps:garbage", false, "", 0},
	} {
		spec, ok := ParseAccelerator(tc.raw)
		if ok != tc.wantOK || spec.Device != tc.wantDevice || spec.MemoryGB != tc.wantMemGB {
			t.Errorf("ParseAccelerator(%q) = (%+v, %v), want (Device=%q MemoryGB=%g, %v)",
				tc.raw, spec, ok, tc.wantDevice, tc.wantMemGB, tc.wantOK)
		}
	}
}
