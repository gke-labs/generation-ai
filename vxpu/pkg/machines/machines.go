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

// Package machines is the coordinator's machine database (#394). It has
// three parts:
//   - the catalog of machine types vXPU knows, one YAML file per type in
//     catalog/. Each file lists the machine's CPUs, GPUs, memory and
//     bandwidths, local storage, network, prices, and what we measured on it;
//   - Probe, what an executor reports about the machine it runs on;
//   - Match, which finds the catalog machine a probe describes.
//
// The planner uses it to price layouts (#349).
package machines

import (
	"embed"
	"fmt"
	"path"
	"sort"
	"strings"

	"sigs.k8s.io/yaml"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// ComputeByDtype is peak throughput by precision, in FLOPS.
type ComputeByDtype struct {
	FP32 float64 `json:"fp32"`
	BF16 float64 `json:"bf16"`
	FP8  float64 `json:"fp8"`
}

// MeasuredRead is the card's measured memory read rate and its provenance.
type MeasuredRead struct {
	// BytesPerSec is the measured sequential memory read rate in bytes per second.
	BytesPerSec float64 `json:"bytes_per_sec"`
	// When is the date the measurement was recorded.
	When string `json:"when,omitempty"`
	// Where is the machine type or environment where the measurement was taken.
	Where string `json:"where,omitempty"`
	// How is the command or method used to perform the measurement.
	How string `json:"how,omitempty"`
}

// GPU is one accelerator device (a GPU card, an Apple Silicon GPU, or a Cloud TPU chip).
type GPU struct {
	Name string `json:"name"`
	// Device is the accelerator device category ("cuda", "tpu", or "mps"). When empty, it defaults to "cuda".
	Device                     string          `json:"device,omitempty"`
	MemoryBytes                int64           `json:"memory_bytes"`
	MemoryBandwidthBytesPerSec float64         `json:"memory_bandwidth_bytes_per_sec,omitempty"`
	MeasuredRead               *MeasuredRead   `json:"measured_read,omitempty"`
	PeakComputeFLOPS           *ComputeByDtype `json:"peak_compute_flops,omitempty"`
	SMCount                    int             `json:"sm_count,omitempty"`
	PCIeGen                    int             `json:"pcie_gen,omitempty"`
	PCIeLanes                  int             `json:"pcie_lanes,omitempty"`
	// PCIeBandwidthBytesPerSec is the PCIe bandwidth between host and device in each direction.
	PCIeBandwidthBytesPerSec float64 `json:"pcie_bandwidth_bytes_per_sec,omitempty"`
}

// CPU is the host processor.
type CPU struct {
	Model                      string           `json:"model"`
	Cores                      int              `json:"cores"`
	Threads                    int              `json:"threads"`
	SIMD                       string           `json:"simd"`
	MemoryBandwidthBytesPerSec float64          `json:"memory_bandwidth_bytes_per_sec,omitempty"`
	CacheSizes                 map[string]int64 `json:"cache_sizes,omitempty"`
}

// LocalStorage is the machine's local NVMe, all devices together.
type LocalStorage struct {
	Devices                   int     `json:"devices"`
	CapacityBytes             int64   `json:"capacity_bytes"`
	ReadBandwidthBytesPerSec  float64 `json:"read_bandwidth_bytes_per_sec"`
	WriteBandwidthBytesPerSec float64 `json:"write_bandwidth_bytes_per_sec"`
	ReadIOPS                  float64 `json:"read_iops"`
	WriteIOPS                 float64 `json:"write_iops"`
}

// Network is the machine's network interface.
type Network struct {
	BandwidthBytesPerSec float64 `json:"bandwidth_bytes_per_sec"`
}

// Price holds hourly cloud pricing or owned/leased hardware cost parameters.
type Price struct {
	// OnDemandUSDPerHour is the cloud on-demand hourly price in USD.
	OnDemandUSDPerHour float64 `json:"on_demand_usd_per_hour"`
	// SpotUSDPerHour is the cloud spot or preemptible hourly price in USD.
	SpotUSDPerHour float64 `json:"spot_usd_per_hour"`
	// PurchaseUSD is the purchase or total lease cost in USD for owned or leased hardware.
	PurchaseUSD float64 `json:"purchase_usd,omitempty"`
	// MaxPowerWatts is the maximum wall power draw in watts for owned or leased hardware.
	MaxPowerWatts float64 `json:"max_power_watts,omitempty"`
	// LifetimeYears overrides the default amortization lifetime in years for this machine.
	LifetimeYears float64 `json:"lifetime_years,omitempty"`
	// ElectricityUSDPerKWh overrides the default electricity price in USD per kilowatt-hour for this machine.
	ElectricityUSDPerKWh float64 `json:"electricity_usd_per_kwh,omitempty"`
}

// Interconnect describes the chip-to-chip interconnect connecting accelerators
// within a multi-chip machine, such as Cloud TPU Inter-Chip Interconnect (ICI).
type Interconnect struct {
	// Type identifies the interconnect technology (for example "ici").
	Type string `json:"type"`
	// Topology names the physical chip grid topology (for example "2x2" or "2x4").
	Topology string `json:"topology"`
	// MeshShape lists the physical chip grid dimensions matching Topology (for example [2, 2] or [2, 4]).
	MeshShape []int `json:"mesh_shape,omitempty"`
	// LinkBandwidthBytesPerSec is the unidirectional bandwidth of one interconnect link in bytes per second.
	LinkBandwidthBytesPerSec float64 `json:"link_bandwidth_bytes_per_sec"`
	// BisectionBandwidthBytesPerSec is the aggregate unidirectional bisection bandwidth across the chip mesh in bytes per second.
	BisectionBandwidthBytesPerSec float64 `json:"bisection_bandwidth_bytes_per_sec"`
	// HopLatencyNs is the per-hop link transfer latency in nanoseconds.
	HopLatencyNs float64 `json:"hop_latency_ns,omitempty"`
}

// ChipCount returns the product of MeshShape dimensions, or 0 when MeshShape is empty or invalid.
func (ic *Interconnect) ChipCount() int {
	if ic == nil || len(ic.MeshShape) == 0 {
		return 0
	}
	n := 1
	for _, dim := range ic.MeshShape {
		if dim <= 0 {
			return 0
		}
		n *= dim
	}
	return n
}

// Machine is one machine type.
type Machine struct {
	Name string `json:"name"`
	// Family is the optional instance family identifier (such as "g2" or "c3d"). When empty, InstanceFamily derives it from Name.
	Family string `json:"family,omitempty"`
	// Aliases lists other names that Lookup accepts for this machine type.
	Aliases  []string `json:"aliases,omitempty"`
	CPU      CPU      `json:"cpu"`
	RAMBytes int64    `json:"ram_bytes"`
	// GPU is the configuration of each GPU.
	GPU      *GPU `json:"gpu,omitempty"`
	GPUCount int  `json:"gpu_count"`
	// Interconnect is the chip-to-chip interconnect connecting accelerators within this machine.
	Interconnect *Interconnect `json:"interconnect,omitempty"`
	Storage      *LocalStorage `json:"storage,omitempty"`
	Network      *Network      `json:"network,omitempty"`
	Price        *Price        `json:"price,omitempty"`
	// Measured maps benchmark metric names, such as kernel bandwidths or usable memory, to values recorded on this machine.
	Measured    map[string]any `json:"measured,omitempty"`
	Description string         `json:"description,omitempty"`
}

// InstanceFamily returns the instance family identifier for m, such as "g2",
// "g4", "c3d", "a2", "a3", "n1", or "mac". It uses the explicit Family field
// when set and otherwise derives the family prefix from Name.
func (m *Machine) InstanceFamily() string {
	if m == nil {
		return ""
	}
	if fam := strings.ToLower(strings.TrimSpace(m.Family)); fam != "" {
		return fam
	}
	return deriveMachineFamily(m.Name)
}

// Family returns the instance family identifier for a machine name or alias.
// It resolves catalog entries and aliases first and falls back to deriving the
// family prefix from name for machines outside the catalog.
func Family(name string) string {
	if m, ok := lookupCatalog(name); ok {
		return m.InstanceFamily()
	}
	return deriveMachineFamily(name)
}

func deriveMachineFamily(name string) string {
	trimmed := strings.ToLower(strings.TrimSpace(name))
	if trimmed == "" {
		return ""
	}
	if prefix, _, ok := strings.Cut(trimmed, "-"); ok && prefix != "" {
		return prefix
	}
	return trimmed
}

// AcceleratorDevice returns the accelerator device category ("cuda", "tpu", "mps", or "cpu").
func (m *Machine) AcceleratorDevice() string {
	if m == nil || m.GPU == nil || m.GPUCount == 0 {
		return "cpu"
	}
	if dev := strings.ToLower(strings.TrimSpace(m.GPU.Device)); dev != "" {
		return dev
	}
	return "cuda"
}

// IsTPU reports whether the machine uses Cloud TPU accelerators.
func (m *Machine) IsTPU() bool {
	return m.AcceleratorDevice() == "tpu"
}

// HasTPUInterconnect reports whether m is a multi-chip Cloud TPU machine with
// an ICI interconnect entry.
func (m *Machine) HasTPUInterconnect() bool {
	return m != nil && m.IsTPU() && m.GPUCount > 1 &&
		m.Interconnect != nil && strings.EqualFold(strings.TrimSpace(m.Interconnect.Type), "ici")
}

// GPUMemoryBandwidthGBs returns the GPU's nominal memory bandwidth in GB/s,
// or 0 when the machine has no GPU.
func (m *Machine) GPUMemoryBandwidthGBs() float64 {
	if m == nil || m.GPU == nil {
		return 0
	}
	return m.GPU.MemoryBandwidthBytesPerSec / 1e9
}

// GPUMeasuredReadRateGBs returns the GPU's measured read rate in GB/s
// (or the nominal memory bandwidth when unmeasured) and whether it was measured.
// It returns (0, false) when the machine has no GPU.
func (m *Machine) GPUMeasuredReadRateGBs() (float64, bool) {
	if m == nil || m.GPU == nil {
		return 0, false
	}
	if m.GPU.MeasuredRead != nil && m.GPU.MeasuredRead.BytesPerSec > 0 {
		return m.GPU.MeasuredRead.BytesPerSec / 1e9, true
	}
	return m.GPUMemoryBandwidthGBs(), false
}

// The catalog keeps one YAML file per machine type, named for the type, so
// a person can read and review each machine on its own. Sizes are in bytes
// and rates in bytes per second. The files write round numbers in
// exponent form, such as 24e9, when that is exact.
//
//go:embed catalog/*.yaml
var catalogFiles embed.FS

var catalog = struct {
	Aliases  map[string]string
	Machines map[string]*Machine
}{map[string]string{}, map[string]*Machine{}}

func init() {
	files, err := catalogFiles.ReadDir("catalog")
	if err != nil {
		panic(fmt.Sprintf("machines: catalog: %v", err))
	}
	for _, f := range files {
		data, err := catalogFiles.ReadFile(path.Join("catalog", f.Name()))
		if err != nil {
			panic(fmt.Sprintf("machines: catalog/%s: %v", f.Name(), err))
		}
		m := &Machine{}
		if err := yaml.UnmarshalStrict(data, m); err != nil {
			panic(fmt.Sprintf("machines: catalog/%s: %v", f.Name(), err))
		}
		if want := strings.TrimSuffix(f.Name(), ".yaml"); m.Name != want {
			panic(fmt.Sprintf("machines: catalog/%s names machine %q, want %q", f.Name(), m.Name, want))
		}
		if ic := m.Interconnect; ic != nil {
			if ic.ChipCount() != m.GPUCount {
				panic(fmt.Sprintf("machines: catalog/%s interconnect mesh_shape %v has %d chips, want gpu_count %d",
					f.Name(), ic.MeshShape, ic.ChipCount(), m.GPUCount))
			}
			if ic.LinkBandwidthBytesPerSec <= 0 || ic.BisectionBandwidthBytesPerSec <= 0 {
				panic(fmt.Sprintf("machines: catalog/%s interconnect bandwidths must be positive", f.Name()))
			}
		}
		catalog.Machines[m.Name] = m
		for _, alias := range m.Aliases {
			if other, ok := catalog.Aliases[alias]; ok {
				panic(fmt.Sprintf("machines: alias %q is both %s's and %s's", alias, other, m.Name))
			}
			catalog.Aliases[alias] = m.Name
		}
	}
	for alias, name := range catalog.Aliases { // Lookup checks aliases first, so one would hide a machine of that name
		if _, ok := catalog.Machines[alias]; ok {
			panic(fmt.Sprintf("machines: %s's alias %q is another machine's name", name, alias))
		}
	}
}

// Names lists the catalog's machines, sorted.
func Names() []string {
	var names []string
	for name := range catalog.Machines {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func lookupCatalog(name string) (*Machine, bool) {
	key := strings.ToLower(strings.TrimSpace(name))
	if alias, ok := catalog.Aliases[key]; ok {
		key = alias
	}
	m, ok := catalog.Machines[key]
	return m, ok
}

// Find looks up a machine by name or alias, in any case, and reports whether
// the catalog contains a match.
func Find(name string) (*Machine, bool) {
	return lookupCatalog(name)
}

// Lookup finds a machine by name or alias, in any case.
func Lookup(name string) (*Machine, error) {
	if m, ok := lookupCatalog(name); ok {
		return m, nil
	}
	return nil, fmt.Errorf("unknown machine %q; known: %s", name, strings.Join(Names(), ", "))
}

// cardAliases maps common short names and driver strings to catalog accelerator names.
var cardAliases = map[string]string{
	"l4":             "nvidia l4",
	"t4":             "nvidia tesla t4",
	"nvidia t4":      "nvidia tesla t4",
	"a100-40gb":      "nvidia a100-sxm4-40gb",
	"a100-sxm4-40gb": "nvidia a100-sxm4-40gb",
	"h100":           "nvidia h100 80gb hbm3",
	"m3 ultra":       "apple m3 ultra gpu",
	"m3-ultra":       "apple m3 ultra gpu",
	"m4 max":         "apple m4 max gpu",
	"m4-max":         "apple m4 max gpu",
	"m4 pro":         "apple m4 pro gpu",
	"m4-pro":         "apple m4 pro gpu",
	"nvidia rtx pro 6000 blackwell server edition": "nvidia rtx pro 6000",
	"rtx pro 6000 blackwell server edition":        "nvidia rtx pro 6000",
	"tpu v5e":                                      "cloud tpu v5e",
	"tpu-v5e":                                      "cloud tpu v5e",
	"v5e":                                          "cloud tpu v5e",
	"tpu v5 lite":                                  "cloud tpu v5e",
	"tpu-v5-lite":                                  "cloud tpu v5e",
	"tpu-v5-lite-podslice":                         "cloud tpu v5e",
	"tpu-v5-lite-device":                           "cloud tpu v5e",
	"tpu v6e":                                      "cloud tpu v6e",
	"tpu-v6e":                                      "cloud tpu v6e",
	"v6e":                                          "cloud tpu v6e",
	"trillium":                                     "cloud tpu v6e",
	"tpu-v6e-slice":                                "cloud tpu v6e",
}

// NormalizeCardName normalizes a GPU or TPU card string or GKE accelerator
// label (such as "NVIDIA RTX PRO 6000 Blackwell Server Edition" or
// "tpu-v5-lite-podslice:2x2") to its canonical lowercase catalog name using
// cardAliases.
func NormalizeCardName(name string) string {
	target := strings.ToLower(strings.TrimSpace(name))
	if alias, ok := cardAliases[target]; ok {
		return alias
	}
	if spec, ok := ParseAccelerator(target); ok && spec.Device == "tpu" {
		if alias, ok := cardAliases[spec.Label]; ok {
			return alias
		}
	}
	return target
}

// CardReadRate is a card's read rate for computing its floor time, and whether it was measured.
type CardReadRate struct {
	// RateGBs is the card's memory read rate in GB/s.
	RateGBs float64
	// Measured indicates whether RateGBs was measured or taken from nominal bandwidth.
	Measured bool
}

// LookupCardReadRate finds the memory read rate in GB/s for a GPU card by name,
// returning the measured read rate when available and the nominal bandwidth otherwise.
func LookupCardReadRate(name string) (CardReadRate, error) {
	target := NormalizeCardName(name)
	if target == "" {
		return CardReadRate{}, fmt.Errorf("empty card name")
	}
	if target == "a100" {
		return CardReadRate{}, fmt.Errorf("ambiguous card %q: specify 40gb or 80gb (e.g. \"a100-40gb\")", name)
	}
	for _, mName := range Names() {
		m := catalog.Machines[mName]
		if m.GPU != nil && strings.EqualFold(m.GPU.Name, target) {
			rate, measured := m.GPUMeasuredReadRateGBs()
			return CardReadRate{RateGBs: rate, Measured: measured}, nil
		}
	}
	return CardReadRate{}, fmt.Errorf("unknown card %q in machine catalog", name)
}

// LookupCardMemoryBytes returns the per-device accelerator memory in bytes for
// a GPU or TPU card name. It checks the machine catalog first for measured
// usable device memory and falls back to the GKE accelerator memory table.
func LookupCardMemoryBytes(name string) (int64, error) {
	target := NormalizeCardName(name)
	if target == "" {
		return 0, fmt.Errorf("empty card name")
	}
	if target == "a100" {
		return 0, fmt.Errorf("ambiguous card %q: specify 40gb or 80gb (e.g. \"a100-40gb\")", name)
	}
	for _, mName := range Names() {
		m := catalog.Machines[mName]
		if m.GPU != nil && m.GPU.MemoryBytes > 0 && strings.EqualFold(m.GPU.Name, target) {
			return m.GPU.MemoryBytes, nil
		}
	}
	label := strings.ReplaceAll(target, " ", "-")
	if gb, ok := acceleratorMemoryGB[label]; ok && gb > 0 {
		return int64(gb * float64(int64(1)<<30)), nil
	}
	return 0, fmt.Errorf("unknown card %q in machine catalog", name)
}

// ProbeOf is what an executor on m would report (Match(ProbeOf(m)) is m):
// for planning on machines not yet running (vxpu explain --machines).
func ProbeOf(m *Machine) *pb.Probe {
	p := &pb.Probe{Device: "cpu", Cpu: m.CPU.Model, CpuThreads: int32(m.CPU.Threads), Simd: m.CPU.SIMD, RamBytes: m.RAMBytes}
	if m.GPU != nil && m.GPUCount > 0 {
		p.Device, p.Gpu, p.GpuMemoryBytes, p.GpuCount = m.AcceleratorDevice(), m.GPU.Name, m.GPU.MemoryBytes, int32(m.GPUCount)
	}
	if m.Storage != nil && m.Storage.Devices > 0 {
		p.StorageDevices = int32(m.Storage.Devices)
		p.StorageBytes = m.Storage.CapacityBytes
	}
	return p
}

// Match finds the catalog machine a probe describes, or nil. An unknown
// accelerator or host CPU does not borrow another machine's numbers: an
// accelerator must also have the catalog's memory (within 5%), which tells
// apart the siblings a name matches (an A100 80GB from an A100 40GB, an RTX
// PRO 6000 Workstation from the server edition).
func Match(p *pb.Probe) *Machine {
	if p == nil {
		return nil
	}
	at := func(name string) *Machine { return catalog.Machines[name] }
	if p.Gpu != "" {
		m := matchGPU(p, at)
		if m == nil || m.GPU == nil {
			return m
		}
		if dev := strings.ToLower(strings.TrimSpace(strings.Split(p.Device, ":")[0])); dev != "" {
			if dev == "xla" {
				dev = "tpu"
			}
			if m.AcceleratorDevice() != dev {
				return nil
			}
		}
		if p.GpuMemoryBytes == 0 {
			return m
		}
		if diff := float64(p.GpuMemoryBytes-m.GPU.MemoryBytes) / float64(m.GPU.MemoryBytes); diff < -0.05 || diff > 0.05 {
			return nil
		}
		return m
	}
	return matchCPU(p, at)
}

func matchGPU(p *pb.Probe, at func(string) *Machine) *Machine {
	gpu := strings.ToLower(strings.TrimSpace(p.Gpu))
	gpuCount := p.GpuCount
	if spec, ok := ParseAccelerator(gpu); ok && spec.Device == "tpu" {
		gpu = spec.Label
		if gpuCount == 0 {
			gpuCount = int32(spec.Count)
		}
	} else if base, _, hasTopo := strings.Cut(gpu, ":"); hasTopo && isTPULabel(base) {
		return nil
	}
	switch {
	case strings.Contains(gpu, "tpu") && (strings.Contains(gpu, "v5e") || strings.Contains(gpu, "v5 lite") || strings.Contains(gpu, "v5-lite")):
		switch gpuCount {
		case 0, 1:
			return at("ct5lp-hightpu-1t")
		case 4:
			return at("ct5lp-hightpu-4t")
		case 8:
			return at("ct5lp-hightpu-8t")
		}
	case strings.Contains(gpu, "tpu") && (strings.Contains(gpu, "v6e") || strings.Contains(gpu, "trillium")):
		switch gpuCount {
		case 0, 1:
			return at("ct6e-standard-1t")
		case 4:
			return at("ct6e-standard-4t")
		case 8:
			return at("ct6e-standard-8t")
		}
	case strings.Contains(gpu, "rtx pro 6000"): // not an RTX A6000, not an L4
		if gpuCount <= 1 {
			return at("g4-standard-48")
		}
		return at("g4-standard-96")
	case strings.Contains(gpu, "h100") && gpuCount == 8:
		return at("a3-highgpu-8g")
	case strings.Contains(gpu, "a100") && gpuCount <= 1:
		return at("a2-highgpu-1g")
	case strings.Contains(gpu, "l4") && gpuCount <= 1:
		return at("g2-standard-8")
	case strings.Contains(gpu, "l4") && gpuCount == 2:
		return at("g2-standard-24")
	case strings.Contains(gpu, "l4") && gpuCount == 4:
		return at("g2-standard-48")
	case strings.Contains(gpu, "t4") && gpuCount <= 1:
		return at("n1-standard-8-t4")
	case matchMPSMachine(gpu) != "" && gpuCount <= 1:
		return at(matchMPSMachine(gpu))
	}
	return nil
}

func matchCPU(p *pb.Probe, at func(string) *Machine) *Machine {
	cpu := strings.ToLower(p.Cpu)
	switch {
	case matchMPSMachine(cpu) != "":
		m := at(matchMPSMachine(cpu))
		if m == nil {
			return nil
		}
		if p.RamBytes > 0 && m.RAMBytes > 0 {
			if diff := float64(p.RamBytes-m.RAMBytes) / float64(m.RAMBytes); diff < -0.05 || diff > 0.05 {
				return nil
			}
		}
		return m
	case strings.Contains(cpu, "9b14") || strings.Contains(cpu, "genoa"):
		if p.RamBytes >= 1000<<30 {
			return at("c3d-highmem-180")
		}
		if p.CpuThreads >= 120 {
			return at("c3d-standard-180")
		}
		if p.CpuThreads > 0 && p.CpuThreads <= 24 {
			return at("c3d-standard-16")
		}
		return at("c3d-standard-60")
	case strings.Contains(cpu, "9b45") || strings.Contains(cpu, "turin") || strings.Contains(cpu, "9005"):
		if p.CpuThreads >= 72 {
			return at("g4-standard-96")
		}
		return at("g4-standard-48")
	}
	return nil
}

// Compare compares the reported probe facts against a catalog machine,
// returning a list of differences naming the expected and reported values.
// It returns nil if the probe matches m.
func Compare(m *Machine, p *pb.Probe) []string {
	if p == nil {
		return []string{"probe is nil"}
	}
	var diffs []string

	// Device category
	if dev := strings.ToLower(strings.TrimSpace(p.Device)); dev != "" && dev != m.AcceleratorDevice() {
		diffs = append(diffs, fmt.Sprintf("device: expected %s, got %s", m.AcceleratorDevice(), dev))
	}

	// Cards
	if int32(m.GPUCount) != p.GpuCount {
		diffs = append(diffs, fmt.Sprintf("cards: expected %s, got %s", describeGPU(m), describeProbeGPU(p)))
	} else if m.GPUCount > 0 {
		if !cardMatches(m.GPU.Name, p.Gpu) {
			diffs = append(diffs, fmt.Sprintf("card model: expected %s, got %s", m.GPU.Name, p.Gpu))
		}
		if p.GpuMemoryBytes > 0 && m.GPU.MemoryBytes > 0 {
			diff := float64(p.GpuMemoryBytes-m.GPU.MemoryBytes) / float64(m.GPU.MemoryBytes)
			if diff < -0.05 || diff > 0.05 {
				diffs = append(diffs, fmt.Sprintf("card memory: expected %.0f GB, got %.0f GB",
					float64(m.GPU.MemoryBytes)/1e9, float64(p.GpuMemoryBytes)/1e9))
			}
		}
	}

	// CPU Threads
	if p.CpuThreads == 0 {
		diffs = append(diffs, "CPU threads: not reported")
	} else if int(p.CpuThreads) != m.CPU.Threads {
		diffs = append(diffs, fmt.Sprintf("CPU threads: expected %d, got %d", m.CPU.Threads, p.CpuThreads))
	}

	// RAM
	if p.RamBytes == 0 {
		diffs = append(diffs, "RAM: not reported")
	} else {
		diff := float64(p.RamBytes-m.RAMBytes) / float64(m.RAMBytes)
		if diff < -0.10 || diff > 0.10 {
			diffs = append(diffs, fmt.Sprintf("RAM: expected %.0f GB, got %.0f GB",
				float64(m.RAMBytes)/1e9, float64(p.RamBytes)/1e9))
		}
	}

	// Local Disks
	if m.Storage != nil && m.Storage.Devices > 0 && m.InstanceFamily() != "mac" {
		if int(p.StorageDevices) != m.Storage.Devices {
			diffs = append(diffs, fmt.Sprintf("local disks: expected %d devices, got %d",
				m.Storage.Devices, p.StorageDevices))
		}
	}

	return diffs
}

// MatchExact finds the catalog machine that matches the probe's facts
// fact by fact. Unlike Match, which allows partial probes to identify
// a host type for planning, MatchExact requires all reported hardware
// facts (cards, CPU threads, RAM within 10%) to match the entry,
// returning nil if the probe describes a machine the database does not know.
func MatchExact(p *pb.Probe) *Machine {
	for _, name := range Names() {
		m, err := Lookup(name)
		if err != nil {
			continue
		}
		if len(Compare(m, p)) == 0 {
			return m
		}
	}
	return nil
}

// Check compares the facts a probe describes against what the plan
// expected. If the machine is unknown in the catalog or differs from
// what was planned, it returns an error naming each difference using
// the reported values.
func Check(planned string, p *pb.Probe) (*Machine, error) {
	want, err := Lookup(planned)
	if err != nil {
		return nil, fmt.Errorf("planned machine: %w", err)
	}
	diffs := Compare(want, p)
	if len(diffs) > 0 {
		actual := MatchExact(p)
		if actual != nil {
			return nil, fmt.Errorf("planned for %s, got %s: %s", want.Name, actual.Name, strings.Join(diffs, "; "))
		}
		facts := FormatFacts(p)
		if facts == "" {
			facts = "no hardware facts"
		}
		return nil, fmt.Errorf("planned for %s, but machine does not match: unknown machine (%s): %s",
			want.Name, facts, strings.Join(diffs, "; "))
	}
	return want, nil
}

func cardMatches(want, got string) bool {
	return NormalizeCardName(want) == NormalizeCardName(got)
}

// FormatFacts formats a probe's facts for error and status messages.
func FormatFacts(p *pb.Probe) string {
	if p == nil {
		return ""
	}
	var parts []string
	if p.GpuCount > 0 {
		parts = append(parts, describeProbeGPU(p))
	}
	if p.Cpu != "" {
		if p.CpuThreads > 0 {
			parts = append(parts, fmt.Sprintf("%s (%d threads)", p.Cpu, p.CpuThreads))
		} else {
			parts = append(parts, p.Cpu)
		}
	} else if p.CpuThreads > 0 {
		parts = append(parts, fmt.Sprintf("%d CPU threads", p.CpuThreads))
	}
	if p.RamBytes > 0 {
		parts = append(parts, fmt.Sprintf("%.0f GB RAM", float64(p.RamBytes)/1e9))
	}
	if p.StorageDevices > 0 {
		parts = append(parts, fmt.Sprintf("%d local disks", p.StorageDevices))
	}
	return strings.Join(parts, ", ")
}

func describeGPU(m *Machine) string {
	if m.GPU == nil || m.GPUCount == 0 {
		return "no GPU"
	}
	return fmt.Sprintf("%dx %s", m.GPUCount, m.GPU.Name)
}

func describeProbeGPU(p *pb.Probe) string {
	if p == nil || p.GpuCount == 0 {
		return "no GPU"
	}
	if p.Gpu == "" {
		return fmt.Sprintf("%d GPUs", p.GpuCount)
	}
	return fmt.Sprintf("%dx %s", p.GpuCount, p.Gpu)
}

func matchMPSMachine(s string) string {
	switch {
	case isM3Ultra(s):
		return "mac-m3-ultra"
	case isM4Max(s):
		return "mac-m4-max"
	case isM4Pro(s):
		return "mac-m4-pro"
	default:
		return ""
	}
}

func isM3Ultra(s string) bool {
	return strings.Contains(s, "m3 ultra") || strings.Contains(s, "m3-ultra")
}

func isM4Max(s string) bool {
	return strings.Contains(s, "m4 max") || strings.Contains(s, "m4-max")
}

func isM4Pro(s string) bool {
	return strings.Contains(s, "m4 pro") || strings.Contains(s, "m4-pro")
}

// AcceleratorSpec describes a GKE accelerator configuration parsed from a
// router accelerator label (such as "nvidia-l4", "tpu-v5-lite-podslice",
// "tpu-v6e-slice:2x2", or "tpu-v6e-slice:4x4").
type AcceleratorSpec struct {
	// Label is the GKE node selector accelerator value (such as "nvidia-l4" or "tpu-v5-lite-podslice").
	Label string
	// Device is the accelerator device category ("cuda", "tpu", or "mps").
	Device string
	// Topology is the GKE TPU slice topology (such as "1x1", "2x2", "2x4", "4x4", or "4x8"), or empty for GPUs.
	Topology string
	// Count is the number of accelerator devices (GPUs or TPU chips) requested per pod.
	Count int
	// Hosts is the number of coordinated host pods in the slice (1 for GPUs and single-host TPUs, >1 for multi-host TPU slices).
	Hosts int
	// MemoryGB is the total on-board accelerator memory across all devices in the slice in GB, or 0 if unknown.
	MemoryGB float64
}

// IsMultiHost reports whether the accelerator spans multiple coordinated host pods.
func (s AcceleratorSpec) IsMultiHost() bool {
	return s.Hosts > 1
}

// ParseAccelerator parses a GKE accelerator label (with an optional ":topology"
// suffix for single-host or multi-host TPU slices such as
// "tpu-v5-lite-podslice:2x2" or "tpu-v6e-slice:4x4") into an AcceleratorSpec.
// It returns (zero, false) for empty, "none", or unsupported TPU topology inputs.
func ParseAccelerator(raw string) (AcceleratorSpec, bool) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" || strings.EqualFold(trimmed, "none") {
		return AcceleratorSpec{}, false
	}
	label, topo, hasTopo := strings.Cut(trimmed, ":")
	label = strings.ToLower(strings.TrimSpace(label))
	topo = strings.ToLower(strings.TrimSpace(topo))
	if label == "" {
		return AcceleratorSpec{}, false
	}
	if isTPULabel(label) {
		if !hasTopo {
			topo = "1x1"
		}
		topoSpec, knownTopo := tpuTopologies[topo]
		if !knownTopo {
			return AcceleratorSpec{}, false
		}
		if topoSpec.hosts > 1 && singleHostOnlyTPULabels[label] {
			return AcceleratorSpec{}, false
		}
		totalChips := topoSpec.chipsPerHost * topoSpec.hosts
		var totalGB float64
		if perChipGB, ok := tpuChipMemoryGB[label]; ok {
			totalGB = perChipGB * float64(totalChips)
		}
		return AcceleratorSpec{
			Label:    label,
			Device:   "tpu",
			Topology: topo,
			Count:    topoSpec.chipsPerHost,
			Hosts:    topoSpec.hosts,
			MemoryGB: totalGB,
		}, true
	}
	if isMPSLabel(label) {
		if hasTopo {
			return AcceleratorSpec{}, false
		}
		var memGB float64
		if m, ok := lookupCatalog(label); ok && m.GPU != nil {
			memGB = float64(m.GPU.MemoryBytes) / float64(int64(1)<<30)
		}
		return AcceleratorSpec{
			Label:    label,
			Device:   "mps",
			Count:    1,
			Hosts:    1,
			MemoryGB: memGB,
		}, true
	}
	return AcceleratorSpec{
		Label:    label,
		Device:   "cuda",
		Count:    1,
		Hosts:    1,
		MemoryGB: acceleratorMemoryGB[label],
	}, true
}

func isMPSLabel(label string) bool {
	if m, ok := lookupCatalog(label); ok && m.AcceleratorDevice() == "mps" {
		return true
	}
	return label == "mps" || matchMPSMachine(label) != "" || strings.HasPrefix(label, "apple-")
}

// IsTPUAccelerator reports whether a GKE accelerator label targets Cloud TPUs.
func IsTPUAccelerator(label string) bool {
	spec, ok := ParseAccelerator(label)
	return ok && spec.Device == "tpu"
}

func isTPULabel(label string) bool {
	lower := strings.ToLower(strings.TrimSpace(label))
	if _, ok := tpuChipMemoryGB[lower]; ok {
		return true
	}
	return strings.HasPrefix(lower, "tpu-")
}

// AcceleratorMemoryGB is the total on-board memory of a GKE accelerator across
// all devices in the slice, by its node label (or TPU label with optional
// topology such as "tpu-v5-lite-podslice:2x2" or "tpu-v6e-slice:4x4"). The
// router lets VXPU_ACCELERATOR_MEMORY_GIB stand in for an unlisted (or
// MIG-partitioned) one.
func AcceleratorMemoryGB(label string) (float64, bool) {
	spec, ok := ParseAccelerator(label)
	if !ok || spec.MemoryGB <= 0 {
		return 0, false
	}
	return spec.MemoryGB, true
}

var tpuChipMemoryGB = map[string]float64{
	"tpu-v5-lite-podslice": 16,
	"tpu-v5-lite-device":   16,
	"tpu-v6e-slice":        32,
}

type tpuTopologySpec struct {
	// chipsPerHost is the number of TPU chips attached to each host VM.
	chipsPerHost int
	// hosts is the number of coordinated host VMs in the TPU slice.
	hosts int
}

var singleHostOnlyTPULabels = map[string]bool{
	"tpu-v5-lite-device": true,
}

var tpuTopologies = map[string]tpuTopologySpec{
	"1x1":   {chipsPerHost: 1, hosts: 1},
	"2x2":   {chipsPerHost: 4, hosts: 1},
	"2x4":   {chipsPerHost: 8, hosts: 1},
	"4x2":   {chipsPerHost: 8, hosts: 1},
	"4x4":   {chipsPerHost: 4, hosts: 4},
	"4x8":   {chipsPerHost: 4, hosts: 8},
	"8x4":   {chipsPerHost: 4, hosts: 8},
	"8x8":   {chipsPerHost: 4, hosts: 16},
	"8x16":  {chipsPerHost: 4, hosts: 32},
	"16x8":  {chipsPerHost: 4, hosts: 32},
	"16x16": {chipsPerHost: 4, hosts: 64},
}

var acceleratorMemoryGB = map[string]float64{
	"nvidia-tesla-k80":      12,
	"nvidia-tesla-p4":       8,
	"nvidia-tesla-p100":     16,
	"nvidia-tesla-v100":     16,
	"nvidia-tesla-t4":       16,
	"nvidia-l4":             24,
	"nvidia-tesla-a100":     40,
	"nvidia-a100-80gb":      80,
	"nvidia-h100-80gb":      80,
	"nvidia-h100-mega-80gb": 80,
	"nvidia-h200-141gb":     141,
	"nvidia-b200":           180,
	"nvidia-rtx-pro-6000":   96,
}
