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
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"text/tabwriter"

	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

type machineDetailJSON struct {
	*machines.Machine
	// EffectiveUSDPerHour is the computed effective hourly USD price using the active pricing options.
	EffectiveUSDPerHour float64 `json:"effective_usd_per_hour,omitempty"`
	// PriceBasis describes the amortization and power assumptions when EffectiveUSDPerHour is derived for owned hardware.
	PriceBasis string `json:"price_basis,omitempty"`
}

// cmdMachines shows the machine database (#394): every machine, or one
// in full as JSON, or a card's measured read rate in GB/s with --card.
func cmdMachines(args []string) error {
	return writeMachines(os.Stdout, args, os.Getenv)
}

const machinesUsage = "usage: vxpu toolbox machines [--lifetime-years Y] [--electricity-usd-per-kwh USD] [--card CARD | NAME]"

func writeMachines(out io.Writer, args []string, getenv func(string) string) error {
	flags := flag.NewFlagSet("machines", flag.ContinueOnError)
	flags.Usage = func() {
		if _, err := fmt.Fprintln(flags.Output(), machinesUsage); err != nil {
			return
		}
		flags.PrintDefaults()
	}
	card := flags.String("card", "", "print a GPU card's measured or nominal read rate in GB/s")
	lifetimeYears := flags.Float64("lifetime-years", 0,
		"default amortization lifetime in years for owned or leased hardware (default: VXPU_HARDWARE_LIFETIME_YEARS, else 3)")
	electricityUSDPerKWh := flags.Float64("electricity-usd-per-kwh", 0,
		"default electricity price in USD per kWh for owned or leased hardware (default: VXPU_ELECTRICITY_USD_PER_KWH, else 0.20)")
	if len(args) > 0 && args[0] == "help" {
		flags.Usage()
		return nil
	}
	if err := flags.Parse(args); err != nil {
		return err
	}

	var cardSet, lifetimeSet, electricitySet bool
	flags.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "card":
			cardSet = true
		case "lifetime-years":
			lifetimeSet = true
		case "electricity-usd-per-kwh":
			electricitySet = true
		}
	})

	rest := flags.Args()
	if cardSet {
		if len(rest) != 0 || *card == "" {
			return fmt.Errorf("%s", machinesUsage)
		}
		rate, err := machines.LookupCardReadRate(*card)
		if err != nil {
			return err
		}
		basis := "nominal"
		if rate.Measured {
			basis = "measured"
		}
		if rate.RateGBs == float64(int64(rate.RateGBs)) {
			_, err = fmt.Fprintf(out, "%.0f %s\n", rate.RateGBs, basis)
			return err
		}
		_, err = fmt.Fprintf(out, "%.1f %s\n", rate.RateGBs, basis)
		return err
	}
	if len(rest) > 1 {
		return fmt.Errorf("%s", machinesUsage)
	}

	pricingOpts, err := machines.ResolvePricingOptions(getenv, lifetimeSet, *lifetimeYears, electricitySet, *electricityUSDPerKWh)
	if err != nil {
		return err
	}

	if len(rest) == 1 {
		m, err := machines.Lookup(rest[0])
		if err != nil {
			return err
		}
		enc := json.NewEncoder(out)
		enc.SetIndent("", "  ")
		return enc.Encode(machineDetailJSON{
			Machine:             m,
			EffectiveUSDPerHour: m.EffectiveUSDPerHour(pricingOpts),
			PriceBasis:          m.PriceBasis(pricingOpts),
		})
	}

	w := tabwriter.NewWriter(out, 0, 4, 2, ' ', 0)
	if _, err := fmt.Fprintln(w, "NAME\tGPUS\tCPU THREADS\tRAM GB\tEFFECTIVE $/H\tSPOT $/H"); err != nil {
		return err
	}
	for _, name := range machines.Names() {
		m, err := machines.Lookup(name)
		if err != nil {
			return err
		}
		gpus, eff, spot := "-", "-", "-"
		if m.GPU != nil {
			if bw := m.GPUMemoryBandwidthGBs(); bw > 0 {
				gpus = fmt.Sprintf("%dx %s (%.0f GB, %.0f GB/s)", m.GPUCount, m.GPU.Name, float64(m.GPU.MemoryBytes)/1e9, bw)
			} else {
				gpus = fmt.Sprintf("%dx %s (%.0f GB)", m.GPUCount, m.GPU.Name, float64(m.GPU.MemoryBytes)/1e9)
			}
		}
		if v := m.EffectiveUSDPerHour(pricingOpts); v > 0 {
			eff = fmt.Sprintf("%.2f", v)
		}
		if m.Price != nil && m.Price.SpotUSDPerHour > 0 {
			spot = fmt.Sprintf("%.2f", m.Price.SpotUSDPerHour)
		}
		if _, err := fmt.Fprintf(w, "%s\t%s\t%d\t%.0f\t%s\t%s\n", name, gpus, m.CPU.Threads, float64(m.RAMBytes)/1e9, eff, spot); err != nil {
			return err
		}
	}
	return w.Flush()
}
