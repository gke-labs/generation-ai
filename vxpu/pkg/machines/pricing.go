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
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/gke-labs/generation-ai/vxpu/pkg/options"
)

const (
	// HoursPerYear is the number of hours in a 365-day year used to amortize owned hardware.
	HoursPerYear = 8760.0
	// DefaultLifetimeYears is the default amortization lifetime in years for owned or leased hardware.
	DefaultLifetimeYears = 3.0
	// DefaultElectricityUSDPerKWh is the default electricity rate in USD per kilowatt-hour.
	DefaultElectricityUSDPerKWh = 0.20

	// EnvHardwareLifetimeYears is the environment variable that overrides DefaultLifetimeYears.
	EnvHardwareLifetimeYears = "VXPU_HARDWARE_LIFETIME_YEARS"
	// EnvElectricityUSDPerKWh is the environment variable that overrides DefaultElectricityUSDPerKWh.
	EnvElectricityUSDPerKWh = "VXPU_ELECTRICITY_USD_PER_KWH"
)

// PricingOptions configures the default assumptions used to compute effective
// hourly USD prices for owned or leased hardware.
type PricingOptions struct {
	// LifetimeYears is the default amortization lifetime in years when a machine does not set lifetime_years.
	LifetimeYears float64
	// ElectricityUSDPerKWh is the default electricity price in USD per kilowatt-hour when a machine does not set electricity_usd_per_kwh.
	ElectricityUSDPerKWh float64
}

// InitDefaults populates the built-in owned-hardware pricing assumptions.
func (o *PricingOptions) InitDefaults() {
	o.LifetimeYears = DefaultLifetimeYears
	o.ElectricityUSDPerKWh = DefaultElectricityUSDPerKWh
}

// Validate reports an error if either pricing assumption is not a positive finite number.
func (o PricingOptions) Validate() error {
	if err := validatePositiveFloat("lifetime years", o.LifetimeYears); err != nil {
		return err
	}
	if err := validatePositiveFloat("electricity USD/kWh", o.ElectricityUSDPerKWh); err != nil {
		return err
	}
	return nil
}

// HardwarePricingOptions holds CLI flag and VXPU_* environment configuration
// for owned or leased hardware pricing defaults. Embed it in binary option
// structs bound through vxpu/pkg/options.
type HardwarePricingOptions struct {
	// HardwareLifetimeYears is the default amortization lifetime in years for owned or leased hardware.
	HardwareLifetimeYears float64 `desc:"default amortization lifetime in years for owned or leased hardware (default: VXPU_HARDWARE_LIFETIME_YEARS, else 3)"`
	// ElectricityUSDPerKWH is the default electricity price in USD per kWh for owned or leased hardware.
	ElectricityUSDPerKWH float64 `desc:"default electricity price in USD per kWh for owned or leased hardware (default: VXPU_ELECTRICITY_USD_PER_KWH, else 0.20)"`
}

// InitDefaults populates the built-in owned-hardware pricing defaults.
func (o *HardwarePricingOptions) InitDefaults() {
	o.HardwareLifetimeYears = DefaultLifetimeYears
	o.ElectricityUSDPerKWH = DefaultElectricityUSDPerKWh
}

// PricingOptions validates and converts the resolved CLI and environment
// settings into a PricingOptions value.
func (o HardwarePricingOptions) PricingOptions() (PricingOptions, error) {
	opts := PricingOptions{
		LifetimeYears:        o.HardwareLifetimeYears,
		ElectricityUSDPerKWh: o.ElectricityUSDPerKWH,
	}
	if err := opts.Validate(); err != nil {
		return PricingOptions{}, err
	}
	return opts, nil
}

// DefaultPricingOptions returns the default owned-hardware pricing options
// (3-year amortization and $0.20/kWh electricity).
func DefaultPricingOptions() PricingOptions {
	var opts PricingOptions
	opts.InitDefaults()
	return opts
}

// PricingOptionsFromEnv reads owned-hardware pricing defaults from
// VXPU_HARDWARE_LIFETIME_YEARS and VXPU_ELECTRICITY_USD_PER_KWH, falling back
// to DefaultPricingOptions for unset variables.
func PricingOptionsFromEnv() (PricingOptions, error) {
	return ParsePricingOptions(os.Getenv)
}

// ParsePricingOptions resolves owned-hardware pricing defaults using getenv,
// falling back to DefaultPricingOptions for unset environment variables.
func ParsePricingOptions(getenv func(string) string) (PricingOptions, error) {
	return ResolvePricingOptions(getenv, false, 0, false, 0)
}

// ResolvePricingOptions combines explicit CLI overrides (when the matching Set
// flag is true), environment variables via getenv, and built-in defaults.
func ResolvePricingOptions(
	getenv func(string) string,
	lifetimeSet bool,
	lifetimeYears float64,
	electricitySet bool,
	electricityUSDPerKWh float64,
) (PricingOptions, error) {
	var raw HardwarePricingOptions
	var resolveOpts []options.ResolveOption
	if getenv == nil {
		resolveOpts = append(resolveOpts, options.WithoutEnv())
	} else {
		resolveOpts = append(resolveOpts, options.WithLookupEnv(func(key string) (string, bool) {
			if (key == EnvHardwareLifetimeYears && lifetimeSet) ||
				(key == EnvElectricityUSDPerKWh && electricitySet) {
				return "", false
			}
			val := strings.TrimSpace(getenv(key))
			if val == "" {
				return "", false
			}
			return val, true
		}))
	}
	if err := options.Resolve(&raw, resolveOpts...); err != nil {
		return PricingOptions{}, err
	}
	if lifetimeSet {
		raw.HardwareLifetimeYears = lifetimeYears
	}
	if electricitySet {
		raw.ElectricityUSDPerKWH = electricityUSDPerKWh
	}
	return raw.PricingOptions()
}

func isPositiveFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

func validatePositiveFloat(name string, v float64) error {
	if !isPositiveFinite(v) {
		return fmt.Errorf("%s must be a positive finite number, got %v", name, v)
	}
	return nil
}

func (p *Price) resolveAssumptions(opts ...PricingOptions) (float64, float64) {
	lifetimeYears := DefaultLifetimeYears
	electricity := DefaultElectricityUSDPerKWh
	for _, o := range opts {
		if isPositiveFinite(o.LifetimeYears) {
			lifetimeYears = o.LifetimeYears
		}
		if isPositiveFinite(o.ElectricityUSDPerKWh) {
			electricity = o.ElectricityUSDPerKWh
		}
	}
	if p != nil {
		if isPositiveFinite(p.LifetimeYears) {
			lifetimeYears = p.LifetimeYears
		}
		if isPositiveFinite(p.ElectricityUSDPerKWh) {
			electricity = p.ElectricityUSDPerKWh
		}
	}
	return lifetimeYears, electricity
}

// EffectiveUSDPerHour returns the effective hourly price in USD. When
// OnDemandUSDPerHour is positive, it returns OnDemandUSDPerHour unchanged.
// Otherwise, it computes amortized capital cost plus maximum power cost:
// purchase_usd / (lifetime_years * 8760) + (max_power_watts / 1000) * electricity_usd_per_kwh.
func (p *Price) EffectiveUSDPerHour(opts ...PricingOptions) float64 {
	if p == nil {
		return 0
	}
	if isPositiveFinite(p.OnDemandUSDPerHour) {
		return p.OnDemandUSDPerHour
	}
	hasPurchase := isPositiveFinite(p.PurchaseUSD)
	hasPower := isPositiveFinite(p.MaxPowerWatts)
	if !hasPurchase && !hasPower {
		return 0
	}
	lifetimeYears, electricity := p.resolveAssumptions(opts...)
	var hourly float64
	if hasPurchase {
		hourly += p.PurchaseUSD / (lifetimeYears * HoursPerYear)
	}
	if hasPower {
		hourly += (p.MaxPowerWatts / 1000.0) * electricity
	}
	if !isPositiveFinite(hourly) {
		return 0
	}
	return hourly
}

// PriceBasis returns a short human-readable summary of the assumptions used
// when computing an owned or leased hardware hourly rate, such as
// "owned (3y + 155W @ $0.20/kWh)". It returns an empty string for direct cloud
// on-demand pricing or when pricing is unavailable.
func (p *Price) PriceBasis(opts ...PricingOptions) string {
	if p == nil || isPositiveFinite(p.OnDemandUSDPerHour) {
		return ""
	}
	lifetimeYears, electricity := p.resolveAssumptions(opts...)
	var parts []string
	if isPositiveFinite(p.PurchaseUSD) {
		parts = append(parts, fmt.Sprintf("%sy", strconv.FormatFloat(lifetimeYears, 'f', -1, 64)))
	}
	if isPositiveFinite(p.MaxPowerWatts) {
		parts = append(parts, fmt.Sprintf("%sW @ %s/kWh", strconv.FormatFloat(p.MaxPowerWatts, 'f', -1, 64), formatRateUSD(electricity)))
	}
	if len(parts) == 0 {
		return ""
	}
	return fmt.Sprintf("owned (%s)", strings.Join(parts, " + "))
}

// EffectiveUSDPerHour returns the machine's effective hourly price in USD,
// or 0 when the machine has no pricing information.
func (m *Machine) EffectiveUSDPerHour(opts ...PricingOptions) float64 {
	if m == nil {
		return 0
	}
	return m.Price.EffectiveUSDPerHour(opts...)
}

// PriceBasis returns the owned-hardware pricing basis for the machine, or an
// empty string for cloud on-demand pricing or unpriced machines.
func (m *Machine) PriceBasis(opts ...PricingOptions) string {
	if m == nil {
		return ""
	}
	return m.Price.PriceBasis(opts...)
}

func formatRateUSD(v float64) string {
	if math.Abs(v*100-math.Round(v*100)) < 1e-6 {
		return fmt.Sprintf("$%.2f", v)
	}
	return "$" + strconv.FormatFloat(v, 'f', -1, 64)
}
