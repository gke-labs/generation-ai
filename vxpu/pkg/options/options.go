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

// Package options wraps github.com/gke-labs/gke-labs-infra/options with
// vXPU's default VXPU_ environment variable prefix.
//
// Resolve and Parse apply configuration sources from highest to lowest
// precedence:
//
//	explicit CLI flags > environment variables > map/ConfigMap > InitDefaults()
package options

import (
	"flag"

	infraoptions "github.com/gke-labs/gke-labs-infra/options"
)

// DefaultEnvPrefix is the default prefix that Resolve and Parse prepend to
// derived environment variable names.
const DefaultEnvPrefix = "VXPU_"

// Defaulter populates default field values on an option struct.
type Defaulter = infraoptions.Defaulter

// ResolveOption configures Resolve and Parse.
type ResolveOption = infraoptions.ResolveOption

// InitDefaults walks struct fields on target and invokes InitDefaults on every
// struct implementing Defaulter, initializing child structs before their parent.
func InitDefaults(target any) error {
	return infraoptions.InitDefaults(target)
}

// BindFlags registers CLI flags on flagSet for the exported option fields of target.
func BindFlags(flagSet *flag.FlagSet, target any) error {
	return infraoptions.BindFlags(flagSet, target)
}

// LoadEnv applies environment variables with the given prefix from the current
// process environment to target.
func LoadEnv(target any, prefix string) error {
	return infraoptions.LoadEnv(target, prefix)
}

// LoadEnvFrom applies environment variables with the given prefix looked up via
// lookupEnv to target.
func LoadEnvFrom(target any, prefix string, lookupEnv func(string) (string, bool)) error {
	return infraoptions.LoadEnvFrom(target, prefix, lookupEnv)
}

// LoadMap applies lowerCamelCase key-value entries to target.
func LoadMap(target any, data map[string]string) error {
	return infraoptions.LoadMap(target, data)
}

// UnknownMapKeys returns a sorted slice of keys in data that do not match any
// option field on target.
func UnknownMapKeys(target any, data map[string]string) ([]string, error) {
	return infraoptions.UnknownMapKeys(target, data)
}

// WithFlagSet supplies a parsed flag.FlagSet whose explicitly set flags take
// highest precedence during Resolve.
func WithFlagSet(flagSet *flag.FlagSet) ResolveOption {
	return infraoptions.WithFlagSet(flagSet)
}

// WithEnvPrefix overrides the environment variable prefix used by Resolve and
// Parse. Without this option, Resolve and Parse use DefaultEnvPrefix.
func WithEnvPrefix(prefix string) ResolveOption {
	return infraoptions.WithEnvPrefix(prefix)
}

// WithLookupEnv overrides the environment variable lookup function used by
// Resolve and Parse.
func WithLookupEnv(lookupEnv func(string) (string, bool)) ResolveOption {
	return infraoptions.WithLookupEnv(lookupEnv)
}

// WithoutEnv disables environment variable loading during Resolve and Parse.
func WithoutEnv() ResolveOption {
	return infraoptions.WithoutEnv()
}

// WithMap supplies a lowerCamelCase key-value map applied above InitDefaults
// and below environment variables and explicit CLI flags.
func WithMap(data map[string]string) ResolveOption {
	return infraoptions.WithMap(data)
}

func withDefaultEnvPrefix(resolveOptions []ResolveOption) []ResolveOption {
	combined := make([]ResolveOption, 0, len(resolveOptions)+1)
	combined = append(combined, infraoptions.WithEnvPrefix(DefaultEnvPrefix))
	combined = append(combined, resolveOptions...)
	return combined
}

// Resolve populates target using the precedence chain:
//
//	explicit CLI flags > environment variables > map/ConfigMap > InitDefaults()
//
// Resolve loads environment variables with DefaultEnvPrefix unless overridden
// by WithEnvPrefix or disabled by WithoutEnv.
func Resolve(target any, resolveOptions ...ResolveOption) error {
	return infraoptions.Resolve(target, withDefaultEnvPrefix(resolveOptions)...)
}

// Parse initializes defaults on target, registers flags on flagSet, parses
// arguments, and resolves target with full precedence.
//
// Parse loads environment variables with DefaultEnvPrefix unless overridden
// by WithEnvPrefix or disabled by WithoutEnv.
func Parse(flagSet *flag.FlagSet, arguments []string, target any, resolveOptions ...ResolveOption) error {
	return infraoptions.Parse(flagSet, arguments, target, withDefaultEnvPrefix(resolveOptions)...)
}
