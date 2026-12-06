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

package options

import (
	"flag"
	"io"
	"slices"
	"testing"
)

type wrapperTestOptions struct {
	Name  string
	Port  int
	Hosts []string
}

func (opts *wrapperTestOptions) InitDefaults() {
	opts.Name = "default-name"
	opts.Port = 50051
}

func mapEnvLookup(values map[string]string) func(string) (string, bool) {
	return func(key string) (string, bool) {
		value, ok := values[key]
		return value, ok
	}
}

func TestDefaultEnvPrefixDelegation(t *testing.T) {
	t.Run("Resolve applies VXPU_ prefix by default", func(t *testing.T) {
		var got wrapperTestOptions
		err := Resolve(&got, WithLookupEnv(mapEnvLookup(map[string]string{
			DefaultEnvPrefix + "NAME": "from-default-prefix",
		})))
		if err != nil {
			t.Fatalf("Resolve failed: %v", err)
		}
		if got.Name != "from-default-prefix" || got.Port != 50051 {
			t.Errorf("got = %+v, want Name=from-default-prefix Port=50051", got)
		}
	})

	t.Run("Resolve honors WithEnvPrefix override", func(t *testing.T) {
		var got wrapperTestOptions
		err := Resolve(
			&got,
			WithEnvPrefix("CUSTOM_"),
			WithLookupEnv(mapEnvLookup(map[string]string{
				DefaultEnvPrefix + "NAME": "ignored-default-prefix",
				"CUSTOM_NAME":             "from-custom-prefix",
			})),
		)
		if err != nil {
			t.Fatalf("Resolve failed: %v", err)
		}
		if got.Name != "from-custom-prefix" {
			t.Errorf("Name = %q, want %q", got.Name, "from-custom-prefix")
		}
	})

	t.Run("Resolve honors WithoutEnv", func(t *testing.T) {
		var got wrapperTestOptions
		err := Resolve(
			&got,
			WithoutEnv(),
			WithLookupEnv(mapEnvLookup(map[string]string{
				DefaultEnvPrefix + "NAME": "ignored-env",
			})),
		)
		if err != nil {
			t.Fatalf("Resolve failed: %v", err)
		}
		if got.Name != "default-name" {
			t.Errorf("Name = %q, want %q", got.Name, "default-name")
		}
	})

	t.Run("Parse enforces flag > env > map > defaults precedence", func(t *testing.T) {
		flagSet := flag.NewFlagSet("test", flag.ContinueOnError)
		flagSet.SetOutput(io.Discard)

		var got wrapperTestOptions
		err := Parse(
			flagSet,
			[]string{"--port=50051", "--hosts=a:1, b:2"},
			&got,
			WithMap(map[string]string{
				"name": "from-map",
				"port": "60000",
			}),
			WithLookupEnv(mapEnvLookup(map[string]string{
				DefaultEnvPrefix + "NAME": "from-env",
				DefaultEnvPrefix + "PORT": "70000",
			})),
		)
		if err != nil {
			t.Fatalf("Parse failed: %v", err)
		}
		if got.Name != "from-env" {
			t.Errorf("Name = %q, want %q", got.Name, "from-env")
		}
		if got.Port != 50051 {
			t.Errorf("Port = %d, want 50051 (explicit CLI default must override env)", got.Port)
		}
		if !slices.Equal(got.Hosts, []string{"a:1", "b:2"}) {
			t.Errorf("Hosts = %v, want [a:1 b:2]", got.Hosts)
		}
	})

	t.Run("UnknownMapKeys reports unrecognized keys", func(t *testing.T) {
		var target wrapperTestOptions
		unknown, err := UnknownMapKeys(&target, map[string]string{
			"name":  "ok",
			"bogus": "1",
		})
		if err != nil {
			t.Fatalf("UnknownMapKeys failed: %v", err)
		}
		if !slices.Equal(unknown, []string{"bogus"}) {
			t.Errorf("unknown = %v, want [bogus]", unknown)
		}
	})
}
