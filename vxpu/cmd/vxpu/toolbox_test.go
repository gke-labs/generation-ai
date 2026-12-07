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
	"errors"
	"strings"
	"testing"
)

func listedCommands(helpText string) map[string]bool {
	cmds := map[string]bool{}
	for _, line := range strings.Split(helpText, "\n") {
		if !strings.HasPrefix(line, "  ") || strings.HasPrefix(line, "  vxpu ") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) > 0 {
			cmds[fields[0]] = true
		}
	}
	return cmds
}

func assertExitCode(t *testing.T, err error, wantCode int) {
	t.Helper()
	var exitErr *exitError
	if !errors.As(err, &exitErr) {
		t.Fatalf("err = %v, want exitError(%d)", err, wantCode)
	}
	if exitErr.code != wantCode {
		t.Fatalf("exit code = %d, want %d", exitErr.code, wantCode)
	}
}

func TestTopLevelHelp(t *testing.T) {
	wantCore := []string{"import", "models", "jobs", "job", "ask", "explain", "stats", "up", "down", "toolbox"}
	wantHidden := []string{"plan", "disk", "race", "trace", "bench", "machines", "mirror", "register"}

	cases := []struct {
		name     string
		args     []string
		wantCode int
	}{
		{name: "no_args", args: nil, wantCode: 2},
		{name: "--help", args: []string{"--help"}},
		{name: "-h", args: []string{"-h"}},
		{name: "help", args: []string{"help"}},
		{name: "help_help", args: []string{"help", "help"}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			err := run(t.Context(), tc.args, &stdout, &stderr)
			var helpText string
			if tc.wantCode != 0 {
				assertExitCode(t, err, tc.wantCode)
				if stdout.Len() != 0 {
					t.Errorf("unexpected stdout: %q", stdout.String())
				}
				helpText = stderr.String()
			} else {
				if err != nil {
					t.Fatalf("run(%v) = %v, want nil", tc.args, err)
				}
				if stderr.Len() != 0 {
					t.Errorf("unexpected stderr: %q", stderr.String())
				}
				helpText = stdout.String()
			}

			cmds := listedCommands(helpText)
			for _, c := range wantCore {
				if !cmds[c] {
					t.Errorf("top-level help missing core command %q:\n%s", c, helpText)
				}
			}
			for _, c := range wantHidden {
				if cmds[c] {
					t.Errorf("top-level help unexpectedly listed hidden command %q:\n%s", c, helpText)
				}
			}
		})
	}
}

func TestToolboxHelp(t *testing.T) {
	wantToolbox := []string{"plan", "disk", "race", "trace", "bench", "machines", "mirror"}

	cases := []struct {
		name     string
		args     []string
		wantCode int
	}{
		{name: "no_args", args: []string{"toolbox"}, wantCode: 2},
		{name: "toolbox_--help", args: []string{"toolbox", "--help"}},
		{name: "toolbox_-h", args: []string{"toolbox", "-h"}},
		{name: "toolbox_help", args: []string{"toolbox", "help"}},
		{name: "toolbox_help_help", args: []string{"toolbox", "help", "help"}},
		{name: "help_toolbox", args: []string{"help", "toolbox"}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			err := run(t.Context(), tc.args, &stdout, &stderr)
			var helpText string
			if tc.wantCode != 0 {
				assertExitCode(t, err, tc.wantCode)
				if stdout.Len() != 0 {
					t.Errorf("unexpected stdout: %q", stdout.String())
				}
				helpText = stderr.String()
			} else {
				if err != nil {
					t.Fatalf("run(%v) = %v, want nil", tc.args, err)
				}
				if stderr.Len() != 0 {
					t.Errorf("unexpected stderr: %q", stderr.String())
				}
				helpText = stdout.String()
			}

			cmds := listedCommands(helpText)
			for _, c := range wantToolbox {
				if !cmds[c] {
					t.Errorf("toolbox help missing command %q:\n%s", c, helpText)
				}
			}
		})
	}
}

func TestUnknownCommands(t *testing.T) {
	var stdout, stderr bytes.Buffer
	err := run(t.Context(), []string{"no-such-cmd"}, &stdout, &stderr)
	assertExitCode(t, err, 2)
	if !strings.Contains(stderr.String(), `unknown command "no-such-cmd"`) {
		t.Errorf("stderr = %q, want unknown command message", stderr.String())
	}

	stdout.Reset()
	stderr.Reset()
	err = run(t.Context(), []string{"toolbox", "ask"}, &stdout, &stderr)
	assertExitCode(t, err, 2)
	if !strings.Contains(stderr.String(), `unknown toolbox command "ask"`) {
		t.Errorf("stderr = %q, want unknown toolbox command message", stderr.String())
	}
}

func TestToolboxAndLegacyDispatchMatch(t *testing.T) {
	cases := []struct {
		name    string
		subArgs []string
		wantErr string
	}{
		{name: "plan_help", subArgs: []string{"plan", "--help"}},
		{name: "plan_unknown", subArgs: []string{"plan", "no-such-sub"}, wantErr: `unknown plan command "no-such-sub"`},
		{name: "disk_help", subArgs: []string{"disk", "--help"}},
		{name: "disk_unknown", subArgs: []string{"disk", "no-such-sub"}, wantErr: `unknown disk command "no-such-sub"`},
		{name: "race_help", subArgs: []string{"race", "--help"}},
		{name: "race_missing_flags", subArgs: []string{"race"}, wantErr: "vxpu race requires --machine-type and --zones"},
		{name: "trace_help", subArgs: []string{"trace", "--help"}},
		{name: "trace_unknown", subArgs: []string{"trace", "no-such-sub"}, wantErr: `unknown subcommand "no-such-sub"`},
		{name: "bench_help", subArgs: []string{"bench", "--help"}},
		{name: "bench_missing_model", subArgs: []string{"bench"}, wantErr: "vxpu bench requires --model"},
		{name: "machines_help", subArgs: []string{"machines", "--help"}},
		{name: "machines_help_word", subArgs: []string{"machines", "help"}},
		{name: "machines_unknown", subArgs: []string{"machines", "no-such-machine"}, wantErr: "no-such-machine"},
		{name: "mirror_help", subArgs: []string{"mirror", "--help"}},
		{name: "mirror_conflict", subArgs: []string{"mirror", "--router", "127.0.0.1:50051", "--namespace", "custom", "org/M"}, wantErr: "cannot be combined"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var tbOut, tbErr, legacyOut, legacyErr bytes.Buffer
			errTB := run(t.Context(), append([]string{"toolbox"}, tc.subArgs...), &tbOut, &tbErr)
			errLegacy := run(t.Context(), tc.subArgs, &legacyOut, &legacyErr)

			if tc.wantErr == "" {
				if errTB != nil || errLegacy != nil {
					t.Fatalf("toolbox err=%v, legacy err=%v; want both nil", errTB, errLegacy)
				}
				return
			}
			if errTB == nil || errLegacy == nil {
				t.Fatalf("toolbox err=%v, legacy err=%v; want error containing %q", errTB, errLegacy, tc.wantErr)
			}
			if errTB.Error() != errLegacy.Error() {
				t.Errorf("toolbox err = %q, legacy err = %q; want identical errors", errTB.Error(), errLegacy.Error())
			}
			if !strings.Contains(errTB.Error(), tc.wantErr) {
				t.Errorf("err = %q, want substring %q", errTB.Error(), tc.wantErr)
			}
		})
	}
}

func TestSubcommandHelpDispatch(t *testing.T) {
	cases := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{name: "toolbox_help_plan_emit", args: []string{"toolbox", "help", "plan", "emit"}},
		{name: "help_toolbox_plan_emit", args: []string{"help", "toolbox", "plan", "emit"}},
		{name: "help_plan_emit", args: []string{"help", "plan", "emit"}},
		{name: "toolbox_help_plan_unknown", args: []string{"toolbox", "help", "plan", "no-such-sub"}, wantErr: `unknown plan command "no-such-sub"`},
		{name: "toolbox_help_disk_build", args: []string{"toolbox", "help", "disk", "build"}},
		{name: "toolbox_help_disk_unknown", args: []string{"toolbox", "help", "disk", "no-such-sub"}, wantErr: `unknown disk command "no-such-sub"`},
		{name: "toolbox_help_machines", args: []string{"toolbox", "help", "machines"}},
		{name: "help_toolbox_machines", args: []string{"help", "toolbox", "machines"}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			err := run(t.Context(), tc.args, &stdout, &stderr)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("run(%v) = %v, want nil", tc.args, err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("run(%v) = %v, want error containing %q", tc.args, err, tc.wantErr)
			}
		})
	}
}
