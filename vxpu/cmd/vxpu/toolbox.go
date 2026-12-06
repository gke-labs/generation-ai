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
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
)

const topLevelUsage = `vxpu runs vXPU models on Kubernetes accelerators.

Usage:
  vxpu <command> [flags] [args]

Models & Serving:
  import    Import model weights into modelstore and compile an artifact
  models    List imported, compiled, and serving models
  jobs      List active and recent router jobs
  job       Show or watch a router job by ID
  ask       Send a prompt to a served model or local artifact
  explain   Show a model's execution plan or plan an artifact offline
  stats     Show serving statistics and export request records for a model

Cluster:
  up        Start or update the vxpu-router pod
  down      Remove the vxpu-router pod and its cluster resources

Advanced:
  toolbox   Run advanced, experimental, and developer plumbing commands

Run "vxpu <command> --help" for command flags, or "vxpu toolbox --help" for advanced commands.
`

const toolboxUsage = `vxpu toolbox runs advanced, experimental, and developer plumbing commands.

Usage:
  vxpu toolbox <command> [flags] [args]

Commands:
  plan      Emit, inspect, visualize, package, and verify execution plans
  disk      Build, attach, and detach GCE weights disks
  race      Race across GCE zones to acquire GPU capacity
  trace     Summarize native decode step traces
  bench     Run the concurrency benchmark against an OpenAI-compatible endpoint
  machines  Inspect the built-in machine catalog and card bandwidths
  mirror    Import weights into modelstore (deprecated; use "vxpu import --weights-only")

Run "vxpu toolbox <command> --help" for command details.
`

// exitError carries a non-zero exit code for usage and argument errors that
// already wrote their message to stderr.
type exitError struct {
	// code is the process exit status returned by main.
	code int
}

func (e *exitError) Error() string {
	return fmt.Sprintf("exit status %d", e.code)
}

func isHelpArg(arg string) bool {
	return arg == "-h" || arg == "--help" || arg == "help"
}

func appendHelpArg(args []string) []string {
	helpArgs := make([]string, len(args)+1)
	copy(helpArgs, args)
	helpArgs[len(args)] = "--help"
	return helpArgs
}

func writeUsage(w io.Writer, text string) error {
	_, err := io.WriteString(w, text)
	return err
}

// run parses the top-level command and dispatches it.
func run(ctx context.Context, args []string, stdout, stderr io.Writer) error {
	if len(args) == 0 {
		if err := writeUsage(stderr, topLevelUsage); err != nil {
			return err
		}
		return &exitError{code: 2}
	}

	if isHelpArg(args[0]) {
		if args[0] == "help" && len(args) > 1 && !isHelpArg(args[1]) {
			if args[1] == "toolbox" {
				return runToolbox(ctx, append([]string{"help"}, args[2:]...), stdout, stderr)
			}
			return run(ctx, appendHelpArg(args[1:]), stdout, stderr)
		}
		return writeUsage(stdout, topLevelUsage)
	}

	var err error
	switch args[0] {
	case "import":
		err = cmdImport(ctx, args[1:])
	case "models":
		err = cmdModels(ctx, args[1:])
	case "jobs":
		err = cmdJobs(ctx, args[1:])
	case "job":
		err = cmdJob(ctx, args[1:])
	case "ask":
		err = cmdAsk(ctx, args[1:])
	case "explain":
		err = cmdExplain(ctx, args[1:])
	case "stats":
		err = cmdStats(ctx, args[1:])
	case "up":
		err = cmdUp(ctx, args[1:])
	case "down":
		err = cmdDown(ctx, args[1:])
	case "toolbox":
		return runToolbox(ctx, args[1:], stdout, stderr)
	case "register":
		// Keep "vxpu register" as a hidden deprecated alias for "vxpu import".
		err = cmdRegister(ctx, args[1:])
	default:
		// Keep legacy top-level invocations of toolbox commands working so
		// existing CI scripts and workflows do not break.
		matched, dispatchErr := dispatchToolboxCommand(ctx, args[0], args[1:])
		if !matched {
			if _, writeErr := fmt.Fprintf(stderr, "unknown command %q\nRun \"vxpu --help\" for usage.\n", args[0]); writeErr != nil {
				return writeErr
			}
			return &exitError{code: 2}
		}
		err = dispatchErr
	}
	if errors.Is(err, flag.ErrHelp) {
		return nil
	}
	return err
}

// runToolbox prints toolbox help or dispatches a toolbox subcommand.
func runToolbox(ctx context.Context, args []string, stdout, stderr io.Writer) error {
	if len(args) == 0 {
		if err := writeUsage(stderr, toolboxUsage); err != nil {
			return err
		}
		return &exitError{code: 2}
	}

	if isHelpArg(args[0]) {
		if args[0] == "help" && len(args) > 1 && !isHelpArg(args[1]) {
			return runToolbox(ctx, appendHelpArg(args[1:]), stdout, stderr)
		}
		return writeUsage(stdout, toolboxUsage)
	}

	matched, err := dispatchToolboxCommand(ctx, args[0], args[1:])
	if !matched {
		if _, writeErr := fmt.Fprintf(stderr, "unknown toolbox command %q\nRun \"vxpu toolbox --help\" for usage.\n", args[0]); writeErr != nil {
			return writeErr
		}
		return &exitError{code: 2}
	}
	if errors.Is(err, flag.ErrHelp) {
		return nil
	}
	return err
}

// dispatchToolboxCommand executes an advanced or developer plumbing command.
// Both "vxpu toolbox <cmd>" and legacy top-level "vxpu <cmd>" route here so
// their behavior stays identical.
func dispatchToolboxCommand(ctx context.Context, name string, args []string) (bool, error) {
	switch name {
	case "plan":
		return true, cmdPlan(ctx, args)
	case "disk":
		return true, cmdDisk(ctx, args)
	case "race":
		return true, cmdRace(ctx, args)
	case "trace":
		return true, cmdTrace(ctx, args)
	case "bench":
		return true, cmdBench(ctx, args)
	case "machines":
		return true, cmdMachines(args)
	case "mirror":
		return true, cmdMirror(ctx, args)
	default:
		return false, nil
	}
}
