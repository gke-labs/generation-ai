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
	"os"
	"strings"
	"text/tabwriter"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const defaultJobPoll = 2 * time.Second

func cmdJobs(ctx context.Context, args []string) error {
	return runJobsCommand(ctx, args, os.Stdout, os.Stderr)
}

func runJobsCommand(ctx context.Context, args []string, out, errOut io.Writer) error {
	flags := flag.NewFlagSet("jobs", flag.ContinueOnError)
	flags.SetOutput(errOut)
	pod := flags.String("pod", defaultRouterName, "router pod name")
	routerAddr := flags.String("router", "", routerFlagUsage)
	kind := flags.String("kind", "", "optional job kind filter (for example import)")
	asJSON := flags.Bool("json", false, "output jobs as JSON")
	timeout := flags.Duration("timeout", time.Minute, "how long to wait for the router")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return errors.New("usage: vxpu jobs [flags]")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	client, done, err := connectRouter(ctx, *routerAddr, *pod, envRouterSettings())
	if err != nil {
		return err
	}
	defer done()
	resp, err := client.ListJobs(ctx, &pb.ListJobsRequest{Kind: *kind}, grpc.WaitForReady(true))
	if err != nil {
		return fmt.Errorf("ListJobs: %w", err)
	}
	return writeJobsOutput(out, resp, *asJSON)
}

func cmdJob(ctx context.Context, args []string) error {
	return runJobCommand(ctx, args, defaultJobPoll, os.Stdout, os.Stderr)
}

func runJobCommand(ctx context.Context, args []string, poll time.Duration, out, errOut io.Writer) error {
	flags := flag.NewFlagSet("job", flag.ContinueOnError)
	flags.SetOutput(errOut)
	pod := flags.String("pod", defaultRouterName, "router pod name")
	routerAddr := flags.String("router", "", routerFlagUsage)
	var watch bool
	flags.BoolVar(&watch, "watch", false, "poll the job until it completes")
	flags.BoolVar(&watch, "w", false, "shorthand for --watch")
	asJSON := flags.Bool("json", false, "output job as JSON")
	timeout := flags.Duration("timeout", 0, "how long to wait (defaults to 1m, or 2h with --watch)")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 1 {
		return errors.New("usage: vxpu job [flags] JOB_ID")
	}
	waitTimeout := *timeout
	if waitTimeout <= 0 {
		if watch {
			waitTimeout = 2 * time.Hour
		} else {
			waitTimeout = time.Minute
		}
	}
	ctx, cancel := context.WithTimeout(ctx, waitTimeout)
	defer cancel()
	client, done, err := connectRouter(ctx, *routerAddr, *pod, envRouterSettings())
	if err != nil {
		return err
	}
	defer done()
	id := flags.Arg(0)
	if !watch {
		job, err := client.GetJob(ctx, &pb.GetJobRequest{Id: id}, grpc.WaitForReady(true))
		if err != nil {
			return fmt.Errorf("GetJob: %w", err)
		}
		return writeJobOutput(out, job, *asJSON)
	}
	job, err := watchJobByID(ctx, client, id, poll, *asJSON, out)
	if err != nil {
		return err
	}
	if !*asJSON {
		return writeJobOutput(out, job, false)
	}
	return nil
}

func isTerminalJobPhase(phase pb.JobPhase) bool {
	return phase == pb.JobPhase_JOB_PHASE_SUCCEEDED || phase == pb.JobPhase_JOB_PHASE_FAILED
}

func formatJobPhase(phase pb.JobPhase) string {
	switch phase {
	case pb.JobPhase_JOB_PHASE_PENDING:
		return "pending"
	case pb.JobPhase_JOB_PHASE_RUNNING:
		return "running"
	case pb.JobPhase_JOB_PHASE_SUCCEEDED:
		return "succeeded"
	case pb.JobPhase_JOB_PHASE_FAILED:
		return "failed"
	default:
		return "unknown"
	}
}

// formatTransferProgress formats file and byte transfer counts independent of stage.
func formatTransferProgress(p *pb.JobProgress) string {
	if p == nil {
		return ""
	}
	switch {
	case p.GetFilesTotal() > 0 && p.GetBytesCompleted() > 0:
		return fmt.Sprintf("%d/%d files (%s)", p.GetFilesCompleted(), p.GetFilesTotal(), formatWeightSize(p.GetBytesCompleted()))
	case p.GetFilesTotal() > 0:
		return fmt.Sprintf("%d/%d files", p.GetFilesCompleted(), p.GetFilesTotal())
	case p.GetBytesCompleted() > 0:
		return formatWeightSize(p.GetBytesCompleted())
	default:
		return ""
	}
}

func formatJobProgress(p *pb.JobProgress) string {
	if p == nil {
		return "-"
	}
	if p.GetStage() == "importing" {
		if transfer := formatTransferProgress(p); transfer != "" {
			return transfer
		}
	}
	if p.GetDetail() != "" {
		return p.GetDetail()
	}
	return "-"
}

func jobStatusSignature(job *pb.Job) string {
	p := job.GetProgress()
	return fmt.Sprintf("%d|%s|%s|%d|%d|%d|%s",
		job.GetPhase(), p.GetStage(), p.GetDetail(),
		p.GetFilesCompleted(), p.GetFilesTotal(), p.GetBytesCompleted(), job.GetMessage(),
	)
}

func formatJobUpdateLine(job *pb.Job) string {
	p := job.GetProgress()
	stage := p.GetStage()
	detail := p.GetDetail()
	msg := singleLine(job.GetMessage())
	if stage == "importing" {
		if transfer := formatTransferProgress(p); transfer != "" {
			if job.GetPhase() == pb.JobPhase_JOB_PHASE_FAILED && msg != "" {
				return fmt.Sprintf("  [%s] %s: %s", stage, transfer, msg)
			}
			return fmt.Sprintf("  [%s] %s", stage, transfer)
		}
	}
	label := stage
	if label == "" {
		label = formatJobPhase(job.GetPhase())
	}
	switch {
	case detail != "" && msg != "":
		return fmt.Sprintf("  [%s] %s: %s", label, detail, msg)
	case detail != "":
		return fmt.Sprintf("  [%s] %s", label, detail)
	case msg != "":
		return fmt.Sprintf("  [%s] %s", label, msg)
	default:
		return fmt.Sprintf("  [%s]", label)
	}
}

func pollJobUntilDone(ctx context.Context, client pb.EngineClient, initial *pb.Job, poll time.Duration, asJSON bool, out io.Writer) (*pb.Job, error) {
	if poll <= 0 {
		poll = defaultJobPoll
	}
	job := initial
	lastSig := ""
	compactJSON := protojson.MarshalOptions{UseProtoNames: true}

	emit := func(j *pb.Job) error {
		sig := jobStatusSignature(j)
		if sig == lastSig {
			return nil
		}
		lastSig = sig
		if asJSON {
			data, err := compactJSON.Marshal(j)
			if err != nil {
				return fmt.Errorf("marshaling job JSON: %w", err)
			}
			_, err = fmt.Fprintln(out, string(data))
			return err
		}
		_, err := fmt.Fprintln(out, formatJobUpdateLine(j))
		return err
	}

	for {
		if isTerminalJobPhase(job.GetPhase()) {
			if asJSON {
				if err := emit(job); err != nil {
					return nil, err
				}
			}
			if job.GetPhase() != pb.JobPhase_JOB_PHASE_SUCCEEDED {
				return job, fmt.Errorf("job %s %s: %s", job.GetId(), formatJobPhase(job.GetPhase()), job.GetMessage())
			}
			return job, nil
		}
		if err := emit(job); err != nil {
			return nil, err
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(poll):
		}
		next, err := client.GetJob(ctx, &pb.GetJobRequest{Id: job.GetId()}, grpc.WaitForReady(true))
		if err != nil {
			return nil, fmt.Errorf("GetJob(%s): %w", job.GetId(), err)
		}
		job = next
	}
}

func watchJobByID(ctx context.Context, client pb.EngineClient, id string, poll time.Duration, asJSON bool, out io.Writer) (*pb.Job, error) {
	initial, err := client.GetJob(ctx, &pb.GetJobRequest{Id: id}, grpc.WaitForReady(true))
	if err != nil {
		return nil, fmt.Errorf("GetJob: %w", err)
	}
	if !asJSON && !isTerminalJobPhase(initial.GetPhase()) {
		if _, err := fmt.Fprintf(out, "watching job %s (%s %s)...\n", initial.GetId(), initial.GetKind(), initial.GetTarget()); err != nil {
			return nil, err
		}
	}
	return pollJobUntilDone(ctx, client, initial, poll, asJSON, out)
}

func writeJobsOutput(out io.Writer, resp *pb.ListJobsResponse, asJSON bool) error {
	if asJSON {
		return writeProtoJSON(out, resp)
	}
	if len(resp.GetJobs()) == 0 {
		_, err := fmt.Fprintln(out, "No jobs found.")
		return err
	}
	w := tabwriter.NewWriter(out, 0, 4, 2, ' ', 0)
	if _, err := fmt.Fprintln(w, "ID\tKIND\tTARGET\tPHASE\tSTAGE\tPROGRESS\tMESSAGE"); err != nil {
		return err
	}
	for _, j := range resp.GetJobs() {
		stage := j.GetProgress().GetStage()
		if stage == "" {
			stage = "-"
		}
		msg := singleLine(j.GetMessage())
		if msg == "" {
			msg = "-"
		}
		if _, err := fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
			j.GetId(), j.GetKind(), j.GetTarget(), formatJobPhase(j.GetPhase()),
			stage, formatJobProgress(j.GetProgress()), msg); err != nil {
			return err
		}
	}
	return w.Flush()
}

func writeJobOutput(out io.Writer, job *pb.Job, asJSON bool) error {
	if asJSON {
		return writeProtoJSON(out, job)
	}
	w := tabwriter.NewWriter(out, 0, 4, 2, ' ', 0)
	for _, f := range jobDetailFields(job) {
		if f[1] == "" {
			continue
		}
		if _, err := fmt.Fprintf(w, "%s:\t%s\n", f[0], f[1]); err != nil {
			return err
		}
	}
	return w.Flush()
}

func jobDetailFields(job *pb.Job) [][2]string {
	stage := job.GetProgress().GetStage()
	if detail := job.GetProgress().GetDetail(); detail != "" {
		if stage != "" {
			stage = fmt.Sprintf("%s (%s)", stage, detail)
		} else {
			stage = detail
		}
	}
	fields := [][2]string{
		{"ID", job.GetId()},
		{"Kind", job.GetKind()},
		{"Target", job.GetTarget()},
		{"Phase", formatJobPhase(job.GetPhase())},
		{"Stage", stage},
		{"Progress", formatTransferProgress(job.GetProgress())},
		{"Message", job.GetMessage()},
		{"Created", job.GetCreatedAt()},
		{"Updated", job.GetUpdatedAt()},
		{"Completed", job.GetCompletedAt()},
	}
	if res := job.GetResult(); res != nil {
		if c := shortCommit(res.GetCommit()); c != "-" {
			fields = append(fields, [2]string{"Commit", c})
		}
		fields = append(fields, [2]string{"Artifact", res.GetArtifact()})
		if res.GetWeightBytes() > 0 {
			fields = append(fields, [2]string{"Weights", formatWeightSize(res.GetWeightBytes())})
		}
	}
	return fields
}

func writeProtoJSON(out io.Writer, msg proto.Message) error {
	data, err := protojson.MarshalOptions{Multiline: true, Indent: "  ", UseProtoNames: true}.Marshal(msg)
	if err != nil {
		return fmt.Errorf("marshaling JSON: %w", err)
	}
	_, err = fmt.Fprintln(out, string(data))
	return err
}

func singleLine(s string) string {
	return strings.Join(strings.Fields(s), " ")
}
