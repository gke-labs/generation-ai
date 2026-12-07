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
	"strings"
	"testing"
	"time"

	"google.golang.org/protobuf/encoding/protojson"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func TestImportCLI_PollsLiveProgressAndDetach(t *testing.T) {
	const jobID = "import-0123456789"
	stub := &stubEngineServer{
		startJobResp: &pb.Job{
			Id: jobID, Kind: "import", Target: "org/model@main", Phase: pb.JobPhase_JOB_PHASE_RUNNING,
			Progress: &pb.JobProgress{Stage: "importing", FilesCompleted: 1, FilesTotal: 4, BytesCompleted: 500_000_000, Detail: "Importing"},
			Message:  "importing weights into modelstore (1/4 files, 500.0 MB)",
		},
		jobPollSeq: map[string][]*pb.Job{
			jobID: {
				{
					Id: jobID, Kind: "import", Target: "org/model@main", Phase: pb.JobPhase_JOB_PHASE_RUNNING,
					Progress: &pb.JobProgress{Stage: "importing", FilesCompleted: 3, FilesTotal: 4, BytesCompleted: 1_500_000_000, Detail: "Importing"},
					Message:  "importing weights into modelstore (3/4 files, 1.5 GB)",
				},
				{
					Id: jobID, Kind: "import", Target: "org/model@main", Phase: pb.JobPhase_JOB_PHASE_RUNNING,
					Progress: &pb.JobProgress{Stage: "compiling", Detail: "ImagePullBackOff"},
					Message:  "pod vxpu-compile-abc container compile waiting (ImagePullBackOff): unauthorized",
				},
				{
					Id: jobID, Kind: "import", Target: "org/model@main", Phase: pb.JobPhase_JOB_PHASE_SUCCEEDED,
					Progress:    &pb.JobProgress{Stage: "done", FilesCompleted: 4, FilesTotal: 4, BytesCompleted: 4_200_000_000, Detail: "Succeeded"},
					Message:     "compiled org/model@main",
					CompletedAt: "2026-12-06T12:05:00Z",
					Result: &pb.JobResult{
						Model: "org/model", Revision: "main", Commit: "abcdef123456",
						Artifact: "vxpu-artifacts/org/model:abcdef123456_img", Compiled: true, WeightBytes: 4_200_000_000,
					},
				},
			},
		},
	}
	t.Setenv(serverEnvVar, startStubEngine(t, stub))

	var out, errOut bytes.Buffer
	if err := runImportCommandWithPoll(t.Context(), "import", []string{"org/model"}, 5*time.Millisecond, &out, &errOut); err != nil {
		t.Fatalf("runImportCommandWithPoll: %v", err)
	}
	for _, want := range []string{
		jobID, "1/4 files (500.0 MB)", "3/4 files (1.5 GB)", "ImagePullBackOff", "unauthorized",
		"imported org/model@main (commit abcdef123456): compiled, 4.2 GB",
	} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("import output missing %q: %s", want, out.String())
		}
	}

	// --detach returns immediately without polling GetJob.
	beforeGets := stub.getJobCalls.Load()
	out.Reset()
	if err := runImportCommandWithPoll(t.Context(), "import", []string{"--detach", "org/model"}, 5*time.Millisecond, &out, &errOut); err != nil {
		t.Fatalf("runImportCommandWithPoll(--detach): %v", err)
	}
	if stub.getJobCalls.Load() != beforeGets {
		t.Errorf("--detach polled GetJob %d times, want 0", stub.getJobCalls.Load()-beforeGets)
	}
	if !strings.Contains(out.String(), jobID) || !strings.Contains(out.String(), "vxpu job --watch "+jobID) {
		t.Errorf("--detach output = %q, want job ID and watch hint", out.String())
	}
}

func TestJobsAndJobCLI_OverVxpuServer(t *testing.T) {
	activeJob := &pb.Job{
		Id: "vxpu-compile-0001", Kind: "import", Target: "Qwen/Qwen3-8B-FP8@main",
		Phase:    pb.JobPhase_JOB_PHASE_RUNNING,
		Progress: &pb.JobProgress{Stage: "compiling", FilesCompleted: 4, FilesTotal: 4, BytesCompleted: 8_500_000_000, Detail: "ImagePullBackOff"},
		Message:  "pod vxpu-compile-x container compile waiting (ImagePullBackOff): pull failed",
	}
	doneJob := &pb.Job{
		Id: "vxpu-compile-0001", Kind: "import", Target: "Qwen/Qwen3-8B-FP8@main",
		Phase:       pb.JobPhase_JOB_PHASE_SUCCEEDED,
		Progress:    &pb.JobProgress{Stage: "done", FilesCompleted: 4, FilesTotal: 4, BytesCompleted: 8_500_000_000, Detail: "Succeeded"},
		Message:     "compiled Qwen/Qwen3-8B-FP8@main",
		CompletedAt: "2026-12-06T12:02:00Z",
		Result: &pb.JobResult{
			Model: "Qwen/Qwen3-8B-FP8", Revision: "main", Commit: "1111222233334444",
			Artifact: "vxpu-artifacts/qwen/qwen3-8b-fp8:111122223333_img", Compiled: true, WeightBytes: 8_500_000_000,
		},
	}
	failedJob := &pb.Job{
		Id: "vxpu-compile-fail", Kind: "import", Target: "org/broken@main",
		Phase:    pb.JobPhase_JOB_PHASE_FAILED,
		Progress: &pb.JobProgress{Stage: "compiling", Detail: "OOMKilled"},
		Message:  "compiling org/broken failed: OOMKilled",
	}

	stub := &stubEngineServer{
		listJobsResp: &pb.ListJobsResponse{Jobs: []*pb.Job{activeJob, failedJob}},
		jobPollSeq: map[string][]*pb.Job{
			activeJob.Id: {activeJob, doneJob},
			failedJob.Id: {failedJob},
		},
	}
	t.Setenv(serverEnvVar, startStubEngine(t, stub))

	var out, errOut bytes.Buffer
	if err := runJobsCommand(t.Context(), []string{"--kind", "import"}, &out, &errOut); err != nil {
		t.Fatalf("runJobsCommand: %v", err)
	}
	if stub.lastJobsKind != "import" {
		t.Errorf("ListJobs kind = %q, want import", stub.lastJobsKind)
	}
	for _, want := range []string{"ID", activeJob.Id, "ImagePullBackOff", failedJob.Id, "OOMKilled"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("jobs table missing %q: %s", want, out.String())
		}
	}

	out.Reset()
	if err := runJobsCommand(t.Context(), []string{"--json"}, &out, &errOut); err != nil {
		t.Fatalf("runJobsCommand(--json): %v", err)
	}
	var listResp pb.ListJobsResponse
	if err := protojson.Unmarshal(out.Bytes(), &listResp); err != nil || len(listResp.Jobs) != 2 {
		t.Fatalf("jobs JSON = (%d, %v), want 2 jobs", len(listResp.Jobs), err)
	}

	// Non-watch detail view on failed job prints details and succeeds.
	out.Reset()
	if err := runJobCommand(t.Context(), []string{failedJob.Id}, 5*time.Millisecond, &out, &errOut); err != nil {
		t.Fatalf("runJobCommand(failed): %v", err)
	}
	if !strings.Contains(out.String(), "OOMKilled") || strings.Contains(out.String(), "Progress:") {
		t.Errorf("failed job detail unexpected: %s", out.String())
	}

	// --watch on active job streams warnings, then prints transfer counts (not repeated Stage detail).
	out.Reset()
	if err := runJobCommand(t.Context(), []string{"--watch", activeJob.Id}, 5*time.Millisecond, &out, &errOut); err != nil {
		t.Fatalf("runJobCommand(--watch): %v", err)
	}
	for _, want := range []string{"watching job", "ImagePullBackOff", "done (Succeeded)", "4/4 files (8.5 GB)"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("job --watch output missing %q: %s", want, out.String())
		}
	}

	// --watch on failed job returns error containing failure reason.
	out.Reset()
	if err := runJobCommand(t.Context(), []string{"--watch", failedJob.Id}, 5*time.Millisecond, &out, &errOut); err == nil || !strings.Contains(err.Error(), "OOMKilled") {
		t.Fatalf("runJobCommand(--watch failed) = %v, want OOMKilled error", err)
	}
}
