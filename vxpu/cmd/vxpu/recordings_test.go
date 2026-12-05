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
	"flag"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"google.golang.org/grpc"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/termrec"
)

var updateRecordings = flag.Bool("update-recordings", false, "regenerate committed vxpu/docs/recordings/*.recording.json files from live CLI execution")

type recordingEngineServer struct {
	pb.UnimplementedEngineServer
}

func (s *recordingEngineServer) NewSession(_ context.Context, _ *pb.NewSessionRequest) (*pb.NewSessionResponse, error) {
	return &pb.NewSessionResponse{
		SessionId: "sess-walkthrough-1",
		PlanHash:  "sha256:9f4c2a7e",
	}, nil
}

func (s *recordingEngineServer) Chat(_ context.Context, _ *pb.ChatRequest) (*pb.ChatResponse, error) {
	// Pause briefly so the recorded session captures a realistic gap between
	// session readiness and the completed reply line.
	time.Sleep(180 * time.Millisecond)
	return &pb.ChatResponse{
		Text:       "Weightless export traces the model's compute graph and records content-addressed weight references without copying gigabytes of parameters into the artifact.",
		Generated:  24,
		MsPerToken: 12.8,
	}, nil
}

func writeSampleMoEArtifact(t *testing.T, dir string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("mkdir artifact dir: %v", err)
	}
	var tensors, parts []string
	const numExperts = 16
	const expertBytes = 900_000_000
	for i := range numExperts {
		tensors = append(tensors, fmt.Sprintf(`"e%d":{"length":%d}`, i, expertBytes))
		parts = append(parts, fmt.Sprintf(`["e%d"]`, i))
	}
	tensors = append(tensors, `"q_shard0":{"length":300000000}`, `"q_shard1":{"length":300000000}`)
	manifest := fmt.Sprintf(`{"config":{"num_experts_per_tok":2},"tensors":{%s}}`, strings.Join(tensors, ","))
	binding := fmt.Sprintf(`{
  "bound": {
    "model.embed_tokens.weight": {"length": 500000000, "dtype": "BF16"},
    "model.layers.0.self_attn.weight": {"length": 1000000000, "dtype": "BF16"}
  },
  "stacked": {
    "model.layers.0.mlp.experts": {"parts": [%s], "stack": true},
    "model.layers.0.self_attn.q_proj": {"parts": [["q_shard0", "q_shard1"]], "stack": false}
  }
}`, strings.Join(parts, ","))

	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), []byte(manifest), 0o644); err != nil {
		t.Fatalf("write manifest.json: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "binding.json"), []byte(binding), 0o644); err != nil {
		t.Fatalf("write binding.json: %v", err)
	}
}

func startRecordingRouter(t *testing.T) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	srv := grpc.NewServer()
	pb.RegisterEngineServer(srv, &recordingEngineServer{})
	go func() {
		_ = srv.Serve(lis)
	}()
	t.Cleanup(func() {
		srv.Stop()
		_ = lis.Close()
	})
	return lis.Addr().String()
}

func TestCaptureWalkthroughRecordings(t *testing.T) {
	tmpDir := t.TempDir()
	binPath := filepath.Join(tmpDir, "vxpu")
	buildCmd := exec.Command("go", "build", "-o", binPath, ".")
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("go build vxpu: %v\n%s", err, out)
	}

	artifactDir := filepath.Join(tmpDir, "qwen3-30b-a3b")
	writeSampleMoEArtifact(t, artifactDir)
	routerAddr := startRecordingRouter(t)

	type clipSpec struct {
		file       string
		heading    string
		desc       string
		cmd        *exec.Cmd
		opts       termrec.RecordOptions
		wantSubstr []string
	}

	askCmd := exec.Command(binPath, "ask", "--model", "google/gemma-4-E4B-it", "Explain weightless export in one sentence.")
	askCmd.Env = append(os.Environ(), "VXPU_SERVER="+routerAddr)

	clips := []clipSpec{
		{
			file:    "vxpu-machines.recording.json",
			heading: "Inspect catalog hardware profiles",
			desc:    "List the GPU and CPU machine profiles built into the planner catalog.",
			cmd:     exec.Command(binPath, "machines"),
			opts: termrec.RecordOptions{
				Title:   "vxpu machines",
				Command: "vxpu machines",
				Cols:    100,
				Rows:    18,
				Redactions: []termrec.Redaction{
					{Old: binPath, New: "vxpu"},
					{Old: tmpDir, New: "<tmp>"},
				},
			},
			wantSubstr: []string{"g2-standard-8", "c3d-standard-60"},
		},
		{
			file:    "vxpu-explain.recording.json",
			heading: "Explain hardware placement and decode cost",
			desc:    "Compare offline planner estimates across GPU and CPU machines for a 16.5 GB MoE artifact.",
			cmd:     exec.Command(binPath, "explain", "--artifact", artifactDir, "--machines", "g2-standard-8,g2-standard-48,c3d-standard-60"),
			opts: termrec.RecordOptions{
				Title:   "vxpu explain",
				Command: "vxpu explain --artifact ./qwen3-30b-a3b --machines g2-standard-8,g2-standard-48,c3d-standard-60",
				Cols:    100,
				Rows:    24,
				Redactions: []termrec.Redaction{
					{Old: artifactDir, New: "./qwen3-30b-a3b"},
					{Old: binPath, New: "vxpu"},
					{Old: tmpDir, New: "<tmp>"},
				},
			},
			wantSubstr: []string{"MS/TOKEN", "g2-standard-8", "c3d-standard-60"},
		},
		{
			file:    "vxpu-ask.recording.json",
			heading: "Ask a served model via VXPU_SERVER",
			desc:    "Open a session on a served model and stream a response with per-token executor latency.",
			cmd:     askCmd,
			opts: termrec.RecordOptions{
				Title:   "vxpu ask",
				Command: `VXPU_SERVER=k8s:// vxpu ask --model google/gemma-4-E4B-it "Explain weightless export in one sentence."`,
				Cols:    100,
				Rows:    16,
				Redactions: []termrec.Redaction{
					{Old: routerAddr, New: "vxpu-router:50051"},
					{Old: binPath, New: "vxpu"},
					{Old: tmpDir, New: "<tmp>"},
				},
			},
			wantSubstr: []string{"session on google/gemma-4-E4B-it ready", "Weightless export traces", "ms/token on the executor"},
		},
	}

	recordingsDir := filepath.Join("..", "..", "docs", "recordings")
	var steps []termrec.WalkthroughStep

	for _, clip := range clips {
		rec, err := termrec.RecordCommand(clip.cmd, clip.opts)
		if err != nil {
			t.Fatalf("%s: RecordCommand failed: %v", clip.file, err)
		}
		if err := termrec.Validate(rec); err != nil {
			t.Fatalf("%s: Validate(live): %v", clip.file, err)
		}
		if rec.GetExitCode() != 0 {
			t.Fatalf("%s: exit_code = %d, want 0", clip.file, rec.GetExitCode())
		}

		combined := concatRecordingText(rec)
		for _, want := range clip.wantSubstr {
			if !strings.Contains(combined, want) {
				t.Errorf("%s: output missing %q:\n%s", clip.file, want, combined)
			}
		}
		for _, secret := range []string{tmpDir, routerAddr} {
			if strings.Contains(combined, secret) || strings.Contains(rec.GetCommand(), secret) {
				t.Errorf("%s: leaked temp/ephemeral string %q", clip.file, secret)
			}
		}

		destPath := filepath.Join(recordingsDir, clip.file)
		if *updateRecordings {
			if err := termrec.WriteFile(destPath, rec); err != nil {
				t.Fatalf("%s: WriteFile: %v", clip.file, err)
			}
		}

		committed, err := termrec.ReadFile(destPath)
		if err != nil {
			t.Fatalf("%s: ReadFile committed recording (run with -update-recordings to create): %v", clip.file, err)
		}
		if committed.GetCommand() != clip.opts.Command {
			t.Errorf("%s: committed command = %q, want %q", clip.file, committed.GetCommand(), clip.opts.Command)
		}
		if committed.GetExitCode() != 0 {
			t.Errorf("%s: committed exit_code = %d, want 0", clip.file, committed.GetExitCode())
		}
		committedText := concatRecordingText(committed)
		if strings.Contains(committedText, "/tmp/") {
			t.Errorf("%s: committed recording contains unredacted /tmp/ path", clip.file)
		}
		for _, want := range clip.wantSubstr {
			if !strings.Contains(committedText, want) {
				t.Errorf("%s: committed recording missing %q", clip.file, want)
			}
		}

		steps = append(steps, termrec.WalkthroughStep{
			Heading:     clip.heading,
			Description: clip.desc,
			Recording:   committed,
		})
	}

	page, err := termrec.RenderWalkthroughPage(
		"vXPU CLI Walkthrough",
		"Real CLI sessions recorded directly from Go tests.",
		steps,
	)
	if err != nil {
		t.Fatalf("RenderWalkthroughPage: %v", err)
	}
	if strings.Count(string(page), `class="tr-player"`) != len(clips) {
		t.Fatalf("expected %d embedded players in rendered walkthrough page", len(clips))
	}
}

func concatRecordingText(rec *pb.TerminalRecording) string {
	var b strings.Builder
	for _, ev := range rec.GetEvents() {
		b.WriteString(ev.GetText())
	}
	return b.String()
}
