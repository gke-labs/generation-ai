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

package kernelplan

import (
	"context"
	"fmt"
	"io"
	"time"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"google.golang.org/protobuf/proto"
	"k8s.io/klog/v2"
)

// SpeculationMetrics holds speculative decoding acceptance metrics derived in Go
// from the raw counts reported in PlanExecutionStats.
type SpeculationMetrics struct {
	// DecodeSteps is the total count of decode steps recorded in the run.
	DecodeSteps int64
	// TotalDrafted is the total count of draft tokens proposed across all draft positions.
	TotalDrafted int64
	// TotalAccepted is the total count of draft tokens accepted across all draft positions.
	TotalAccepted int64
	// TokensAStreamAStep is the mean number of emitted tokens per decode step.
	TokensAStreamAStep float64
	// AcceptedDraftsAStep is the mean number of accepted draft tokens per decode step.
	AcceptedDraftsAStep float64
	// HasSpeculation reports whether any draft tokens were proposed during the run.
	HasSpeculation bool
	// AcceptanceRateByPosition is the marginal acceptance rate at each zero-based draft position.
	AcceptanceRateByPosition []float64
	// ConditionalRateByPosition is the conditional acceptance rate at each zero-based draft position given acceptance of earlier positions.
	ConditionalRateByPosition []float64
	// AcceptanceParam is the geometric acceptance parameter alpha estimated across conditional draft trials.
	AcceptanceParam float64
}

// DeriveSpeculationMetrics validates the raw decode and per-position draft counts
// on stats and computes derived acceptance rates, the geometric acceptance parameter,
// and tokens per decode step.
func DeriveSpeculationMetrics(stats *planpb.PlanExecutionStats) (SpeculationMetrics, error) {
	if stats == nil {
		return SpeculationMetrics{}, fmt.Errorf("execution stats are required")
	}
	if stats.DecodeSteps == nil {
		return SpeculationMetrics{}, fmt.Errorf("execution stats are missing decode_steps")
	}
	steps := stats.GetDecodeSteps()
	if steps < 0 {
		return SpeculationMetrics{}, fmt.Errorf("decode_steps must be non-negative, got %d", steps)
	}

	drafted := stats.GetDraftedByPosition()
	accepted := stats.GetAcceptedByPosition()
	if len(drafted) != len(accepted) {
		return SpeculationMetrics{}, fmt.Errorf(
			"drafted_by_position length %d does not match accepted_by_position length %d",
			len(drafted), len(accepted),
		)
	}

	var totalDrafted int64
	var totalAccepted int64
	var totalConditionalTrials int64
	marginalRates := make([]float64, len(drafted))
	conditionalRates := make([]float64, len(drafted))

	for i := range drafted {
		d := drafted[i]
		a := accepted[i]
		if d < 0 {
			return SpeculationMetrics{}, fmt.Errorf("drafted_by_position[%d] must be non-negative, got %d", i, d)
		}
		if a < 0 {
			return SpeculationMetrics{}, fmt.Errorf("accepted_by_position[%d] must be non-negative, got %d", i, a)
		}
		if a > d {
			return SpeculationMetrics{}, fmt.Errorf("accepted_by_position[%d] (%d) exceeds drafted_by_position[%d] (%d)", i, a, i, d)
		}
		if d > steps {
			return SpeculationMetrics{}, fmt.Errorf("drafted_by_position[%d] (%d) exceeds decode_steps (%d)", i, d, steps)
		}
		if i > 0 && d > drafted[i-1] {
			return SpeculationMetrics{}, fmt.Errorf("drafted_by_position must be non-increasing, got %d after %d at position %d", d, drafted[i-1], i)
		}
		if i > 0 && a > accepted[i-1] {
			return SpeculationMetrics{}, fmt.Errorf("accepted_by_position must be non-increasing, got %d after %d at position %d", a, accepted[i-1], i)
		}

		totalDrafted += d
		totalAccepted += a
		if d > 0 {
			marginalRates[i] = float64(a) / float64(d)
		}

		var trials int64
		if i == 0 {
			trials = d
		} else {
			trials = min(accepted[i-1], d)
		}
		totalConditionalTrials += trials
		if trials > 0 {
			conditionalRates[i] = float64(a) / float64(trials)
		}
	}

	metrics := SpeculationMetrics{
		DecodeSteps:               steps,
		TotalDrafted:              totalDrafted,
		TotalAccepted:             totalAccepted,
		HasSpeculation:            totalDrafted > 0,
		AcceptanceRateByPosition:  marginalRates,
		ConditionalRateByPosition: conditionalRates,
	}
	if steps > 0 {
		metrics.AcceptedDraftsAStep = float64(totalAccepted) / float64(steps)
		metrics.TokensAStreamAStep = 1.0 + metrics.AcceptedDraftsAStep
	}
	if totalConditionalTrials > 0 {
		metrics.AcceptanceParam = float64(totalAccepted) / float64(totalConditionalTrials)
	}
	return metrics, nil
}

// PopulateDerivedSpeculationStats derives speculative metrics from the raw counts
// on stats and fills the canonical tokens_a_stream_a_step and accepted_drafts_a_step
// fields in place.
func PopulateDerivedSpeculationStats(stats *planpb.PlanExecutionStats) (SpeculationMetrics, error) {
	metrics, err := DeriveSpeculationMetrics(stats)
	if err != nil {
		return SpeculationMetrics{}, err
	}
	if metrics.DecodeSteps > 0 {
		stats.TokensAStreamAStep = proto.Float64(metrics.TokensAStreamAStep)
	}
	if metrics.HasSpeculation {
		stats.AcceptedDraftsAStep = proto.Float64(metrics.AcceptedDraftsAStep)
	}
	return metrics, nil
}

// VerifySpeculativeRun verifies that a fixed-depth speculative run produced the
// exact same token sequence as an undrafted run and reported valid, consistent
// per-position acceptance counts in its run record.
func VerifySpeculativeRun(undraftedTokens, speculativeTokens []int32, speculativeRecord *planpb.PlanFile) (SpeculationMetrics, error) {
	ref := &planpb.GoldenFile{
		Prompts: []*planpb.GoldenPrompt{
			{Tokens: undraftedTokens},
		},
	}
	if err := CompareTokens(ref, [][]int32{speculativeTokens}); err != nil {
		return SpeculationMetrics{}, err
	}
	if speculativeRecord == nil {
		return SpeculationMetrics{}, fmt.Errorf("speculative run record is required")
	}
	spec := speculativeRecord.GetSpeculation()
	if spec == nil || spec.GetPolicy() != planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED || spec.GetDepth() <= 0 {
		return SpeculationMetrics{}, fmt.Errorf("speculative run record must specify fixed speculation with depth > 0")
	}

	stats := speculativeRecord.GetStats()
	metrics, err := DeriveSpeculationMetrics(stats)
	if err != nil {
		return SpeculationMetrics{}, fmt.Errorf("derive speculation metrics: %w", err)
	}

	depth := int(spec.GetDepth())
	if len(stats.GetDraftedByPosition()) != depth {
		return SpeculationMetrics{}, fmt.Errorf(
			"drafted_by_position length %d does not match planned depth %d",
			len(stats.GetDraftedByPosition()), depth,
		)
	}

	// Token 0 comes from prefill; each decode step emits one verified token plus its accepted drafts.
	// An empty run must report zero decode steps and zero accepted drafts.
	var wantDecodeTokens int64
	if len(speculativeTokens) > 0 {
		wantDecodeTokens = int64(len(speculativeTokens) - 1)
	}
	gotDecodeTokens := metrics.DecodeSteps + metrics.TotalAccepted
	if gotDecodeTokens != wantDecodeTokens {
		return SpeculationMetrics{}, fmt.Errorf(
			"speculative count mismatch: decode_steps (%d) + accepted drafts (%d) = %d, want %d decode tokens for %d generated tokens",
			metrics.DecodeSteps, metrics.TotalAccepted, gotDecodeTokens, wantDecodeTokens, len(speculativeTokens),
		)
	}

	return metrics, nil
}

// ExecuteRun loads the requested artifact and plan onto an executor over gRPC,
// runs one greedy generation call with run-record reporting enabled, and returns
// the emitted token IDs and the executor's run record.
func ExecuteRun(
	ctx context.Context,
	client pb.ExecutorClient,
	loadReq *pb.LoadModelRequest,
	inputIDs []int32,
	maxNewTokens int32,
	extraEOSIDs ...int32,
) ([]int32, *planpb.PlanFile, error) {
	log := klog.FromContext(ctx)

	loadResp, err := client.LoadModel(ctx, loadReq)
	if err != nil {
		return nil, nil, fmt.Errorf("LoadModel: %w", err)
	}
	if !loadResp.GetSuccess() {
		return nil, nil, fmt.Errorf("LoadModel returned success=false")
	}

	if err := waitForExecutorLoad(ctx, client); err != nil {
		return nil, nil, err
	}

	sessResp, err := client.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		return nil, nil, fmt.Errorf("NewSession: %w", err)
	}

	genReq := &pb.GenerateRequest{
		SessionId:    sessResp.GetSessionId(),
		InputIds:     inputIDs,
		MaxNewTokens: proto.Int32(maxNewTokens),
		DoSample:     proto.Bool(false),
		EosTokenId:   extraEOSIDs,
	}
	stream, err := client.Execute(ctx, &pb.ExecuteRequest{
		Request:   genReq,
		RecordRun: true,
	})
	if err != nil {
		return nil, nil, fmt.Errorf("Execute: %w", err)
	}

	var tokens []int32
	var runRecord *planpb.PlanFile
	for {
		resp, err := stream.Recv()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, nil, fmt.Errorf("Execute recv: %w", err)
		}
		genResp := resp.GetResponse()
		tokens = append(tokens, genResp.GetTokenIds()...)
		if genResp.GetDone() && resp.GetRunRecord() != nil {
			runRecord = resp.GetRunRecord()
		}
	}
	if runRecord == nil {
		return nil, nil, fmt.Errorf("Execute completed without returning a run record")
	}

	log.V(2).Info("executor run complete",
		"tokens", len(tokens),
		"decode_steps", runRecord.GetStats().GetDecodeSteps(),
		"drafted_by_position", runRecord.GetStats().GetDraftedByPosition(),
		"accepted_by_position", runRecord.GetStats().GetAcceptedByPosition(),
	)
	return tokens, runRecord, nil
}

func waitForExecutorLoad(ctx context.Context, client pb.ExecutorClient) error {
	ticker := time.NewTicker(50 * time.Millisecond)
	defer ticker.Stop()

	for {
		resp, err := client.GetLoad(ctx, &pb.GetLoadRequest{})
		if err != nil {
			return fmt.Errorf("GetLoad: %w", err)
		}
		switch resp.GetState() {
		case pb.LoadState_LOAD_STATE_READY:
			return nil
		case pb.LoadState_LOAD_STATE_FAILED:
			return fmt.Errorf("executor load failed: %s", resp.GetError())
		case pb.LoadState_LOAD_STATE_NONE:
			return fmt.Errorf("executor reports LOAD_STATE_NONE after LoadModel")
		}

		select {
		case <-ctx.Done():
			return fmt.Errorf("waiting for executor load: %w", ctx.Err())
		case <-ticker.C:
		}
	}
}
