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
	"sync"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
)

type bodyOutcomeKey struct {
	op              string
	body            string
	machineKind     string
	softwareVersion string
}

// MemoryPackageStore is an in-memory PackageStore fake shared by kernelplan tests.
type MemoryPackageStore struct {
	mu           sync.Mutex
	packages     map[string]bool
	failures     map[string]*planpb.CompileFailure
	bodyOutcomes map[bodyOutcomeKey]*planpb.BodyCompileOutcome
	listErr      error
	listCalls    int
}

var _ PackageStore = (*MemoryPackageStore)(nil)

// NewMemoryPackageStore returns an in-memory PackageStore seeded with outcomes.
func NewMemoryPackageStore(outcomes ...*planpb.BodyCompileOutcome) *MemoryPackageStore {
	s := &MemoryPackageStore{
		packages:     make(map[string]bool),
		failures:     make(map[string]*planpb.CompileFailure),
		bodyOutcomes: make(map[bodyOutcomeKey]*planpb.BodyCompileOutcome),
	}
	for _, o := range outcomes {
		_ = s.RecordBodyCompileOutcome(context.Background(), o)
	}
	return s
}

// AddPackage marks each key as present in the store.
func (s *MemoryPackageStore) AddPackage(keys ...string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, k := range keys {
		s.packages[k] = true
	}
}

// SetListErr configures an error returned by ListBodyCompileOutcomes.
func (s *MemoryPackageStore) SetListErr(err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.listErr = err
}

// ListCalls returns the number of times callers invoked ListBodyCompileOutcomes.
func (s *MemoryPackageStore) ListCalls() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.listCalls
}

func (s *MemoryPackageStore) HasPackage(_ context.Context, _, key string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.packages[key], nil
}

func (s *MemoryPackageStore) GetCompileFailure(_ context.Context, _, key string) (*planpb.CompileFailure, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.failures[key], nil
}

func (s *MemoryPackageStore) RecordCompileFailure(_ context.Context, _ string, failure *planpb.CompileFailure) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if key := failure.GetPackage().GetKey(); key != "" {
		s.failures[key] = failure
	}
	return nil
}

func (s *MemoryPackageStore) ClearCompileFailure(_ context.Context, _, key string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.failures, key)
	return nil
}

func (s *MemoryPackageStore) GetBodyCompileOutcome(_ context.Context, op, body, machineKind, softwareVersion string) (*planpb.BodyCompileOutcome, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.bodyOutcomes[bodyOutcomeKey{
		op:              op,
		body:            body,
		machineKind:     machineKind,
		softwareVersion: softwareVersion,
	}], nil
}

func (s *MemoryPackageStore) RecordBodyCompileOutcome(_ context.Context, outcome *planpb.BodyCompileOutcome) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if outcome == nil || outcome.GetBody() == "" {
		return nil
	}
	s.bodyOutcomes[bodyOutcomeKey{
		op:              outcome.GetOp(),
		body:            outcome.GetBody(),
		machineKind:     outcome.GetMachineKind(),
		softwareVersion: outcome.GetSoftwareVersion(),
	}] = outcome
	return nil
}

func (s *MemoryPackageStore) ListBodyCompileOutcomes(_ context.Context, machineKind string) ([]*planpb.BodyCompileOutcome, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.listCalls++
	if s.listErr != nil {
		return nil, s.listErr
	}
	var out []*planpb.BodyCompileOutcome
	for k, v := range s.bodyOutcomes {
		if machineKind == "" || k.machineKind == machineKind {
			out = append(out, v)
		}
	}
	return out, nil
}
