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

package router

import (
	"context"
	"sync"
	"time"
)

// reconcileLoop runs a single periodic background reconciliation goroutine with
// non-blocking wake signals and idempotent shutdown.
type reconcileLoop struct {
	// mu guards the lifecycle state of the loop.
	mu sync.Mutex
	// cancel cancels the running loop context, or is nil when the loop is not running.
	cancel context.CancelFunc
	// done closes when the loop goroutine exits, or is nil if the loop never started.
	done chan struct{}
	// wakeCh delivers non-blocking wake signals to the running loop.
	wakeCh chan struct{}
	// stopped records whether stop has been called so later ensure calls do not start a goroutine.
	stopped bool
}

// ensure starts the background reconciliation goroutine if it has not started
// and has not been stopped. Subsequent calls after stop are no-ops.
func (l *reconcileLoop) ensure(interval time.Duration, step func(context.Context)) {
	l.mu.Lock()
	if l.stopped || l.cancel != nil {
		l.mu.Unlock()
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	done, wakeCh := make(chan struct{}), make(chan struct{}, 1)
	l.cancel, l.done, l.wakeCh = cancel, done, wakeCh
	l.mu.Unlock()

	go func() {
		defer close(done)
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-wakeCh:
			case <-ticker.C:
			}
			if ctx.Err() != nil {
				return
			}
			step(ctx)
		}
	}()
}

// wake signals the running loop to execute a reconciliation pass immediately.
// Calls before ensure or after stop are no-ops.
func (l *reconcileLoop) wake() {
	l.mu.Lock()
	wakeCh := l.wakeCh
	l.mu.Unlock()
	if wakeCh == nil {
		return
	}
	select {
	case wakeCh <- struct{}{}:
	default:
	}
}

// stop cancels the running loop, waits for its goroutine to exit, and prevents
// future ensure calls from starting a new goroutine.
func (l *reconcileLoop) stop() {
	l.mu.Lock()
	l.stopped = true
	cancel, done := l.cancel, l.done
	l.cancel, l.wakeCh = nil, nil
	l.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	if done != nil {
		<-done
	}
}
