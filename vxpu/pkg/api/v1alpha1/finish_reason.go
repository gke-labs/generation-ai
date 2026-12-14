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

package v1alpha1

// Label returns the short lowercase name for a FinishReason. It returns an empty
// string for FINISH_REASON_UNSPECIFIED and falls back to r.String() for unknown
// enum values.
func (r FinishReason) Label() string {
	switch r {
	case FinishReason_FINISH_REASON_UNSPECIFIED:
		return ""
	case FinishReason_FINISH_REASON_EOS:
		return "eos"
	case FinishReason_FINISH_REASON_LENGTH:
		return "length"
	case FinishReason_FINISH_REASON_CACHE_LIMIT:
		return "cache_limit"
	default:
		return r.String()
	}
}
