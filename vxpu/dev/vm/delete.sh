#!/bin/bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Delete the dev VM (and with it the local SSD copy of the weights)
# and remove any per-VM TLS Secret Manager secret.

set -euo pipefail
. "$(dirname "$0")/common.sh"

z=$(zone)
gcloud compute instances delete "$VM" --zone "$z" --project "$PROJECT" --quiet
gcloud secrets delete "$TLS_SECRET" --project "$PROJECT" --quiet 2>/dev/null || true
rm -f "$ZONE_FILE"
echo "deleted $VM"
