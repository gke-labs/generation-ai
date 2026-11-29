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

# Shared settings for the dev VM scripts (sourced, not run).

VM=${VM:-vxpu-dev}
PROJECT=${PROJECT:-$(gcloud config get-value project 2>/dev/null)}
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
# VXPU_DIR=... syncs or reads pins from another checkout of the repo
VXPU_DIR=${VXPU_DIR:-$REPO_ROOT/vxpu}
ZONE_FILE=${ZONE_FILE:-$HOME/.vxpu-dev-zone}
AGENT_PORT=${AGENT_PORT:-50052}
TLS_DIR=/run/vxpu/tls
TLS_SECRET=${TLS_SECRET:-vxpu-vm-tls-$VM}

zone() {
  if [ -n "${ZONE:-}" ]; then echo "$ZONE"; return; fi
  if [ -f "$ZONE_FILE" ]; then cat "$ZONE_FILE"; return; fi
  echo "no zone: run create.sh first, or set ZONE" >&2
  return 1
}

iap_flag() {  # --tunnel-through-iap when VXPU_DEV_IAP=1
  [ "${VXPU_DEV_IAP:-}" = 1 ] && echo --tunnel-through-iap || true
}

# The zone is resolved before gcloud runs: a failing $(zone) inside the
# gcloud command's arguments would not stop it.
# The scripts connect directly over SSH to the VM's external IP by default.
# Setting VXPU_DEV_IAP=1 tunnels the connection through Identity-Aware Proxy.
vm_ssh() {  # vm_ssh 'command'
  local z
  z=$(zone) || return 1
  gcloud compute ssh "$VM" --zone "$z" --project "$PROJECT" $(iap_flag) --quiet --command "$1"
}

vm_ssh_stdin() {  # vm_ssh_stdin 'command' < stream
  local z
  z=$(zone) || return 1
  gcloud compute ssh "$VM" --zone "$z" --project "$PROJECT" $(iap_flag) --quiet --command "$1" -- -T
}

vm_scp() {  # vm_scp LOCAL REMOTE
  local z
  z=$(zone) || return 1
  gcloud compute scp "$1" "$VM:$2" --zone "$z" --project "$PROJECT" $(iap_flag) --quiet
}

# The executor image's pins, so the VM runs what the cluster runs.
pin() {  # pin ARG_NAME
  sed -n "s/^ARG $1=//p" "$VXPU_DIR/images/executor/Dockerfile"
}

# Cross-compile vxpu-agent for Linux amd64 with the current tree commit stamped.
build_vxpu_agent() {  # build_vxpu_agent OUTPUT_PATH
  local commit
  commit=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || true)
  (cd "$VXPU_DIR" && CGO_ENABLED=0 GOOS=linux GOARCH=amd64 \
    go build -ldflags "-X main.softwareVersion=$commit" -o "$1" ./cmd/vxpu-agent)
}

# Mint a per-VM SPIFFE certificate bundle (ca.crt, tls.crt, tls.key, mode 0600)
# as a tar stream on stdout without writing private key material to local disk.
# Uses CA_DIR when set (single-machine dev), otherwise reads vxpu-ca from Kubernetes.
mint_vm_tls_tar() {
  local args=(--vm "$VM" --out-tar
              --trust-domain "${TRUST_DOMAIN:-cluster.local}"
              --workload-namespace "${WORKLOAD_NAMESPACE:-default}")
  if [ -n "${CA_DIR:-}" ]; then
    args+=(--ca-dir "$CA_DIR")
  else
    args+=(--ca-namespace "${CA_NAMESPACE:-vxpu-pki}")
    if [ -n "${KUBECONFIG:-}" ]; then
      args+=(--kubeconfig "$KUBECONFIG")
    fi
  fi
  (cd "$VXPU_DIR" && go run ./cmd/vxpu-pki-init "${args[@]}")
}
