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

# Prepare the dev VM: RAID0 its local SSDs at /mnt/ssd, install the
# packages the engine and its kernels need, create a Python environment
# at the executor image's pins, deliver per-VM mTLS certificates only to
# RAM-backed /run/vxpu/tls (tmpfs), and start vxpu-agent with
# --tls-dir=/run/vxpu/tls. Re-running skips what is already done and
# refreshes the VM's mTLS leaf.

set -euo pipefail
. "$(dirname "$0")/common.sh"

TORCH=$(sed -n 's/^ *torch==\([0-9.]*\).*/\1/p' "$VXPU_DIR/images/executor/Dockerfile" | head -1)
TRANSFORMERS_REPO=$(pin TRANSFORMERS_REPO)
TRANSFORMERS_COMMIT=$(pin TRANSFORMERS_COMMIT)
DEEPSEEK_REPO=$(pin DEEPSEEK_V41_REPO)
DEEPSEEK_COMMIT=$(pin DEEPSEEK_V41_COMMIT)
echo "torch $TORCH, transformers $TRANSFORMERS_COMMIT, deepseek_v41 $DEEPSEEK_COMMIT"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
build_vxpu_agent "$work/vxpu-agent"

# the steps run on the VM (remote/setup-vm.sh, also boot.sh's startup script)
vm_scp "$(dirname "$0")/remote/setup-vm.sh" /tmp/vxpu-setup-vm.sh
vm_scp "$work/vxpu-agent" /tmp/vxpu-agent
vm_ssh "bash /tmp/vxpu-setup-vm.sh '$TORCH' '$TRANSFORMERS_REPO' '$TRANSFORMERS_COMMIT' '$DEEPSEEK_REPO' '$DEEPSEEK_COMMIT' && sudo install -o root -g root -m 0755 /tmp/vxpu-agent /usr/local/bin/vxpu-agent && rm -f /tmp/vxpu-agent"

# Stream the per-VM SPIFFE bundle directly into RAM-backed tmpfs at /run/vxpu/tls;
# private key material never touches persistent disk on either machine.
mint_vm_tls_tar | vm_ssh_stdin "sudo bash -euo pipefail -c '
  umask 077
  mkdir -p $TLS_DIR
  if ! findmnt -n -o FSTYPE $TLS_DIR 2>/dev/null | grep -qx tmpfs; then
    mount -t tmpfs -o mode=0700,uid=0,gid=0,size=1m tmpfs $TLS_DIR
  fi
  [ \"\$(findmnt -n -o FSTYPE --target $TLS_DIR)\" = tmpfs ]
  chown root:root $TLS_DIR
  chmod 0700 $TLS_DIR
  tar --no-same-owner -xf - -C $TLS_DIR ca.crt tls.crt tls.key
  chown root:root $TLS_DIR/ca.crt $TLS_DIR/tls.crt $TLS_DIR/tls.key
  chmod 0600 $TLS_DIR/ca.crt $TLS_DIR/tls.crt $TLS_DIR/tls.key
'"

ip=$(gcloud compute instances describe "$VM" --zone "$(zone)" --project "$PROJECT" --format='value(networkInterfaces[0].networkIP)')
store_flag=""
if [ -n "${MODELSTORE_URL:-}" ]; then
  store_flag="--store=$MODELSTORE_URL"
fi
vm_ssh "sudo bash -euo pipefail -c '
  systemctl stop vxpu-agent 2>/dev/null || true
  systemctl reset-failed vxpu-agent 2>/dev/null || true
  systemd-run --unit=vxpu-agent --property=Restart=on-failure --property=WorkingDirectory=/mnt/ssd \
    /usr/local/bin/vxpu-agent --port=$AGENT_PORT --host=$ip --work-root=/mnt/ssd --tls-dir=$TLS_DIR $store_flag
  systemctl is-active --quiet vxpu-agent
'"
echo "vxpu-agent on $VM at $ip:$AGENT_PORT (mTLS from $TLS_DIR)"
