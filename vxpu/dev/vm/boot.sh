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

# Bring the VM up without SSH (#357): where the project's firewall leaves
# no SSH path, the VM sets itself up from a startup script. This packages
# the working tree's vxpu code, the vxpu-agent binary, and a bootstrap
# script into gs://BUCKET/_dev/$VM/, streams a freshly minted per-VM
# SPIFFE mTLS bundle into a single-use version of a per-VM GCP Secret
# Manager secret ($TLS_SECRET), sets the VM's startup script to fetch
# and run the bootstrap, and resets the VM. Private keys never touch
# persistent disk, GCS, VM metadata, or container images: on boot, the
# bootstrap mounts RAM-backed /run/vxpu/tls (tmpfs), extracts ca.crt,
# tls.crt, and tls.key (0600, root-owned) from that Secret Manager
# version straight into tmpfs, and starts vxpu-agent with
# --tls-dir=/run/vxpu/tls alongside the executor systemd service.
# boot.sh destroys prior versions before adding a new one and destroys
# the single-use version as soon as the VM installs it into tmpfs (or on
# exit). Create each VM with SCOPES=storage-ro,cloud-platform and a
# dedicated SERVICE_ACCOUNT for strict VM-to-VM key isolation during the
# boot window.
#
# The VM is reachable from the cluster on its internal IP; its progress
# and logs are on the serial console:
#   gcloud compute instances get-serial-port-output $VM --zone ZONE

set -euo pipefail
. "$(dirname "$0")/common.sh"

BUCKET=${BUCKET:-vxpu-$PROJECT-us-central1}
PORT=${PORT:-50051}
KEEP_ALIVE=${KEEP_ALIVE:-86400}
EXECUTOR_ENV=${EXECUTOR_ENV:-}  # extra KEY=VALUE settings for the executor, space-separated
z=$(zone)

vm_sa=$(gcloud compute instances describe "$VM" --zone "$z" --project "$PROJECT" --format='value(serviceAccounts[0].email)')
vm_scopes=$(gcloud compute instances describe "$VM" --zone "$z" --project "$PROJECT" --format='value(serviceAccounts[0].scopes)')
if [ -z "$vm_sa" ] || ! echo "$vm_scopes" | grep -Eq '(^|[;,[:space:]])https://www\.googleapis\.com/auth/cloud-platform($|[;,[:space:]])'; then
  echo "error: $VM lacks the cloud-platform OAuth scope required to read Secret Manager ($TLS_SECRET)" >&2
  echo "recreate the VM with SCOPES=storage-ro,cloud-platform (and a dedicated SERVICE_ACCOUNT for per-VM key isolation), or use setup.sh over SSH" >&2
  exit 1
fi

TORCH=$(sed -n 's/^ *torch==\([0-9.]*\).*/\1/p' "$VXPU_DIR/images/executor/Dockerfile" | head -1)
pins="'$TORCH' '$(pin TRANSFORMERS_REPO)' '$(pin TRANSFORMERS_COMMIT)' '$(pin DEEPSEEK_V41_REPO)' '$(pin DEEPSEEK_V41_COMMIT)'"
prefix="gs://$BUCKET/_dev/$VM"

work=$(mktemp -d)
tls_version=""
destroy_tls_version() {
  if [ -n "$tls_version" ]; then
    gcloud secrets versions destroy "$tls_version" --secret="$TLS_SECRET" --project="$PROJECT" --quiet >/dev/null 2>&1 || true
    tls_version=""
  fi
}
cleanup() {
  destroy_tls_version
  rm -rf "$work"
}
trap cleanup EXIT

COPYFILE_DISABLE=1 tar --exclude=__pycache__ -czf "$work/vxpu-src.tgz" -C "$VXPU_DIR/python" vxpu
build_vxpu_agent "$work/vxpu-agent"
cp "$(dirname "$0")/remote/setup-vm.sh" "$work/setup-vm.sh"

# Deliver the per-VM SPIFFE certificate bundle through a single-use Secret
# Manager version so private key material never touches local disk, GCS, or
# VM metadata and does not persist in Secret Manager after bootstrap.
if ! gcloud secrets describe "$TLS_SECRET" --project "$PROJECT" >/dev/null 2>&1; then
  gcloud secrets create "$TLS_SECRET" --project "$PROJECT" --replication-policy=automatic >/dev/null
fi
gcloud secrets add-iam-policy-binding "$TLS_SECRET" --project "$PROJECT" \
  --member="serviceAccount:$vm_sa" --role=roles/secretmanager.secretAccessor >/dev/null
old_versions=$(gcloud secrets versions list "$TLS_SECRET" --project "$PROJECT" \
  --filter='state!=DESTROYED' --format='value(name.basename())' 2>/dev/null || true)
for v in $old_versions; do
  gcloud secrets versions destroy "$v" --secret="$TLS_SECRET" --project="$PROJECT" --quiet >/dev/null
done
tls_version=$(mint_vm_tls_tar | gcloud secrets versions add "$TLS_SECRET" --project "$PROJECT" \
  --data-file=- --format='value(name.basename())')
if [ -z "$tls_version" ]; then
  echo "error: failed to add Secret Manager version for $TLS_SECRET" >&2
  exit 1
fi

store_flag=""
if [ -n "${MODELSTORE_URL:-}" ]; then
  store_flag="--store=$MODELSTORE_URL"
fi

cat > "$work/bootstrap.sh" <<BOOT
#!/bin/bash
# written by boot.sh: set up the VM, install mTLS certs to tmpfs, and start vxpu-agent and executor
set -euo pipefail
exec > >(tee -a /var/log/vxpu-bootstrap.log /dev/ttyS0) 2>&1
trap 'rc=\$?; [ "\$rc" -ne 0 ] && echo "[vxpu-boot] failed (exit \$rc)"' EXIT
echo "[vxpu-boot] starting"
gcloud storage cp $prefix/setup-vm.sh $prefix/vxpu-src.tgz $prefix/vxpu-agent /tmp/
OWNER=root bash /tmp/setup-vm.sh $pins
install -o root -g root -m 0755 /tmp/vxpu-agent /usr/local/bin/vxpu-agent
rm -f /tmp/vxpu-agent
rm -rf /mnt/ssd/src/vxpu && mkdir -p /mnt/ssd/src && tar -xzf /tmp/vxpu-src.tgz -C /mnt/ssd/src

# Mount RAM-backed tmpfs at $TLS_DIR and stream the per-VM TLS bundle straight into it.
umask 077
mkdir -p $TLS_DIR
if ! findmnt -n -o FSTYPE $TLS_DIR 2>/dev/null | grep -qx tmpfs; then
  mount -t tmpfs -o mode=0700,uid=0,gid=0,size=1m tmpfs $TLS_DIR
fi
[ "\$(findmnt -n -o FSTYPE --target $TLS_DIR)" = tmpfs ]
chown root:root $TLS_DIR
chmod 0700 $TLS_DIR
gcloud secrets versions access "$tls_version" --secret="$TLS_SECRET" --project="$PROJECT" \\
  | tar --no-same-owner -xf - -C $TLS_DIR ca.crt tls.crt tls.key
chown root:root $TLS_DIR/ca.crt $TLS_DIR/tls.crt $TLS_DIR/tls.key
chmod 0600 $TLS_DIR/ca.crt $TLS_DIR/tls.crt $TLS_DIR/tls.key
echo "[vxpu-boot] mTLS bundle installed to tmpfs $TLS_DIR"

vm_ip=\$(curl -fsS -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/ip)
systemctl stop vxpu-agent 2>/dev/null || true
systemctl reset-failed vxpu-agent 2>/dev/null || true
systemd-run --unit=vxpu-agent --property=StandardOutput=journal+console --property=StandardError=journal+console \\
  --property=Restart=on-failure --property=WorkingDirectory=/mnt/ssd \\
  /usr/local/bin/vxpu-agent --port=$AGENT_PORT --host="\$vm_ip" --work-root=/mnt/ssd --tls-dir=$TLS_DIR $store_flag
echo "[vxpu-boot] agent service started"

systemctl stop vxpu-executor 2>/dev/null || true
systemctl reset-failed vxpu-executor 2>/dev/null || true
systemd-run --unit=vxpu-executor --property=StandardOutput=journal+console --property=StandardError=journal+console \\
  --property=Restart=on-failure --property=WorkingDirectory=/mnt/ssd \\
  bash -c "source /mnt/ssd/env.sh && export VXPU_BLOB_DIR=/mnt/ssd/blobs VXPU_BLOB_BUCKET=gs://$BUCKET $EXECUTOR_ENV && exec python -m vxpu.server --port $PORT --keep-alive $KEEP_ALIVE"
echo "[vxpu-boot] executor service started"
BOOT
gcloud storage cp "$work/bootstrap.sh" "$work/setup-vm.sh" "$work/vxpu-src.tgz" "$work/vxpu-agent" "$prefix/" >/dev/null
cat > "$work/startup.sh" <<STARTUP
#!/bin/bash
gcloud storage cp $prefix/bootstrap.sh /tmp/vxpu-bootstrap.sh && bash /tmp/vxpu-bootstrap.sh
STARTUP
gcloud compute instances add-metadata "$VM" --zone "$z" --project "$PROJECT" --metadata-from-file startup-script="$work/startup.sh" >/dev/null
started=$(date -u +%Y-%m-%dT%H:%M:%S)
echo "resetting $VM to run the bootstrap (code and bootstrap in $prefix/)"
gcloud compute instances reset "$VM" --zone "$z" --project "$PROJECT" --quiet >/dev/null

# follow the serial console until the executor listens (or the bootstrap fails)
deadline=$(( $(date +%s) + ${BOOT_TIMEOUT:-2400} ))
seen=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  sleep 20
  out=$(gcloud compute instances get-serial-port-output "$VM" --zone "$z" --project "$PROJECT" 2>/dev/null \
        | awk -v s="$started" '$1 >= s' || true)
  lines=$(echo "$out" | grep -E "\[vxpu-boot\]|\[vxpu\]|python environment ok|packages ok|Traceback|Error|ERROR:" || true)
  n=$(echo "$lines" | grep -c . || true)
  if [ "$n" -gt "$seen" ]; then echo "$lines" | tail -n $(( n - seen )); seen=$n; fi
  if [ -n "$tls_version" ] && echo "$out" | grep -q "\[vxpu-boot\] mTLS bundle installed to tmpfs"; then
    destroy_tls_version
  fi
  if echo "$out" | grep -q "\[vxpu-boot\] failed"; then
    echo "bootstrap failed on $VM; see the serial console" >&2
    exit 1
  fi
  if echo "$out" | grep -q "\[vxpu\] executor on"; then
    destroy_tls_version
    ip=$(gcloud compute instances describe "$VM" --zone "$z" --project "$PROJECT" --format='value(networkInterfaces[0].networkIP)')
    echo "vxpu-agent on $VM at $ip:$AGENT_PORT (mTLS from $TLS_DIR)"
    echo "executor on $VM at $ip:$PORT"
    echo "  vxpu up --external-executor $ip:$PORT"
    exit 0
  fi
done
echo "the executor did not come up in time; see the serial console" >&2
exit 1
