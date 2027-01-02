# Cross-project access to vxpu-router over Private Service Connect

Use `vxpu/dev/tasks/psc-expose` to expose a GKE-hosted `vxpu-router` Service
from a producer GCP project to one or more consumer GCP projects over Private
Service Connect (PSC).

This pattern works when the producer project disallows external load balancers
by organization policy, requires zero public exposure, or has overlapping VPC
CIDR ranges with consumer projects. Producer and consumer VPCs do not need VPC
Network Peering.

## How it works

1. In the producer project (`my-gpu-project`), `psc-expose publish` creates a
   `PRIVATE_SERVICE_CONNECT` NAT subnet, applies an internal `LoadBalancer`
   Service for `vxpu-router` (exposing port `50051` gRPC only by default), and
   creates a GKE `networking.gke.io/v1` `ServiceAttachment`.
2. In the consumer project (`my-app-project`), `psc-expose bind` reserves an
   internal static IP (`GCE_ENDPOINT`) in the consumer subnet and creates a PSC
   forwarding rule pointing at the producer `ServiceAttachment` URI.
3. Workloads in the consumer VPC dial the endpoint IP directly with
   `VXPU_SERVER=<endpoint-ip>:50051`.

Every subcommand supports `--dry-run` to inspect generated manifests and
`gcloud` / `kubectl` commands without modifying cloud resources.

## Publish from the producer project

Point `kubectl` at the producer GKE cluster (or pass `--kubeconfig` and
`--context`) and publish `vxpu-router` with an explicit consumer allow list:

```sh
vxpu/dev/tasks/psc-expose publish \
  --producer-project my-gpu-project \
  --region us-central1 \
  --accept-projects my-app-project
```

The script waits until GKE populates the internal load balancer IP and the
`ServiceAttachment` URI, then prints a ready-to-run `bind` command.

Common options:

- Pass `--accept-projects my-app-project,my-other-project --connection-limit 10`
  to allow multiple consumer projects under `ACCEPT_MANUAL`.
- Pass `--accept-all` instead of `--accept-projects` to set
  `connectionPreference: ACCEPT_AUTOMATIC`.
- Pass `--nat-subnet` and `--nat-subnet-cidr` to customize the PSC NAT subnet
  (defaults: `vxpu-psc-nat`, `10.250.0.0/24`).
- Pass `--namespace`, `--router-selector`, `--service-name`, and
  `--attachment-name` to match custom router deployments.
- Pass `--expose-management-ui` to also expose the unauthenticated read-only
  management UI on port `8081` (excluded by default).

## Bind in the consumer project

Run `bind` with the `ServiceAttachment` URI printed by `publish`:

```sh
vxpu/dev/tasks/psc-expose bind \
  --consumer-project my-app-project \
  --region us-central1 \
  --service-attachment projects/my-gpu-project/regions/us-central1/serviceAttachments/<generated-name>
```

Pass `--global-access` to enable `--allow-psc-global-access` on the forwarding
rule so workloads in other regions of the consumer VPC can reach the endpoint.
Pass `--network` and `--subnet` if the consumer workloads do not use the
`default` VPC network and subnet.

Once `pscConnectionStatus` reports `ACCEPTED`, point clients in the consumer
VPC at the printed endpoint IP:

```sh
export VXPU_SERVER=<endpoint-ip>:50051
vxpu models
```

## Inspect status

Inspect producer status, consumer status, or both:

```sh
vxpu/dev/tasks/psc-expose status \
  --producer-project my-gpu-project \
  --consumer-project my-app-project \
  --region us-central1
```

## Clean up

Delete consumer and producer resources in dependency order:

```sh
vxpu/dev/tasks/psc-expose cleanup \
  --consumer-project my-app-project \
  --producer-project my-gpu-project \
  --region us-central1
```

Cleanup leaves the producer NAT subnet intact by default so repeated publishes
reuse it. Pass `--delete-nat-subnet` to delete the NAT subnet as well.
