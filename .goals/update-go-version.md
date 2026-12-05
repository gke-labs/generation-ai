---
verify: './dev/ci/presubmits/ap-verify-generate && ./dev/ci/presubmits/ap-lint && ./dev/ci/presubmits/ap-test'
budget:
  maxDuration: 30m
  maxCostUSD: 5
schedule: daily
---
# Keep Go patch versions up to date across the repository

Dependabot updates `FROM golang:X.Y.Z` lines in Dockerfiles and module entries in `require` blocks, but it does not update `go` or `toolchain` directives in `go.mod` files or Go pins in scripts. Your job is to keep every `go.mod` file and every pinned Go patch version in the repository aligned with the latest patch release in the current Go minor series.

## Determine the target Go patch version

1. Inspect all `go.mod` files, all Dockerfiles with a pinned `FROM golang:X.Y.Z` line, all workflows under `.github/workflows/`, and all scripts under `dev/` to find the current Go minor series `X.Y` and the highest pinned patch version `X.Y.Z` in the repository.
2. If the sandbox can reach Go release metadata, such as `https://go.dev/dl/?mode=json` or `go list -m -versions go`, check for a newer stable patch release in the same minor series `X.Y`.
3. Choose the highest stable patch version within the current minor series `X.Y` across the repository pins and any reachable upstream Go release metadata.
4. Stay within the current Go minor series `X.Y`. Do not upgrade to a new minor or major Go version, because maintainers perform minor version upgrades by hand.

## Scope

Check every Go version pin in the repository:

- All Go modules, including `vxpu/go.mod`, `modelstore/go.mod`, `experiments/finetuning/go.mod`, `experiments/inference-test/go.mod`, `experiments/scalingpolicy/go.mod`, and any other `go.mod` file in the tree.
- All Dockerfiles that pin a specific `FROM golang:X.Y.Z` version. Leave floating tags such as `FROM golang:latest` in `.devcontainer/Dockerfile` unchanged.
- All workflows under `.github/workflows/` and scripts under `dev/` that pin a Go patch version, such as `GO_VERSION` and `GO_SHA256` in `dev/ci/gpu/bench-qwen3-30b-l4` and `dev/ci/gpu/test-vxpu-gpu`.

In a `go.mod` file, treat the `toolchain` directive as the pinned patch version when present, and otherwise treat the `go` directive as the pinned patch version.

## When no update is needed

If every `go.mod` file and every pinned Dockerfile, workflow, and script already uses the target Go patch version, make no edits. Do not create a commit or call `open_pull_request`. Call `finish` with a brief summary naming the current Go patch version and confirming that all files are up to date.

## When an update is needed

1. Update every out-of-date `go.mod` file to the target patch version `X.Y.Z`. When a `go.mod` file defines a `toolchain` directive, update it to `toolchain goX.Y.Z` and keep `go X.Y.0` unchanged unless `go` already pins a non-zero patch version behind `X.Y.Z`. When a `go.mod` file has no `toolchain` directive, update its `go` directive to `go X.Y.Z`.
2. Update any out-of-date `FROM golang:X.Y.Z` line in Dockerfiles and any out-of-date Go patch pin in workflows or scripts.
3. For scripts that verify a Go tarball checksum, such as `GO_VERSION` and `GO_SHA256` in `dev/ci/gpu/bench-qwen3-30b-l4` and `dev/ci/gpu/test-vxpu-gpu`, update `GO_VERSION` only together with the verified official SHA-256 checksum for `goX.Y.Z.linux-amd64.tar.gz`. Never guess or fabricate a checksum. If the sandbox cannot verify the official checksum, leave those script pins unchanged and note the omission in the pull request description.
4. Run `go mod tidy` in any updated Go module where `go.mod` or `go.sum` needs tidying. Do not upgrade unrelated module dependencies.
5. Run code generation, linting, and tests from the repository root:

```bash
go run github.com/gke-labs/gke-labs-infra/ap@latest generate //...
go run github.com/gke-labs/gke-labs-infra/ap@latest lint //...
go run github.com/gke-labs/gke-labs-infra/ap@latest test //...
```

6. Review `git status` and `git diff` to confirm that the change touches only the Go version update and any resulting `go.sum` or generated-file updates.
7. Commit the changes following `AGENTS.md` and call `open_pull_request` with a concise title and a body listing the updated Go version and verification results.
