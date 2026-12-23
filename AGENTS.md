# AGENTS.md

This file provides context and instructions for LLM coding agents working on the `generation-ai` project.

## Project Vision

`generation-ai` provides end-to-end solutions demonstrating application of AI to real-world business tasks, including ongoing fine-tuning / reinforcement learning and model serving and evaluation.

## Key Principles for Agents

- **End-to-End Solutions**: Focus on complete, functional examples that solve real business problems.
- **Modern AI Practices**: Employ best practices for fine-tuning, serving, and evaluating AI models.
- **GKE Integration**: Solutions should be designed to run effectively on Google Kubernetes Engine (GKE).
- **Clarity and Documentation**: Code should be well-documented and easy to follow, serving as a reference for users.
- **Structured Logging**: Use `log := klog.FromContext(ctx)` for structured logging to ensure operational visibility. Always pass context down and use structured fields (e.g., `log.Info("message", "key", value)`) instead of formatted strings.
- **Python types**: annotate function parameters and returns, dataclass fields, and every document that crosses a process or language boundary (the kernel table, the plan file, the run record) as a `TypedDict` or a dataclass with its schema version. New modules start with `# pyright: strict`; an existing function is annotated when a change touches it; do not open annotation-only PRs over old code. Tensors are `torch.Tensor`; use `typing.Protocol` for the few duck-typed seams rather than `Any`. The presubmit runs pyright (strict on files that opt in, basic elsewhere), so annotations are checked, not decorative.
- **Dumb executors and Python complexity**:
    - Keep decision and checking logic in one place in Go. Python executors report facts and execute explicit instructions.
    - Do not add structural documents emitted from Python.
    - Keep Python functions simple. Give each parameter one concrete type and convert at the edge instead of using union types or `isinstance` dispatch.
    - Do not use forward hooks, `__getattr__` wrappers, thread-locals, or monkey-patching in Python.
    - Do not add direct `os.environ` reads outside the configuration readers in `vxpu/python/vxpu/plan.py`.
    - Keep model-specific knowledge inside the model adapter.
- **Modern Go**: Use `any` instead of `interface{}` in Go code.
- **Go struct comments**: Place comments on the line above struct fields, not at the end of the line. A field's comment is a complete sentence that starts with the field's name (e.g. "GPU is the configuration of each GPU") and says something useful.
- **Go style**:
    - Return early on errors with `if err != nil { return ... }`. Never nest the happy path under `if err == nil`.
    - Have each command's `main` call `run(ctx context.Context) error` and keep a single `os.Exit` call site in `main`.
    - Collapse parallel maps keyed by the same identifier into one map whose value is a specialized struct.
    - Prefer `vxpu/pkg/collections.ConcurrentHashMap` over a plain map paired with its own mutex, unless multiple fields must change together under one lock.
- **Control plane and reconciliation**:
    - Follow Kubernetes-style reconciliation. Record desired state once and read observed state fresh on each pass. Make every reconcile step idempotent, return errors directly, and drive retries from one control loop with backoff.
    - Do not add retry loops, sleep-and-poll loops, or detached contexts inside request handlers.
- **Protos and APIs**:
    - Define exchanged and on-disk formats in protobuf and serialize them with `protojson`.
    - Use `proto.CloneOf` instead of `proto.Clone` to clone protobuf messages without type assertions.
    - Give every proto message, field, and option a clear comment that defines what it means and what follows from it.
    - Return repeated `Info` messages rather than scalar maps for descriptive replies.
    - Do not add backward-compatibility or migration machinery before 1.0.

## Tests

**Catch failures with real code in the e2e and GPU suites.** The suites under `tests/e2e` and `dev/ci/gpu` run in CI and exercise real components together. Do not rebuild the system out of fakes to prove what those suites already cover.

- **Test the outcome, not the implementation.** Verify real behavior and realistic failure modes instead of checking static constants, embedded CSS strings, or hardcoded HTML template copy. Avoid tests that mirror internal call sequences, mock every collaborator, or duplicate the same wiring check across multiple layers.
- **Keep tests in proportion to the change.** Write a short input-and-output unit test for tricky logic, such as a bin-packing algorithm or a parser with edge cases. Do not add test-only constructor seams or hundreds of lines of fake scaffolding for a small change. Every future change has to carry that test code.
- **Prefer fault-tolerant design over testing every failure.** Do not write dedicated tests for every individual failure path. Instead, always return errors cleanly and let Kubernetes-style reconciliation retry until the system converges. That design handles failures systematically instead of requiring every step to succeed on the first try.
- **Extend existing suites first.** When the e2e or GPU suites do not reach a failure, extend the existing suite with the fault, workload, or assertion instead of writing a large mocked unit-test scenario.
- **Ask which existing suite catches the regression.** For a fix, name the existing suite that catches the regression in the commit message. Skip adding a new unit test when an existing suite already covers the failure, and add one only when the test is small.
- **Rely on the Go compiler and keep Python unit tests narrow.** In Go, compiling, vetting, and linting already catch structural errors, so a unit test must verify real behavior to earn its place. In Python, which lacks a strict compiler, add a unit test only for behavior that no e2e test reaches.
- **Keep test code simple.** Keep `*_test.py` and `*_test.go` files correct and readable at a lower bar than production code. Skip input validation beyond what catches real mistakes, keep the structure simple, and do not write tests for test code.

## Writing

Code comments, docstrings, commit messages, PR descriptions and docs should read clearly to someone new to the code. Follow Google's [Technical Writing One](https://developers.google.com/tech-writing/one) and, for details, the [Google developer documentation style guide](https://developers.google.com/style). For doc comments, see [Go doc comments](https://go.dev/doc/comment) and the docstring section of the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings).

The rules that matter most here:
- **Use active voice.** Say who does what: "the router claims the executor before it asks it to serve", not "the executor is claimed before it is asked to serve".
- **Write full sentences, one idea each.** Don't chain clauses with colons, semicolons and parenthetical asides.
- **Define a term before you use it,** and use the project's existing words. Don't coin shorthand.
- **Say what the code does and why,** not how it got that way.
- **Check all the prose in your change** before you send it. Start from the diff, and check every file that holds prose: docs (such as `design.md` and `README.md`), code comments, docstrings, proto and script comments, error and log messages, flag help, the commit message and the PR description.

For example, rewrite this:

> The inputs of this engine's range that are numbers, not tensors (a prefill's length one segment hands another): from the network they come as tensors, and are turned back.

as this:

> The names of this range's inputs that are plain numbers rather than tensors, such as a prefill's length. The wire format carries only tensors, so the range server turns these back into numbers when they arrive.

## Development Workflow

- Adhere to the project's coding style and structure.
- Follow the PR hygiene mentioned in the project's instructions:
    - Solve only the specific issue.
    - One idea per PR.
    - **PR size**: Keep PRs focused. Aim for about 200 non-test lines for Python-heavy or exploratory changes. Up to 300–400 non-test lines is acceptable for Go-heavy changes on a settled design.
    - **Vertical-slice optimization PRs**: Once the shared rewrite engine is in place, prefer shipping a new optimization as one focused PR. Include the declarative rewrite rule, its optional custom op or kernel, and both correctness and performance evidence. Avoid splitting a single optimization into disconnected PRs that cannot show a standalone benchmark win.
    - Well-structured commits (see Commit Messages and PR Descriptions below).
    - Reference issues in the commit body.
    - **Design changes in vxpu**: Update `vxpu/docs/design.md` in the same PR for architecture, protocol, and system design changes. GitHub issues hold the backlog, and the design itself lives in the repo. Do not use `vxpu/docs/design.md` as an inventory of individual specialized ops or rewrite rules. Document individual ops and rewrite rules in `vxpu/pkg/kernelplan/catalog/`, `vxpu/python/vxpu/ops.py`, and their kernel or rule modules.
    - **Binary Files**: Do not check in binary files or large data files into the repository. Agents MUST confirm they have not checked in any binaries before sending a PR!

### Commit Messages and PR Descriptions

**The code and its commit history must stand on their own.** PR descriptions do not become part of the repository; commit messages do. Anything a future reader needs to understand a change belongs in the commit messages, and the PR description should simply repeat them.

- **Titles and subject lines:** Write PR, commit, and issue titles in the active voice describing what the change does. Format them as `area: imperative change`, at most about 72 characters, where `area` is the package or component touched, such as `vxpu/engine`, `vxpu/plan`, `vxpu/proto`, `vxpu/router`, `vxpu/dev/vm`, `modelstore/registry`, or `docs`.
- **Opening paragraph: start top-down.** Open every non-trivial commit body with a short plain-English paragraph of 2 to 4 sentences before listing implementation details, symbol names, or test coverage. Cover these three points:
    - State what problem or cost exists today.
    - When there is a layering choice, explain why this layer owns the change instead of the natural alternative layer, such as the client, router, planner, or worker.
    - Describe the concrete runtime behavior before and after the change.
- **Body: explain why, not just what.** Include whatever the diff alone doesn't make obvious:
    - **Bug fixes:** the symptom, the root cause, why the change fixes it, and the test that reproduces it.
    - **Design changes:** the approach taken, and the alternatives considered and why they were rejected.
    - **Performance changes:** the numbers, how they were measured, and in what configuration.
    - **Review answers:** if a reviewer had to ask, the answer probably belongs in the message.
- **One logical change per commit**, each building and passing tests where practical (for example: proto changes, then implementation, then tests or CI).
- **Keep messages true to the final code.** When review changes the approach, rewrite the affected commit messages (amend, or `fixup!` commits squashed with `git rebase --autosquash`) so they describe what the code does now, not the history of attempts. If you add follow-up commits instead, give each one a body explaining what changed and why; a bare `fixup!` subject is not enough. Never leave a message describing code that was later removed.
- **Reference issues** in the commit body with `Fixes #N` on the commit that completes an issue. Do not write `Part of #N`: a PR that links an issue it does not close makes codebot-robot treat that issue as in progress and leaves nothing to close; split the issue instead so each PR closes one.
- **PR description = the commit messages**, in order, for multi-commit PRs. If a reviewer would need information that isn't in the commits, add it to the commits rather than only to the PR description.

For example, rewrite this commit opening:

> Add `bound_input_handles` to `DefineFunctionRequest`, add `_partition_bound_inputs` to `_FXLowerer`, and guard cached handles in `_CompiledFXGraph._replay`. Add unit tests in `remote_compile_test.py` for dynamic handle counts and guard fallbacks.

as this:

> Every `CallFunction` request currently resends hundreds of unchanged weight handles on each decode step, adding per-step serialization and RPC overhead. The client owns binding these handles instead of the router or worker because only the client knows which tensors are read-only model parameters and can detect weight swaps. Before this change, every call sent all weight and activation handles. Now the client binds read-only handles once during `DefineFunction` and sends only dynamic inputs on each call.

### Commands

The project uses the `ap` tool for various tasks. Since `ap` is a custom tool, it should be run using `go run`:

- `go run github.com/gke-labs/gke-labs-infra/ap@latest generate //...`: Regenerate any code and format.
- `go run github.com/gke-labs/gke-labs-infra/ap@latest test`: Run unit tests.
- `go run github.com/gke-labs/gke-labs-infra/ap@latest e2e`: Run e2e tests.
- `go run github.com/gke-labs/gke-labs-infra/ap@latest lint`: For deeper static analysis.

**Reminder**: Coding agents MUST run at least `ap generate //...` and `ap lint` before sending PRs, and preferably `ap e2e` as well!
**CRITICAL**: Running `ap generate //...` is absolutely mandatory, otherwise the CI presubmit `ap-verify-generate` will fail.
