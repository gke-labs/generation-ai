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

# Shared setup and test helpers sourced by the vxpu CPU presubmit scripts.

# Single source of truth for the interactive worker/runtime Python test partition.
# test-vxpu-python-worker includes these modules, and test-vxpu-python-compiler
# excludes them so every newly added *_test.py file runs automatically.
VXPU_WORKER_TEST_MODULES="torch_vxpu_test,vxpu.worker_server_test,vxpu.worker_memory_test,vxpu.remote_test,vxpu.remote_compile_test,vxpu.finetune_shared_test,vxpu.server_target_test,vxpu.mtls_test,vxpu.testutil_test"

# setup_vxpu_python_env prepares the deepseek_v41 submodule, Python 3.13
# virtual environment, CPU PyTorch install, editable vxpu package, and local
# Hugging Face mirror in the caller's shell.
setup_vxpu_python_env() {
  # Check out the pinned deepseek_v41 submodule for tests that use tiny DeepSeek.
  git submodule update --init vxpu/third_party/deepseek_v41

  # Fail if the model source is absent instead of skipping tests that need it.
  if [ ! -f "vxpu/third_party/deepseek_v41/inference/model.py" ]; then
    echo "Error: deepseek_v41 model source is absent (expected at vxpu/third_party/deepseek_v41/inference/model.py)" >&2
    return 1
  fi

  # Add Python 3.13 from the runner toolcache to PATH when present.
  if [ -d /opt/hostedtoolcache/Python ]; then
    local py313
    py313="$(find /opt/hostedtoolcache/Python -maxdepth 2 -type d -name "3.13.*" 2>/dev/null | sort -V | tail -n 1)"
    if [ -n "${py313}" ] && [ -d "${py313}/x64/bin" ]; then
      export PATH="${py313}/x64/bin:${PATH}"
    fi
  fi

  # Read the torch pin from vxpu/images/executor/Dockerfile so both environments stay in sync.
  # The executor image and this runner job must use the same torch version.
  local torch_version
  torch_version="$(sed -n 's/.*torch==\([0-9.]*\).*/\1/p' vxpu/images/executor/Dockerfile | head -n 1)"
  if [ -z "${torch_version}" ]; then
    echo "no torch pin found in vxpu/images/executor/Dockerfile" >&2
    return 1
  fi

  export PIP_BREAK_SYSTEM_PACKAGES=1
  export UV_CACHE_DIR="${REPO_ROOT}/.cache/uv"

  # Install uv until ap or the runner image provides it.
  if ! command -v uv >/dev/null 2>&1; then
    pip install uv
  fi

  if [ ! -d .venv ]; then
    uv venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate

  uv pip install --index-url https://download.pytorch.org/whl/cpu "torch==${torch_version}"
  uv pip install -e vxpu/python

  # Require model source for tests that need it; tests fail rather than skip.
  export VXPU_REQUIRE_MODEL_SOURCE="1"

  # Do not write bytecode into submodules and unbuffer test output.
  export PYTHONDONTWRITEBYTECODE="1"
  export PYTHONUNBUFFERED="1"

  # Fetch test models once and serve them from the local HTTP mirror so tests do
  # not reach huggingface.co.
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/dev/ci/hf_mirror_env.sh"
  start_hf_mirror "${REPO_ROOT}/.cache/hf-mirror" python
}

# run_vxpu_go_test <pkg> <run_regex> <required_pass_marker>...
# Runs a Go-to-Python integration test under vxpu/ and treats skips or failures
# as fatal by verifying every required "--- PASS: <name> (" line appears.
run_vxpu_go_test() {
  local pkg="$1"
  local run_regex="$2"
  shift 2

  local out_file
  out_file="$(mktemp "${TMPDIR:-/tmp}/vxpu-go-test.XXXXXX")"

  if ! (cd "${REPO_ROOT}/vxpu" && go test -v -count=1 -run "${run_regex}" "${pkg}") > "${out_file}" 2>&1; then
    cat "${out_file}"
    rm -f "${out_file}"
    echo "Error: go test -run '${run_regex}' ${pkg} did not pass" >&2
    return 1
  fi
  cat "${out_file}"

  local pass_name
  for pass_name in "$@"; do
    if ! grep -F -q -e "--- PASS: ${pass_name} (" "${out_file}"; then
      rm -f "${out_file}"
      echo "Error: ${pass_name} skipped or did not pass" >&2
      return 1
    fi
  done
  rm -f "${out_file}"
}
