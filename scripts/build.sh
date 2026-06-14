#!/bin/bash
set -euo pipefail

install_eval_extras="${INSTALL_EVAL_EXTRAS:-true}"
install_extra="${INSTALL_EXTRA:-reap}"
if [[ "${install_eval_extras}" != "true" ]]; then
  install_extra="none"
fi

python_bin="${PYTHON:-}"
if [[ -z "${python_bin}" ]]; then
  if command -v python3.12 >/dev/null 2>&1; then
    python_bin="python3.12"
  else
    python_bin="python"
  fi
fi

check_python() {
  local context="$1"
  local executable="$2"

  "${executable}" - "${install_eval_extras}" "${context}" <<'PY'
import sys

install_eval_extras = sys.argv[1].lower() == "true"
context = sys.argv[2]

if sys.version_info < (3, 12):
    raise SystemExit(f"{context} Python >= 3.12 is required")
PY
}

check_python "Selected" "${python_bin}"

if [[ -x ".venv/bin/python" ]]; then
  check_python "Existing .venv" ".venv/bin/python"
else
  "${python_bin}" -m venv .venv
fi

. .venv/bin/activate
check_python "Active .venv" "python"

python -m pip install --upgrade pip 'setuptools>=77,<80' wheel hatchling editables packaging ninja pdm-backend cython

has_python_project() {
  [[ -f "$1/pyproject.toml" || -f "$1/setup.py" || -f "$1/setup.cfg" ]]
}

is_empty_dir() {
  [[ -d "$1" ]] && [[ -z "$(find "$1" -mindepth 1 -maxdepth 1 -print -quit)" ]]
}

can_use_git_submodules() {
  git rev-parse --is-inside-work-tree >/dev/null 2>&1 && [[ -f ".gitmodules" ]]
}

path_is_git_submodule() {
  local path="$1"

  if ! can_use_git_submodules; then
    return 1
  fi

  git config --file .gitmodules --get-regexp '^submodule\\..*\\.path$' 2>/dev/null \
    | awk '{print $2}' \
    | grep -Fx -- "${path}" >/dev/null
}

try_update_git_submodule() {
  local path="$1"

  if ! path_is_git_submodule "${path}"; then
    return 1
  fi

  echo "Initializing git submodule ${path}"
  git submodule update --init --recursive -- "${path}"
}

third_party_repo_url() {
  local key="$1"
  case "${key}" in
    evalplus)
      echo "${THIRD_PARTY_EVALPLUS_REPO:-https://github.com/mklasby/evalplus.git}"
      ;;
    livecodebench)
      echo "${THIRD_PARTY_LIVECODEBENCH_REPO:-https://github.com/mklasby/LiveCodeBench.git}"
      ;;
    helm)
      echo "${THIRD_PARTY_HELM_REPO:-https://github.com/mklasby/helm.git}"
      ;;
    evalscope)
      echo "${THIRD_PARTY_EVALSCOPE_REPO:-https://github.com/mklasby/evalscope.git}"
      ;;
    *)
      echo "Unknown third-party source key: ${key}" >&2
      return 2
      ;;
  esac
}

third_party_ref() {
  local key="$1"
  case "${key}" in
    evalplus)
      echo "${THIRD_PARTY_EVALPLUS_REF:-}"
      ;;
    livecodebench)
      echo "${THIRD_PARTY_LIVECODEBENCH_REF:-}"
      ;;
    helm)
      echo "${THIRD_PARTY_HELM_REF:-}"
      ;;
    evalscope)
      echo "${THIRD_PARTY_EVALSCOPE_REF:-}"
      ;;
    *)
      echo "Unknown third-party source key: ${key}" >&2
      return 2
      ;;
  esac
}

clone_third_party_source() {
  local path="$1"
  local key="$2"
  local repo_url
  local repo_ref

  repo_url="$(third_party_repo_url "${key}")"
  repo_ref="$(third_party_ref "${key}")"

  if try_update_git_submodule "${path}"; then
    return
  fi

  if [[ -e "${path}" ]] && ! is_empty_dir "${path}"; then
    echo "Cannot clone ${key}: ${path} exists but is not a usable Python project." >&2
    echo "Remove or repair ${path}, then rerun scripts/build.sh." >&2
    exit 1
  fi

  if ! command -v git >/dev/null 2>&1; then
    echo "git is required to fetch missing third-party source ${key}." >&2
    exit 1
  fi

  rm -rf "${path}"
  mkdir -p "$(dirname "${path}")"
  echo "Cloning ${key} from ${repo_url} into ${path}"
  if [[ -n "${repo_ref}" ]]; then
    git clone "${repo_url}" "${path}"
    git -C "${path}" checkout "${repo_ref}"
  else
    git clone --depth 1 "${repo_url}" "${path}"
  fi

  if [[ "${STRIP_THIRD_PARTY_GIT:-false}" == "true" ]]; then
    rm -rf "${path}/.git"
  fi
}

ensure_third_party_source() {
  local path="$1"
  local key="$2"
  local check_file="${3:-}"

  if [[ -n "${check_file}" ]]; then
    if [[ -f "${check_file}" ]]; then
      return
    fi
  elif has_python_project "${path}"; then
    return
  fi

  clone_third_party_source "${path}" "${key}"

  if [[ -n "${check_file}" ]]; then
    if [[ ! -f "${check_file}" ]]; then
      echo "Fetched ${path}, but expected file is missing: ${check_file}" >&2
      exit 1
    fi
  elif ! has_python_project "${path}"; then
    echo "Fetched ${path}, but it does not contain a Python project." >&2
    exit 1
  fi
}

python_needs_evalscope_overlay() {
  python - <<'PY'
import sys

raise SystemExit(0 if sys.version_info >= (3, 13) else 1)
PY
}

write_source_overlay() {
  local source_path="$1"
  local overlay_name="$2"

  python - "${source_path}" "${overlay_name}" <<'PY'
from pathlib import Path
import site
import sys
import sysconfig

source = Path(sys.argv[1]).resolve()
overlay_name = sys.argv[2]

if not source.exists():
    raise SystemExit(f"Source overlay path does not exist: {source}")

site_dirs = []
purelib = sysconfig.get_paths().get("purelib")
if purelib:
    site_dirs.append(Path(purelib))
site_dirs.extend(Path(path) for path in site.getsitepackages())

target_dir = next((path for path in site_dirs if path.exists()), None)
if target_dir is None:
    raise SystemExit("Could not find an active site-packages directory")

target = target_dir / f"{overlay_name}.pth"
line = (
    "import sys; "
    f"p={str(source)!r}; "
    "sys.path.remove(p) if p in sys.path else None; "
    "sys.path.insert(0, p)"
)
target.write_text(line + "\n", encoding="utf-8")
print(f"Installed source overlay: {target} -> {source}")
PY
}

install_third_party_sources() {
  if [[ "${INSTALL_THIRD_PARTY:-true}" != "true" ]]; then
    echo "Skipping local third-party editable installs."
    return
  fi

  local required_paths=(
    "third-party/evalplus"
    "third-party/LiveCodeBench"
    "third-party/helm"
  )
  local required_keys=(
    "evalplus"
    "livecodebench"
    "helm"
  )
  local evalscope_path="third-party/evalscope"
  local evalscope_overlay=false

  if python_needs_evalscope_overlay; then
    evalscope_overlay=true
  else
    required_paths+=("${evalscope_path}")
    required_keys+=("evalscope")
  fi

  local i
  for i in "${!required_paths[@]}"; do
    ensure_third_party_source "${required_paths[$i]}" "${required_keys[$i]}"
  done
  if [[ "${evalscope_overlay}" == "true" ]]; then
    ensure_third_party_source \
      "${evalscope_path}" \
      "evalscope" \
      "${evalscope_path}/evalscope/version.py"
  fi

  local path
  for path in "${required_paths[@]}"; do
    if ! has_python_project "${path}"; then
      echo "Third-party source ${path} does not contain a Python project." >&2
      exit 1
    fi
  done
  if [[ "${evalscope_overlay}" == "true" && ! -f "${evalscope_path}/evalscope/version.py" ]]; then
    echo "Third-party source ${evalscope_path} does not contain evalscope sources." >&2
    exit 1
  fi

  local pip_args=(--no-deps --constraint "${eval_constraints}")
  for path in "${required_paths[@]}"; do
    pip_args+=(--editable "${path}")
  done

  echo "Installing local third-party packages editable: ${required_paths[*]}"
  python -m pip install "${pip_args[@]}"

  if [[ "${evalscope_overlay}" == "true" ]]; then
    echo "Using local evalscope source overlay on Python 3.13; editable build metadata is not compatible with this interpreter."
    write_source_overlay "${evalscope_path}" "dev_emoe_evalscope_overlay"
  fi
}

if [[ "${CHECK_REAP_DEPS:-true}" == "true" ]]; then
  python scripts/check_reap_dependencies.py --warn-only
fi

python -m pip install --editable .

if [[ "${install_extra}" != "none" ]]; then
  case "${install_extra}" in
    eval|reap)
      ;;
    *)
      echo "Unknown INSTALL_EXTRA='${install_extra}'. Expected eval, reap, or none." >&2
      exit 2
      ;;
  esac

  read -r torch_pin vllm_pin < <(python - <<'PY'
import sys

if sys.version_info >= (3, 13):
    print("torch==2.8.0 vllm==0.10.2")
else:
    print("torch==2.7.1 vllm==0.10.0")
PY
)

  echo "Installing ${install_extra} extra with ${torch_pin}, transformers==5.0.0, ${vllm_pin}"

  eval_constraints="$(mktemp)"
  printf "%s\n" \
    "${torch_pin}" \
    "transformers==5.0.0" \
    "${vllm_pin}" \
    > "${eval_constraints}"
  trap 'rm -f "${eval_constraints}"' EXIT

  install_third_party_sources

  VLLM_USE_PRECOMPILED="${VLLM_USE_PRECOMPILED:-1}" \
    python -m pip install \
      --no-build-isolation \
      --constraint "${eval_constraints}" \
      --editable ".[${install_extra}]"

  echo "Re-applying local third-party package sources after installing ${install_extra} extra."
  install_third_party_sources
fi

if [[ "${INSTALL_FLASH_ATTN:-false}" == "true" ]]; then
  python -m pip install --no-build-isolation --editable '.[flash]'
fi

python - <<'PY'
import importlib

modules = ["accelerate", "datasets", "torch", "transformers"]
for module in modules:
    importlib.import_module(module)

print("Verified core pruning imports:", ", ".join(modules))
PY

if [[ "${install_extra}" != "none" ]]; then
  python - <<'PY'
import importlib.util

modules = ["evalplus", "evalscope", "helm", "lcb_runner", "lm_eval", "vllm"]
missing = [module for module in modules if importlib.util.find_spec(module) is None]
if missing:
    raise SystemExit(f"Missing eval imports after install: {', '.join(missing)}")

print("Verified eval imports:", ", ".join(modules))
PY
fi

echo "Environment ready. Activate it with: source .venv/bin/activate"
