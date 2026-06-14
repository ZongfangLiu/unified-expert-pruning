#!/bin/bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-${PYTHON:-}}"
if [[ -z "${PYTHON_BIN}" ]]; then
    if [[ -x ".venv/bin/python" ]]; then
        PYTHON_BIN=".venv/bin/python"
    else
        PYTHON_BIN="python"
    fi
fi
if [[ "${PYTHON_BIN}" == */* ]]; then
    PYTHON_BIN_DIR="$(cd "$(dirname "${PYTHON_BIN}")" && pwd)"
    export PATH="${PYTHON_BIN_DIR}:${PATH}"
fi

export CUDA_VISIBLE_DEVICES=${1}
FIRST_DEVICE=$(echo "$1" | cut -d',' -f1)
port=$((8100 + FIRST_DEVICE))

model_name=${2:-"Qwen/Qwen3-30B-A3B-Instruct-2507"}
criterion=${3:-"msan"}
compression_ratio=${4:-0.25}
seed=${5:-42}
dataset_name=${6:-"allenai/c4"}
num_samples=${7:-128}

run_lm_eval=${8:-true}
run_evalplus=${9:-false}
run_livecodebench=${10:-false}
run_math=${11:-false}
run_wildbench=${12:-false}
use_server=${13:-true}

extra_prune_args=()
if (( $# > 13 )); then
    for arg in "${@:14}"; do
        extra_prune_args+=( "${arg}" )
    done
fi

method_slug=$(PYTHONPATH=src "$PYTHON_BIN" - "$criterion" "${extra_prune_args[@]}" <<'PY'
import sys

from args import PruneArgs
from scoring import prune_method_slug


def parse_value(current, raw):
    if isinstance(current, bool):
        return raw.lower() == "true"
    if isinstance(current, int) and not isinstance(current, bool):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    return raw


prune_method = sys.argv[1]
extra_args = sys.argv[2:]
prune_args = PruneArgs(prune_method=prune_method)

i = 0
while i < len(extra_args):
    arg = extra_args[i]
    if not arg.startswith("--"):
        i += 1
        continue
    option = arg[2:].replace("-", "_")
    if "=" in option:
        key, value = option.split("=", 1)
    else:
        key = option
        i += 1
        if i >= len(extra_args):
            raise SystemExit(f"Missing value for extra prune arg {arg}")
        value = extra_args[i]
    if hasattr(prune_args, key):
        current = getattr(prune_args, key)
        setattr(prune_args, key, parse_value(current, value))
    i += 1

prune_args.__post_init__()
print(prune_method_slug(prune_args))
PY
)

compression_ratio_fmt=$(printf "%.3f" "${compression_ratio}")
results_subdir="samples_${num_samples}"
artifacts_root="artifacts/unified"
server_log_file_name="unified-cli-${FIRST_DEVICE}.log"

echo "Running one-shot MoE expert pruning with criterion: ${criterion}"
echo "Model: ${model_name}"
echo "Calibration dataset: ${dataset_name}"
echo "Samples: ${num_samples}, pruning ratio: ${compression_ratio_fmt}, seed: ${seed}"
echo "Artifact slug: ${method_slug}"

if [[ "${UNIFIED_CLI_DRY_RUN:-false}" == "true" ]]; then
    echo "Dry run requested; exiting before pruning."
    exit 0
fi

dataset_args=(--dataset-name "${dataset_name}")

short_model_name=$(echo "$model_name" | awk -F/ '{print $NF}')
short_dataset_name=$(DATASET_NAME="${dataset_name}" "$PYTHON_BIN" - <<'PY'
import os
import re

dataset_name = os.environ["DATASET_NAME"].split("/")[-1]
print(re.sub(r"[^\w\-_.]", "_", dataset_name))
PY
)

build_pruned_model_dir_name() {
    local slug="$1"
    local dir_name="${slug}-seed_${seed}"
    if [[ "${num_samples}" != "1024" ]]; then
        dir_name="${dir_name}_sample${num_samples}"
    fi
    dir_name="${dir_name}-${compression_ratio_fmt}"
    echo "${dir_name}"
}

build_observer_file_name() {
    local slug="$1"
    echo "observations_${num_samples}_${slug}-seed_${seed}.pt"
}

canonical_pruned_model_dir_name="$(build_pruned_model_dir_name "${method_slug}")"
canonical_output_file_name="$(build_observer_file_name "${method_slug}")"

model_dir="${artifacts_root}/${short_model_name}/${short_dataset_name}/${results_subdir}/pruned_models/${canonical_pruned_model_dir_name}"
observer_file="${artifacts_root}/${short_model_name}/${short_dataset_name}/${results_subdir}/all/${canonical_output_file_name}"

selected_model_dir="${model_dir}"
selected_output_file_name="${canonical_output_file_name}"

if [[ -d "${model_dir}" ]] && compgen -G "${model_dir}/*.safetensors" >/dev/null; then
    echo "Pruned model already exists at ${model_dir}; evaluating it."
else
    if [[ -f "${observer_file}" ]]; then
        echo "Observer data already exists at ${observer_file}; reusing it."
    fi

    env UNIFIED_PRUNING_DATASETS_LOCAL_ONLY="${UNIFIED_PRUNING_DATASETS_LOCAL_ONLY:-true}" "$PYTHON_BIN" src/prune.py \
        --model-name "$model_name" \
        "${dataset_args[@]}" \
        --compression-ratio "$compression_ratio" \
        --prune-method "$criterion" \
        --profile false \
        --vllm_port "$port" \
        --server-log-file-name "$server_log_file_name" \
        --do-eval false \
        --seed "$seed" \
        --artifacts_root "$artifacts_root" \
        --results_subdir "$results_subdir" \
        --output_file_name "$selected_output_file_name" \
        --samples_per_category "$num_samples" \
        "${extra_prune_args[@]}"
fi

echo "Evaluating model: ${selected_model_dir}"
bash experiments/eval.sh \
    "$selected_model_dir" \
    "$seed" \
    "$port" \
    "$server_log_file_name" \
    ${run_lm_eval} \
    ${run_evalplus} \
    ${run_livecodebench} \
    ${run_math} \
    ${run_wildbench} \
    false \
    0 \
    false \
    "" \
    ${use_server}

echo "Finished evaluating model: ${selected_model_dir}"
