#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${ABLATION_PYTHON:-python}"
gpu_id="${1:-${ABLATION_GPU_ID:-}}"
seeds=(42 2024 3407)

cd "${script_dir}"
for seed in "${seeds[@]}"; do
    command_args=(train.py --config ct_dataset --seed "${seed}")
    if [[ -n "${gpu_id}" ]]; then
        command_args+=(--gpu "${gpu_id}")
    fi
    echo "Starting Ours (EMA on) stability run with seed=${seed}${gpu_id:+ on GPU ${gpu_id}}"
    "${python_bin}" "${command_args[@]}"
done

echo "Ours stability seeds 42, 2024, and 3407 completed."
