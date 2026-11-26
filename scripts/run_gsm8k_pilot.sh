#!/usr/bin/env bash
# Sequential configurations on one GPU; rerun the same command to resume.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_root}"
source "${project_root}/setup_env.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
experiment_args=("$@")
config="${project_root}/configs/pilot/gsm8k.json"
for ((index=0; index<${#experiment_args[@]}; index++)); do
    case "${experiment_args[index]}" in
        --config)
            if ((index + 1 >= ${#experiment_args[@]})); then
                echo "--config requires a file path" >&2
                exit 2
            fi
            config="${experiment_args[index+1]}"
            index=$((index + 1))
            ;;
        --config=*) config="${experiment_args[index]#--config=}" ;;
    esac
done
python scripts/prepare_experiment_data.py --config "${config}"
exec python -u scripts/run_gsm8k_experiment.py "$@"
