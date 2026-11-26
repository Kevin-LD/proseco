#!/usr/bin/env bash
# Minimal environment for the course project's frozen LLaDA/GSM8K experiments.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
env_prefix="${project_root}/envs/proseco"
conda_manager="${CONDA_EXE:-/inspire/hdd/global_user/ky26466/.tools/miniconda3/bin/conda}"
export CONDA_PKGS_DIRS="${project_root}/.cache/conda-pkgs"
export PIP_CACHE_DIR="${project_root}/.cache/pip"
export PIP_CONFIG_FILE=/dev/null
export PIP_INDEX_URL="${PROSECO_PIP_INDEX_URL:-http://nexus.sii.shaipower.online/repository/pypi/simple/}"
export PIP_EXTRA_INDEX_URL=""
export PIP_TRUSTED_HOST="${PROSECO_PIP_TRUSTED_HOST:-nexus.sii.shaipower.online}"
export PIP_DEFAULT_TIMEOUT=120
mkdir -p "${project_root}/outputs" "${project_root}/third_party"
if [[ ! -x "${env_prefix}/bin/python" ]]; then
    "${conda_manager}" create -y --prefix "${env_prefix}" --override-channels \
        -c http://nexus.sii.shaipower.online/repository/anaconda/pkgs/main \
        python=3.12.3 pip
fi
pip_options=()
if [[ -n "${PROSECO_WHEELHOUSE:-}" ]]; then
    pip_options+=(--find-links "${PROSECO_WHEELHOUSE}")
fi
"${env_prefix}/bin/python" -m pip install "${pip_options[@]}" -r "${project_root}/requirements-llada.txt"
nemo_source="${project_root}/third_party/nemo-skills"
nemo_revision=da85a881d972e6fec847b90cf553a0bf9bf10638
if [[ ! -d "${nemo_source}/.git" ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/NVIDIA-NeMo/Skills.git "${nemo_source}"
    git -C "${nemo_source}" checkout --detach "${nemo_revision}"
fi
if [[ "$(git -C "${nemo_source}" rev-parse HEAD)" != "${nemo_revision}" ]]; then
    echo "Unexpected NeMo Skills revision in ${nemo_source}" >&2
    exit 1
fi
# Use the pinned source directly; its full package metadata includes unrelated
# cluster orchestration and benchmark dependencies. GSM8K deps are listed above.
"${env_prefix}/bin/python" - "${nemo_source}" <<'PY'
from pathlib import Path
import sys
import sysconfig
Path(sysconfig.get_paths()['purelib'], 'proseco_nemo_skills.pth').write_text(sys.argv[1] + '\n')
PY
"${env_prefix}/bin/python" -m pip check
"${env_prefix}/bin/python" -m pip freeze > "${project_root}/outputs/requirements-llada-lock.txt"
echo "LLaDA environment ready: ${env_prefix}"
echo "Activate with: source ${project_root}/setup_env.sh"
