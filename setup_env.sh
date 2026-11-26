#!/bin/bash

# Shell script to set environment variables when running code in this repository.
# Usage:
#     source setup_env.sh

# Use the script location so activation also works outside the repo root.
_proseco_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_proseco_prefix="${_proseco_root}/envs/proseco"
_proseco_conda="${CONDA_EXE:-/inspire/hdd/global_user/ky26466/.tools/miniconda3/bin/conda}"
if [[ ! -x "${_proseco_conda}" ]]; then
  echo "Conda executable not found: ${_proseco_conda}" >&2
  return 1
fi
if [[ ! -d "${_proseco_prefix}/conda-meta" ]]; then
  echo "Environment missing: ${_proseco_prefix}. Run ${_proseco_root}/create_env.sh first." >&2
  return 1
fi
_proseco_hook="$("${_proseco_conda}" shell.bash hook)" || return 1
eval "${_proseco_hook}" || return 1
conda activate "${_proseco_prefix}" || return 1

# Setup HF cache
# shellcheck disable=SC1091
export HF_HOME="${_proseco_root}/.hf_cache"
echo "HuggingFace cache set to '${HF_HOME}'."

# Add root directory to PYTHONPATH to enable module imports
export PYTHONPATH="${_proseco_root}:${_proseco_root}/guidance_eval:${HF_HOME}/modules${PYTHONPATH:+:${PYTHONPATH}}"
unset _proseco_root _proseco_prefix _proseco_conda _proseco_hook

