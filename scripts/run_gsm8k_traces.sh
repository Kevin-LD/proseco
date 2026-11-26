#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_root}"
source "${project_root}/setup_env.sh"
python scripts/prepare_gsm8k_trace_cases.py
exec python -u scripts/run_gsm8k_traces.py "$@"
