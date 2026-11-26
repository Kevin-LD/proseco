#!/usr/bin/env bash
# Run the two new baselines on one GPU, then compare all five configurations.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_root}"
bash scripts/run_gsm8k_pilot.sh \
  --config configs/eval/gsm8k_platinum_200_baselines.json \
  --output-dir outputs/gsm8k_platinum_test_200_baselines
source "${project_root}/setup_env.sh"
python scripts/analyze_gsm8k_results.py \
  --input-dirs outputs/gsm8k_platinum_test_200_rescore_v2 outputs/gsm8k_platinum_test_200_baselines \
  --output-dir outputs/gsm8k_platinum_test_200_comparison
