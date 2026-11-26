# Learn from Your Mistakes: Self-Correcting Masked Diffusion Models

[![arXiv](https://img.shields.io/badge/arXiv-2602.11590-red.svg)](https://arxiv.org/abs/2602.11590)
[![deploy](https://img.shields.io/badge/Blog%20%20-8A2BE2)](https://proseco-discrete-diffusion.github.io/)
[![deploy](https://img.shields.io/badge/Huggingface%20-ProSeCo%20-blue)](https://huggingface.co/collections/kuleshov-group/proseco)

<p align="center">
    <img src="https://proseco-discrete-diffusion.github.io/static/demo/generation92.gif" alt="graphical abstract" width="450"/>
</p>

This repository contains code for reproducing experiments in the paper [Learn from Your Mistakes: Self-Correcting Masked Diffusion Models](https://arxiv.org/abs/2602.11590)

We also share [trained models](https://huggingface.co/collections/kuleshov-group/proseco) on HuggingFace 🤗 and support intergration with these models.
See the "[Using HuggingFace Models" section](#using-huggingface-models) below.

## Code Organization
<a name="code-organization"></a>
1. ```main.py```: Routines for training (language models and classifiers)
2. ```noise_schedule.py```: Noise schedules
3. ```diffusion.py```: Forward/reverse diffusion
    - Absorbing state / uniform noise diffusion
    - AR
4. ```dataloader.py```: Dataloaders
5. ```utils.py```: LR scheduler, logging, `fsspec` handling
6. ```models/```: Denoising network architectures.
7. ```configs/```: Config files for datasets/denoising networks/noise schedules/LR schedules
8. ```scripts/```: Shell scripts for training/evaluation
9. ```guidance_eval/```: Guidance evaluation scripts
10. ```llada/```: Code to reproduce evaluation of LLaDA SFT models


### ProSeCo Training
<a name="training"></a>
To enable ProSeCo training, set the `corrector_training` flag in
[`config.yaml`](configs/config.yaml) to `True`.

Additional parameters that can be tuned include the following:
```yaml
corrector_training: True #
use_weighted_corrector_loss: True  # Whether to apply the αt' / 1 - αt weight to corrector loss
use_model_outputs_as_corrector_input: False  # Whether to pass denoiser outputs at all positions, or just masked ones
use_argmax_for_corrector: True   # Whether to use argmax sampling to create corrector inputs 
corrector_training_start_step: 0  # What (global) step to start applying corrector loss
mdlm_loss_weight: 1.0  # Additional optional weighting for MDLM loss
corrector_loss_weight: 1.0  # Additional optional weighting for corrector loss
corrector_loss_errors_upweighted: False  # Whether to prioritize mistakes in corrector loss (see Appendix C.3 for details)
```

### ProSeCo Sampling
<a name="inference"></a>
Below we detail the parameters one can use when applying corrector steps during
inference.
These parameters can be found under `sampling` in [`config.yaml`](configs/config.yaml):
```yaml
corrector_prior_is_argmax: True  # Use argmax from denoiser as corrector input
corrector_sampling: 'argmax'  # Sampling scheme for corrector steps
corrector_every_n_steps: 1  # Frequency for applying corrector loops
corrector_steps: 0  # Max number of corrector steps per loop
corrector_start_iter: 0  # Can be used to delay when corrector steps are eligible to start
corrector_top_k: 0  # Used in conjunction with `select_top_k` strategy for corrector sampling
```

### LLaDA experiments
<a name="llada"></a>
We also provide code for reproducing the evaluations with our LLaDA-SFT model in the
[llada](./llada) directory.
See the [README](./llada/README.md) file there for more details, and download the model
from [HuggingFace](https://huggingface.co/collections/kuleshov-group/proseco).

## Getting started in this repository
<a name="getting-started"></a>

To get started, create a conda environment containing the required dependencies.

```bash
./create_env.sh             # LLaDA inference + GSM8K evaluation
source setup_env.sh
```

The environment is created at `envs/proseco` inside this repository on the shared
filesystem. The scripts use `CONDA_EXE` if set, otherwise
`/inspire/hdd/global_user/ky26466/.tools/miniconda3/bin/conda`.
You can source `setup_env.sh` by absolute path from any working directory.
The default installer uses PyTorch's bundled CUDA 12.8 runtime and the pinned
NeMo Skills source under `third_party/nemo-skills` for GSM8K. It does not install
the unrelated benchmark and cluster orchestration dependencies of the full NeMo
Skills package. Use `./create_env.sh full` for the original broad environment,
including CUDA extension builds for the other experiment branches.

Download the frozen model and the tokenizer used by the evaluation scripts:

```bash
python scripts/download_hf_snapshot.py \
  --repo kuleshov-group/proseco-llada-sft \
  --revision 09fdbc3528366b29127aa91fdf695dc779011b0a \
  --destination models/pretrained/proseco-llada-sft --range-workers 4
python scripts/download_hf_snapshot.py \
  --repo GSAI-ML/LLaDA-8B-Instruct \
  --revision 08b83a6feb34df1a6011b80c3c00c7563e963b07 \
  --tokenizer-only --destination models/pretrained/llada-instruct-tokenizer
```

Downloads default to HF-mirror, resume existing progress, and verify file hashes.
The selected revisions are recorded in each directory's `download_manifest.json`.
After preparation, the following checks run fully offline:

```bash
python scripts/check_llada_setup.py                # CPU: tiny model + sampler + math grader
CUDA_VISIBLE_DEVICES=0 python scripts/check_llada_setup.py --device cuda  # GPU: real 8B weights
```

The GPU check generates short smoke-test outputs, not benchmark results. Full
inference should use the local model and tokenizer directories above; set
`HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` in the offline GPU container.

### Single-GPU GSM8K pilot

Run from the repository root in the GPU container:

```bash
bash scripts/run_gsm8k_pilot.sh
```

This freezes 20 training examples and runs the three configurations in
`configs/pilot/gsm8k.json` sequentially on `cuda:0`, loading the model once.
The configurations are no correction with 256 or 320 predictor passes, and
periodic correction with up to 256 predictor + 64 corrector passes. Each uses
1024 generation slots, 32-token blocks, greedy decoding and the original EOS
stopping rule. One full-generation warmup per configuration is excluded from
measurements. Generation timing synchronizes CUDA and excludes formatting,
tokenization, decoding, scoring and disk writes. Scoring uses the text before
the first EOS and the pinned NeMo Skills math evaluator.

Rerun the same command to resume. Each configuration saves generated responses
before scoring; already generated examples are reused. A changed model, code,
dataset or configuration requires a new `--output-dir`. To run just one
configuration, append `--configs no_correction_256`.

Results are in `outputs/gsm8k_pilot/`: per-configuration `run_manifest.json`,
`generations.jsonl`, `results.jsonl` and warmup records; aggregate `summary.csv`,
`summary.json`, `paired_comparisons.csv`, `accuracy_vs_nfe.png` / `.svg`, and
`review_candidates.txt`. The review file contains automatically selected final
responses for manual inspection, not token-level correction trajectories.
The fixed subset and source IDs are in `data/experiments/gsm8k_pilot/`.

CPU validation and report regeneration:

```bash
source setup_env.sh
python scripts/run_gsm8k_experiment.py --preflight
python -m unittest discover -s tests -v
python scripts/analyze_gsm8k_results.py --output-dir outputs/gsm8k_pilot
```

### Early / Late correction timing

Run the same frozen 20 training examples with three correction schedules:

```bash
bash scripts/run_gsm8k_pilot.sh \
  --config configs/pilot/gsm8k_early_late.json \
  --output-dir outputs/gsm8k_early_late
```

All three use eight predictor steps per block and one corrector forward at each
of two slots: Periodic at steps 4 and 8, Early at 1 and 2, and Late at 7 and 8.
The correction runs after predictor logits are computed and before the current
tokens are committed. Maximum NFE is 256 predictor + 64 corrector for each
schedule; the original block-boundary EOS stopping rule remains enabled.

This command reruns Periodic alongside Early and Late on the current code version,
using a separate output directory from the first pilot. Rerun the same command
to resume. Reports include all three pairwise comparisons and responses selected
for reviewing Early/Late against Periodic. Sampling defaults to Periodic when
`corrector_schedule` is omitted. Early/Late require `threshold=None` because
their slots refer to a fixed number of predictor steps in each block.

CPU preflight:

```bash
python scripts/run_gsm8k_experiment.py \
  --config configs/pilot/gsm8k_early_late.json \
  --output-dir outputs/gsm8k_early_late --preflight
```

### Frozen 100-question GSM8K test evaluation

After the development runs, evaluate the same three schedules on 100 fixed test
examples. Generation, prompts, grading and warmup settings remain those of the
Early/Late development configuration:

```bash
bash scripts/run_gsm8k_pilot.sh \
  --config configs/eval/gsm8k_100.json \
  --output-dir outputs/gsm8k_test_100
```

The launcher prepares the subset using the selected config, then runs Periodic,
Early and Late sequentially on one GPU. Test IDs are selected once with seed 42
from the local GSM8K test split and stored in
`data/experiments/gsm8k_test_100/test.jsonl` with a provenance manifest.
The runner verifies the split, count, seed, checksums and original source rows.
The existing pilot configs continue to select their 20 training examples.

Results, paired bootstrap intervals, plots and review candidates are saved in
`outputs/gsm8k_test_100/`. Rerun the same command to resume. CPU preflight uses
the same command with `--preflight` appended. Regenerate the report with:

```bash
python scripts/analyze_gsm8k_results.py --output-dir outputs/gsm8k_test_100
```

### GSM8K-Platinum source data

Download and prepare the fixed public cleaned version offline:

```bash
python scripts/download_hf_snapshot.py --repo-type dataset \
  --repo madrylab/gsm8k-platinum \
  --revision e762492455a1cf7967de89f05b6bef72fc713b66 \
  --destination data/datasets/gsm8k_platinum
python scripts/prepare_gsm8k_platinum.py
```

The snapshot includes the original Parquet file and dataset card. Prepared JSONL,
checksums, cleaning status counts, original GSM8K IDs and the existing 100-question
alignment are in `data/datasets/gsm8k_platinum/prepared/`. Alignment uses exact
question text and the published cleaning decisions, independently of model
outcomes. This preparation does not change existing experiment scores or select
a new evaluation subset. The dataset card describes the `consensus`, `verified`
and `revised` cleaning statuses.

### CPU reevaluation of the existing responses

```bash
source setup_env.sh
python scripts/rescore_gsm8k_platinum.py
```

This reuses all three completed 100-question runs, applies Platinum's published
retention and label corrections, and regrades the same 89 retained questions
with the original NeMo Skills math evaluator. No model is loaded. The command
validates source hashes, exact question matches, grader versions and the alignment
before scoring. Original responses, token IDs, NFEs and generation timings are
preserved; new CPU grading time is recorded separately from original grading time.
Rerun the command to reuse completed scores. Source or grader changes require a
new `--output-dir`.

Artifacts in `outputs/gsm8k_platinum_rescore89/` include the usual summary, paired
comparisons and plots, plus `before_after.csv` (original 100, retained 89 with old
labels, retained 89 with Platinum labels), `evaluation_subset.jsonl`, input
provenance and `grading_review_candidates.jsonl`. Review candidates are automatic
failures for later inspection, not confirmed grading errors. This is a
retrospective sensitivity analysis of historical generations, not a newly sampled
independent test. Equivalent-expression grading limitations remain unchanged.

### Unseen 200-question Platinum evaluation with dual scoring

```bash
bash scripts/run_gsm8k_pilot.sh \
  --config configs/eval/gsm8k_platinum_200.json \
  --output-dir outputs/gsm8k_platinum_test_200
```

The frozen seed-42 selection draws 200 questions from the 1,120 Platinum items
whose original IDs were not in the previous 100-question run. The subset is
stored in `data/experiments/gsm8k_platinum_test_200/`; its manifest records the
Platinum revision, source/exclusion checksums, eligible pool size and both ID
systems. Preparation and preflight verify the selection again on each run.
Append `--preflight` to the command for CPU-only validation.

The three generation configurations are identical to the earlier schedule
comparison. Only this new config enables `numeric_equivalence_v1`. Its primary
score parses the last balanced `\boxed{}` as exact rational arithmetic, supporting
fractions, decimals, scientific notation, arithmetic and recognized units/currency
labels. Equality and approximation chains must contain exactly equal values;
there is no rounding tolerance or unit conversion. Malformed boxes, unsupported
expressions, conflicting numbers and answers appearing only in the reasoning
are rejected. Parsing does not use the gold answer. The original NeMo score is
also retained as `legacy_symbolic_correct`, including when it accepts an expression
that the conservative numeric parser rejects. Older configs keep the original
grading protocol.

`summary.csv` reports both accuracies and parse failures. `paired_comparisons.csv`
uses the numeric score; `paired_comparisons_legacy.csv` uses the original evaluator.
`scoring_disagreements.jsonl` contains all differing verdicts for inspection.
The run manifest fingerprints the scoring code and policy. Generation time is
measured separately from both scoring passes. One GPU runs 600 measured
generations plus one warmup per configuration; the same command resumes safely.

Preparation audit: `outputs/gsm8k-platinum200-data-audit.json` records checks of
638 annotated reference calculations and independent interpretation spot checks
on 20 systematically selected questions, completed before generation.

### Platinum 200: scoring v2 and no-correction baselines

Scoring v2 adds `mm`, `millimeter(s)` and `millimetre(s)` to the recognized
unit labels. Scoring v1 is preserved in `scripts/gsm8k_scoring_v1.py`; the runner
still accepts both version names. Malformed LaTeX keeps the previous rejection
policy. Original NeMo scores are retained separately in both versions.

Regrade the existing 600 responses on CPU (no model loading):

```bash
source setup_env.sh
python scripts/rescore_gsm8k_results.py \
  --source-dir outputs/gsm8k_platinum_test_200 \
  --output-dir outputs/gsm8k_platinum_test_200_rescore_v2
```

This command requires a new output directory. It preserves the source files,
checks generation/result agreement, copies generation files byte for byte, and
retains original scores and grading times alongside v2 scores. See
`scoring_before_after.csv`, `scoring_changes.jsonl` and
`rescore_provenance.json` for changes and source hashes. Reused generation NFE
and times remain measurements from the original GPU runs.

After CPU reevaluation, run the new baselines on one GPU:

```bash
bash scripts/run_gsm8k_platinum_baselines.sh
```

The wrapper runs `configs/eval/gsm8k_platinum_200_baselines.json` on the same
frozen 200 questions: `no_correction_256` uses 256 predictor calls and no
corrector; `no_correction_320` uses 320 predictor calls and no corrector. The
latter matches Periodic's maximum total NFE. All methods retain block-boundary
EOS stopping, so actual NFE may differ. There are 400 measured generations plus
one warmup per configuration. Repeating the wrapper resumes the baseline runs.

Baseline results are stored in `outputs/gsm8k_platinum_test_200_baselines`.
After both finish, the wrapper automatically produces the five-method report in
`outputs/gsm8k_platinum_test_200_comparison`. To rerun just the CPU comparison:

```bash
python scripts/analyze_gsm8k_results.py \
  --input-dirs outputs/gsm8k_platinum_test_200_rescore_v2 \
               outputs/gsm8k_platinum_test_200_baselines \
  --output-dir outputs/gsm8k_platinum_test_200_comparison
```

Comparison checks dataset, IDs, gold answers, prompts, per-question seeds,
model/tokenizer, sampler code, scoring version/code and common generation
settings. It permits the runner hash to differ for the scoring-version migration;
original manifests and source file hashes are retained in
`comparison_sources.json`. Copied manifests refer to those original hashes.
Source directories are unchanged. Reports contain both scoring protocols,
paired confidence intervals and the accuracy–NFE plot. Use a new comparison
output directory if its source results change.

CPU baseline preflight:

```bash
bash scripts/run_gsm8k_pilot.sh \
  --config configs/eval/gsm8k_platinum_200_baselines.json \
  --output-dir outputs/gsm8k_platinum_test_200_baselines --preflight
```

### Platinum 12: detailed correction trajectories

Twelve cases are frozen at `data/experiments/gsm8k_platinum_trace12/` from the
completed five-method comparison. Each group contains the first three question
IDs: Periodic correct / no-correction 320 wrong with a parsed number; the reverse
with a parsed number; Periodic correct / baseline answer parsing failed; and both
wrong. This is outcome-stratified exploratory analysis, not an accuracy estimate.
All five methods rerun the same cases using their original per-question seeds,
prompts and sampler parameters (60 generations, one model load).

The cases are already prepared. Inspect or repeat CPU preflight:

```bash
bash scripts/run_gsm8k_traces.sh --preflight
```

Collect on one GPU and generate the report automatically:

```bash
bash scripts/run_gsm8k_traces.sh
```

The same command resumes completed question/method files. Existing main
experiment outputs are read only. Trace output is separate at
`outputs/gsm8k_platinum_trace12/`:

- `manifest.json`: frozen cases, code versions and original sampler hash.
- `<method>/<question>.json`: final output and detailed token states for every
  step, including each corrector's input (future filler tokens included).
- `verification.json`: full token IDs, decoded text and NFE compared to the
  original experiment, including missing or mismatching runs.
- `modification_summary.csv` and `per_question.csv`: committed rewrites,
  previous/current block rewrites, candidate changes, new commitments and EOS
  position changes. Only matching runs contribute to method totals.
- `events.jsonl`: individual positions and before/after token IDs for every step.
- `report.md`: question, reference answer, all five final responses and text
  snippets around changed positions, ready for manual review. Long trajectories
  show their first three and last three changed steps; full details remain in
  the JSON files.

Committed rewrites compare the actual sequence before/after the step at positions
already unmasked at its start. Candidate changes compare the predictor's greedy
proposal to the final corrector proposal at still-masked positions; these may
never be committed. Per-forward proposal changes are recorded separately from
actual committed rewrites. Counts include repeated edits and tokens at/after
EOS; `committed_rewrites_before_final_eos` additionally limits edits to the final
visible answer. Positions and blocks are zero-based and exclude the prompt.
Newly revealing EOS can change its first position without rewriting an existing
EOS. Final mask-to-EOS padding is not counted as a correction.

Detailed tracing is opt-in (`detailed_trace=True`), leaves logits and sampling
unchanged, and introduces CPU transfers. Use the earlier benchmark times for
performance reporting. The runner exits with an error after reporting any
reproduction mismatch; do not attribute that trajectory to the original run.
Its CPU regression tests cover model inputs, token outputs, NFE and RNG parity,
including stochastic sampling and repeated corrector forwards. GPU parity is
checked against all 60 original generations when this command is run.

Rebuild just the report on CPU:

```bash
source setup_env.sh
python scripts/analyze_gsm8k_traces.py \
  --output-dir outputs/gsm8k_platinum_trace12
```

### CPU normalization and midterm results note

Recompute the trace diagnostics and generate the midterm results note without
loading model weights or running GPU inference:

```bash
source setup_env.sh
python scripts/analyze_gsm8k_traces.py
python scripts/build_midterm_results.py
```

`outputs/gsm8k_platinum_trace12/modification_rates.csv` contains the raw counts,
correction-event counts, opportunity denominators and five percentages: candidate
change rate, committed rewrite rate, previous/current block rewrite rates, and
the fraction of changed candidates committed immediately in the same step.
`per_question.csv` also includes denominators and rates. Only actual correction
events contribute opportunities; a position counts again on every event where it
is available. Net changes and opportunities count once per event even if it has
multiple corrector forwards. Method rates pool counts across matched trajectories
before division. Zero denominators are blank in CSV and displayed as 不适用 in
Markdown. Counts use the full active region, including EOS and later positions.
Immediate commitment does not imply eventual retention or a correct answer.

The generated note is `myDocs/2026-11-25_中期实验结果整理.md`, with five-method
results, paired confidence intervals, the existing accuracy–NFE plot, normalized
trace diagnostics, three manually inspected examples, findings and next steps.
The builder checks summaries against question-level results, recomputes the
reported paired comparisons and trace rates, verifies all 60 reproductions, and
checks the exact token positions used in the examples. It writes a neighboring
`.sources.json` file with input/output checksums. Regenerating overwrites this
generated note; keep manual edits in a separate report file.

Create the following directories to store saved models and slurm logs:
```bash
mkdir outputs
mkdir watch_folder
```

We rely on `wandb` integration
to log experiments and eval curves.

## Reproducing Experiments
<a name="reproducing-experiments"></a>

Throughout, the main entry point for running experiments is the [`main.py`](./main.py) script.
We also provide sample `slurm` scripts for launching pre-training and evaluation experiments in the [`scrips/`](./scripts) directory.

## Using HuggingFace Models
<a name="hf_models"></a>
We provide pre-trained models on HuggingFace 🤗:
- We release the LLaDA + ProSeCO SFT model: [kuleshov-group/proseco-llada-sft](https://huggingface.co/kuleshov-group/proseco-llada-sft)
- We release the ProSeCo model trained from scratch on OWT: [kuleshov-group/proseco-owt](https://huggingface.co/kuleshov-group/proseco-owt)

Please see the README pages for these models on HuggingFace or our paper for more
details about the training of these models.

To use these models, you can load them using the HuggingFace API, e.g.,

```python
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM

model = AutoModelForCausalLM.from_pretrained("kuleshov-group/proseco-llada-sft")
model = AutoModelForMaskedLM.from_pretrained("kuleshov-group/proseco-owt")
```

To use these models in our repository, set the following `config` parameters:
```bash
backbone="hf_dit"
model="hf"
model.pretrained_model_name_or_path="kuleshov-group/proseco-owt"
```

## Acknowledgements
<a name="acknowledgements"></a>
This repository was built off of [UDLM](https://github.com/kuleshov-group/discrete-diffusion-guidance) and [MDLM](https://github.com/kuleshov-group/mdlm). 

## Citation
<a name="citation"></a>
```
@article{schiff2026learn,
  title={Learn from Your Mistakes: Self-Correcting Masked Diffusion Models},
  author={Schiff, Yair and Belhasin, Omer and Uziel, Roy and Wang, Guanghan and Arriola, Marianne and Turok, Gilad and Elad, Michael and Kuleshov, Volodymyr},
  journal={arXiv preprint arXiv:2602.11590},
  year={2026}
}
```
