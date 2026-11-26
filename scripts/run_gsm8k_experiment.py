#!/usr/bin/env python3
"""Single-GPU, offline GSM8K experiments with ProSeCo correction schedules."""
import argparse
import asyncio
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "llada"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append_jsonl(path, row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path, repair_tail=False):
    """Recover only an interrupted final write; reject other malformed records."""
    path = Path(path)
    if not path.exists():
        return []
    content = path.read_bytes()
    rows, offset = [], 0
    lines = content.splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object in {path}")
            rows.append(row)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if not repair_tail or index != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError(f"Invalid JSONL record at {path}:{index + 1}")
            with path.open("r+b") as stream:
                stream.truncate(offset)
            print(f"Recovered interrupted final write: {path}", flush=True)
            return rows
        offset += len(line)
    if repair_tail and content and not content.endswith(b"\n"):
        with path.open("ab") as stream:
            stream.write(b"\n")
    return rows


def index_records(rows, allowed_ids):
    indexed = {}
    for row in rows:
        identifier = row["id"]
        if identifier not in allowed_ids or identifier in indexed:
            raise ValueError(f"Unknown or duplicate example ID: {identifier}")
        indexed[identifier] = row
    return indexed


def ensure_manifest(directory, manifest):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run_manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f"Configuration/code/data changed for {directory}; use a new --output-dir")
    else:
        if any((directory / name).exists() for name in ["generations.jsonl", "results.jsonl"]):
            raise ValueError(f"Results exist without a manifest: {directory}")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(path)


def nfe_budget(sampler):
    from generate import get_corrector_steps
    length, block, steps = sampler["gen_length"], sampler["block_length"], sampler["steps"]
    frequency = sampler["apply_corrector_every_n_steps"]
    corrections = sampler["max_corrector_steps_per_loop"]
    if length <= 0 or block <= 0 or length % block or frequency <= 0 or corrections < 0:
        raise ValueError("Invalid length, block size, correction frequency, or loop budget")
    blocks = length // block
    if steps <= 0 or steps % blocks or not 1 <= steps // blocks <= block:
        raise ValueError("Steps must give 1..block_length unmasking iterations per block")
    if sampler.get("threshold") is not None:
        raise ValueError("The pilot uses fixed-count unmasking, not threshold unmasking")
    correction_steps = get_corrector_steps(steps // blocks, frequency, sampler.get("corrector_schedule", "periodic"))
    corrector = blocks * len(correction_steps) * corrections
    return {"predictor_nfe": steps, "corrector_nfe": corrector, "total_nfe": steps + corrector}


def seed_sample(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync(device):
    import torch
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def decode_completion(ids, tokenizer):
    try:
        eos = ids.index(tokenizer.eos_token_id)
    except ValueError:
        eos = None
    effective = ids if eos is None else ids[:eos]
    return {
        "generation": tokenizer.decode(effective, skip_special_tokens=True),
        "generated_token_ids": ids, "effective_tokens": len(effective),
        "first_eos_position": eos, "length_truncated": eos is None,
    }


def generate_one(model, tokenizer, builder, sample, sampler, device):
    import torch
    from generate import generate
    # Formatting, tokenization and input transfer precede the timed region.
    prompt_text = builder.fill(sample, format_as_string=True)
    prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    start = time.perf_counter()
    with torch.inference_mode():
        output, nfe, _ = generate(model, prompt, tokenizer=tokenizer, disable_pbar=True, **sampler)
    sync(device)
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else None
    # CPU transfer and decoding are outside the timed region.
    ids = output[0, prompt.shape[1]:].tolist()
    if sampler["mask_id"] in ids:
        raise RuntimeError("Generation finished with unresolved mask tokens")
    if not torch.equal(output[:, :prompt.shape[1]], prompt):
        raise RuntimeError("Sampler changed the prompt")
    budget = nfe_budget(sampler)
    if any(nfe[key] > budget[key] for key in budget):
        raise RuntimeError(f"Actual NFE exceeds budget: {nfe} vs {budget}")
    if nfe["total_nfe"] != nfe["predictor_nfe"] + nfe["corrector_nfe"]:
        raise RuntimeError("Invalid NFE accounting")
    return {
        **decode_completion(ids, tokenizer), "nfe": nfe, "generation_seconds": seconds,
        "peak_memory_allocated_bytes": peak, "prompt_tokens": prompt.shape[1],
        "prompt_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "stopped_early": nfe["predictor_nfe"] < budget["predictor_nfe"],
    }


def grade_one(evaluator, generation):
    start = time.perf_counter()
    scored = asyncio.run(evaluator.eval_single(dict(generation)))
    scored["symbolic_correct"] = bool(scored["symbolic_correct"])
    answer = scored.get("predicted_answer")
    scored["answer_extraction_failed"] = answer is None or str(answer).strip() == ""
    scored["grading_seconds"] = time.perf_counter() - start
    return scored


def run_configuration(directory, samples, manifest, sampler, model, tokenizer, builder,
                      evaluator, device, seed, warmup_runs, session_id):
    """Persist generation before grading, so scoring can resume without GPU work."""
    ensure_manifest(directory, manifest)
    allowed = {sample["id"] for sample in samples}
    generated = index_records(read_jsonl(directory / "generations.jsonl", True), allowed)
    scored = index_records(read_jsonl(directory / "results.jsonl", True), allowed)
    if not scored.keys() <= generated.keys():
        raise ValueError("Scored results have no matching generation record")
    pending = [sample for sample in samples if sample["id"] not in generated]
    warmups = []
    if pending:
        if model is None:
            raise ValueError("A model is required for pending generations")
        for _ in range(warmup_runs):
            seed_sample(seed)
            warmups.append(generate_one(model, tokenizer, builder, pending[0], sampler, device)["generation_seconds"])
        append_jsonl(directory / "timing_sessions.jsonl", {
            "session_id": session_id, "warmup_runs": warmup_runs,
            "warmup_generation_seconds": warmups,
        })
    for index, sample in enumerate(samples, 1):
        identifier = sample["id"]
        if identifier not in generated:
            sample_seed = (seed + sample["source_index"]) % (2**32)
            seed_sample(sample_seed)
            result = generate_one(model, tokenizer, builder, sample, sampler, device)
            row = {**sample, **result, "configuration": manifest["configuration"],
                   "sample_seed": sample_seed, "session_id": session_id}
            append_jsonl(directory / "generations.jsonl", row)
            generated[identifier] = row
        if identifier not in scored:
            row = grade_one(evaluator, generated[identifier])
            append_jsonl(directory / "results.jsonl", row)
            scored[identifier] = row
        row = scored[identifier]
        print(f"[{manifest['configuration']}] {index}/{len(samples)} {identifier}: "
              f"correct={row['symbolic_correct']} NFE={row['nfe']['total_nfe']} "
              f"seconds={row['generation_seconds']:.3f}", flush=True)
    return [scored[sample["id"]] for sample in samples]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pilot/gsm8k.json")
    parser.add_argument("--data", type=Path, help="Override the configured frozen subset file")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/gsm8k_pilot")
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/pretrained/proseco-llada-sft")
    parser.add_argument("--tokenizer-path", type=Path, default=ROOT / "models/pretrained/llada-instruct-tokenizer")
    parser.add_argument("--configs", nargs="+", help="Subset of configuration names to run")
    parser.add_argument("--preflight", action="store_true", help="Validate inputs and prompts without loading 8B weights")
    args = parser.parse_args()
    import torch
    from generate import get_corrector_steps
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from nemo_skills.evaluation.evaluator import get_evaluator_class
    from nemo_skills.prompt.utils import get_prompt
    from scripts.prepare_experiment_data import data_settings, validate_selection
    from scripts import gsm8k_scoring, gsm8k_scoring_v1
    scorers = {module.METHOD: module for module in (gsm8k_scoring, gsm8k_scoring_v1)}

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    plan = json.loads(args.config.read_text())
    scoring_method = plan.get("scoring", "nemo_math")
    if scoring_method != "nemo_math" and scoring_method not in scorers:
        raise ValueError(f"Unknown scoring method: {scoring_method}")
    settings = data_settings(plan)
    if args.data is None:
        args.data = settings["path"]
    samples = read_jsonl(args.data)
    selection = json.loads(args.data.with_name("manifest.json").read_text())
    validate_selection(args.data, samples, selection, plan)
    index_records(samples, selection["ids"])
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True, local_files_only=True)
    if tokenizer.eos_token_id != config.eos_token_id or tokenizer.pad_token_id != config.pad_token_id:
        raise ValueError("Tokenizer special tokens disagree with model configuration")
    prompt_file = ROOT / "llada/prompt_configs/math.yaml"
    builder = get_prompt(prompt_config=str(prompt_file), tokenizer=tokenizer)
    prompt_lengths = [len(tokenizer(builder.fill(sample, format_as_string=True))["input_ids"]) for sample in samples]
    variants = {}
    for name in args.configs or plan["configurations"]:
        if name not in plan["configurations"]:
            raise ValueError(f"Unknown configuration: {name}")
        sampler = {**plan["generation"], **plan["configurations"][name], "mask_id": config.mask_token_id}
        sampler.setdefault("corrector_schedule", "periodic")
        nfe_budget(sampler)
        if max(prompt_lengths) + sampler["gen_length"] > config.max_sequence_length:
            raise ValueError("Prompt plus generation exceeds model context length")
        variants[name] = sampler
    print(json.dumps({"examples": len(samples), "dataset": settings["dataset"],
                      "source_split": settings["split"], "scoring_method": scoring_method,
                      "eligible_pool_count": selection.get("eligible_pool_count"),
                      "max_prompt_tokens": max(prompt_lengths),
                      "budgets": {name: nfe_budget(value) for name, value in variants.items()},
                      "corrector_steps_per_block": {
                          name: list(get_corrector_steps(value["steps"] // (value["gen_length"] // value["block_length"]),
                                                         value["apply_corrector_every_n_steps"], value["corrector_schedule"]))
                          if value["max_corrector_steps_per_loop"] else []
                          for name, value in variants.items()}}, indent=2), flush=True)
    if args.preflight:
        print("Preflight passed; no model loaded or benchmark generations performed.")
        return
    if plan["warmup_runs"] < 1:
        raise ValueError("At least one warmup run is required for the pilot")

    versions = {name: importlib.metadata.version(name) for name in
                ["torch", "transformers", "tokenizers", "accelerate", "math-verify", "latex2sympy2_extended"]}
    nemo_root = Path(sys.modules[get_prompt.__module__].__file__).resolve().parents[1]
    common = {
        "schema_version": 1, "dataset_sha256": sha256(args.data), "ids": selection["ids"],
        "source_split": settings["split"], "source_dataset_sha256": selection["source_sha256"],
        "dataset": settings["dataset"], "selection_manifest_sha256": sha256(args.data.with_name("manifest.json")),
        "scoring_method": scoring_method,
        "data_selection_seed": settings["seed"], "seed": plan["seed"], "warmup_runs": plan["warmup_runs"],
        "planned_configurations": list(plan["configurations"]),
        "model_path": str(args.model_path.resolve()), "tokenizer_path": str(args.tokenizer_path.resolve()),
        "model_manifest_sha256": sha256(args.model_path / "download_manifest.json"),
        "tokenizer_manifest_sha256": sha256(args.tokenizer_path / "download_manifest.json"),
        "sampler_sha256": sha256(ROOT / "llada/generate.py"), "runner_sha256": sha256(__file__),
        "prompt_sha256": sha256(prompt_file), "nemo_prompt_sha256": sha256(nemo_root / "prompt/utils.py"),
        "nemo_grader_sha256": sha256(nemo_root / "evaluation/math_grader.py"), "versions": versions,
        "timing": "synchronized generation only; excludes prompt preparation, decoding, scoring and file writes",
        "decoding": "truncate at first EOS; original block-boundary stopping",
        "dtype": "bfloat16", "batch_size": 1,
    }
    if settings["dataset"] == "gsm8k-platinum":
        common["dataset_revision"] = selection["revision"]
        common["exclusion_sha256"] = selection["exclusion_sha256"]
    if scoring_method in scorers:
        common["scoring_code_sha256"] = sha256(scorers[scoring_method].__file__)
        common["scoring_policy"] = scorers[scoring_method].POLICY
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".pilot.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another pilot runner is using this output directory") from None
        manifests = {}
        need_model = False
        for name, sampler in variants.items():
            directory = args.output_dir / name
            manifest = {**common, "configuration": name, "sampler": sampler, "max_nfe": nfe_budget(sampler)}
            ensure_manifest(directory, manifest)
            manifests[name] = manifest
            existing = index_records(read_jsonl(directory / "generations.jsonl", True), selection["ids"])
            need_model |= len(existing) < len(samples)
        session_id = uuid.uuid4().hex
        model = None
        device = "cuda:0"
        load_seconds = 0.0
        if need_model:
            if not torch.cuda.is_available():
                raise RuntimeError("Run on a GPU container, or use --preflight for CPU checks")
            torch.cuda.set_device(0)
            sync(device)
            start = time.perf_counter()
            model = AutoModel.from_pretrained(
                args.model_path, trust_remote_code=True, local_files_only=True,
                torch_dtype=torch.bfloat16, device_map={"": device},
            ).eval()
            sync(device)
            load_seconds = time.perf_counter() - start
        append_jsonl(args.output_dir / "sessions.jsonl", {
            "session_id": session_id, "started_utc": datetime.now(timezone.utc).isoformat(),
            "model_load_seconds": load_seconds, "model_loaded": need_model,
            "gpu": torch.cuda.get_device_name(0) if need_model else None,
            "torch_cuda": torch.version.cuda, "configurations": list(variants),
        })
        evaluator = get_evaluator_class("math", {})
        if scoring_method in scorers:
            evaluator = scorers[scoring_method].NumericEquivalenceEvaluator(evaluator)
        for name, sampler in variants.items():
            run_configuration(args.output_dir / name, samples, manifests[name], sampler,
                              model, tokenizer, builder, evaluator, device, plan["seed"],
                              plan["warmup_runs"], session_id)
    from scripts.analyze_gsm8k_results import create_report
    report = create_report(args.output_dir)
    for row in report["configurations"]:
        print(f"{row['configuration']}: accuracy={row['accuracy_pct']:.1f}%, "
              f"mean NFE={row['mean_total_nfe']:.1f}, mean seconds={row['mean_generation_seconds']:.3f}", flush=True)
    print(f"Selected configurations complete; results and report: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
