#!/usr/bin/env python3
"""CPU-only retrospective regrading of existing responses on Platinum's retained questions."""
import argparse
import fcntl
from fractions import Fraction
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_experiment_data import freeze_file
from scripts.run_gsm8k_experiment import (
    append_jsonl, ensure_manifest, grade_one, index_records, read_jsonl, sha256,
)


def number(value):
    return Fraction(str(value).strip().replace(",", ""))


def common_manifest(manifest):
    return {key: value for key, value in manifest.items() if key not in {"configuration", "sampler", "max_nfe"}}


def load_inputs(source_dir, platinum_dir, subset_file, grader_identity):
    """Validate all inputs before creating any reevaluation output."""
    subset = read_jsonl(subset_file)
    selection = json.loads(subset_file.with_name("manifest.json").read_text())
    ids = [row["id"] for row in subset]
    if (selection["source_split"] != "test" or selection["subset_sha256"] != sha256(subset_file)
            or selection["ids"] != ids or selection["count"] != len(subset)):
        raise ValueError("Original subset manifest mismatch")
    original = index_records(subset, ids)
    if any(row["source_split"] != "test" for row in subset):
        raise ValueError("Expected test examples")

    platinum_file = platinum_dir / "test.jsonl"
    metadata_file = platinum_dir / "manifest.json"
    alignment_file = platinum_dir / "alignment_existing_100.json"
    metadata = json.loads(metadata_file.read_text())
    alignment = json.loads(alignment_file.read_text())
    snapshot = json.loads((platinum_dir.parent / "download_manifest.json").read_text())
    if (metadata["repo_id"] != "madrylab/gsm8k-platinum" or snapshot["id"] != metadata["repo_id"]
            or snapshot["sha"] != metadata["revision"]
            or alignment["platinum_revision"] != metadata["revision"]
            or metadata["prepared_sha256"] != sha256(platinum_file)
            or metadata["parquet_sha256"] != sha256(platinum_dir.parent / "main/test-00000-of-00001.parquet")
            or metadata["original_test_sha256"] != selection["source_sha256"]
            or alignment["source_subset_sha256"] != sha256(subset_file)
            or metadata["unmatched_questions"] != 0):
        raise ValueError("Platinum snapshot, prepared data or alignment mismatch")
    clean_rows = read_jsonl(platinum_file)
    if len(clean_rows) != metadata["count"]:
        raise ValueError("Platinum row count mismatch")
    clean = {}
    for row in clean_rows:
        identifier = row["original_id"]
        if identifier is None or identifier in clean:
            raise ValueError("Missing/duplicate original ID in Platinum")
        clean[identifier] = row
    if len(clean) != metadata["exact_question_matches"]:
        raise ValueError("Platinum mapping count mismatch")
    aligned = {}
    for entry in alignment["examples"]:
        identifier = entry["original_id"]
        if identifier not in original or identifier in aligned:
            raise ValueError("Unknown/duplicate alignment ID")
        aligned[identifier] = entry
    if set(aligned) != set(ids):
        raise ValueError("Alignment does not cover the source subset")
    counts = {}
    retained, relabeled = [], []
    for identifier in ids:
        old, entry = original[identifier], aligned[identifier]
        if number(entry["original_answer"]) != number(old["expected_answer"]):
            raise ValueError("Alignment original answer mismatch")
        row = clean.get(identifier)
        if row is None:
            if (entry["status"] != "excluded_by_platinum" or entry["platinum_id"] is not None
                    or entry["platinum_answer"] is not None):
                raise ValueError("Incorrect exclusion in alignment")
        else:
            changed = number(old["expected_answer"]) != number(row["expected_answer"])
            status = "retained_relabeled" if changed else "retained_unchanged"
            if (entry["status"] != status or row["problem"] != old["problem"]
                    or row["source_split"] != "test" or entry["platinum_id"] != row["id"]
                    or number(entry["platinum_answer"]) != number(row["expected_answer"])
                    or entry["cleaning_status"] != row["cleaning_status"]):
                raise ValueError("Retained question or revised answer mismatch")
            retained.append(identifier)
            if changed:
                relabeled.append(identifier)
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    if counts != alignment["counts"] or not retained:
        raise ValueError("Alignment counts mismatch or empty retained subset")

    runs, source_hashes = {}, {}
    for path in sorted(source_dir.glob("*/run_manifest.json")):
        manifest = json.loads(path.read_text())
        name = manifest["configuration"]
        if name != path.parent.name or name in runs:
            raise ValueError("Unexpected source configuration directory")
        if (manifest["ids"] != ids or manifest["source_split"] != "test"
                or manifest["dataset_sha256"] != sha256(subset_file)
                or manifest["source_dataset_sha256"] != selection["source_sha256"]):
            raise ValueError("Source run does not match the original test subset")
        if (manifest["nemo_grader_sha256"] != grader_identity["nemo_grader_sha256"]
                or any(manifest["versions"][key] != value for key, value in grader_identity["versions"].items())):
            raise ValueError("Grader changed; this reevaluation must use the original grading protocol")
        generation_file, result_file = path.parent / "generations.jsonl", path.parent / "results.jsonl"
        generations = index_records(read_jsonl(generation_file), ids)
        results = index_records(read_jsonl(result_file), ids)
        if set(generations) != set(ids) or set(results) != set(ids):
            raise ValueError("Source run is incomplete")
        for identifier in ids:
            generation, result = generations[identifier], results[identifier]
            if (generation["problem"] != original[identifier]["problem"]
                    or number(generation["expected_answer"]) != number(original[identifier]["expected_answer"])
                    or generation["configuration"] != name or generation["source_split"] != "test"
                    or any(result.get(key) != value for key, value in generation.items())):
                raise ValueError("Source generation and scored record disagree")
        runs[name] = {"manifest": manifest, "generations": generations, "results": results}
        source_hashes[name] = {"manifest": sha256(path), "generations": sha256(generation_file), "results": sha256(result_file)}
    if not runs or any(common_manifest(run["manifest"]) != common_manifest(next(iter(runs.values()))["manifest"])
                       for run in runs.values()):
        raise ValueError("Source runs have incompatible settings")
    if set(runs) != set(next(iter(runs.values()))["manifest"]["planned_configurations"]):
        raise ValueError("Missing planned source configurations")
    return {"ids": ids, "original": original, "clean": clean, "retained": retained,
            "relabeled": relabeled, "alignment": alignment, "metadata": metadata, "runs": runs,
            "source_hashes": source_hashes, "alignment_sha256": sha256(alignment_file)}


def retained_payload(identifier, run, clean):
    generation, old_score = run["generations"][identifier], run["results"][identifier]
    return {
        **generation, "expected_answer": clean["expected_answer"], "reference_solution": clean["reference_solution"],
        "platinum_id": clean["id"], "platinum_source_index": clean["source_index"],
        "platinum_cleaning_status": clean["cleaning_status"], "generation_reused": True,
        "original_expected_answer": generation["expected_answer"],
        "original_symbolic_correct": old_score["symbolic_correct"],
        "original_predicted_answer": old_score["predicted_answer"],
        "original_answer_extraction_failed": old_score["answer_extraction_failed"],
        "original_grading_seconds": old_score["grading_seconds"],
    }


def rescore_runs(source_dir, platinum_dir, subset_file, output_dir, evaluator, grader_identity):
    source_dir, platinum_dir, subset_file, output_dir = [Path(p).resolve() for p in
                                                       [source_dir, platinum_dir, subset_file, output_dir]]
    if output_dir == source_dir or output_dir.is_relative_to(source_dir) or source_dir.is_relative_to(output_dir):
        raise ValueError("Source and reevaluation directories must be separate")
    inputs = load_inputs(source_dir, platinum_dir, subset_file, grader_identity)
    retained, ids = inputs["retained"], inputs["ids"]
    subset = [{**inputs["original"][identifier], "expected_answer": inputs["clean"][identifier]["expected_answer"],
               "reference_solution": inputs["clean"][identifier]["reference_solution"],
               "platinum_id": inputs["clean"][identifier]["id"]} for identifier in retained]
    subset_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in subset)
    import hashlib
    context = {
        "dataset": "GSM8K-Platinum aligned subset", "analysis_kind": "retrospective_reevaluation",
        "generation_reused": True, "platinum_revision": inputs["metadata"]["revision"],
        "platinum_prepared_sha256": inputs["metadata"]["prepared_sha256"],
        "alignment_sha256": inputs["alignment_sha256"], "alignment_counts": inputs["alignment"]["counts"],
        "source_directory": str(source_dir), "source_subset_sha256": sha256(subset_file),
        "source_file_hashes": inputs["source_hashes"], "relabeled_ids": inputs["relabeled"],
        "rescore_script_sha256": sha256(__file__), "grader_identity": grader_identity,
        "source_counts": {name: {"n": len(ids), "correct": sum(bool(r["symbolic_correct"]) for r in run["results"].values())}
                          for name, run in inputs["runs"].items()},
        "grading_note": "Original math evaluator; equivalent-expression failures remain for a separate review",
        "timing_note": "Generation seconds and NFEs are inherited from the original run; grading seconds are new CPU work",
    }
    subset_sha = hashlib.sha256(subset_text.encode()).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".rescore.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another reevaluation is using this output directory") from None
        freeze_file(output_dir / "evaluation_subset.jsonl", subset_text)
        freeze_file(output_dir / "reevaluation_manifest.json", json.dumps(context, indent=2) + "\n")
        freeze_file(output_dir / "alignment.json", json.dumps(inputs["alignment"], indent=2) + "\n")
        for name, run in inputs["runs"].items():
            manifest = {**run["manifest"], "ids": retained, "dataset_sha256": subset_sha,
                        "source_dataset_sha256": inputs["metadata"]["prepared_sha256"],
                        "reevaluation": context, "generation_reused": True,
                        "selection_method": "Public Platinum retention applied to the original frozen subset"}
            directory = output_dir / name
            ensure_manifest(directory, manifest)
            cached = index_records(read_jsonl(directory / "results.jsonl", True), retained)
            for identifier in retained:
                payload = retained_payload(identifier, run, inputs["clean"][identifier])
                if identifier in cached:
                    result = cached[identifier]
                else:
                    result = grade_one(evaluator, payload)
                if any(result.get(key) != value for key, value in payload.items()):
                    raise ValueError("Regrading changed an inherited response or generation measurement")
                if identifier not in cached:
                    append_jsonl(directory / "results.jsonl", result)
            print(f"{name}: {len(retained)} retained responses scored on CPU", flush=True)
    from scripts.analyze_gsm8k_results import create_report
    return create_report(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "outputs/gsm8k_test_100")
    parser.add_argument("--platinum-dir", type=Path, default=ROOT / "data/datasets/gsm8k_platinum/prepared")
    parser.add_argument("--source-subset", type=Path, default=ROOT / "data/experiments/gsm8k_test_100/test.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/gsm8k_platinum_rescore89")
    args = parser.parse_args()
    from nemo_skills.evaluation.evaluator import get_evaluator_class
    from nemo_skills.evaluation import math_grader
    identity = {"nemo_grader_sha256": sha256(math_grader.__file__),
                "versions": {name: importlib.metadata.version(name) for name in ["math-verify", "latex2sympy2_extended"]}}
    report = rescore_runs(args.source_dir, args.platinum_dir, args.source_subset, args.output_dir,
                          get_evaluator_class("math", {}), identity)
    for row in report["configurations"]:
        print(f"{row['configuration']}: n={row['n']}, accuracy={row['accuracy_pct']:.2f}%")
    print(f"Retrospective reevaluation complete: {args.output_dir}")


if __name__ == "__main__":
    main()
