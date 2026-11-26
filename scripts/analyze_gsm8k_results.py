#!/usr/bin/env python3
"""Summarize paired GSM8K results and select responses for manual review."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def paired_comparison(rows_a, rows_b, seed=42, repeats=10000, score_key="symbolic_correct"):
    import numpy as np
    a = {row["id"]: row for row in rows_a}
    b = {row["id"]: row for row in rows_b}
    identifiers = sorted(a.keys() & b.keys())
    if not identifiers:
        return None
    for identifier in identifiers:
        if (a[identifier]["problem"], a[identifier]["expected_answer"]) != (b[identifier]["problem"], b[identifier]["expected_answer"]):
            raise ValueError(f"Different questions/answers under the same ID: {identifier}")
    correct_a = np.array([bool(a[i][score_key]) for i in identifiers])
    correct_b = np.array([bool(b[i][score_key]) for i in identifiers])
    differences = correct_a.astype(float) - correct_b.astype(float)
    indices = np.random.default_rng(seed).integers(0, len(identifiers), size=(repeats, len(identifiers)))
    low, high = np.quantile(differences[indices].mean(axis=1) * 100, [0.025, 0.975])
    return {
        "paired_n": len(identifiers), "accuracy_difference_pp_a_minus_b": float(differences.mean() * 100),
        "ci95_low_pp": float(low), "ci95_high_pp": float(high),
        "only_a_correct": int((correct_a & ~correct_b).sum()),
        "only_b_correct": int((~correct_a & correct_b).sum()),
        "both_correct": int((correct_a & correct_b).sum()), "both_wrong": int((~correct_a & ~correct_b).sum()),
    }


def summarize(name, manifest, rows):
    expected = set(manifest["ids"])
    identifiers = [row["id"] for row in rows]
    if len(set(identifiers)) != len(rows) or not set(identifiers) <= expected:
        raise ValueError(f"Unknown/duplicate results for {name}")
    if not rows:
        return None
    for row in rows:
        if row["configuration"] != name:
            raise ValueError(f"Mixed configurations in {name}")
        nfe = row["nfe"]
        if nfe["total_nfe"] != nfe["predictor_nfe"] + nfe["corrector_nfe"]:
            raise ValueError(f"Invalid NFE record for {row['id']}")
    times = [row["generation_seconds"] for row in rows]
    peaks = [row["peak_memory_allocated_bytes"] for row in rows if row["peak_memory_allocated_bytes"] is not None]
    summary = {
        "configuration": name, "n": len(rows), "expected_n": len(expected), "complete": set(identifiers) == expected,
        "accuracy_pct": statistics.mean(bool(row["symbolic_correct"]) for row in rows) * 100,
        "mean_predictor_nfe": statistics.mean(row["nfe"]["predictor_nfe"] for row in rows),
        "mean_corrector_nfe": statistics.mean(row["nfe"]["corrector_nfe"] for row in rows),
        "mean_total_nfe": statistics.mean(row["nfe"]["total_nfe"] for row in rows),
        "max_total_nfe_budget": manifest["max_nfe"]["total_nfe"],
        "mean_generation_seconds": statistics.mean(times), "median_generation_seconds": statistics.median(times),
        "total_generation_seconds": sum(times), "total_grading_seconds": sum(row["grading_seconds"] for row in rows),
        "mean_effective_tokens": statistics.mean(row["effective_tokens"] for row in rows),
        "answer_extraction_failure_pct": statistics.mean(row["answer_extraction_failed"] for row in rows) * 100,
        "length_truncated_pct": statistics.mean(row["length_truncated"] for row in rows) * 100,
        "peak_memory_allocated_gib": max(peaks) / 1024**3 if peaks else None,
    }
    if any("legacy_symbolic_correct" in row for row in rows):
        if any("legacy_symbolic_correct" not in row for row in rows):
            raise ValueError("Mixed scoring protocols within one configuration")
        summary.update({
            "legacy_accuracy_pct": statistics.mean(row["legacy_symbolic_correct"] for row in rows) * 100,
            "numeric_accuracy_pct": summary["accuracy_pct"],
            "numeric_only_correct": sum(row["symbolic_correct"] and not row["legacy_symbolic_correct"] for row in rows),
            "legacy_only_correct": sum(row["legacy_symbolic_correct"] and not row["symbolic_correct"] for row in rows),
            "numeric_parse_failure_pct": statistics.mean(row["numeric_parse"]["status"] != "parsed" for row in rows) * 100,
        })
    return summary


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plot(directory, summaries, source_split="train", reevaluation=None, dataset="gsm8k", numeric=False):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    markers = ["o", "s", "x", "^", "D"]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for index, summary in enumerate(summaries):
        x, y = summary["mean_total_nfe"], summary["accuracy_pct"]
        label = f"{summary['configuration']} (n={summary['n']})"
        marker = markers[index % len(markers)]
        color = colors[index % len(colors)]
        style = {"facecolors": "none", "edgecolors": color} if marker == "s" else {"color": color}
        axis.scatter(x, y, s=100 if marker == "s" else 65, marker=marker,
                     linewidths=1.6, label=label, **style)
    title = "GSM8K evaluation: test subset" if source_split == "test" else "GSM8K pilot: training subset"
    if dataset == "gsm8k-platinum":
        title = "GSM8K-Platinum: unseen test subset"
    if numeric:
        figure.supxlabel("Primary: numeric equivalence; original evaluator scores reported separately.", fontsize=8)
    if reevaluation:
        title = "GSM8K-Platinum: retrospective aligned subset"
        figure.supxlabel("Existing generations reused; no new model inference.", fontsize=9)
    axis.set(xlabel="Mean actual total NFE", ylabel="Numeric-equivalence accuracy (%)" if numeric else "Accuracy (%)", title=title)
    axis.margins(x=0.2, y=0.25)
    axis.legend(loc="lower right", fontsize=9)
    axis.grid(alpha=0.25)
    figure.savefig(directory / "accuracy_vs_nfe.png", dpi=180)
    figure.savefig(directory / "accuracy_vs_nfe.svg")
    plt.close(figure)


def review_candidates(directory, records):
    baseline = next((name for name in ["no_correction_320", "periodic_256_64"] if name in records), None)
    if baseline is None:
        return
    lines = ["Review candidates, not manually verified findings.",
             "Selection: first two IDs per outcome category and comparison; final responses, not correction trajectories.", ""]
    a = {row["id"]: row for row in records[baseline]}
    for candidate, rows in records.items():
        if candidate == baseline:
            continue
        b = {row["id"]: row for row in rows}
        groups = {"candidate_only_correct": [], "baseline_only_correct": [], "both_wrong": [], "both_correct": []}
        for identifier in sorted(a.keys() & b.keys()):
            correct_a, correct_b = a[identifier]["symbolic_correct"], b[identifier]["symbolic_correct"]
            group = ("both_correct" if correct_a and correct_b else "both_wrong" if not correct_a and not correct_b
                     else "candidate_only_correct" if correct_b else "baseline_only_correct")
            groups[group].append(identifier)
        lines += [f"Comparison: {candidate} vs {baseline}", json.dumps({key: len(value) for key, value in groups.items()}), ""]
        for category, identifiers in groups.items():
            for identifier in identifiers[:2]:
                lines += [f"[{category}] {identifier}", a[identifier]["problem"],
                          f"Expected answer: {a[identifier]['expected_answer']}"]
                for name, row in [(baseline, a[identifier]), (candidate, b[identifier])]:
                    lines += [f"\n{name}: correct={row['symbolic_correct']}, answer={row.get('predicted_answer')}, "
                              f"NFE={row['nfe']['total_nfe']}, seconds={row['generation_seconds']:.3f}", row["generation"]]
                lines += ["", "=" * 70, ""]
    (directory / "review_candidates.txt").write_text("\n".join(lines), encoding="utf-8")


def before_after_comparison(context, records):
    """Separate the denominator/filtering change from regrading the retained rows."""
    comparisons = []
    relabeled = set(context["relabeled_ids"])
    for name, rows in records.items():
        original = context["source_counts"][name]
        prior_correct = sum(bool(row["original_symbolic_correct"]) for row in rows)
        current_correct = sum(bool(row["symbolic_correct"]) for row in rows)
        comparisons.append({
            "configuration": name,
            "original_n": original["n"], "original_correct": original["correct"],
            "original_accuracy_pct": original["correct"] / original["n"] * 100,
            "retained_n": len(rows), "excluded_n": original["n"] - len(rows),
            "excluded_original_correct": original["correct"] - prior_correct,
            "retained_old_label_correct": prior_correct,
            "retained_old_label_accuracy_pct": prior_correct / len(rows) * 100,
            "retained_platinum_correct": current_correct,
            "retained_platinum_accuracy_pct": current_correct / len(rows) * 100,
            "relabeled_n": sum(row["id"] in relabeled for row in rows),
            "relabeled_score_changes": sum(row["id"] in relabeled and
                                            row["original_symbolic_correct"] != row["symbolic_correct"] for row in rows),
            "unchanged_label_score_changes": sum(row["id"] not in relabeled and
                                                  row["original_symbolic_correct"] != row["symbolic_correct"] for row in rows),
        })
    return comparisons


def create_report(directory):
    summaries, records, manifests = [], {}, []
    for path in sorted(directory.glob("*/run_manifest.json")):
        manifest = json.loads(path.read_text())
        name = manifest["configuration"]
        rows = load_jsonl(path.parent / "results.jsonl")
        summary = summarize(name, manifest, rows)
        if summary is not None:
            summaries.append(summary)
            records[name] = rows
            manifests.append(manifest)
    if not summaries:
        raise ValueError(f"No scored results found in {directory}")
    if len({m["dataset_sha256"] for m in manifests}) != 1:
        raise ValueError("Cannot compare configurations using different datasets")
    common = [{key: value for key, value in manifest.items() if key not in
               {"configuration", "sampler", "max_nfe"}} for manifest in manifests]
    if any(value != common[0] for value in common[1:]):
        raise ValueError("Cannot compare runs with different model, code, or evaluation settings")
    comparisons, legacy_comparisons = [], []
    dual_scoring = all("legacy_accuracy_pct" in row for row in summaries)
    for baseline, candidate in itertools.combinations(records, 2):
        comparison = paired_comparison(records[candidate], records[baseline])
        if comparison:
            comparisons.append({"method_a": candidate, "method_b": baseline, **comparison})
        if dual_scoring:
            comparison = paired_comparison(records[candidate], records[baseline], score_key="legacy_symbolic_correct")
            if comparison:
                legacy_comparisons.append({"method_a": candidate, "method_b": baseline, **comparison})
    missing = sorted(set(manifests[0].get("planned_configurations", records)) - records.keys())
    report = {"source_split": manifests[0]["source_split"], "missing_configurations": missing,
              "complete": not missing and all(row["complete"] for row in summaries),
              "bootstrap": {"method": "paired percentile bootstrap over question IDs", "repeats": 10000, "seed": 42},
              "configurations": summaries, "paired_comparisons": comparisons}
    report["dataset"] = manifests[0].get("dataset", "gsm8k")
    report["scoring_method"] = manifests[0].get("scoring_method", "nemo_math")
    if dual_scoring:
        report["legacy_paired_comparisons"] = legacy_comparisons
        report["scoring_policy"] = manifests[0].get("scoring_policy")
        write_csv(directory / "paired_comparisons_legacy.csv", legacy_comparisons)
        with (directory / "scoring_disagreements.jsonl").open("w", encoding="utf-8") as stream:
            for name, rows in records.items():
                for row in rows:
                    if row["legacy_symbolic_correct"] != row["symbolic_correct"]:
                        candidate = {key: row[key] for key in ["id", "problem", "generation", "expected_answer",
                                                              "legacy_symbolic_correct", "legacy_predicted_answer",
                                                              "numeric_symbolic_correct", "numeric_parse"]}
                        candidate["configuration"] = name
                        stream.write(json.dumps(candidate, ensure_ascii=False) + "\n")
    reevaluation = manifests[0].get("reevaluation")
    if reevaluation:
        report["reevaluation"] = reevaluation
        report["generation_reused"] = True
        report["before_after"] = before_after_comparison(reevaluation, records)
        write_csv(directory / "before_after.csv", report["before_after"])
        with (directory / "grading_review_candidates.jsonl").open("w", encoding="utf-8") as stream:
            for name, rows in records.items():
                for row in rows:
                    if not row["symbolic_correct"]:
                        candidate = {key: row[key] for key in ["id", "platinum_id", "expected_answer",
                                                              "predicted_answer", "generation", "answer_extraction_failed"]}
                        candidate.update(configuration=name, review_reason="Automatically incorrect; manual review required")
                        stream.write(json.dumps(candidate, ensure_ascii=False) + "\n")
    (directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    write_csv(directory / "summary.csv", summaries)
    write_csv(directory / "paired_comparisons.csv", comparisons)
    make_plot(directory, summaries, report["source_split"], reevaluation, report["dataset"], dual_scoring)
    review_candidates(directory, records)
    return report


def combine_reports(input_dirs, directory):
    """Materialize a comparison without changing source runs or generation timing."""
    from scripts.rescore_gsm8k_results import load_complete_run
    from scripts.run_gsm8k_experiment import sha256
    inputs = [Path(path).resolve() for path in input_dirs]
    directory = Path(directory).resolve()
    def comparison_hashes(source):
        # Session logs and regenerated figures can change on a completed-run
        # restart. Only manifests and the actual generation/score files define
        # comparison inputs.
        return {str(path.relative_to(source)): sha256(path)
                for manifest in sorted(source.glob('*/run_manifest.json'))
                for path in [manifest, manifest.parent / 'generations.jsonl', manifest.parent / 'results.jsonl']}
    if any(directory == path or directory in path.parents or path in directory.parents for path in inputs):
        raise ValueError("Comparison and source directories must be separate")
    loaded, snapshots = {}, {}
    for source in inputs:
        snapshots[str(source)] = comparison_hashes(source)
        source_runs = []
        for path in sorted(source.glob("*/run_manifest.json")):
            manifest, generations, rows = load_complete_run(path.parent)
            name = manifest["configuration"]
            if name in loaded:
                raise ValueError(f"Duplicate configuration: {name}")
            loaded[name] = (source, manifest, generations, rows)
            source_runs.append(manifest)
        if not source_runs or set(m['configuration'] for m in source_runs) != set(source_runs[0]['planned_configurations']):
            raise ValueError(f"Incomplete source configurations: {source}")
    if not loaded:
        raise ValueError("No source runs")
    # The runner changed to select scoring v1/v2; preserve both runner hashes in
    # comparison_sources.json. All other common model/code/protocol fields must match.
    varying = {"configuration", "sampler", "max_nfe", "planned_configurations", "runner_sha256"}
    common = None
    generation_settings = None
    first_rows = None
    for source, manifest, generations, rows in loaded.values():
        current = {key: value for key, value in manifest.items() if key not in varying}
        if current.get('scoring_method') != 'numeric_equivalence_v2':
            raise ValueError("Comparison requires scoring v2 for every run")
        if common is not None and current != common:
            raise ValueError("Incompatible data, model, scoring or evaluation settings")
        common = current
        settings = {key: value for key, value in manifest['sampler'].items()
                    if key not in {'steps', 'max_corrector_steps_per_loop', 'corrector_schedule'}}
        if generation_settings is not None and settings != generation_settings:
            raise ValueError("Incompatible generation settings")
        generation_settings = settings
        for identifier, row in rows.items():
            if first_rows is not None and any(row[key] != first_rows[identifier][key] for key in
                    ['problem', 'expected_answer', 'sample_seed', 'prompt_sha256', 'prompt_tokens']):
                raise ValueError(f"Different question, seed or prompt: {identifier}")
        first_rows = rows
    provenance = {'sources': snapshots, 'manifests': {name: run[1] for name, run in loaded.items()},
                  'runner_hash_policy': 'Runner hashes may differ across scoring-version migration; all other common fields checked.',
                  'generation_times': 'Copied from original GPU runs; no generation repeated.'}
    if directory.exists():
        previous = directory / 'comparison_sources.json'
        if not previous.exists() or json.loads(previous.read_text()) != provenance:
            raise ValueError("Comparison inputs changed; use a new output directory")
    directory.mkdir(parents=True, exist_ok=True)
    canonical = dict(common)
    canonical.update(planned_configurations=sorted(loaded),
                     runner_sha256='see comparison_sources.json for original runner hashes')
    for name, (source, manifest, generations, rows) in loaded.items():
        target = directory / name
        target.mkdir(exist_ok=True)
        normalized = {**canonical, **{key: manifest[key] for key in ['configuration', 'sampler', 'max_nfe']}}
        (target / 'run_manifest.json').write_text(json.dumps(normalized, indent=2) + '\n')
        for filename in ['generations.jsonl', 'results.jsonl']:
            (target / filename).write_bytes((source / name / filename).read_bytes())
    if any(comparison_hashes(Path(source)) != hashes for source, hashes in snapshots.items()):
        raise ValueError("Source files changed during comparison")
    (directory / 'comparison_sources.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return create_report(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/gsm8k_pilot")
    parser.add_argument("--input-dirs", type=Path, nargs="+", help="Combine complete v2 runs into a separate output directory")
    args = parser.parse_args()
    report = combine_reports(args.input_dirs, args.output_dir) if args.input_dirs else create_report(args.output_dir)
    for row in report["configurations"]:
        print(f"{row['configuration']}: {row['n']}/{row['expected_n']} examples, "
              f"accuracy={row['accuracy_pct']:.1f}%, NFE={row['mean_total_nfe']:.1f}, "
              f"seconds={row['mean_generation_seconds']:.3f}")
    print(f"Tables, plot and review candidates: {args.output_dir}")


if __name__ == "__main__":
    main()
