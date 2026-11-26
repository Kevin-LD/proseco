#!/usr/bin/env python3
"""Convert the pinned Platinum snapshot and align it with existing GSM8K IDs."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

from download_hf_snapshot import valid

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric(value):
    return Fraction(str(value).strip().replace(",", ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/datasets/gsm8k_platinum")
    parser.add_argument("--existing-subset", type=Path, default=ROOT / "data/experiments/gsm8k_test_100/test.jsonl")
    args = parser.parse_args()
    import pyarrow.parquet as pq

    metadata = json.loads((args.raw_dir / "download_manifest.json").read_text())
    if metadata["id"] != "madrylab/gsm8k-platinum":
        raise ValueError("Unexpected dataset repository")
    for entry in metadata["siblings"]:
        if not valid(args.raw_dir / entry["rfilename"], entry):
            raise ValueError(f"Missing or invalid snapshot file: {entry['rfilename']}")
    parquet = args.raw_dir / "main/test-00000-of-00001.parquet"
    raw_rows = pq.read_table(parquet).to_pylist()
    provenance = json.loads((ROOT / "outputs/gsm8k-manifest.json").read_text())
    original_path = ROOT / provenance["splits"]["test"]["path"]
    if digest(original_path) != provenance["splits"]["test"]["prepared_sha256"]:
        raise ValueError("Original GSM8K source checksum mismatch")
    original = {}
    for index, row in enumerate(read_jsonl(original_path)):
        if row["problem"] in original:
            raise ValueError("Duplicate original questions require explicit mapping")
        original[row["problem"]] = {**row, "id": f"gsm8k-test-{index:05d}"}

    rows, mapped = [], {}
    for index, raw in enumerate(raw_rows):
        if raw["cleaning_status"] not in {"consensus", "verified", "revised"}:
            raise ValueError("Unknown cleaning status")
        solution, answer = raw["answer"].rsplit("####", 1)
        answer = answer.strip().replace(",", "")
        value = numeric(answer)
        old = original.get(raw["question"])
        row = {
            "id": f"gsm8k-platinum-test-{index:05d}", "source_split": "test", "source_index": index,
            "problem": raw["question"], "expected_answer": int(value) if value.denominator == 1 else answer,
            "reference_solution": re.sub(r"<<.*?>>", "", solution),
            "cleaning_status": raw["cleaning_status"], "original_id": old["id"] if old else None,
        }
        rows.append(row)
        if old:
            if old["id"] in mapped:
                raise ValueError("Multiple Platinum questions map to one original question")
            mapped[old["id"]] = row
    unmatched = sum(row["original_id"] is None for row in rows)
    directory = args.raw_dir / "prepared"
    directory.mkdir(exist_ok=True)
    target = directory / "test.jsonl"
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    manifest = {
        "repo_id": metadata["id"], "revision": metadata["sha"], "count": len(rows),
        "parquet_sha256": digest(parquet), "prepared_sha256": digest(target),
        "original_test_sha256": digest(original_path), "exact_question_matches": len(mapped),
        "unmatched_questions": unmatched,
        "cleaning_status_counts": dict(Counter(row["cleaning_status"] for row in rows)),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))

    if args.existing_subset.exists():
        existing_manifest = json.loads(args.existing_subset.with_name("manifest.json").read_text())
        if digest(args.existing_subset) != existing_manifest["subset_sha256"] or existing_manifest["source_split"] != "test":
            raise ValueError("Existing test subset does not match its manifest")
        alignment = []
        for old in read_jsonl(args.existing_subset):
            clean = mapped.get(old["id"])
            if clean and old["problem"] != clean["problem"]:
                raise ValueError("Question mismatch under the same ID")
            status = ("retained_unchanged" if numeric(old["expected_answer"]) == numeric(clean["expected_answer"])
                      else "retained_relabeled") if clean else ("unmatched" if unmatched else "excluded_by_platinum")
            alignment.append({
                "original_id": old["id"], "platinum_id": clean["id"] if clean else None,
                "status": status, "original_answer": old["expected_answer"],
                "platinum_answer": clean["expected_answer"] if clean else None,
                "cleaning_status": clean["cleaning_status"] if clean else None,
            })
        report = {"source_subset_sha256": digest(args.existing_subset), "platinum_revision": metadata["sha"],
                  "counts": dict(Counter(row["status"] for row in alignment)), "examples": alignment}
        (directory / "alignment_existing_100.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Existing subset alignment:", json.dumps(report["counts"]))


if __name__ == "__main__":
    main()
