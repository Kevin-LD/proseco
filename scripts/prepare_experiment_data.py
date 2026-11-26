#!/usr/bin/env python3
"""Freeze a reproducible GSM8K train/test subset from locally prepared data."""
import argparse
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data_settings(config, root=ROOT):
    data = config["data"]
    dataset = data.get("dataset", "gsm8k")
    if dataset not in {"gsm8k", "gsm8k-platinum"}:
        raise ValueError(f"Unsupported dataset: {dataset}")
    split = data.get("split", "train")
    if split not in {"train", "test"}:
        raise ValueError(f"Unsupported GSM8K split: {split}")
    if dataset == "gsm8k-platinum" and split != "test":
        raise ValueError("Platinum only provides a test split")
    count = data.get("count", data.get("dev_count"))
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise ValueError("Data count must be a positive integer")
    if "count" in data and "dev_count" in data and data["count"] != data["dev_count"]:
        raise ValueError("Conflicting count and dev_count")
    default_directory = "data/experiments/gsm8k_pilot" if split == "train" else f"data/experiments/gsm8k_test_{count}"
    if dataset == "gsm8k-platinum":
        default_directory = f"data/experiments/gsm8k_platinum_test_{count}"
    directory = Path(root) / data.get("directory", default_directory)
    return {"dataset": dataset, "split": split, "count": count, "seed": data["seed"],
            "path": directory / ("dev.jsonl" if split == "train" else "test.jsonl")}


def select_examples(source, count, seed, split="train"):
    if split not in {"train", "test"}:
        raise ValueError(f"Unsupported GSM8K split: {split}")
    rows = [json.loads(line) for line in Path(source).read_text().splitlines() if line.strip()]
    if not 1 <= count <= len(rows):
        raise ValueError(f"Requested {count} examples from {len(rows)} {split} examples")
    indices = sorted(random.Random(seed).sample(range(len(rows)), count))
    return [{**rows[i], "id": f"gsm8k-{split}-{i:05d}", "source_split": split, "source_index": i}
            for i in indices]


def freeze_file(path, content):
    """Reruns are idempotent; a different selection needs a new destination."""
    path = Path(path)
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Existing selection differs: {path}. Choose a different --output-dir.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def prepared_source(settings, root=ROOT):
    provenance = json.loads((Path(root) / "outputs/gsm8k-manifest.json").read_text())
    entry = provenance["splits"][settings["split"]]
    source = Path(root) / entry["path"]
    if digest(source) != entry["prepared_sha256"]:
        raise ValueError(f"Prepared GSM8K {settings['split']} data does not match its provenance manifest")
    return source, provenance


def subset_definition(config, root=ROOT):
    settings = data_settings(config, root)
    extra = {}
    if settings["dataset"] == "gsm8k-platinum":
        directory = Path(root) / config["data"].get("source_directory", "data/datasets/gsm8k_platinum/prepared")
        source = directory / "test.jsonl"
        metadata_file = directory / "manifest.json"
        provenance = json.loads(metadata_file.read_text())
        snapshot = json.loads((directory.parent / "download_manifest.json").read_text())
        if (provenance["repo_id"] != "madrylab/gsm8k-platinum" or snapshot["id"] != provenance["repo_id"]
                or snapshot["sha"] != provenance["revision"] or digest(source) != provenance["prepared_sha256"]
                or digest(directory.parent / "main/test-00000-of-00001.parquet") != provenance["parquet_sha256"]):
            raise ValueError("Platinum source or pinned revision mismatch")
        source_rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        if (len(source_rows) != provenance["count"] or len({r["id"] for r in source_rows}) != len(source_rows)
                or any(r["source_split"] != "test" or not r["original_id"] for r in source_rows)
                or len({r["original_id"] for r in source_rows}) != len(source_rows)):
            raise ValueError("Invalid Platinum source IDs or split")
        exclusion = Path(root) / config["data"]["exclude_original_ids_from"]
        exclusion_manifest = json.loads(exclusion.with_name("manifest.json").read_text())
        excluded_rows = [json.loads(line) for line in exclusion.read_text().splitlines() if line.strip()]
        excluded_ids = [row["id"] for row in excluded_rows]
        if (digest(exclusion) != exclusion_manifest["subset_sha256"] or exclusion_manifest["source_split"] != "test"
                or exclusion_manifest["ids"] != excluded_ids or len(set(excluded_ids)) != len(excluded_rows)
                or exclusion_manifest["count"] != len(excluded_rows)
                or exclusion_manifest["source_sha256"] != provenance["original_test_sha256"]
                or any(row["source_split"] != "test" for row in excluded_rows)):
            raise ValueError("Previous evaluation exclusion list mismatch")
        excluded = set(excluded_ids)
        pool = [row for row in source_rows if row["original_id"] not in excluded]
        if settings["count"] > len(pool):
            raise ValueError("Not enough unseen Platinum examples")
        indices = sorted(random.Random(settings["seed"]).sample(range(len(pool)), settings["count"]))
        rows = [pool[i] for i in indices]
        extra = {"dataset": "gsm8k-platinum", "repo_id": provenance["repo_id"],
                 "revision": provenance["revision"], "source_metadata_sha256": digest(metadata_file),
                 "exclusion_sha256": digest(exclusion), "excluded_original_ids": sorted(excluded),
                 "excluded_source_count": len(excluded), "excluded_platinum_count": len(source_rows) - len(pool),
                 "eligible_pool_count": len(pool), "original_ids": [row["original_id"] for row in rows]}
    else:
        source, provenance = prepared_source(settings, root)
        rows = select_examples(source, settings["count"], settings["seed"], settings["split"])
        extra = {"nemo_skills_revision": provenance["nemo_skills_revision"]}
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    manifest = {
        "schema_version": 1, "source_split": settings["split"], "count": len(rows),
        "seed": settings["seed"], "source_sha256": digest(source), **extra,
        "subset_sha256": hashlib.sha256(content.encode()).hexdigest(), "ids": [row["id"] for row in rows],
    }
    return rows, content, manifest


def prepare_subset(config, output_dir=None, root=ROOT):
    settings = data_settings(config, root)
    rows, content, manifest = subset_definition(config, root)
    data_file = settings["path"]
    if output_dir is not None:
        data_file = Path(output_dir) / data_file.name
    files = [(data_file, content), (data_file.with_name("manifest.json"), json.dumps(manifest, indent=2) + "\n")]
    # Check both before writing, including when switching train/test filenames.
    for path, text in files:
        if path.exists() and path.read_text() != text:
            raise ValueError(f"Existing selection differs: {path}. Choose a different --output-dir.")
    for path, text in files:
        freeze_file(path, text)
    return data_file


def validate_selection(data_file, samples, selection, config, root=ROOT):
    expected, _, manifest = subset_definition(config, root)
    if digest(data_file) != manifest["subset_sha256"] or selection != manifest:
        raise ValueError("Dataset does not match the frozen split, count, seed or source")
    if samples != expected:
        raise ValueError("Examples do not match the selected source rows, IDs or split")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pilot/gsm8k.json")
    parser.add_argument("--output-dir", type=Path, help="Override the configured subset directory")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    data_file = prepare_subset(config, args.output_dir)
    settings = data_settings(config)
    print(f"Frozen {settings['count']} {settings['split']} examples: {data_file}")


if __name__ == "__main__":
    main()
