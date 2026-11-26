#!/usr/bin/env python3
"""Apply the pinned NeMo Skills preprocessing to locally downloaded GSM8K."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "third_party/nemo-skills/nemo_skills/dataset/gsm8k/prepare.py"


def main():
    spec = importlib.util.spec_from_file_location("gsm8k_prepare", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def cached_download(url, destination):
        filename = "gsm8k-" + url.rsplit("/", 1)[-1]
        shutil.copyfile(ROOT / ".cache/downloads" / filename, destination)
        return str(destination), None

    manifest = {"nemo_skills_revision": "da85a881d972e6fec847b90cf553a0bf9bf10638", "splits": {}}
    with patch("urllib.request.urlretrieve", cached_download):
        for split, count in [("train", 7473), ("test", 1319)]:
            module.save_data(split)
            raw = ROOT / ".cache/downloads" / f"gsm8k-{split}.jsonl"
            prepared = SOURCE.parent / f"{split}.jsonl"
            rows = [json.loads(line) for line in prepared.read_text().splitlines()]
            assert len(rows) == count
            manifest["splits"][split] = {
                "count": count, "path": str(prepared.relative_to(ROOT)),
                "raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
                "prepared_sha256": hashlib.sha256(prepared.read_bytes()).hexdigest(),
                "source": f"https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl",
            }
            print(f"{split}: {count} examples prepared offline")
    (ROOT / "outputs/gsm8k-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
