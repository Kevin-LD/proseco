"""Retrospective scoring must change evaluation labels, never model responses."""
import contextlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.rescore_gsm8k_platinum import load_inputs, rescore_runs
from scripts.run_gsm8k_experiment import read_jsonl, sha256
from scripts.prepare_experiment_data import prepare_subset, validate_selection


class NumericEvaluator:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    async def eval_single(self, row):
        if self.fail:
            raise AssertionError("A completed reevaluation must reuse its scores")
        self.calls += 1
        match = re.search(r"\\boxed\{(\d+)\}", row["generation"])
        answer = match.group(1) if match else None
        return {**row, "predicted_answer": answer,
                "symbolic_correct": answer is not None and int(answer) == row["expected_answer"]}


class PlatinumTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="proseco-rescore-test-")
        self.root = Path(self.temporary.name)
        self.source = self.root / "source_runs"
        self.output = self.root / "rescored"
        self.subset_file = self.root / "subset/test.jsonl"
        self.platinum = self.root / "platinum/prepared"
        self.identity = {"nemo_grader_sha256": "fixture-grader", "versions": {"math-verify": "fixture"}}
        self.names = ["periodic_256_64", "early_256_64", "late_256_64"]
        self.samples = [{"id": f"gsm8k-test-{i:05d}", "source_index": i, "source_split": "test",
                         "problem": f"Question {i}", "expected_answer": answer,
                         "reference_solution": f"Original solution {i}"}
                        for i, answer in enumerate([5, 9, 7, 11])]
        self.ids = [row["id"] for row in self.samples]
        self.write_rows(self.subset_file, self.samples)
        self.write_json(self.subset_file.with_name("manifest.json"), {
            "source_split": "test", "subset_sha256": sha256(self.subset_file), "ids": self.ids,
            "count": 4, "source_sha256": "original-full-test-sha",
        })
        clean = [{**row, "id": f"gsm8k-platinum-test-{i:05d}", "original_id": row["id"],
                  "expected_answer": 4 if i == 1 else row["expected_answer"],
                  "reference_solution": f"Clean solution {i}", "cleaning_status": "revised" if i == 1 else "consensus"}
                 for i, row in enumerate(self.samples[:3])]
        self.write_rows(self.platinum / "test.jsonl", clean)
        parquet = self.platinum.parent / "main/test-00000-of-00001.parquet"
        parquet.parent.mkdir(parents=True)
        parquet.write_bytes(b"Raw snapshot fixture; only the checksum is used in retrospective scoring")
        self.write_json(self.platinum.parent / "download_manifest.json", {"id": "madrylab/gsm8k-platinum", "sha": "fixture-pin"})
        self.write_json(self.platinum / "manifest.json", {
            "repo_id": "madrylab/gsm8k-platinum", "revision": "fixture-pin", "count": 3,
            "prepared_sha256": sha256(self.platinum / "test.jsonl"), "parquet_sha256": sha256(parquet),
            "original_test_sha256": "original-full-test-sha", "unmatched_questions": 0, "exact_question_matches": 3,
        })
        entries = [{"original_id": row["id"], "original_answer": row["expected_answer"],
                    "status": "excluded_by_platinum" if i == 3 else "retained_relabeled" if i == 1 else "retained_unchanged",
                    "platinum_id": clean[i]["id"] if i < 3 else None,
                    "platinum_answer": clean[i]["expected_answer"] if i < 3 else None,
                    "cleaning_status": clean[i]["cleaning_status"] if i < 3 else None}
                   for i, row in enumerate(self.samples)]
        self.write_json(self.platinum / "alignment_existing_100.json", {
            "platinum_revision": "fixture-pin", "source_subset_sha256": sha256(self.subset_file),
            "counts": {"retained_unchanged": 2, "retained_relabeled": 1, "excluded_by_platinum": 1}, "examples": entries,
        })
        predictions = [[5, 4, 8, 10], [6, 4, 7, 11], [5, 4, 7, 11]]
        for name, answers in zip(self.names, predictions):
            directory = self.source / name
            manifest = {
                "configuration": name, "source_split": "test", "source_dataset_sha256": "original-full-test-sha",
                "dataset_sha256": sha256(self.subset_file), "ids": self.ids, "planned_configurations": self.names,
                "versions": self.identity["versions"], "nemo_grader_sha256": "fixture-grader",
                "sampler": {"corrector_schedule": name.split('_')[0]},
                "max_nfe": {"predictor_nfe": 256, "corrector_nfe": 64, "total_nfe": 320},
            }
            self.write_json(directory / "run_manifest.json", manifest)
            generations, results = [], []
            for row, answer in zip(self.samples, answers):
                generation = {**row, "configuration": name, "generation": rf"\boxed{{{answer}}}",
                              "nfe": {"predictor_nfe": 8, "corrector_nfe": 2, "total_nfe": 10},
                              "generation_seconds": 1.25 + row["source_index"], "generated_token_ids": [10, answer, 2],
                              "peak_memory_allocated_bytes": 1024, "effective_tokens": 2, "length_truncated": False}
                generations.append(generation)
                results.append({**generation, "predicted_answer": str(answer), "symbolic_correct": answer == row["expected_answer"],
                                "answer_extraction_failed": False, "grading_seconds": 0.01})
            self.write_rows(directory / "generations.jsonl", generations)
            self.write_rows(directory / "results.jsonl", results)

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def write_json(path, content):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content) + "\n")

    @staticmethod
    def write_rows(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def run_rescore(self, evaluator):
        with contextlib.redirect_stdout(io.StringIO()):
            return rescore_runs(self.source, self.platinum, self.subset_file, self.output, evaluator, self.identity)

    def test_shared_subset_relabel_and_unchanged_generation_measurements(self):
        original_hashes = {str(path): sha256(path) for path in self.source.rglob("*") if path.is_file()}
        evaluator = NumericEvaluator()
        with patch("scripts.run_gsm8k_experiment.generate_one", side_effect=AssertionError("No model inference allowed")):
            report = self.run_rescore(evaluator)
        self.assertEqual(evaluator.calls, 9)
        self.assertTrue(report["complete"])
        self.assertTrue(report["generation_reused"])
        for name in self.names:
            original = {row["id"]: row for row in read_jsonl(self.source / name / "generations.jsonl")}
            rescored = read_jsonl(self.output / name / "results.jsonl")
            self.assertEqual([row["id"] for row in rescored], self.ids[:3])
            for row in rescored:
                for key in original[row["id"]].keys() - {"expected_answer", "reference_solution"}:
                    self.assertEqual(row[key], original[row["id"]][key])
            self.assertEqual(rescored[1]["original_expected_answer"], 9)
            self.assertEqual(rescored[1]["expected_answer"], 4)
            self.assertFalse(rescored[1]["original_symbolic_correct"])
            self.assertTrue(rescored[1]["symbolic_correct"])
        after = {str(path): sha256(path) for path in self.source.rglob("*") if path.is_file()}
        self.assertEqual(original_hashes, after)
        comparison = {row["configuration"]: row for row in report["before_after"]}
        self.assertEqual(comparison[self.names[0]]["original_correct"], 1)
        self.assertEqual(comparison[self.names[0]]["retained_old_label_correct"], 1)
        self.assertEqual(comparison[self.names[0]]["retained_platinum_correct"], 2)
        self.assertEqual(comparison[self.names[1]]["excluded_original_correct"], 1)
        self.assertTrue(all(row["unchanged_label_score_changes"] == 0 for row in comparison.values()))
        self.assertIn("retrospective aligned subset", (self.output / "accuracy_vs_nfe.svg").read_text())
        self.assertTrue((self.output / "grading_review_candidates.jsonl").exists())

    def test_rerun_reuses_completed_scores(self):
        self.run_rescore(NumericEvaluator())
        before = {name: (self.output / name / "results.jsonl").read_bytes() for name in self.names}
        self.run_rescore(NumericEvaluator(fail=True))
        self.assertEqual(before, {name: (self.output / name / "results.jsonl").read_bytes() for name in self.names})

    def test_wrong_alignment_rejected_before_writes(self):
        path = self.platinum / "alignment_existing_100.json"
        alignment = json.loads(path.read_text())
        alignment["examples"][1]["platinum_answer"] = 100
        self.write_json(path, alignment)
        with self.assertRaises(ValueError):
            self.run_rescore(NumericEvaluator())
        self.assertFalse(self.output.exists())

    def test_modified_source_generation_measurement_rejected(self):
        path = self.source / self.names[0] / "results.jsonl"
        rows = read_jsonl(path)
        rows[0]["generation_seconds"] = 99
        self.write_rows(path, rows)
        with self.assertRaises(ValueError):
            self.run_rescore(NumericEvaluator())
        self.assertFalse(self.output.exists())

    def test_grader_change_and_overwriting_source_rejected(self):
        changed = {**self.identity, "nemo_grader_sha256": "different-grader"}
        with self.assertRaises(ValueError):
            load_inputs(self.source, self.platinum, self.subset_file, changed)
        with self.assertRaises(ValueError):
            rescore_runs(self.source, self.platinum, self.subset_file, self.source, NumericEvaluator(), self.identity)

    def test_platinum_sampling_excludes_previous_ids_and_is_reproducible(self):
        clean = read_jsonl(self.platinum / "test.jsonl")
        for index in range(5):
            clean.append({"id": f"gsm8k-platinum-test-{index + 3:05d}", "source_index": index + 3,
                          "original_id": f"gsm8k-test-{index + 10:05d}", "source_split": "test",
                          "problem": f"New question {index}", "expected_answer": 5,
                          "reference_solution": "2 + 3 = 5.", "cleaning_status": "consensus"})
        self.write_rows(self.platinum / "test.jsonl", clean)
        metadata_file = self.platinum / "manifest.json"
        metadata = json.loads(metadata_file.read_text())
        metadata.update(count=8, exact_question_matches=8, prepared_sha256=sha256(self.platinum / "test.jsonl"))
        self.write_json(metadata_file, metadata)
        config = {"data": {"dataset": "gsm8k-platinum", "split": "test", "count": 3, "seed": 42,
                           "source_directory": "platinum/prepared", "exclude_original_ids_from": "subset/test.jsonl"}}
        path = prepare_subset(config, root=self.root)
        before = path.read_bytes()
        self.assertEqual(prepare_subset(config, root=self.root).read_bytes(), before)
        rows = read_jsonl(path)
        selection = json.loads(path.with_name("manifest.json").read_text())
        self.assertEqual(selection["eligible_pool_count"], 5)
        self.assertEqual(selection["excluded_platinum_count"], 3)
        self.assertFalse({row["original_id"] for row in rows} & set(self.ids))
        validate_selection(path, rows, selection, config, self.root)
        with self.assertRaises(ValueError):
            validate_selection(path, rows, {**selection, "eligible_pool_count": 6}, config, self.root)
        excluded = read_jsonl(self.subset_file)
        excluded[0]["id"] = "changed"
        self.write_rows(self.subset_file, excluded)
        with self.assertRaises(ValueError):
            prepare_subset(config, root=self.root)

    def test_200_configuration_keeps_the_frozen_sampler_parameters(self):
        previous = json.loads((ROOT / "configs/eval/gsm8k_100.json").read_text())
        current = json.loads((ROOT / "configs/eval/gsm8k_platinum_200.json").read_text())
        for key in ["generation", "configurations", "seed", "warmup_runs"]:
            self.assertEqual(previous[key], current[key])
        self.assertEqual(current["data"]["count"], 200)
        self.assertEqual(current["scoring"], "numeric_equivalence_v1")


if __name__ == "__main__":
    unittest.main()
