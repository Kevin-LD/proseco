"""CPU checks for budget accounting, EOS, resume and paired pilot reporting."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from scripts.prepare_experiment_data import (
    data_settings, digest, freeze_file, prepare_subset, select_examples, validate_selection,
)
from scripts.run_gsm8k_experiment import (
    append_jsonl, decode_completion, ensure_manifest, generate_one, index_records,
    nfe_budget, read_jsonl, run_configuration,
)
from scripts.analyze_gsm8k_results import create_report, paired_comparison


class FakeModel:
    device = torch.device("cpu")

    def __init__(self, eos=False):
        self.eos = eos
        self.calls = 0
        self.predictor_calls = 0
        self.corrector_positions = []

    def __call__(self, tokens):
        self.calls += 1
        if (tokens == 3).any():
            self.predictor_calls += 1
        else:
            self.corrector_positions.append(self.predictor_calls)
        batch, length = tokens.shape
        logits = torch.full((batch, length, 16), -8.0)
        choices = torch.full((length,), 2) if self.eos else torch.arange(length) % 4 + 5
        logits.scatter_(2, choices[None, :, None].expand(batch, -1, -1), 8.0)
        return SimpleNamespace(logits=logits)


class ContextModel:
    """Input-dependent logits for detecting changes to legacy sampling order."""
    device = torch.device("cpu")

    def __init__(self):
        self.inputs = []

    def __call__(self, tokens):
        self.inputs.append(tokens.tolist())
        batch, length = tokens.shape
        positions = torch.arange(length)[None, :].expand(batch, -1)
        choices = (positions + tokens.sum(dim=1, keepdim=True)) % 5 + 5
        logits = torch.full((batch, length, 16), -3.0)
        confidence = 3.0 + (positions % 3).float() / 4
        logits.scatter_(2, choices[:, :, None], confidence[:, :, None])
        return SimpleNamespace(logits=logits)


class FakeTokenizer:
    eos_token_id = 2

    def __call__(self, text, return_tensors=None):
        return SimpleNamespace(input_ids=torch.tensor([[10, 11]]))

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(value) for value in ids)


class FakeBuilder:
    def fill(self, sample, format_as_string=True):
        return sample["problem"]


class FakeEvaluator:
    async def eval_single(self, sample):
        answer = "5" if sample["generation"] else None
        return {**sample, "predicted_answer": answer,
                "symbolic_correct": answer is not None and sample["expected_answer"] == 5}


class NoGenerationAllowed:
    def __call__(self, *args, **kwargs):
        raise AssertionError("Completed generations must not run again")


def sampler(steps=8, corrections=0):
    return {"steps": steps, "gen_length": 16, "block_length": 8, "mask_id": 3,
            "temperature": 0.0, "remasking": "low_confidence", "threshold": None,
            "max_corrector_steps_per_loop": corrections, "apply_corrector_every_n_steps": 2,
            "early_eos_stopping": True}


class PilotTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory(prefix="proseco-pilot-test-")
        self.root = Path(self.temporary.name)
        self.samples = [
            {"id": f"gsm8k-train-{i:05d}", "source_split": "train", "source_index": i,
             "problem": f"Question {i}: what is 2 + 3?", "expected_answer": 5}
            for i in range(2)
        ]

    def tearDown(self):
        self.temporary.cleanup()

    def write_prepared_sources(self):
        provenance = {"nemo_skills_revision": "fixture", "splits": {}}
        for split, count in [("train", 12), ("test", 13)]:
            path = self.root / "source" / f"{split}.jsonl"
            path.parent.mkdir(exist_ok=True)
            rows = [{"problem": f"{split} question {i}: what is 2 + 3?", "expected_answer": 5,
                     "reference_solution": "2 + 3 = 5."} for i in range(count)]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            provenance["splits"][split] = {"path": str(path.relative_to(self.root)), "prepared_sha256": digest(path)}
        (self.root / "outputs").mkdir(exist_ok=True)
        (self.root / "outputs/gsm8k-manifest.json").write_text(json.dumps(provenance))

    def test_train_test_selection_reproducibility_and_separation(self):
        self.write_prepared_sources()
        train_config = {"data": {"dev_count": 5, "seed": 42}}
        test_config = {"data": {"split": "test", "count": 5, "seed": 42}}
        train_file = prepare_subset(train_config, root=self.root)
        train_bytes = train_file.read_bytes()
        test_file = prepare_subset(test_config, root=self.root)
        test_bytes = test_file.read_bytes()
        self.assertEqual(prepare_subset(test_config, root=self.root), test_file)
        self.assertEqual(test_file.read_bytes(), test_bytes)
        self.assertEqual(train_file.read_bytes(), train_bytes)
        train_rows, test_rows = read_jsonl(train_file), read_jsonl(test_file)
        self.assertFalse({r["id"] for r in train_rows} & {r["id"] for r in test_rows})
        self.assertTrue(all(r["id"].startswith("gsm8k-test-") and r["source_split"] == "test" for r in test_rows))
        selection = json.loads(test_file.with_name("manifest.json").read_text())
        validate_selection(test_file, test_rows, selection, test_config, self.root)
        with self.assertRaises(ValueError):
            validate_selection(train_file, train_rows, json.loads(train_file.with_name("manifest.json").read_text()),
                               test_config, self.root)

    def test_test_selection_rejects_changed_metadata_or_answers(self):
        self.write_prepared_sources()
        config = {"data": {"split": "test", "count": 5, "seed": 42}}
        path = prepare_subset(config, root=self.root)
        selection = json.loads(path.with_name("manifest.json").read_text())
        rows = read_jsonl(path)
        for key, value in [("source_split", "train"), ("count", 4), ("seed", 43),
                           ("subset_sha256", "changed"), ("source_sha256", "changed"),
                           ("nemo_skills_revision", "changed")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_selection(path, rows, {**selection, key: value}, config, self.root)
        rows[0]["expected_answer"] = 999
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        selection["subset_sha256"] = digest(path)
        with self.assertRaises(ValueError):
            validate_selection(path, rows, selection, config, self.root)

    def test_split_change_cannot_overwrite_frozen_directory(self):
        self.write_prepared_sources()
        shared = self.root / "selection"
        train_file = prepare_subset({"data": {"dev_count": 5, "seed": 42}}, shared, self.root)
        original = train_file.read_bytes()
        manifest = (shared / "manifest.json").read_bytes()
        with self.assertRaises(ValueError):
            prepare_subset({"data": {"split": "test", "count": 5, "seed": 42}}, shared, self.root)
        self.assertEqual(train_file.read_bytes(), original)
        self.assertEqual((shared / "manifest.json").read_bytes(), manifest)
        self.assertFalse((shared / "test.jsonl").exists())

    def test_test_configuration_keeps_development_generation_parameters(self):
        pilot = json.loads((ROOT / "configs/pilot/gsm8k_early_late.json").read_text())
        evaluation = json.loads((ROOT / "configs/eval/gsm8k_100.json").read_text())
        for key in ["generation", "configurations", "seed", "warmup_runs"]:
            self.assertEqual(evaluation[key], pilot[key])
        settings = data_settings(evaluation)
        self.assertEqual((settings["split"], settings["count"], settings["seed"]), ("test", 100, 42))
        for values in [{"split": "validation", "count": 5}, {"split": "test", "count": 0},
                       {"split": "test", "count": 5, "dev_count": 4}]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                data_settings({"data": {"seed": 42, **values}})

    def test_test_subset_all_schedules_resume_and_report(self):
        self.write_prepared_sources()
        data_config = {"data": {"split": "test", "count": 5, "seed": 42}}
        data_file = prepare_subset(data_config, root=self.root)
        samples = read_jsonl(data_file)
        ids = [r["id"] for r in samples]
        names = ["periodic_256_64", "early_256_64", "late_256_64"]
        output = self.root / "run"
        manifests = {}
        for name, schedule in zip(names, ["periodic", "early", "late"]):
            parameters = {**sampler(8, 1), "corrector_schedule": schedule}
            manifest = {"configuration": name, "source_split": "test", "dataset_sha256": digest(data_file),
                        "ids": ids, "sampler": parameters, "max_nfe": nfe_budget(parameters),
                        "planned_configurations": names}
            manifests[name] = manifest
            with contextlib.redirect_stdout(io.StringIO()):
                rows = run_configuration(output / name, samples, manifest, parameters,
                                         FakeModel(), FakeTokenizer(), FakeBuilder(), FakeEvaluator(),
                                         "cpu", 42, 1, "test-fixture")
                resumed = run_configuration(output / name, samples, manifest, parameters,
                                            NoGenerationAllowed(), FakeTokenizer(), FakeBuilder(), FakeEvaluator(),
                                            "cpu", 42, 1, "resumed-test-fixture")
            self.assertEqual(rows, resumed)
            self.assertEqual([r["id"] for r in rows], ids)
            self.assertTrue(all(r["source_split"] == "test" for r in rows))
        with self.assertRaises(ValueError):
            ensure_manifest(output / names[0], {**manifests[names[0]], "source_split": "train"})
        report = create_report(output)
        self.assertTrue(report["complete"])
        self.assertEqual(report["source_split"], "test")
        self.assertEqual(len(report["paired_comparisons"]), 3)
        self.assertIn("GSM8K evaluation: test subset", (output / "accuracy_vs_nfe.svg").read_text())

    def test_frozen_training_selection(self):
        source = self.root / "train.jsonl"
        source.write_text("".join(json.dumps({"problem": str(i), "expected_answer": i}) + "\n" for i in range(10)))
        first = select_examples(source, 4, 42)
        self.assertEqual(first, select_examples(source, 4, 42))
        self.assertEqual(len({row["id"] for row in first}), 4)
        self.assertTrue(all(row["source_split"] == "train" for row in first))
        with self.assertRaises(ValueError):
            select_examples(source, 11, 42)
        target = self.root / "selection.json"
        freeze_file(target, "original")
        freeze_file(target, "original")
        with self.assertRaises(ValueError):
            freeze_file(target, "changed")

    def test_all_three_pilot_budgets_and_prompt_preservation(self):
        for steps, corrections, total in [(8, 0, 8), (10, 0, 10), (8, 1, 12)]:
            with self.subTest(steps=steps, corrections=corrections):
                model = FakeModel()
                result = generate_one(model, FakeTokenizer(), FakeBuilder(), self.samples[0],
                                      sampler(steps, corrections), "cpu")
                self.assertEqual(model.calls, total)
                self.assertEqual(result["nfe"], nfe_budget(sampler(steps, corrections)))
                self.assertEqual(len(result["generated_token_ids"]), 16)
                self.assertTrue(result["length_truncated"])
                self.assertGreater(result["generation_seconds"], 0)

    def test_original_block_boundary_eos_stopping(self):
        result = generate_one(FakeModel(eos=True), FakeTokenizer(), FakeBuilder(), self.samples[0], sampler(8, 1), "cpu")
        self.assertEqual(result["nfe"], {"predictor_nfe": 4, "corrector_nfe": 2, "total_nfe": 6})
        self.assertTrue(result["stopped_early"])
        self.assertFalse(result["length_truncated"])
        self.assertEqual(result["generation"], "")
        decoded = decode_completion([5, 2, 6, 2], FakeTokenizer())
        self.assertEqual(decoded["generation"], "5")
        self.assertEqual(decoded["effective_tokens"], 1)

    def test_invalid_budget_rejected(self):
        for values in [{"steps": 9}, {"steps": 0}, {"block_length": 0},
                       {"apply_corrector_every_n_steps": 0}, {"threshold": 0.9},
                       {"corrector_schedule": "unknown"}]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                nfe_budget({**sampler(), **values})

    def test_schedule_slots_and_real_model_calls(self):
        from generate import generate, get_corrector_steps
        expected = {"periodic": [4, 8], "early": [1, 2], "late": [7, 8]}
        prompt = torch.tensor([[10, 11]])
        for schedule, positions in expected.items():
            with self.subTest(schedule=schedule):
                self.assertEqual(list(get_corrector_steps(8, 4, schedule)), positions)
                parameters = {**sampler(16, 1), "apply_corrector_every_n_steps": 4,
                              "corrector_schedule": schedule}
                model = FakeModel()
                output, nfe, trace = generate(model, prompt, tokenizer=FakeTokenizer(),
                                              save_intermediate_outputs=True, **parameters)
                self.assertEqual(model.corrector_positions, positions + [8 + p for p in positions])
                self.assertEqual(model.calls, 20)
                self.assertEqual(nfe, nfe_budget(parameters))
                self.assertTrue(torch.equal(output[:, :2], prompt))
                for block in range(2):
                    self.assertEqual([row["step"] for row in trace
                                      if row["block_idx"] == block and row["applied_corrector"]], positions)
        for schedule, positions in {"periodic": [3, 6], "early": [1, 2], "late": [6, 7]}.items():
            self.assertEqual(list(get_corrector_steps(7, 3, schedule)), positions)
            self.assertEqual(get_corrector_steps(2, 4, schedule), ())

    def test_project_schedule_budgets(self):
        plan = json.loads((ROOT / "configs/pilot/gsm8k_early_late.json").read_text())
        for name, override in plan["configurations"].items():
            with self.subTest(name=name):
                self.assertEqual(nfe_budget({**plan["generation"], **override}),
                                 {"predictor_nfe": 256, "corrector_nfe": 64, "total_nfe": 320})

    def test_all_schedules_preserve_block_boundary_eos_stopping(self):
        for schedule in ["periodic", "early", "late"]:
            with self.subTest(schedule=schedule):
                model = FakeModel(eos=True)
                parameters = {**sampler(16, 1), "apply_corrector_every_n_steps": 4,
                              "corrector_schedule": schedule}
                result = generate_one(model, FakeTokenizer(), FakeBuilder(), self.samples[0], parameters, "cpu")
                self.assertEqual(result["nfe"], {"predictor_nfe": 8, "corrector_nfe": 2, "total_nfe": 10})
                self.assertTrue(result["stopped_early"])
                self.assertFalse(result["length_truncated"])

    def test_default_and_explicit_periodic_match_original_sampler(self):
        from generate import generate
        reference = json.loads((ROOT / "tests/fixtures/periodic_sampler_reference.json").read_text())
        for index, case in enumerate(reference["cases"]):
            for explicit in [False, True]:
                with self.subTest(case=index, explicit=explicit):
                    model = ContextModel()
                    torch.manual_seed(case["seed"])
                    kwargs = dict(case["kwargs"])
                    if explicit:
                        kwargs["corrector_schedule"] = "periodic"
                    output, nfe, _ = generate(model, torch.tensor([[10, 11]]), **kwargs)
                    self.assertEqual(output.tolist(), case["output"])
                    self.assertEqual(nfe, case["nfe"])
                    self.assertEqual(model.inputs, case["model_inputs"])

    def test_early_late_reject_threshold_unmasking(self):
        from generate import generate
        for schedule in ["early", "late"]:
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                generate(FakeModel(), torch.tensor([[10, 11]]),
                         **{**sampler(), "corrector_schedule": schedule, "threshold": 0.9})

    def test_resume_repairs_only_interrupted_tail(self):
        path = self.root / "results.jsonl"
        append_jsonl(path, {"id": "complete"})
        with path.open("ab") as stream:
            stream.write(b'{"id": "interrupted')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(read_jsonl(path, True), [{"id": "complete"}])
        append_jsonl(path, {"id": "next"})
        self.assertEqual(len(read_jsonl(path)), 2)
        path.write_text('{"id":"complete"}')
        read_jsonl(path, True)
        append_jsonl(path, {"id": "next"})
        self.assertEqual(len(read_jsonl(path)), 2)
        path.write_text('not-json\n')
        with self.assertRaises(ValueError):
            read_jsonl(path, True)
        with self.assertRaises(ValueError):
            index_records([{"id": "a"}, {"id": "a"}], {"a"})

    def test_roundtrip_resume_scoring_and_report(self):
        configurations = {"no_correction_256": sampler(8, 0),
                          "no_correction_320": sampler(10, 0), "periodic_256_64": sampler(8, 1)}
        manifests = {}
        for name, parameters in configurations.items():
            manifest = {"configuration": name, "source_split": "train", "dataset_sha256": "fixture",
                        "ids": [row["id"] for row in self.samples], "sampler": parameters,
                        "max_nfe": nfe_budget(parameters), "planned_configurations": list(configurations)}
            manifests[name] = manifest
            with contextlib.redirect_stdout(io.StringIO()):
                rows = run_configuration(self.root / name, self.samples, manifest, parameters,
                                         FakeModel(), FakeTokenizer(), FakeBuilder(), FakeEvaluator(),
                                         "cpu", 42, 1, "fixture")
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["symbolic_correct"] for row in rows))
        name = "periodic_256_64"
        results_file = self.root / name / "results.jsonl"
        first = read_jsonl(results_file)[0]
        # Both generations were saved, but only one scored result survived.
        results_file.write_text(json.dumps(first) + "\n")
        with contextlib.redirect_stdout(io.StringIO()):
            rows = run_configuration(self.root / name, self.samples, manifests[name], configurations[name],
                                     NoGenerationAllowed(), FakeTokenizer(), FakeBuilder(), FakeEvaluator(),
                                     "cpu", 42, 1, "resume-fixture")
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(read_jsonl(self.root / name / "generations.jsonl")), 2)
        self.assertEqual(len(read_jsonl(self.root / name / "timing_sessions.jsonl")), 1)
        with self.assertRaises(ValueError):
            ensure_manifest(self.root / name, {**manifests[name], "dataset_sha256": "different"})
        report = create_report(self.root)
        self.assertTrue(report["complete"])
        self.assertEqual(len(report["configurations"]), 3)
        self.assertEqual(len(report["paired_comparisons"]), 3)
        self.assertTrue((self.root / "accuracy_vs_nfe.png").stat().st_size > 1000)
        self.assertTrue((self.root / "review_candidates.txt").exists())
        self.assertEqual([row["mean_total_nfe"] for row in report["configurations"]], [8, 10, 12])

    def test_paired_bootstrap_uses_matching_question_ids(self):
        a = [{**row, "symbolic_correct": True} for row in self.samples]
        b = [{**row, "symbolic_correct": False} for row in reversed(self.samples)]
        result = paired_comparison(a, b, repeats=100)
        self.assertEqual(result["accuracy_difference_pp_a_minus_b"], 100)
        self.assertEqual([result["ci95_low_pp"], result["ci95_high_pp"]], [100, 100])
        self.assertEqual(result["only_a_correct"], 2)
        b[0]["problem"] = "different question"
        with self.assertRaises(ValueError):
            paired_comparison(a, b)

    def test_early_late_report_and_periodic_review_reference(self):
        names = ["periodic_256_64", "early_256_64", "late_256_64"]
        for name, schedule in zip(names, ["periodic", "early", "late"]):
            parameters = {**sampler(16, 1), "apply_corrector_every_n_steps": 4,
                          "corrector_schedule": schedule}
            manifest = {"configuration": name, "source_split": "train", "dataset_sha256": "fixture",
                        "ids": [row["id"] for row in self.samples], "sampler": parameters,
                        "max_nfe": nfe_budget(parameters), "planned_configurations": names}
            with contextlib.redirect_stdout(io.StringIO()):
                run_configuration(self.root / name, self.samples, manifest, parameters,
                                  FakeModel(), FakeTokenizer(), FakeBuilder(), FakeEvaluator(),
                                  "cpu", 42, 1, "fixture")
        report = create_report(self.root)
        self.assertTrue(report["complete"])
        self.assertEqual(len(report["paired_comparisons"]), 3)
        self.assertTrue(all(row["mean_total_nfe"] == 20 for row in report["configurations"]))
        text = (self.root / "review_candidates.txt").read_text()
        self.assertIn("Comparison: early_256_64 vs periodic_256_64", text)
        self.assertIn("Comparison: late_256_64 vs periodic_256_64", text)


if __name__ == "__main__":
    unittest.main()
