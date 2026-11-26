"""Numeric equivalence, answer boundaries, unsafe input and dual-score reports."""
import asyncio
from fractions import Fraction
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.gsm8k_scoring import METHOD, NumericEquivalenceEvaluator, parse_final_numeric
from scripts.run_gsm8k_experiment import grade_one
from scripts.analyze_gsm8k_results import create_report


class AlwaysWrongLegacy:
    async def eval_single(self, row):
        return {**row, "predicted_answer": "legacy-candidate", "symbolic_correct": False}


class ScoringTests(unittest.TestCase):
    def test_exact_numeric_forms(self):
        cases = {
            r"\boxed{\frac{88{,}000}{11}}": "8000",
            r"\boxed{\displaystyle \frac{450}{9}\text{ dollars per day}\approx \$50.00}": "50",
            r"\boxed{\frac{1}{\frac{2}{3}}}": "3/2",
            r"\boxed{-0.125}": "-1/8", r"\boxed{1,234.50}": "2469/2",
            r"\boxed{100\text{ km}}": "100", r"\boxed{98\mathrm{ft}^{2}}": "98",
            r"\boxed{50 dollars per day}": "50", r"\boxed{1e3}": "1000",
            r"\boxed{2(9+40)=98}": "98", r"\boxed{50\%}": "50",
            r"\boxed{50%}": "50", r"\boxed{2^3}": "8",
        }
        for text, value in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_final_numeric(text)["value"], value)

    def test_never_search_reasoning_or_choose_a_matching_number(self):
        cases = [r"The calculation is 2+3=5. No final answer.",
                 r"\boxed{5", r"\boxed{5 or 6}", r"\boxed{5=6}",
                 r"\boxed{5\approx 6}", r"\boxed{\frac{1}{3}\approx 0.33}",
                 r"\boxed{5 or \boxed{6}}",
                 r"\boxed{1,00}", r"\boxed{\77.00}", r"\boxed{5\text{ or six}}",
                 r"\boxed{5\text{ not correct}}", r"\boxed{1/0}", r"\boxed{2^1000}",
                 r"\boxed{1e1000000}", r"\boxed{__import__('os').system('false')}"]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(parse_final_numeric(text)["status"], "rejected")
        self.assertEqual(parse_final_numeric(r"\boxed{5} then final \boxed{6}")["value"], "6")
        self.assertEqual(parse_final_numeric(r"\boxed{5} then final \boxed{")["status"], "rejected")

    def test_numeric_score_independent_of_expected_answer_and_preserves_legacy(self):
        evaluator = NumericEquivalenceEvaluator(AlwaysWrongLegacy())
        for expected, correct in [(8000, True), (9000, False)]:
            row = {"generation": r"\boxed{\frac{88{,}000}{11}}", "expected_answer": expected}
            result = grade_one(evaluator, row)
            self.assertEqual(result["symbolic_correct"], correct)
            self.assertFalse(result["legacy_symbolic_correct"])
            self.assertEqual(result["legacy_predicted_answer"], "legacy-candidate")
            self.assertEqual(result["predicted_answer"], "8000")
            self.assertFalse(result["answer_extraction_failed"])

    def test_known_examples_with_real_original_evaluator(self):
        from nemo_skills.evaluation.evaluator import get_evaluator_class
        evaluator = NumericEquivalenceEvaluator(get_evaluator_class("math", {}))
        for generation, expected, correct in [
            (r"\boxed{\frac{88{,}000}{11}}", 8000, True),
            (r"\boxed{\displaystyle \frac{450}{9}\text{ dollars per day}\approx \$50.00}", 50, True),
            (r"\boxed{\frac{88{,}000}{11}}", 7000, False),
            (r"\boxed{5=6}", 6, False),
            (r"Reasoning: answer 5. \boxed{6}", 5, False),
        ]:
            with self.subTest(generation=generation, expected=expected):
                result = asyncio.run(evaluator.eval_single({"generation": generation, "expected_answer": expected}))
                self.assertEqual(result["symbolic_correct"], correct)
                self.assertIn("legacy_symbolic_correct", result)

    def test_dual_summary_and_both_paired_comparisons(self):
        with tempfile.TemporaryDirectory(prefix="proseco-dual-score-") as temp:
            root = Path(temp)
            names = ["periodic_256_64", "early_256_64"]
            for name in names:
                directory = root / name
                directory.mkdir()
                manifest = {"configuration": name, "ids": ["a"], "source_split": "test",
                            "dataset": "gsm8k-platinum", "scoring_method": METHOD, "dataset_sha256": "fixture",
                            "planned_configurations": names, "max_nfe": {"total_nfe": 320}}
                (directory / "run_manifest.json").write_text(json.dumps(manifest))
                row = {"id": "a", "problem": "question", "configuration": name, "expected_answer": 8000,
                       "generation": r"\boxed{\frac{88{,}000}{11}}", "symbolic_correct": True,
                       "numeric_symbolic_correct": True, "legacy_symbolic_correct": False,
                       "legacy_predicted_answer": "legacy", "numeric_parse": {"status": "parsed", "value": "8000"},
                       "nfe": {"predictor_nfe": 8, "corrector_nfe": 2, "total_nfe": 10},
                       "generation_seconds": 1.0, "grading_seconds": 0.01, "effective_tokens": 20,
                       "peak_memory_allocated_bytes": 1024, "answer_extraction_failed": False, "length_truncated": False}
                (directory / "results.jsonl").write_text(json.dumps(row) + "\n")
            report = create_report(root)
            self.assertTrue(report["complete"])
            self.assertEqual(report["configurations"][0]["accuracy_pct"], 100)
            self.assertEqual(report["configurations"][0]["legacy_accuracy_pct"], 0)
            self.assertEqual(len(report["legacy_paired_comparisons"]), 1)
            self.assertEqual(len((root / "scoring_disagreements.jsonl").read_text().splitlines()), 2)
            self.assertIn("GSM8K-Platinum: unseen test subset", (root / "accuracy_vs_nfe.svg").read_text())


if __name__ == "__main__":
    unittest.main()
