"""Scoring migration, immutable CPU reevaluation and cross-run comparison."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import gsm8k_scoring as v2, gsm8k_scoring_v1 as v1
from scripts.rescore_gsm8k_results import rescore, source_hashes
from scripts.analyze_gsm8k_results import combine_reports
from scripts.run_gsm8k_experiment import nfe_budget, sha256


def fixture(root, name='periodic_256_64', module=v1, seed=42):
    directory = root / name
    directory.mkdir(parents=True)
    config = json.loads((ROOT / 'configs/eval/gsm8k_platinum_200_baselines.json').read_text())
    sampler = {**config['generation'], 'corrector_schedule': 'periodic'}
    if name.startswith('no_correction'):
        sampler.update(config['configurations'][name])
    manifest = {'configuration': name, 'ids': ['a'], 'source_split': 'test', 'dataset': 'gsm8k-platinum',
                'dataset_sha256': 'same-dataset', 'planned_configurations': [name], 'sampler': sampler,
                'max_nfe': nfe_budget(sampler), 'scoring_method': module.METHOD, 'scoring_policy': module.POLICY,
                'scoring_code_sha256': sha256(module.__file__), 'runner_sha256': module.METHOD,
                'model_manifest_sha256': 'model', 'seed': 42}
    generation = {'id': 'a', 'configuration': name, 'problem': 'Thickness?', 'expected_answer': 188,
                  'generation': r'\boxed{188\text{ mm}}', 'generated_token_ids': [1, 2],
                  'nfe': {'predictor_nfe': 8, 'corrector_nfe': 0, 'total_nfe': 8},
                  'generation_seconds': 1.234, 'effective_tokens': 2, 'length_truncated': False,
                  'peak_memory_allocated_bytes': 1024, 'sample_seed': seed, 'prompt_tokens': 3,
                  'prompt_sha256': 'prompt'}
    parsed = module.parse_final_numeric(generation['generation'])
    correct = parsed['value'] == '188'
    result = {**generation, 'symbolic_correct': correct, 'numeric_symbolic_correct': correct,
              'numeric_parse': parsed, 'predicted_answer': parsed['value'], 'scoring_method': module.METHOD,
              'answer_extraction_failed': not correct, 'grading_seconds': 0.123,
              'legacy_symbolic_correct': True, 'legacy_predicted_answer': '188',
              'legacy_answer_extraction_failed': False}
    for filename, value in [('run_manifest.json', manifest), ('generations.jsonl', generation), ('results.jsonl', result)]:
        (directory / filename).write_text(json.dumps(value) + '\n')
    return directory


class BaselineTests(unittest.TestCase):
    def test_v2_units_and_v1_frozen(self):
        for unit in ['mm', 'millimeter', 'millimeters', 'millimetre', 'millimetres']:
            self.assertEqual(v2.parse_final_numeric(r'\boxed{188\text{ ' + unit + '}}')['value'], '188')
        self.assertEqual(v1.parse_final_numeric(r'\boxed{188\text{ mm}}')['status'], 'rejected')
        for text in [r'\boxed{188\text{\]}}', r'\boxed{188\text{ mm or 189}}']:
            self.assertEqual(v2.parse_final_numeric(text)['status'], 'rejected')

    def test_baseline_config_preserves_cohort_and_generation_settings(self):
        original = json.loads((ROOT / 'configs/eval/gsm8k_platinum_200.json').read_text())
        baseline = json.loads((ROOT / 'configs/eval/gsm8k_platinum_200_baselines.json').read_text())
        self.assertEqual(original['data'], baseline['data'])
        self.assertEqual(original['generation'], baseline['generation'])
        self.assertEqual(original['seed'], baseline['seed'])
        for name, expected in [('no_correction_256', 256), ('no_correction_320', 320)]:
            budget = nfe_budget({**baseline['generation'], **baseline['configurations'][name]})
            self.assertEqual(budget, {'predictor_nfe': expected, 'corrector_nfe': 0, 'total_nfe': expected})

    def test_rescore_keeps_generation_legacy_and_sources_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'source'
            path = fixture(source)
            before = source_hashes(source)
            report = rescore(source, root / 'new')
            self.assertEqual(report['configurations'][0]['accuracy_pct'], 100)
            self.assertEqual(source_hashes(source), before)
            revised = json.loads((root / 'new' / path.name / 'results.jsonl').read_text())
            original = json.loads((path / 'results.jsonl').read_text())
            for key in json.loads((path / 'generations.jsonl').read_text()):
                self.assertEqual(revised[key], original[key])
            for key in ['legacy_symbolic_correct', 'legacy_predicted_answer', 'legacy_answer_extraction_failed']:
                self.assertEqual(revised[key], original[key])
            self.assertFalse(revised['original_symbolic_correct'])
            self.assertTrue(revised['symbolic_correct'])
            with self.assertRaises(ValueError):
                rescore(source, source)

    def test_comparison_checks_inputs_and_can_repeat(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / 'old')
            rescore(root / 'old', root / 'rescored')
            path = fixture(root / 'baseline', 'no_correction_320', v2)
            before = source_hashes(root / 'baseline')
            report = combine_reports([root / 'rescored', root / 'baseline'], root / 'comparison')
            self.assertTrue(report['complete'])
            self.assertEqual(len(report['configurations']), 2)
            combine_reports([root / 'rescored', root / 'baseline'], root / 'comparison')
            self.assertEqual(source_hashes(root / 'baseline'), before)
            (root / 'baseline' / 'sessions.jsonl').write_text('{"restart": true}\n')
            combine_reports([root / 'rescored', root / 'baseline'], root / 'comparison')
            manifest_path = path / 'run_manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest['model_manifest_sha256'] = 'different-model'
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                combine_reports([root / 'rescored', root / 'baseline'], root / 'bad-model')

    def test_missing_results_and_seed_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = fixture(root / 'a', module=v2)
            second = fixture(root / 'b', 'no_correction_256', v2, seed=99)
            with self.assertRaisesRegex(ValueError, 'seed or prompt'):
                combine_reports([root / 'a', root / 'b'], root / 'bad-seed')
            (first / 'results.jsonl').write_text('')
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                combine_reports([root / 'a', root / 'b'], root / 'bad-incomplete')


if __name__ == '__main__':
    unittest.main()
