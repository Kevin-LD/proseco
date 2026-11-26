"""Trajectory collection must not change sampler calls, RNG or generated tokens."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
import torch
from test_gsm8k_pilot import ContextModel, FakeModel, FakeBuilder, FakeTokenizer, sampler
from test_gsm8k_baselines import fixture
from scripts.analyze_gsm8k_traces import describe_steps, analyze, normalized_rates, COUNT_FIELDS
from scripts.prepare_gsm8k_trace_cases import prepare, load_cases, METHODS
from scripts.run_gsm8k_traces import collect_one
from scripts.run_gsm8k_experiment import generate_one


class TraceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_detailed_mode_matches_original_golden_outputs_and_inputs(self):
        from generate import generate
        reference = json.loads((ROOT / 'tests/fixtures/periodic_sampler_reference.json').read_text())
        for case in reference['cases']:
            model = ContextModel()
            torch.manual_seed(case['seed'])
            output, nfe, trace = generate(model, torch.tensor([[10, 11]]), detailed_trace=True, **case['kwargs'])
            self.assertEqual(output.tolist(), case['output'])
            self.assertEqual(nfe, case['nfe'])
            self.assertEqual(model.inputs, case['model_inputs'])
            self.assertEqual(len(trace), nfe['predictor_nfe'])
            self.assertEqual(sum(len(step['corrector_iterations']) for step in trace), nfe['corrector_nfe'])
            json.dumps(trace)

    def test_all_schedules_preserve_rng_and_actual_model_calls(self):
        from generate import generate
        for schedule, corrections in [('periodic', 0), ('periodic', 1), ('early', 1), ('late', 1)]:
            results = []
            for trace in [False, True]:
                model = ContextModel()
                torch.manual_seed(42)
                output, nfe, events = generate(model, torch.tensor([[10, 11]]),
                    **{**sampler(8, corrections), 'corrector_schedule': schedule, 'temperature': 0.5}, detailed_trace=trace)
                results.append((output.tolist(), nfe, model.inputs, torch.get_rng_state().tolist()))
            self.assertEqual(results[0], results[1])

    def test_committed_candidate_and_region_counts_are_separate(self):
        run = {'first_eos_position': 3, 'steps': [{
            'block_idx': 1, 'step': 1, 'block_start': 2, 'block_end': 4,
            'before_ids': [[5, 6, 7, 3]], 'masked_before': [[False, False, False, True]],
            'predictor_candidates': [[9, 9, 9, 8]], 'committed_positions': [[3]],
            'after_ids': [[10, 6, 11, 2]],
            'corrector_iterations': [{'iteration': 1, 'input_ids': [[5, 6, 7, 8, 9, 9]],
                                     'output_active_ids': [[10, 6, 11, 2]]}],
            'nfe': {'predictor_nfe': 1, 'corrector_nfe': 1, 'total_nfe': 2}}]}
        event = describe_steps(run, 2)[0]
        self.assertEqual(event['committed_rewrites'], 2)
        self.assertEqual(event['previous_block_rewrites'], 1)
        self.assertEqual(event['current_block_rewrites'], 1)
        self.assertEqual(event['candidate_changes'], 1)
        self.assertEqual(event['new_commits_changed_candidate'], 1)
        self.assertEqual(event['first_eos_before'], None)
        self.assertEqual(event['first_eos_after'], 3)
        self.assertEqual(event['candidate_opportunities'], 1)
        self.assertEqual(event['committed_opportunities'], 3)
        self.assertEqual(event['previous_block_opportunities'], 2)
        self.assertEqual(event['current_block_opportunities'], 1)
        rates = normalized_rates(event)
        self.assertEqual(rates['candidate_change_rate_pct'], 100)
        self.assertAlmostEqual(rates['committed_rewrite_rate_pct'], 200 / 3)
        self.assertEqual(rates['previous_block_rewrite_rate_pct'], 50)
        self.assertEqual(rates['current_block_rewrite_rate_pct'], 100)
        self.assertEqual(rates['changed_candidate_immediate_commit_pct'], 100)

    def test_rate_denominators_skip_uncorrected_steps_and_count_events_once(self):
        step = {'block_idx': 0, 'step': 1, 'block_start': 0, 'block_end': 2,
                'before_ids': [[5, 3]], 'masked_before': [[False, True]],
                'predictor_candidates': [[9, 8]], 'committed_positions': [[1]],
                'after_ids': [[5, 8]], 'corrector_iterations': [],
                'nfe': {'predictor_nfe': 1, 'corrector_nfe': 0, 'total_nfe': 1}}
        event = describe_steps({'steps': [step]}, 2)[0]
        self.assertEqual(event['candidate_opportunities'], 0)
        self.assertEqual(event['committed_opportunities'], 0)
        self.assertTrue(all(value is None for value in normalized_rates(event).values()))
        step['corrector_iterations'] = [
            {'iteration': 1, 'input_ids': [[5, 8]], 'output_active_ids': [[6, 9]]},
            {'iteration': 2, 'input_ids': [[6, 9]], 'output_active_ids': [[5, 8]]},
        ]
        event = describe_steps({'steps': [step]}, 2)[0]
        self.assertEqual(event['corrector_events'], 1)
        self.assertEqual(event['corrector_forwards'], 2)
        self.assertEqual(event['candidate_opportunities'], 1)
        self.assertEqual(event['committed_opportunities'], 1)
        self.assertEqual(event['candidate_changes'], 0)
        self.assertEqual(event['committed_rewrites'], 0)
        self.assertEqual(normalized_rates(event)['candidate_change_rate_pct'], 0)
        self.assertIsNone(normalized_rates(event)['previous_block_rewrite_rate_pct'])

    def test_rates_pool_counts_rather_than_average_question_rates(self):
        first, second = dict.fromkeys(COUNT_FIELDS, 0), dict.fromkeys(COUNT_FIELDS, 0)
        first.update(candidate_changes=1, candidate_opportunities=1, new_commits_changed_candidate=1)
        second.update(candidate_changes=0, candidate_opportunities=9)
        pooled = {key: first[key] + second[key] for key in COUNT_FIELDS}
        self.assertEqual(normalized_rates(pooled)['candidate_change_rate_pct'], 10)
        self.assertEqual(normalized_rates(pooled)['changed_candidate_immediate_commit_pct'], 100)
        with self.assertRaises(ValueError):
            normalized_rates({**pooled, 'candidate_changes': 11})

    def test_collection_eos_reproduction_and_cpu_report(self):
        sample = {'id': 'a', 'configuration': 'periodic', 'problem': 'question', 'expected_answer': 5}
        source = {**sample, **generate_one(FakeModel(eos=True), FakeTokenizer(), FakeBuilder(), sample, sampler(8, 1), 'cpu'),
                  'sample_seed': 42, 'symbolic_correct': False}
        run = collect_one(FakeModel(eos=True), FakeTokenizer(), FakeBuilder(), source, sampler(8, 1), 'cpu')
        self.assertTrue(all(run['verification'].values()))
        self.assertEqual(len(run['steps']), 4)
        self.assertEqual(run['nfe']['total_nfe'], 6)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'periodic').mkdir()
            (root / 'periodic/a.json').write_text(json.dumps(run))
            (root / 'manifest.json').write_text(json.dumps({'cases': [{'id': 'a', 'group': 'both_wrong'}],
                                                         'methods': ['periodic'], 'eos_token_id': 2}))
            report = analyze(root, FakeTokenizer())
            self.assertEqual(report['matched_runs'], 1)
            self.assertTrue((root / 'events.jsonl').exists())
            self.assertTrue((root / 'modification_rates.csv').exists())
            run['verification']['nfe_match'] = False
            (root / 'periodic/a.json').write_text(json.dumps(run))
            report = analyze(root, FakeTokenizer())
            self.assertEqual(report['matched_runs'], 0)
            self.assertIn('不一致', (root / 'report.md').read_text())
            self.assertIn('periodic,0,0,0', (root / 'modification_summary.csv').read_text())

    def test_case_selection_freezes_groups_and_rejects_source_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in METHODS:
                path = fixture(root / 'source', name)
                m = json.loads((path / 'run_manifest.json').read_text())
                m.update(ids=['a', 'b', 'c', 'd'], planned_configurations=METHODS)
                (path / 'run_manifest.json').write_text(json.dumps(m))
                template = json.loads((path / 'results.jsonl').read_text())
                rows = []
                for identifier in m['ids']:
                    correct = identifier in ('a', 'c') if name == 'periodic_256_64' else identifier == 'b'
                    rows.append({**template, 'id': identifier, 'problem': identifier, 'symbolic_correct': correct,
                                 'numeric_parse': {'status': 'rejected' if identifier == 'c' and name != 'periodic_256_64' else 'parsed'}})
                for filename in ['generations.jsonl', 'results.jsonl']:
                    (path / filename).write_text(''.join(json.dumps(row) + '\n' for row in rows))
            selected = prepare(root / 'source', root / 'cases', per_group=1)
            self.assertEqual([row['id'] for row in selected['cases']], ['a', 'b', 'c', 'd'])
            prepare(root / 'source', root / 'cases', per_group=1)
            manifest, rows = load_cases(root / 'cases')
            self.assertEqual(len(rows), 20)
            path = root / 'source' / METHODS[0] / 'results.jsonl'
            path.write_text(path.read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'Source experiment changed'):
                load_cases(root / 'cases')


if __name__ == '__main__':
    unittest.main()
