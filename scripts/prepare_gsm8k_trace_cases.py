#!/usr/bin/env python3
"""Freeze outcome-stratified cases for exploratory trajectory inspection."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_experiment_data import freeze_file
from scripts.rescore_gsm8k_results import load_complete_run
from scripts.run_gsm8k_experiment import sha256

METHODS = ['no_correction_256', 'no_correction_320', 'periodic_256_64', 'early_256_64', 'late_256_64']


def prepare(source, destination, per_group=3):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if per_group < 1:
        raise ValueError('per_group must be positive')
    runs = {name: load_complete_run(source / name) for name in METHODS}
    periodic, baseline = runs['periodic_256_64'][2], runs['no_correction_320'][2]
    if any(run[0]['ids'] != runs[METHODS[0]][0]['ids'] for run in runs.values()):
        raise ValueError('Different source cohorts')
    groups = {key: [] for key in ['periodic_win_numeric', 'baseline_win_numeric', 'periodic_win_parse', 'both_wrong']}
    for identifier in sorted(periodic):
        a, b = periodic[identifier], baseline[identifier]
        if a['symbolic_correct'] and not b['symbolic_correct']:
            group = 'periodic_win_numeric' if b['numeric_parse']['status'] == 'parsed' else 'periodic_win_parse'
        elif b['symbolic_correct'] and not a['symbolic_correct'] and a['numeric_parse']['status'] == 'parsed':
            group = 'baseline_win_numeric'
        elif not a['symbolic_correct'] and not b['symbolic_correct']:
            group = 'both_wrong'
        else:
            continue
        groups[group].append(identifier)
    if any(len(ids) < per_group for ids in groups.values()):
        raise ValueError(f'Insufficient cases: { {key: len(ids) for key, ids in groups.items()} }')
    cases = [{'id': identifier, 'group': group} for group, ids in groups.items() for identifier in ids[:per_group]]
    ids = [case['id'] for case in cases]
    records = []
    for name, (_, _, rows) in runs.items():
        for identifier in ids:
            row = rows[identifier]
            reference = periodic[identifier]
            if any(row[key] != reference[key] for key in ['problem', 'expected_answer', 'sample_seed', 'prompt_sha256', 'prompt_tokens']):
                raise ValueError(f'Question/prompt/seed mismatch: {identifier}')
            records.append(row)
    payload = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records)
    hashes = {str(path.relative_to(source)): sha256(path) for name in METHODS for path in
              [source / name / filename for filename in ['run_manifest.json', 'generations.jsonl', 'results.jsonl']]}
    manifest = {'schema_version': 1, 'purpose': 'exploratory outcome-stratified trajectory analysis, not an accuracy estimate',
                'source': str(source), 'source_hashes': hashes, 'methods': METHODS,
                'selection': 'first IDs in lexical order within each group; comparison is Periodic vs no-correction 320',
                'available_counts': {key: len(value) for key, value in groups.items()},
                'cases': cases, 'per_group': per_group,
                'source_manifests': {name: run[0] for name, run in runs.items()}}
    import hashlib
    manifest['records_sha256'] = hashlib.sha256(payload.encode()).hexdigest()
    freeze_file(destination / 'source_records.jsonl', payload)
    freeze_file(destination / 'manifest.json', json.dumps(manifest, indent=2) + '\n')
    return manifest


def load_cases(directory, check_source=True):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if sha256(directory / 'source_records.jsonl') != manifest['records_sha256']:
        raise ValueError('Frozen source records changed')
    if check_source and any(sha256(Path(manifest['source']) / name) != value for name, value in manifest['source_hashes'].items()):
        raise ValueError('Source experiment changed since case selection')
    from scripts.run_gsm8k_experiment import read_jsonl
    records = read_jsonl(directory / 'source_records.jsonl')
    expected = {(name, case['id']) for name in manifest['methods'] for case in manifest['cases']}
    indexed = {(row['configuration'], row['id']): row for row in records}
    if len(indexed) != len(records) or set(indexed) != expected:
        raise ValueError('Missing or duplicate frozen records')
    return manifest, indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=ROOT / 'outputs/gsm8k_platinum_test_200_comparison')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/experiments/gsm8k_platinum_trace12')
    args = parser.parse_args()
    manifest = prepare(args.source_dir, args.output_dir)
    print(json.dumps({'cases': manifest['cases'], 'available_counts': manifest['available_counts']}, indent=2))


if __name__ == '__main__':
    main()
