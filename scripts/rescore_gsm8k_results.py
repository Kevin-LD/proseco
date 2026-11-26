#!/usr/bin/env python3
"""Regrade complete numeric-scored runs on CPU, preserving their generation records."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.gsm8k_scoring import METHOD, POLICY, parse_final_numeric
from scripts import gsm8k_scoring_v1
from scripts.run_gsm8k_experiment import read_jsonl, index_records, sha256, ensure_manifest
from scripts.analyze_gsm8k_results import create_report, write_csv


def load_complete_run(path):
    manifest = json.loads((path / 'run_manifest.json').read_text())
    ids = manifest['ids']
    if path.name != manifest['configuration'] or len(set(ids)) != len(ids):
        raise ValueError('Invalid run identity or duplicate manifest IDs')
    generations = index_records(read_jsonl(path / 'generations.jsonl'), ids)
    results = index_records(read_jsonl(path / 'results.jsonl'), ids)
    if set(generations) != set(ids) or set(results) != set(ids):
        raise ValueError(f'Incomplete source run: {path}')
    for identifier in ids:
        if any(results[identifier].get(key) != value for key, value in generations[identifier].items()):
            raise ValueError(f'Generation/result mismatch: {identifier}')
        row = results[identifier]
        if row['configuration'] != manifest['configuration'] or row.get('scoring_method') != manifest.get('scoring_method'):
            raise ValueError('Mixed configuration/scoring protocol')
    return manifest, generations, results


def source_hashes(source):
    return {str(path.relative_to(source)): sha256(path) for path in sorted(source.rglob('*')) if path.is_file()}


def rescore(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Source and output directories must be separate')
    if destination.exists():
        raise ValueError('Use a new output directory for reevaluation')
    before = source_hashes(source)
    runs = [load_complete_run(path.parent) for path in sorted(source.glob('*/run_manifest.json'))]
    if not runs:
        raise ValueError('No source runs')
    expected_names = set(runs[0][0]['planned_configurations'])
    if {run[0]['configuration'] for run in runs} != expected_names:
        raise ValueError('Missing source configuration')
    common = [{key: value for key, value in run[0].items()
               if key not in {'configuration', 'sampler', 'max_nfe'}} for run in runs]
    if any(value != common[0] for value in common[1:]):
        raise ValueError('Incompatible source protocols')
    scoring_files = {gsm8k_scoring_v1.METHOD: Path(gsm8k_scoring_v1.__file__),
                     METHOD: ROOT / 'scripts/gsm8k_scoring.py'}
    for manifest, _, _ in runs:
        scoring_file = scoring_files.get(manifest.get('scoring_method'))
        if scoring_file is None or manifest.get('scoring_code_sha256') != sha256(scoring_file):
            raise ValueError('Unknown or changed source scoring implementation')
    changes, counts = [], []
    # Validate every source before creating output. Legacy scores are copied verbatim.
    prepared = []
    for manifest, generations, results in runs:
        output_rows = []
        for identifier in manifest['ids']:
            row = results[identifier]
            if not {'legacy_symbolic_correct', 'legacy_predicted_answer', 'legacy_answer_extraction_failed'} <= row.keys():
                raise ValueError('Source must contain preserved legacy scores')
            start = time.perf_counter()
            parsed = parse_final_numeric(row['generation'])
            correct = parsed['value'] is not None and Fraction(parsed['value']) == Fraction(str(row['expected_answer']).replace(',', ''))
            revised = {**row, 'original_symbolic_correct': row['symbolic_correct'],
                       'original_predicted_answer': row['predicted_answer'],
                       'original_numeric_parse': row.get('numeric_parse'),
                       'original_scoring_method': row['scoring_method'],
                       'original_grading_seconds': row['grading_seconds'],
                       'symbolic_correct': correct, 'numeric_symbolic_correct': correct,
                       'predicted_answer': parsed['value'], 'numeric_parse': parsed,
                       'answer_extraction_failed': parsed['value'] is None, 'scoring_method': METHOD,
                       'grading_seconds': time.perf_counter() - start, 'generation_reused': True}
            if correct != row['symbolic_correct'] or parsed != row.get('numeric_parse'):
                changes.append({'configuration': manifest['configuration'], 'id': identifier,
                                'expected_answer': row['expected_answer'], 'generation': row['generation'],
                                'old_correct': row['symbolic_correct'], 'new_correct': correct,
                                'old_parse': row.get('numeric_parse'), 'new_parse': parsed})
            output_rows.append(revised)
        counts.append({'configuration': manifest['configuration'], 'n': len(output_rows),
                       'old_correct': sum(bool(r['symbolic_correct']) for r in results.values()),
                       'new_correct': sum(bool(r['symbolic_correct']) for r in output_rows)})
        revised_manifest = {**manifest, 'scoring_method': METHOD, 'scoring_policy': POLICY,
                            'scoring_code_sha256': sha256(ROOT / 'scripts/gsm8k_scoring.py')}
        prepared.append((revised_manifest, generations, output_rows))
    for manifest, generations, rows in prepared:
        path = destination / manifest['configuration']
        ensure_manifest(path, manifest)
        (path / 'generations.jsonl').write_bytes((source / manifest['configuration'] / 'generations.jsonl').read_bytes())
        (path / 'results.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    after = source_hashes(source)
    if after != before:
        raise ValueError('Source files changed during reevaluation')
    provenance = {'source': str(source), 'source_hashes': before, 'source_unchanged': True,
                  'generation_reused': True, 'scoring_method': METHOD, 'counts': counts,
                  'script_sha256': sha256(__file__)}
    (destination / 'rescore_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    (destination / 'scoring_changes.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in changes))
    write_csv(destination / 'scoring_before_after.csv', counts)
    return create_report(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    report = rescore(args.source_dir, args.output_dir)
    for row in report['configurations']:
        print(f"{row['configuration']}: {row['accuracy_pct']:.1f}%")


if __name__ == '__main__':
    main()
