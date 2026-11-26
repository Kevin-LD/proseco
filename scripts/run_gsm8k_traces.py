#!/usr/bin/env python3
"""Single-GPU trajectory collection; trace overhead is excluded from efficiency claims."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_gsm8k_experiment import sha256, seed_sample, decode_completion, nfe_budget
from scripts.prepare_experiment_data import freeze_file
from scripts.prepare_gsm8k_trace_cases import load_cases


def collect_one(model, tokenizer, builder, source, sampler, device):
    import torch
    from generate import generate
    text = builder.fill(source, format_as_string=True)
    if hashlib.sha256(text.encode()).hexdigest() != source['prompt_sha256']:
        raise ValueError('Prompt changed')
    prompt = tokenizer(text, return_tensors='pt').input_ids.to(device)
    if prompt.shape[1] != source['prompt_tokens']:
        raise ValueError('Tokenized prompt changed')
    seed_sample(source['sample_seed'])
    with torch.inference_mode():
        output, nfe, steps = generate(model, prompt, tokenizer=tokenizer, disable_pbar=True,
                                     detailed_trace=True, **sampler)
    if not torch.equal(output[:, :prompt.shape[1]], prompt):
        raise ValueError('Prompt modified during generation')
    ids = output[0, prompt.shape[1]:].tolist()
    if sampler['mask_id'] in ids:
        raise ValueError('Unresolved masks after generation')
    decoded = decode_completion(ids, tokenizer)
    budget = nfe_budget(sampler)
    if any(nfe[key] > budget[key] for key in budget):
        raise ValueError('NFE exceeds budget')
    verification = {'token_ids_match': ids == source['generated_token_ids'],
                    'nfe_match': nfe == source['nfe'], 'text_match': decoded['generation'] == source['generation']}
    return {'id': source['id'], 'configuration': source['configuration'], 'sample_seed': source['sample_seed'],
            'problem': source['problem'], 'expected_answer': source['expected_answer'],
            'source_correct': source['symbolic_correct'], 'source_generation': source['generation'],
            **decoded, 'nfe': nfe, 'verification': verification, 'steps': steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases-dir', type=Path, default=ROOT / 'data/experiments/gsm8k_platinum_trace12')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/gsm8k_platinum_trace12')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    cases, records = load_cases(args.cases_dir)
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from nemo_skills.prompt.utils import get_prompt
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    reference = cases['source_manifests'][cases['methods'][0]]
    for name in cases['methods']:
        current = cases['source_manifests'][name]
        for key in reference:
            if key not in {'configuration', 'sampler', 'max_nfe'} and current[key] != reference[key]:
                raise ValueError(f'Incompatible source manifests: {key}')
    model_path, tokenizer_path = Path(reference['model_path']), Path(reference['tokenizer_path'])
    for path, key in [(model_path, 'model_manifest_sha256'), (tokenizer_path, 'tokenizer_manifest_sha256')]:
        if sha256(path / 'download_manifest.json') != reference[key]:
            raise ValueError(f'Changed weights/tokenizer: {path}')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True, local_files_only=True)
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    prompt_file = ROOT / 'llada/prompt_configs/math.yaml'
    if sha256(prompt_file) != reference['prompt_sha256']:
        raise ValueError('Prompt configuration changed')
    builder = get_prompt(prompt_config=str(prompt_file), tokenizer=tokenizer)
    nemo_root = Path(sys.modules[get_prompt.__module__].__file__).resolve().parents[1]
    if sha256(nemo_root / 'prompt/utils.py') != reference['nemo_prompt_sha256']:
        raise ValueError('Prompt builder changed')
    versions = {name: importlib.metadata.version(name) for name in reference['versions']}
    if versions != reference['versions']:
        raise ValueError('Environment versions differ from source experiment')
    for (name, identifier), row in records.items():
        sampler = cases['source_manifests'][name]['sampler']
        if sampler['mask_id'] != config.mask_token_id or tokenizer.eos_token_id != config.eos_token_id:
            raise ValueError('Model special tokens mismatch')
        text = builder.fill(row, format_as_string=True)
        count = len(tokenizer(text)['input_ids'])
        if hashlib.sha256(text.encode()).hexdigest() != row['prompt_sha256'] or count != row['prompt_tokens']:
            raise ValueError(f'Prompt mismatch: {identifier}')
        if count + sampler['gen_length'] > config.max_sequence_length:
            raise ValueError('Context length exceeded')
        nfe_budget(sampler)
    print(f"Preflight passed: {len(cases['cases'])} cases × {len(cases['methods'])} methods = {len(records)} generations.", flush=True)
    if args.preflight:
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Run on a GPU container, or use --preflight')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / '.trace.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {'schema_version': 1, 'cases_manifest_sha256': sha256(args.cases_dir / 'manifest.json'),
                    'records_sha256': cases['records_sha256'], 'sampler_sha256': sha256(ROOT / 'llada/generate.py'),
                    'runner_sha256': sha256(__file__), 'cases': cases['cases'], 'methods': cases['methods'],
                    'tokenizer_path': str(tokenizer_path), 'eos_token_id': tokenizer.eos_token_id,
                    'mask_token_id': config.mask_token_id, 'versions': versions,
                    'original_sampler_sha256': reference['sampler_sha256'],
                    'timing': 'Trace collection is not a generation efficiency measurement.'}
        freeze_file(args.output_dir / 'manifest.json', json.dumps(manifest, indent=2) + '\n')
        pending = [(key, row) for key, row in records.items()
                   if not (args.output_dir / key[0] / f'{key[1]}.json').exists()]
        model = None
        if pending:
            torch.cuda.set_device(0)
            model = AutoModel.from_pretrained(model_path, trust_remote_code=True, local_files_only=True,
                                             torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}).eval()
        for index, ((name, identifier), source) in enumerate(pending, 1):
            result = collect_one(model, tokenizer, builder, source, cases['source_manifests'][name]['sampler'], 'cuda:0')
            path = args.output_dir / name / f'{identifier}.json'
            path.parent.mkdir(exist_ok=True)
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(result, ensure_ascii=False) + '\n')
            temporary.replace(path)
            print(f"[{index}/{len(pending)}] {name} {identifier}: {result['verification']}", flush=True)
    from scripts.analyze_gsm8k_traces import analyze
    report = analyze(args.output_dir)
    print(f"Matched {report['matched_runs']}/{report['expected_runs']} original generations; report: {args.output_dir / 'report.md'}")
    if report['matched_runs'] != report['expected_runs']:
        raise RuntimeError('Some trajectories do not reproduce the original run; inspect verification.json before attributing changes')


if __name__ == '__main__':
    main()
