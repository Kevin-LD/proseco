#!/usr/bin/env python3
"""CPU summaries of committed rewrites, candidate revisions and EOS changes."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_gsm8k_results import write_csv


def first_eos(ids, eos):
    return ids.index(eos) if eos in ids else None


def describe_steps(run, eos):
    """Position coordinates exclude the prompt. Counts include repeated changes."""
    events = []
    for step in run['steps']:
        before, after = step['before_ids'][0], step['after_ids'][0]
        mask = step['masked_before'][0]
        predictor = step['predictor_candidates'][0]
        iterations = step['corrector_iterations']
        final = iterations[-1]['output_active_ids'][0] if iterations else predictor
        rewrites = [i for i in range(len(before)) if not mask[i] and before[i] != after[i]]
        candidates = [i for i in range(len(before)) if mask[i] and predictor[i] != final[i]]
        committed = step['committed_positions'][0]
        if any(not mask[i] for i in committed):
            raise ValueError('Commitment includes previously unmasked positions')
        previous = [i for i in rewrites if i < step['block_start']]
        current = [i for i in rewrites if i >= step['block_start']]
        final_eos = run.get('first_eos_position')
        visible = [i for i in rewrites if final_eos is None or i < final_eos]
        eos_before, eos_after = first_eos(before, eos), first_eos(after, eos)
        event = {'block_idx': step['block_idx'], 'step': step['step'], 'nfe': step['nfe'],
                 'corrector_forwards': len(iterations), 'committed_rewrites': len(rewrites),
                 'previous_block_rewrites': len(previous), 'current_block_rewrites': len(current),
                 'committed_rewrites_before_final_eos': len(visible),
                 'candidate_changes': len(candidates), 'new_commits': len(committed),
                 'new_commits_changed_candidate': sum(i in candidates for i in committed),
                 'first_eos_before': eos_before, 'first_eos_after': eos_after,
                 'first_eos_changed': int(eos_before != eos_after),
                 'rewrites': [{'position': i, 'before': before[i], 'after': after[i],
                               'region': 'previous' if i < step['block_start'] else 'current'} for i in rewrites],
                 'candidate_revisions': [{'position': i, 'before': predictor[i], 'after': final[i],
                                          'committed_this_step': i in committed} for i in candidates],
                 'iteration_changes': []}
        # Net step changes are counted once per correction event, even if that
        # event contains several corrector forwards. Match their denominators.
        event.update({
            'corrector_events': int(bool(iterations)),
            'candidate_opportunities': sum(mask) if iterations else 0,
            'committed_opportunities': sum(not value for value in mask) if iterations else 0,
            'previous_block_opportunities': sum(not mask[i] for i in range(step['block_start'])) if iterations else 0,
            'current_block_opportunities': sum(not mask[i] for i in range(step['block_start'], len(mask))) if iterations else 0,
        })
        for iteration in iterations:
            old, new = iteration['input_ids'][0], iteration['output_active_ids'][0]
            event['iteration_changes'].append({'iteration': iteration['iteration'],
                'committed_proposals_changed': sum(not mask[i] and old[i] != new[i] for i in range(len(before))),
                'candidate_proposals_changed': sum(mask[i] and old[i] != new[i] for i in range(len(before)))})
        events.append(event)
    return events


COUNT_FIELDS = ['corrector_forwards', 'committed_rewrites', 'previous_block_rewrites', 'current_block_rewrites',
                'committed_rewrites_before_final_eos', 'candidate_changes', 'new_commits',
                'new_commits_changed_candidate', 'first_eos_changed', 'corrector_events',
                'candidate_opportunities', 'committed_opportunities',
                'previous_block_opportunities', 'current_block_opportunities']


def normalized_rates(counts):
    """Pooled event-position rates; a zero denominator is undefined, not zero."""
    pairs = {
        'candidate_change_rate_pct': ('candidate_changes', 'candidate_opportunities'),
        'committed_rewrite_rate_pct': ('committed_rewrites', 'committed_opportunities'),
        'previous_block_rewrite_rate_pct': ('previous_block_rewrites', 'previous_block_opportunities'),
        'current_block_rewrite_rate_pct': ('current_block_rewrites', 'current_block_opportunities'),
        'changed_candidate_immediate_commit_pct': ('new_commits_changed_candidate', 'candidate_changes'),
    }
    result = {}
    for key, (numerator, denominator) in pairs.items():
        n, d = counts[numerator], counts[denominator]
        if not 0 <= n <= d:
            raise ValueError(f'Invalid rate counts: {numerator}={n}, {denominator}={d}')
        result[key] = n / d * 100 if d else None
    return result


def percent(value):
    return '不适用' if value is None else f'{value:.2f}%'


def render_event(step, event, tokenizer):
    before = step['before_ids'][0]
    mask = step['masked_before'][0]
    predictor = step['predictor_candidates'][0]
    after = step['corrector_iterations'][-1]['output_active_ids'][0]
    old = [predictor[i] if mask[i] else before[i] for i in range(len(before))]
    positions = sorted({r['position'] for r in event['rewrites'] + event['candidate_revisions']})
    windows = []
    for position in positions:
        start, end = max(0, position - 6), min(len(before), position + 7)
        if windows and start <= windows[-1][1]:
            windows[-1][1] = end
        else:
            windows.append([start, end])
    lines = [f"- block {event['block_idx']}, step {event['step']}: 已提交改写 {event['committed_rewrites']}，"
             f"其中此前 block {event['previous_block_rewrites']}；候选变化 {event['candidate_changes']}。"]
    for start, end in windows[:3]:
        lines.extend([f'  位置 [{start}, {end})（未提交位置显示候选预测）：', '```text',
                      '纠错前：' + tokenizer.decode(old[start:end], skip_special_tokens=False),
                      '纠错后：' + tokenizer.decode(after[start:end], skip_special_tokens=False), '```'])
    if len(windows) > 3:
        lines.append(f'另有 {len(windows) - 3} 个区域，见 events.jsonl。')
    return lines


def analyze(directory, tokenizer=None):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(manifest['tokenizer_path'], trust_remote_code=True, local_files_only=True)
    summaries, all_events, checks, reports = [], [], [], {}
    for case in manifest['cases']:
        reports[case['id']] = []
        for name in manifest['methods']:
            path = directory / name / f"{case['id']}.json"
            if not path.exists():
                checks.append({'id': case['id'], 'configuration': name, 'status': 'missing'})
                continue
            run = json.loads(path.read_text())
            if run['id'] != case['id'] or run['configuration'] != name:
                raise ValueError('Trace identity mismatch')
            matched = all(run['verification'].get(key) is True for key in ['token_ids_match', 'nfe_match', 'text_match'])
            checks.append({'id': run['id'], 'configuration': name,
                           'status': 'matched' if matched else 'mismatch', **run['verification']})
            events = describe_steps(run, manifest['eos_token_id'])
            summary = {'id': run['id'], 'group': case['group'], 'configuration': name, 'matches_original': matched,
                       'source_correct': run['source_correct'],
                       **{key: sum(event[key] for event in events) for key in COUNT_FIELDS}}
            summary.update(normalized_rates(summary))
            summaries.append(summary)
            all_events.extend({'id': run['id'], 'configuration': name, 'matches_original': matched, **event} for event in events)
            reports[case['id']].append((run, events, summary))
    totals = []
    for name in manifest['methods']:
        matched = [row for row in summaries if row['configuration'] == name and row['matches_original']]
        totals.append({'configuration': name, 'matched_runs': len(matched),
                       **{key: sum(row[key] for row in matched) for key in COUNT_FIELDS}})
    verification = {'expected_runs': len(manifest['cases']) * len(manifest['methods']),
                    'matched_runs': sum(row['status'] == 'matched' for row in checks), 'runs': checks}
    write_csv(directory / 'per_question.csv', summaries)
    write_csv(directory / 'modification_summary.csv', totals)
    rates = [{**total, **normalized_rates(total)} for total in totals]
    write_csv(directory / 'modification_rates.csv', rates)
    (directory / 'events.jsonl').write_text(''.join(json.dumps(event, ensure_ascii=False) + '\n' for event in all_events))
    (directory / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    lines = ['# GSM8K 纠错轨迹分析', '',
             f"复现一致：{verification['matched_runs']}/{verification['expected_runs']}。", '',
             '这是按已有结果分组选取的样例分析，不用于估计整体准确率。',
             '统计表仅汇总复现一致的轨迹。位置从生成区域的 0 开始，block 也从 0 开始。',
             '改写量按发生次数累计，包含 EOS 及其后的活动位置；另列最终 EOS 之前的已提交改写量。',
             '候选变化比较同一步 predictor 与最后一次 corrector 的预测，不等于已生成文本被改写。',
             'EOS 位置变化也可能来自新提交 EOS。末尾剩余 mask 填充 EOS 不计为纠错。',
             '本轮不报告生成延迟；效率沿用原实验。', '',
             '| 方法 | 一致轨迹 | 已提交改写 | 此前 block | 当前 block | 候选变化 |',
             '|---|---:|---:|---:|---:|---:|']
    for total in totals:
        lines.append('| ' + ' | '.join(str(total[key]) for key in ['configuration', 'matched_runs', 'committed_rewrites',
                     'previous_block_rewrites', 'current_block_rewrites', 'candidate_changes']) + ' |')
    lines.extend(['', '## 按可修改位置数归一化', '',
                  '只累计实际执行 corrector 时的位置；同一位置在不同步骤重复计入。',
                  '先合计各题的修改次数和机会数，再相除，不是逐题百分比的平均。',
                  '一次纠错事件有多次前向时，比较 predictor 与最后一次 corrector 的净变化，分母仍计一次。',
                  '统计范围为完整活动区域，包含 EOS 及其后的位置。零分母显示为“不适用”；CSV 留空。',
                  '本步提交比例只表示候选立刻被采用，不表示之后保留或最终答对。', '',
                  '| 方法 | 候选变化率 | 已提交改写率 | 此前 block 改写率 | 当前 block 改写率 | 变化候选本步提交比例 |',
                  '|---|---:|---:|---:|---:|---:|'])
    for row in rates:
        lines.append('| ' + row['configuration'] + ' | ' + ' | '.join(percent(row[key]) for key in
            ['candidate_change_rate_pct', 'committed_rewrite_rate_pct', 'previous_block_rewrite_rate_pct',
             'current_block_rewrite_rate_pct', 'changed_candidate_immediate_commit_pct']) + ' |')
    for case in manifest['cases']:
        lines.extend(['', f"## {case['id']} · {case['group']}", ''])
        runs = reports[case['id']]
        if runs:
            lines.extend([runs[0][0]['problem'], '', f"标准答案：{runs[0][0]['expected_answer']}", ''])
        for run, events, summary in runs:
            lines.extend([f"### {run['configuration']}", '',
                          f"原评分：{'正确' if run['source_correct'] else '错误'}；重跑{'一致' if summary['matches_original'] else '不一致，请先检查'}。", '',
                          '最终输出：', '```text', run['generation'], '```', ''])
            changed = [(step, event) for step, event in zip(run['steps'], events)
                       if event['committed_rewrites'] or event['candidate_changes']]
            if not changed:
                lines.append('没有已提交 token 改写或同一步候选变化。')
            else:
                displayed = changed if len(changed) <= 6 else changed[:3] + changed[-3:]
                lines.append(f'有变化的步骤共 {len(changed)} 个；下面显示全部或前 3／后 3 个，完整记录见 events.jsonl。')
                for step, event in displayed:
                    lines.extend(render_event(step, event, tokenizer))
            lines.extend(['', '人工检查：待填写。对照具体步骤区分数值、题意理解和格式变化；仅凭最终回答不判定纠错机制。', ''])
    (directory / 'report.md').write_text('\n'.join(lines) + '\n')
    return verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/gsm8k_platinum_trace12')
    args = parser.parse_args()
    print(json.dumps(analyze(args.output_dir), indent=2))


if __name__ == '__main__':
    main()
