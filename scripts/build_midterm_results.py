#!/usr/bin/env python3
"""Build the Chinese midterm results note from verified evaluation and trace files."""
import argparse
import csv
from datetime import date
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_gsm8k_results import paired_comparison, summarize
from scripts.analyze_gsm8k_traces import COUNT_FIELDS, describe_steps, normalized_rates, percent
from scripts.prepare_gsm8k_trace_cases import METHODS
from scripts.rescore_gsm8k_results import load_complete_run
from scripts.run_gsm8k_experiment import sha256

LABELS = {'no_correction_256': '无纠错 256', 'no_correction_320': '无纠错 320',
          'periodic_256_64': 'Periodic', 'early_256_64': 'Early', 'late_256_64': 'Late'}


def checked_inputs(evaluation, traces):
    report = json.loads((evaluation / 'summary.json').read_text())
    if not report['complete'] or report['scoring_method'] != 'numeric_equivalence_v2':
        raise ValueError('Requires complete numeric-v2 evaluation')
    summaries = {row['configuration']: row for row in report['configurations']}
    if set(summaries) != set(METHODS):
        raise ValueError('Requires all five methods')
    runs = {name: load_complete_run(evaluation / name) for name in METHODS}
    common_ids = runs[METHODS[0]][0]['ids']
    if len(common_ids) != 200 or report.get('dataset') != 'gsm8k-platinum':
        raise ValueError('This note describes the fixed Platinum 200 study')
    for name, (manifest, _, rows) in runs.items():
        actual = summarize(name, manifest, list(rows.values()))
        if actual != summaries[name] or manifest['ids'] != common_ids:
            raise ValueError(f'Stale evaluation summary or different cohort: {name}')
    # Recompute the comparisons used in the note rather than trusting cached CIs.
    for name in METHODS:
        if name == 'periodic_256_64':
            continue
        actual = paired_comparison(list(runs['periodic_256_64'][2].values()), list(runs[name][2].values()))
        cached = next(row for row in report['paired_comparisons']
                      if row['method_a'] == 'periodic_256_64' and row['method_b'] == name)
        if any(actual[key] != cached[key] for key in actual):
            raise ValueError('Stale paired comparison')
    manifest = json.loads((traces / 'manifest.json').read_text())
    if set(manifest['methods']) != set(METHODS) or len(manifest['cases']) != 12:
        raise ValueError('Requires the frozen twelve-case, five-method trajectory study')
    totals = {name: {'configuration': name, 'matched_runs': 0, **dict.fromkeys(COUNT_FIELDS, 0)} for name in METHODS}
    trajectories = {}
    for case in manifest['cases']:
        for name in METHODS:
            run = json.loads((traces / name / f"{case['id']}.json").read_text())
            original = runs[name][2][case['id']]
            if (not all(run['verification'].get(key) is True for key in ['token_ids_match', 'nfe_match', 'text_match'])
                    or any(run[key] != original[key] for key in ['generated_token_ids', 'generation', 'nfe', 'sample_seed',
                                                               'problem', 'expected_answer'])
                    or run['source_correct'] != original['symbolic_correct']):
                raise ValueError('Trajectory does not reproduce original generation')
            trajectories[name, case['id']] = run
            totals[name]['matched_runs'] += 1
            for event in describe_steps(run, manifest['eos_token_id']):
                for key in COUNT_FIELDS:
                    totals[name][key] += event[key]
    rates = {name: {**row, **normalized_rates(row)} for name, row in totals.items()}
    with (traces / 'modification_rates.csv').open() as stream:
        cached = {row['configuration']: row for row in csv.DictReader(stream)}
    if set(cached) != set(rates):
        raise ValueError('Stale modification rates')
    for name, row in rates.items():
        for key, value in row.items():
            if key == 'configuration':
                continue
            stored = cached[name][key]
            if (value is None and stored != '') or (value is not None and not math.isclose(float(stored), value, abs_tol=1e-10)):
                raise ValueError(f'Stale modification rate: {name}/{key}; rerun analyze_gsm8k_traces.py')
    return report, runs, rates, trajectories


def checked_examples(trajectories, tokenizer):
    """Verify the manually inspected positions before including their interpretation."""
    def get(name, suffix):
        return trajectories[name, 'gsm8k-platinum-test-' + suffix]
    candidate = get('periodic_256_64', '00353')
    step = next(s for s in candidate['steps'] if s['block_idx'] == 7 and s['step'] == 4)
    old = tokenizer.decode(step['predictor_candidates'][0][236:248], skip_special_tokens=False)
    new = tokenizer.decode(step['corrector_iterations'][-1]['output_active_ids'][0][236:248], skip_special_tokens=False)
    if (r'\boxed{\334}' not in old or r'\boxed{34}' not in new
            or not all(step['masked_before'][0][i] and i not in step['committed_positions'][0] for i in [241, 242])):
        raise ValueError('Candidate-revision example no longer matches inspected trajectory')
    baseline = get('no_correction_320', '00466')
    periodic = get('periodic_256_64', '00466')
    if (baseline['source_correct'] or not periodic['source_correct'] or r'\boxed{300}' not in periodic['generation']
            or not baseline['generation'].endswith(r'\boxed{300')
            or any(event['committed_rewrites'] for event in describe_steps(periodic, tokenizer.eos_token_id))):
        raise ValueError('Formatting example no longer matches inspected trajectory')
    harm = get('periodic_256_64', '00138')
    step = next(s for s in harm['steps'] if s['block_idx'] == 7 and s['step'] == 8)
    old = tokenizer.decode(step['before_ids'][0][240:256], skip_special_tokens=False)
    new = tokenizer.decode(step['after_ids'][0][240:256], skip_special_tokens=False)
    if ('(40' not in old or '(30' not in new or step['masked_before'][0][247]
            or harm['source_correct'] or harm['expected_answer'] != 4):
        raise ValueError('Harmful-revision example no longer matches inspected trajectory')


def build(evaluation, traces, output, report_date='2026-11-25'):
    evaluation, traces, output = [Path(path).resolve() for path in [evaluation, traces, output]]
    date.fromisoformat(report_date)
    report, runs, rates, trajectories = checked_inputs(evaluation, traces)
    from transformers import AutoTokenizer
    manifest = json.loads((traces / 'manifest.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(manifest['tokenizer_path'], trust_remote_code=True, local_files_only=True)
    checked_examples(trajectories, tokenizer)
    summaries = {row['configuration']: row for row in report['configurations']}
    relative = lambda path: Path(os.path.relpath(path, output.parent)).as_posix()
    lines = ['# ProSeCo 中期实验结果整理', '', f'日期：{report_date}', '',
             '## 已实现的方法与实验设置', '',
             '使用冻结的 ProSeCo–LLaDA SFT 检查点，完成无纠错 256、无纠错 320、Periodic、Early、Late 五种推理配置。'
             '无纠错组是同一检查点的推理消融。', '',
             '评测集为固定随机抽取的 GSM8K-Platinum 200 题，与此前使用的原始 GSM8K 100 题没有原始 ID 重叠。'
             '抽样 seed=42；所有方法共用题目、prompt、tokenizer 和逐题随机种子。', '',
             '生成长度上限 1024，block 长度 32，temperature=0，batch size=1，单张 H200。'
             '纠错组每个 block 解掩码 8 步，在提交本步 token 前执行纠错：'
             'Periodic 第 4、8 步，Early 第 1、2 步，Late 第 7、8 步，每次纠错仅一次前向。'
             '无纠错 256/320 组分别为每个 block 8/10 步。', '',
             '各方法沿用 block 边界的 EOS 停止规则，评分只使用第一个 EOS 之前的文本。'
             'Periodic/Early/Late 的最大 NFE 为 256 predictor + 64 corrector；'
             '实际 NFE 随生成长度变化。计时包含生成，模型加载、评分与轨迹记录单独进行。', '',
             '## 200 题受控对比', '',
             '| 方法 | 数值评分 v2（正确题数） | 原版评分 | 平均实际 NFE | 平均生成耗时 | 答案解析失败率 |',
             '|---|---:|---:|---:|---:|---:|']
    for name in METHODS:
        row = summaries[name]
        correct = sum(bool(r['symbolic_correct']) for r in runs[name][2].values())
        lines.append(f"| {LABELS[name]} | {row['accuracy_pct']:.1f}%（{correct}/{row['n']}） | "
                     f"{row['legacy_accuracy_pct']:.1f}% | {row['mean_total_nfe']:.2f} | "
                     f"{row['mean_generation_seconds']:.3f} 秒 | {row['answer_extraction_failure_pct']:.1f}% |")
    lines.extend(['', '数值评分 v2 对最终 boxed 数值表达式做精确等价计算；原版 NeMo 评分同时保留。'
                  '两者对损坏 LaTeX 的接受范围不同。v2 已补齐毫米单位识别，原始回答和效率测量未改动。'
                  '所有方法长度截断比例均为 0。', '',
                  '| 对比（Periodic − 对照） | 准确率差（百分点） | 配对 bootstrap 95% 区间 | 仅 Periodic 答对／仅对照答对 |',
                  '|---|---:|---:|---:|'])
    for name in ['no_correction_256', 'no_correction_320', 'early_256_64', 'late_256_64']:
        row = next(r for r in report['paired_comparisons'] if r['method_a'] == 'periodic_256_64' and r['method_b'] == name)
        lines.append(f"| Periodic − {LABELS[name]} | {row['accuracy_difference_pp_a_minus_b']:+.1f} | "
                     f"[{row['ci95_low_pp']:.1f}, {row['ci95_high_pp']:.1f}] | {row['only_a_correct']}／{row['only_b_correct']} |")
    lines.extend(['', '区间按相同题目成对重采样 10,000 次，seed=42。Periodic 的点估计最高，'
                  '但这些差值的区间均包含零，目前不足以确认稳定优势。'
                  '无纠错 320 比无纠错 256 高 1.5 个百分点，说明增加 predictor 计算本身也可能带来收益。'
                  'Periodic 与无纠错 320 的实际 NFE 接近；两批运行的微小耗时差不作为速度优势。', '',
                  f"![准确率与实际 NFE]({relative(evaluation / 'accuracy_vs_nfe.png')})", '',
                  '## 12 题轨迹诊断', '',
                  '按已有结果固定选取四组，每组 3 题：Periodic 对而同预算基线数值错误、反向情况、'
                  'Periodic 对而基线答案解析失败，以及两者都错。五种方法共 60 次重跑，'
                  '完整 token 序列、文本和 NFE 全部复现。这组样例用于探索机制，不估计总体准确率。', '',
                  '“候选”是 mask 位置尚未写入序列的预测；“已提交”指已经解掩码的 token，后续 corrector 仍可改写。'
                  '下表分母只计实际执行纠错时的可修改位置，跨步骤重复计入；先合计次数再相除。'
                  '统计完整活动区域，包括 EOS 及之后的位置。', '',
                  '| 调度 | 已提交改写／机会 | 已提交改写率 | 此前 block 改写率 | 当前 block 改写率 | 候选变化／机会 | 候选变化率 | 变化候选本步提交比例 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for name in ['periodic_256_64', 'early_256_64', 'late_256_64']:
        row = rates[name]
        lines.append(f"| {LABELS[name]} | {row['committed_rewrites']}/{row['committed_opportunities']} | "
                     f"{percent(row['committed_rewrite_rate_pct'])} | {percent(row['previous_block_rewrite_rate_pct'])} | "
                     f"{percent(row['current_block_rewrite_rate_pct'])} | {row['candidate_changes']}/{row['candidate_opportunities']} | "
                     f"{percent(row['candidate_change_rate_pct'])} | {percent(row['changed_candidate_immediate_commit_pct'])} |")
    periodic_rates = rates['periodic_256_64']
    lines.extend(['', f"Periodic 对此前 block 的改写次数多于当前 block，但归一化后两者改写率分别为 "
                  f"{percent(periodic_rates['previous_block_rewrite_rate_pct'])} 和 "
                  f"{percent(periodic_rates['current_block_rewrite_rate_pct'])}；此前内容的可修改位置更多。"])
    lines.extend(['', '无纠错组没有纠错事件，上述比例为不适用。三种纠错调度在这 12 题中各执行 206 次纠错。'
                  '每个 block 的候选机会数分别为 Early 60、Periodic 24、Late 12，因此原始变化次数受调度结构影响。'
                  '归一化后 Early 的候选变化率仍最高，但其变化候选本步提交比例很低；'
                  'Late 的高提交比例也受其临近完成解掩码影响。修改率和提交比例均不代表纠错成功率。', '',
                  '## 人工核对的三个样例', '',
                  '### 1. 未提交候选修正：00353', '',
                  '取消有线电视并改订流媒体的题，标准答案为每月节省 34。'
                  'Periodic 在 block 7、step 4 的候选片段出现以下变化：', '',
                  '```text', r'\boxed{\334} → \boxed{34}', '```', '',
                  '位置 241、242 当时仍是 mask，且没有在该步提交。最终回答是 34。'
                  '这是候选层面的修正，不能写成“把已生成的 334 改成 34”。', '',
                  '### 2. 计算正确但输出格式不同：00466', '',
                  'Julie 有 500 元，先花 20%，再花剩余的 25%，正确剩余金额为 300。'
                  '无纠错 320 与 Periodic 的计算都得到 300；前者结尾为损坏且未闭合的 boxed 表达式，'
                  '后者为正常的 `\\boxed{300}`。Periodic 在此题的已提交 token 改写次数为 0。'
                  '该例说明评分提升可能来自最终答案的格式可靠性，无法归因于已提交算术结果被纠正。', '',
                  '### 3. 局部数值被改坏：00138', '',
                  '两人回家的时间应为 36 分钟和 40 分钟，等待时间为 4 分钟。'
                  'Periodic 在 block 7、step 8 对已提交文字作出以下修改：', '',
                  '```text', 'Tim arrives faster (40 min) → Tim arrives faster (30 min)', '```', '',
                  '位置 247 已经提交。30 被最终保留，输出等待 6 分钟。'
                  '修改前整段推理也有矛盾，但将局部正确数值 40 改为错误数值 30 的操作可由轨迹直接确认。'
                  '上述 block 和 token 位置从 0 开始，step 从 1 开始。', '',
                  '## 主要发现与其他解释', '',
                  '- Periodic 在固定 200 题上取得最高准确率；相同最大预算、接近实际 NFE 时，领先无纠错 320 为 1.5 个百分点，区间仍包含零。',
                  '- 纠错既影响未提交候选，也改写当前及此前 block 的已提交文本；观察到格式改善，也观察到数值被改坏。',
                  '- 可修改位置数、解掩码阶段和答案格式都会影响诊断指标；候选变化多不等于最终回答改善。',
                  '- 200 题上的小幅差异可能受样本组成影响；12 道按结果分组选取的轨迹不能确定总体收益来自哪一种机制。', '',
                  '## 下一步实验计划', '',
                  '1. 固定现有配置扩大 Platinum 评测范围，减少小样本导致的排名波动。',
                  '2. 增加计算预算档位，比较把计算用于更多 predictor 步数或 corrector 的收益。',
                  '3. 后续在独立开发题上设计置信度／稳定性触发调度，再进行冻结评测，并按时间扩展到 HumanEval。', '',
                  '## 可复跑入口与数据位置', '',
                  '```bash', 'source setup_env.sh', 'python scripts/analyze_gsm8k_traces.py',
                  'python scripts/build_midterm_results.py', '```', '',
                  f"- [五组逐题结果及汇总]({relative(evaluation / 'summary.json')})", 
                  f"- [归一化统计及完整分母]({relative(traces / 'modification_rates.csv')})",
                  f"- [完整轨迹报告]({relative(traces / 'report.md')})",
                  f"- [重跑一致性核对]({relative(traces / 'verification.json')})", '',
                  '本文件由脚本根据结果快照生成；生成过程核对逐题数据、配对区间、归一化统计和三个样例中的具体位置。'])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(lines) + '\n')
    paths = [evaluation / 'summary.json', traces / 'modification_rates.csv', traces / 'manifest.json']
    paths.extend(evaluation / name / filename for name in METHODS for filename in ['run_manifest.json', 'generations.jsonl', 'results.jsonl'])
    paths.extend(traces / name / f"{case['id']}.json" for name in METHODS for case in manifest['cases'])
    provenance = {'report_date': report_date, 'script_sha256': sha256(__file__), 'output_sha256': sha256(output),
                  'inputs': {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): sha256(path) for path in paths},
                  'verified_runs': len(trajectories), 'scoring_method': report['scoring_method']}
    output.with_suffix('.sources.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-dir', type=Path, default=ROOT / 'outputs/gsm8k_platinum_test_200_comparison')
    parser.add_argument('--traces-dir', type=Path, default=ROOT / 'outputs/gsm8k_platinum_trace12')
    parser.add_argument('--output', type=Path, default=ROOT / 'myDocs/2026-11-25_中期实验结果整理.md')
    parser.add_argument('--date', default='2026-11-25')
    args = parser.parse_args()
    print(build(args.evaluation_dir, args.traces_dir, args.output, args.date))


if __name__ == '__main__':
    main()
