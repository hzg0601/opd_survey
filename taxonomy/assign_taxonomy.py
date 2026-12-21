#!/usr/bin/env python3
"""Assign one primary + optional secondary taxonomy labels to every master record."""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path('D:/codes/opd_survey')
MASTER = ROOT / 'dedup/dedup_master.csv'
OUT = ROOT / 'taxonomy'
FIELDS = None

# Curated anchors: these overrides guarantee that every leaf class has a named representative.
ID_OVERRIDES = {
    # T01
    '2604.00626': 'T01', '2605.18141': 'T01', '2606.22793': 'T01', '2608.25936': 'T01', '2606.30445': 'T01', '2604.07941': 'T01',
    # T02
    '2306.08543': 'T02', '2306.13649': 'T02', '2402.03898': 'T02', '1803.03835': 'T02', '2009.07253': 'T02', '2209.15189': 'T02', '2402.12030': 'T02',
    '2407.15134': 'T02', '1902.02186': 'T02', '2006.04061': 'T02',
    # T03
    '2307.15190': 'T03', '2402.03898': 'T03', '2310.08461': 'T30',
    # T04
    '2603.07079': 'T04', '2605.06387': 'T04', '2604.14084': 'T04', '2606.01249': 'T04', '2606.30626': 'T04', '2605.21606': 'T04',
    '2606.09471': 'T04', '2608.14728': 'T04', '2608.04419': 'T04', '2609.11768': 'T04',
    # T05
    '2609.34447': 'T05', '2610.04882': 'T05', '2609.34386': 'T05', '2609.28845': 'T05', '2609.24432': 'T05', '2610.05373': 'T05',
    # T06
    '2606.30406': 'T06', '2605.27115': 'T06', '2609.23697': 'T06', '2610.10460': 'T06', '2610.08398': 'T06', '2605.12652': 'T06',
    '2608.19098': 'T06', '2609.35347': 'T06', '2609.30837': 'T06',
    # T07
    '2504.11426': 'T07', '2605.07711': 'T07', '2607.22334': 'T07', '2609.10154': 'T07', '2606.09456': 'T07', '2512.14954': 'T07',
    '2604.07466': 'T07', '2607.21699': 'T07', '2609.33816': 'T07',
    # T08
    '2606.06021': 'T08', '2605.29089': 'T08', '2608.13040': 'T08',
    # T09
    '2511.10643': 'T09', '2604.28123': 'T09', '2609.39757': 'T09', '2603.01683': 'T09',
    # T10
    '2605.07396': 'T10', '2606.01476': 'T10', '2607.18110': 'T10', '2608.02948': 'T10', '2604.03873': 'T10',
    # T11
    '2601.18734': 'T11', '2604.16830': 'T11', '2602.12275': 'T11', '2603.16856': 'T11', '2604.26573': 'T11',
    '2605.11458': 'T11', '2605.21606': 'T11', '2608.01589': 'T11', '2608.09228': 'T11',
    # T12
    '2601.20802': 'T12', '2604.03128': 'T12', '2605.11613': 'T12', '2607.18082': 'T12', '2610.11529': 'T12', '2606.11709': 'T12',
    # T13
    '2604.12002': 'T13', '2606.00172': 'T13', '2609.05295': 'T13', '2608.06296': 'T13', '2609.11699': 'T13',
    # T14
    '2603.05433': 'T14', '2601.19897': 'T14', '2607.15736': 'T14', '2608.09826': 'T14', '2608.02139': 'T14', '2606.26091': 'T14',
    # T15
    '2605.29089': 'T15', '2609.28845': 'T15', '2608.13040': 'T15', '2610.10623': 'T15',
    # T16
    '2602.12125': 'T16', '2606.01039': 'T16', '2605.06387': 'T16', '2609.35505': 'T16',
    # T17
    '2407.14622': 'T17', '2504.14945': 'T17', '2504.19024': 'T17', '2506.02208': 'T17', '2610.11167': 'T17', '2606.30345': 'T17',
    '2605.12483': 'T17', '2605.21851': 'T17', '2609.28145': 'T17',
    # T18
    '2608.24696': 'T18', '2605.03677': 'T18', '2608.19181': 'T18', '2609.02998': 'T18', '2607.17247': 'T18',
    # T19
    '2401.01335': 'T19', '2501.04519': 'T19', '2401.10020': 'T19', '2604.14054': 'T19', '2503.04813': 'T19',
    # T20
    '2602.15260': 'T20', '2604.13010': 'T20', '2610.11291': 'T20', '2605.27028': 'T20', '2605.09725': 'T20', '2605.31490': 'T20',
    '2605.13643': 'T20', '2609.04172': 'T20',
    # T21
    '2605.05940': 'T21', '2605.07804': 'T21', '2605.11739': 'T21', '2604.04461': 'T21', '2606.24143': 'T21', '2610.06105': 'T21',
    '2607.13124': 'T21', '2607.29494': 'T21',
    # T22
    '2603.25562': 'T22', '2605.11182': 'T22', '2606.07082': 'T22', '2606.13657': 'T22', '2610.11247': 'T22', '2609.20511': 'T22',
    '2605.16826': 'T22', '2607.13399': 'T22', '2608.31046': 'T22', '2608.16647': 'T22', '2607.05184': 'T22',
    # T23
    '2606.02530': 'T23', '2606.03089': 'T23', '2605.09548': 'T23', '2610.07654': 'T23', '2609.33136': 'T23', '2610.11423': 'T23',
    # T24
    '2604.07944': 'T24', '2604.13016': 'T24', '2607.13399': 'T24', '2609.31900': 'T24', '2609.38666': 'T24',
    # T25
    '2605.18740': 'T25', '2602.02994': 'T25', '2608.05131': 'T25', '2606.25319': 'T25', '2609.16459': 'T25', '2608.01263': 'T25',
    # T26
    '2601.16547': 'T26', '2603.24596': 'T26', '2511.15848': 'T26', '2605.28139': 'T26', '2610.17838': 'T26',
    # T27
    '2503.15457': 'T27', '2605.08063': 'T27', '2605.15055': 'T27', '2607.04428': 'T27', '2607.16872': 'T27', '2608.02942': 'T27',
    # T28
    '2605.07725': 'T28', '2608.07068': 'T28', '2608.05987': 'T28', '2605.00642': 'T28', '2607.14777': 'T28', '2609.34234': 'T28',
    # T29
    '2603.26666': 'T29', '2311.13373': 'T29', '2503.05833': 'T29', '2606.25800': 'T29', '2604.24005': 'T29',
    # T30
    '2310.07177': 'T30', '2310.08461': 'T30', '2503.01840': 'T30', '2605.29343': 'T30', '2611.02846': 'T30', '2408.15766': 'T30',
    # T31
    '2505.09388': 'T31', '2508.06471': 'T31', '2601.02780': 'T31', '2603.19220': 'T31', '2602.15763': 'T31',
    # T32
    '2603.01875': 'T32', '2607.11012': 'T32', '2603.18567': 'T32', '2505.20888': 'T32', '2608.04962': 'T32',
}

DOMAIN_RULES = [
    ('T30', r'speculative|draft model|drafter|eagle|distillspec|specdecopd|spec-?opd'),
    ('T29', r'\bvla\b|vision[- ]language[- ]action|\bembodied\b|\brobot|manipulation|\bdrone\b|autonomous driving'),
    ('T26', r'\basr\b|\bspeech\b|\baudio\b|\btts\b|acoustic'),
    ('T27', r'diffusion|flow matching|generative media|image generation|video generation'),
    ('T28', r'\bagents?\b|agentic|tool[- ]use|tool[- ]call|multi[- ]turn|\bgui\b|browser|search[- ]augmented'),
    ('T25', r'vision[- ]language|multimodal|visual|video|image|\bvlm\b|\bomni'),
]
MECH_RULES = [
    ('T09', r'black[- ]box|discriminator|adversarial'),
    ('T07', r'cross[- ]tokenizer|cross[- ]family|byte[- ]level|shared vocab'),
    ('T08', r'representation distillation|hidden state|feature distillation|latent alignment'),
    ('T05', r'unbiased|variance|sparse estimator|top-?k estimation|tail residual'),
    ('T04', r'token[- ]level gating|token selection|entropy[- ]aware|adaptive divergence|trust region|gate'),
    ('T06', r'multi[- ]teacher|capability integration|model merging|task vector'),
    ('T18', r'verifiable reward|verifier|rubric|outcome[- ]calibrat'),
    ('T16', r'KL[- ]constrained|as reward|reward extrapolation|log[- ]ratio reward'),
    ('T19', r'self[- ]play|iterative self|bootstrapping'),
    ('T21', r'efficien|speed|faster|lightning|prune|async|privacy|low[- ]bit|quantiz'),
    ('T22', r'fail|collapse|diagnos|geometry|analysis|understanding|vanishing|mismatch|pitfall'),
    ('T14', r'continual learning|compress|reasoning compression|internaliz|skill'),
    ('T12', r'feedback[- ]conditioned|critique|error[- ]conditioned|reflection'),
    ('T11', r'privileged|self[- ]distill|self[- ]teach|reference solution|demonstration'),
    ('T03', r'\bKL\b|divergence|JSD|logits|f-divergence'),
]

SECONDARY_RULES = [
    ('T24', r'math|reasoning|gsm8k|aime|code'),
    ('T25', r'vision[- ]language|multimodal|visual|video|image|\bvlm\b'),
    ('T28', r'\bagents?\b|tool[- ]use|multi[- ]turn|gui'),
    ('T31', r'technical report|production|industrial'),
    ('T22', r'fail|collapse|diagnos|analysis'),
]


def classify(row: dict) -> tuple[str, list[str], str]:
    aid = row['arxiv_id']
    text = ' '.join([row['title_en'], row['source_notes'][:800], row['source_tags'], row['primary_category']]).lower()
    if aid in ID_OVERRIDES:
        return ID_OVERRIDES[aid], [], 'id_override'
    if row['primary_category'] == 'survey' or re.search(r'\bsurvey\b|critical review|research agenda|position paper', text):
        return 'T01', [], 'survey_rule'
    if row['primary_category'] == 'framework_toolkit' or re.search(r'framework|toolkit|codebase|implement', text):
        return 'T32', [], 'framework_rule'
    if row['primary_category'] == 'industrial_report' or 'technical report' in text:
        return 'T31', [], 'industrial_rule'
    for label, pat in DOMAIN_RULES:
        if re.search(pat, text):
            # mechanisms that override domains when explicitly stated
            for mlabel, mpat in MECH_RULES[:8]:
                if re.search(mpat, text):
                    return mlabel, [label], 'mech_over_domain'
            return label, [], 'domain_rule:' + label
    for label, pat in MECH_RULES:
        if re.search(pat, text):
            return label, [], 'mech_rule:' + label
    if row['primary_category'] == 'position':
        return 'T01', [], 'position_rule'
    if row['primary_category'] == 'foundation':
        return 'T02', [], 'foundation_rule'
    if row['primary_category'] == 'black_box_opd':
        return 'T09', [], 'blackbox_rule'
    if row['primary_category'] == 'speculative_decoding':
        return 'T30', [], 'specdec_rule'
    if row['primary_category'] in {'self_distillation', 'teacher_supervision'}:
        return 'T11', [], 'self_rule'
    if row['primary_category'] == 'opd_rl_hybrid':
        return 'T17', [], 'rl_rule'
    if row['primary_category'] == 'mechanisms_failure_eval':
        return 'T22', [], 'analysis_rule'
    if row['primary_category'] == 'efficiency_systems':
        return 'T21', [], 'eff_rule'
    if row['primary_category'] == 'external_teacher_opd':
        return 'T03', [], 'external_rule'
    if row['primary_category'] == 'agent_embodied_opd':
        return 'T28', [], 'agent_rule'
    if row['primary_category'] == 'multimodal_opd':
        return 'T25', [], 'multimodal_rule'
    if row['primary_category'] in {'objectives_update_rules', 'data_training_dynamics', 'adjacent_enabling', 'other'}:
        return 'T03', [], 'default_objective'
    return 'T22', [], 'fallback'


def main() -> None:
    with MASTER.open(encoding='utf-8', newline='') as fh:
        rows = list(csv.DictReader(fh))
        fields = list(rows[0].keys())
    coverage_rows = []
    for row in rows:
        primary, secondary, rule = classify(row)
        sec = []
        for label, pat in SECONDARY_RULES:
            if label != primary and re.search(pat, ' '.join([row['title_en'], row['source_notes'][:600]]).lower()):
                sec.append(label)
        for s in secondary:
            if s not in sec:
                sec.append(s)
        labels = [primary] + sec[:2]
        row['taxonomy_labels'] = ';'.join(labels)
        coverage_rows.append({
            'master_id': row['master_id'], 'arxiv_id': row['arxiv_id'], 'title_en': row['title_en'],
            'primary': primary, 'secondary': ';'.join(sec[:2]), 'rule': rule,
            'primary_category': row['primary_category'], 'in_survey_focus': row['in_survey_focus'],
        })
    with MASTER.open('w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with (OUT / 'taxonomy_coverage.csv').open('w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['master_id', 'arxiv_id', 'title_en', 'primary', 'secondary', 'rule', 'primary_category', 'in_survey_focus'])
        w.writeheader()
        w.writerows(coverage_rows)
    counts = Counter(r['primary'] for r in coverage_rows)
    all_labels = [f'T{i:02d}' for i in range(1, 33)]
    missing = [x for x in all_labels if counts.get(x, 0) == 0]
    (OUT / 'taxonomy_coverage_report.md').write_text(
        '# 分类覆盖报告\n\n- 总条目：' + str(len(coverage_rows)) +
        '\n- 覆盖率：100%（每篇至少 1 个主标签）\n- 各叶类别主标签数量：\n\n' +
        '\n'.join(f'- {lab}: {counts.get(lab, 0)}' for lab in all_labels) +
        '\n\n- 无主标签的类别：' + (', '.join(missing) if missing else '无') + '\n',
        encoding='utf-8')
    print(json.dumps({'total': len(coverage_rows), 'counts': {k: counts.get(k, 0) for k in all_labels}, 'missing': missing}, ensure_ascii=False))


if __name__ == '__main__':
    main()
