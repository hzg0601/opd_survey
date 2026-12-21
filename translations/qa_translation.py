#!/usr/bin/env python3
"""QA for translated shards: missing fields, terminology violations, source sanity."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path('D:/codes/opd_survey/translations')
BAD_TERMS = {
    '策略上蒸馏': '在线策略蒸馏',
    '在策蒸馏': '在线策略蒸馏',
    '批判': '评述',
}
records = []
for path in sorted(ROOT.glob('translated_*.jsonl')):
    for i, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        try:
            obj = json.loads(line)
            obj['_file'] = path.name
            records.append(obj)
        except Exception as e:
            print(f'BAD JSON {path.name}:{i}: {e}')

missing_title = [r for r in records if not r.get('title_zh')]
missing_abstract = [r for r in records if not r.get('abstract_zh') and r.get('abstract_source') in {'arxiv-abs', 'repo-note'}]
missing_method = [r for r in records if not r.get('method_zh') and r.get('method_source') in {'arxiv-html', 'repo-note'}]
violations = []
for r in records:
    text = ' '.join(str(r.get(k, '')) for k in ('title_zh', 'abstract_zh', 'method_zh'))
    for bad, good in BAD_TERMS.items():
        if bad in text:
            violations.append((r['master_id'], bad, good))
    for k in ('abstract_zh', 'method_zh'):
        val = r.get(k, '')
        if len(val) > 6000:
            violations.append((r['master_id'], k + ' too long', len(val)))

report = [
    '# 翻译质量检查报告', '',
    f'- 译文条目：{len(records)}',
    f'- 缺失中文标题：{len(missing_title)}',
    f'- 摘要缺失（且来源可用）：{len(missing_abstract)}',
    f'- 方法缺失（且来源可用）：{len(missing_method)}',
    f'- 术语/长度违规：{len(violations)}', '',
    '## 违规样本（前 30）', '',
]
for v in violations[:30]:
    report.append(f'- {v}')
if missing_title:
    report += ['', '## 缺失标题样本', ''] + [f'- {r["master_id"]} {r["_file"]}' for r in missing_title[:20]]
(ROOT / 'translation_qa_report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
print(json.dumps({'records': len(records), 'missing_title': len(missing_title), 'violations': len(violations)}, ensure_ascii=False))
