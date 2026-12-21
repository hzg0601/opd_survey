#!/usr/bin/env python3
"""Merge translated shards into the master table, build Excel index and appendix."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path('D:/codes/opd_survey')
MASTER = ROOT / 'dedup/dedup_master.csv'
TRANS = ROOT / 'translations'
DELIV = ROOT / 'deliverables'
SURVEY = ROOT / 'survey/drafts'
INDEX_COLS = ['arxiv_id', 'title_zh', 'primary_category', 'taxonomy_labels', 'all_role_labels',
              'source_notes', 'abstract_source', 'method_source', 'in_survey_focus', 'url']


def main() -> None:
    translations = {}
    for path in sorted(TRANS.glob('translated_*.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                obj = json.loads(line)
            except Exception:
                continue
            translations[str(obj['master_id'])] = obj
    with MASTER.open(encoding='utf-8', newline='') as fh:
        rows = list(csv.DictReader(fh))
        fields = list(rows[0].keys())
    for row in rows:
        t = translations.get(row['master_id'], {})
        row['title_zh'] = t.get('title_zh', '')
        row['abstract_zh'] = t.get('abstract_zh', '')
        row['method_zh'] = t.get('method_zh', '')
        row['abstract_source'] = t.get('abstract_source', row['abstract_source'])
        row['method_source'] = t.get('method_source', row['method_source'])
    with MASTER.open('w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (TRANS / 'translations_all.jsonl').write_text(
        '\n'.join(json.dumps(v, ensure_ascii=False) for v in translations.values()) + '\n', encoding='utf-8')

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
        wb = Workbook()
        ws = wb.active
        ws.title = 'paper_index'
        ws.append(INDEX_COLS)
        for c in ws[1]:
            c.font = Font(bold=True)
        for r in rows:
            ws.append([r.get(c, '') for c in INDEX_COLS])
        ws.freeze_panes = 'A2'
        ws.auto_filter.ref = f'A1:{chr(64 + len(INDEX_COLS))}{len(rows) + 1}'
        wb.save(DELIV / 'OPD_paper_index.xlsx')
    except ImportError:
        print('openpyxl missing; skipped xlsx')

    groups = defaultdict(list)
    for r in rows:
        primary = (r['taxonomy_labels'] or 'T99').split(';')[0]
        groups[primary].append(r)
    lines = ['## S9 附录：全量论文分类表', '',
             f'共 {len(rows)} 条唯一条目，下表按主类别分组；中文译名缺失者保留英文标题。', '']
    for label in sorted(groups):
        lines += [f'### {label}（{len(groups[label])} 篇）', '',
                  '| arXiv ID | 中文译名 / 英文标题 | 主类别 | 是否详解 |', '|---|---|---|---|']
        for r in groups[label][:400]:
            title = (r['title_zh'] or r['title_en']).replace('|', '/').strip()
            lines.append(f"| {r['arxiv_id'] or '—'} | {title} | {r['taxonomy_labels']} | {'是' if r['in_survey_focus'] == 'true' else '否'} |")
        if len(groups[label]) > 400:
            lines.append(f'| … | 其余 {len(groups[label]) - 400} 篇见 Excel 索引 | | |')
        lines.append('')
    (SURVEY / 'ch9_appendix.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'translations': len(translations), 'rows': len(rows), 'groups': len(groups)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
