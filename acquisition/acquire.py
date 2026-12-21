#!/usr/bin/env python3
"""Fetch arXiv abstracts (and best-effort method sections) for the dedup master."""
from __future__ import annotations

import csv
import html
import json
import random
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path('D:/codes/opd_survey')
MASTER = ROOT / 'dedup/dedup_master.csv'
OUT = ROOT / 'acquisition'
UA = {'User-Agent': 'Mozilla/5.0 (compatible; OPD-survey-research/1.0)'}
ABS_RE = re.compile(r'<blockquote class="abstract mathjax">(.*?)</blockquote>', re.S)
TITLE_RE = re.compile(r'<h1 class="title mathjax">(.*?)</h1>', re.S)
SECTION_RE = re.compile(r'<section[^>]*>(.*?)</section>', re.S | re.I)
H2_RE = re.compile(r'<h2[^>]*>(.*?)</h2>', re.S | re.I)
TAG_RE = re.compile(r'<[^>]+>')


def clean(raw: str) -> str:
    text = html.unescape(TAG_RE.sub(' ', raw))
    return re.sub(r'\s+', ' ', text).strip()


def fetch(url: str, retries: int = 2, timeout: int = 25) -> str:
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as resp:
                return resp.read().decode('utf-8', 'ignore')
        except Exception:
            if attempt == retries:
                return ''
            time.sleep(1.5 * (attempt + 1) + random.random())
    return ''


def get_abstract(rec: dict) -> dict:
    aid = rec['arxiv_id']
    page = fetch(f'https://arxiv.org/abs/{aid}')
    result = {'master_id': rec['master_id'], 'arxiv_id': aid, 'title_en': '', 'abstract_en': '', 'source': ''}
    if not page:
        return result
    m = TITLE_RE.search(page)
    if m:
        result['title_en'] = clean(m.group(1)).replace('Title:', '', 1).strip()
    m = ABS_RE.search(page)
    if m:
        abstract = clean(m.group(1)).replace('Abstract:', '', 1).strip()
        if len(abstract) > 80:
            result['abstract_en'] = abstract
            result['source'] = 'arxiv-abs'
    return result


def get_method(rec: dict) -> dict:
    aid = rec['arxiv_id']
    out = {'master_id': rec['master_id'], 'arxiv_id': aid, 'method_en': '', 'source': ''}
    page = fetch(f'https://arxiv.org/html/{aid}', retries=1, timeout=30)
    if not page:
        return out
    candidates = []
    for sec in SECTION_RE.findall(page):
        h2 = H2_RE.search(sec)
        if not h2:
            continue
        heading = clean(h2.group(1)).lower()
        if any(k in heading for k in ('method', 'approach', 'model', 'algorithm', 'framework', 'training')):
            body = clean(sec)
            if 200 <= len(body) <= 6000:
                candidates.append(body)
    if candidates:
        out['method_en'] = max(candidates, key=len)[:5000]
        out['source'] = 'arxiv-html'
    return out


def main() -> None:
    with MASTER.open(encoding='utf-8', newline='') as fh:
        masters = list(csv.DictReader(fh))
    arxiv_records = [m for m in masters if m['arxiv_id']]
    print(f'masters={len(masters)} with_arxiv={len(arxiv_records)}', flush=True)

    abstracts: dict[str, dict] = {}
    apath = OUT / 'abstracts_raw.jsonl'
    if apath.exists():
        for line in apath.read_text(encoding='utf-8').splitlines():
            try:
                obj = json.loads(line)
                abstracts[obj['master_id']] = obj
            except Exception:
                pass
    todo = [m for m in arxiv_records if m['master_id'] not in abstracts]
    print(f'abstracts cached={len(abstracts)} todo={len(todo)}', flush=True)
    with apath.open('a', encoding='utf-8') as fh:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(get_abstract, m): m for m in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                obj = fut.result()
                abstracts[obj['master_id']] = obj
                fh.write(json.dumps(obj, ensure_ascii=False) + '\n')
                if i % 50 == 0:
                    fh.flush()
                    print(f'abstract {i}/{len(todo)}', flush=True)

    # Method full text only for focus papers + a stratified sample of representative core papers.
    focus = [m for m in arxiv_records if m['in_survey_focus'] == 'true']
    core_sample = [m for m in arxiv_records if m['in_survey_focus'] != 'true' and m['primary_category'] in
                   {'external_teacher_opd', 'black_box_opd', 'self_distillation', 'opd_rl_hybrid',
                    'objectives_update_rules', 'efficiency_systems'}]
    core_sample = core_sample[::6]
    method_targets = focus + core_sample
    methods: dict[str, dict] = {}
    mpath = OUT / 'methods_raw.jsonl'
    if mpath.exists():
        for line in mpath.read_text(encoding='utf-8').splitlines():
            try:
                obj = json.loads(line)
                methods[obj['master_id']] = obj
            except Exception:
                pass
    todo_m = [m for m in method_targets if m['master_id'] not in methods]
    print(f'method targets={len(method_targets)} cached={len(methods)} todo={len(todo_m)}', flush=True)
    with mpath.open('a', encoding='utf-8') as fh:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(get_method, m): m for m in todo_m}
            for i, fut in enumerate(as_completed(futures), 1):
                obj = fut.result()
                methods[obj['master_id']] = obj
                fh.write(json.dumps(obj, ensure_ascii=False) + '\n')
                if i % 25 == 0:
                    fh.flush()
                    print(f'method {i}/{len(todo_m)}', flush=True)

    shards_dir = ROOT / 'translations/shards'
    shards = [[] for _ in range(8)]
    a_ok = 0
    m_html = 0
    for m in masters:
        a = abstracts.get(m['master_id'], {})
        mt = methods.get(m['master_id'], {})
        abstract = a.get('abstract_en', '')
        if abstract:
            a_ok += 1
        method = mt.get('method_en', '')
        method_source = 'arxiv-html' if method else ''
        if not method:
            method = m['source_notes'][:1800]
            method_source = 'repo-note' if method else 'unavailable'
        payload = {
            'master_id': m['master_id'],
            'arxiv_id': m['arxiv_id'],
            'title_en': a.get('title_en') or m['title_en'],
            'abstract_en': abstract,
            'method_en': method,
            'abstract_source': a.get('source') or ('repo-note' if m['source_notes'] else 'unavailable'),
            'method_source': method_source,
            'in_survey_focus': m['in_survey_focus'],
            'primary_category': m['primary_category'],
        }
        shards[int(m['master_id']) % 8].append(payload)
        if method_source == 'arxiv-html':
            m_html += 1
    for i, shard in enumerate(shards, 1):
        (shards_dir / f'shard_{i:02d}.jsonl').write_text(
            '\n'.join(json.dumps(x, ensure_ascii=False) for x in shard) + '\n', encoding='utf-8')

    report = [
        '# 获取报告', '',
        f'- master 条目：{len(masters)}；有 arXiv ID：{len(arxiv_records)}',
        f'- 摘要获取成功：{a_ok}/{len(arxiv_records)}；其余回退仓库描述',
        f'- 方法段来自 arXiv HTML：{m_html}；其余来自仓库描述或标记 unavailable',
        f'- 分片数：8，分片大小：' + ', '.join(str(len(s)) for s in shards), '',
    ]
    (OUT / 'acquisition_report.md').write_text('\n'.join(report), encoding='utf-8')
    print(json.dumps({'abstract_ok': a_ok, 'method_html': m_html, 'shard_sizes': [len(s) for s in shards]}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
