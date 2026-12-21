#!/usr/bin/env python3
"""Concatenate chapter drafts, run structural checks, and emit integrated draft."""
from __future__ import annotations

from pathlib import Path

ROOT = Path('D:/codes/opd_survey/survey')
DRAFTS = ROOT / 'drafts'
FILES = [
    'ch1_4.md', 'ch5_part1.md', 'ch5_part2.md', 'ch5_part3.md',
    'ch6_part1.md', 'ch6_part2.md', 'ch6_part3.md', 'ch7_8.md', 'ch9_appendix.md',
]
HEADER = """# 在线策略蒸馏（OPD）：定义、分类、发展脉络与算法评述

> 基于 thinkwee/AwesomeOPD、chrisliu298/awesome-on-policy-distillation、nick7nlp/Awesome-LLM-On-Policy-Distillation 三个仓库及 6 篇核心综述的结构化整理。
> 去重后索引 1118 篇论文，细分为 32 类。引用格式 `[arXiv:xxxx.xxxxx]`。

"""


def main() -> None:
    parts = [HEADER]
    for name in FILES:
        path = DRAFTS / name
        if not path.exists():
            raise SystemExit(f'missing draft: {path}')
        text = path.read_text(encoding='utf-8').strip()
        parts.append(text)
        parts.append('\n\n')
    content = ''.join(parts).rstrip() + '\n'
    (ROOT / 'survey_zh_draft.md').write_text(content, encoding='utf-8')

    checks = []
    checks.append(('S1-S9 headings', all(f'## S{i}' in content for i in range(1, 10))))
    checks.append(('foundations >= 20', content.count('#### 5.') >= 20))
    checks.append(('critique per foundation', content.count('**评述**') >= 20))
    missing_labels = [f'T{i:02d}' for i in range(1, 33) if f'**T{i:02d}' not in content]
    checks.append(('all 32 taxonomy classes', not missing_labels))
    lines = ['# 集成检查报告', '']
    for name, ok in checks:
        lines.append(f'- {name}: {"PASS" if ok else "FAIL"}')
    lines.append(f'- 基干论文小节数：{content.count("#### 5.")}')
    lines.append(f'- 评述标记数：{content.count("**评述**")}')
    if missing_labels:
        lines.append('- 缺失类别：' + ', '.join(missing_labels))
    lines.append(f'- 总字数（近似）：{len(content)}')
    (ROOT / 'integration_check.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(f'{n}: {ok}' for n, ok in checks))


if __name__ == '__main__':
    main()
