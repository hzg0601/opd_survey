# Independent Review Report — OPD Survey (Chinese Draft)

**Reviewed material**: all five requested files. Coverage statement: the four reference files were read in full; the draft was scanned programmatically end-to-end (all 1,760 lines), with S1–S8 (lines 1–477) read line-by-line and all 1,118 S9 appendix rows parsed and validated by script; S9 titles/citations were additionally sampled visually via search. No part of the draft was left wholly unexamined, but S9 prose-level proofreading was sampled rather than line-by-line.

**Verdict: NEEDS MINOR FIXES** — all stated quality gates pass; remaining defects are localized and do not require restructuring or re-derivation of content.

---

## PASS items

1. **Terminology (clean).** Zero occurrences of the banned forms `策略上蒸馏`, `在策蒸馏`, `批判`. The first definition at line 10 matches the locked glossary verbatim: `在线策略蒸馏（on-policy distillation，OPD，亦称同策略蒸馏）`; subsequent body text uses `在线策略蒸馏` / `OPD` consistently. `评述` is used throughout (35 markers in S5 alone). Note: line 856 contains `在线策略上下文蒸馏` — the substring `策略上` there is part of a legitimate different term ("on-policy contextual distillation"), not a banned usage.
2. **Structure — S1–S9 all present** at lines 6, 16, 82, 105, 127, 351, 437, 466, 478. No duplicate or contradictory section numbers; the 32 appendix headings `### T01` … `### T32` each appear exactly once.
3. **Structure — foundational papers.** S5 contains 35 numbered template entries (5.1.1–5.1.6, 5.2.1–5.2.15, 5.3.1–5.3.14), each with `问题背景 / 核心方法 / 贡献 / 评述` and 35 actual `**评述**` blocks — well above the ≥20 requirement, and not merely the word "评述".
4. **Structure — taxonomy coverage.** S6 covers T01–T32 (S6.1–S6.6), every class with both a `机制` introduction and a `评述`. S3.2 lists all six families and all 32 leaf classes; S3.1 states 100% primary-class coverage.
5. **Numeric consistency (exact).**
   - Dedup report: 1,830 input, 1,118 unique, 1,048 with arXiv ID, 70 without, 491 overlapping ≥2 repos, 200 in A+B+C — all match draft lines 12 and 101.
   - S9 contains exactly 1,118 rows: 1,048 with arXiv IDs and 70 marked `—`, matching the dedup report. Zero duplicate arXiv IDs across classes, consistent with the one-primary-class rule.
   - All 32 per-class header counts match the actual number of table rows (T01 55 … T32 93), and the selected counts quoted in S3.3 match S9 headers.
   - 32 classes, six families — consistent with taxonomy and outline.
6. **Citation / link sanity.** 183 `[arXiv:...]` instances in the body (99 unique), all matching `YYMM.NNNNN`; every body-cited ID exists in S9. No empty IDs, no malformed brackets (the `UNBALANCED []` hits at lines 69–70 are LaTeX `\left[`/`\operatorname{sg}[...]`, not markdown), no broken table rows (all 1,118 S9 rows have exactly four fields). The single `xxxx.xxxxx` at line 4 is the intentional format example.
7. **Anchor QA.** All seven dedup anchor IDs appear exactly once in S9 with titles consistent with the dedup report (2306.08543 MiniLLM, 2306.13649 GKD, 2402.03898 DistiLLM, 2602.12125 ExOPD, 2601.18734 OPSD, 2601.19897 SDFT, 2505.09388 Qwen3). No body citation was found that conflicts with its S9 title, except the benchmark-tag issue in Issue 3 below.
8. **Readability / cross-references.** No body paragraph exceeds 600 characters; all internal references (S2, S3, S5, S6, S7, S9, Txx) resolve to existing sections.

---

## ISSUES

1. **Wrong paper count in S5** — line 129: `本节选取 28 篇奠定或重塑 OPD 研究方向的论文，按「问题背景 → 核心方法 → 贡献 → 评述」的固定模板展开。`
   Actual count is 35 numbered entries covering 38 distinct papers (5.2.5 = OPCD+OEL, 5.3.7 = ULD+DSKD, 5.3.14 = Kickstarting+Learning by Distilling Context). *Fix*: change to `本节选取 35 组（含合并条目，共 38 篇）…` or recount to whichever number the authors intend.

2. **Missing S5.3 group heading** — after `#### 5.2.15 MAS-OPD …` at line 257 and a bare `---` at line 263, the draft jumps directly to `#### 5.3.1 EOPD …` at line 265; there is no `### S5.3` heading anywhere (verified by script). The 14 entries 5.3.1–5.3.14 therefore sit hierarchically inside S5.2 and mix the outline's three planned groups (稳定性与诊断, 黑盒与接口, RL 与工业). Also a stray `---` at line 213 splits S5.2 mid-subsection (between 5.2.7 and 5.2.8). *Fix*: insert a group heading (e.g. `### S5.3 稳定性、黑盒与 RL/工业`, or split into S5.3/S5.4/S5.5) before line 265, and remove the stray separator at line 213.

3. **Benchmark names tagged with method-paper arXiv IDs** — line 441: `数学推理常用 GSM8K `[arXiv:2306.13649]`、MATH-500 `[arXiv:2604.14084]` `[arXiv:2506.02208]`、AIME/HMMT `[arXiv:2604.13010]` `[arXiv:2605.03677]``. S9 maps these IDs to GKD, TIP, KDRL, Lightning-OPD and Uni-OPD respectively — none is a benchmark source. As written, the citations look like benchmark references and create an apparent title/ID mismatch. *Fix*: detach the IDs from benchmark names, e.g. `数学推理常用 GSM8K、MATH-500、AIME/HMMT（设置示例见 GKD [arXiv:2306.13649]、TIP [arXiv:2604.14084]、KDRL [arXiv:2506.02208] 等）`.

4. **Typo** — line 303: `ULD 用通用对数its词汇表构造跨 family 接口`. `对数its` is corrupted mixed text; S6/T07 (line 371) correctly says `通用词表`, and S9 uses `通用 Logit 蒸馏损失`. *Fix*: `ULD 用通用 logits 词汇表构造跨 family 接口`.

5. **Terminology drift** — line 121: `SDFT `[arXiv:2601.19897]` 研究 continued learning 中的自蒸馏`. The locked glossary requires `持续学习` (T14 heading already uses it). *Fix*: `研究持续学习（continual learning）中的自蒸馏`.

6. **Minor formatting / clarity**
   - Line 333: `先做 off-policy  distillation 初始化` — double space; use a single space.
   - Line 429: `OSD `[arXiv:2310.07177]`` — the acronym OSD is never defined and is easily confused with OPSD; S9/dedup call this paper *Online Speculative Decoding*. *Fix*: write `Online Speculative Decoding` (or define `OSD` on first use).
   - Line 353 promises `「动机 → 代表算法机制 → 评述」`, but only T01/T02 carry an explicit `动机` label; T03–T32 begin at `机制`. *Fix*: either add a one-clause 动机 to T03–T32 or reword the intro to `机制与评述（动机见 S3）`.
   - Outline (S4) requires a timeline table plus key turning points; S4 (lines 105–123) is prose-only. *Fix*: add a compact timeline table, or accept the prose narrative explicitly.

*Not flagged as errors*: the `xxxx.xxxxx` format example (line 4), LaTeX brackets at lines 69–70, `在线策略上下文蒸馏` at line 856, and the `3.6×/4.0×`, `41.5/40.7/36.4`, `43.4 vs 37.7` etc. numeric claims in S7 — these could not be verified against the four supplied reference files, but they are internally consistent between S5 and S7 and no contradiction with the dedup/taxonomy data was found.

---

## Final verdict

**NEEDS MINOR FIXES.** Terminology, all structural gates, all headline numbers, appendix row counts, arXiv ID formats and anchor titles pass. Apply Issues 1–5 (and optionally the small items in 6) before release; no re-analysis of the corpus or rework of the taxonomy is needed.
