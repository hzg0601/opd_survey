# Dedup Wave 1b Report

## Input counts

- repo A: 667 rows
- repo B: 800 rows
- repo C: 363 rows
- Total input rows: 1830

## Dedup results

- Unique papers: **1118**
- With arXiv ID: 1048 (93.7%)
- Without arXiv ID: 70
- In survey focus: 82

## Count by primary_category

- agent_embodied_opd: 172
- multimodal_opd: 156
- self_distillation: 146
- external_teacher_opd: 105
- opd_rl_hybrid: 93
- survey: 55
- industrial_report: 52
- objectives_update_rules: 52
- framework_toolkit: 46
- efficiency_systems: 37
- other: 35
- foundation: 33
- adjacent_enabling: 29
- speculative_decoding: 28
- teacher_supervision: 27
- mechanisms_failure_eval: 22
- data_training_dynamics: 14
- black_box_opd: 12
- position: 4

## Role counts (after merge, by chosen role)

- survey: 36
- foundation: 33
- position: 4
- core: 963
- other: 82

## Cross-repo overlaps

- Merged rows spanning >=2 repos: 491
- A+B+C: 200
- A+B: 192
- B+C: 72
- A+C: 27

## Anchor QA (each must be ONE row with correct title)

- PASS 2306.08543 expected~MiniLLM: rows=1 title='MiniLLM: On-Policy Distillation of Large Language Models'
- PASS 2306.13649 expected~GKD: rows=1 title='GKD: On-Policy Distillation of Language Models — Learning from Self-Generated Mistakes'
- PASS 2402.03898 expected~DistiLLM: rows=1 title='DistiLLM: Towards Streamlined Distillation for Large Language Models'
- PASS 2602.12125 expected~ExOPD: rows=1 title='ExOPD: Learning beyond Teacher via Generalized On-Policy Distillation with Reward Extrapolation'
- PASS 2601.18734 expected~OPSD: rows=1 title='OPSD: Self-Distilled Reasoner'
- PASS 2601.19897 expected~SDFT: rows=1 title='SDFT: Self-Distillation Enables Continual Learning'
- PASS 2505.09388 expected~Qwen3: rows=1 title='Qwen3 Technical Report'

## Short-name collision QA

- Distinct arXiv IDs sharing a short name (NOT merged, expected): 18
  - 'cast': ['2606.00172', '2607.25308']
  - 'copd': ['2604.27083', '2607.19046']
  - 'cord': ['2601.16547', '2610.29965', '2611.07959']
  - 'd-opsd': ['2605.05204', '2606.18195']
  - 'gad': ['2511.10643', '2601.18129']
  - 'kat-coder-v2': ['2603.27703', '2607.05471']
  - 'mopd': ['2605.12652', '2606.30406']
  - 'msd': ['2505.14260', '2605.02971']
  - 'omniopd': ['2606.01476', '2611.02803']
  - 'open-mopd': ['2608.19098', '2609.35347']
  - 'opsd': ['2601.18734', '2605.06188', '2605.18141', '2606.26091', '2608.11898']
  - 'pivot': ['2609.35303', '2610.11167']
- Duplicate-master anomalies (same arXiv in >1 master): 0

## Sample: 10 merged multi-source rows

- #13 [2306.08543] 'MiniLLM: On-Policy Distillation of Large Language Models' repos=A+B+C roles=foundation | core focus=true rank=101
- #14 [2306.13649] 'GKD: On-Policy Distillation of Language Models — Learning from Self-Generated Mistakes' repos=A+B+C roles=foundation | core focus=true rank=100
- #17 [2310.07177] 'Online Speculative Decoding' repos=A+B roles=core focus=false rank=10000
- #18 [2310.08461] 'DistillSpec: Improving Speculative Decoding via Knowledge Distillation' repos=A+B+C roles=foundation | core focus=true rank=209
- #19 [2311.13373] 'LLM4Teach: Large Language Model as a Policy Teacher for Training RL Agents' repos=A+B roles=core focus=false rank=10000
- #20 [2401.01335] 'SPIN: Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models' repos=A+B+C roles=foundation | core focus=true rank=210
- #22 [2402.03898] 'DistiLLM: Towards Streamlined Distillation for Large Language Models' repos=A+B+C roles=foundation | core focus=true rank=107
- #25 [2402.12842] 'PromptKD: Distilling Student-Friendly Knowledge for Generative Language Models via Prompt Tuning' repos=B+C roles=core focus=false rank=10000
- #33 [2407.14622] 'BOND: Aligning LLMs with Best-of-N Distillation' repos=A+B roles=core focus=true rank=218
- #35 [2408.00118] 'Gemma 2: Improving Open Language Models at a Practical Size' repos=A+B+C roles=foundation | other focus=true rank=121
