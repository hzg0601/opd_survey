# 引用键注册表（初版，M0 负责扩充与校正；M1–M6 只许使用此表内的键）

> 规则：键 = 第一作者+年份+短词，全小写。作者未知/待核的条目在“状态”列标注 `待核`，M0 必须核实作者后确定最终键并在此表更新（旧键保留一行别名，避免下游引用断裂）。

| key | 题录（待核实处标注） | arXiv/DOI | 状态 |
|---|---|---|---|
| hinton2015distilling | Hinton, Vinyals, Dean. Distilling the Knowledge in a Neural Network | arXiv:1503.02531 | 已核 |
| bucilua2006model | Buciluǎ et al. Model Compression (KDD 2006) | — | 待核 |
| ba2014do | Ba, Caruana. Do Deep Nets Really Need to be Deep? (NIPS 2014) | arXiv:1312.6184 | 待核 |
| rusu2015policy | Rusu et al. Policy Distillation | arXiv:1511.06295 | 已核 |
| anil2018large | Anil et al. Large Scale Distributed Neural Network Training through Online Distillation | arXiv:1804.03235 | 已核 |
| zhang2018deep | Zhang et al. Deep Mutual Learning | arXiv:1706.00384 | 已核 |
| zhu2018one | Zhu et al. Knowledge Distillation by On-the-Fly Native Ensemble | arXiv:1806.04606 | 已核 |
| guo2020kdcl | Guo et al. KDCL (ensemble soft logits 虚拟 teacher) | — | 待核 |
| wu2021pcl | Wu, Gong. Peer Collaborative Learning | — | 待核 |
| czarnecki2019distilling | Czarnecki et al. Distilling Policy Distillation | arXiv:1902.02186 | 已核 |
| sun2020ensemble | Sun, Fazli. Ensemble Policy Distillation in Deep RL | — | 待核 |
| rtpd1912 | Real-time Policy Distillation in Deep RL（作者待核） | arXiv:1912.12630 | 待核 |
| agarwal2024gkd | Agarwal et al. On-Policy Distillation of Language Models (GKD) | arXiv:2306.13649 | 已核 |
| yu2024opdda | Yu et al. Online Policy Distillation with Decision-Attention | arXiv:2406.05488 | 已核 |
| guidedopd2026 | Guided-OPD（作者待核） | arXiv:2606.15912 | 待核 |
| smopd2026 | SMOPD（作者待核） | arXiv:2608.03092 | 待核 |
| gou2020kd | Gou et al. Knowledge Distillation: A Survey | arXiv:2006.05525 | 已核 |
| kdsurvey2025 | A Comprehensive Survey on Knowledge Distillation（作者待核） | arXiv:2503.12067 | 待核 |
| song2026opdsurvey | Song, Zheng. A Survey of On-Policy Distillation for Large Language Models | arXiv:2604.00626 | 已核 |
| zhang2026formula | Zhang. A Formula-Driven Survey and Research Agenda for On-Policy Distillation | arXiv:2606.22793 | 已核 |
| verl2025opd | verl 框架 OPD 实现文档（仓库/文档链接待核） | — | 待核 |

## 说明

- `rtpd1912`：先用占位键；M0 核实第一作者后改为 `作者+年份`，并把旧键作为别名保留。
- `guo2020kdcl` / `wu2021pcl` / `sun2020ensemble` / `bucilua2006model` / `ba2014do` / `kdsurvey2025`：题录信息必须由 M0 用 `general_search` 或会议页面核实（KDCL 见 AAAI 2020，PCL 见 TPAMI/arXiv 版本，Sun & Fazli 见 AAMAS/arXiv 版本）。
- 任何模块需要表中没有的文献，必须在自己草稿末尾单列「新增引用键申请」，由 M7 核准并入 `references.md`。
- 本表与 `references.md`（M0 初版）必须一致；M7 定稿时统一编号。
