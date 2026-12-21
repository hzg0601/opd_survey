# 参考文献独立核验报告（12-ref-audit）

> 核验时间基准：2026-11-23（America/Los_Angeles, UTC-8）。
> 核验范围：`references.md`（37 条唯一题录）、`_drafts/01-M0-literature.md` §2/§5/§6、`_drafts/02-M1`…`09-M6` 及 `10-M5-comparison-table.md` 中的引用键使用。
> 核验方法：有 arXiv 号的逐条打开 `https://arxiv.org/abs/<id>` 比对题名/作者顺序/提交年份/Comments（venue）；无 arXiv 号的走 CVF OpenAccess、ACM DL、PMLR、AAAI 官网、IEEE Xplore/DBLP/Google Scholar/作者主页交叉核对；可疑数字回到 arXiv HTML 或出版方摘要取英文原句。未使用 `export.arxiv.org` API。
> 纪律：本报告只核验、不改稿；除本文件外未写任何文件。每条结论附来源 URL；取不到证据的写“未能证”并列出已尝试渠道。
> 结论速览：**表 A 不一致 1 条**（`guo2020kdcl` 作者前四位错误）；**未能证 2 项**（`sun2022epd` DOI、`zhang2026formula` 作者单位）。**表 B**：旧别名 `@` 残留 5 处（`rtpd1912`×3、`zhu2018one`×1、`smopd2026`×1）；注册表内无孤条；另有 6 个“待核候选键”仅在挂起表中出现，不得作为已引用文献。**表 D**：P0 共 3 条。

---

## 表 A　逐条题录核验

> 判定口径：一致＝作者顺序/拼写、题名、venue、年份、ID/DOI、URL 均可在原始来源核对；不一致＝任一字段与原始来源冲突；未能证＝原始渠道未能取得该字段（已在“更正建议”注明已尝试渠道）。
> 置信度：高＝arxiv abs 页或出版方页面直接比对；中＝二手索引（DBLP/Scholar/作者 CV）互证；低＝仅单一渠道线索。

### A.1 基干论文

| key | 报告题录（现状，摘要） | 核验结果 | 更正建议（正确字段） | 来源 URL | 置信度 |
|---|---|---|---|---|---|
| agarwal2024gkd | 2024，Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist, Olivier Bachem；*On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*；ICLR 2024；arXiv:2306.13649 | 一致 | 无需改动。abs 页 Comments：“Accepted at ICLR 2024”；v1 2023-06-23，v3 2024-01-17 | https://arxiv.org/abs/2306.13649 | 高 |
| anil2018large | 2018，Rohan Anil, Gabriel Pereyra, Alexandre Passos, Robert Ormandi, George E. Dahl, Geoffrey E. Hinton；*Large scale distributed neural network training through online distillation*；arXiv preprint（v2 2020-08-20）；arXiv:1804.03235 | 一致 | 无需改动。作者 6 人顺序与 abs 页一致；v1 2018-04-09，v2 2020-08-20；abs 页未注明会议，标 arXiv preprint 正确 | https://arxiv.org/abs/1804.03235 | 高 |
| czarnecki2019distilling | 2019，Wojciech Marian Czarnecki, Razvan Pascanu, Simon Osindero, Siddhant M. Jayakumar, Grzegorz Swirszcz, Max Jaderberg；*Distilling Policy Distillation*；AISTATS 2019；arXiv:1902.02186 | 一致 | 无需改动。Comments：“Accepted at AISTATS 2019”；6 人顺序一致 | https://arxiv.org/abs/1902.02186 | 高 |
| guo2020kdcl | 2020，**Qiang Guo, Xiao Wang, Yatao Wu, Zhaoyue Yu**, Ding Liang, Xiaolin Hu, Ping Luo；*Online Knowledge Distillation via Collaborative Learning*；CVPR 2020；无 arXiv；CVF PDF | **不一致（作者前四位错误，P0）** | 正确作者为 **Qiushan Guo, Xinjiang Wang, Yichao Wu, Zhipeng Yu, Ding Liang, Xiaolin Hu, Ping Luo**。CVF PDF 首页署名与单位：1 BUPT，2 SenseTime，3 Tsinghua，4 HKU；第三方引用题录作 “Guo, Q.; Wang, X.; Wu, Y.; Yu, Z.; Liang, D.; Hu, X.; Luo, P.”，CVPR 2020, pp. 11020–11029。references.md 中 “Qiang/Xiao/Yatao/Zhaoyue” 四个英文名均与原文不符，需整体替换；M0 §2.1 同行作者串同步更正。无 arXiv 预印本这一判断经检索确认成立 | https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Online_Knowledge_Distillation_via_Collaborative_Learning_CVPR_2020_paper.pdf ；互证：https://arxiv.org/html/2412.12225v2 （参考文献段）；https://scholar.google.com/citations?user=nDLaim4AAAAJ | 高 |
| hinton2015distilling | 2015，Geoffrey Hinton, Oriol Vinyals, Jeff Dean；*Distilling the Knowledge in a Neural Network*；NIPS 2014 Deep Learning Workshop（2015 arXiv 版）；arXiv:1503.02531 | 一致 | 无需改动。arXiv 号 1503.02531 正确；Comments：“NIPS 2014 Deep Learning Workshop”；作者顺序 Hinton, Vinyals, Dean 一致 | https://arxiv.org/abs/1503.02531 | 高 |
| lan2018one | 2018，**Xu Lan**, Xiatian Zhu, Shaogang Gong；*Knowledge Distillation by On-the-Fly Native Ensemble*；NeurIPS 2018；arXiv:1806.04606 | 一致 | 无需改动。第一作者确为 Xu Lan（非 Zhu）；Comments：“To appear in NIPS2018”；3 人顺序一致 | https://arxiv.org/abs/1806.04606 | 高 |
| rusu2015policy | 2015，Andrei A. Rusu, Sergio Gomez Colmenarejo, Caglar Gulcehre, Guillaume Desjardins, James Kirkpatrick, Razvan Pascanu, Volodymyr Mnih, Koray Kavukcuoglu, Raia Hadsell；*Policy Distillation*；投稿 ICLR 2016；arXiv:1511.06295 | 一致 | 无需改动。9 人顺序一致；Comments：“Submitted to ICLR 2016”；v1 2015-11-19，v2 2016-01-07 | https://arxiv.org/abs/1511.06295 | 高 |
| sun2019rtpd | 2019，Yuxiang Sun, Pooyan Fazli；*Real-time Policy Distillation in Deep Reinforcement Learning*；NeurIPS 2019 Workshop on ML for Systems；arXiv:1912.12630 | 一致 | 无需改动。Comments：“In Proceedings of the Workshop on ML for Systems, Thirty-third Conference on Neural Information Processing Systems (NeurIPS), 2019” | https://arxiv.org/abs/1912.12630 | 高 |
| sun2020ensemble | 2020，Yuxiang Sun, Pooyan Fazli；*Ensemble Policy Distillation in Deep Reinforcement Learning*；AAAI 2020 RLG Workshop（paper 34）；无 arXiv；两 URL | 一致 | 题录一致；AAAI-RLG PDF 与作者主页 PDF 均可达，首页署名一致。**注意**：摘要全文未出现损失方向（reverse KL）的表述，该归属属未核实项（见表 C-13），不属题录错误 | http://aaai-rlg.mlanctot.info/2020/papers/AAAI20-RLG_paper_34.pdf ；https://www.pooyanfazli.com/publications/Sun_AAAI20W.pdf | 高 |
| wu2021pcl | 2021，Guile Wu, Shaogang Gong；*Peer Collaborative Learning for Online Knowledge Distillation*；AAAI 2021；arXiv:2006.04147 | 一致 | venue 已证为 AAAI-21（Proceedings of the AAAI Conference on Artificial Intelligence, 35, No. 12），DOI 10.1609/aaai.v35i12.17234；可在题录补 DOI。arXiv v1 2020-06-07，v2 2021-03-03 | https://aaai.org/papers/10302-peer-collaborative-learning-for-online-knowledge-distillation/ ；https://arxiv.org/abs/2006.04147 | 高 |
| yu2024opdda | 2024，Xinqiang Yu, Chuanguang Yang, Chengqing Yu, Libo Huang, Zhulin An, Yongjun Xu；*Online Policy Distillation with Decision-Attention*；IJCNN 2024（备注“据项目 brief，arXiv 页未注明”）；arXiv:2406.05488 | 题录一致；venue 现已证 | 作者/题名/ID 一致。IEEE Xplore 已收录：2024 International Joint Conference on Neural Networks（30 June–5 July 2024），document 10651412。建议把 references.md 与 M0 §6.2 中“venue 据 brief”的存疑备注更新为“IJCNN 2024 已证（IEEE Xplore doc 10651412）”；arXiv Comments 字段确为空 | https://arxiv.org/abs/2406.05488 ；IEEE Xplore 条目（经检索定位 doc 10651412）：https://xplorestaging.ieee.org/document/10651412 | 中 |
| zhang2018deep | 2018，Ying Zhang, Tao Xiang, Timothy M. Hospedales, Huchuan Lu；*Deep Mutual Learning*；CVPR 2018（备注 arXiv Comments 未注明会议）；arXiv:1706.00384 | 一致 | venue 已证为 CVPR 2018，pp. 4320–4328，DOI 10.1109/CVPR.2018.00454；arXiv Comments 仅“10 pages, 4 figures”的备注属实。可补页码与 DOI | https://openaccess.thecvf.com/content_cvpr_2018/CameraReady/0304.pdf ；https://arxiv.org/abs/1706.00384 | 高 |

### A.2 扩展论文

| key | 报告题录（现状，摘要） | 核验结果 | 更正建议（正确字段） | 来源 URL | 置信度 |
|---|---|---|---|---|---|
| bucilua2006model | 2006，Cristian Buciluǎ, Rich Caruana, Alexandru Niculescu-Mizil；*Model Compression*；KDD '06, pp. 535–541；DOI:10.1145/1150402.1150464 | 一致 | 无需改动。ACM DL 作者三人、页码 535–541、DOI 均一致；第三人为 Niculescu-Mizil（非 “Erhan”）的更正成立 | https://dl.acm.org/doi/abs/10.1145/1150402.1150464 ；PDF：https://www.cs.cornell.edu/~caruana/compression.kdd06.pdf | 高 |
| ba2014do | 2014，Lei Jimmy Ba, Rich Caruana；*Do Deep Nets Really Need to be Deep?*；NIPS 2014；arXiv:1312.6184 | 一致 | 作者/题名/ID 一致；v1 2013-12-21，v7 2014-10-11；abs 页 Comments 未注会议，NIPS 2014 为通行归属 | https://arxiv.org/abs/1312.6184 | 高 |
| chen2024spin | 2024，Zixiang Chen, Yihe Deng, Huizhuo Yuan, Kaixuan Ji, Quanquan Gu；*Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models*；ICML 2024；arXiv:2401.01335 | 一致 | Comments：“In ICML 2024”；5 人顺序一致 | https://arxiv.org/abs/2401.01335 | 高 |
| gu2024minillm | 2024，Yuxian Gu, Li Dong, Furu Wei, Minlie Huang；*MiniLLM: On-Policy Distillation of Large Language Models*（括注 v1 题名 *MiniLLM: Knowledge Distillation of Large Language Models*）；ICLR 2024；arXiv:2306.08543 | 基本一致（v1 题名括注有小误，P2） | 当前 v6 题名与作者一致，Comments：“Published as a conference paper in ICLR 2024”。**小误**：v1 实际题名为 *Knowledge Distillation of Large Language Models*，**不带 “MiniLLM:” 前缀**（v1 摘要内才出现 “we propose MiniLLM”）。建议把括注改为“v1 题名 *Knowledge Distillation of Large Language Models*” | https://arxiv.org/abs/2306.08543 ；v1：https://arxiv.org/abs/2306.08543v1 | 高 |
| hsieh2023distillstep | 2023，Cheng-Yu Hsieh 等 9 人；*Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes*；Findings of ACL 2023；arXiv:2305.02301 | 一致 | 9 人名单与 abs 页一致；Comments：“Accepted to Findings of ACL 2023” | https://arxiv.org/abs/2305.02301 | 高 |
| hou2026uniopd | 2026，Wenjin Hou 等 16 人；*Uni-OPD: Unifying On-Policy Distillation with a Dual-Perspective Recipe*；arXiv preprint（v2 2026-07-06）；arXiv:2605.03677 | 一致 | 16 人名单与 abs 页逐一一致；v1 2026-05-05，v2 2026-07-06；无会议 Comments | https://arxiv.org/abs/2605.03677 | 高 |
| jang2026veto | 2026，Ijun Jang, Jewon Yeom, Juan Yeo, Hyunggyu Lim, Taesup Kim；*Stable On-Policy Distillation through Adaptive Target Reformulation（Veto）*；Findings of ACL 2026；arXiv:2601.07155 | 一致 | 5 人/题名/ID 一致；Comments：“10 pages, 5 figures, Accepted to Findings of ACL 2026”；最新为 v3 2026-07-11（题录未注版本号，无妨） | https://arxiv.org/abs/2601.07155 | 高 |
| jin2026eopd | 2026，Woogyeol Jin 等 8 人；*Entropy-Aware On-Policy Distillation of Language Models*；ICML 2026；arXiv:2603.07079 | 一致 | 8 人名单一致；Comments：“18 pages, 11 figures, ICML 2026” | https://arxiv.org/abs/2603.07079 | 高 |
| kim2016seqkd | 2016，Yoon Kim, Alexander M. Rush；*Sequence-Level Knowledge Distillation*；EMNLP 2016；arXiv:1606.07947 | 一致 | Comments：“EMNLP 2016”；2 人一致 | https://arxiv.org/abs/1606.07947 | 高 |
| ko2024distillm | 2024，Jongwoo Ko, Sungnyun Kim, Tianyi Chen, Se-Young Yun；*DistiLLM: Towards Streamlined Distillation for Large Language Models*；ICML 2024；arXiv:2402.03898 | 一致 | Comments：“ICML 2024”；4 人一致 | https://arxiv.org/abs/2402.03898 | 高 |
| li2026guidedopd | 2026，Gengsheng Li 等 11 人；*On-Policy Distillation with Curriculum Turn-level Guidance for Multi-turn Agents（Guided-OPD）*；arXiv preprint（v3 2026-11-09）；arXiv:2606.15912 | 一致 | 11 人名单与 abs 页一致；v1 2026-06-14，v2 2026-09-23，v3 2026-11-09；无会议 Comments | https://arxiv.org/abs/2606.15912 | 高 |
| li2026adv | 2026，Yiping Li, Fan Zhao, Zhibo Hou, Zhiyu An, Wan Du；*Demystifying On-Policy Distillation: Where Does the Teacher's Advantage Live?*；arXiv preprint（v1 2026-10-13）；arXiv:2610.19145 | 一致 | 5 人/题名/ID/v1 日期一致 | https://arxiv.org/abs/2610.19145 | 高 |
| liu2026simpleopd | 2026，Tao Liu 等 8 人；*Simple-OPD: Demystifying Warm-up for On-policy Distillation*；arXiv preprint（v1 2026-08-07）；arXiv:2608.06802 | 一致 | 8 人名单一致；v1 2026-08-07 | https://arxiv.org/abs/2608.06802 | 高 |
| ross2011dagger | 2011，Stephane Ross, Geoffrey Gordon, Drew Bagnell；*A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning（DAgger）*；AISTATS 2011, PMLR 15:627–635 | 一致 | PMLR 页面：PMLR 15:627–635, 2011，3 人一致；键内 “DAgger” 为方法名后缀，题录可保留 | https://proceedings.mlr.press/v15/ross11a.html | 高 |
| sanh2019distilbert | 2019，Victor Sanh, Lysandre Debut, Julien Chaumond, Thomas Wolf；*DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*；NeurIPS 2019 EEMLCC Workshop；arXiv:1910.01108 | 一致 | Comments：“Accepted at the 5th Workshop on Energy Efficient Machine Learning and Cognitive Computing - NeurIPS 2019”；4 人一致 | https://arxiv.org/abs/1910.01108 | 高 |
| sun2022epd | 2022，Yuxiang Sun, Qi Zhang；*Ensemble Policy Distillation with Reduced Data Distribution Mismatch*；IJCNN 2022（18–23 July 2022）；无 arXiv；IEEE Xplore（DOI 未核实） | 作者/题名/venue/年份已证；**DOI 未能证** | venue 已证：IJCNN 2022，18–23 July 2022；DBLP 记 pp. 1–8；Google Scholar 与作者主页 CV 互证作者 Yuxiang Sun, Qi Zhang。已尝试渠道：IEEE Xplore 检索（摘要页可定位，未取到 DOI 号）、DBLP、Google Scholar、qizhg.github.io 作者 CV。建议题录保留“DOI 未核实”，待 M7 前从 IEEE Xplore 条目补 DOI（格式 10.1109/IJCNNxxxx.xxxxxxx） | IEEE Xplore 条目（检索定位）；DBLP：https://test.dblp.org/pid/52/323-38.html?view=by-type ；作者 CV：https://qizhg.github.io/files/cv.pdf ；Scholar：https://scholar.google.com/citations?user=wJNQVS0AAAAJ | 中 |
| wang2026pathology | 2026，Rui Wang 等 7 人；*Demystifying On-Policy Distillation: Roles, Pathologies, and Regulations*；arXiv preprint（v1 2026-07-15）；arXiv:2607.13399 | 一致 | 7 人名单一致；v1 2026-07-15 | https://arxiv.org/abs/2607.13399 | 高 |
| wang2026smopd | 2026，Wen Wang 等 11 人；*SMOPD: Multi-Reward Reinforcement Learning via Specialize-and-Merge Online Policy Distillation*；arXiv preprint（v2 2026-08-21，21 页 5 图 12 表）；arXiv:2608.03092 | 一致 | 11 人名单一致；Comments：“21 pages, 5 figures, 12 tables”；v1 2026-08-04，v2 2026-08-21 | https://arxiv.org/abs/2608.03092 | 高 |
| yang2026gopd | 2026，Wenkai Yang 等 6 人；*Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation（G-OPD / ExOPD）*；arXiv preprint（v2 2026-02-26）；arXiv:2602.12125 | 一致 | 6 人名单一致；v1 2026-02-12，v2 2026-02-26 | https://arxiv.org/abs/2602.12125 | 高 |
| yu2026dopd | 2026，Xinlei Yu 等 16 人；*DOPD: Dual On-policy Distillation*；arXiv preprint（v1 2026-06-29）；arXiv:2606.30626 | 一致 | 16 人名单与 abs 页一致；v1 2026-06-29 | https://arxiv.org/abs/2606.30626 | 高 |
| verl2025opd | 2025–2026，verl Project（官方文档，非论文）；*On-Policy Distillation (OPD)* 与 *Recipe: Async On-Policy Knowledge Distillation Trainer*；官方框架文档；无 arXiv/DOI | 一致（文档作者署名可补，P2） | 两 URL 均可达。opd.html 页面署名作者 Jacob Helwig，Last updated 10/03/2026；async 页面署名 Brilliant Hanabi, furunding，Last updated 2025-11-08。题录把署名为“verl Project”不算错误，但建议在证据备注中补实名作者与更新日期；C 级证据定位不变 | https://verl.readthedocs.io/en/latest/algo/opd.html ；https://verl.readthedocs.io/en/latest/advance/async-on-policy-distill.html | 高 |

### A.3 对照综述与理论基准

| key | 报告题录（现状，摘要） | 核验结果 | 更正建议（正确字段） | 来源 URL | 置信度 |
|---|---|---|---|---|---|
| gou2020kd | 2020/2021，Jianping Gou, Baosheng Yu, Stephen John Maybank, Dacheng Tao；*Knowledge Distillation: A Survey*；IJCV 2021；arXiv:2006.05525；DOI:10.1007/s11263-021-01453-z | 一致 | Comments：“accepted for publication in International Journal of Computer Vision (2021)”；Related DOI 与题录一致；4 人一致 | https://arxiv.org/abs/2006.05525 | 高 |
| mansourian2025survey | 2025，Amir M. Mansourian 等 11 人；*A Comprehensive Survey on Knowledge Distillation*；TMLR（102 页，10 图，17 表；v2 2025-10-11）；arXiv:2503.12067 | 一致 | 作者数 **11 人**已逐一核对一致：Amir M. Mansourian, Rozhan Ahmadi, Masoud Ghafouri, Amir Mohammad Babaei, Elaheh Badali Golezani, Zeynab Yasamani Ghamchi, Vida Ramezanian, Alireza Taherian, Kimia Dinashi, Amirali Miri, Shohreh Kasaei。Comments：“Published at TMLR (102 pages, 10 figures, 17 tables)”；v2 2025-10-11 | https://arxiv.org/abs/2503.12067 | 高 |
| song2026opdsurvey | 2026，Mingyang Song, Mao Zheng；*A Survey of On-Policy Distillation for Large Language Models*；Work in Progress v5；arXiv:2604.00626 | 一致 | 2 人一致；Comments：“Work in Progress”；v1 2026-04-01，v5 2026-10-21 | https://arxiv.org/abs/2604.00626 | 高 |
| zhang2026formula | 2026，Bowen Zhang；*A Formula-Driven Survey and Research Agenda for On-Policy Distillation*；arXiv preprint（v1 2026-06-22；作者单位：Tsinghua University）；arXiv:2606.22793 | 题名/作者/ID/年份一致；**单位未能证** | abs 页与摘要未给出作者单位，“Tsinghua University” 无法从 arXiv 渠道证实。已尝试渠道：arXiv abs 页（无 affiliation 字段）。建议：删除单位字段，或回 PDF 首页机构行核实后再写；单作者 Bowen Zhang 一致 | https://arxiv.org/abs/2606.22793 | 中 |

### A.4 表 A 统计

- 一致：34 条。
- 不一致：**1 条** —— `guo2020kdcl`（作者前四位拼写错误）。
- 未能证：**2 项** —— `sun2022epd` 的 DOI；`zhang2026formula` 的作者单位。
- 题录计数备注（P2）：M0 §5.1 标注“定稿键（38）”，`references.md` 实际为 **37 条唯一键**（`czarnecki2019distilling` 在基干表与理论基准表重复计入一次）。建议统稿时统一计数口径：唯一键 37，含重复列出的条目行 38。

---

## 表 B　键使用一致性

> 扫描范围：`02-M1-definitions.md`、`03-M2-history.md`、`04-M3a-papers-drl.md`、`05-M3b-papers-llm.md`、`06-M4a-taxonomy-topology.md`、`07-M4b-knowledge-loss-domain.md`、`08-M5-theory-eval.md`、`09-M6-frontier.md`、`10-M5-comparison-table.md`。
> 扫描方式：正则 `@([a-z0-9]+)` 提取全部 `[@key]`，与 M0 §5.1 定稿注册表（37 键）逐一比对；另扫纯文本年份后缀 token 排查未带 `@` 的漏网键。

### B.1 正文使用但不在注册表内的键（必须统稿前处理）

| 问题键 | 应替换为（定稿键） | 出现位置（文件:行号） | 性质 |
|---|---|---|---|
| `rtpd1912` | `sun2019rtpd` | `02-M1-definitions.md:149`；`02-M1-definitions.md:156`；`02-M1-definitions.md:167` | 旧别名 `@` 残留，共 3 处 |
| `zhu2018one` | `lan2018one` | `02-M1-definitions.md:171` | 旧别名 `@` 残留，1 处 |
| `smopd2026` | `wang2026smopd` | `02-M1-definitions.md:174` | 旧别名 `@` 残留，1 处 |

- 另两个旧别名 **`kdsurvey2025`（→ `mansourian2025survey`）、`guidedopd2026`（→ `li2026guidedopd`）**：在 02–10 草稿的 `@` 引用中**未检出残留**。
- 误匹配排除：`08-M5-theory-eval.md:88` 出现的 `@8`、`@k` 来自指标名 **Pass@8 / Pass@k**，不是引用键，无需处理。

### B.2 注册表内但正文从未引用的键（孤条排查）

- 无。37 个定稿键在 02–10 草稿中至少被引用一次（含 10-M5 比较表首列的键名列示）。
- 引用频次最低的在册键：`ba2014do`（1 次，`07-M4b:132`）、`hsieh2023distillstep`（2 次）；均有正文归属，不构成孤条，建议保留。

### B.3 挂起的“待核候选键”（未入注册表，按规范不得作为已引用文献）

以下键仅出现在各章末尾的「新增引用键申请 / 待核」表中，正文未作归属断言；M7 核准并入 `references.md` 前，不得以 `[@key]` 形式进入正文。

| 候选键 | 位置 | 状态 |
|---|---|---|
| `bain1995bc` | `02-M1-definitions.md:243` | 待核（behavior cloning 早期论文） |
| `ouyang2022rlhf` | `02-M1-definitions.md:245` | 待核（RLHF 代表工作） |
| `rlvr-canonical`（待定） | `02-M1-definitions.md:246` | 待定代表性原始文献 |
| `dataset-distillation-canonical`（待定） | `02-M1-definitions.md:247` | 待定代表性原始文献 |
| `schmitt2018kickstarting` | `03-M2-history.md:118` | 待核（kickstarting 前史） |
| `rusu2016mixmatch` | `03-M2-history.md:119` | 待核（Mix&Match 前史） |

### B.4 历史文件与改名表中的旧名（非 `@` 引用，建议归档时清理）

| 位置 | 旧名 | 说明 |
|---|---|---|
| `03-M2-history.md:102` | `zhu2018one` | §3.4 改名说明表内文档性提及，同行已给定稿键 `lan2018one`；可保留，但建议旧名加“（旧别名）”括注 |
| `03-M2-history.md:106` | `rtpd1912` | 同上，改名说明表内文档性提及 |
| `00-keys.md:13,18,21,22,24` | `zhu2018one`、`rtpd1912`、`guidedopd2026`、`smopd2026`、`kdsurvey2025` | 初版注册表遗留；该文件已被 M0 §5 定稿注册表取代，建议 M7 归档时标注 superseded，避免下游误用 |
| `06-M4a-taxonomy-topology.md:138` | `czarnecki2019` | 正文 prose 简写（非键、非 `@` 引用），无害；如统一口径可写作 `czarnecki2019distilling` |

---

## 表 C　可疑事实抽查（已进入正文的数字/断言）

> 判定：可复核＝原文摘要/HTML 有直接对应表述；表述过度＝原文仅为条件性/消融性结论，草稿写成了确定或普适结论；无法复核＝原文渠道未取到对应表述。英文原句为证据。

| 编号 | 断言（草稿位置） | 判定 | 原文证据（英文原句）与出处 | 备注/边界 |
|---|---|---|---|---|
| C-1 | Rusu 单任务压缩最高约 15×；蒸馏用低温度 τ=0.01（`00-brief:124`；`07-M4b:225`；`08-M5:63`；`10-M5:15`） | 可复核 | HTML §4.3：“network size can be compressed by up to 15 times without degradation in performance”；“Distilled agents with 15 times fewer parameters perform on par with their DQN teachers”；Appendix A：“temperature (τ=0.01) was selected empirically from [1.0,0.1,0.01,0.001]” | 边界：15× 指**参数量**少 15× 且性能持平于 teacher；τ=0.01 是 KL 目标 softmax 的软化温度，不是训练温度。Atari 10 款游戏几何均值口径 |
| C-2 | Anil 等在 SGD 数据并行失效后仍提速，约 2×（`01-M0:58`；`07-M4b:251`；`08-M5:33`；`10-M5:16`） | 可复核（措辞需限定） | 摘要：“online distillation enables us to use extra parallelism to fit very large datasets about twice as fast”；“we can still speed up training even after we have already reached the point at which additional parallelism provides no benefit for synchronous or asynchronous stochastic gradient descent” | 边界：“about twice as fast” 是**借助额外并行度**在大数据集上的表述，不是固定 2× wall-clock 加速；“失效后仍提速”对应原文 “additional parallelism provides no benefit for SGD”。具体指标摘要未给 |
| C-3 | GKD 采用 π_mix 混合采样；JSD 在翻译任务表现最好、on-policy 优于 off-policy（`02-M1:235`；`07-M4b:239`；`08-M5:39`；`10-M5:24`；`00-brief:138`） | 部分可复核 / **表述过度** | 目标函数 HTML：“GKD uses a mixture of fixed dataset, either teacher-generated or ground-truth, and on-policy student-generated sequences”，目标式 $L=(1-\lambda)\mathbb{E}_{data}[D]+\lambda\mathbb{E}_{student}[D]$；翻译消融：“generalized JSD divergences perform better than forward or reverse KL”；A.15：“GKD corresponds to best performing variant on WMT, with λ=1 (on-policy) and JSD(0.1)” | 边界：① 混合发生在**序列级**（数据集序列 vs 学生自生成序列），草稿记号 $\pi_{\mathrm{mix}}=\lambda p_\theta+(1-\lambda)p_{\mathrm{data}}$ 写成了 token 分布混合，属形式化过度，建议改为序列混合口径；② “JSD 翻译最优”仅限 WMT en→de 消融、且最优为 JSD(0.1)，摘要未给 BLEU 百分数；③ “on-policy 普遍优于 off-policy” 在摘要级仅见 WMT/XSum 观察，不可外推为普适结论 |
| C-4 | Guided-OPD 相对 vanilla OPD，Score 平均 +21.1%、Success Rate +25.5%，小 student 增益更大（`03-M2:51`；`05-M3b:254`；`07-M4b:245`；`08-M5:86`；`10-M5` 同行） | 可复核 | 摘要：“On ALFWorld, ScienceWorld, and WebShop, distilling Qwen3 students from a Qwen3-30B-A3B teacher, Guided-OPD yields average relative gains of 21.1% in Score and 25.5% in Success Rate over vanilla OPD, with larger gains on smaller students” | 边界：相对增益均值，三环境平均；分任务分数、学生具体规模、显著性摘要未给；草稿已标“摘要级数字”，保持该限定 |
| C-5 | OPD-DA 为 3 条 peer policy 同环境共训（`01-M0:67`；`07-M4b:195`；`08-M5:35`；`10-M5:25`） | 可复核 | Fig.1 注：“there exist three policies that include feature extractor and linear layer”；Tables I/II 列 Online_Policy_1/2/3；框架本身记 $T$ 条 peer（Algorithm 1） | 边界：论文框架通用 $T$，**实验设定取 T=3**；正文宜写“实验中 3 条策略”，避免写成方法固定 3 peer |
| C-6 | Czarnecki 修正奖励项形式 $\hat r_t=-\ell(\pi(\tau_{t+1})\Vert\pi_\theta(\tau_{t+1}))$（`07-M4b`；`08-M5:47`；`09-M6:77`；`10-M5:21`） | 可复核 | Theorem 2：“one can add an extra reward term $\hat{r}_{t}=-\ell(\pi(\tau_{t+1})\Vert\pi_{\theta}(\tau_{t+1}))$”；Theorem 1  compatibility 条件：“there does not exist $\alpha_{\tau}\in\mathbb{R}$ such that $\nabla_{\theta}\ell(\tau|\theta)=\alpha_{\tau}\nabla\pi_{\theta}(\tau)$ almost everywhere” | 边界：定理基于 tabular 策略、有限状态 MDP 与强随机性假设；深度/自回归策略下无对应结论，草稿该限定已写明 |
| C-7 | 受控 token 翻转：重复翻转准确率 28.4%→74.5%，teacher 76.9%；mass/KL 选择比随机高 15–18 pp（`01-M0:91`；`08-M5:57`；`09-M6:15`） | 可复核 | 摘要：“repeated flips raise accuracy from 28.4% to 74.5%, close to the teacher's 76.9%”；“mass- and KL-based selection outperform random flips by 15-18 percentage points at counts of similar magnitude” | 边界：受控翻转实验；模型对与基准名摘要未给，M0 §6.4 已标；单翻转增益“modest”，不可夸大为 teacher 增益主要来自单 token 纠错 |
| C-8 | SeqKD：student 快 10×；greedy/beam +4.2/+1.7 BLEU；剪枝后参数 1/13、BLEU −0.4（`01-M0:75`；`07-M4b:239`；`10-M5:28`） | 可复核 | 摘要：“Our best student model runs 10 times faster than its state-of-the-art teacher”；“by 4.2/1.7 BLEU with greedy decoding/beam search”；“13 times fewer parameters than the original teacher model, with a decrease of 0.4 BLEU” | 边界：NMT/WMT 设定；离线 teacher-forced，非 on-policy |
| C-9 | DistilBERT 缩减 40% 参数、保留 97% 语言理解、快 60%（`01-M0:76`；`07-M4b:239`；`08-M5:63`；`10-M5:29`） | 可复核 | 摘要：“reduce the size of a BERT model by 40%, while retaining 97% of its language understanding capabilities and being 60% faster” | 边界：预训练阶段蒸馏；表示模型，非自回归策略 |
| C-10 | DistiLLM 相对近期 KD 最高 4.3× 提速（`01-M0:81`；`07-M4b:239`；`08-M5:63`；`10-M5:34`） | 可复核（基线口径待核） | 摘要：“achieving up to 4.3× speedup compared to recent KD methods” | 边界：对照基线是 “recent KD methods”，非 teacher/student 推理时延；具体效率基准设定摘要未展开，草稿已标“基准设定待核” |
| C-11 | EOPD 六个数学推理基准 Pass@8：+1.37 / +2.39 / +5.05（0.6B / 1.7B / 4B）（`03-M2:51,80`；`05-M3b:249`；`07-M4b:239`；`08-M5:88`；`10-M5:35`） | 可复核 | 摘要：“Pass@8 accuracy gains of +1.37 for Qwen3-0.6B-Base, +2.39 for Qwen3-1.7B-Base, and +5.05 for Qwen3-4B-Base compared to baseline on-policy distillation methods” | 边界：基线为 on-policy distillation；仅限数学推理域；分基准数字与稳定性曲线摘要未给 |
| C-12 | KDCL：ImageNet ResNet-50 78.2%（+1.4）、MobileNetV2 74.0%（+2.0）；检测/分割增益（`01-M0:61`；`10-M5:19`） | 可复核（检测项补记；分割仍未核实） | CVF 摘要：“ResNet-50 and MobileNetV2 achieve 78.2% and 74.0% top-1 accuracy on ImageNet, outperforming the original results by 1.4% and 2.0% respectively”；“the FPN detector is improved by 0.9% mAP” | 边界：M0 现记“检测/分割增益未核实”——其中**检测 +0.9% mAP 摘要已给出**，可补记；分割增益仍未取得数字。另见表 A 的作者更正 |
| C-13 | Sun & Fazli 2020（EPD）采用 reverse KL + ensemble（`00-brief:133`；M0 §2.1/§4 备注“reverse KL 来自转述、全文未核实”） | **无法复核 / 表述过度** | AAAI-RLG PDF 摘要全文：“We verify our algorithm in the OpenAI Atari game domain. The results show that the proposed approach achieves nearly full distillation and even greater performance on some tasks.” 摘要与可取文本中**未出现 KL 散度方向或 reverse KL 表述** | 已尝试渠道：AAAI-RLG PDF、作者主页 PDF、arXiv 检索（无预印本）。处置：任何确定结论不得把损失方向写为 reverse KL；草稿 `07-M4b:225` 已 hedge 为“来自转述、全文未核实”，保持；`00-brief:133` 的肯定式写法需在统稿前弱化 |
| C-14 | RTPD 蒸馏时间减半甚至更少；压缩比可达约 1.7%（`01-M0:65`；`07-M4b:225`；`08-M5:63`；`10-M5:23`） | 可复核 | 摘要：“This reduces the distillation time to half the original time or even less”；“even with compression ratios up to 1.7%” | 边界：Atari 2600；分游戏分数、基线设置与方差摘要未报告 |

---

## 表 D　按优先级排序的可执行修正清单

> P0＝题录错误 / 不存在的文献 / 无法复核却被写成确定结论；P1＝旧键残留 / 孤立条目 / 表述过度；P2＝格式与措辞。
> “建议改法”可直接替换；位置按文件:行号（行号以本次核验时文件内容为准）。

| 编号 | 优先级 | 问题 | 所在文件:位置 | 建议改法（可直接替换的文字） | 依据 URL |
|---|---|---|---|---|---|
| D-1 | **P0** | KDCL 作者前四位英文名错误（题录错误） | `references.md:15`（`guo2020kdcl` 行作者列）；同步更正 `01-M0-literature.md:61` §2.1 同行作者串 | 作者列改为：**Qiushan Guo, Xinjiang Wang, Yichao Wu, Zhipeng Yu, Ding Liang, Xiaolin Hu, Ping Luo**。删除现稿 “Qiang Guo, Xiao Wang, Yatao Wu, Zhaoyue Yu”。题名、venue（CVPR 2020）、CVF PDF URL 不变；可补页码 pp. 11020–11029 | https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Online_Knowledge_Distillation_via_Collaborative_Learning_CVPR_2020_paper.pdf ；https://arxiv.org/html/2412.12225v2 |
| D-2 | **P0** | Sun & Fazli 2020 的损失方向（reverse KL）在原文取不到，brief 写成肯定归属 | `00-brief.md:133`（“需 reverse KL + ensemble”） | 改为条件性表述：“ensemble 集成监督缓解实时 teacher 监督不稳定；损失方向（是否 reverse KL）全文未取得核实，不作归属断言”。正文草稿（如 `07-M4b:225`）已 hedge，保持限定，不得在 M3/M5 卡片中把 reverse KL 写成该文方法 | http://aaai-rlg.mlanctot.info/2020/papers/AAAI20-RLG_paper_34.pdf ；https://www.pooyanfazli.com/publications/Sun_AAAI20W.pdf |
| D-3 | **P0** | GKD “JSD 翻译最优 / on-policy 普遍优于 off-policy” 被写成确定结论；π_mix 记号把序列混合误作 token 分布混合 | `00-brief.md:138`；`02-M1-definitions.md:235`；`08-M5-theory-eval.md:39`；`10-M5-comparison-table.md:24` | 表述限定为：“WMT en→de 消融中 generalized JSD（最优为 JSD(0.1)）优于 FKL/RKL；on-policy 与混合序列在 WMT/XSum 观察上优于纯监督数据集，跨任务普适性与百分数待全文复核”。记号改为序列级混合：$\lambda$ 为学生自生成序列占比，$L=(1-\lambda)\mathbb{E}_{data}[D]+\lambda\mathbb{E}_{student}[D]$；不再写 $\pi_{\mathrm{mix}}=\lambda p_\theta+(1-\lambda)p_{\mathrm{data}}$ 形式的分布混合 | https://arxiv.org/abs/2306.13649 ；HTML：https://arxiv.org/html/2306.13649v3 |
| D-4 | P1 | 旧别名 `@rtpd1912` 残留 3 处 | `02-M1-definitions.md:149`、`:156`、`:167` | 三处 `[@rtpd1912]` 均替换为 `[@sun2019rtpd]` | https://arxiv.org/abs/1912.12630 |
| D-5 | P1 | 旧别名 `@zhu2018one` 残留 1 处 | `02-M1-definitions.md:171` | `[@zhu2018one]` 替换为 `[@lan2018one]` | https://arxiv.org/abs/1806.04606 |
| D-6 | P1 | 旧别名 `@smopd2026` 残留 1 处 | `02-M1-definitions.md:174` | `[@smopd2026]` 替换为 `[@wang2026smopd]` | https://arxiv.org/abs/2608.03092 |
| D-7 | P1 | `zhang2026formula` 作者单位 “Tsinghua University” 未能证 | `references.md:58` 作者单位括注 | 删除“作者单位：Tsinghua University”；或回 PDF 首页机构行核实后再补。在核实前题录只保留单作者 Bowen Zhang | https://arxiv.org/abs/2606.22793 |
| D-8 | P1 | `yu2024opdda` venue 存疑备注已过时（实为已证 IJCNN 2024） | `references.md:22`；`01-M0-literature.md:67` 与 §6.2 表 `yu2024opdda` 行 | 备注改为：“IJCNN 2024（IEEE Xplore doc 10651412，30 June–5 July 2024）；arXiv Comments 字段为空” | https://arxiv.org/abs/2406.05488 ；IEEE Xplore doc 10651412 |
| D-9 | P1 | `sun2022epd` DOI 缺失，题录仍标“DOI 未核实” | `references.md:44`；`01-M0-literature.md` §6.2 同行 | 保留“DOI 未核实”标记；M7 前从 IEEE Xplore 条目补 DOI（10.1109/IJCNNxxxx.xxxxxxx 格式）；venue/作者/年份已证，无需改作者 | https://test.dblp.org/pid/52/323-38.html?view=by-type ；https://qizhg.github.io/files/cv.pdf |
| D-10 | P1 | 6 个待核候选键尚未取得题录，存在被提前引用的风险 | `02-M1-definitions.md:243,245,246,247`；`03-M2-history.md:118,119` | 维持挂起状态：未回 abs/出版方页面核实作者/年份/ID 前，不得在正文以 `[@key]` 出现；M7 核准后再并入 `references.md` | 见 M0 §6.3 规范；本报告表 B.3 |
| D-11 | P1 | `00-brief.md` 仍沿用旧署名 “Zhu et al. 2018” | `00-brief.md:127` | 改为：“ONE（Xu Lan, Xiatian Zhu, Shaogang Gong, 2018, *Knowledge Distillation by On-the-Fly Native Ensemble*）” | https://arxiv.org/abs/1806.04606 |
| D-12 | P2 | `gu2024minillm` v1 题名括注多了 “MiniLLM:” 前缀 | `references.md:32` | 括注改为：“v1 题名 *Knowledge Distillation of Large Language Models*” | https://arxiv.org/abs/2306.08543v1 |
| D-13 | P2 | `verl2025opd` 文档实名作者与更新日期未记录 | `references.md:49` 证据备注 | 备注补：opd.html 作者 Jacob Helwig（更新 10/03/2026）；async recipe 作者 Brilliant Hanabi, furunding（更新 2025-11-08）；C 级证据定位不变 | https://verl.readthedocs.io/en/latest/algo/opd.html ；https://verl.readthedocs.io/en/latest/advance/async-on-policy-distill.html |
| D-14 | P2 | 注册表计数口径不一致：§5.1 标 38，唯一键实为 37 | `01-M0-literature.md:182`（“定稿键（38）”）；`references.md` 表头 | 统一口径：唯一键 37；`czarnecki2019distilling` 在基干表与理论基准表重复列出一次（条目行 38）。或在注册表注明重复计数 | 本报告表 A.4 |
| D-15 | P2 | `zhang2018deep` 缺页码与 DOI（venue 已证） | `references.md:23` | 补：CVPR 2018, pp. 4320–4328, DOI 10.1109/CVPR.2018.00454；arXiv Comments 未注会议的备注可保留 | https://openaccess.thecvf.com/content_cvpr_2018/CameraReady/0304.pdf |
| D-16 | P2 | 初版注册表 `00-keys.md` 旧别名遗留，易被下游误用 | `00-keys.md:13,18,21,22,24` | M7 归档时在文件头标注“superseded by M0 §5 定稿注册表”；旧别名行不再作为有效键使用 | 本报告表 B.4 |
| D-17 | P2 | 改名说明表内旧名未加“旧别名”括注 | `03-M2-history.md:102`（`zhu2018one`）、`:106`（`rtpd1912`） | 旧名后加“（旧别名，定稿键见同行）”；不影响 `@` 引用替换（D-4/D-5 仅针对 02-M1 的 `@` 残留） | https://arxiv.org/abs/1806.04606 ；https://arxiv.org/abs/1912.12630 |

### D.1 P0 条目汇总（最重要）

1. **D-1**：`guo2020kdcl` 作者前四位错误 → 更正为 Qiushan Guo, Xinjiang Wang, Yichao Wu, Zhipeng Yu（+ Ding Liang, Xiaolin Hu, Ping Luo），`references.md:15` 与 M0 §2.1 同步。
2. **D-2**：Sun & Fazli 2020 的 reverse KL 归属无法复核 → 弱化 `00-brief.md:133` 的肯定表述，正文不得写成确定结论。
3. **D-3**：GKD 的 “JSD 翻译最优 / on-policy 普适占优” 与 π_mix 分布混合记号表述过度 → 限定为 WMT 消融观察，混合口径改为序列级。

---

## 附：核验未覆盖项与遗留风险

- 2026 年 arXiv 文献（2601–2610 号段）版本迭代快；本报告以 2026-11-23 可取版本为准，M7 统稿前建议复核最新 vN 摘要是否有结论变更（与 M0 §6.5 风险提示一致）。
- `sun2022epd`、`sun2020ensemble` 全文未取得，损失方向、连续控制证据、分任务分数维持 B/C 级缺口标记；本报告未补造任何数字。
- 视觉 OKD 各表准确率（DML/ONE/KDCL/PCL 中经 Gou 2020 二手转引的数值，见 `10-M5:17,18,20`）本次未回原始论文表格逐条复核，沿用 M0 §6.4“二手待复核”标记。
- 本报告未修改 `references.md`、`01-M0-literature.md` 及任何 M1–M6 草稿；所有更正以表 D 清单形式移交统稿模块。
