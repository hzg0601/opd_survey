# M0 模块：文献检索、语料清洗与分类底稿（Online Policy Distillation 综述）

> 时间基准：2026-11-23。本文件是整篇综述的地基：后续 M1–M6 只使用本文件建立的文献库、引用键与定位编码。
> 规范依据：`00-brief.md`（记号、五维编码、元数据表列、引用键规则、反造假红线）；题录与键表与根目录 `references.md`、`opd-method-comparison.md` 一致。
> 证据等级：A 原始论文全文已读；B 原始论文仅摘要/题录级；C 官方框架文档/代码库；D 综述或二手解读（仅作线索）。全文可得性：`full` / `abs` / `doc`。

---

## 1. 检索方法与检索式

### 1.1 检索通道（已验证可用）

| 通道 | 用途 | 复核方式 |
|---|---|---|
| `https://arxiv.org/abs/<id>` | 取题录：标题、作者、摘要、提交历史、Comments（venue 线索）、Subjects | 逐条打开 abs 页核对作者顺序与题名；题名保留英文原文 |
| `https://arxiv.org/html/<id>v1`（或 vN） | 取全文：方法细节、损失公式、实验设置与数字 | 用分页参数续读，直到 `end_offset >= total_length`；摘要级条目在 §6 显式标注 |
| `general_search`（`site:arxiv.org`、会议名、论文题名加引号） | 发现 arXiv 未收录的会议版（CVPR/AAAI/IJCNN/AISTATS/IEEE）、作者主页 PDF、官方文档 | 会议版与 arXiv 题录交叉核对；二手来源只作线索，不单独支撑事实断言 |
| 会议/出版方页面 | CVF OpenAccess、ACM DL、PMLR、IEEE Xplore、AAAI 官网 | 核对 venue、页码、DOI；取不到全文的标 B/C |
| 官方框架文档 | verl Read the Docs（`verl.readthedocs.io`） | 证据等级 C；只记录接口与配置项，不当作研究结论 |

### 1.2 已证明无效的通道

- **`http://export.arxiv.org/api/query`**：被 robots.txt 禁止，本项目不使用（`00-brief.md` §9 已注明）。所有 arXiv 题录均走 abs 页 HTML 抓取。
- 未检索到 arXiv 预印本的会议论文（KDCL、Sun & Fazli 2020、Sun & Zhang 2022）：以会议页面/作者主页 PDF 为来源，题录中标注“无 arXiv 预印本（未检索到）”。

### 1.3 实际使用的检索式（可重现）

1. arXiv abs 直取（已知 ID）：`https://arxiv.org/abs/1503.02531`、`1511.06295`、`1804.03235`、`1706.00384`、`1806.04606`、`1902.02186`、`1912.12630`、`2306.13649`、`2406.05488`、`2006.05525`、`2503.12067`、`2604.00626`、`2606.22793`、`2606.15912`、`2608.03092`、`1312.6184`、`2306.08543`、`2402.03898`、`2603.07079`、`1606.07947`、`1910.01108`、`2305.02301`、`2401.01335`、`2608.06802`、`2605.03677`、`2606.30626`、`2610.19145`、`2607.13399`、`2602.12125`、`2601.07155`。
2. 题名引号检索（会议/作者核对）：
   - `"Online Knowledge Distillation via Collaborative Learning" Guo CVPR 2020`
   - `"Peer Collaborative Learning" Wu Gong online knowledge distillation`
   - `"Ensemble Policy Distillation" deep reinforcement learning Sun Fazli`
   - `"Ensemble Policy Distillation with Reduced Data Distribution Mismatch" Sun Zhang IJCNN 2022`
   - `Bucilu Caruana Erhan "Model Compression" KDD 2006`（作者第三人为 Niculescu-Mizil，已更正）
   - `"Distilling Step-by-Step" Hsieh arxiv`
   - `verl framework on-policy distillation documentation teacher student PPO distill loss`
3. 综述参考文献反查：通读 `song2026opdsurvey` HTML 目录与 §1–§2、`zhang2026formula` HTML 目录与 §1 证据分级表，提取代表方法名单，再逐条回 arXiv abs 核验题录。

### 1.4 复核纪律

- 作者、年份、venue、arXiv 号、实验数字一律以 abs 页/全文/出版方页面为准；核不到写“未核实”，不凭印象填。
- 摘要未给表格式数字的，元数据表“报告结果”列写“摘要未给出”，不得用摘要改写填充。
- 跨基准数字不排名；比较表必须带实验设置与局限两列（见 `opd-method-comparison.md`）。

---

## 2. 文献库元数据表

> 列定义严格按 `00-brief.md` §6（17 列）。编码：D1 拓扑 T0–T7；D2 来源 S0–S5；D3 载体 K1–K6；D4 目标 L1–L8；D5 领域 A1–A6。综述/理论基准条目的 D1–D5 标“—”。
> 基干 12 篇；扩展 21 篇；对照综述与理论基准 5 篇。

### 2.1 基干论文（12）

| key | year | authors | title | venue | arXiv/DOI/URL | 领域(D5) | 拓扑(D1) | 来源(D2) | 载体(D3) | 目标(D4) | teacher/student 结构 | 基准 | 报告结果 | 局限 | 证据等级 | 全文可得性 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hinton2015distilling | 2015 | Geoffrey Hinton, Oriol Vinyals, Jeff Dean | Distilling the Knowledge in a Neural Network | NIPS 2014 Deep Learning Workshop | arXiv:1503.02531 | A4（分类/语音通用基线） | T0 | S1 | K1 | L1 | 预训练大模型/specialist ensemble → 小 student | MNIST；商用语音声学模型 | 摘要：MNIST 取得意外结果；声学模型经集成蒸馏显著提升；摘要未给百分数 | 离线两阶段；非 OPD，谱系源头对照 | B | abs |
| rusu2015policy | 2015 | Andrei A. Rusu 等 9 人 | Policy Distillation | 投稿 ICLR 2016 | arXiv:1511.06295 | A1 | T0（主）；T1 副注 | S1 | K1 | L1 | 单任务大 DQN teacher → 小 student；多 teacher 合并入单一策略 | Atari 2600；DQN | 单任务压缩最高约 15×；多任务蒸馏策略优于单任务 teacher 与联合训练 DQN（据 brief/摘要） | teacher 需先训练；压缩比受 student 容量限制 | B | abs |
| anil2018large | 2018 | Rohan Anil, Gabriel Pereyra, Alexandre Passos, Robert Ormandi, George E. Dahl, Geoffrey E. Hinton | Large scale distributed neural network training through online distillation | arXiv preprint | arXiv:1804.03235 | A6 | T2 | S5 | K1 | L1 | 并行 n 份同构模型互教，交换陈旧 checkpoint 预测 | Criteo；ImageNet；6×10¹¹ token Common Crawl LM | SGD 加并行失效后仍提速约 2×；预测更可复现（摘要；具体指标未核实） | 依赖陈旧权重通信；非任务策略蒸馏 | B | abs |
| zhang2018deep | 2018 | Ying Zhang, Tao Xiang, Timothy M. Hospedales, Huchuan Lu | Deep Mutual Learning | CVPR 2018（arXiv 页未注明） | arXiv:1706.00384 | A4 | T2 | S3 | K1 | L1 | 多 peer 互为 teacher/student | CIFAR-100；Market-1501 | 综述转引：WRN-28-10/MobileNet 互教 80.28/77.39（CIFAR-100 top-1，二手待复核） | 无显式大容量 teacher；peer 同质化风险；视觉域 | B | abs |
| lan2018one | 2018 | Xu Lan, Xiatian Zhu, Shaogang Gong | Knowledge Distillation by On-the-Fly Native Ensemble | NeurIPS 2018 | arXiv:1806.04606 | A4 | T4 | S1 | K1 | L1 | 单多分支网络；分支聚合实时 native ensemble teacher | CIFAR-10/100、SVHN、ImageNet | 综述转引：ResNet32 68.82→73.39；ResNet110 74.67→78.38（二手待复核） | 虚拟 teacher 容量受限；视觉域 | B | abs |
| guo2020kdcl | 2020 | Qiang Guo, Xiao Wang, Yatao Wu, Zhaoyue Yu, Ding Liang, Xiaolin Hu, Ping Luo | Online Knowledge Distillation via Collaborative Learning | CVPR 2020 | CVF PDF（无 arXiv） | A4 | T2+T4 | S1 | K1 | L1 | 各 DNN 视为学生；集成预测+输入扰动构造软目标 | CIFAR-100、ImageNet；MS COCO 迁移 | ImageNet ResNet-50 78.2%（+1.4）、MobileNetV2 74.0%（+2.0）；检测/分割增益未核实 | 在线无显式大 teacher；视觉域 | B | abs |
| wu2021pcl | 2021 | Guile Wu, Shaogang Gong | Peer Collaborative Learning for Online Knowledge Distillation | AAAI 2021 | arXiv:2006.04147 | A4 | T2+T3+T4 | S1 | K1+K3 | L1+L4 | 多分支 peer；feature 拼装 ensemble teacher；时序均值 mean teacher | CIFAR-10/100、ImageNet | 综述转引：ResNet110 76.21→79.98（二手待复核） | 双 teacher 结构复杂；超参依赖经验；视觉域 | B | abs |
| czarnecki2019distilling | 2019 | Wojciech M. Czarnecki, Razvan Pascanu, Simon Osindero, Siddhant M. Jayakumar, Grzegorz Swirszcz, Max Jaderberg | Distilling Policy Distillation | AISTATS 2019 | arXiv:1902.02186 | A1/A2 | T0/T1 多变体对照 | S1/S2 | K1+K2 | L6+L1/L4 | 理论-经验基准：teacher/student 多角色关系对照 | 随机 MDP 网格世界（1k 次平均）；理论证明 | 朴素 on-policy 更新非梯度向量场；叠加奖励可震荡；加修正奖励 $\hat r_t$ 恢复梯度场；exp. entropy regularised 严格优于流行替代 | 理论多基于 tabular/网格世界；连续控制证据有限；未覆盖 LLM | A | full |
| sun2020ensemble | 2020 | Yuxiang Sun, Pooyan Fazli | Ensemble Policy Distillation in Deep Reinforcement Learning | AAAI 2020 RLG Workshop | 会议 PDF（无 arXiv） | A1 | T4 | S1 | K1 | 未核实（brief 注 reverse KL+ensemble） | 多 teacher 集成 → 紧凑 student | OpenAI Atari；DQN 框架 | 接近 full distillation，部分任务超 teacher；泛化/稳健性提升；具体数字未核实 | 仅 Workshop PDF；全文未读；损失方向与数字存缺口 | B | abs |
| sun2019rtpd | 2019 | Yuxiang Sun, Pooyan Fazli | Real-time Policy Distillation in Deep Reinforcement Learning | NeurIPS 2019 ML for Systems Workshop | arXiv:1912.12630 | A1 | T1 | S1 | K1 | 未核实（交叉熵/KL） | teacher 训练与 student 蒸馏同步，最新策略实时转移 | Atari 2600 | 蒸馏时间减半甚至更少；多数游戏 full distillation；压缩比可达约 1.7% | 实时 teacher 监督不稳定；Atari 域；方差未报告 | B | abs |
| agarwal2024gkd | 2024 | Rishabh Agarwal 等 7 人 | On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes | ICLR 2024 | arXiv:2306.13649 | A4 | T0 | S2+S3 | K1 | L1/L2/L3+L8 | 强 white-box teacher → 小 student；自生成 rollout 逐 token 监督 | 摘要生成、翻译、算术推理；任务无关指令微调 | 自生成序列缓解分布失配；可选替代损失；可接 RLHF；JSD 翻译最优、on-policy 优于 off-policy（具体数据集/百分数待核） | teacher 冻结；rollout 成本高；容量差距影响迁移 | B | abs |
| yu2024opdda | 2024 | Xinqiang Yu, Chuanguang Yang, Chengqing Yu, Libo Huang, Zhulin An, Yongjun Xu | Online Policy Distillation with Decision-Attention | IJCNN 2024（venue 据 brief，arXiv 页未注明） | arXiv:2406.05488 | A1 | T2 | S2 | K1+K3 | L1+L4 | 3 条 peer policy 同环境共训；Decision-Attention 差异化组员权重；无预训练 teacher | Atari BeamRider/Breakout/SpaceInvaders；PPO 与 DQN；CNN+线性层 | 两算法各任务曲线高于独立训练；优于等权平均聚合；全文无表格式百分数 | 仅 Atari 离散域；peer 数固定 3；双损失权重设定未讨论 | A | full |

### 2.2 扩展论文（21）

| key | year | authors | title | venue | arXiv/DOI/URL | 领域(D5) | 拓扑(D1) | 来源(D2) | 载体(D3) | 目标(D4) | teacher/student 结构 | 基准 | 报告结果 | 局限 | 证据等级 | 全文可得性 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bucilua2006model | 2006 | Cristian Buciluǎ, Rich Caruana, Alexandru Niculescu-Mizil | Model Compression | KDD 2006, pp.535–541 | DOI:10.1145/1150402.1150464 | A6 | T0 | S1 | K1 | L4 | 大型 ensemble selection → 小型神经网络 | KDD 表格/网页类任务；规模未核实 | 性能无显著损失下压缩 ensemble；数字未核实 | 谱系源头；无温度软标签概念；非 OPD | B | abs |
| ba2014do | 2014 | Lei Jimmy Ba, Rich Caruana | Do Deep Nets Really Need to be Deep? | NIPS 2014 | arXiv:1312.6184 | A4 | T0 | S1 | K1 | L4 | 深网 → 浅层全连接网 | TIMIT 音素识别 | 浅层网达深网精度，部分参数量相近；数字未核实 | 离线模仿；任务面窄；非 OPD | B | abs |
| kim2016seqkd | 2016 | Yoon Kim, Alexander M. Rush | Sequence-Level Knowledge Distillation | EMNLP 2016 | arXiv:1606.07947 | A4 | T0 | S1 | K5 | L4 | NMT teacher → 小 student | WMT 类 NMT；学生 10× 快于 teacher | +4.2/+1.7 BLEU（greedy/beam）vs 无 KD 基线；剪枝后参数量 1/13、BLEU −0.4 | 离线 teacher-forced；exposure bias；NMT 域 | B | abs |
| sanh2019distilbert | 2019 | Victor Sanh, Lysandre Debut, Julien Chaumond, Thomas Wolf | DistilBERT, a distilled version of BERT | NeurIPS 2019 EEMLCC Workshop | arXiv:1910.01108 | A4 | T0 | S1 | K1+K3 | L4 | BERT teacher → DistilBERT，预训练阶段蒸馏 | 预训练；模型缩减 40% | 保留 97% 语言理解，快 60% | 离线预训练蒸馏；表示模型非自回归策略 | B | abs |
| hsieh2023distillstep | 2023 | Cheng-Yu Hsieh 等 9 人 | Distilling Step-by-Step! | Findings ACL 2023 | arXiv:2305.02301 | A4 | T0 | S1 | K6+K1 | L4 | LLM teacher 抽 rationale → 小 student 多任务；测试时无需 LLM | 4 个 NLP 基准 | 更少数据超 finetune/KD；小模型超 few-shot LLM；分数未核实 | rationale 依赖 teacher；离线监督；非 on-policy | B | abs |
| sun2022epd | 2022 | Yuxiang Sun, Qi Zhang | Ensemble Policy Distillation with Reduced Data Distribution Mismatch | IJCNN 2022 | IEEE Xplore（无 arXiv） | A1/A2 | T4 | S1 | K1+K2 | L4/MSE 未细化 | EPD：ensemble teacher → 紧凑 student；DPD 缓解分布失配 | DQN；Atari + 连续控制 | EPD student 多 Atari 超 teacher；DPD 改善 teacher 学习与 student 蒸馏；分数未核实 | 无 arXiv；IEEE 全文未取得；连续控制证据待复核 | C/B | doc |
| ross2011dagger | 2011 | Stephane Ross, Geoffrey Gordon, Drew Bagnell | A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning（DAgger） | AISTATS 2011, PMLR 15:627–635 | PMLR v15/ross11a | A2/A5 | —（S4 谱系源头） | S4 | K5 | L4 | 学习者策略 + 专家迭代聚合数据集 | 两个模仿学习问题 + 序列标注 | 平稳确定性策略；归约假设下诱导分布下性能良好；误差 $O(\epsilon T^2)$ 量级（综述转述） | 需可查询专家；无分布级软监督；非 OPD 方法 | B | abs |
| gu2024minillm | 2024 | Yuxian Gu, Li Dong, Furu Wei, Minlie Huang | MiniLLM: On-Policy Distillation of Large Language Models | ICLR 2024 | arXiv:2306.08543 | A4 | T0 | S2 | K1 | L2 | white-box LLM teacher → 小 student | 指令跟随；学生 120M–13B 族 | 质量更精、exposure bias 更低、校准更好、长文本更优；分数未在摘要给出 | reverse KL mode-seeking 压缩多样性；sequence-level 方差待评估 | B | abs |
| ko2024distillm | 2024 | Jongwoo Ko, Sungnyun Kim, Tianyi Chen, Se-Young Yun | DistiLLM: Towards Streamlined Distillation for Large Language Models | ICML 2024 | arXiv:2402.03898 | A4 | T0 | S2/S3 | K1 | L3 | teacher → student；skew KL + 自适应 off-policy | 指令跟随；规模未核实 | 相对近期 KD 最高 4.3× 提速；任务分数未核实 | 自适应 off-policy 与严格 on-policy 边界需说明；效率基准设定待核 | B | abs |
| jin2026eopd | 2026 | Woogyeol Jin 等 8 人 | Entropy-Aware On-Policy Distillation of Language Models | ICML 2026 | arXiv:2603.07079 | A4 | T0 | S2 | K1 | L2+L1 自适应切换 | teacher → student；按 teacher 熵选 KL 方向 | 六个数学推理基准；Qwen3-0.6B/1.7B/4B-Base | Pass@8 +1.37 / +2.39 / +5.05 vs 基线 OPD；维持熵与高熵 token 低 FKL | 阈值 τ、top-k 额外超参；仅数学推理 | B | abs |
| chen2024spin | 2024 | Zixiang Chen, Yihe Deng, Huizhuo Yuan, Kaixuan Ji, Quanquan Gu | Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models | ICML 2024 | arXiv:2401.01335 | A4 | T7 | S2 | K5 | L4/DPO 式 | SFT 起步；模型与自身历史实例对弈 | Open LLM Leaderboard、MT-Bench、Big-Bench | 多基准显著提升，超补 GPT-4 偏好的 DPO；全局最优仅在对齐目标分布时达到 | 无显式 teacher 分布监督；序列级偏好；收敛依赖示范质量 | B | abs |
| liu2026simpleopd | 2026 | Tao Liu 等 8 人 | Simple-OPD: Demystifying Warm-up for On-policy Distillation | arXiv preprint | arXiv:2608.06802 | A4 | T0 | S1→S2 | K1 | L8 | 学生先 teacher CoT LoRA 热身，再 OPD；即插即用初始化 | 多样设置；基准/规模未核实 | 有效热身依赖 teacher 兼容 CoT，错误 rollout 亦有益；LoRA 近饱和平衡域内/OOD；分数未核实 | 热身结论限定 LoRA 设定；CoT 兼容性未形式化 | B | abs |
| hou2026uniopd | 2026 | Wenjin Hou 等 16 人 | Uni-OPD: Unifying On-Policy Distillation with a Dual-Perspective Recipe | arXiv preprint | arXiv:2605.03677 | A4/A5 | T0/T5 | S2 | K1 | L8 | 双视角：学生视角数据平衡，教师视角 outcome-guided margin 校准 | 5 领域 16 基准；LLM/MLLM；规模未核实 | 验证有效性与通用性；分数未核实 | 跨模态泛化边界待核；margin 校准依赖 outcome reward | B | abs |
| yu2026dopd | 2026 | Xinlei Yu 等 16 人 | DOPD: Dual On-policy Distillation | arXiv preprint | arXiv:2606.30626 | A4/A5 | T3 | S2 | K1 | L7 | 特权 dual teacher/自 teacher 双路；advantage gap 路由 token 监督 | LLM + VLM；规模未核实 | 优于 Vanilla OPD 及对照；稳定性/持续学习/OOD 验证；分数未核实 | privilege illusion 鸿沟；路由机制复杂 | B | abs |
| yang2026gopd | 2026 | Wenkai Yang 等 6 人 | Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation | arXiv preprint | arXiv:2602.12125 | A4 | T0 | S2 | K1 | L8 | G-OPD；reference model 可替换；专家合并入原 student | 数学推理、代码生成；多规模配对 | OPD 为奖励/KL 等权稠密 KL 约束 RL 特例；ExOPD（缩放 >1）跨配对占优；专家合并可超 teacher 边界 | reference 选择依赖 teacher 预 RL 版本可访问；奖励缩放理论边界未展开 | B | abs |
| jang2026veto | 2026 | Ijun Jang, Jewon Yeom, Juan Yeo, Hyunggyu Lim, Taesup Kim | Stable On-Policy Distillation through Adaptive Target Reformulation（Veto） | Findings ACL 2026 | arXiv:2601.07155 | A4 | T0 | S2 | K1 | L1/L2 目标重构 | logit 空间构造几何桥中间目标；低置信 token 抑制有害梯度 | 推理/生成任务；规模未核实 | 稳定优化，优于 SFT 与现有 on-policy 基线；分数未核实 | 桥接分布可达性假设待验；beta 超参 | B | abs |
| li2026guidedopd | 2026 | Gengsheng Li 等 11 人 | On-Policy Distillation with Curriculum Turn-level Guidance for Multi-turn Agents（Guided-OPD） | arXiv preprint | arXiv:2606.15912 | A5 | T6 | S3 | K1 | L8 | Qwen3 student ← Qwen3-30B-A3B teacher；teacher 按 turn 介入、课程退出 | ALFWorld、ScienceWorld、WebShop；Qwen3 族 | Score 平均相对 +21.1%、Success Rate +25.5% vs vanilla OPD；小 student 增益更大 | 介入概率课程需调参；三环境外泛化未证；退出后稳定性依赖衰减 | B | abs |
| wang2026smopd | 2026 | Wen Wang 等 11 人 | SMOPD: Multi-Reward Reinforcement Learning via Specialize-and-Merge Online Policy Distillation | arXiv preprint | arXiv:2608.03092 | A5/A4 | T5 | S2 | K1 | L8 | Stage1 多 reward 专用 teacher；Stage2 OPD 合并单一 student | 互补/冲突奖励设定；1.5B/3B/7B backbone | 跨三规模优于 GDPO；分数未核实 | 两阶段流水线长；专用 teacher 成本高；冲突奖励平衡依赖归一化 | B | abs |
| li2026adv | 2026 | Yiping Li, Fan Zhao, Zhibo Hou, Zhiyu An, Wan Du | Demystifying On-Policy Distillation: Where Does the Teacher's Advantage Live? | arXiv preprint | arXiv:2610.19145 | A4 | T0（对照设定） | S2 | K1 | 诊断性（非新目标） | 受控 token 翻转度量 teacher 纠错增益 | 失败轨迹受控实验；模型对未给出 | 单翻转增益有限；重复翻转 28.4%→74.5%（teacher 76.9%）；mass/KL 选择比随机高 15–18 pp | 结论限于受控翻转；非方法论文；基准细节未核实 | B | abs |
| wang2026pathology | 2026 | Rui Wang 等 7 人 | Demystifying On-Policy Distillation: Roles, Pathologies, and Regulations | arXiv preprint | arXiv:2607.13399 | A4 | T0（对照设定） | S2 | K1 | L7 | 病理分析：ST Mismatch、Length Exploitation；轻量正则 | 七个基准；规模未核实 | OPD 为探索催化剂不扩能力上限；提示多样性 > 每题采样数；裁剪/log 压缩缓解长度利用；分数未核实 | 病理归因基于信号质量；正则通用性待跨域验证 | B | abs |
| verl2025opd | 2025–2026 | verl Project（官方文档） | On-Policy Distillation (OPD)；Async On-Policy KD Trainer | 官方框架文档 | verl.readthedocs.io | A4 | T0（teacher serving） | S2（另载异步/延迟 buffer） | K1 | L8 | teacher logprob 独立资源池；student 优化同 PPO/GRPO worker；multi-teacher 支持 | Ray 调度；配置 `use_task_rewards`/`distillation_loss_coef`/`use_policy_gradient`/`loss_max_clamp` | 两路径：GKD 式直接反传；PG 式 $-\text{distill\_loss}$ 作 advantage 裁剪 IS；`use_task_rewards=true` 损失 $\mathcal L_{\mathrm{policy}}+\lambda_{\mathrm{distill}}\mathcal L_{\mathrm{distill}}$ | 证据 C，非研究论文；接口随框架演进，以当前文档为准 | C | doc |

### 2.3 对照综述与理论基准（5）

| key | year | authors | title | venue | arXiv/DOI/URL | 领域(D5) | 拓扑(D1) | 来源(D2) | 载体(D3) | 目标(D4) | 结构定位 | 基准 | 报告结果 | 局限 | 证据等级 | 全文可得性 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gou2020kd | 2020/2021 | Jianping Gou, Baosheng Yu, Stephen John Maybank, Dacheng Tao | Knowledge Distillation: A Survey | IJCV 2021 | arXiv:2006.05525；DOI:10.1007/s11263-021-01453-z | — | — | — | — | — | 对照综述：KD 三方案与视觉 OKD 名单 | 视觉分类对比表 | 见 §3 矩阵 | 无 DRL/LLM on-policy 覆盖；无理论分析 | A | full |
| mansourian2025survey | 2025 | Amir M. Mansourian 等 11 人 | A Comprehensive Survey on Knowledge Distillation | TMLR 2025 | arXiv:2503.12067 | — | — | — | — | — | 对照综述：宽口径 KD 分类 | §8.3 定量对比 | 见 §3 矩阵 | DRL 侧空白；LLM 章节偏名单 | A | full |
| song2026opdsurvey | 2026 | Mingyang Song, Mao Zheng | A Survey of On-Policy Distillation for Large Language Models | Work in Progress v5 | arXiv:2604.00626 | — | — | — | — | — | 对照综述：LLM OPD 统一视角 | §9 理解与评测 | 见 §3 矩阵 | DRL 谱系缺失；无收敛性定理；无统一可比协议 | A | full |
| zhang2026formula | 2026 | Bowen Zhang | A Formula-Driven Survey and Research Agenda for On-Policy Distillation | arXiv preprint | arXiv:2606.22793 | — | — | — | — | — | 对照综述：公式驱动 OPD 分类与理论 | §5/§7 诊断与 pilot protocol | 见 §3 矩阵 | LLM post-training 边界；DRL 空白；案例多为工业报告 | A | full |
| czarnecki2019distilling | 2019 | （见 §2.1） | Distilling Policy Distillation | AISTATS 2019 | arXiv:1902.02186 | A1/A2 | 理论评述基准 | — | — | — | DRL 策略蒸馏理论基准 | 网格世界 + 定理 | 见 §3 矩阵与 §2.1 | 年代早；未涉 LLM | A | full |

---

## 3. 已有综述覆盖矩阵

> 读法：每格写“覆盖程度（强/中/弱/无）+ 具体到什么粒度”。覆盖程度依据本次实际读到的目录、摘要与关键章节 HTML；未读章节已在 §6 标注。

### 3.1 覆盖矩阵

| 综述 | 定义辨析 | 历史谱系 | 分类框架 | 逐篇评述 | DRL 侧覆盖 | LLM 侧覆盖 | 理论 | 评测基准 | 应用域 | 挑战 |
|---|---|---|---|---|---|---|---|---|---|---|
| gou2020kd | 中：区分 offline/online/self-distillation 三方案（Fig.8）；online=teacher/student 同步更新、端到端 | 中：从 Hinton 2015 起列 KD 扩展；无 DRL 谱系 | 强：按知识类别（logit/feature/similarity）、训练方案、架构、算法、应用分类 | 弱-中：表格罗列方法/知识类型/teacher/student/准确率；无十要素卡片 | 无：未涉策略蒸馏/RL | 无（2020 前；NLP 仅通用 KD 简述） | 弱：无收敛性/梯度向量场分析 | 中：视觉分类对比表（CIFAR/ImageNet 准确率，各自骨干） | 视觉识别为主，兼及语音/NLP/检测/问答简述 | 简述未来方向，未展开 |
| mansourian2025survey | 中：三方案定义；在线=同时训练 | 弱-中：溯源 Hinton 2015；按 source/algorithm/scheme/modalities 组织 | 强：logit/feature/similarity × adaptive/adversarial/attention/contrastive/cross-modal/graph/multi-teacher；模态分类 | 弱：分类表罗列（含医疗/视觉多行）；无深度评述 | 无 | 中：§6.1 列 black-box/white-box、CoT、指令跟随、BERT-based/decoder-based；含 GKD、MiniLLM、TED、Distilling step-by-step 名单，未展开 on-policy 机制 | 弱 | 中：§8.3 定量对比（视觉为主） | 视觉、医疗、SSL、diffusion、foundation/LLM | §8.5/8.6 挑战与未来方向 |
| song2026opdsurvey | 强：统一视角=student-generated states × teacher information × policy updates；区分 on-policy/off-policy 状态源与 offline 固定集合 | 中：§2.1 从 classical KD 到 autoregressive distillation；引 SeqKD、DAgger；无 DRL 策略蒸馏谱系 | 强：三设计轴（反馈信号 logit/outcome/self-play；teacher 访问 white/black/teacher-free；损失粒度 token/sequence/hybrid）；覆盖自蒸馏、RL 联合、多 teacher、agentic、动态效率 | 中：章节内代表方法点名+机制归纳；无十要素卡片 | 弱：仅 DAgger 谱系与分布失配动机；无 DRL 策略蒸馏/实时共训文献 | 强：核心覆盖 MiniLLM、GKD、DistiLLM 及 2026 一批 OPD；self-distillation、multi-teacher、agentic OPD | 中：§2.3 f-divergence 框架；§2.4 capacity/scaling；§2.6 方差估计；无收敛性定理 | 中：§9 teacher reliability、transfer、failure modes；跨基准不可比讨论有限 | LLM 能力迁移、部署转换、结构化/多模态使用 | §11：监督下游价值、提示/rollout/teacher 查询/更新联合分配、生命周期控制、行为等价 |
| zhang2026formula | 强：working definition 划分 core OPD / OPD hybrids / OPD-adjacent 边界；反馈-to-update 路径 | 弱-中：§2 从 KD/SFT/RLVR 定位 OPD；无长谱系梳理 | 强：公式驱动两路线（direct-loss vs PG log-ratio）；变量分解（state source、support、temporal credit、gates/weights、vocabulary routing、regularizer） | 中：§3.4 representative methods；证据分级 E0–E3；附录 E 文献矩阵；无十要素卡片 | 无：明确 LLM post-training 边界 | 强：Table 1 列 GKD、MiniLLM、Revisiting/Rethinking/Many Faces/Unmasking、AOPD、vOPD、OPD+、TIP、SCOPE、StableOPD、EOPD、OPCD、OPSD 等 | 强：§4 temporal credit vs vocabulary routing；immediate/return-to-go/discounted/baseline-corrected 偏差边界；GAE-OPD、CR-OPD 假设；附录 A–D 推导 | 中：§5 actionability 诊断；§7 pilot protocol；reporting checklist；缺统一基准比较 | 工业报告（Qwen3/MiMo/GLM-5/DeepSeek-V4）、框架（SWIFT/verl/TRL/KDFlow/Tinker）、多模态/VLA/agentic 范围扩展 | §9 12 条开放问题（动态路由、可组合性、自适应支撑、反事实路由、轨迹级反馈、长上下文信用、路由理论、跨分词器/多模态/多 teacher、teacher 可恢复性、特权可压缩性、在线 OPD、评测协议） |
| czarnecki2019distilling | 强：系统定义 teacher distill / on-policy distill / +R / entropy regularised / N-distill / exp. entropy regularised / teacher V reward 变体 | 中：引 kickstarting、Mix&Match 等 DRL 蒸馏工作 | 中：选择流程图（Fig.1）按收敛保证、速度、teacher 强度、有无 V 选方法；Table 1 方程与性质对照 | 中-强：变体方程-性质对照；理论+实证分析 | 强：核心即 DRL 策略蒸馏 | 无（2019） | 强：Theorem 1 非梯度向量场；Theorem 2 修正奖励项；tabular 收敛条件；熵正则估计量方差分析 | 弱-中：随机 MDP 网格世界 1k 次平均；无标准 Atari 大基准对比 | DRL（离散/连续控制讨论） | on-policy 更新收敛性与分布保真权衡 |

### 3.2 本综述必须加厚的具体缺口（10 项）

1. **DRL 实时/同步共训谱系在 LLM 综述中整体缺失**：Song、Zhang 均未引 Rusu 2015、Czarnecki 2019、Sun & Fazli 2019/2020、Yu 2024。本综述需把 T1（实时同步）、T2（peer 共训）在 DRL 侧的代表方法补齐到每个子类 ≥2 个；现状 DRL 侧 T1 仅 2 篇（RTPD、Rusu 副注），T2 仅 1 篇（Yu 2024），需后续模块补检。
2. **T4 on-the-fly ensemble 虚拟 teacher 两条同族谱系未被串联**：视觉 OKD 侧 ONE/KDCL/PCL 与 DRL 侧 Sun 2020/2022 ensemble teacher，现有综述按视觉/RL 割裂，无跨域对照评述；本综述需在 6.1/6.2 把“分支即时聚合”与“多 teacher 集成监督”的同构关系画出。
3. **“时序拓扑在线”与“采样分布 on-policy”概念边界未被厘清**：Gou、Mansourian 把 online KD 当视觉方案；Song、Zhang 聚焦 LLM 学生自采样。没有综述在同一框架下区分 T1（teacher 同步训练）与 S2（学生自采样状态）——这正是 `00-brief.md` §3 的核心术语区分，M1 需加厚。
4. **理论—评测打通缺口**：Czarnecki 的收敛性/梯度向量场/修正奖励项结论未被 LLM OPD 综述引用；Song/Zhang 讨论方差与诊断，但未接 DRL 侧非平稳 teacher、修正奖励、exposure bias 的理论链条。M5 需把两侧理论并置对照。
5. **多 teacher 专家合并（T5）两侧对照不足**：LLM 侧 Uni-OPD、SMOPD 有代表；DRL/视觉侧 T5 专家混合与 T4 集成的边界缺乏对照；现有综述 multi-teacher 章节偏名单罗列，缺“路由—权重—能力保留”机制比较。
6. **Agent 多轮蒸馏覆盖薄弱**：仅 Song §7、Zhang §8.7 触及；turn 级门控介入（Guided-OPD）、跨轮信用分配、teacher handoff/recovery 目前每子类不足 2 个代表方法，属研究空白区，M3b/M6 需显式标注。
7. **评测不可比性无协议**：五篇综述均未给出跨方法可比协议；视觉表按各自骨干/数据集列准确率，LLM 报告按各自基准。缺“设置—指标—模型规模”对齐的评测框架，M5 需建对照表模板。
8. **工程实现侧无综述级整理**：仅 Zhang §8.5 点名框架；verl 类框架的两条更新路径（直接反传 vs PG 裁剪 IS）、异步/延迟 buffer、teacher serving 成本、多 teacher 部署，缺独立小节，M4b/M6 需加厚。
9. **谱系源头对照链未画全**：Buciluǎ 2006、Ba & Caruana 2014 在 KD 综述中被简述，但与策略蒸馏（Rusu 2015）、序列蒸馏（SeqKD 2016）的传承关系未形成谱系链，M2 需补。
10. **2025–2026 新工作题录核实缺口**：Song/Zhang 引用的一批 2026 论文（OPSD、SDFT、SDPO、AOPD、vOPD、OPD+、TIP、SCOPE、StableOPD、OPCD 等）题录未在本 M0 库逐条核验；后续模块申请新键前必须先回 abs 页核实，不得直接按综述缩写建键。

---

## 4. 五维定位初判表

> 主码为该方法最贴切的一维定位；副码/冲突码在“判定理由”列说明。跨维冲突典型：同一方法既是 T1（teacher 同步）又是 S1（teacher 轨迹）；或既是 T2 又是 T4。

| key | 定位码 | 判定理由（跨维冲突说明） |
|---|---|---|
| hinton2015distilling | `[T0/S1/K1/L1/A4]` | 离线冻结 teacher 对照基线；非 OPD，编码仅作谱系锚点。 |
| bucilua2006model | `[T0/S1/K1/L4/A6]` | ensemble 打标后离线压缩；K1 概率载体、L4 拟合目标。 |
| ba2014do | `[T0/S1/K1/L4/A4]` | 深网输出软模仿；无在线/自采样成分。 |
| rusu2015policy | `[T0/S1/K1/L1/A1]` | 主码 T0：teacher 训练完成后蒸馏；副注 T1——训练中在线跟踪 Q-learning 策略（brief 事实），时序上介于冻结与同步之间，M3a 需辨析。 |
| zhang2018deep | `[T2/S3/K1/L1/A4]` | peer 互教；状态来自同批训练样本（S3 混合插值不严格，实为共享数据集 S0/S3 边界，标 S3）。 |
| lan2018one | `[T4/S1/K1/L1/A4]` | 虚拟 teacher 由分支即时聚合；无独立 peer 互教，故主码 T4 而非 T2。 |
| anil2018large | `[T2/S5/K1/L1/A6]` | codistillation peer 互教；对端预测来自陈旧 checkpoint，来源主码 S5。 |
| guo2020kdcl | `[T2/S1/K1/L1/A4]` | 兼具 T4 集成软目标；主码取 T2（所有 DNN 对等协同），T4 为副码。 |
| wu2021pcl | `[T2/S1/K1+K3/L1+L4/A4]` | 同时含 T3 时序均值 teacher 与 T4 ensemble teacher；主码 T2，T3/T4 副码；载体 K1+K3。 |
| czarnecki2019distilling | `[T0/T1/S1/S2/K1+K2/L6/A1/A2]` | 理论基准：覆盖多种变体，不绑定单一拓扑；编码按变体集合标注。 |
| sun2020ensemble | `[T4/S1/K1/未核实/A1]` | ensemble teacher 实时监督；损失方向（reverse KL）来自 brief 转述，全文未核实，D4 留空待补。 |
| sun2019rtpd | `[T1/S1/K1/未核实/A1]` | teacher 训练与蒸馏同步（T1）；状态来自 teacher 最新策略（S1）；D4 摘要未细化。 |
| sun2022epd | `[T4/S1/K1+K2/L4/A1/A2]` | EPD 集成 teacher；DPD 变体缓解失配；D4 按 MSE/拟合类暂记 L4，待全文复核。 |
| yu2024opdda | `[T2/S2/K1+K3/L1+L4/A1]` | 群体 peer 共训；共享环境状态（S2 边界：状态由各 peer 同环境交互产生，非单一学生自采样，M4a 需说明）。 |
| agarwal2024gkd | `[T0/S2+S3/K1/L1/L2/L3/A4]` | teacher 冻结（T0）；状态为学生自采样与数据混合（S2+S3）；目标函数 FKL/RKL/JSD 对照，主码 L1，L2/L3 副码；可联合 RL（L8 副码）。 |
| gu2024minillm | `[T0/S2/K1/L2/A4]` | 冻结 teacher；学生自采样；reverse KL 为主目标。 |
| ko2024distillm | `[T0/S2/S3/K1/L3/A4]` | 自适应 off-policy 混合；skew KL 归 L3（JSD/广义散度族）。 |
| jin2026eopd | `[T0/S2/K1/L2+L1/A4]` | 高熵 token 切 forward KL；主码 L2，L1 副码。 |
| kim2016seqkd | `[T0/S1/K5/L4/A4]` | 序列级示范载体（K5）；CE 目标（L4）；离线 teacher-forced。 |
| sanh2019distilbert | `[T0/S1/K1+K3/L4/A4]` | 预训练语料监督；蒸馏+cosine+LM 三损失。 |
| hsieh2023distillstep | `[T0/S1/K6+K1/L4/A4]` | rationale 辅助信号（K6）为主，标签 K1。 |
| chen2024spin | `[T7/S2/K5/L4/A4]` | 自博弈/自蒸馏退化情形；序列级偏好载体；无外部 teacher 分布。 |
| liu2026simpleopd | `[T0/S1→S2/K1/L8/A4]` | 热身阶段 teacher CoT（S1），OPD 阶段学生 rollout（S2）；与任务训练联合（L8）。 |
| hou2026uniopd | `[T0/T5/S2/K1/L8/A4/A5]` | 单/多 teacher 统一框架；主码 T0，多 teacher 情形 T5；outcome margin 校准 L8。 |
| yu2026dopd | `[T3/S2/K1/L7/A4/A5]` | 特权 dual 教师/自教师；advantage 感知路由归 L7。 |
| yang2026gopd | `[T0/S2/K1/L8/A4]` | KL 约束 RL 形式；奖励缩放；reference model 可替换。 |
| jang2026veto | `[T0/S2/K1/L1/L2/A4]` | logit 桥接目标；梯度否决稳定 FKL/RKL 两侧。 |
| li2026guidedopd | `[T6/S3/K1/L8/A5]` | turn 级课程门控介入（T6）；teacher/student turn 混合（S3）。 |
| wang2026smopd | `[T5/S2/K1/L8/A5/A4]` | 多 reward 专用 teacher 专家混合；两阶段合并。 |
| li2026adv | `[T0/S2/K1/诊断/A4]` | 分析论文，无新优化目标；D4 记诊断性。 |
| wang2026pathology | `[T0/S2/K1/L7/A4]` | advantage 裁剪/log 压缩正则归 L7。 |
| ross2011dagger | `[—/S4/K5/L4/A2/A5]` | 模仿学习谱系源头；S4 DAgger 迭代聚合；不入 OPD 拓扑码。 |
| verl2025opd | `[T0/S2/K1/L8/A4]` | 工程框架；teacher serving 架构；直接反传/PG 裁剪 IS 两路径，L8 联合任务奖励。 |

---

## 5. 引用键注册表（定稿版）

> 规则：键 = 第一作者+年份+短词，全小写。旧键保留为别名，避免下游引用断裂。本表与根目录 `references.md` 完全一致。

### 5.1 定稿键（38）

**基干（12）**：`hinton2015distilling`、`rusu2015policy`、`anil2018large`、`zhang2018deep`、`lan2018one`、`guo2020kdcl`、`wu2021pcl`、`czarnecki2019distilling`、`sun2020ensemble`、`sun2019rtpd`、`agarwal2024gkd`、`yu2024opdda`。

**扩展（21）**：`bucilua2006model`、`ba2014do`、`kim2016seqkd`、`sanh2019distilbert`、`hsieh2023distillstep`、`sun2022epd`、`ross2011dagger`、`gu2024minillm`、`ko2024distillm`、`jin2026eopd`、`chen2024spin`、`liu2026simpleopd`、`hou2026uniopd`、`yu2026dopd`、`yang2026gopd`、`jang2026veto`、`li2026guidedopd`、`wang2026smopd`、`li2026adv`、`wang2026pathology`、`verl2025opd`。

**对照综述与理论基准（5）**：`gou2020kd`、`mansourian2025survey`、`song2026opdsurvey`、`zhang2026formula`、`czarnecki2019distilling`（理论基准同时列入基干表）。

### 5.2 待核项核实结果与键改名

| 旧键（别名） | 定稿键 | 核实结果 |
|---|---|---|
| `rtpd1912` | `sun2019rtpd` | 作者核实：Yuxiang Sun, Pooyan Fazli；NeurIPS 2019 ML for Systems Workshop；arXiv:1912.12630。 |
| `guidedopd2026` | `li2026guidedopd` | 第一作者核实：Gengsheng Li；共 11 人；arXiv:2606.15912（v3 2026-11-09）。 |
| `smopd2026` | `wang2026smopd` | 第一作者核实：Wen Wang；共 11 人；arXiv:2608.03092（v2 2026-08-21）。 |
| `kdsurvey2025` | `mansourian2025survey` | 第一作者核实：Amir M. Mansourian 等 11 人；TMLR 2025；arXiv:2503.12067。 |
| `zhu2018one` | `lan2018one` | 第一作者核实：Xu Lan（非 Zhu）；Xiatian Zhu, Shaogang Gong；NeurIPS 2018；arXiv:1806.04606。 |
| `bucilua2006model` | （键名保留） | 作者更正：Cristian Buciluǎ, Rich Caruana, **Alexandru Niculescu-Mizil**（旧 brief 提示的 “Erhan” 有误）；KDD 2006, DOI:10.1145/1150402.1150464。 |
| `guo2020kdcl` | `guo2020kdcl`（保留） | venue 更正：**CVPR 2020**（旧 brief 猜 AAAI 2020 有误）；无 arXiv 预印本；CVF PDF 可核。 |
| `wu2021pcl` | `wu2021pcl`（保留） | 作者：Guile Wu, Shaogang Gong；**AAAI 2021**；arXiv:2006.04147。 |
| `sun2020ensemble` | `sun2020ensemble`（保留） | AAAI 2020 RLG Workshop paper 34；无 arXiv；PDF 可核。 |
| `verl2025opd` | `verl2025opd`（保留） | 官方文档两篇：OPD 算法页 + 异步 OPD KD Trainer 配方；证据等级 C。 |

### 5.3 M0 新增键（相对 `00-keys.md`）

`kim2016seqkd`、`sanh2019distilbert`、`hsieh2023distillstep`、`sun2022epd`、`ross2011dagger`、`gu2024minillm`、`ko2024distillm`、`jin2026eopd`、`chen2024spin`、`liu2026simpleopd`、`hou2026uniopd`、`yu2026dopd`、`yang2026gopd`、`jang2026veto`、`li2026guidedopd`（改名自旧键）、`wang2026smopd`（改名自旧键）、`li2026adv`、`wang2026pathology`、`mansourian2025survey`（改名自旧键）、`lan2018one`（改名自旧键）。

---

## 6. 证据缺口与风险清单

### 6.1 仅摘要/题录级（B 级），未读全文

以下条目方法细节、实验数字仅来自 abs 摘要或出版方摘要；后续 M3/M5 写卡片与对照表前，必须补读 arXiv HTML 全文（分页续读到 `end_offset >= total_length`）：

- `rusu2015policy`、`anil2018large`、`zhang2018deep`、`lan2018one`、`guo2020kdcl`、`wu2021pcl`、`sun2020ensemble`、`sun2019rtpd`、`agarwal2024gkd`
- `bucilua2006model`、`ba2014do`、`kim2016seqkd`、`sanh2019distilbert`、`hsieh2023distillstep`、`gu2024minillm`、`ko2024distillm`、`jin2026eopd`、`chen2024spin`、`liu2026simpleopd`、`hou2026uniopd`、`yu2026dopd`、`yang2026gopd`、`jang2026veto`、`li2026guidedopd`、`wang2026smopd`、`li2026adv`、`wang2026pathology`

### 6.2 题录存疑 / 需复核

| key | 存疑点 | 已尝试的检索方式 | 处置 |
|---|---|---|---|
| `yu2024opdda` | venue：arXiv 页 Comments 字段为空；项目 brief 标注 IJCNN 2024 | 已读 abs 页与 HTML 目录；未检索到 IEEE/OpenReview 会议页 | 元数据表标注“venue 据 brief，arXiv 页未注明”；M3a 提交前用 IEEE Xplore 复核 |
| `guo2020kdcl` | 无 arXiv 预印本；仅 CVF PDF | `general_search` 题名+作者；arXiv abs 未定位到 ID | 以 CVF OpenAccess PDF 为来源；不编造 arXiv 号 |
| `sun2020ensemble` | 无 arXiv；Workshop 论文 PDF 两份（作者主页 + AAAI-RLG 站点） | `general_search` 题名+作者；Semantic Scholar 条目 Corpus ID 247951184 | 证据 B/abs；全文未读，损失方向（reverse KL）暂不写入确定结论 |
| `sun2022epd` | 无 arXiv；IEEE Xplore 条目 DOI 未取到；全文未取得 | `general_search` 题名；DBLP、作者主页 CV、Google Scholar 交叉核对 | 证据 C/B/doc；D4 与连续控制结论待全文复核 |
| `zhang2018deep` | venue CVPR 2018 为通行归属；arXiv 页 Comments 仅“10 pages, 4 figures” | abs 页核对 | 写卡片时需回 CVPR  proceedings 复核页码 |

### 6.3 2025–2026 工作未核实（不得建键引用）

以下名称来自 `song2026opdsurvey` / `zhang2026formula` 的参考文献与正文点名，**本 M0 库未取得可点开的题录**，后续模块不得在正文以引用键形式使用：

- Song 2026 综述引用：OPSD（Zhao et al. 2026h）、SDFT（Shenfeld et al. 2026）、SDPO（Hübotter et al. 2026）；Qiu et al. 2026、Ma et al. 2026a、Gao et al. 2026、He et al. 2026b、Gu et al. 2026b、Rang et al. 2026、Kang et al. 2026、Nicolicioiu et al. 2026、Dong et al. 2026b、Liao et al. 2026 等。
- Zhang 2026 综述 Table 1 核心证据：Revisiting / Rethinking / Many Faces / Unmasking OPD、AOPD、vOPD、OPD+、TIP、SCOPE、StableOPD、OPCD、OPSD；Hybrid：KDRL、SSOPD、RLSD、SRPO、SD-Zero、Distributional DAgger。
- 已定位但未纳入本批：`2605.06387`（AOPD）、`2605.132xx`（Teacher-Guided Policy Optimization，ID 未核实）。
- 已尝试检索：arXiv abs 直取已知 ID；`general_search` 缩写+题名；综述 HTML 参考文献段（Song v5 参考文献段位于全文尾部，本次未分页读完）。
- 处置：M3/M6 如需引用，先按 `00-brief.md` §8 单列“新增引用键申请”，回 abs 页核实作者/年份/题名/ID 后由 M7 核准。

### 6.4 事实数字待补（摘要未给出，禁止填充）

- `agarwal2024gkd`：具体数据集划分、FKL/RKL/JSD 各设置下的百分数、翻译任务 JSD 最优的对比数字，摘要未给出；brief 标注“待核”。
- `li2026guidedopd`：21.1% / 25.5% 为摘要相对增益均值；分任务分数、学生具体规模未核实。
- `wang2026smopd`：1.5B/3B/7B 上对 GDPO 的具体分数未核实。
- `li2026adv`：28.4%→74.5%、teacher 76.9%、+15–18 pp 均为摘要数字；受控实验的模型对与基准名未核实。
- 视觉 OKD 各表准确率（DML/ONE/KDCL/PCL）经 Gou 2020 综述二手转引，需回原始论文表格复核后方可进入 M5 对比表。

### 6.5 风险提示

- 本批 2026 年 arXiv 文献（2601–2610 号段）版本迭代快；引用时以所读版本号为准，M7 统稿前复核最新 vN 摘要是否有结论变更。
- `verl2025opd` 为框架文档证据（C 级），只支撑“框架提供某接口/配置项”的陈述，不支撑“该路径在某基准上更优”的结论。
- 综述二手描述（D 级）只能作为发现线索；凡 D 级转引的数字，进入正文前须回到原始论文。
