# 现有分类法来源汇总

本文件汇总构建细粒度分类法之前的全部来源；分类法草案见 `taxonomy_draft.md`。

## 1. thinkwee/AwesomeOPD（repo A）

- 仓库自带分类（一级章节）：Surveys/Foundations & Position；White-Box OPD；Black-Box；OPSD 特权上下文自蒸馏；Iterative Self-Bootstrapping；OPD-RL Hybrids；Reasoning OPD；Multimodal OPD；Agent & Embodied；Speculative-Decoding Distillation；Frameworks；Industrial/Production Reports。
- 判定准则：**OPD = C1 学生从自身策略采样 + C2 教师在这些样本上给出稠密监督**；部分满足者带 strictness note。
- 四个设计轴：teacher source（外部 / 同模型特权上下文 / 早期 checkpoint / 多教师 / 判别器）；supervision signal（logits、top-k、序列奖励、文本打分、判别器、验证器、特征）；rollout consumption（全部 / 选择 / 截断 / 替换 / 作为 PG 样本）；pipeline slot（冷启动 / 中段 / 替代 RL / RL 内部 / 阶段间 / 压缩 / 持续锚定）。
- 另有 Curator's Picks 阅读顺序与每 entry 的 technical-details / strictness notes。

## 2. chrisliu298/awesome-on-policy-distillation（repo B）

- 结构性分类：Surveys and Position Papers；Essays；Core OPD Papers（Foundations、Gap-Bridging、Stability and Objective Design、Self-Distillation、Context and Experience Internalization、Efficiency/Systems/Privacy）；Adjacent and Enabling Work（Cross-Tokenizer、Mismatch、Preference/Reward/Hybrid RL+KD、Self-Play、Precursors）；Domain Extensions（Agents、Multimodal、Speech、Diffusion/Flow、Embodied、SpecDec）；Technical Reports；Frameworks。
- Core vs Adjacent 操作判据：若移除 OPD loop 组件后贡献仍成立，则归 adjacent。
- 两个交叉轴：**By Teacher Type**（7 类：外部白盒、外部黑盒、特权上下文自教师、跨深度自教师、非特权自教师、上下文条件教师、多教师/生命周期教师）；**By Primary Goal**（8 类：压缩/强弱迁移、稳定性/目标设计、后 RL 巩固、持续学习、RL 替代/增强、推理压缩、黑盒蒸馏、安全对齐）。

## 3. nick7nlp/Awesome-LLM-On-Policy-Distillation（repo C）

- 7 个主题：Objectives and update rules；Teacher and supervision construction；Data and training dynamics；Agentic and multi-turn distillation；Mechanisms, failures, and evaluation；Applications and systems；Foundations and related background。
- 结构化 role tags：Direct OPD、Hybrid OPD、Teacher-mediated RL、Analysis、Interactive imitation（这是区分「更新发生在哪里」的关键线索）。
- loss-taxonomy.md：把每个方法拆成 target、gradient、sampling 三件事；列出 f-divergence、token-level surrogate、未来回报、token selection、无偏 top-k、特权自教师等目标族。
- key-equations.md：明确「前缀分布 / 条件目标 / 梯度估计器」三件事相互独立，给出 FKL/RKL、GKD JSD、MiniLLM 序列反向 KL、OPSD 自教师方程、TIP token 选择方程。
- method-comparison.md / reading-order.md / benchmarks.md：给出按监督接口、成本瓶颈、失败模式的比较框架。

## 4. 核心综述（survey papers）

| arXiv | 综述 | 主要贡献 |
|---|---|---|
| 2604.00626 | A Survey of On-Policy Distillation for LLMs | 按反馈信号、教师访问模式、损失范围组织；提出学生状态—教师信息—策略更新的统一视角；repo C 的配套阅读指南 |
| 2605.18141 | A Brief Overview: On-Policy Self-Distillation in LLMs | 自蒸馏八类设计分类 |
| 2606.22793 | A Formula-Driven Survey and Research Agenda for OPD | 从「反馈到更新路径」的七个变量重建分类；提出 E0–E3 证据层级 |
| 2608.25936 | One Symptom, Three Levers: A Critical Review of OPSD | 以崩塌为单一症状，提出三类干预杠杆 |
| 2604.07941 | LLM Post-Training: A Unified View of Off-Policy and On-Policy Learning | 按数据—策略失配统一 SFT/RL/OPD |
| 2605.16826 | Decoupling KL & Trajectories | 前缀来源 × KL 方向 → SFT / on-policy SFT / offline-RL distillation / OPD |

## 5. 综合观察

1. 三个仓库的分类维度高度互补：A 偏「教师访问 + 数据使用」，B 偏「方法角色 + 目标」，C 偏「优化对象 + 反馈构造」。
2. 现有分类的不足：同一方法常横跨多个轴但缺少稳定的叶类别名称；「应用域」与「机制」混在一级目录；诊断/分析论文缺少与算法论文并列的类别；工业报告与框架工具与学术方法混排。
3. 本综述的分类法应：以「教师信息来源 → 监督信号 → 状态/rollout → 更新位置 → 目标/领域」的因果链为主轴，取 30 余个命名叶类别；每类给出定义、正例、反例、代表论文，并允许一篇论文有一个主类与多个次类。
