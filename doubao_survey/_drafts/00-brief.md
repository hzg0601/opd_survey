# OPD 综述项目共用规范（所有模块必读，强制执行）

> 本文件是唯一契约。所有模块的输出必须遵守本文件的记号、编码、卡片模板、引用键与写作规范，否则统稿时会被退回重写。
> 时间基准：2026-11-23。

## 1. 项目与文件

- 交付根目录：`D:\data\opd-survey`
- 草稿区：`D:\data\opd-survey\_drafts`（所有模块把草稿写到此处，不要写到别处，不要写进自己的临时目录后只给口头摘要）
- 最终交付（由 M7 生成）：`online-policy-distillation-survey.md`、`references.md`、`opd-method-comparison.md`（三份都放在 `D:\data\opd-survey` 根下）

模块文件命名（严格）：

| 模块 | 文件 | 负责内容 |
|---|---|---|
| M0 | `01-M0-literature.md`、`references.md`(初版)、`opd-method-comparison.md`(初版) | 文献库、元数据表、综述覆盖矩阵、引用键注册表 |
| M1 | `02-M1-definitions.md` | 第 2 章：定义、形式化、术语辨析、记号表 |
| M2 | `03-M2-history.md` | 第 3 章：发展历史与谱系 |
| M3a | `04-M3a-papers-drl.md` | 第 5 章前半（经典 KD / DRL 政策蒸馏 / 同步互教） |
| M3b | `05-M3b-papers-llm.md` | 第 5 章后半（理论、实时蒸馏、LLM on-policy、agent） |
| M4a | `06-M4a-taxonomy-topology.md` | 第 4 章分类框架 + 6.1 teacher–student 时序拓扑 + 6.2 轨迹/状态来源 |
| M4b | `07-M4b-knowledge-loss-domain.md` | 6.3 知识载体 + 6.4 散度与目标 + 6.5 应用域 + 第 8 章应用场景 |
| M5 | `08-M5-theory-eval.md` | 第 7 章：理论问题、评测指标、基准、跨方法比较 |
| M6 | `09-M6-frontier.md` | 第 9 章：挑战、开放问题、前沿 |
| M7 | `online-policy-distillation-survey.md` 等 | 统稿集成 |

## 2. 最终章节结构（章节号已固定，撰写时直接用这些号）

1. 引言（研究者为什么关心、范围界定、术语歧义、路线图、本综述相对已有综述的增量）— M7
2. 背景与形式化定义（MDP / 自回归策略 / 蒸馏损失；术语严格定义与易混概念对照）— M1
3. 发展历史与谱系（五条谱系 + 时间线表）— M2
4. 分类框架（五维 taxonomy + 二维矩阵 + 方法定位）— M4a
5. 基干论文深度评述（十要素卡片，12–14 篇）— M3a（5.1–5.6）/ M3b（5.7–5.13）
6. 细分类型算法综述（6.1 时序拓扑 / 6.2 轨迹来源 / 6.3 知识载体 / 6.4 散度与目标 / 6.5 应用域）— M4a（4、6.1、6.2）/ M4b（6.3、6.4、6.5）
7. 理论问题与评测（收敛性、非平稳 teacher、exposure bias、模式覆盖、指标与基准、跨方法比较）— M5
8. 应用场景与部署实证（域级案例、基准、算力/延迟约束）— M4b
9. 挑战、开放问题与前沿方向 — M6
10. 结论（总体判断 + 证据强度分级）— M7
参考文献 — M0 初版 → M7 定稿

## 3. 核心术语区分（全文必须一致，不得混写）

- **online policy distillation（DRL 语境）**：teacher 与 student（或多个 peer）在同一训练阶段同步更新，不依赖预训练完成的静态 teacher；关键词是「同步、one-stage、无冻結 teacher」。
- **on-policy distillation（LLM/序列模型语境）**：学生在自己生成的 rollout 状态上接受 teacher 的 token 级监督；关键词是「监督状态来自学生当前策略，解决 exposure bias」。
- **二者不等价**：前者是**时序拓扑**属性，后者是**采样分布**属性。一个方法可以 online 而不 on-policy（实时 teacher 但在 teacher 轨迹上监督），也可以 on-policy 而不 online（冻結 teacher、学生自采样）。
- 全文表述统一：讲 DRL 同步训练一律写“在线策略蒸馏（online policy distillation）”；讲 LLM 学生自采样蒸馏一律写“on-policy 蒸馏”；需要泛指两者时写“OPD 家族”并注明指哪一支。

## 4. 统一记号表（强制；不同章指不同对象即算错误）

| 记号 | 含义 | 约束 |
|---|---|---|
| $s_t,a_t,r_t$ | 时刻 $t$ 的状态、动作、奖励 | 离散时间下标一律 $t$ |
| $\tau$ | 轨迹 $\{(s_t,a_t,r_t)\}_{t}$ 或 token 序列 | 不分状态/动作轨迹 |
| $\pi_\theta,\pi_\phi$ | student 策略、teacher 策略 | $\theta$ 永远是 student，$\phi$ 永远是 teacher |
| $\pi_{\bar\phi}$ | EMA / 滞后 teacher（$\bar\phi_t=\alpha\bar\phi_{t-1}+(1-\alpha)\phi_t$） | 只用于 EMA 类方法 |
| $\{\pi_{\theta_k}\}_{k=1}^{K}$ | $K$ 个 peer 策略 | $k$ 是 peer 下标，$K$ 是 peer 总数 |
| $T$ | 蒸馏温度 | 不得用于表示时间步或轮数 |
| $c_t$ | 序列模型上下文 $(x_1,\dots,x_t)$ | 不得写作 $s_t$ |
| $p_\theta(v\mid c_t),q_\phi(v\mid c_t)$ | student / teacher 的 next-token 分布 | $p$=student，$q$=teacher |
| $D_{\mathrm{KL}}(p\Vert q)$ | forward KL（student 在前） | 方向写清，禁止只写 “KL” |
| $D_{\mathrm{JSD},\beta}$ | generalized JSD，权重 $\beta\in[0,1]$ | 不得复用 $\lambda$ |
| $\lambda$ | 轨迹/样本混合系数（$\pi_{\mathrm{mix}}=\lambda p_\theta+(1-\lambda)p_{\mathrm{data}}$） | 不得表示学习率 |
| $\eta$ | 学习率 | 唯一用途 |
| $L_{\mathrm{task}},L_{\mathrm{KD}},L_{\mathrm{feat}}$ | 任务损失、蒸馏损失、特征对齐损失 | 总损失写 $L=L_{\mathrm{task}}+\gamma L_{\mathrm{KD}}$，$\gamma$ 为蒸馏权重 |
| $Q^\pi(s,a),A^\pi(s,a)$ | 状态-动作价值、优势 | 上标标策略 |
| $\hat r_t$ | Czarnecki 式修正奖励 | 不与 $r_t$ 混用 |
| $H(\cdot)$ | 熵 | — |

公式编号规则：**按章编号**，形如 `(2.1)`、`(6.3)`，各章内从 1 连续递增。禁止跨章全局编号（并行撰写无法保证）。所有公式用 `$$ ... $$` 独立成行并在右侧或下一行标注编号；行内公式用 `$...$`。

## 5. 五维分类编码（强制使用编码，不要自创名称）

- **D1 teacher–student 时序拓扑**：`T0` 冻結静态 teacher（对照基线）；`T1` 实时同步 teacher–student（teacher 仍在训练）；`T2` 对称 peer 互教（codistillation / DML / 群体协同）；`T3` EMA / lagged teacher；`T4` on-the-fly ensemble 虚拟 teacher（多分支或 logits 聚合）；`T5` 多 teacher 专家混合（specialized mixture）；`T6` 按 turn / 课程门控的介入式 teacher；`T7` 自蒸馏退化情形（student 即 teacher 的副本/历史版本）。
- **D2 轨迹与状态来源**：`S0` 离线数据集；`S1` teacher 生成的轨迹/状态；`S2` student 自身 on-policy rollout；`S3` teacher–student 混合插值采样；`S4` DAgger 式迭代聚合；`S5` stale checkpoint / 延迟 buffer。
- **D3 知识载体**：`K1` 动作分布 / next-token logits / soft label；`K2` Q 值、return、advantage；`K3` 隐层特征、attention map、embedding；`K4` 关系型 / contrastive 知识；`K5` 轨迹级行为序列（示范、经验回放）；`K6` 辅助信号（格式、工具调用约束、verifier 反馈）。
- **D4 散度与优化目标**：`L1` forward KL；`L2` reverse KL；`L3` JSD / generalized JSD；`L4` cross-entropy / MSE；`L5` top-k / 截断支撑集散度；`L6` 熵正则化；`L7` advantage 加权 / PPO 式裁剪重要性采样；`L8` 与 RL 奖励或任务损失联合优化。
- **D5 应用域**：`A1` Atari / 离散游戏；`A2` 连续控制 / 机器人；`A3` 多智能体 / 自博弈；`A4` LLM 压缩与指令微调；`A5` 工具调用 / 规划 / 多轮 agent；`A6` 部署受限场景（工业控制、无线资源调度、端侧）。

每篇论文、每个算法必须在首次出现处标注形如 `[T2/S2/K1/L3/A4]` 的定位码。二维矩阵至少两张：`D1×D2`（拓扑×采样来源）与 `D3×D4`（知识载体×目标函数）。

## 6. 元数据表列定义（M0 建立，其他模块按此引用）

`key | year | authors | title | venue | arXiv/DOI/URL | 领域(D5) | 拓扑(D1) | 来源(D2) | 载体(D3) | 目标(D4) | teacher/student 结构 | 基准 | 报告结果 | 局限 | 证据等级 | 全文可得性`

- 证据等级：`A` 原始论文全文已读；`B` 原始论文仅摘要级；`C` 官方框架文档/代码库；`D` 综述或二手解读（**只能作为线索，不得单独支撑事实断言**）。
- 全文可得性：`full`（读过 arXiv HTML/PDF 正文）/ `abs`（只到摘要）/ `doc`（只看官方文档）。

## 7. 基干论文卡片模板（十要素，顺序固定，标题固定）

每个论文用三级标题 `### 5.x 作者+年份：短标题（key）`，下设固定八字小标题：

1. **问题动机** 2. **结构与角色**（teacher/student/peer，含 D1 编码） 3. **状态与样本来源**（D2） 4. **知识载体**（D3） 5. **损失与优化目标**（D4，含公式） 6. **理论或经验结论** 7. **基准与主要结果**（写明基准、指标、关键数字；数字必须来自全文或摘要，含糊就写“摘要未给出”） 8. **优点** 9. **缺陷与未解决问题** 10. **后续影响**

卡片末尾加一行 `分类定位：[T?/S?/K?/L?/A?]`。禁止把摘要改写当成卡片；第 6、9、10 项必须是评述性内容。

## 8. 引用与证据规范

- 草稿中用**引用键**，不编号：`[@rusu2015policy]`。M7 统稿时按首次出现顺序转成 `[1]…[N]`。
- 引用键命名 `第一作者+年份+短词`，全小写。M0 建立**引用键注册表**（在 `01-M0-literature.md` 末尾与 `references.md` 中同步），M1–M6 只许使用注册表内的键；确需新增键，必须在自己的草稿末尾单列“新增引用键申请”小节（key、完整题录、URL），由 M7 核准后并入 references.md。
- 每条事实必须有键。无法核实的一律写“仅据摘要/官方文档（未验证全文）”或“研究空白：未检索到直接证据”。
- **禁止**编造论文、作者、年份、数字、venue、arXiv 号。检索不到就写“未检索到”。

## 9. 检索通道（已验证可用，照此使用）

- 元数据：`https://arxiv.org/abs/<id>`（标题、作者、摘要、提交历史）。
- 全文：`https://arxiv.org/html/<id>v1`（或 vN），用分页参数续读直到 `end_offset >= total_length`；这是拿到方法细节与实验数字的主通道。
- 发现：`general_search`，可用 `site:arxiv.org`、`filetype:pdf` 等限定；`export.arxiv.org` API 被 robots.txt 禁止，**不要用**。
- 会议版信息（ICLR/NeurIPS/ICML/IJCNN 等）用 `general_search` 或 OpenReview 页面交叉核对。

## 10. 写作规范

- 正文中文；技术术语、算法名、模型名、论文标题保留英文。
- 每章开头一段**导读**（本章解决什么问题、依据哪些证据），章末一段**判断性小结**（证据强度、争议点、条件性判断）。不用口号式展望。
- 表格用 Markdown。表格必须能脱离正文独立读懂（列名自解释、单位写明、脚注写设置差异）。
- 严格区分「论文声称的收益」与「综述层面的条件性判断」，后者句式如“在 X 设置下该方法报告了 Y；该结论在 Z 条件下未必成立”。
- 每个细分类型至少 2 个代表方法/论文；不足则显式写 `研究空白`。
- 跨方法数字**不得跨基准排名**；比较表必须含“实验设置”与“局限”两列。
- 篇幅（中文字符，不含表格代码量）：M1 3000–4000；M2 3000–4000；M3a 5500–7000；M3b 5500–7000；M4a 5000–6500；M4b 5500–7000；M5 3500–4500；M6 2500–3500。

## 11. 已核实的关键事实（可直接使用；标注“待核”的必须自行验证）

### 11.1 源头与经典
- Hinton et al. 2015, *Distilling the Knowledge in a Neural Network*, arXiv:1503.02531（NIPS 2014 Deep Learning Workshop 报告，2015 年 arXiv 版；引用时需核对作者顺序 Hinton, Vinyals, Dean）：soft label + 温度 $T$，$q_i=\exp(z_i/T)/\sum_j\exp(z_j/T)$，$T>1$ 时学生学到类间相对相似度。
- Rusu et al. 2015, *Policy Distillation*, arXiv:1511.06295：单任务策略压缩最高约 15×；多任务策略合并优于单任务 teacher；训练中在线跟踪 Q-learning 策略；Atari；蒸馏用低温度（τ≈0.01）使分布更尖锐。
- Anil et al. 2018, *Large Scale Distributed Neural Network Training through Online Distillation*（codistillation），arXiv:1804.03235：并行 n 份模型互教、交换 checkpoint；在 SGD 数据并行失效之后仍能加速。
- Zhang et al. 2018, *Deep Mutual Learning*, arXiv:1706.00384：peer 互教，$L=L_{\mathrm{SL}}+D_{\mathrm{KL}}(p_k\Vert p_j)$，$K$ 网络扩展带 $1/(K-1)$ 系数。
- ONE（Zhu et al. 2018, *Knowledge Distillation by On-the-Fly Native Ensemble*），arXiv:1806.04606：多分支共享 backbone、实时 native ensemble teacher。
- KDCL（Guo et al. 2020）：ensemble soft logits 构造虚拟 teacher。
- PCL（Wu & Gong 2021, *Peer Collaborative Learning*）：EMA/mean teacher + peer collaborative。

### 11.2 DRL 在线/实时
- Czarnecki et al. 2019, *Distilling Policy Distillation*, arXiv:1902.02186：系统比较 policy distillation 变体，指出朴素 on-policy 蒸馏 + reward 的收敛问题，需加修正项 $\hat r_t=-\ell(\pi(\tau_{t+1})\Vert\pi_\theta(\tau_{t+1}))$ 才构成梯度向量场；提出 expected entropy regularised distillation。
- Sun & Fazli 2020, *Ensemble Policy Distillation in Deep Reinforcement Learning*：实时 teacher 监督不稳定，需 reverse KL + ensemble。
- *Real-time Policy Distillation in Deep Reinforcement Learning*, arXiv:1912.12630：teacher 训练与蒸馏同步，压缩比可达约 1.7%。
- Yu et al. IJCNN 2024, *Online Policy Distillation with Decision-Attention*, arXiv:2406.05488（作者 Xinqiang Yu, Chuanguang Yang, Chengqing Yu, Libo Huang, Zhulin An, Yongjun Xu，中科院计算所）：$T$ 个 peer policy 同环境共训；decision loss 对齐期望回报加权和 + 中间层特征损失；Decision-Attention 缓解朴素聚合导致的学生同质化；PPO 与 DQN，Atari。

### 11.3 LLM / agent
- Agarwal et al. ICLR 2024, *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*（GKD），arXiv:2306.13649：把 KD 视为带交互专家的模仿学习；学生在自生成序列上接受 teacher 逐 token 概率监督；$\pi_{\mathrm{mix}}=\lambda p_\theta+(1-\lambda)p_{\mathrm{data}}$；比较 FKL/RKL/generalized JSD，报告 JSD 在翻译任务最优、on-policy 普遍优于 off-policy；可与 RL 微调结合。（待核：具体数据集与百分数）
- Guided-OPD, arXiv:2606.15912（待核）：多轮 agent 中 teacher 按 turn 介入并按课程衰减，缓解跨轮误差累积导致的分布漂移；ALFWorld / ScienceWorld / WebShop。
- SMOPD, arXiv:2608.03092（待核）：Specialize-and-Merge 两阶段，多奖励专家 teacher + 多 teacher token 级加权混合在线蒸馏，用于多奖励 RL。
- verl 框架的 OPD 实现文档（待核）：区分 GKD 式直接反传与 PG 式把 $-\text{distill\_loss}$ 当 advantage 做 PPO 裁剪重要性采样。

### 11.4 已有综述（必须对照覆盖，且最终要超越）
- Gou et al., *Knowledge Distillation: A Survey*, arXiv:2006.05525：区分 offline / online / self-distillation 三方案；其 online 一节列出 DML、ensemble logits、auxiliary peers + group leader、multi-branch 共享 backbone、feature fusion teacher、codistillation、对抗式在线蒸馏。
- *A Comprehensive Survey on Knowledge Distillation*, arXiv:2503.12067。
- Mingyang Song & Mao Zheng, *A Survey of On-Policy Distillation for Large Language Models*, arXiv:2604.00626（2026-04-01 提交，v5 2026-10-21）：以“学生生成状态 × teacher 信息 × 策略更新”的交互为统一视角，串联 distillation / self-distillation / 多 teacher / RL / 交互 agent，核心问题是“学生演化时指导何时仍然可靠且可学”；按目标函数、白盒 logits、损失粒度分类的对照表。
- Bowen Zhang, *A Formula-Driven Survey and Research Agenda for On-Policy Distillation*, arXiv:2606.22793（2026-06-22）：以“反馈→更新”问题建模，两条路线（直接分布损失 / policy-gradient 式 log-ratio 更新）；区分 temporal credit（teacher–student log-ratio 回报如何按 rollout 加权）与 vocabulary routing（负反馈压制某 token 后概率质量往哪搬）；给出 GAE-OPD、CR-OPD 假设与 reporting checklist。

**本综述的增量方向（必须在正文中兑现）**：① DRL 与 LLM 两支谱系统一在五维框架下；② 逐篇十要素评述（已有综述只做表格式罗列）；③ 理论—评测打通（收敛性修正项、exposure bias、评测不可比性）；④ 分类粒度细到子类（7 种拓扑 × 6 种来源 × 6 种载体 × 8 种目标）。

## 12. 反造假红线

不得编造论文、实验数字、机构归属、基准结果、arXiv 号；不得把“摘要没写的细节”写成确定的实验结论；不得把综述二手描述当作原始论文的结论。凡拿不准，宁可写“未核实”并给出待查线索。
