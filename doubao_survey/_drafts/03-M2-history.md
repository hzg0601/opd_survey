# 3 发展历史与谱系

## 3.0 章首导读

本章把通常被分写在“知识蒸馏综述”与“大模型 on-policy 蒸馏综述”中的材料放回同一条时间轴，回答三个问题：每一阶段要解决的起点问题是什么、哪一项工作构成了方法上的关键转折、转折之后又留下了什么未解决的问题。证据基础为 M0 文献库：基干 12 篇、扩展 21 篇、对照综述与理论基准 5 篇；其中全文已读（A 级）仅 `czarnecki2019distilling`、`yu2024opdda` 及三篇对照综述，其余多为摘要/题录级（B 级），凡结论依赖未读全文处本章均显式标注。本章沿用 M1 的术语约定：DRL 脉络称“在线策略蒸馏（online policy distillation）”，LLM 脉络称“on-policy 蒸馏”，二者分别约束时序拓扑与采样分布，不混写。谱系划分以五维编码中的 D1（拓扑）与 D2（状态来源）为主轴，知识载体与目标函数作为次级线索。

## 3.1 五条谱系

### 3.1.1 压缩与软标签谱系：从集成打标到温度软化

**起点问题。** 2006 年前后的核心诉求是模型压缩：大型集成（ensemble）精度高但部署代价大，能否用一个小型神经网络在几乎不损失性能的前提下复刻集成的预测。Buciluǎ 等在 KDD 2006 的工作 `bucilua2006model` 用大型选择式集成给小网络打标，在表格与网页类任务上完成压缩；此时迁移对象已是模型输出而非人工硬标签，但尚未形成“类间相对相似度”的概念，拟合目标为 MSE/交叉熵一类的输出匹配。

**关键转折。** Ba & Caruana 2014 的 `ba2014do` 进一步显示，深层网络学到的表征可以被浅层全连接网直接模仿，浅网在音素识别任务上达到深网精度；这一步把“模仿模型输出”从集成压缩推进到架构深度压缩。真正的概念转折由 Hinton 等 2015 的 `hinton2015distilling` 完成：引入温度 $T$ 软化 teacher logits，$T>1$ 时分布变平滑，暴露类间相对相似度，即所谓 dark knowledge；学生同时在软标签与硬标签上训练。温度把“教师知道什么”从单点类别判断扩展为整段类间结构，成为后续所有软标签谱系的公共母版。

**遗留问题。** 该谱系从一开始就是离线两阶段设定：teacher 先训练完成、参数冻结，student 在 teacher 轨迹或固定数据上拟合；压缩比受 student 容量限制，且软标签面向分类分布设计。温度如何迁移到自回归序列分布与序贯决策策略上、软化支撑集如何选取，在本谱系内没有回答。

### 3.1.2 序列蒸馏谱系：teacher-forced 示范与误差累积

**起点问题。** 机器翻译等序列任务中，teacher 模型大、推理慢，需要把序列级行为压缩到小模型；与分类不同，序列输出是逐 token 链式生成的，不能只在固定输入上拟合类别分布。Kim & Rush 2016 的 `kim2016seqkd`（SeqKD）在 NMT 上做序列级蒸馏：teacher 生成译文（或 teacher-forced 构造的目标序列）作为示范，student 在序列级交叉熵下学习，学生推理速度约为 teacher 的 10 倍，剪枝后参数量可压到约 1/13。

**关键转折。** Sanh 等 2019 的 `sanh2019distilbert` 把蒸馏前移到预训练阶段：BERT teacher 的 soft 标签、隐层特征与语言建模损失共同约束 DistilBERT，模型缩减约 40%、保留约 97% 的语言理解能力、推理快约 60%。这一步确立了“预训练蒸馏 + 特征对齐”的范式，但监督上下文仍来自 teacher 侧或固定语料。Hsieh 等 2023 的 `hsieh2023distillstep`（Distilling Step-by-Step）则把迁移载体从 token 分布扩展到 rationale：LLM teacher 抽出推理步骤作为辅助信号，小 student 多任务学习，测试时无需调用 LLM。

**遗留问题。** 整条谱系长期采用离线 teacher-forced 数据构造：训练时 student 看到的是 teacher 或参考序列的前缀，测试时却要基于自身生成的前缀继续解码，训练-测试分布不一致即 exposure bias；序列级示范（K5）与 rationale（K6）都没有回到学生自身 rollout 状态上收集监督。这一缺口要等到 LLM on-policy 谱系才被正面处理。

### 3.1.3 DRL 策略蒸馏谱系：压缩合并、理论修正与实时集成监督

**起点问题。** 强化学习中策略同样可以被压缩：Rusu 等 2015 的 `rusu2015policy`（Policy Distillation）在 Atari 上把大 DQN teacher 的动作分布蒸馏给小 student，单任务压缩最高约 15 倍；多任务设定下，把多个 teacher 策略合并入单一策略优于单任务 teacher 与联合训练 DQN。该工作主设定仍是 teacher 先训完再蒸馏（T0），但已注记训练中在线跟踪 Q-learning 策略的做法，时序上介于冻结与同步之间。

**关键转折。** Czarnecki 等 2019 的 `czarnecki2019distilling`（Distilling Policy Distillation）是本谱系的理论基准：系统比较 teacher distill、on-policy distill、叠加奖励、熵正则化等变体，证明朴素 on-policy 蒸馏加奖励项不构成梯度向量场，叠加奖励会导致震荡；需引入修正奖励项
$$\hat r_t=-\ell\!\left(\pi(\tau_{t+1})\Vert\pi_\theta(\tau_{t+1})\right) \tag{3.1}$$
才能恢复梯度场，并提出 expected entropy regularised distillation。此后工程侧转向实时与集成：Sun & Fazli 2019 的 `sun2019rtpd` 让 teacher 训练与 student 蒸馏同步推进（T1），压缩比可达约 1.7%；`sun2020ensemble` 以多 teacher 集成构造虚拟 teacher 监督紧凑 student（T4）；Sun & Zhang 2022 的 `sun2022epd` 在 EPD 基础上提出 DPD 变体缓解 teacher 与 student 间的数据分布失配，并把考察面扩展到连续控制。

**遗留问题。** 实时 teacher 监督不稳定，方差与非平稳性缺少系统刻画；`sun2019rtpd`、`sun2020ensemble` 的损失方向（KL/CE/reverse KL）在现有材料中未核实；理论结论多基于 tabular 与网格世界，连续控制证据有限；整条谱系在 2024 年前未与 LLM 蒸馏文献对话。

### 3.1.4 在线互教谱系：并行副本、虚拟集成与决策注意力

**起点问题。** 离线蒸馏需要先备一个大容量 teacher，成本高且 teacher 本身可能不可得；能否让多个模型在同一训练阶段互为 teacher、同步提升。Anil 等 2018 的 `anil2018large`（codistillation）把并行 $K$ 份同构模型作为 peer 互教，交换陈旧 checkpoint 上的预测；在 SGD 数据并行失效之后仍可获得约 2 倍提速。这是 T2 对称 peer 拓扑的早期工程形态，监督信号来自延迟副本（S5）。

**关键转折。** Zhang 等 2018 的 `zhang2018deep`（DML）以对称 KL 约束 peer 间分布：$L=L_{\mathrm{SL}}+D_{\mathrm{KL}}(p_k\Vert p_j)$，$K$ 网络扩展时带 $1/(K-1)$ 系数，把互教从 checkpoint 交换纯化输出分布匹配。Lan 等 2018 的 `lan2018one`（ONE）转向单网络多分支：分支输出即时聚合为 on-the-fly native ensemble teacher（T4），无独立 peer。Guo 等 2020 的 `guo2020kdcl`（KDCL）在 peer 对等协同之上叠加集成预测与输入扰动构造软目标；Wu & Gong 2021 的 `wu2021pcl`（PCL）进一步引入特征拼装 ensemble teacher 与时序均值 mean teacher（T3），载体扩展到 K1+K3。Yu 等 2024 的 `yu2024opdda`（OPD-DA）把 peer 共训搬回 DRL 环境：$K$ 个 peer policy 同环境共训，决策损失对齐期望回报加权和并配中间层特征损失，Decision-Attention 对组员差异化加权，缓解等权聚合导致的 peer 同质化。

**遗留问题。** 该谱系主体在视觉分类域，peer 同质化、虚拟 teacher 容量受限、超参依赖经验是反复出现的批评；DRL 侧 peer 共训目前仅 Atari 离散域、peer 数固定；LLM 侧对称 peer 互教至今仍稀少，多 teacher 工作多走专家混合而非在线互教。

### 3.1.5 LLM on-policy 与 agent 谱系：学生自采样、方向切换与 turn 级介入

**起点问题。** 序列蒸馏谱系留下的 exposure bias 在 LLM 时代被重新表述为分布失配：冻结 teacher 在学生自己生成的上下文上是否仍可监督。Agarwal 等 2024 的 `agarwal2024gkd`（GKD）把 KD 视为带交互专家的模仿学习：学生在自生成序列上接受 teacher 逐 token 概率监督，并在自生成序列与数据分布间做混合采样（式 3.2），对照 forward KL、reverse KL 与 generalized JSD，报告 on-policy 普遍优于 off-policy、JSD 在翻译任务表现较好。Gu 等 2024 的 `gu2024minillm`（MiniLLM）以 reverse KL 做 mode-seeking 压缩，报告更低 exposure bias 与更好校准；Ko 等 2024 的 `ko2024distillm`（DistiLLM）用 skew KL 配自适应 off-policy 混合，取得相对近期 KD 最高约 4.3 倍提速。三者均为冻结 teacher（T0）+ 学生自采样（S2），拓扑上并非 online。

混合采样分布记为
$$\pi_{\mathrm{mix}}=\lambda p_\theta+(1-\lambda)p_{\mathrm{data}}, \tag{3.2}$$
其中 $\lambda$ 为轨迹/样本混合系数，$\lambda=1$ 为纯 on-policy，$\lambda=0$ 为纯 off-policy。

**关键转折。** 2026 年工作开始按监督对象与介入方式分化。Jin 等 2026 的 `jin2026eopd`（EOPD）继承 GKD/MiniLLM 的冻结 teacher 与学生自采样设定，按 teacher 熵在 FKL/RKL 间自适应切换方向，在六个数学推理基准上 Pass@8 相对基线 OPD 有 +1.37/+2.39/+5.05 的报告增益。Li 等 2026 的 `li2026guidedopd`（Guided-OPD）面向多轮 agent：继承 DAgger 式“在学生状态上标注”的血缘与课程学习思路，teacher 按 turn 介入并随课程退出（T6，S3 混合），在 ALFWorld、ScienceWorld、WebShop 上报告平均 Score +21.1%、Success Rate +25.5%（相对 vanilla OPD，摘要级数字）。Wang 等 2026 的 `wang2026smopd`（SMOPD）继承集成/多 teacher 聚合思路，转为多奖励专用专家的两阶段 specialize-and-merge：Stage 1 训练各奖励专用 teacher，Stage 2 在线蒸馏合并入单一 student（T5，S2）。

**遗留问题。** rollout 成本高、容量差距影响迁移；散度方向选择、阈值与 top-k 额外超参仍缺统一准则；agent 分支仅在三环境验证，介入概率课程与退出后稳定性依赖调参；多奖励冲突平衡依赖归一化。诊断性工作 `li2026adv`、`wang2026pathology` 已开始揭示 teacher 增益来源与长度利用等病理，但结论多限于受控翻转与七个基准内。

## 3.2 时间线表

> 谱系代号：①压缩与软标签；②序列蒸馏；③DRL 策略蒸馏；④在线互教；⑤LLM on-policy/agent。相邻谱系 DAgger（`ross2011dagger`，2011）不入 OPD 拓扑，血缘与差别见 3.3。年份与 venue 以 M0 元数据表为准；B 级条目“核心突破”不超出摘要/题录可支撑范围。

| 年份 | 代表工作（key） | 所属谱系 | 核心突破 | 遗留问题 | 由此分出的下一支 |
|---|---|---|---|---|---|
| 2006 | `bucilua2006model` | ① | 大型 ensemble 打标压缩为小网络，输出级软模仿 | 无温度软标签概念；离线两阶段 | → `ba2014do`、`hinton2015distilling` |
| 2015 | `hinton2015distilling` | ① | 温度软化 logits，dark knowledge 与类间相似度成为迁移载体 | 离线冻结 teacher；软标签面向分类分布 | → ②序列蒸馏、③策略蒸馏的软标签母版 |
| 2015 | `rusu2015policy` | ③ | 大 DQN teacher → 小 student；多任务策略合并；单任务最高约 15× 压缩 | teacher 需先训练；压缩比受 student 容量限制 | → `czarnecki2019distilling` 理论修正 |
| 2016 | `kim2016seqkd` | ② | 序列级示范蒸馏；学生约 10× 快、参数约 1/13 | teacher-forced 构造埋下 exposure bias | → `sanh2019distilbert` 预训练蒸馏 |
| 2018 | `anil2018large` | ④ | 并行 $K$ 份 peer 互教、交换陈旧 checkpoint；数据并行失效后仍提速 | 依赖陈旧权重通信；非任务策略蒸馏 | → `zhang2018deep` 对称 KL 互教 |
| 2018 | `zhang2018deep` | ④ | peer 间对称 KL 互教；$K$ 网络带 $1/(K-1)$ 系数 | 无大容量 teacher；peer 同质化风险；视觉域 | → `lan2018one` 虚拟集成 teacher |
| 2018 | `lan2018one` | ④ | 多分支共享 backbone，即时聚合 native ensemble teacher（T4） | 虚拟 teacher 容量受限；视觉域 | → `guo2020kdcl`、`wu2021pcl` |
| 2019 | `czarnecki2019distilling` | ③ | 证明朴素 on-policy+奖励非梯度向量场；提出修正奖励项 (3.1) 与熵正则蒸馏 | 理论多基于 tabular/网格世界；连续控制证据有限 | → 实时蒸馏 `sun2019rtpd`、集成蒸馏 `sun2020ensemble` |
| 2019 | `sun2019rtpd` | ③ | teacher 训练与蒸馏同步（T1）；压缩比可达约 1.7% | 实时 teacher 监督不稳定；损失方向未核实；方差未报告 | → `sun2020ensemble` 集成监督 |
| 2019 | `sanh2019distilbert` | ② | 预训练阶段蒸馏；soft 标签+特征+LM 三损失；减约 40%、快约 60% | 离线预训练蒸馏；上下文来自 teacher/语料 | → `hsieh2023distillstep` rationale 蒸馏 |
| 2020 | `guo2020kdcl` | ④ | 对等 peer 协同 + 集成预测/扰动软目标（T2+T4） | 在线无显式大 teacher；视觉域；增益数字待回原文复核 | → `wu2021pcl` 双 teacher 结构 |
| 2020 | `sun2020ensemble` | ③ | 多 teacher 集成监督紧凑 student（T4）；部分任务接近或超 teacher | 仅 Workshop PDF；reverse KL 等损失方向未核实 | → `sun2022epd` 分布失配缓解 |
| 2021 | `wu2021pcl` | ④ | 特征拼装 ensemble teacher + 时序均值 mean teacher（T2+T3+T4） | 双 teacher 结构复杂；超参依赖经验；视觉域 | 在线互教思路后由 `yu2024opdda` 带回 DRL |
| 2022 | `sun2022epd` | ③ | EPD 集成蒸馏；DPD 缓解 teacher/student 数据分布失配；扩展连续控制 | 无 arXiv；IEEE 全文未取得；D4 待复核 | ③ 谱系在 DRL 内的收尾工作 |
| 2023 | `hsieh2023distillstep` | ② | teacher rationale 作辅助信号（K6）；小模型少数据超 few-shot LLM | rationale 依赖 teacher；离线监督，非 on-policy | 为 ⑤ 的推理链监督提供载体先例 |
| 2024 | `agarwal2024gkd` | ⑤ | 模仿学习视角下学生自采样逐 token 监督；FKL/RKL/JSD 对照；可接 RLHF | teacher 冻结；rollout 成本高；具体数据集/百分数待核 | → `gu2024minillm`、`ko2024distillm` |
| 2024 | `gu2024minillm` | ⑤ | reverse KL mode-seeking 压缩；报告低 exposure bias、校准更好 | RKL 压缩多样性；序列级方差待评估 | → 散度方向选择类 2026 工作 |
| 2024 | `ko2024distillm` | ⑤ | skew KL + 自适应 off-policy 混合；约 4.3× 提速 | 自适应 off-policy 与严格 on-policy 边界需说明 | ⑤ 效率导向蒸馏支线 |
| 2024 | `yu2024opdda` | ④/③ | $K$ 个 peer 同环境共训；Decision-Attention 差异化加权；无预训练 teacher | 仅 Atari 离散域；peer 数固定 3；双损失权重未讨论 | ④ 互教在 DRL 环境的最新代表 |
| 2026 | `jin2026eopd` | ⑤ | 按 teacher 熵自适应切换 FKL/RKL；高熵 token 低 FKL；数学推理 Pass@8 增益 | 阈值 τ、top-k 额外超参；仅数学推理 | ⑤ 散度方向自适应支线 |
| 2026 | `li2026guidedopd` | ⑤ | turn 级课程门控介入（T6）；DAgger 式学生状态标注 + 课程退出 | 介入概率课程需调参；三环境外泛化未证；退出后稳定性待验 | ⑤ agent 多轮蒸馏支线（研究空白区） |
| 2026 | `wang2026smopd` | ⑤ | 多奖励专用 teacher 两阶段 specialize-and-merge（T5） | 流水线长；专用 teacher 成本高；冲突奖励平衡依赖归一化 | ⑤ 多 teacher 专家合并支线 |

## 3.3 谱系之间的相互影响

**视觉 OKD 的虚拟集成 teacher 与 DRL 的 ensemble teacher 同构而不同域。** ONE `lan2018one` 的分支即时聚合、KDCL `guo2020kdcl` 的集成预测加扰动软目标、PCL `wu2021pcl` 的特征拼装 ensemble teacher，与 DRL 侧 `sun2020ensemble`、`sun2022epd` 的多 teacher 集成监督，在构造上是同一回事：teacher 分布由多个成员输出聚合而成，而非单一预训练模型。差别在三处：成员生命周期——视觉侧多为共享 backbone 的同步分支，DRL 侧是各自训练的独立策略；知识载体——视觉侧以 K1 logits 为主，DRL 侧还迁移 K2 价值/回报信号；优化回路——视觉侧配任务分类损失，DRL 侧嵌入 RL 奖励回路。现有 KD 综述按视觉/RL 分栏，这一同构关系直到本综述的 T4/T5 对照才被显式画出。

**Czarnecki 修正项在 LLM 侧长期缺席，直到 2026 公式驱动工作才被重新形式化。** `czarnecki2019distilling` 的核心结论是：朴素 on-policy 更新叠加奖励不构成梯度向量场，必须引入式 (3.1) 的修正奖励项恢复梯度场，并配合熵正则控制估计量方差。2024 年的 LLM on-policy 工作 `agarwal2024gkd`、`gu2024minillm`、`ko2024distillm` 沿用监督模仿学习视角，在自采样序列上直接做分布匹配，讨论散度方向与模式覆盖，但没有处理“蒸馏信号如何按回报/轨迹加权、是否构成合法策略梯度”的问题。2026 年 `zhang2026formula` 以公式驱动方式把反馈—更新拆成直接分布损失与 policy-gradient 式 log-ratio 两条路线，区分 temporal credit（teacher–student log-ratio 回报如何按 rollout 加权）与 vocabulary routing（负反馈压制某 token 后概率质量往哪搬），并给出 GAE-OPD、CR-OPD 等假设；这相当于把 DRL 侧的信用分配与 baseline 校正问题重新接回 LLM 蒸馏。需要强调：截至本次检索，该综述并未引用 `czarnecki2019distilling`，两支的理论对接仍是表述上的同构，而非文献上的直接传承。

**DAgger 与 on-policy 蒸馏有血缘，但不是同一类方法。** `ross2011dagger` 的做法是迭代地在学习者当前策略访问的状态上请求专家标注、聚合数据集后再训练；它与 LLM on-policy 蒸馏共享同一个动机——消除训练-测试分布漂移，让监督落在学生实际会遇到的状态上。差别有两条：其一，DAgger 的专家是固定外部标注者，提供动作/标签，不构成可学习、可演化的 teacher，也没有分布级软标签迁移；其二，DAgger 的采样迭代聚合对应编码 S4，而 on-policy 蒸馏的学生自采样对应 S2，两者在 D2 轴上不同格。Guided-OPD `li2026guidedopd` 明确继承了 DAgger 式“学生状态上标注”的血缘，但把固定专家换成可演化的 LLM teacher，并叠加 turn 级课程介入；它仍是蒸馏方法而非 DAgger 变体。

**压缩谱系是所有软标签谱系的公共母版，但其遗留也被逐支继承。** Hinton 温度与 dark knowledge 为策略蒸馏与序列蒸馏提供了 K1 软标签载体；但温度软化面向分类分布，迁移到自回归 next-token 分布与策略分布后，支撑集截断、温度调度、高熵 token 处理变成各支自己的问题。`jin2026eopd` 的熵感知方向切换、`ko2024distillm` 的 skew KL 与截断支撑集做法，都可视为对这一遗留问题在序列域的回应。

**在线互教向 DRL 与 LLM 的回传并不对称。** codistillation 与 DML 确立的“对等角色同步更新”范式，在 DRL 侧由 `yu2024opdda` 以 peer 共训 + 决策注意力的形式落地；在 LLM 侧，对称 peer 互教至今稀少，2026 年的多 teacher 工作 `wang2026smopd`、`hou2026uniopd` 走的是专家混合（T5）或统一框架路线，teacher 多为冻结或专用专家，而非同时演化的 peer。工程侧 `verl2025opd` 文档区分了 GKD 式直接反传与 PG 式把 $-\text{distill\_loss}$ 当 advantage 做裁剪重要性采样两条更新路径，是目前 DRL 优化回路与 LLM 蒸馏在实现层面最直接的接口；该证据等级为 C（框架文档），只支撑接口存在，不支撑路径优劣结论。

## 3.4 谱系记载中的口径差异

> 以下差异均依据 M0 §5.2 核实结果；凡 M0 未取得原始全文处，本综述采用 M0 核实口径，不指控任何二手来源的错误。

| 条目 | 旧口径/常见转引 | M0 核实结果 | 本综述处置 |
|---|---|---|---|
| ONE 作者归属 | 旧键 `zhu2018one`，部分转引作 Zhu et al. | 第一作者 Xu Lan，合著 Xiatian Zhu、Shaogang Gong；NeurIPS 2018，arXiv:1806.04606 | 定稿键 `lan2018one`；正文署名 Xu Lan et al. |
| KDCL 的 venue | 旧 brief 猜测 AAAI 2020 | 核实为 CVPR 2020；无 arXiv 预印本，CVF PDF 可核 | 定稿键 `guo2020kdcl`；venue 写 CVPR 2020 |
| Buciluǎ 2006 第三作者 | 旧提示误作 “Erhan” | 核实为 Alexandru Niculescu-Mizil；KDD 2006, pp.535–541，DOI:10.1145/1150402.1150464 | 定稿键 `bucilua2006model`；作者列三人全名 |
| Hinton 2015 标识与作者顺序 | 部分引用仅写 “Hinton et al.”，未标 arXiv 号 | arXiv:1503.02531；作者顺序 Hinton, Vinyals, Dean；首报 NIPS 2014 Deep Learning Workshop，2015 年 arXiv 版 | 定稿键 `hinton2015distilling`；引用处标注 arXiv:1503.02531 |
| RTPD 作者与键 | 旧占位键 `rtpd1912`，作者待核 | 核实 Yuxiang Sun、Pooyan Fazli；NeurIPS 2019 ML for Systems Workshop，arXiv:1912.12630 | 定稿键 `sun2019rtpd`；旧键仅作别名保留 |

## 3.5 本章判断

证据最厚的是 **DRL 策略蒸馏的理论基准段**：`czarnecki2019distilling` 为 A 级全文已读，变体方程、梯度向量场证明与网格世界实验可直接引用；`yu2024opdda` 同为 A 级全文已读，peer 共训结构与决策注意力机制可逐节评述。证据最薄的有两处：一是 **DRL 实时/集成蒸馏工程段**，`sun2019rtpd`、`sun2020ensemble`、`sun2022epd` 均为 B/C 级，损失方向、连续控制结论与实验数字存在缺口；二是 **LLM agent 多轮蒸馏段**，`li2026guidedopd`、`wang2026smopd` 等 2026 工作为摘要级，环境覆盖窄、增益数字未经跨基准复核。就两支对话而言：2024 年 GKD 把蒸馏重述为交互模仿学习，是 LLM 侧主动向 DRL 问题意识靠拢的起点，但并未引用 DRL 策略蒸馏文献；截至 2026-11，`song2026opdsurvey` 与 `zhang2026formula` 两篇 LLM 综述均未纳入 Rusu、Czarnecki、Sun & Fazli、Yu 2024 这一支，两支在综述层面仍未正式互引；真正的公式级接口出现在 2026 年公式驱动综述的 temporal credit 分解与 `verl2025opd` 的 PG 式更新路径上，证据强度分别为 A（综述全文）与 C（框架文档），跨域传承链条尚待后续工作补全。

## 新增引用键申请（M2）

> 以下候选在正文中仅以谱系背景提及，未作归属断言；题录与 arXiv/DOI 待 M0 核实后并入 `references.md`，未核实前不得作为已引用文献使用。

| 候选 key（待核） | 概念/线索 | 拟补题录线索 | URL / 标识 |
|---|---|---|---|
| schmitt2018kickstarting | DRL 蒸馏前史：kickstarting（模仿学习预热 RL） | Schmitt 等，2018，DeepMind 相关技术报告/会议论文；作者顺序、venue、arXiv 号待 M0 回检索核实 | 待核（`czarnecki2019distilling` 参考文献段为线索） |
| rusu2016mixmatch | DRL 蒸馏前史：Mix&Match 策略混合 | Rusu 等，2016，多任务/策略混合方向；题名、venue、arXiv 号待 M0 核实 | 待核（同上线索） |
