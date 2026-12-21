# M3b：第 5 章后半基干论文评述（理论 · 实时蒸馏 · LLM on-policy · agent 多轮）

> 本分册承接 5.1–5.8（M3a 撰写），节号自 5.9 起；不重复前半离线 KD 与视觉在线蒸馏谱系。公式编号自 (5.20) 起，避免与前半冲突，M7 统稿时统一重排。证据等级沿用 M0：A 全文已读，B 摘要级，C 框架文档，D 二手线索。

## 5.9 Czarnecki 等 2019：Distilling Policy Distillation（czarnecki2019distilling）

### 问题动机
策略蒸馏在深度强化学习中被广泛使用，但实践中并存多种形式化变体，细微写法差别会实质性改变被优化的目标函数，文献缺乏统一对照。本文系统梳理 policy distillation 变体，比较各自的收敛保证、速度、teacher 强度依赖与价值信号使用方式，以理论命题配合网格世界实证检验 [@czarnecki2019distilling]。

### 结构与角色
本文是理论—经验基准，不绑定单一 teacher–student 拓扑，对照七种变体：teacher distillation、on-policy distillation、on-policy distill+R（叠加环境奖励）、entropy regularised distillation、N-distill（带修正奖励项）、expected entropy regularised distillation（本文新提）、teacher V reward（TD+Vπ）；编码同时覆盖 T0 与 T1。

### 状态与样本来源
变体间首要分野是状态来源：teacher 轨迹监督属 S1，student 自采轨迹监督属 S2。在 $\pi_\theta$ 轨迹上求期望的更新更贴近测试期学生自生成分布，训练—测试偏移更小；代价是目标分布随学生自身演化。

### 知识载体
主要载体为动作分布/软标签（K1）；teacher V reward 一变体借用 teacher 的状态价值函数 $V_\pi$，属价值类载体（K2）。

### 损失与优化目标
朴素 on-policy 1-step 蒸馏的更新方向写为

$$
g(\theta)=\mathbb{E}_{\pi_\theta}\!\left[\sum_{t}\nabla_{\theta}\ell\bigl(\pi(\tau_t)\Vert\pi_\theta(\tau_t)\bigr)\right], \tag{5.20}
$$

其中 $\ell$ 为交叉熵或散度。**理论要点**：梯度被置于与被求导变量相同的分布 $\pi_\theta$ 期望之下。Theorem 1 证明，若不存在常数 $\alpha_\tau$ 使 $\nabla_\theta\ell(\tau\mid\theta)=\alpha_\tau\nabla\pi_\theta(\tau)$ 几乎处处成立（价值函数与策略不满足 compatibility 条件），则 $g(\theta)$ 不是任何函数的梯度向量场，判据等价于梯度场 Jacobian 不对称；即更新不对应任何可优化势函数，叠加环境奖励后动力学可能循环震荡、永不收敛（文中给出两状态反例）。

Theorem 2 给出修正：在奖励回路中加入下一步蒸馏损失作为修正项

$$
\hat r_t=-\ell\bigl(\pi(\tau_{t+1})\Vert\pi_\theta(\tau_{t+1})\bigr), \tag{5.21}
$$

完整梯度场由两项期望构成：第一项即式 (5.20) 的 1-step on-policy 蒸馏，第二项 $\mathbb{E}_{\pi_\theta}[\nabla\log\pi_\theta(\tau)\,\ell(\tau\mid\theta)]$ 恰为以 $-\ell$ 充当奖励的标准 RL 目标；补上修正项后更新恢复为合法梯度向量场，可与奖励更新安全组合。

熵正则化路线上，expected entropy regularised distillation 在蒸馏目标中引入策略熵的期望正则项，在收敛保证与学习速度间折中。相对两个流行替代：显式 entropy bonus 只提高探索倾向，不修复式 (5.20) 非梯度场的结构问题；teacher V reward（TD+Vπ）借用 teacher 价值 bootstrap，更新不再优化真实回报，梯度场性质与固定点意义均不明确，仅在有限 MDP 命题下可证明学生期望价值不低于 teacher。

### 理论或经验结论
评述性判断：本文持久价值在于把“在学生自采轨迹上做分布匹配”从经验直觉提升为可检验的收敛性问题——on-policy 蒸馏收益成立依赖收敛前提，实践中常靠学习率退火、早停掩盖不收敛迹象。收敛证据限于 tabular 策略、有限状态 episodic MDP 与强随机性保证（各动作概率非零、teacher 访问状态均被覆盖），未推广到大规模函数逼近与连续控制；实证为网格世界约 1000 次平均，非标准 Atari 基准，修正项在深度网络、长轨迹下是否收敛本文未给证据。

### 基准与主要结果
理论命题（Theorem 1/2、Proposition 1、Proposition 3）加网格世界对照实验；全文未报告 Atari 量级任务分数，奖励曲线见原文图 2、图 5（A 级证据，全文已读）。

### 优点
把分散的蒸馏变体纳入同一方程—性质对照表；首次形式化 on-policy 蒸馏的非梯度场问题并给出可恢复修正项；区分“分布匹配”“奖励优化”“价值 bootstrap”三类知识信号。

### 缺陷与未解决问题
收敛定理建立在 tabular 与强随机性假设上，深度策略逼近下结论缺失；未讨论序列模型/LLM 语境；修正奖励项在高方差 RL 回路中的调参成本未评估；熵正则强度对保真度与探索性的权衡缺定量刻画。

### 后续影响
本文是 DRL 侧策略蒸馏少有的理论基准，后续实时、集成蒸馏工作均需回应其稳定性批评；其“采样分布随策略演化”问题在 LLM on-policy 蒸馏中以 exposure bias 重现，两条谱系长期互引不足。

分类定位：[T0/T1/S1/S2/K1+K2/L6/A1/A2]

## 5.10 Sun & Fazli 2019：Real-time Policy Distillation（sun2019rtpd）

### 问题动机
既有深度 RL 策略蒸馏需先训练完成 teacher 再压缩学生，链路长、耗时长，效果受学生容量限制。本文提出 real-time policy distillation：teacher 训练与向 student 蒸馏同阶段同步推进，teacher 最新策略实时转移给学生，以缩短训练链路 [@sun2019rtpd]。

### 结构与角色
拓扑为 T1（实时同步 teacher–student）：teacher 仍在训练，学生与 teacher 共享同一优化进程；不存在预训练冻结的静态 teacher。这是 M1 2×2 判定表中 **online × off-policy** 一格的代表方法——时序上在线，但监督附着于 teacher 侧产生的行为分布，相对学生当前策略属 off-policy。

### 状态与样本来源
监督状态来自 teacher 最新策略访问的轨迹与状态（S1），而非学生自采 rollout；学生在 teacher 行为分布上被模仿，未形成自采样回路。

### 知识载体
动作为离散游戏中的动作分布/软标签（K1）。蒸馏所用散度方向（交叉熵或 KL、forward/reverse）摘要未细化，M0 证据缺口中标注为未核实，本卡片不把任一方向写成确定结论。

### 损失与优化目标
按摘要，训练目标为让 student 拟合 teacher 实时策略输出；环境奖励回路与蒸馏信号如何组合，摘要未给出公式化描述，记为待全文复核项。

### 理论或经验结论
评述性判断：该方法把“省时间”作为首要目标，代价是 teacher 目标分布全程非平稳——被模仿对象本身还在更新，监督信号随训练阶段漂移，学生在追赶移动目标。这是 Czarnecki 式稳定性批评在 T1 拓扑下的具体表现：实时 teacher 监督不稳定是该格位的核心已知问题，而非偶发工程现象。摘要未报告训练方差与 teacher 退化对学生的影响。

### 基准与主要结果
基准为 Atari 2600；摘要报告：多数游戏达到 full distillation，压缩比最高可达约 1.7%；蒸馏时间缩短至原来一半甚至更少；极小学生模型可达到专家水平。以上均为摘要报告数字，分游戏分数与基线设置未核实。

### 优点
消除“先训 teacher 再蒸馏”的串行等待，端到端 one-stage；为容量极受限的学生提供同步学习路径；在 Atari 离散域验证了实时迁移可行性。

### 缺陷与未解决问题
目标非平稳带来的监督不稳定缺乏系统分析；监督来自 teacher 轨迹，学生训练—测试偏移未处理；证据为摘要级（B/abs），损失方向、方差与超参待全文复核；仅限 Atari 离散控制。

### 后续影响
作为 T1 实时共训谱系的早期代表，与后续 ensemble teacher、peer 互教工作形成对照：后者试图用聚合或对等结构抑制实时监督波动。

分类定位：[T1/S1/K1/未核实/A1]

## 5.11 Sun & Fazli 2020：Ensemble Policy Distillation（sun2020ensemble）

### 问题动机
单一实时 teacher 的监督受自身训练波动影响，目标不稳。本文把多个 teacher（或多分支策略）输出实时聚合成集成虚拟 teacher，向单一紧凑学生迁移，以聚合平滑个体波动、提升泛化与稳健性 [@sun2020ensemble]。

### 结构与角色
拓扑为 T4（on-the-fly ensemble 虚拟 teacher）：teacher 分布由多个成员策略输出即时聚合而成，学生单向接受集成软目标监督；成员不构成对称 peer 互教。

### 状态与样本来源
监督样本来自集成 teacher 行为分布访问的状态（S1）；摘要未描述学生自采样或迭代聚合机制。

### 知识载体
成员动作分布经聚合形成软标签（K1）。是否同时迁移价值/回报信号，摘要未说明。

### 损失与优化目标
**证据标注：仅据会议 PDF 摘要，全文未读。** M0 记录有“reverse KL + ensemble”转述线索，但 D4 留空待核；本卡片不把 reverse KL 写成确定结论，散度方向与聚合权重均标记未核实。

### 理论或经验结论
评述性判断：集成聚合抑制单 teacher 波动的机制与视觉 OKD 侧 on-the-fly ensemble 同构（多分支 logits 实时平均），区别仅在成员是独立训练的 RL 策略而非共享 backbone。潜在问题是集成分布与学生策略间仍有失配，多成员在线带来额外推理成本；聚合是否以牺牲任务峰值换取稳健性，摘要层面无法评估。

### 基准与主要结果
OpenAI Atari 环境、DQN 框架；摘要称学生接近 full distillation，部分任务超过 teacher，并报告泛化/稳健性提升；具体分数、压缩比与成员数量未核实。

### 优点
用集成平滑实时监督波动；结构直观，可插接不同 RL 算法框架；目标为单一紧凑学生。

### 缺陷与未解决问题
证据等级 B/abs，损失方向、聚合方式、实验数字均存缺口；多 teacher 在线成本未讨论；学生与集成分布间失配未处理；无连续控制证据。

### 后续影响
与 5.10 同属 DRL 实时/集成蒸馏谱系，为 T4 拓扑在 RL 域的代表；2022 年后续工作尝试缓解其数据分布失配（见下条简评）。

分类定位：[T4/S1/K1/未核实/A1]

**简评：Sun & Zhang 2022，EPD/DPD 后续（sun2022epd）**

该文为 2020 集成蒸馏的后续工作 [@sun2022epd]，题名为 *Ensemble Policy Distillation with Reduced Data Distribution Mismatch*，发表于 IJCNN 2022，无 arXiv 预印本，IEEE Xplore 条目与作者主页 CV 交叉核对，证据等级 C/B、仅摘要级。方法分两支：EPD 沿用 ensemble teacher 向紧凑学生蒸馏；DPD 针对 teacher 与学生行为分布失配做了缓解设计。设定为 DQN，覆盖 Atari 与连续控制两类环境。摘要称 EPD 学生在多个 Atari 任务上超过 teacher，DPD 同时改善 teacher 自身学习与学生蒸馏过程；分任务分数、损失形式（MSE/散度方向）与连续控制证据均未取得全文复核，本综述不引用其具体数值。从谱系位置看，该文回应了 5.10/5.11 留下的分布失配与稳定性问题，但因全文不可得，其缓解机制的边界与可迁移性只能记为研究线索。

## 5.12 Agarwal 等 2024：Generalized Knowledge Distillation（agarwal2024gkd）

### 问题动机
自回归序列模型的传统 KD 在固定输出序列上训练学生，而推理时学生在自身生成的上下文上决策，训练与推理分布不一致，即 exposure bias。GKD 让学生在自生成序列上接受 teacher 反馈，把 KD 推广为“带交互专家的模仿学习”，并开放替代损失与 RL 微调回路 [@agarwal2024gkd]。

### 结构与角色
拓扑为 T0：强 white-box teacher 冻结，参数不随学生更新；学生为较小自回归模型。形式化上，KD 被重述为模仿学习问题：专家不在固定数据集上被查询，而在学生实际走到的状态上被即时查询并给出分布反馈；这与 DAgger 的“学习者状态上征求专家标注”同源，但 teacher 给概率分布级软监督而非硬动作标签 [@ross2011dagger]。

### 状态与样本来源
学生在自生成 rollout 上接受监督（S2），并与数据分布混合插值：

$$
\pi_{\mathrm{mix}}=\lambda p_\theta+(1-\lambda)p_{\mathrm{data}}, \tag{5.22}
$$

$\lambda$ 为轨迹/样本混合系数；$\lambda=1$ 为纯 on-policy，$\lambda=0$ 为固定数据。混合采样在 M1 编码中记 S3。

### 知识载体
next-token 概率分布与 soft label（K1），逐 token 监督。

### 损失与优化目标
GKD 不固定单一散度，提供 forward KL、reverse KL 与 generalized JSD 三种可选目标。generalized JSD 在混合分布 $m=\beta p_\theta+(1-\beta)q_\phi$ 上两侧加权：

$$
D_{\mathrm{JSD},\beta}(p_\theta\Vert q_\phi)=\beta D_{\mathrm{KL}}(p_\theta\Vert m)+(1-\beta)D_{\mathrm{KL}}(q_\phi\Vert m), \tag{5.23}
$$

三者选择逻辑：FKL 在学生支撑上取期望，覆盖压力更强、偏 mode-covering；RKL 在 teacher 支撑上取期望，偏 mode-seeking；JSD 双侧对称、界更紧，在学生表达能力不足以复刻 teacher 全部分布时更稳健。蒸馏可与 RL 微调（RLHF 式回路）无缝结合，对应 L8：蒸馏损失作为稠密信号，与任务/奖励损失联合优化。

### 理论或经验结论
评述性判断：GKD 的关键贡献是把“监督状态来自学生自身策略”确立为 LLM 蒸馏的一等设定，显著缓解训练—推理分布失配；替代损失的开放设计使散度方向可按任务与容量差调节。摘要层面可确认 on-policy 设定普遍优于 off-policy、JSD 在翻译任务上表现最优；具体数据集划分、各散度设置下的百分数与对照数字摘要未给出，按 M0 §6.4 禁止填充。

### 基准与主要结果
摘要覆盖三类任务：摘要生成、翻译、算术推理，以及任务无关的指令微调蒸馏；模型规模与具体分数摘要未给出。

### 优点
直接闭环训练—推理分布偏移；损失函数可插拔，兼顾覆盖与精确模仿；天然接入 RL 微调回路；作为 LLM on-policy 蒸馏基线被后续工作广泛对照。

### 缺陷与未解决问题
teacher 虽冻结，但学生自采 rollout 采样成本高；容量差距过大时迁移边界受学生表达力限制；证据为摘要级，散度选择的任务条件结论待全文复核；混合系数 $\lambda$ 调度规则摘要未展开。

### 后续影响
GKD 是 LLM OPD 谱系的锚点论文：MiniLLM 取 RKL、DistiLLM 取 skew KL 与自适应混合、EOPD 按熵自适应切换方向，均以其设定为对照；框架侧 OPD 实现沿用其“学生 rollout + teacher logprob”的直接反传路径。

分类定位：[T0/S2+S3/K1/L1/L2/L3/A4]

## 5.13 Gu 等 2024：MiniLLM（gu2024minillm）

### 问题动机
已有 LLM 蒸馏要么面向白盒分类模型，要么模仿黑盒 API 输出；如何把白盒 LLM 的知识有效蒸馏进小模型仍欠探索。MiniLLM 的动机是为生成式语言模型设计适配的 on-policy 蒸馏目标：先替换散度方向，再推导对应的 on-policy 优化方法 [@gu2024minillm]。

### 结构与角色
拓扑 T0：white-box LLM teacher 冻结，蒸馏至 smaller language model；方法可跨 120M–13B 参数族扩展（据摘要）。

### 状态与样本来源
学生在自身生成序列上接受监督（S2）；摘要所述 on-policy 优化即在学生 rollout 上估计目标散度。

### 知识载体
next-token 分布（K1）。

### 损失与优化目标
标准 KD 多用 forward KL；MiniLLM 改用 reverse KL：

$$
D_{\mathrm{KL}}(q_\phi\Vert p_\theta)=\sum_v q_\phi(v\mid c_t)\log\frac{q_\phi(v\mid c_t)}{p_\theta(v\mid c_t)}. \tag{5.24}
$$

摘要给出的理由是：生成模型语境下 RKL 可防止学生高估 teacher 分布的低概率区域；随后在该 RKL 目标上推导 on-policy 优化估计量。

### 理论或经验结论
评述性判断：RKL 的 mode-seeking 性质是双刃剑。正向一面，它把优化集中在 teacher 高概率峰上，避免学生在 teacher 不看好的 token 上分配过多质量；代价一面，**mode-seeking 倾向压缩生成多样性**——teacher 支撑之外的合理备选不被鼓励，学生分布趋同于少数高峰。此外，在序列级对自采 rollout 估计 RKL 存在**方差问题**：长序列上逐 token 散度按轨迹聚合，单条 rollout 的随机性会被放大；摘要报告了质量、暴露偏差、校准与长文本表现的定性改善，但未给序列级方差的系统评估，该问题列为未解决项。

### 基准与主要结果
指令跟随设定；摘要称学生生成更精确、整体质量更高、exposure bias 更低、校准更好、长文本生成更优；具体基准名、分数与对照模型摘要未给出。

### 优点
散度方向选择与生成模型特性匹配；on-policy 估计缓解教师强制偏差；规模可扩展性有摘要证据。

### 缺陷与未解决问题
多样性压缩风险缺乏量化；序列级估计方差与高方差轨迹处理未展开；证据为摘要级，RKL 相对 JSD/FKL 的任务边界结论待全文复核；长文本与指令跟随之外的领域（代码、数学推理）迁移表现摘要未覆盖。

### 后续影响
MiniLLM 是 RKL 路线的代表，与 GKD 的 FKL/JSD 路线构成对照；其高熵 token 上 RKL 信号不稳的问题，直接引出后续熵感知自适应切换方向的工作（见 5.14 简评）。

分类定位：[T0/S2/K1/L2/A4]

## 5.14 Ko 等 2024：DistiLLM（ko2024distillm）

### 问题动机
自回归 LLM 蒸馏缺乏标准化目标函数；同时，为缓解训练—推理失配而使用学生自生成输出，显著推高计算成本。DistiLLM 同时回应两点：提出新的散度损失，并设计自适应 off-policy 策略提升学生生成输出的利用效率 [@ko2024distillm]。

### 结构与角色
拓扑 T0：teacher → student；两组件为 skew KL 散度损失（附理论性质分析）与 adaptive off-policy 采样利用机制。

### 状态与样本来源
基础设定仍使用学生自生成序列（S2），但自适应 off-policy 引入对输出的选择/混合机制，部分样本不严格来自当前学生策略；按 M1 编码归 S2/S3 边界。

### 知识载体
next-token 分布（K1）。

### 损失与优化目标
损失为 skew KL，属 JSD/广义散度族（L3）；skew KL 通过两侧不对称加权在 FKL 的覆盖倾向与 RKL 的拟合倾向之间取折中，原文给出的理论性质摘要未展开细节。

### 理论或经验结论
**on-policy 边界辨析**：方法名义上延续学生生成输出的 OPD 设定，但 adaptive off-policy 明确纳入 off-policy 样本以复用已有输出、降低重采样成本；按严格定义（监督状态分布等于 $\pi_\theta$）它已不是纯 on-policy，按宽松定义属混合采样谱。本综述编码为 S2/S3 边界。效率与分布纯度存在取舍：off-policy 复用减轻采样成本，却重新引入训练—推理偏移，偏移程度取决于混合比例；摘要未报告其对任务质量的影响幅度。

### 基准与主要结果
指令跟随任务；摘要报告相对近期 KD 方法最高 4.3× 提速；任务分数、规模对照与效率基准设定未核实。

### 优点
目标散度与采样利用两侧同时优化；skew KL 提供折中方向；工程效率收益明确（据摘要）。

### 缺陷与未解决问题
自适应 off-policy 的 on-policy 归属需显式声明；效率对比的基线与算力设置待复核；证据为摘要级，skew KL 理论性质的实证支撑不足。

### 后续影响
与 GKD、MiniLLM 并列 LLM 蒸馏早期三方对照；其“效率—纯度”权衡在后续框架实现中以采样缓存/异步 buffer 形式延续。

分类定位：[T0/S2/S3/K1/L3/A4]

**简评：Jin 等 2026，Entropy-Aware On-Policy Distillation（jin2026eopd）**

EOPD 针对 RKL 路线的已知缺陷展开（ICML 2026，arXiv:2603.07079，B/abs）。摘要指出：标准 on-policy 蒸馏多用 reverse KL，鼓励学生匹配 teacher 高置信预测；但其 mode-seeking 性质会压缩生成多样性，且当 teacher 分布熵高时学习信号不稳。方法核心是按 teacher 熵自适应切换：高熵 token 上在 RKL 目标中增补 forward KL，既在低熵处保留精确模仿，又在高熵处覆盖全部合理输出，在 mode-seeking 精度与 mode-covering 稳健性之间平衡，同时不牺牲 on-policy 训练效率。实验为六个数学推理基准，配对 Qwen3-0.6B/1.7B/4B-Base；摘要报告 Pass@8 相对基线 OPD 分别提升 +1.37 / +2.39 / +5.05，并维持 token 级熵、降低高熵 token 上的 FKL。局限：熵阈值 τ、top-k 选择构成额外超参；证据限于数学推理域；分基准数字与稳定性曲线未核实。该工作可视为对 MiniLLM RKL 路线缺陷的直接修补。

## 5.15 Li 等 2026：Guided-OPD 多轮 agent 蒸馏（li2026guidedopd）

### 问题动机
多轮 agent 需要规划、调用工具并与环境多轮交互，能力通常依赖大模型，推理成本高昂；OPD 向小学生迁移能力在该设定下有典型失效模式：学生小误差逐轮累积，把轨迹推出 teacher 熟悉的状态分布，恰在学生最需要指导的轮次，teacher 监督反而最不可靠 [@li2026guidedopd]。

### 结构与角色
拓扑 T6：按 turn / 课程门控的介入式 teacher。设定为 Qwen3 学生蒸馏自 Qwen3-30B-A3B teacher；单个 rollout 内混合 teacher 生成轮次与 student 生成轮次，teacher 介入概率沿课程衰减至零。

### 状态与样本来源
同一 rollout 内 teacher 轮与学生轮混合（S3）；早期轨迹被强引导保持在 teacher 分布附近，后期逐步退出、恢复纯学生自采的推理态。

### 知识载体
逐 token 概率监督（K1）；agent 任务目标（任务成功、工具调用约束等）以联合回路形式进入优化，归 L8。

### 损失与优化目标
摘要层面为 OPD 稠密 token 监督与任务目标联合；介入概率按课程调度：早期高介入保证轨迹不偏离，后期衰减以恢复推理时的纯 on-policy 条件。具体损失加权与衰减曲线公式摘要未给出。

### 理论或经验结论
评述性判断：课程介入缓解跨轮误差累积的机制分两层。其一，轮次级混合使 teacher 在学生可能跑偏的早期轮次直接接管动作，避免错误进入后续上下文；其二，介入概率递减使学生在训练后段逐步独立，防止推理时对 teacher 轮次产生依赖。该思路与 DAgger 式迭代聚合相邻，但 teacher 给分布级软监督、退出条件由课程控制。**增益标注**：摘要报告在 ALFWorld、ScienceWorld、WebShop 三环境上，Score 平均相对 +21.1%、Success Rate +25.5%，相对 vanilla OPD；学生越小增益越大。这些是摘要报告的相对增益均值，分任务数字、学生规模与统计显著性未核实，不得跨基准排名。

### 基准与主要结果
ALFWorld、ScienceWorld、WebShop；teacher 为 Qwen3-30B-A3B；上述相对增益来自摘要，细节待全文复核。

### 优点
直接针对多轮误差累积与分布漂移这一 agent 特有失效模式；门控介入可解释、课程退出衔接推理设定；为 T6 拓扑在 A5 域提供早期代表。

### 缺陷与未解决问题
介入概率课程调度需额外调参；退出后稳定性依赖衰减曲线；三环境之外泛化未证；证据为摘要级，跨轮信用分配机制未展开。

### 后续影响
把 OPD 从单轮序列蒸馏推进到多轮 agent 蒸馏；按 M0 缺口记录，agent 多轮蒸馏代表方法不足，turn 级门控、teacher handoff 与恢复仍是研究空白区。

分类定位：[T6/S3/K1/L8/A5]

## 5.16 Wang 等 2026：SMOPD 多奖励专家合并（wang2026smopd）

### 问题动机
多奖励 RL 中，不同奖励粒度互相遮蔽。GDPO 已在聚合前对各奖励维度分别归一化，但摘要实验显示其仍难平衡粒度信号：稠密奖励给 0.1–1.0 细粒度打分，稀疏奖励只给 0/1 二元反馈；稀疏奖励信号不足，对应能力难以被强化。问题在于：如何在不牺牲稠密奖励已学能力的前提下增强稀疏奖励信号 [@wang2026smopd]。

### 结构与角色
拓扑 T5：多 teacher 专家混合。SMOPD 为 Specialize-and-Merge 两阶段方法。Stage1-Specialize：以奖励优先配置分别训练多个 reward-specialized teacher；Stage2-Merge：通过 online policy distillation 把各 teacher 专长合并进单一 student 策略，同时保持任务级优化平衡。

### 状态与样本来源
Stage2 合并阶段在学生 rollout 上进行（S2）；多 teacher 输出在 token 级加权混合为学生监督目标。

### 知识载体
next-token 分布（K1），多 teacher 加权聚合。

### 损失与优化目标
蒸馏与多奖励 RL 目标联合优化（L8）；合并阶段在任务级平衡前提下迁移各专长。归一化与聚合公式摘要未展开。

### 理论或经验结论
评述性判断：两阶段设计的动机是奖励冲突——把“一个策略同时拟合多个粒度冲突的奖励”拆成“先各专其长、再合并”，避免稀疏奖励被稠密奖励在同一标量化回路中淹没。代价明确：一是两阶段流水线长，专用 teacher 逐个训练成本高；二是合并阶段仍需处理专家间冲突（如 helpful 与 harmless），平衡依赖归一化与聚合权重，归一化不当时专长可能被稀释。

### 基准与主要结果
两类多奖励设定：互补奖励与冲突奖励；backbone 规模 1.5B / 3B / 7B；摘要报告 SMOPD 在三个规模上均优于 GDPO；具体分数、对照设置与聚合权重未核实。

### 优点
把奖励冲突显式拆解为专业化与合并两步；多 teacher 专长可分别强化再迁移；覆盖互补与冲突奖励结构。

### 缺陷与未解决问题
teacher 训练成本与两阶段周期是部署负担；冲突奖励平衡依赖归一化设计；证据为摘要级，合并是否丢失专长、专家覆盖度待全文评估。

### 后续影响
为 T5 多 teacher 专家混合在 LLM/agent 域提供代表，与 DRL/视觉侧集成 teacher 形成跨域对照；多奖励合并与 L8 联合优化的组合是后续 OPD+RL 工作的常见骨架。

分类定位：[T5/S2/K1/L8/A5/A4]

**简评：verl 框架 OPD 实现（verl2025opd）**

本条为工程框架文档证据（等级 C，doc），只支撑“框架提供何种接口”，不支撑“哪条路径更优”。verl 文档把 OPD 描述为 on-policy RL 的状态对齐与 KD 稠密监督的组合：学生从自身策略采样 rollout，teacher 在学生生成状态上提供 next-token log-prob，学生在这些状态上匹配 teacher 分布。文档明确区分两条更新路径：其一为 GKD 式直接反传，对 distillation loss 直连梯度；其二为 PG OPD，把 reverse KL 的无偏估计取负作为奖励/优势，再走 PPO 式裁剪重要性采样更新；k1 单样本估计量需停梯度，否则 teacher logprob 被求导后信号消失。相关配置接口包括 `use_task_rewards`（是否叠加 PPO/GRPO 任务奖励损失，最终损失为 policy_loss + distillation_loss_coef × distill_loss）、`use_policy_gradient`（false 对应 GKD 路径、true 对应 PG 路径）、`loss_max_clamp`、`clip_ratio` 等；teacher logprob 由独立资源池提供，并支持多 teacher 与异步 on-policy KD trainer。框架另载 top-k 前向 KL 模式，但 PG 路径只移动采样 token 的对数概率，top-k 分布信号基本不被使用（文档警告）。除接口与约束外，文档不提供基准对比结论。

## 5.17 本章判断（5.1–5.16）

本章按谱系评述了从 DRL 策略蒸馏到 LLM/agent on-policy 蒸馏的基干工作。综合前半（5.1–5.8，M3a）与本分册（5.9–5.16），两条支脉在目标函数、监督密度与稳定性风险上的分野如下，证据强度随条目标注。

**目标函数：分布匹配与奖励优化的主次不同。** DRL 支（5.9–5.11 及前半离线蒸馏基线）以策略/动作分布匹配为迁移手段，常与环境奖励、价值 bootstrap 组合；其理论关注点是更新是否构成梯度向量场、与奖励回路组合后是否收敛 [@czarnecki2019distilling]。LLM 支（5.12–5.16）以 token 级散度为核心目标（FKL/RKL/JSD/skew KL 或熵自适应切换），蒸馏可与 RL 微调、多奖励目标联合，但奖励回路是叠加项而非主体 [@agarwal2024gkd; @gu2024minillm; @ko2024distillm]。证据强度：DRL 侧理论命题有 A 级全文支撑，但限于 tabular/网格世界；LLM 侧方法结论多为 B 级摘要级，散度方向选择的任务条件缺乏统一可比实验。

**监督密度：稠密 token 信号 vs 稀疏动作/价值信号。** DRL 支在状态—动作对（必要时加价值估计）上给监督；LLM 支在自生成序列的逐 token 位置给稠密概率监督，agent 工作进一步把监督拆到轮次级 [@li2026guidedopd]。密度提高了迁移信息量，也带来高方差轨迹估计与长序列聚合问题。

**稳定性：非平稳 teacher vs 分布偏移与模式退化。** DRL 实时/集成拓扑的稳定性风险来自 teacher 目标随训练演化、监督非平稳 [@sun2019rtpd; @sun2020ensemble]；LLM 支的稳定性风险来自训练—推理分布偏移（exposure bias）、RKL 模式坍缩与多样性压缩、高熵 token 信号不稳，以及自采 rollout 的估计方差 [@gu2024minillm; @jin2026eopd]。多轮 agent 上两类风险叠加：误差跨轮累积使监督在最需要处失效 [@li2026guidedopd]。

**争议与证据缺口。** 其一，on-policy 严格定义：纯学生采样与混合插值的边界各文献口径不一，GKD、DistiLLM 均含混合成分。其二，散度方向无定论：FKL/RKL/JSD 优劣依赖任务类型、学生容量差与熵分布，现有结论多来自各自基准，不可跨基准排名。其三，agent 多轮与多奖励合并仍处早期，代表方法不足，跨轮信用分配、退出后稳定性、合并中的能力稀释均缺系统证据。其四，工程两条更新路径（直接反传 vs PG 裁剪 IS）目前只有框架文档级证据（C 级），孰优孰劣尚无公开基准结论 [@verl2025opd]。本章摘要级数字在 M5 复核前均按条件性判断使用。
