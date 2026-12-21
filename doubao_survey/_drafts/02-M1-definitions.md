# 2 背景与形式化定义

## 2.0 章首导读

本章先于分类回答两个前置问题：蒸馏的对象究竟是哪一类策略、“online”与“on-policy”各自约束的是哪一条因果链。已有文献中同一术语常被跨领域复用，DRL 语境的 online 指 teacher–student 同步性，LLM 语境的 on-policy 指监督状态来自学生当前策略，二者被混写为本领域最普遍的术语错误（见 2.3）。因此本章先固定 MDP 策略与自回归序列策略两套记号（2.1），再形式化蒸馏目标（2.2），随后给出可操作的术语判定规则（2.3–2.5），最后落地统一记号（2.6）与第 4 章将要使用的五维编码（2.7）。定义必须先于分类：若术语边界不清，后续按方法罗列的谱系表会把拓扑属性与采样属性错配到同一标签下。

## 2.1 两类策略对象

OPD 家族横跨两条决策脉络：序贯决策中的马尔可夫策略，与自回归序列模型中的 next-token 策略。两者记号并列，后续章节按所属脉络引用，不互换符号。

### 2.1.1 序贯决策：MDP 上的策略

一个离散时间马尔可夫决策过程记为五元组

$$
\mathcal{M}=(\mathcal{S},\mathcal{A},P,r,\gamma), \tag{2.1}
$$

其中 $\mathcal{S}$ 为状态空间，$\mathcal{A}$ 为动作空间，$P(s'\mid s,a)$ 为转移概率，$r(s,a)$ 为即时奖励，$\gamma\in[0,1)$ 为折扣因子。student 与 teacher 策略分别记为 $\pi_\theta(a\mid s)$ 与 $\pi_\phi(a\mid s)$，$\theta$ 永远表示 student 参数，$\phi$ 永远表示 teacher 参数。策略在时刻 $t$ 给出动作分布：

$$
\pi_\theta(a_t\mid s_t)\in\Delta(\mathcal{A}). \tag{2.2}
$$

一条轨迹记为

$$
\tau=\{(s_t,a_t,r_t)\}_{t=0}^{H}, \tag{2.3}
$$

回报定义为折扣奖励累积：

$$
G_t=\sum_{k=0}^{H-t}\gamma^{k}r_{t+k}. \tag{2.4}
$$

在此基础上定义状态-动作价值与优势函数，上标标注其所评估的策略：

$$
Q^\pi(s,a)=\mathbb{E}_{\tau\sim\pi}\!\left[G_t\mid s_t=s,\,a_t=a\right], \tag{2.5}
$$

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s). \tag{2.6}
$$

此脉络下迁移对象可为动作分布（K1）、$Q$ 值或优势（K2）、整条轨迹（K5）；policy distillation 早期形式化即在此框架下展开 [@rusu2015policy; @czarnecki2019distilling]。

### 2.1.2 自回归序列策略

序列模型在时刻 $t$ 的上下文记为

$$
c_t=(x_1,\dots,x_t), \tag{2.7}
$$

注意 $c_t$ 不得写作 $s_t$：上下文是已生成 token 的历史，不含环境转移语义。student 与 teacher 的 next-token 分布分别为

$$
p_\theta(v\mid c_t),\qquad q_\phi(v\mid c_t), \tag{2.8}
$$

其中 $v\in\mathcal{V}$ 取词表中的候选 token，$p$ 恒为 student，$q$ 恒为 teacher。序列的联合概率由链式分解给出：

$$
p_\theta(x_{1:L}\mid c_0)=\prod_{t=1}^{L}p_\theta(x_t\mid c_{t-1}). \tag{2.9}
$$

与 MDP 的对应关系为：上下文 $c_t$ 类比状态，next-token 类比动作，序列类比轨迹，$q_\phi$ 类比示范策略。不可直接对应的部分：纯监督蒸馏设定下序列模型无显式奖励函数与环境转移概率，动作空间是词表而非可交互动作集合；因此 $Q^\pi$、$A^\pi$ 不能直接套用到 next-token 分布上，除非引入可验证奖励或 RL 微调回路（见 2.5 RLVR 一条）。

## 2.2 蒸馏的基本目标

### 2.2.1 soft label 与温度

蒸馏的基本做法是让 student 拟合 teacher 在 softmax 上的类间相对相似度，而非只拟合硬标签。设 teacher logits 为 $z_\phi$，温度 $T$ 下的软化分布为

$$
q_i^{T}=\frac{\exp(z_{\phi,i}/T)}{\sum_{j}\exp(z_{\phi,j}/T)}. \tag{2.10}
$$

$T>1$ 时分布变平滑，类间相似度（dark knowledge）得以暴露；$T\to 0$ 时退化为硬标签。温度 $T$ 在全文仅用于蒸馏软化，不得表示时间步或轮数 [@hinton2015distilling]。

### 2.2.2 三种散度

student 与 teacher 分布之间的匹配按方向分为三类。forward KL（FKL，student 在前）：

$$
D_{\mathrm{KL}}(p_\theta\Vert q_\phi)=\sum_v p_\theta(v\mid c_t)\log\frac{p_\theta(v\mid c_t)}{q_\phi(v\mid c_t)}. \tag{2.11}
$$

reverse KL（RKL，teacher 在前）：

$$
D_{\mathrm{KL}}(q_\phi\Vert p_\theta)=\sum_v q_\phi(v\mid c_t)\log\frac{q_\phi(v\mid c_t)}{p_\theta(v\mid c_t)}. \tag{2.12}
$$

generalized JSD，混合分布 $m=\beta p_\theta+(1-\beta)q_\phi$：

$$
D_{\mathrm{JSD},\beta}(p_\theta\Vert q_\phi)
=\beta D_{\mathrm{KL}}(p_\theta\Vert m)+(1-\beta)D_{\mathrm{KL}}(q_\phi\Vert m). \tag{2.13}
$$

梯度行为的公式级差异：FKL 的期望在 student 支撑上取，teacher 概率为正而 student 未覆盖的区域会产生覆盖压力，倾向 mean-seeking（mode-covering）；RKL 的期望在 teacher 支撑上取，student 只需在 teacher 高概率峰上逼近，倾向 mode-seeking。散度方向对模式覆盖、收敛性与非平稳 teacher 稳定性的深度讨论留给第 7 章（M5），本章只固定方向记号：禁止只写“KL”而不标前后项 [@agarwal2024gkd; @czarnecki2019distilling]。

### 2.2.3 其他匹配信号与损失组合

除散度外，常用匹配信号还有交叉熵与均方误差。交叉熵作用于归一化概率分布：

$$
H(q_\phi,p_\theta)=-\sum_v q_\phi(v\mid c_t)\log p_\theta(v\mid c_t). \tag{2.14}
$$

MSE 作用于未归一化的 logits 或特征向量：

$$
\ell_{\mathrm{MSE}}=\|z_\theta-z_\phi\|^{2}. \tag{2.15}
$$

交叉熵要求两侧同为概率分布，MSE 不要求 softmax 归一化，可直接对齐隐层特征或 logits 幅值。蒸馏损失与任务损失按权重组合：

$$
L=L_{\mathrm{task}}+\gamma L_{\mathrm{KD}}, \tag{2.16}
$$

其中 $L_{\mathrm{task}}$ 为任务损失（监督标签或 RL 回报），$L_{\mathrm{KD}}$ 为蒸馏损失，$\gamma$ 为蒸馏权重；需要特征对齐时另加 $L_{\mathrm{feat}}$。$\gamma$ 与温度 $T$ 常联合调度，但二者在记号上独立。

## 2.3 online 与 on-policy 的分离

### 2.3.1 各自的定义域

**online 是时序拓扑属性**：判定 teacher 与 student（或多个 peer）是否在同一训练阶段同步更新，teacher 参数是否随 student 共同演化。它回答“teacher 是预先训练完成的静态模型，还是训练过程中的动态角色”。

**on-policy 是采样分布属性**：判定监督所附着的状态或上下文是否来自 student 当前策略 $\pi_\theta$。它回答“被监督的样本分布等于谁的策略”。

两条判定轴彼此独立：一个方法可以 online 而不 on-policy，也可以 on-policy 而不 online。**online ≠ on-policy；二者不正交地混用是本领域最普遍的术语错误**。混合采样情形记为

$$
\pi_{\mathrm{mix}}=\lambda p_\theta+(1-\lambda)p_{\mathrm{data}}, \tag{2.17}
$$

$\lambda$ 为轨迹/样本混合系数，不得复用为学习率；$\lambda=1$ 为纯 on-policy，$\lambda=0$ 为纯 off-policy，中间值的归类见本章判断。

### 2.3.2 2×2 判定表

| 象限 | 定义 | 代表方法 | 为什么落在该格 |
|---|---|---|---|
| online × on-policy | teacher/peer 与 student 同步共训，监督附着于 student 自身 rollout 状态 | Yu et al. 2024，OPD-DA [@yu2024opdda] | 多个 peer policy 同环境共训、同步更新（online）；决策损失对齐各 peer 自采轨迹的期望回报加权和（on-policy 来源），定位码 [T2/S2/K1/L8/A1] |
| online × off-policy | teacher 与 student 同步演化，但监督附着于 teacher 侧产生的轨迹或状态 | Real-time Policy Distillation [@rtpd1912]；Ensemble Policy Distillation [@sun2020ensemble] | teacher 训练与蒸馏同步推进（online）；监督信号来自实时 teacher 的行为分布与轨迹，相对 student 当前策略属 off-policy；实时 teacher 监督不稳定是该格的已知问题 |
| offline × on-policy | 预训练完成的 teacher 冻结，student 在自生成序列上接受逐 token 监督 | GKD，Agarwal et al. 2024 [@agarwal2024gkd] | teacher 参数不随 student 更新（offline）；上下文由 student 采样生成，teacher 只在这些自生成状态上给概率监督（on-policy），定位码 [T0/S2/K1/L3/A4] |
| offline × off-policy | 冻结 teacher，监督来自固定数据集或 teacher 轨迹，与 student 当前策略无关 | Hinton et al. 2015 [@hinton2015distilling] | teacher 预先训练完成且参数静止（offline）；样本来自固定数据或 teacher 行为，不依赖 $\pi_\theta$（off-policy），是经典离线 KD 的标准格位；policy distillation 早期工作亦采用压缩取向 [@rusu2015policy] |

### 2.3.3 三个反例式辨析

1. **冻结 teacher + 学生自采样：非 online，但 on-policy。** teacher 参数全程静止，不满足同步性；被监督上下文全部由 student 当前策略生成。代表即 GKD [@agarwal2024gkd]。称其为“online 蒸馏”即混淆了拓扑轴与采样轴。
2. **实时 teacher + 全用 teacher 轨迹：online，但 off-policy。** teacher 与 student 同阶段共同更新，满足同步性；监督状态取自 teacher 轨迹，student 只在 teacher 访问过的状态上被模仿。代表为实时策略蒸馏一类工作 [@rtpd1912; @sun2020ensemble]。不能因“训练实时进行”就改称 on-policy。
3. **自蒸馏：两者都模糊的退化情形。** teacher 是 student 自身副本或历史版本，同步性与采样来源都落在连续谱上，不构成两个独立角色；编码归入 T7（见 2.7），不宜硬塞进任一极格。

## 2.4 十个核心术语的严格定义

下表每条给出定义句、成立条件、反例/边界与代表文献；表后对易混条目补充辨析。

| 术语 | 定义 | 成立条件 | 反例/边界 | 代表文献键 |
|---|---|---|---|---|
| policy distillation | 将一个 teacher 策略的动作分布、价值估计或行为序列迁移到 student 策略的压缩过程 | 存在定义在同一环境/动作空间上的 teacher 目标策略；迁移对象可分布、价值或轨迹 | 不要求 teacher 在线；纯数据集压缩不属于此项 | [@rusu2015policy; @czarnecki2019distilling] |
| online distillation（OKD） | teacher 与 student（或 peer 群体）在同一阶段联合训练，不依赖预训练完成的静态 teacher | 各角色参数随同一优化过程同步演化；one-stage | EMA 滞后 teacher 是否计入 online 存在争议，归 T3 单列；冻结 teacher 不属于此项 | [@anil2018large; @gou2020kd] |
| online policy distillation | DRL 脉络下的 online 蒸馏：teacher/peer 与 student 在同一环境共训，无冻结 teacher | 时序拓扑为 T1/T2；监督可附着于 student 或 teacher 轨迹 | 不等同 on-policy；LLM 脉络下的“on-policy 蒸馏”不应使用此名 | [@czarnecki2019distilling; @yu2024opdda; @rtpd1912] |
| on-policy distillation | student 在自身当前策略生成的状态/序列上接受 teacher 监督 | 监督状态分布等于（或以混合方式逼近）$\pi_\theta$；teacher 可冻结 | 混合采样 $\pi_{\mathrm{mix}}$ 是边界情形；teacher 轨迹监督不属于此项 | [@agarwal2024gkd; @song2026opdsurvey] |
| co-distillation / codistillation | 并行训练的多份模型互为 teacher，相互交换输出或 checkpoint | 角色对称；至少两个模型同时参与互教 | 单 teacher 带多个 student 的单向传授不属于此项 | [@anil2018large] |
| mutual learning | 两个或多个 peer 以对称 KL 相互约束，共同提升 | peer 间损失对称；DML 形式为 $L=L_{\mathrm{SL}}+D_{\mathrm{KL}}(p_k\Vert p_j)$ | 与 codistillation 近义，区别在互教信号是否含 checkpoint 交换 | [@zhang2018deep] |
| ensemble teacher | 由多个专家模型或多分支 logits 聚合而成的虚拟 teacher | teacher 分布是多个成员输出的聚合（平均或加权） | 成员可以是静态专家，也可以是 on-the-fly 分支；与多 teacher 蒸馏的差别在聚合方式 | [@zhu2018one; @guo2020kdcl] |
| EMA / mean teacher | teacher 权重为 student 或 peer 权重的指数滑动平均：$\bar\phi_t=\alpha\bar\phi_{t-1}+(1-\alpha)\phi_t$ | teacher 不独立接受任务梯度；参数滞后于 student | 滞后 teacher 随训练演化，既非纯静态也非独立同步角色，归 T3 | [@wu2021pcl] |
| self-distillation | student 从自身当前输出或历史版本中蒸馏 | teacher 与 student 同源同谱系；无独立外部 teacher | 可落在 online 或 offline 两端；与自博弈、自训练的边界见 2.5 | [@gou2020kd] |
| multi-teacher distillation | 多个各有专长的 teacher 向单一 student 迁移知识 | teacher 数 $\ge 2$，且专长可区分；聚合方式可为 logits 加权或专家混合 | 与 ensemble teacher 的差别：multi-teacher 强调专长分工，ensemble 强调聚合构造 | [@smopd2026] |

补充辨析：**co-distillation 与 mutual learning** 常被并列，前者侧重并行副本间 checkpoint/输出交换以支撑分布式训练，后者侧重 peer 间对称 KL 约束 [@anil2018large; @zhang2018deep]。**ensemble teacher 与 multi-teacher distillation** 的分界不在数量，而在 teacher 是否作为可区分专长角色被显式混合。**online distillation 与 online policy distillation** 是上下位关系：前者是 KD 通用类别，后者特指 DRL 策略共训设定。

## 2.5 八个易混相邻概念的边界

下表逐项给出概念要点并点出“与 OPD 差在哪一条”。注册表内暂无这些概念的原始文献键，申请见本章末节。

| 相邻概念 | 要点 | 与 OPD 的边界 |
|---|---|---|
| behavior cloning（BC） | 从固定示范数据集拟合策略，学习动作或序列的条件分布 | 只学示范条件分布，无 teacher 概率分布级软标签迁移；样本分布固定，无 student 自采样回路 |
| DAgger | 迭代地在 student 当前状态上收集专家标注，聚合后再训练 | 专家是固定外部标注者，不构成可学习、可演化的 teacher；迭代聚合采样对应编码 S4，而非蒸馏拓扑 |
| SFT（supervised fine-tuning） | 在人工或开发者构造的指令数据上监督微调模型 | 监督信号来自数据标签，无 teacher→student 分布迁移；知识载体是标签而非模型输出 |
| RLHF | 以偏好数据训练奖励模型，再用 RL 优化策略 | 指导信号是标量奖励与偏好排序，不是 teacher 的动作/token 概率分布；策略更新走奖励最大化而非散度匹配 |
| RLVR / 可验证奖励 RL | 以规则或验证器给出的可验证奖励做 RL 微调 | 奖励来自外部验证器而非 teacher 策略；即使与蒸馏联合，奖励回路与蒸馏损失仍是两条独立目标 |
| ensemble distillation | 将一个模型集成压缩为单一模型 | 这是 teacher 的构造方式（静态或动态集成），可离线亦可在线；与 OPD 的差别在时序拓扑，不在压缩对象 |
| self-distillation | 模型从自身历史版本或自身输出中学习 | 无独立 teacher 角色，属退化情形；与 OPD 的差别在 teacher 与 student 是否同源，而不在是否使用软标签 |
| dataset distillation | 合成少量代表性训练数据以替代原始数据集 | 压缩对象是数据集而非策略/模型；student 仍在合成数据上常规训练，不存在模型间知识迁移 |

## 2.6 统一记号与约定

本章沿用 `00-brief.md` §4 记号表，可增补但不得改动已有含义。本章用到的符号一览如下。

| 记号 | 含义 | 约束 |
|---|---|---|
| $s_t,a_t,r_t$ | 时刻 $t$ 的状态、动作、奖励 | 离散时间下标一律 $t$ |
| $\tau$ | 轨迹 $\{(s_t,a_t,r_t)\}_{t}$ 或 token 序列 | 不分状态/动作轨迹 |
| $\pi_\theta,\pi_\phi$ | student 策略、teacher 策略 | $\theta$ 永远是 student，$\phi$ 永远是 teacher |
| $\pi_{\bar\phi}$ | EMA / 滞后 teacher | 只用于 EMA 类方法 |
| $\{\pi_{\theta_k}\}_{k=1}^{K}$ | $K$ 个 peer 策略 | $k$ 为 peer 下标，$K$ 为 peer 总数 |
| $T$ | 蒸馏温度 | 不得表示时间步或轮数 |
| $c_t$ | 序列模型上下文 $(x_1,\dots,x_t)$ | 不得写作 $s_t$ |
| $p_\theta(v\mid c_t),q_\phi(v\mid c_t)$ | student / teacher 的 next-token 分布 | $p$=student，$q$=teacher |
| $D_{\mathrm{KL}}(p\Vert q)$ | forward KL（student 在前） | 方向写清，禁止只写 “KL” |
| $D_{\mathrm{JSD},\beta}$ | generalized JSD，权重 $\beta\in[0,1]$ | 不得复用 $\lambda$ |
| $\lambda$ | 轨迹/样本混合系数 | 不得表示学习率 |
| $\eta$ | 学习率 | 唯一用途 |
| $L_{\mathrm{task}},L_{\mathrm{KD}},L_{\mathrm{feat}}$ | 任务损失、蒸馏损失、特征对齐损失 | 总损失 $L=L_{\mathrm{task}}+\gamma L_{\mathrm{KD}}$ |
| $Q^\pi(s,a),A^\pi(s,a)$ | 状态-动作价值、优势 | 上标标策略 |
| $H(\cdot)$ | 熵 | — |

约定：**同一符号全文不得指不同对象**；跨章节引用本章公式按章编号（如 (2.11)）。散度方向、参数下标、上下文与状态的区分在后续章节保持不变。

## 2.7 五维分类框架的定义

第 4 章的分类不使用线性方法列表，而采用五个正交维度编码。需要五维而非线性列表的原因是：时序拓扑、采样来源、知识载体、优化目标与应用域是五条独立判定轴，压成一维会把训练角色、样本来源、迁移对象、匹配准则与应用场景混为同一标签，造成同名异实。各维度语义、判定规则与编码枚举照 `00-brief.md` §5 使用，编码名称不得更改。

**D1 teacher–student 时序拓扑**（判定 teacher 角色如何产生与演化）：`T0` 冻结静态 teacher（对照基线）；`T1` 实时同步 teacher–student（teacher 仍在训练）；`T2` 对称 peer 互教（codistillation / DML / 群体协同）；`T3` EMA / lagged teacher；`T4` on-the-fly ensemble 虚拟 teacher（多分支或 logits 聚合）；`T5` 多 teacher 专家混合（specialized mixture）；`T6` 按 turn / 课程门控的介入式 teacher；`T7` 自蒸馏退化情形（student 即 teacher 的副本/历史版本）。

**D2 轨迹与状态来源**（判定监督附着的样本由谁生成）：`S0` 离线数据集；`S1` teacher 生成的轨迹/状态；`S2` student 自身 on-policy rollout；`S3` teacher–student 混合插值采样；`S4` DAgger 式迭代聚合；`S5` stale checkpoint / 延迟 buffer。

**D3 知识载体**（判定迁移的知识形态）：`K1` 动作分布 / next-token logits / soft label；`K2` Q 值、return、advantage；`K3` 隐层特征、attention map、embedding；`K4` 关系型 / contrastive 知识；`K5` 轨迹级行为序列（示范、经验回放）；`K6` 辅助信号（格式、工具调用约束、verifier 反馈）。

**D4 散度与优化目标**（判定匹配准则与优化回路）：`L1` forward KL；`L2` reverse KL；`L3` JSD / generalized JSD；`L4` cross-entropy / MSE；`L5` top-k / 截断支撑集散度；`L6` 熵正则化；`L7` advantage 加权 / PPO 式裁剪重要性采样；`L8` 与 RL 奖励或任务损失联合优化。

**D5 应用域**：`A1` Atari / 离散游戏；`A2` 连续控制 / 机器人；`A3` 多智能体 / 自博弈；`A4` LLM 压缩与指令微调；`A5` 工具调用 / 规划 / 多轮 agent；`A6` 部署受限场景（工业控制、无线资源调度、端侧）。

每篇论文、每个算法在首次出现处标注形如 `[T2/S2/K1/L3/A4]` 的定位码；二维矩阵至少包含 `D1×D2`（拓扑×采样来源）与 `D3×D4`（知识载体×目标函数）两张，由 M4a/M4b 落地。

## 本章判断

定义层面仍有三处未形成一致口径，证据强度分别标注如下。**其一，on-policy 的严格判定是否要求 100% 学生采样。** 严格派要求监督状态分布等于 $\pi_\theta$；宽松派允许式 (2.17) 的混合采样，GKD 即采用 $\pi_{\mathrm{mix}}$ 在自生成序列与数据分布间插值 [@agarwal2024gkd]。本章编码把纯学生采样记 S2、混合插值记 S3，不把混合样本称作纯 on-policy；此判定实证依据有限，属定义约定级判断。**其二，自蒸馏是否应单列一类。** 部分 KD 综述将 offline / online / self-distillation 并列为三种方案 [@gou2020kd]，本章把自蒸馏作为退化拓扑 T7 归入 D1，避免它在两条轴上同时占位；理由为编码一致性，证据等级为综述惯例（B 级线索）。**其三，EMA/mean teacher 算 online 还是 offline。** 滞后 teacher 随训练演化但不独立接受任务梯度，本章单列 T3，不并入 T0 或 T1；该归类在 peer 协作工作中可见雏形 [@wu2021pcl]，各文献口径不一。此外，“online”在通用 KD 综述与 DRL 文献中内涵不同 [@gou2020kd; @song2026opdsurvey; @zhang2026formula]，本章以 2.3 的时序拓扑定义为统一口径；跨脉络比较时须先声明所指为哪一支。

## 新增引用键申请（M1）

以下相邻概念在注册表中暂无原始文献键，本章正文未对其结论作归属断言，仅按公知概念定义；请 M0 核实题录后并入 `references.md`，未核实前不得把下列候选当作已引用文献。

| 候选 key（待核） | 概念 | 拟补题录线索 | URL |
|---|---|---|---|
| bain1995bc | behavior cloning | Bain & Sammut, 关于行为克隆的早期论文（题录待 M0 核实） | 待核 |
| ross2011dagger | DAgger | Ross, Gordon, Bagnell, DAgger: A Practical Imitation Learning Method（会议与年份待核） | 待核 |
| ouyang2022rlhf | RLHF | Ouyang et al., 基于人类反馈的 RLHF 代表性工作（venue/arXiv 待核） | 待核 |
| rlvr-canonical（待定） | RLVR / 可验证奖励 RL | 待 M0 选定代表性原始文献 | 待核 |
| dataset-distillation-canonical（待定） | dataset distillation | 待 M0 选定代表性原始文献 | 待核 |
