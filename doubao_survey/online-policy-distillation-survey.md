# Online Policy Distillation 综述：同步共训与学生自采样之间的策略蒸馏谱系

## 摘要
策略蒸馏（policy distillation）研究如何把 teacher 策略的动作分布、价值估计或行为序列迁移到容量更小或结构不同的 student；近三年来，同一问题在大语言模型（LLM）侧以“学生在自生成序列上接受 teacher 逐 token 监督”的形式重新出现，并向多轮工具调用 agent 扩展。本综述把深度强化学习（DRL）在线共训谱系与 LLM on-policy 蒸馏谱系纳入同一五维框架：时序拓扑（T0–T7）、状态来源（S0–S5）、知识载体（K1–K6）、优化目标（L1–L8）、应用域（A1–A6），梳理五条历史谱系，逐篇评述 16 篇基干论文，并把 DRL 侧梯度向量场判定、修正奖励项、非平稳 teacher 分析与 LLM 侧 exposure bias、模式覆盖、方差诊断并置对照。综述结论是：两支在矩阵上几乎不重叠——DRL 证据集中在实时/peer 共训与 teacher 轨迹一侧，LLM 证据集中在冻结 teacher 与学生自采样一侧；现有证据支持“冻结 teacher + 学生自采样可缓解训练—推理分布偏差”的经验判断，但深度/序列设定下的收敛性保证、跨基准可比协议与受限部署实证仍是主要空白。全部断言按 A/B/C/D 四级标注证据强度，摘要级数字不跨基准排名。

**关键词：** online policy distillation；on-policy distillation；知识蒸馏；策略蒸馏；强化学习；大语言模型；peer 互教；分类框架

## 目录

- [1 引言](#1-引言)
  - [1.1 为什么现在需要这篇综述](#11-为什么现在需要这篇综述)
  - [1.2 术语歧义与本文口径](#12-术语歧义与本文口径)
  - [1.3 综述范围与不覆盖的内容](#13-综述范围与不覆盖的内容)
  - [1.4 检索方法与证据分级](#14-检索方法与证据分级)
  - [1.5 本综述相对已有综述的增量](#15-本综述相对已有综述的增量)
  - [1.6 阅读路线图](#16-阅读路线图)
- [2 背景与形式化定义](#2-背景与形式化定义)
- [3 发展历史与谱系](#3-发展历史与谱系)
- [4 分类框架](#4-分类框架)
- [5 基干论文深度评述](#5-基干论文深度评述)
- [6 细分类型算法综述](#6-细分类型算法综述)
- [7 理论问题与评测](#7-理论问题与评测)
- [8 应用场景与部署实证](#8-应用场景与部署实证)
- [9 挑战、开放问题与前沿方向](#9-挑战开放问题与前沿方向)
- [10 结论](#10-结论)
- [参考文献](#参考文献)
- [附录 A 术语与记号对照表](#附录-a-术语与记号对照表)
- [附录 B 分类编码速查](#附录-b-分类编码速查)

## 1 引言

### 1.1 为什么现在需要这篇综述

策略蒸馏并非新问题。早在深度强化学习（DRL）早期，研究者就把训练好的大 DQN 策略压缩为更小的学生策略，并尝试把多个任务的策略合并进单一网络 [1]；随后的理论工作系统比较了策略蒸馏的各种变体，指出朴素的在线更新叠加奖励并不构成合法的梯度向量场，需要引入修正奖励项才能恢复梯度场结构 [2]。在视觉与分布式训练一侧，对称 peer 互教、即时集成虚拟 teacher、时序均值 teacher 等“无冻结大 teacher”的在线蒸馏范式在 2018 年前后集中出现，解决的是“没有预训练大容量 teacher 时如何同步提升一批模型”的问题。

2024 年以来，同一问题在 LLM 侧以新的形态回到研究者视野。传统序列蒸馏在 teacher 或参考序列的前缀上训练学生，推理时学生却要基于自身生成的前缀继续解码，训练—推理分布不一致（exposure bias）被重新表述为分布失配问题；GKD 等工作把蒸馏重述为“带交互专家的模仿学习”，让学生在自生成序列上接受 teacher 逐 token 概率监督 [3]，MiniLLM、DistiLLM 等随后在散度方向与采样利用效率上展开分化。与此同时，多轮工具调用 agent 把蒸馏对象从单轮文本扩展到含观察、决策、工具调用与环境反馈的交互轨迹，跨轮误差累积使监督在最需要指导的轮次反而失效，turn 级课程介入成为新的设计轴线 [4]。

三个现实压力使这一方向在当下值得被系统整理。其一，DRL 训练样本效率低、策略迁移成本高，压缩与共训两条路径都需要回答“teacher 从哪里来、监督落在谁的轨迹上”。其二，LLM 蒸馏从 off-policy 的 teacher-forced 监督转向 on-policy 的学生自采样，散度方向、混合采样系数、rollout 成本成为新的设计旋钮，而相关工作在 2024–2026 年快速累积、口径不一。其三，agent 多轮训练缺少稳定的监督信号：学生小误差逐轮累积，把轨迹推出 teacher 熟悉的状态分布，现有做法仍以经验调参为主。三支脉络各自积累了一批方法与论断，但彼此引用稀少：LLM 侧综述基本不收录 DRL 策略蒸馏文献，DRL 侧工作也很少回应序列模型上暴露偏差与方差诊断的讨论。

### 1.2 术语歧义与本文口径

本领域最普遍的术语错误，是把 **online** 与 **on-policy** 当作同义词。二者约束的是两条独立的因果链，必须分开定义。

**online 是时序拓扑属性**，判定 teacher 与 student（或多个 peer）是否在同一训练阶段同步更新、teacher 参数是否随 student 共同演化。DRL 脉络下称“在线策略蒸馏（online policy distillation）”：teacher/peer 与 student 在同一环境共训，不存在冻结 teacher；关键词是同步、one-stage、无冻结 teacher。

**on-policy 是采样分布属性**，判定监督所附着的状态或上下文是否来自 student 当前策略。LLM/序列模型脉络下称“on-policy 蒸馏”：学生在自己生成的 rollout 状态上接受 teacher 的 token 级监督；关键词是监督状态来自学生当前策略，用于缓解 exposure bias。

两条判定轴彼此独立：一个方法可以 online 而不 on-policy（实时 teacher 仍在训练，但监督附着于 teacher 轨迹），也可以 on-policy 而不 online（teacher 冻结，学生自采样）。经典离线 KD 则是 offline × off-policy 的对照基线 [5]；DRL 实时同步蒸馏落在 online × off-policy 一格 [6]；GKD 落在 offline × on-policy 一格 [3]；群体 peer 共训则同时具备同步拓扑与自采轨迹成分 [7]。泛指两者时，本综述使用“OPD 家族”这一统称，并在具体论断中注明所指为哪一支。需要强调：online ≠ on-policy，前者是拓扑属性，后者是采样分布属性，不可混用。

### 1.3 综述范围与不覆盖的内容

本综述覆盖 OPD 家族在两条脉络上的在册方法：DRL 策略蒸馏与在线/实时共训，以及 LLM 压缩、指令微调与多轮 agent 蒸馏；同时纳入与之直接相邻的谱系对照（离线模型压缩、序列级示范蒸馏、模仿学习中的 DAgger），用于界定边界而非作为 OPD 方法评述。

以下内容不在本综述覆盖范围内：**dataset distillation**（合成代表性数据集以替代训练集，压缩对象是数据而非策略/模型）；纯模型量化与剪枝（只改变参数表示，不涉及模型间知识迁移）；行为克隆、SFT、RLHF、RLVR 仅在与蒸馏的边界处作为相邻概念说明，不展开其内部方法体系；黑盒 API 输出模仿、提示工程与数据构造策略亦不作为主线。凡登记表内未取得可核实题录的 2025–2026 工作，正文只在研究空白处作为线索提及，不以引用键形式使用。

### 1.4 检索方法与证据分级

文献按模块化流程检索与分级：先以已知 arXiv 标识直取 abs 页核对题录，再取 HTML 全文通读方法、公式与实验设置；会议版信息通过出版方页面与作者主页交叉核对；官方框架文档单列为工程证据。全部在册条目按四级标注证据强度：

- **A 级**：原始论文全文已读（arXiv HTML/PDF 或出版方 PDF），方法细节与实验数字可直接引用；
- **B 级**：原始论文仅摘要/题录级，方法细节与数字以摘要为限，摘要未给出的细节不填充；
- **C 级**：官方框架文档或代码库，只支撑“接口/配置存在”，不支撑方法优劣结论；
- **D 级**：综述或二手解读，只能作为发现线索，不单独支撑事实断言。

实验数字一律不跨基准排名：不同论文的环境、数据集、模型规模与评测口径不同，百分数不可横向并列；压缩比（部署参数量）与训练算力节省（环境步数/GPU 时长）作为两类不同收益分列。

### 1.5 本综述相对已有综述的增量

本综述对照四篇已有综述：两篇通用 KD 综述分别从视觉知识类型与宽口径分类切入 [8,9]，两篇 2026 年 LLM on-policy 综述分别以“学生状态 × teacher 信息 × 策略更新”的交互视角和公式驱动的反馈—更新建模切入 [10,11]。下表按五个维度比较覆盖程度。

| 对比维度 | Gou 等 2020 [8] | Mansourian 等 2025 [9] | Song & Zheng 2026 [10] | Zhang 2026 [11] | 本综述 |
|---|---|---|---|---|---|
| 定义辨析 | 中：区分 offline/online/self-distillation 三方案；online 指同步更新 | 中：三方案定义，在线即同时训练 | 强：学生生成状态 × teacher 信息 × 更新的统一视角 | 强：core OPD / hybrids / adjacent 边界划分 | 强：明确 online ≠ on-policy，把拓扑轴与采样轴分离，两支中英文译名并列 |
| 分类粒度 | 强：知识类别、训练方案、架构、算法、应用罗列 | 强：logit/feature/similarity × 多算法与模态 | 强：反馈信号、teacher 可访问性、损失粒度三轴 | 强：直接损失 / PG log-ratio 两路线与变量分解 | 五维编码：7 拓扑 × 6 来源 × 6 载体 × 8 目标 × 6 域，两张二维矩阵定位 |
| 逐篇评述 | 弱—中：表格罗列方法与准确率 | 弱：分类表罗列 | 中：代表方法点名与机制归纳 | 中：代表方法对照与证据分级 | 十要素卡片逐篇评述 16 篇基干论文，含动机、结构、来源、载体、损失、结论、基准、优缺点与后续影响 |
| DRL + LLM 双谱系统一 | 无：未涉策略蒸馏与 RL | 无 DRL；LLM 章节偏名单 | 弱：仅 DAgger 谱系与分布失配动机 | 无：明确限定 LLM post-training 边界 | 两支统一在五维框架下并置，显式画出视觉/DRL 集成 teacher 与 LLM 多 teacher 的同构关系 |
| 理论—评测打通 | 弱：无收敛性分析 | 弱 | 中：f-divergence 框架与方差讨论，无收敛定理 | 强：temporal credit 与 vocabulary routing 分解，假设待证 | 把梯度向量场判定、修正奖励、非平稳 teacher 与 exposure bias、模式覆盖、方差诊断结构对照，并建立指标—基准口径表 |

### 1.6 阅读路线图

第 2 章固定记号与术语判定规则，第 3 章给出五条历史谱系，是后续分类与评述的概念地基；不关心形式化细节的读者可从第 4 章五维编码与第 5 章论文卡片进入。第 4 章提供两张定位矩阵与方法总表，可作为查阅某个方法落在何格位的索引；第 5 章是逐篇深度评述，DRL 背景读者可先读 5.1–5.4、5.9–5.11，LLM 背景读者可先读 5.12–5.16。第 6 章按拓扑、来源、载体、目标、应用域逐类展开，适合按问题类型跳读；第 7 章并置两侧理论与评测证据，关心收敛性、散度选择与可比性的读者应重点阅读。第 8 章按域归纳部署实证与约束，第 9 章列研究空白与前沿方向，第 10 章给出总体判断与可执行建议；附录 A/B 为记号与编码速查，供不读正文的读者直接使用。

## 2 背景与形式化定义

### 2.0 章首导读

本章先于分类回答两个前置问题：蒸馏的对象究竟是哪一类策略、“online”与“on-policy”各自约束的是哪一条因果链。已有文献中同一术语常被跨领域复用，DRL 语境的 online 指 teacher–student 同步性，LLM 语境的 on-policy 指监督状态来自学生当前策略，二者被混写为本领域最普遍的术语错误（见 2.3）。因此本章先固定 MDP 策略与自回归序列策略两套记号（2.1），再形式化蒸馏目标（2.2），随后给出可操作的术语判定规则（2.3–2.5），最后落地统一记号（2.6）与第 4 章将要使用的五维编码（2.7）。定义必须先于分类：若术语边界不清，后续按方法罗列的谱系表会把拓扑属性与采样属性错配到同一标签下。

### 2.1 两类策略对象

OPD 家族横跨两条决策脉络：序贯决策中的马尔可夫策略，与自回归序列模型中的 next-token 策略。两者记号并列，后续章节按所属脉络引用，不互换符号。

#### 2.1.1 序贯决策：MDP 上的策略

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

此脉络下迁移对象可为动作分布（K1）、$Q$ 值或优势（K2）、整条轨迹（K5）；policy distillation 早期形式化即在此框架下展开 [1,2]。

#### 2.1.2 自回归序列策略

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

### 2.2 蒸馏的基本目标

#### 2.2.1 soft label 与温度

蒸馏的基本做法是让 student 拟合 teacher 在 softmax 上的类间相对相似度，而非只拟合硬标签。设 teacher logits 为 $z_\phi$，温度 $T$ 下的软化分布为

$$
q_i^{T}=\frac{\exp(z_{\phi,i}/T)}{\sum_{j}\exp(z_{\phi,j}/T)}. \tag{2.10}
$$

$T>1$ 时分布变平滑，类间相似度（dark knowledge）得以暴露；$T\to 0$ 时退化为硬标签。温度 $T$ 在全文仅用于蒸馏软化，不得表示时间步或轮数 [5]。

#### 2.2.2 三种散度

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

梯度行为的公式级差异：FKL 的期望在 student 支撑上取，teacher 概率为正而 student 未覆盖的区域会产生覆盖压力，倾向 mean-seeking（mode-covering）；RKL 的期望在 teacher 支撑上取，student 只需在 teacher 高概率峰上逼近，倾向 mode-seeking。散度方向对模式覆盖、收敛性与非平稳 teacher 稳定性的深度讨论留给第 7 章，本章只固定方向记号：禁止只写“KL”而不标前后项 [3,2]。

#### 2.2.3 其他匹配信号与损失组合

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

### 2.3 online 与 on-policy 的分离

#### 2.3.1 各自的定义域

**online 是时序拓扑属性**：判定 teacher 与 student（或多个 peer）是否在同一训练阶段同步更新，teacher 参数是否随 student 共同演化。它回答“teacher 是预先训练完成的静态模型，还是训练过程中的动态角色”。

**on-policy 是采样分布属性**：判定监督所附着的状态或上下文是否来自 student 当前策略 $\pi_\theta$。它回答“被监督的样本分布等于谁的策略”。

两条判定轴彼此独立：一个方法可以 online 而不 on-policy，也可以 on-policy 而不 online。**online ≠ on-policy；二者不正交地混用是本领域最普遍的术语错误**。序列级混合采样情形记为

$$
L=(1-\lambda)\,\mathbb{E}_{x\sim\mathcal{D}}\!\left[D(p_\theta(\cdot\mid x)\,\Vert\,q_\phi(\cdot\mid x))\right]+\lambda\,\mathbb{E}_{x\sim p_\theta}\!\left[D(p_\theta(\cdot\mid x)\,\Vert\,q_\phi(\cdot\mid x))\right], \tag{2.17}
$$

$\lambda$ 为学生自生成序列在训练序列中的占比（序列级混合系数），不得复用为学习率；$\lambda=1$ 退化为纯 on-policy（学生自生成序列），$\lambda=0$ 为纯离线监督数据，中间值的归类见本章判断。该混合发生在序列级（数据集序列与学生自生成序列之间），不是 token 级分布插值。

#### 2.3.2 2×2 判定表

| 象限 | 定义 | 代表方法 | 为什么落在该格 |
|---|---|---|---|
| online × on-policy | teacher/peer 与 student 同步共训，监督附着于 student 自身 rollout 状态 | Yu et al. 2024，OPD-DA [7] | 多个 peer policy 同环境共训、同步更新（online）；决策损失对齐各 peer 自采轨迹的期望回报加权和（on-policy 来源），定位码 [T2/S2/K1/L8/A1] |
| online × off-policy | teacher 与 student 同步演化，但监督附着于 teacher 侧产生的轨迹或状态 | Real-time Policy Distillation [6]；Ensemble Policy Distillation [12] | teacher 训练与蒸馏同步推进（online）；监督信号来自实时 teacher 的行为分布与轨迹，相对 student 当前策略属 off-policy；实时 teacher 监督不稳定是该格的已知问题 |
| offline × on-policy | 预训练完成的 teacher 冻结，student 在自生成序列上接受逐 token 监督 | GKD，Agarwal et al. 2024 [3] | teacher 参数不随 student 更新（offline）；上下文由 student 采样生成，teacher 只在这些自生成状态上给概率监督（on-policy），定位码 [T0/S2/K1/L3/A4] |
| offline × off-policy | 冻结 teacher，监督来自固定数据集或 teacher 轨迹，与 student 当前策略无关 | Hinton et al. 2015 [5] | teacher 预先训练完成且参数静止（offline）；样本来自固定数据或 teacher 行为，不依赖 $\pi_\theta$（off-policy），是经典离线 KD 的标准格位；policy distillation 早期工作亦采用压缩取向 [1] |

#### 2.3.3 三个反例式辨析

1. **冻结 teacher + 学生自采样：非 online，但 on-policy。** teacher 参数全程静止，不满足同步性；被监督上下文全部由 student 当前策略生成。代表即 GKD [3]。称其为“online 蒸馏”即混淆了拓扑轴与采样轴。
2. **实时 teacher + 全用 teacher 轨迹：online，但 off-policy。** teacher 与 student 同阶段共同更新，满足同步性；监督状态取自 teacher 轨迹，student 只在 teacher 访问过的状态上被模仿。代表为实时策略蒸馏一类工作 [6,12]。不能因“训练实时进行”就改称 on-policy。
3. **自蒸馏：两者都模糊的退化情形。** teacher 是 student 自身副本或历史版本，同步性与采样来源都落在连续谱上，不构成两个独立角色；编码归入 T7（见 2.7），不宜硬塞进任一极格。

### 2.4 十个核心术语的严格定义

下表每条给出定义句、成立条件、反例/边界与代表文献；表后对易混条目补充辨析。

| 术语 | 定义 | 成立条件 | 反例/边界 | 代表文献键 |
|---|---|---|---|---|
| policy distillation | 将一个 teacher 策略的动作分布、价值估计或行为序列迁移到 student 策略的压缩过程 | 存在定义在同一环境/动作空间上的 teacher 目标策略；迁移对象可分布、价值或轨迹 | 不要求 teacher 在线；纯数据集压缩不属于此项 | [1,2] |
| online distillation（OKD） | teacher 与 student（或 peer 群体）在同一阶段联合训练，不依赖预训练完成的静态 teacher | 各角色参数随同一优化过程同步演化；one-stage | EMA 滞后 teacher 是否计入 online 存在争议，归 T3 单列；冻结 teacher 不属于此项 | [13,8] |
| online policy distillation | DRL 脉络下的 online 蒸馏：teacher/peer 与 student 在同一环境共训，无冻结 teacher | 时序拓扑为 T1/T2；监督可附着于 student 或 teacher 轨迹 | 不等同 on-policy；LLM 脉络下的“on-policy 蒸馏”不应使用此名 | [2,7,6] |
| on-policy distillation | student 在自身当前策略生成的状态/序列上接受 teacher 监督 | 监督状态分布等于（或以混合方式逼近）$\pi_\theta$；teacher 可冻结 | 序列级混合采样是边界情形；teacher 轨迹监督不属于此项 | [3,10] |
| co-distillation / codistillation | 并行训练的多份模型互为 teacher，相互交换输出或 checkpoint | 角色对称；至少两个模型同时参与互教 | 单 teacher 带多个 student 的单向传授不属于此项 | [13] |
| mutual learning | 两个或多个 peer 以对称 KL 相互约束，共同提升 | peer 间损失对称；DML 形式为 $L=L_{\mathrm{SL}}+D_{\mathrm{KL}}(p_k\Vert p_j)$ | 与 codistillation 近义，区别在互教信号是否含 checkpoint 交换 | [14] |
| ensemble teacher | 由多个专家模型或多分支 logits 聚合而成的虚拟 teacher | teacher 分布是多个成员输出的聚合（平均或加权） | 成员可以是静态专家，也可以是 on-the-fly 分支；与多 teacher 蒸馏的差别在聚合方式 | [17,18] |
| EMA / mean teacher | teacher 权重为 student 或 peer 权重的指数滑动平均：$\bar\phi_t=\alpha\bar\phi_{t-1}+(1-\alpha)\phi_t$ | teacher 不独立接受任务梯度；参数滞后于 student | 滞后 teacher 随训练演化，既非纯静态也非独立同步角色，归 T3 | [15] |
| self-distillation | student 从自身当前输出或历史版本中蒸馏 | teacher 与 student 同源同谱系；无独立外部 teacher | 可落在 online 或 offline 两端；与自博弈、自训练的边界见 2.5 | [8] |
| multi-teacher distillation | 多个各有专长的 teacher 向单一 student 迁移知识 | teacher 数 $\ge 2$，且专长可区分；聚合方式可为 logits 加权或专家混合 | 与 ensemble teacher 的差别：multi-teacher 强调专长分工，ensemble 强调聚合构造 | [16] |

补充辨析：**co-distillation 与 mutual learning** 常被并列，前者侧重并行副本间 checkpoint/输出交换以支撑分布式训练，后者侧重 peer 间对称 KL 约束 [13,14]。**ensemble teacher 与 multi-teacher distillation** 的分界不在数量，而在 teacher 是否作为可区分专长角色被显式混合。**online distillation 与 online policy distillation** 是上下位关系：前者是 KD 通用类别，后者特指 DRL 策略共训设定。

### 2.5 八个易混相邻概念的边界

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

### 2.6 统一记号与约定

本章沿用 第 2.6 节记号表，可增补但不得改动已有含义。本章用到的符号一览如下。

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

### 2.7 五维分类框架的定义

第 4 章的分类不使用线性方法列表，而采用五个正交维度编码。需要五维而非线性列表的原因是：时序拓扑、采样来源、知识载体、优化目标与应用域是五条独立判定轴，压成一维会把训练角色、样本来源、迁移对象、匹配准则与应用场景混为同一标签，造成同名异实。各维度语义、判定规则与编码枚举照第 4.1 节五维编码使用，编码名称不得更改。

**D1 teacher–student 时序拓扑**（判定 teacher 角色如何产生与演化）：`T0` 冻结静态 teacher（对照基线）；`T1` 实时同步 teacher–student（teacher 仍在训练）；`T2` 对称 peer 互教（codistillation / DML / 群体协同）；`T3` EMA / lagged teacher；`T4` on-the-fly ensemble 虚拟 teacher（多分支或 logits 聚合）；`T5` 多 teacher 专家混合（specialized mixture）；`T6` 按 turn / 课程门控的介入式 teacher；`T7` 自蒸馏退化情形（student 即 teacher 的副本/历史版本）。

**D2 轨迹与状态来源**（判定监督附着的样本由谁生成）：`S0` 离线数据集；`S1` teacher 生成的轨迹/状态；`S2` student 自身 on-policy rollout；`S3` teacher–student 序列级混合采样；`S4` DAgger 式迭代聚合；`S5` stale checkpoint / 延迟 buffer。

**D3 知识载体**（判定迁移的知识形态）：`K1` 动作分布 / next-token logits / soft label；`K2` Q 值、return、advantage；`K3` 隐层特征、attention map、embedding；`K4` 关系型 / contrastive 知识；`K5` 轨迹级行为序列（示范、经验回放）；`K6` 辅助信号（格式、工具调用约束、verifier 反馈）。

**D4 散度与优化目标**（判定匹配准则与优化回路）：`L1` forward KL；`L2` reverse KL；`L3` JSD / generalized JSD；`L4` cross-entropy / MSE；`L5` top-k / 截断支撑集散度；`L6` 熵正则化；`L7` advantage 加权 / PPO 式裁剪重要性采样；`L8` 与 RL 奖励或任务损失联合优化。

**D5 应用域**：`A1` Atari / 离散游戏；`A2` 连续控制 / 机器人；`A3` 多智能体 / 自博弈；`A4` LLM 压缩与指令微调；`A5` 工具调用 / 规划 / 多轮 agent；`A6` 部署受限场景（工业控制、无线资源调度、端侧）。

每篇论文、每个算法在首次出现处标注形如 `[T2/S2/K1/L3/A4]` 的定位码；二维矩阵至少包含 `D1×D2`（拓扑×采样来源）与 `D3×D4`（知识载体×目标函数）两张，由 第 4、6 章落地。

### 2.8 本章判断

定义层面仍有三处未形成一致口径，证据强度分别标注如下。**其一，on-policy 的严格判定是否要求 100% 学生采样。** 严格派要求监督状态分布等于 $\pi_\theta$；宽松派允许式 (2.17) 的序列级混合采样，GKD 即在自生成序列与固定数据集之间按序列比例混合 [3]。本章编码把纯学生采样记 S2、序列级混合记 S3，不把混合样本称作纯 on-policy；此判定实证依据有限，属定义约定级判断。**其二，自蒸馏是否应单列一类。** 部分 KD 综述将 offline / online / self-distillation 并列为三种方案 [8]，本章把自蒸馏作为退化拓扑 T7 归入 D1，避免它在两条轴上同时占位；理由为编码一致性，证据等级为综述惯例（B 级线索）。**其三，EMA/mean teacher 算 online 还是 offline。** 滞后 teacher 随训练演化但不独立接受任务梯度，本章单列 T3，不并入 T0 或 T1；该归类在 peer 协作工作中可见雏形 [15]，各文献口径不一。此外，“online”在通用 KD 综述与 DRL 文献中内涵不同 [8,10,11]，本章以 2.3 的时序拓扑定义为统一口径；跨脉络比较时须先声明所指为哪一支。

## 3 发展历史与谱系

### 3.0 章首导读

本章把通常被分写在“知识蒸馏综述”与“大模型 on-policy 蒸馏综述”中的材料放回同一条时间轴，回答三个问题：每一阶段要解决的起点问题是什么、哪一项工作构成了方法上的关键转折、转折之后又留下了什么未解决的问题。证据基础为本综述文献库：基干 12 篇、扩展 21 篇、对照综述与理论基准 5 篇；其中全文已读（A 级）仅 [2]、[7] 及三篇对照综述，其余多为摘要/题录级（B 级），凡结论依赖未读全文处本章均显式标注。本章沿用 的术语约定：DRL 脉络称“在线策略蒸馏（online policy distillation）”，LLM 脉络称“on-policy 蒸馏”，二者分别约束时序拓扑与采样分布，不混写。谱系划分以五维编码中的 D1（拓扑）与 D2（状态来源）为主轴，知识载体与目标函数作为次级线索。

### 3.1 五条谱系

#### 3.1.1 压缩与软标签谱系：从集成打标到温度软化

**起点问题。** 2006 年前后的核心诉求是模型压缩：大型集成（ensemble）精度高但部署代价大，能否用一个小型神经网络在几乎不损失性能的前提下复刻集成的预测。Buciluǎ 等在 KDD 2006 的工作 [30] 用大型选择式集成给小网络打标，在表格与网页类任务上完成压缩；此时迁移对象已是模型输出而非人工硬标签，但尚未形成“类间相对相似度”的概念，拟合目标为 MSE/交叉熵一类的输出匹配。

**关键转折。** Ba & Caruana 2014 的 [31] 进一步显示，深层网络学到的表征可以被浅层全连接网直接模仿，浅网在音素识别任务上达到深网精度；这一步把“模仿模型输出”从集成压缩推进到架构深度压缩。真正的概念转折由 Hinton 等 2015 的 [5] 完成：引入温度 $T$ 软化 teacher logits，$T>1$ 时分布变平滑，暴露类间相对相似度，即所谓 dark knowledge；学生同时在软标签与硬标签上训练。温度把“教师知道什么”从单点类别判断扩展为整段类间结构，成为后续所有软标签谱系的公共母版。

**遗留问题。** 该谱系从一开始就是离线两阶段设定：teacher 先训练完成、参数冻结，student 在 teacher 轨迹或固定数据上拟合；压缩比受 student 容量限制，且软标签面向分类分布设计。温度如何迁移到自回归序列分布与序贯决策策略上、软化支撑集如何选取，在本谱系内没有回答。

#### 3.1.2 序列蒸馏谱系：teacher-forced 示范与误差累积

**起点问题。** 机器翻译等序列任务中，teacher 模型大、推理慢，需要把序列级行为压缩到小模型；与分类不同，序列输出是逐 token 链式生成的，不能只在固定输入上拟合类别分布。Kim & Rush 2016 的 [26]（SeqKD）在 NMT 上做序列级蒸馏：teacher 生成译文（或 teacher-forced 构造的目标序列）作为示范，student 在序列级交叉熵下学习，学生推理速度约为 teacher 的 10 倍，剪枝后参数量可压到约 1/13。

**关键转折。** Sanh 等 2019 的 [25] 把蒸馏前移到预训练阶段：BERT teacher 的 soft 标签、隐层特征与语言建模损失共同约束 DistilBERT，模型缩减约 40%、保留约 97% 的语言理解能力、推理快约 60%。这一步确立了“预训练蒸馏 + 特征对齐”的范式，但监督上下文仍来自 teacher 侧或固定语料。Hsieh 等 2023 的 [28]（Distilling Step-by-Step）则把迁移载体从 token 分布扩展到 rationale：LLM teacher 抽出推理步骤作为辅助信号，小 student 多任务学习，测试时无需调用 LLM。

**遗留问题。** 整条谱系长期采用离线 teacher-forced 数据构造：训练时 student 看到的是 teacher 或参考序列的前缀，测试时却要基于自身生成的前缀继续解码，训练-测试分布不一致即 exposure bias；序列级示范（K5）与 rationale（K6）都没有回到学生自身 rollout 状态上收集监督。这一缺口要等到 LLM on-policy 谱系才被正面处理。

#### 3.1.3 DRL 策略蒸馏谱系：压缩合并、理论修正与实时集成监督

**起点问题。** 强化学习中策略同样可以被压缩：Rusu 等 2015 的 [1]（Policy Distillation）在 Atari 上把大 DQN teacher 的动作分布蒸馏给小 student，单任务压缩最高约 15 倍；多任务设定下，把多个 teacher 策略合并入单一策略优于单任务 teacher 与联合训练 DQN。该工作主设定仍是 teacher 先训完再蒸馏（T0），但已注记训练中在线跟踪 Q-learning 策略的做法，时序上介于冻结与同步之间。

**关键转折。** Czarnecki 等 2019 的 [2]（Distilling Policy Distillation）是本谱系的理论基准：系统比较 teacher distill、on-policy distill、叠加奖励、熵正则化等变体，证明朴素 on-policy 蒸馏加奖励项不构成梯度向量场，叠加奖励会导致震荡；需引入修正奖励项
$$\hat r_t=-\ell\!\left(\pi(\tau_{t+1})\Vert\pi_\theta(\tau_{t+1})\right) \tag{3.1}$$
才能恢复梯度场，并提出 expected entropy regularised distillation。此后工程侧转向实时与集成：Sun & Fazli 2019 的 [6] 让 teacher 训练与 student 蒸馏同步推进（T1），压缩比可达约 1.7%；[12] 以多 teacher 集成构造虚拟 teacher 监督紧凑 student（T4）；Sun & Zhang 2022 的 [19] 在 EPD 基础上提出 DPD 变体缓解 teacher 与 student 间的数据分布失配，并把考察面扩展到连续控制。

**遗留问题。** 实时 teacher 监督不稳定，方差与非平稳性缺少系统刻画；[6]、[12] 的损失方向（KL/CE 或散度方向）在现有材料中未核实；理论结论多基于 tabular 与网格世界，连续控制证据有限；整条谱系在 2024 年前未与 LLM 蒸馏文献对话。

#### 3.1.4 在线互教谱系：并行副本、虚拟集成与决策注意力

**起点问题。** 离线蒸馏需要先备一个大容量 teacher，成本高且 teacher 本身可能不可得；能否让多个模型在同一训练阶段互为 teacher、同步提升。Anil 等 2018 的 [13]（codistillation）把并行 $K$ 份同构模型作为 peer 互教，交换陈旧 checkpoint 上的预测；在 SGD 数据并行失效之后仍可获得约 2 倍提速。这是 T2 对称 peer 拓扑的早期工程形态，监督信号来自延迟副本（S5）。

**关键转折。** Zhang 等 2018 的 [14]（DML）以对称 KL 约束 peer 间分布：$L=L_{\mathrm{SL}}+D_{\mathrm{KL}}(p_k\Vert p_j)$，$K$ 网络扩展时带 $1/(K-1)$ 系数，把互教从 checkpoint 交换纯化输出分布匹配。Lan 等 2018 的 [17]（ONE）转向单网络多分支：分支输出即时聚合为 on-the-fly native ensemble teacher（T4），无独立 peer。Guo 等 2020 的 [18]（KDCL）在 peer 对等协同之上叠加集成预测与输入扰动构造软目标；Wu & Gong 2021 的 [15]（PCL）进一步引入特征拼装 ensemble teacher 与时序均值 mean teacher（T3），载体扩展到 K1+K3。Yu 等 2024 的 [7]（OPD-DA）把 peer 共训搬回 DRL 环境：$K$ 个 peer policy 同环境共训，决策损失对齐期望回报加权和并配中间层特征损失，Decision-Attention 对组员差异化加权，缓解等权聚合导致的 peer 同质化。

**遗留问题。** 该谱系主体在视觉分类域，peer 同质化、虚拟 teacher 容量受限、超参依赖经验是反复出现的批评；DRL 侧 peer 共训目前仅 Atari 离散域、peer 规模有限；LLM 侧对称 peer 互教至今仍稀少，多 teacher 工作多走专家混合而非在线互教。

#### 3.1.5 LLM on-policy 与 agent 谱系：学生自采样、方向切换与 turn 级介入

**起点问题。** 序列蒸馏谱系留下的 exposure bias 在 LLM 时代被重新表述为分布失配：冻结 teacher 在学生自己生成的上下文上是否仍可监督。Agarwal 等 2024 的 [3]（GKD）把 KD 视为带交互专家的模仿学习：学生在自生成序列上接受 teacher 逐 token 概率监督，并在学生自生成序列与固定数据集之间做序列级混合采样（式 3.2），对照 forward KL、reverse KL 与 generalized JSD；其 WMT en→de 消融中 generalized JSD（最优配置 JSD(0.1)）优于 FKL/RKL，on-policy 与混合序列在 WMT/XSum 观察上优于纯离线数据监督，跨任务普适性与具体百分数待全文复核。Gu 等 2024 的 [21]（MiniLLM）以 reverse KL 做 mode-seeking 压缩，报告更低 exposure bias 与更好校准；Ko 等 2024 的 [22]（DistiLLM）用 skew KL 配自适应 off-policy 混合，取得相对近期 KD 最高约 4.3 倍提速。三者均为冻结 teacher（T0）+ 学生自采样（S2），拓扑上并非 online。

混合采样分布记为
$$L=(1-\lambda)\,\mathbb{E}_{x\sim\mathcal{D}}\!\left[D(p_\theta(\cdot\mid x)\,\Vert\,q_\phi(\cdot\mid x))\right]+\lambda\,\mathbb{E}_{x\sim p_\theta}\!\left[D(p_\theta(\cdot\mid x)\,\Vert\,q_\phi(\cdot\mid x))\right], \tag{3.2}$$
其中 $\lambda$ 为轨迹/样本混合系数，$\lambda=1$ 为纯 on-policy，$\lambda=0$ 为纯 off-policy。

**关键转折。** 2026 年工作开始按监督对象与介入方式分化。Jin 等 2026 的 [29]（EOPD）继承 GKD/MiniLLM 的冻结 teacher 与学生自采样设定，按 teacher 熵在 FKL/RKL 间自适应切换方向，在六个数学推理基准上 Pass@8 相对基线 OPD 有 +1.37/+2.39/+5.05 的报告增益。Li 等 2026 的 [4]（Guided-OPD）面向多轮 agent：继承 DAgger 式“在学生状态上标注”的血缘与课程学习思路，teacher 按 turn 介入并随课程退出（T6，S3 混合），在 ALFWorld、ScienceWorld、WebShop 上报告平均 Score +21.1%、Success Rate +25.5%（相对 vanilla OPD，摘要级数字）。Wang 等 2026 的 [16]（SMOPD）继承集成/多 teacher 聚合思路，转为多奖励专用专家的两阶段 specialize-and-merge：Stage 1 训练各奖励专用 teacher，Stage 2 在线蒸馏合并入单一 student（T5，S2）。

**遗留问题。** rollout 成本高、容量差距影响迁移；散度方向选择、阈值与 top-k 额外超参仍缺统一准则；agent 分支仅在三环境验证，介入概率课程与退出后稳定性依赖调参；多奖励冲突平衡依赖归一化。诊断性工作 [37]、[32] 已开始揭示 teacher 增益来源与长度利用等病理，但结论多限于受控翻转与七个基准内。

### 3.2 时间线表

> 谱系代号：①压缩与软标签；②序列蒸馏；③DRL 策略蒸馏；④在线互教；⑤LLM on-policy/agent。相邻谱系 DAgger（[20]，2011）不入 OPD 拓扑，血缘与差别见 3.3。年份与 venue 以文献元数据表为准；B 级条目“核心突破”不超出摘要/题录可支撑范围。

| 年份 | 代表工作（key） | 所属谱系 | 核心突破 | 遗留问题 | 由此分出的下一支 |
|---|---|---|---|---|---|
| 2006 | [30] | ① | 大型 ensemble 打标压缩为小网络，输出级软模仿 | 无温度软标签概念；离线两阶段 | → [31]、[5] |
| 2015 | [5] | ① | 温度软化 logits，dark knowledge 与类间相似度成为迁移载体 | 离线冻结 teacher；软标签面向分类分布 | → ②序列蒸馏、③策略蒸馏的软标签母版 |
| 2015 | [1] | ③ | 大 DQN teacher → 小 student；多任务策略合并；单任务最高约 15× 压缩 | teacher 需先训练；压缩比受 student 容量限制 | → [2] 理论修正 |
| 2016 | [26] | ② | 序列级示范蒸馏；学生约 10× 快、参数约 1/13 | teacher-forced 构造埋下 exposure bias | → [25] 预训练蒸馏 |
| 2018 | [13] | ④ | 并行 $K$ 份 peer 互教、交换陈旧 checkpoint；数据并行失效后仍提速 | 依赖陈旧权重通信；非任务策略蒸馏 | → [14] 对称 KL 互教 |
| 2018 | [14] | ④ | peer 间对称 KL 互教；$K$ 网络带 $1/(K-1)$ 系数 | 无大容量 teacher；peer 同质化风险；视觉域 | → [17] 虚拟集成 teacher |
| 2018 | [17] | ④ | 多分支共享 backbone，即时聚合 native ensemble teacher（T4） | 虚拟 teacher 容量受限；视觉域 | → [18]、[15] |
| 2019 | [2] | ③ | 证明朴素 on-policy+奖励非梯度向量场；提出修正奖励项 (3.1) 与熵正则蒸馏 | 理论多基于 tabular/网格世界；连续控制证据有限 | → 实时蒸馏 [6]、集成蒸馏 [12] |
| 2019 | [6] | ③ | teacher 训练与蒸馏同步（T1）；压缩比可达约 1.7% | 实时 teacher 监督不稳定；损失方向未核实；方差未报告 | → [12] 集成监督 |
| 2019 | [25] | ② | 预训练阶段蒸馏；soft 标签+特征+LM 三损失；减约 40%、快约 60% | 离线预训练蒸馏；上下文来自 teacher/语料 | → [28] rationale 蒸馏 |
| 2020 | [18] | ④ | 对等 peer 协同 + 集成预测/扰动软目标（T2+T4） | 在线无显式大 teacher；视觉域；增益数字待回原文复核 | → [15] 双 teacher 结构 |
| 2020 | [12] | ③ | 多 teacher 集成监督紧凑 student（T4）；部分任务接近或超 teacher | 仅 Workshop PDF；损失方向未获原文证实，不作归属断言 | → [19] 分布失配缓解 |
| 2021 | [15] | ④ | 特征拼装 ensemble teacher + 时序均值 mean teacher（T2+T3+T4） | 双 teacher 结构复杂；超参依赖经验；视觉域 | 在线互教思路后由 [7] 带回 DRL |
| 2022 | [19] | ③ | EPD 集成蒸馏；DPD 缓解 teacher/student 数据分布失配；扩展连续控制 | 无 arXiv；IEEE 全文未取得；D4 待复核 | ③ 谱系在 DRL 内的收尾工作 |
| 2023 | [28] | ② | teacher rationale 作辅助信号（K6）；小模型少数据超 few-shot LLM | rationale 依赖 teacher；离线监督，非 on-policy | 为 ⑤ 的推理链监督提供载体先例 |
| 2024 | [3] | ⑤ | 模仿学习视角下学生自采样逐 token 监督；FKL/RKL/JSD 对照；可接 RLHF | teacher 冻结；rollout 成本高；具体数据集/百分数待核 | → [21]、[22] |
| 2024 | [21] | ⑤ | reverse KL mode-seeking 压缩；报告低 exposure bias、校准更好 | RKL 压缩多样性；序列级方差待评估 | → 散度方向选择类 2026 工作 |
| 2024 | [22] | ⑤ | skew KL + 自适应 off-policy 混合；约 4.3× 提速 | 自适应 off-policy 与严格 on-policy 边界需说明 | ⑤ 效率导向蒸馏支线 |
| 2024 | [7] | ④/③ | $K$ 个 peer 同环境共训；Decision-Attention 差异化加权；无预训练 teacher | 仅 Atari 离散域；实验设定 peer 数为 3；双损失权重未讨论 | ④ 互教在 DRL 环境的最新代表 |
| 2026 | [29] | ⑤ | 按 teacher 熵自适应切换 FKL/RKL；高熵 token 低 FKL；数学推理 Pass@8 增益 | 阈值 τ、top-k 额外超参；仅数学推理 | ⑤ 散度方向自适应支线 |
| 2026 | [4] | ⑤ | turn 级课程门控介入（T6）；DAgger 式学生状态标注 + 课程退出 | 介入概率课程需调参；三环境外泛化未证；退出后稳定性待验 | ⑤ agent 多轮蒸馏支线（研究空白区） |
| 2026 | [16] | ⑤ | 多奖励专用 teacher 两阶段 specialize-and-merge（T5） | 流水线长；专用 teacher 成本高；冲突奖励平衡依赖归一化 | ⑤ 多 teacher 专家合并支线 |

### 3.3 谱系之间的相互影响

**视觉 OKD 的虚拟集成 teacher 与 DRL 的 ensemble teacher 同构而不同域。** ONE [17] 的分支即时聚合、KDCL [18] 的集成预测加扰动软目标、PCL [15] 的特征拼装 ensemble teacher，与 DRL 侧 [12]、[19] 的多 teacher 集成监督，在构造上是同一回事：teacher 分布由多个成员输出聚合而成，而非单一预训练模型。差别在三处：成员生命周期——视觉侧多为共享 backbone 的同步分支，DRL 侧是各自训练的独立策略；知识载体——视觉侧以 K1 logits 为主，DRL 侧还迁移 K2 价值/回报信号；优化回路——视觉侧配任务分类损失，DRL 侧嵌入 RL 奖励回路。现有 KD 综述按视觉/RL 分栏，这一同构关系直到本综述的 T4/T5 对照才被显式画出。

**Czarnecki 修正项在 LLM 侧长期缺席，直到 2026 公式驱动工作才被重新形式化。** [2] 的核心结论是：朴素 on-policy 更新叠加奖励不构成梯度向量场，必须引入式 (3.1) 的修正奖励项恢复梯度场，并配合熵正则控制估计量方差。2024 年的 LLM on-policy 工作 [3]、[21]、[22] 沿用监督模仿学习视角，在自采样序列上直接做分布匹配，讨论散度方向与模式覆盖，但没有处理“蒸馏信号如何按回报/轨迹加权、是否构成合法策略梯度”的问题。2026 年 [11] 以公式驱动方式把反馈—更新拆成直接分布损失与 policy-gradient 式 log-ratio 两条路线，区分 temporal credit（teacher–student log-ratio 回报如何按 rollout 加权）与 vocabulary routing（负反馈压制某 token 后概率质量往哪搬），并给出 GAE-OPD、CR-OPD 等假设；这相当于把 DRL 侧的信用分配与 baseline 校正问题重新接回 LLM 蒸馏。需要强调：截至本次检索，该综述并未引用 [2]，两支的理论对接仍是表述上的同构，而非文献上的直接传承。

**DAgger 与 on-policy 蒸馏有血缘，但不是同一类方法。** [20] 的做法是迭代地在学习者当前策略访问的状态上请求专家标注、聚合数据集后再训练；它与 LLM on-policy 蒸馏共享同一个动机——消除训练-测试分布漂移，让监督落在学生实际会遇到的状态上。差别有两条：其一，DAgger 的专家是固定外部标注者，提供动作/标签，不构成可学习、可演化的 teacher，也没有分布级软标签迁移；其二，DAgger 的采样迭代聚合对应编码 S4，而 on-policy 蒸馏的学生自采样对应 S2，两者在 D2 轴上不同格。Guided-OPD [4] 明确继承了 DAgger 式“学生状态上标注”的血缘，但把固定专家换成可演化的 LLM teacher，并叠加 turn 级课程介入；它仍是蒸馏方法而非 DAgger 变体。

**压缩谱系是所有软标签谱系的公共母版，但其遗留也被逐支继承。** Hinton 温度与 dark knowledge 为策略蒸馏与序列蒸馏提供了 K1 软标签载体；但温度软化面向分类分布，迁移到自回归 next-token 分布与策略分布后，支撑集截断、温度调度、高熵 token 处理变成各支自己的问题。[29] 的熵感知方向切换、[22] 的 skew KL 与截断支撑集做法，都可视为对这一遗留问题在序列域的回应。

**在线互教向 DRL 与 LLM 的回传并不对称。** codistillation 与 DML 确立的“对等角色同步更新”范式，在 DRL 侧由 [7] 以 peer 共训 + 决策注意力的形式落地；在 LLM 侧，对称 peer 互教至今稀少，2026 年的多 teacher 工作 [16]、[34] 走的是专家混合（T5）或统一框架路线，teacher 多为冻结或专用专家，而非同时演化的 peer。工程侧 [23] 文档区分了 GKD 式直接反传与 PG 式把 $-\text{distill\_loss}$ 当 advantage 做裁剪重要性采样两条更新路径，是目前 DRL 优化回路与 LLM 蒸馏在实现层面最直接的接口；该证据等级为 C（框架文档），只支撑接口存在，不支撑路径优劣结论。

### 3.4 谱系记载中的口径差异

> 以下差异均依据题录核实结果；凡未取得原始全文处，本综述采用已核实口径，不指控任何二手来源的错误。

| 条目 | 旧口径/常见转引 | 题录核实结果 | 本综述处置 |
|---|---|---|---|
| ONE 作者归属 | 早期登记写法 [17]，部分转引作 Zhu et al. | 第一作者 Xu Lan，合著 Xiatian Zhu、Shaogang Gong；NeurIPS 2018，arXiv:1806.04606 | 引用编号 [17]；正文署名 Xu Lan et al. |
| KDCL 的 venue | 早期材料猜测 AAAI 2020 | 核实为 CVPR 2020；无 arXiv 预印本，CVF PDF 可核 | 引用编号 [18]；venue 写 CVPR 2020 |
| Buciluǎ 2006 第三作者 | 早期材料误作 “Erhan” | 核实为 Alexandru Niculescu-Mizil；KDD 2006, pp.535–541，DOI:10.1145/1150402.1150464 | 引用编号 [30]；作者列三人全名 |
| Hinton 2015 标识与作者顺序 | 部分引用仅写 “Hinton et al.”，未标 arXiv 号 | arXiv:1503.02531；作者顺序 Hinton, Vinyals, Dean；首报 NIPS 2014 Deep Learning Workshop，2015 年 arXiv 版 | 引用编号 [5]；引用处标注 arXiv:1503.02531 |
| RTPD 作者与键 | 早期占位写法 [6]，作者待核 | 核实 Yuxiang Sun、Pooyan Fazli；NeurIPS 2019 ML for Systems Workshop，arXiv:1912.12630 | 引用编号 [6]；早期别名不再使用 |

### 3.5 本章判断

证据最厚的是 **DRL 策略蒸馏的理论基准段**：[2] 为 A 级全文已读，变体方程、梯度向量场证明与网格世界实验可直接引用；[7] 同为 A 级全文已读，peer 共训结构与决策注意力机制可逐节评述。证据最薄的有两处：一是 **DRL 实时/集成蒸馏工程段**，[6]、[12]、[19] 均为 B/C 级，损失方向、连续控制结论与实验数字存在缺口；二是 **LLM agent 多轮蒸馏段**，[4]、[16] 等 2026 工作为摘要级，环境覆盖窄、增益数字未经跨基准复核。就两支对话而言：2024 年 GKD 把蒸馏重述为交互模仿学习，是 LLM 侧主动向 DRL 问题意识靠拢的起点，但并未引用 DRL 策略蒸馏文献；截至 2026-11，[10] 与 [11] 两篇 LLM 综述均未纳入 Rusu、Czarnecki、Sun & Fazli、Yu 2024 这一支，两支在综述层面仍未正式互引；真正的公式级接口出现在 2026 年公式驱动综述的 temporal credit 分解与 [23] 的 PG 式更新路径上，证据强度分别为 A（综述全文）与 C（框架文档），跨域传承链条尚待后续工作补全。

## 4 分类框架

### 4.0 章首导读

已有四篇对照综述对蒸馏的分类路径各不相同：视觉 KD 综述按知识类别与训练方案罗列方法 [8,9]，LLM on-policy 综述按反馈信号、teacher 可访问性与损失粒度组织对照表 [10,11]。两条脉络各成体系，却没有在同一套坐标下并置——同一标签（如“在线蒸馏”“多教师蒸馏”）在 DRL 侧与 LLM 侧指代不同的机制：前者约束 teacher 是否同步演化，后者约束监督状态是否来自学生自身。把方法压成一维列表，正是“同名异实”反复出现的根源。

本章把分类拆成五条可独立判定的轴：teacher–student 时序拓扑（D1）、轨迹与状态来源（D2）、知识载体（D3）、散度与优化目标（D4）、应用域（D5）。2.3 节 已给出 online × on-policy 的 2×2 判定表；本章不重复那一表的定义辨析，而是将其升级为完整的五维编码与两张二维矩阵：先在 4.1 固定逐维判定规则，再以 D1×D2（4.2）与 D3×D4（4.3）两张矩阵定位全部在册方法，4.4 给出可独立阅读的方法定位总表，4.5 提炼矩阵层面可读出的四个结构性结论，4.6 交代框架自身的局限。

### 4.1 五个维度与编码

每个方法在首次出现处标注定位码 `[T?/S?/K?/L?/A?]`。对在册方法 $i$，定位向量记为

$$
\mathbf{m}_i=(T_i,S_i,K_i,L_i,A_i), \tag{4.1}
$$

五维分别按下述可操作提问判定；编码枚举不得改名、不得增删。

**D1 teacher–student 时序拓扑**。核心提问：teacher 参数是否随 student 共同更新？teacher 角色由谁产生？`T0` 冻结静态 teacher：teacher 预先训练完成、参数全程静止，作为对照基线；`T1` 实时同步 teacher–student：teacher 仍在训练，与 student 处于同一优化阶段；`T2` 对称 peer 互教：多个 peer 互为 teacher，角色对等，含 codistillation、DML 与群体协同；`T3` EMA / lagged teacher：teacher 权重为 student 或 peer 权重的指数滑动平均，不独立接受任务梯度；`T4` on-the-fly ensemble 虚拟 teacher：由多分支或多成员 logits 即时聚合而成，无独立可区分专长的专家；`T5` 多 teacher 专家混合：存在两个及以上专长可区分的 teacher，按权重或路由混合；`T6` 按 turn / 课程门控的介入式 teacher：teacher 按轮次或课程条件介入、可退出；`T7` 自蒸馏退化情形：teacher 即 student 的副本或历史版本，不构成独立外部角色。边界情形：EMA teacher 随训练演化但不独立受梯度，单列 T3，不并入 T0 或 T1；兼具对等互教与即时聚合的方法，主码取角色关系更贴近的一维，另一维记副码（见 4.4）。

**D2 轨迹与状态来源**。核心提问：监督附着的样本由谁生成？被监督的状态/上下文分布等于谁的策略？`S0` 离线数据集：固定训练集合，与当前策略无关；`S1` teacher 生成的轨迹/状态；`S2` student 自身 on-policy rollout；`S3` teacher–student 序列级混合采样，即式 (2.17) 意义下的序列比例混合；`S4` DAgger 式迭代聚合：在 student 当前状态上回采专家标注，聚合进数据集再训练；`S5` stale checkpoint / 延迟 buffer：对端预测来自陈旧权重或异步延迟缓冲。边界情形：纯学生采样记 S2，序列级混合记 S3，不把混合样本称作纯 on-policy；热身—蒸馏两阶段方法按主阶段记主码，过渡阶段记副码。

**D3 知识载体**。核心提问：迁移的知识形态是什么？`K1` 动作分布 / next-token logits / soft label；`K2` Q 值、return、advantage；`K3` 隐层特征、attention map、embedding；`K4` 关系型 / contrastive 知识；`K5` 轨迹级行为序列（示范、经验回放）；`K6` 辅助信号（格式、工具调用约束、verifier 反馈）。同一方法同时迁移分布与特征时记复合码 `K1+K3`，不强行择一。

**D4 散度与优化目标**。核心提问：用什么准则匹配两侧分布？优化是否与任务/奖励回路联合？`L1` forward KL；`L2` reverse KL；`L3` JSD / generalized JSD；`L4` cross-entropy / MSE；`L5` top-k / 截断支撑集散度；`L6` 熵正则化；`L7` advantage 加权 / PPO 式裁剪重要性采样；`L8` 与 RL 奖励或任务损失联合优化。散度方向必须写清前后项，禁止只写“KL”（记号见 2.2 节）。

**D5 应用域**。`A1` Atari / 离散游戏；`A2` 连续控制 / 机器人；`A3` 多智能体 / 自博弈；`A4` LLM 压缩与指令微调；`A5` 工具调用 / 规划 / 多轮 agent；`A6` 部署受限场景（工业控制、无线资源调度、端侧）。跨域方法记复合域码。

### 4.2 矩阵一：D1 × D2（拓扑 × 采样来源）

下表 8 行对应 T0–T7，6 列对应 S0–S5；格内为“代表方法 key 年份”，无在册方法的格子显式记 `—`。格内条目只做定位，机制评述见 6.1 与 6.2。

| D1 ＼ D2 | S0 离线数据集 | S1 teacher 轨迹/状态 | S2 student on-policy rollout | S3 序列级混合 | S4 DAgger 式聚合 | S5 stale buffer |
|---|---|---|---|---|---|---|
| T0 冻结静态 | — | [5] 2015；[30] 2006；[31] 2014；[1] 2015；[26] 2016；[25] 2019；[28] 2023；[33] 2026（热身段） | [3] 2024；[21] 2024；[22] 2024；[29] 2026；[34] 2026；[35] 2026；[36] 2026；[37] 2026；[32] 2026；[23] 2025 | [3] 2024（副）；[22] 2024（副） | — | — |
| T1 实时同步 | — | [6] 2019；[1] 2015（T1 副注）；[2] 2019（变体） | [2] 2019（on-policy 变体） | — | — | — |
| T2 对称 peer | — | [18] 2020；[15] 2021 | [7] 2024 | [14] 2018 | — | [13] 2018 |
| T3 EMA/滞后 | — | [15] 2021（T3 副码） | [24] 2026 | — | — | — |
| T4 on-the-fly 集成 | — | [17] 2018；[18] 2020（T4 副码）；[15] 2021（T4 副码）；[12] 2020；[19] 2022 | — | — | — | — |
| T5 多教师专家混合 | — | — | [16] 2026；[34] 2026（T5 副码） | — | — | — |
| T6 turn/课程门控 | — | — | — | [4] 2026 | — | — |
| T7 自蒸馏退化 | — | — | [27] 2024 | — | — | — |

> 注：[20] 2011 为 S4 谱系源头（DAgger 迭代聚合），无 D1 拓扑码，不进入表内行位；[23] 另载异步/延迟 buffer 配方（S5 工程线索，证据 C 级），主码记 S2。

**各有方法格子的典型机制**：

- **T0×S1**：冻结 teacher 在自身行为分布上提供软标签或示范，student 单向拟合；是经典离线 KD 与策略蒸馏压缩的标准格位。
- **T0×S2**：teacher 参数静止，student 在自生成 rollout 上接受逐 token / 逐动作监督，核心动机是缓解 exposure bias；LLM on-policy 蒸馏主流集中于此格。
- **T0×S3**：在学生自采样序列与数据分布之间插值混合，teacher 监督同时落在两类状态上。
- **T1×S1**：teacher 与 student 同阶段共训，监督信号来自实时 teacher 的最新策略；已知问题是非平稳 teacher 带来的监督不稳定。
- **T1×S2**：实时 teacher 附着于学生自采状态的对照变体，理论上要求处理非平稳目标，在册证据仅来自理论基准的变体对照。
- **T2×S1**：对等 peer 群体在共享数据上互为软目标；集成软目标与对等互教常同时出现。
- **T2×S2**：多个 peer 在同一环境交互，监督附着于各 peer 自采轨迹；群体协同与环境共训结合。
- **T2×S3**：peer 间共享同批训练样本，对称 KL 相互约束；样本来源为共享数据集与 peer 输出的混合边界。
- **T2×S5**：codistillation 对端预测来自交换的陈旧 checkpoint，通信代价低但目标滞后。
- **T3×S1**：时序均值/EMA teacher 在共享样本上提供滞后软目标；常与 peer 结构叠加。
- **T3×S2**：滞后 teacher 附着于学生 rollout，按优势缺口路由 token 级监督。
- **T4×S1**：分支即时聚合或多成员集成构成虚拟 teacher，监督落在 teacher 侧访问过的状态上。
- **T5×S2**：多个专长可区分的专用 teacher 在学生 rollout 上按权重或路由混合监督。
- **T6×S3**：teacher 按 turn 课程介入，介入状态为 teacher/student 混合，随训练推进退出。
- **T7×S2**：无外部 teacher 分布监督，student 从自身历史版本或自博弈实例对弈中学习。

**空格读数**（空白/近空白格子直接对应研究空白）：

1. **S0 整列空白**：在册 OPD 方法不以固定离线数据集作为 teacher 侧生成源；离线压缩类工作的样本仍记 S1。数据集蒸馏、纯 SFT 式对照不在本框架内。
2. **T1×S2、T1×S3 近空白**：实时同步 teacher 与学生自采样（或混合采样）结合的方法未检索到直接证据；DRL 侧 T1 主码方法仅有一篇。
3. **T4×S2 空白**：on-the-fly 虚拟 teacher 与学生自采样 rollout 结合的格子无在册方法；集成教师当前只出现在 teacher 轨迹一侧。
4. **T5×S1 空白**：多专家 teacher 在 teacher 轨迹上监督的对照条目缺失，T5 现有方法全部落在 S2。
5. **T6×S1、T6×S2 空白**：turn 级门控仅见 S3 混合格；纯 teacher 轨迹或纯学生采样条件下的课程介入方法未见。
6. **S4 列除谱系源头外空白**：DAgger 式迭代聚合在 OPD 家族内无直接在册方法；现仅有 [20] 作为采样机制对照。
7. **T7×S1 空白**：自蒸馏退化拓扑与 teacher 轨迹结合的情形无在册方法；T7 现有方法只落在学生自采样一侧。

### 4.3 矩阵二：D3 × D4（知识载体 × 目标函数）

下表 6 行对应 K1–K6，8 列对应 L1–L8；格内规则同 4.2。

| D3 ＼ D4 | L1 FKL | L2 RKL | L3 JSD/广义 | L4 CE/MSE | L5 top-k 截断 | L6 熵正则 | L7 advantage 加权/裁剪 IS | L8 与 RL/任务联合 |
|---|---|---|---|---|---|---|---|---|
| K1 分布/logits | [5] 2015；[1] 2015；[14] 2018；[17] 2018；[13] 2018；[18] 2020；[15] 2021；[7] 2024；[3] 2024（主）；[29] 2026（副）；[36] 2026（副） | [21] 2024；[29] 2026（主）；[3] 2024（副）；[36] 2026（副） | [22] 2024；[3] 2024（副） | [30] 2006；[31] 2014；[15] 2021（副）；[7] 2024（副）；[19] 2022 | — | [2] 2019（变体） | [24] 2026；[32] 2026 | [33] 2026；[34] 2026；[35] 2026；[4] 2026；[16] 2026；[23] 2025；[3] 2024（副） |
| K2 Q/return/advantage | [2] 2019（变体） | — | — | [19] 2022 | — | [2] 2019（主，修正奖励/熵正则变体） | [2] 2019（变体）；[7] 2024（决策损失，回报加权） | — |
| K3 特征/attention/embedding | [15] 2021（副） | — | — | [25] 2019；[15] 2021（副）；[7] 2024（副） | — | — | — | — |
| K4 关系/contrastive | — | — | — | — | — | — | — | — |
| K5 轨迹级行为序列 | — | — | — | [26] 2016；[27] 2024；[20] 2011 | — | — | — | — |
| K6 辅助信号 | — | — | — | [28] 2023 | — | — | — | — |

**不对称读数**：其一，**K2（Q/advantage）与 L7（advantage 加权 / PPO 式裁剪 IS）的交叉格在 LLM 侧几乎空白，在 DRL 侧集中于 [2] 的理论变体与 [7] 的决策损失**；LLM 侧的 L7 条目（[24]、[32]）载体仍是 K1 token 分布，按优势缺口路由或裁剪，并未把 Q/advantage 本身作为迁移对象。其二，**K4 整行空白**：在册方法未见以关系型/对比知识为显式载体的蒸馏。其三，**L5 整列空白**：top-k / 截断支撑集散度在注册表内无对应方法条目；该类散度在综述线索中被提及 [11]，但未取得可核实题录，按反造假红线不入格。其四，K3 特征对齐只出现在 L1/L4 拟合类目标下，未见与 L7/L8 联合回路结合。

### 4.4 方法定位总表

下表把 第 4.4 节定位表 的定位码整理为可独立阅读的总表；冲突码按“主码加粗、副码括注”表示，判定理由要点保留 综述口径。证据等级沿用 证据分级：A 全文已读，B 摘要/题录级，C 框架文档。

| key | 年份 | T | S | K | L | A | 一句话机制 | 等级 |
|---|---|---|---|---|---|---|---|---|
| [5] | 2015 | **T0** | **S1** | **K1** | **L1** | A4 | 预训练大模型软标签经温度软化后压缩给小 student，离线对照基线 | B |
| [30] | 2006 | **T0** | **S1** | **K1** | **L4** | A6 | 大型 ensemble 打标后离线压缩为小网络，无温度软标签概念 | B |
| [31] | 2014 | **T0** | **S1** | **K1** | **L4** | A4 | 深网输出软模仿给浅层全连接网，无在线/自采样成分 | B |
| [1] | 2015 | **T0**（T1 副注） | **S1** | **K1** | **L1** | A1 | 大 DQN teacher 蒸馏入小策略；训练中曾在线跟踪 Q-learning 策略，时序介于冻结与同步之间 | B |
| [14] | 2018 | **T2** | **S3** | **K1** | **L1** | A4 | 多 peer 互为 teacher，对称 KL 互教；状态为共享数据集与 peer 输出的混合边界 | B |
| [17] | 2018 | **T4** | **S1** | **K1** | **L1** | A4 | 单网络多分支即时聚合 native ensemble 虚拟 teacher，无独立 peer 互教 | B |
| [13] | 2018 | **T2** | **S5** | **K1** | **L1** | A6 | 并行同构模型互教，交换陈旧 checkpoint 预测，支撑分布式训练 | B |
| [18] | 2020 | **T2**（T4 副码） | **S1** | **K1** | **L1** | A4 | 各 DNN 对等协同，集成预测加输入扰动构造软目标 | B |
| [15] | 2021 | **T2**（T3、T4 副码） | **S1** | **K1+K3** | **L1+L4** | A4 | 多分支 peer 协作，特征拼装 ensemble teacher 与时序均值 mean teacher 叠加 | B |
| [2] | 2019 | **T0/T1** 多变体 | **S1/S2** | **K1+K2** | **L6**（L1/L4 变体） | A1/A2 | 理论-经验基准：系统比较 policy distillation 变体，指出朴素 on-policy 更新非梯度向量场，需修正奖励项 | A |
| [12] | 2020 | **T4** | **S1** | **K1** | 未核实 | A1 | 该文以 ensemble 集成监督缓解实时 teacher 的不稳定性、监督紧凑 student；其损失方向（是否 reverse KL）在可取得的原文中未获证实，本文不作归属断言 | B |
| [6] | 2019 | **T1** | **S1** | **K1** | 未核实 | A1 | teacher 训练与 student 蒸馏同步，最新策略实时转移；D4 摘要未细化 | B |
| [19] | 2022 | **T4** | **S1** | **K1+K2** | **L4**（待复核） | A1/A2 | EPD 集成 teacher；DPD 变体缓解数据分布失配；IEEE 全文未取得 | C/B |
| [7] | 2024 | **T2** | **S2** | **K1+K3** | **L1+L4** | A1 | 实验中 3 条 peer policy 同环境共训，Decision-Attention 差异化组员权重，无预训练 teacher | A |
| [3] | 2024 | **T0** | **S2**（S3 副码） | **K1** | **L1**（L2/L3 副码，L8 副码） | A4 | 冻结 white-box teacher 在学生自生成序列上逐 token 监督；自生成序列与数据集序列按 $\lambda$ 做序列级混合；可接 RL 微调 | B |
| [21] | 2024 | **T0** | **S2** | **K1** | **L2** | A4 | reverse KL 模式寻求式 on-policy 蒸馏，学生自采样 | B |
| [22] | 2024 | **T0** | **S2/S3** | **K1** | **L3** | A4 | skew KL（广义 JSD 族）加自适应 off-policy 混合 | B |
| [29] | 2026 | **T0** | **S2** | **K1** | **L2**（L1 副码） | A4 | 按 teacher 熵在 RKL 与 FKL 间自适应切换，高熵 token 保留低 FKL | B |
| [26] | 2016 | **T0** | **S1** | **K5** | **L4** | A4 | NMT teacher 序列级示范蒸馏，离线 teacher-forced，exposure bias 未处理 | B |
| [25] | 2019 | **T0** | **S1** | **K1+K3** | **L4** | A4 | BERT 预训练阶段蒸馏，MLM 损失加表示余弦对齐 | B |
| [28] | 2023 | **T0** | **S1** | **K6+K1** | **L4** | A4 | LLM teacher 抽 rationale 作为辅助信号监督小 student，测试时无需 LLM | B |
| [27] | 2024 | **T7** | **S2** | **K5** | **L4**（DPO 式） | A4 | SFT 起步后模型与自身历史实例对弈，无外部 teacher 分布监督 | B |
| [33] | 2026 | **T0** | **S1→S2** | **K1** | **L8** | A4 | 先 teacher CoT LoRA 热身，再转入 on-policy 蒸馏；与任务训练联合 | B |
| [34] | 2026 | **T0**（T5 副码） | **S2** | **K1** | **L8** | A4/A5 | 双视角统一框架：学生视角数据平衡，教师视角 outcome-guided margin 校准 | B |
| [24] | 2026 | **T3** | **S2** | **K1** | **L7** | A4/A5 | 特权 dual teacher / 自 teacher 双路，advantage gap 路由 token 监督 | B |
| [35] | 2026 | **T0** | **S2** | **K1** | **L8** | A4 | KL 约束 RL 形式化，奖励缩放；reference model 可替换，专家合并入原 student | B |
| [36] | 2026 | **T0** | **S2** | **K1** | **L1/L2** 目标重构 | A4 | logit 空间几何桥接中间目标，低置信 token 抑制有害梯度 | B |
| [4] | 2026 | **T6** | **S3** | **K1** | **L8** | A5 | 多轮 agent 中 teacher 按 turn 介入、课程退出，缓解跨轮误差累积 | B |
| [16] | 2026 | **T5** | **S2** | **K1** | **L8** | A5/A4 | 两阶段 Specialize-and-Merge：多 reward 专用 teacher 合并入单一 student | B |
| [37] | 2026 | **T0**（对照设定） | **S2** | **K1** | 诊断性（非新目标） | A4 | 受控 token 翻转度量 teacher 纠错增益，分析论文无新优化目标 | B |
| [32] | 2026 | **T0**（对照设定） | **S2** | **K1** | **L7** | A4 | 病理分析：ST Mismatch、Length Exploitation；裁剪/log 压缩作轻量正则 | B |
| [20] | 2011 | —（S4 谱系源头） | **S4** | **K5** | **L4** | A2/A5 | 学习者策略与专家迭代聚合数据集，DAgger 归约；无分布级软监督，不入 OPD 拓扑码 | B |
| [23] | 2025 | **T0**（teacher serving） | **S2**（另载异步 buffer） | **K1** | **L8** | A4 | 框架两路径：GKD 式直接反传；PG 式把 $-\text{distill\_loss}$ 作 advantage 裁剪 IS | C |

### 4.5 用矩阵能读出的四个结论

**结论一：DRL 侧集中在 T1/T2 × S1，LLM 侧集中在 T0 × S2，两条支在矩阵上几乎不重叠。** 矩阵一中，A1/A2 条目落在 T1×S1（[6]、czarnecki2019 变体）、T2×S1（[18]、[15] 视觉邻近格）与 T2×S2（[7]）；而 A4/A5 条目除热身段外几乎全部落在 T0×S2（[3]、[21]、[22] 等）。两支共享的格位只有 T0×S1 这一离线压缩对照区；在“同步演化”与“自采样监督”的交叉区域两侧各自成簇，未见同一格位内 DRL 与 LLM 方法互证。需要强调：这一不重叠是**在册文献覆盖的结构性事实**，不代表机制上不可互通；现有综述亦未提供跨支对照实验 [10,9]。

**结论二：T6（turn 级门控）与 S4（DAgger 式聚合）是当前最稀疏的行与列。** T6 整行仅 [4] 一篇，且落在 S3 混合格；S4 列除谱系源头 [20] 外无在册 OPD 方法。对照 4.2 空格读数，T6×S1、T6×S2 与 S4 与各拓扑的交叉均空白。综述层面的条件性判断：稀疏首先反映检索覆盖偏向——2026 年 agent 方向新工作题录尚未逐条核实（未核实题录清单）；在补检完成前，不能把“稀疏”直接解读为“机制不可行”，但可以确认：截至本综述基准日，门控介入与迭代聚合两条路线均缺乏可比较的方法族。

**结论三：K3（特征/attention）在 DRL/视觉侧有、在 LLM 侧被 token 级 logits 挤压。** 矩阵二中 K3 行的在册条目为 [15]、[25]、[7]，载体均为隐层特征或中间层对齐，目标限于 L1/L4 拟合；LLM on-policy 主流条目（K1 行）全部以 next-token 分布为迁移对象，未见显式的隐层/attention 对齐作为主载体。条件性判断：这一格局部分源于 LLM 蒸馏评测以生成质量与校准为主，特征对齐的收益缺少可比基准；不能据此断言特征对齐在 LLM 侧无效，只能说在册证据尚未覆盖该格。

**结论四：L8（与 RL 联合）在 2024 年后成为主流，直接原因是监督可用性，而非理论优越性。** 矩阵二 L8 列的在册条目集中在 2024–2026 年（[33]、[34]、[35]、[4]、[16]、[23]，以及 [3] 的副码），载体几乎全为 K1；这些方法把蒸馏损失与任务奖励/RL 回路写进同一目标，工程上依托可验证奖励或 outcome 信号提供稠密监督。综述层面判断：L8 流行的可核实动机是学生在自采样 rollout 上需要任务信号约束，纯分布匹配在长序列与多轮 agent 场景下监督稀疏；理论层面“蒸馏 + RL 联合”的收敛与偏差边界，在册证据多为摘要级（B 级），尚不足以支持 L8 相对纯蒸馏存在理论优势的断言。

### 4.6 本章判断

**编码是否互斥？** 五维在设计上要求每维择一主码，但在册方法普遍带复合码：载体复合（K1+K3）、目标复合（L1+L4）、拓扑副码（T2/T4 叠加）。本章的处理是“主码入格、副码括注”，矩阵只在主码格位计数，避免一个方法在同一轴重复占位；代价是矩阵格子的计数不等同于方法总数，4.4 总表为准。**混合码怎么处理？** 当方法在两个拓扑间摇摆（如 [1] 介于 T0 与 T1），按定位判定理由取时序关系更贴近的一维为主码，另一维注明过渡性质；理论基准类方法（[2]）覆盖多变体，编码按变体集合标注，不绑定单一格位。**证据强度**：总表 33 条中 A 级 2 条、C 级 1 条，其余为 B 级摘要/题录；矩阵中的“空白”首先是在册证据空白，不等于领域空白。视觉 OKD 转引数字与 2026 年 arXiv 条目结论待全文复核（证据缺口清单）；本章结论均限于在册文献，跨支比较留给第 7 章。

---

## 5 基干论文深度评述

### 5.0 章首导读

本章沿谱系选取八篇基干论文，按"静态离线蒸馏 → DRL 策略压缩 → 在线同步互教"的顺序排列：5.1 是经典离线 KD 的源头锚点；5.2 把蒸馏从分类迁入序贯决策，是 DRL 策略蒸馏的起点；5.3–5.7 依次给出分布式 codistillation、peer 互教、on-the-fly 虚拟 teacher、集成软目标与双 teacher 复合结构四条在线互教脉络；5.8 再把 peer 共训范式带回 DRL，构成前半章闭环。每篇卡片按十要素固定结构展开：先交代动机与角色，再写清样本来源、知识载体、损失形式，随后是结论、基准结果与优缺点评述，最后收束到后续影响；卡片末尾的五维定位码对应第 4 章分类框架。需提醒读者：本章数字均来自各自论文原文或摘要，不同论文的游戏、数据集与评测设置互不相同，不得横向排名。

### 5.1 Hinton 等 2015：Distilling the Knowledge in a Neural Network（[5]）

#### 问题动机

大型模型或集成虽然精度高，但推理时成本与内存难以部署；作者提出把已训练大模型（或集成）的行为压缩到一个小 student 中，同时保留其泛化能力。这一工作奠定了"蒸馏"一词在现代神经网络语境下的含义：迁移对象不是硬标签，而是 teacher 在各类别间的相对判断 [5]。

#### 结构与角色

teacher 为预先训练完成的大模型或专家集成，student 为同任务上的小模型；二者参数在蒸馏阶段互不更新，teacher 全程静止。按 D1 编码属 T0（冻结静态 teacher），是后续所有在线方法的对照基线，本身不属于 OPD。

#### 状态与样本来源

监督样本来自固定训练集或 teacher 行为分布，不依赖 student 当前策略采样，属 S1；对序贯决策而言即 teacher 轨迹一侧。证据等级 B：本卡依据摘要与 workshop 文本级材料，未逐节核对全文表格。

#### 知识载体

K1：teacher 在 softmax 上的类别后验分布，即携带"类间相对相似度"的软标签（dark knowledge），而非 one-hot 硬标签。

#### 损失与优化目标

设 teacher logits 为 $z_\phi$，温度 $T$ 下的软化分布为

$$
q_i^{T}=\frac{\exp(z_{\phi,i}/T)}{\sum_j\exp(z_{\phi,j}/T)},\tag{5.1}
$$

student 以同类温度软化自身输出 $p_\theta^T$，蒸馏项为二者间的交叉熵/KL 匹配，再与硬标签任务损失加权组合：

$$
L=L_{\mathrm{task}}+\gamma L_{\mathrm{KD}},\qquad L_{\mathrm{KD}}=H(q_\phi^{T},p_\theta^{T}).\tag{5.2}
$$

$T>1$ 时分布被平滑，次要类别的概率质量得以暴露；$T\to 0$ 退化为硬标签。D4 主码 L1（KL 族；原文散度前后项方向按其实现，见 2.2.2 节），实践中常以交叉熵实现。

#### 理论或经验结论

评述层面：软标签之所以有效，是因为它把 teacher 对错误类别的相对置信度一并传给 student，这一信息量超出标签本身；温度是暴露类间相似度的关键旋钮。原文在 MNIST 上观察到小模型经蒸馏取得意外结果，在商用语音声学模型上由集成蒸馏获得显著提升（百分数摘要未给出，不填充）。这是经验性主张，并非收敛性证明。

#### 基准与主要结果

MNIST 手写数字分类；工业级语音声学模型。摘要级证据：蒸馏后的小模型在两类任务上均保持或接近大模型/集成水平；具体精度数字未在摘要中列出，本卡不作引用。

#### 优点

范式极简、角色清晰，soft label + 温度的形式被后续几乎所有 KD 工作复用；teacher 与 student 可异构，压缩目标明确，工程门槛低。

#### 缺陷与未解决问题

评述：两阶段流水线要求 teacher 先收敛，训练链路长；teacher 一旦过拟合，软标签会把噪声一并迁移；论文未分析蒸馏在何种容量差距、温度区间下成立，也未涉及策略轨迹或自采样状态。离线两阶段的结构性约束，正是后续在线蒸馏要解除的对象。

#### 后续影响

作为 KD 谱系总源头，直接引出 Buciluǎ 式模型压缩、序列蒸馏与后续在线互教各分支；5.2 的策略蒸馏在形式上把本节的分类软标签换成动作分布，5.3–5.7 的在线方法则在时序拓扑上取代本节的冻结 teacher 设定。

分类定位：[T0/S1/K1/L1/A4]

### 5.2 Rusu 等 2015：Policy Distillation（[1]）

#### 问题动机

DQN 等深度强化学习模型参数大、样本效率低，作者询问能否把一个训练好的 RL 策略压缩为更小策略，并进一步把多个任务的策略合并进单一网络。该工作首次把 Hinton 式蒸馏明确迁入序贯决策，对象是策略 $\pi_\theta(a\mid s)$ 而非分类后验 [1]。

#### 结构与角色

teacher 为已训练的大 DQN 策略，student 为同环境、同动作空间的小策略；主码 T0（teacher 先训练完成再压缩），但原文自述蒸馏在 Q-learning 训练过程中实时跟踪演化中的策略，构成 T1 性质的副注。论文包含四个并列贡献：①单任务策略压缩；②极端容量压缩；③多任务策略合并；④训练过程中的 online distillation。

#### 状态与样本来源

关键事实：原文明确写出"in this work the trajectories are entirely produced by the teacher policy"，轨迹完全由 teacher 策略产生，student 在 teacher 访问过的状态上被模仿。这与 DAgger 在 student 当前状态上迭代收集专家标注（S4）形成对照；因此该工作是 2.3.2 节的 2×2 判定表中 **online × off-policy** 一格的原始出处：时序上可与训练同步，监督状态却来自 teacher 一侧（S1），并非学生自采样。

#### 知识载体

K1：动作分布/策略输出；对比实验中亦涉及 Q 值拟合（K2 线索），主线仍是动作后验。

#### 损失与优化目标

在四个 Atari 游戏上比较三种拟合准则：KL 散度、均方误差（MSE）与负对数似然（NLL）。同架构下以 %DQN 分数计：Breakout 为 DQN 303.9 / MSE 102.9（33.9%）/ NLL 235.9（77.6%）/ KL 287.8（94.7%）；Freeway 25.8 / 25.7 / 26.2 / 26.7；Pong 16.2 / 15.3 / 15.4 / 16.3；Q*bert 4589.8 / 5607.3 / 6773.5 / 7112.8（155.0%）。结论是 KL 总体最优，MSE 最差，NLL 会放大 teacher 噪声。温度方面，策略蒸馏与分类蒸馏相反：原文明确"low temperature $\tau=0.01$ is best suited"（原文用 $\tau$ 记温度，按本综述记号即 $T=0.01$），需要更尖锐而非更平滑的动作分布。

#### 理论或经验结论

评述：为何 RL 需要更尖锐的分布？分类蒸馏要暴露类间相似度，$T>1$ 平滑分布；而策略的功能是在动作间做出抉择，softmax 过软会把探索性的次优动作概率抬高，模仿信号与奖励最大化的决策目标相冲突，因此低温度保留动作偏好的峰度。损失对比的机理是：Q 值差异本身量级小，MSE 对小差异赋予低权重而吞掉关键信号；NLL 以 teacher 概率为权重，teacher 高熵处的噪声被放大；KL 在分布层面对齐，最契合策略匹配。这些是论文给出的经验解释，理论边界未展开。

#### 基准与主要结果

Atari 2600 / DQN。压缩档学生参数为 teacher 的 25%、7%、4%：4 倍更小的 Dist-KL-net1（42.8 万参数）反超 DQN；约 1/15 参数时与 teacher 持平；最小档（6.2 万参数）达 teacher 水平的 84%。多任务侧：3 游戏蒸馏的 Multi-Dist-KL 达单任务 teacher 的 116.9%（Multi-Dist-NLL 105.1%），而联合训练的 Multi-DQN 仅 83.5%；10 游戏单网几何均值 89.3%，其中 Q*bert 132.9%、Seaquest 154.7%，Space Invaders 仅 31.8%，任务间干扰仍然存在。评测采用人类专家起始状态（Nair et al. 2015 起点评测），与 null-op 起始分数不可直接比较。证据等级 A：全文（arXiv HTML/PDF）已读，数字来自原文 Table 1 与实验章节。

#### 优点

确立策略蒸馏的基本形式；证明小容量策略可由大策略迁移得到，并显示蒸馏优于联合训练的多任务网络；在线跟踪的设定为后续实时策略蒸馏留下接口。

#### 缺陷与未解决问题

评述：轨迹全部来自 teacher，student 无法修正 teacher 的分布覆盖缺口，exposure bias 被继承；多任务结果高度依赖任务亲和度，干扰大的游戏增益微弱；三种损失的对比只在四个离散游戏上展开，连续控制证据缺失；online 跟踪时 teacher 仍在演化，非平稳监督的稳定性问题论文未作分析。

#### 后续影响

直接引出 Czarnecki 等对策略蒸馏变体的理论清算、Sun & Fazli 的实时/集成策略蒸馏，以及 5.8 把 peer 共训带回 DRL 的工作；其"teacher 轨迹监督"定位也界定了 online 与 on-policy 两条轴线分离的早期坐标。

分类定位：[T0（副 T1）/S1/K1/L1/A1]

### 5.3 Anil 等 2018：Large Scale Distributed Neural Network Training through Online Distillation（[13]）

#### 问题动机

工业级大模型训练中，数据并行 SGD 随 worker 数增加迅速进入收益递减区，异步 SGD 又受陈旧梯度干扰；作者希望找到一种比梯度通信更延迟容忍的并行协作方式，把蒸馏从两阶段流水线改为训练过程中的在线互教，即 codistillation [13]。

#### 结构与角色

$n$ 份同构模型在不相交数据子集上并行训练，角色对称、互为 teacher/student，属 T2；每一份的损失中加入对齐其余模型平均预测的项。这不是"大 teacher 带小 student"的压缩设定，而是分布式训练算法。

#### 状态与样本来源

各模型读本地数据子集；对端预测来自彼此的陈旧 checkpoint，而非当前同步权重，来源主码 S5（stale checkpoint / 延迟 buffer）。算法先经过一段 burn-in 纯任务训练，再开启蒸馏项以维持模型多样性。

#### 知识载体

K1：对端模型在当前 batch 上的类别/词表预测分布；仅提取输出预测，不交换隐层特征。

#### 损失与优化目标

第 $i$ 份模型的目标为任务损失 $\ell_{\mathrm{task}}$ 与互教项 $\psi$ 之和：

$$
L_i=\ell_{\mathrm{task}}(y,F(\theta_i,f))+\psi\!\left(\tfrac{1}{N-1}\sum_{j\neq i}F(\theta_j,f),F(\theta_i,f)\right),\tag{5.3}
$$

蒸馏项可取 logits 平方误差或预测分布间 KL，原文实现以 teacher 软目标作交叉熵（L1/L4 族）。关键工程机制是 checkpoint 交换：worker 偶尔落盘参数，他方载入最新可得 checkpoint 计算预测；异步情形可用上万步前的预测，大批次同步情形允许陈旧约 50 步（80 万样本）。

#### 理论或经验结论

评述：作者论证陈旧预测比陈旧梯度更可容忍——权值更新只改变少量样本上的预测，输出单元含义由损失与数据统一约束，不像梯度那样受权重置换、旋转等伪对称影响；预测对参数精度也不敏感，可用低精度存储。这是通信层面的经验判断，而非可证明的收敛性质。论文第二个主张是 codistillation 降低 prediction churn：两次重训模型预测之间的平均绝对差可比单模型降低约 35%，接近双模型集成而不增加部署成本。

#### 基准与主要结果

Criteo 点击率预测（4300 万样本）、ImageNet、Common Crawl 语言建模（约 $6\times10^{11}$ token，两层 1024 单元 LSTM）。Common Crawl 上同步 SGD 在 128 worker 后再无步数收益；两组各 128 GPU 的两路 codistillation 达到同等验证误差所需步数约为一半，且最终误差更低。ImageNet 上 codistillation（3000 步后开启）以 5250 步达到基线 7250 步的 75% 精度，7250 步时达 75.6%。证据等级 A：全文已读。

#### 优点

在 SGD 并行失效之后仍能利用额外算力；通信负载远低于每步交换全量梯度；流程对称、无需人工判定 teacher 何时停止训练；同时保留集成式的预测稳定性收益。

#### 缺陷与未解决问题

评述：互教信号依赖陈旧权重，通信陈旧性与模型多样性之间的平衡只给了经验区间；该任务不是策略蒸馏，没有奖励回路与轨迹来源分析；论文自陈相对调好的离线蒸馏，质量增益可能有限，真正价值在分布式训练与可复现性；成对以上的拓扑（环形、全连接）仅作展望，未验证。

#### 后续影响

与 5.4 的 DML 同属对称 peer 互教谱系，区别在一者面向分布式通信、一者面向视觉泛化；其"延迟容忍的预测通信"思路被后续异步/框架化 OPD 实现借鉴；陈旧 checkpoint 作为一类样本来源（S5）在分类框架中由该工作定型。

分类定位：[T2/S5/K1/L1/A6]

### 5.4 Zhang 等 2018：Deep Mutual Learning（[14]）

#### 问题动机

传统蒸馏假定存在一个预先强大、容量更大的 teacher；作者追问：若起点上全是未训练的简单学生，互教能否各自变好？DML 让一组 peer 在训练全过程中互为 teacher，以对称 KL 互相约束，省去静态大 teacher [14]。

#### 结构与角色

两个（后扩展到 $K$ 个）peer 网络对等协作，无外部 teacher，T2；可同构亦可异构（ResNet-32、MobileNet、WRN-28-10、InceptionV1 组合均测）。数据为共享训练集，样本来源按 记 S3（共享数据集边界）。

#### 状态与样本来源

各 peer 在同一 mini-batch 上计算预测，不引入独立 teacher 数据集，也无 student 自采样回路；监督附着于共享标注样本上的对端软预测。

#### 知识载体

K1：peer 的类别后验分布；论文不迁移中间层特征。

#### 损失与优化目标

双网络时，$\Theta_1$ 的目标为监督交叉熵加对 $\Theta_2$ 后验的 KL  mimicry 项：

$$
L_{\Theta_1}=L_{C_1}+D_{\mathrm{KL}}(\bm p_2\Vert\bm p_1),\qquad L_{\Theta_2}=L_{C_2}+D_{\mathrm{KL}}(\bm p_1\Vert\bm p_2).\tag{5.4}
$$

注意原文 KL 为 peer/teacher 项在前、被更新网络在后；扩展到 $K$ 个网络时，其余 $K-1$ 个 peer 各自作为教师，配 $1/(K-1)$ 系数：

$$
L_{\Theta_k}=L_{C_k}+\frac{1}{K-1}\sum_{l\neq k}D_{\mathrm{KL}}(\bm p_l\Vert\bm p_k).\tag{5.5}
$$

系数 $1/(K-1)$ 保证监督标签始终主导训练，避免 peer 间软目标压倒真标签。

#### 理论或经验结论

评述：容量相同的 peer 之间为何还能涨点？论文的解释是：监督损失把各网络拉向同一真标签，但不同初始条件下次要类别的概率估计各异；互教把群体对次要类别的估计聚合起来，抬高后验熵，引导网络落入更宽、更稳健的极小值。参数噪声扰动实验显示 DML 解的训练损失随扰动上升更缓，即极小值更宽；CIFAR-100 上 DML 模型平均熵 1.7099，独立训练仅 0.2602。反向证据同样来自原文：把其余 peer 平均成单一集成 teacher（DML_e）反而更差，因为平均使后验在真标签上更尖锐，丢掉了高熵次要概率这一教学信号。

#### 基准与主要结果

CIFAR-100 top-1 与 Market-1501 行人重识别 mAP/rank-1。CIFAR-100 双网络组合中各 peer 相对独立训练均为正增益：ResNet-32 对 68.99→71.19/70.75；WRN-28-10/MobileNet 组合 78.69/73.65→80.28/77.39；大网络对（WRN-28-10 互教）亦有 1.59/1.39 增益。Market-1501 无 ImageNet 预训练时 MobileNet+DML mAP 52.15、rank-1 76.90，预训练后 68.83/87.73。人数越多，单网均值越高、方差越小。证据等级 A：全文已读，数字来自原文 Table 2/3。

#### 优点

one-stage、无冻结大 teacher，流程对称；异构/同构 cohort 均适用；小容量网络受益更明显；cohort 整体还可直接作为集成部署。

#### 缺陷与未解决问题

评述：互教本身降低 peer 间多样性，存在同质化风险——若群体过早收敛到相似解，次要概率的互补信息耗尽，增益随之衰减；论文未给出多样性维持的量化准则；损失只在分类后验层面，无特征关系迁移；结论限于视觉识别域，RL 策略场景未触及。

#### 后续影响

奠定对称 peer 互教的形式化模板，5.6 的 KDCL、5.7 的 PCL 在协作目标上均与其对话；其"高熵次要概率是教学信号"的观察，也成为后续辨析集成 teacher 是否适宜作监督源的参照点。

分类定位：[T2/S3/K1/L1/A4]

### 5.5 Lan 等 2018：Knowledge Distillation by On-the-Fly Native Ensemble（[17]）

#### 问题动机

在线互教要么训练多个独立 peer（计算贵、需处理跨网络异步更新），要么缺少高容量 teacher。ONE 在单个多分支网络内即时构造 native ensemble teacher，one-stage 完成训练，测试时移除辅助分支而不增加推理成本 [17]。

#### 结构与角色

目标网络底层共享，加装 $m$ 个同配置辅助分支（各含独立残差块与分类器）；一个门控组件把 $(m+1)$ 个分支 logits 聚合为虚拟 teacher。分支与 teacher 在同一 batch 内同步更新，主码 T4（on-the-fly ensemble 虚拟 teacher），不存在独立 peer 互教。

#### 状态与样本来源

样本为共享标注训练集，分支与虚拟 teacher 读同一输入；teacher 由分支即时聚合而成，来源记 S1（teacher 侧构造的软目标）。

#### 知识载体

K1：分支与 teacher 的软化类别分布；门控以分支 logits 加权和形式组合：

$$
\bm z_e=\sum_{i=0}^{m}g_i\,\bm z_i,\tag{5.6}
$$

$g_i$ 为门控学出的分支重要度，而非等权平均。

#### 损失与优化目标

各分支与 teacher 各有一项交叉熵，分支再向 teacher 软分布做 KL 对齐，总损失

$$
\mathcal{L}=\sum_{i=0}^{m}\mathcal{L}_{\mathrm{ce}}^{i}+\mathcal{L}_{\mathrm{ce}}^{e}+T^{2}\mathcal{L}_{\mathrm{kl}},\qquad \tilde p_i=\mathrm{softmax}(\bm z_i/T),\ \tilde p_e=\mathrm{softmax}(\bm z_e/T),\tag{5.7}
$$

$T=3$，$T^2$ 系数补偿软目标梯度幅值的缩放。闭环中 teacher 也从蒸馏回传中受益。

#### 理论或经验结论

评述：消融显示去掉在线蒸馏后 ResNet-110 误差由 21.62% 升到 24.73%；去掉底层共享增加 83% 训练成本且误差上升 0.83%；去掉门控改用平均集成误差上升 0.64%，说明门控对分支多样性的利用有效。参数扰动实验中 ONE 找到的局部最优宽度优于 DML 与独立训练，这是泛化更好的解释性证据，而非定理。

#### 基准与主要结果

CIFAR-10/100、SVHN、ImageNet。CIFAR-100 top-1 误差：ResNet-32 31.18→26.61，ResNet-110 25.33→21.62；CIFAR-10 ResNet-32 6.93→5.99；SVHN ResNet-32 2.11→1.83；ImageNet ResNet-18 top-1 误差 30.48→29.45。对照离线 KD 与 DML，ONE 在误差与训练/测试 FLOPs 上均占优；分支数 1→5 时 ResNet-32 误差 31.18→26.52，增益递减。证据等级 A：全文已读，数字来自原文 Table 1/2/3/5/6。

#### 优点

单网络内完成，无跨网络异步编排；测试时辅助分支可摘除，零额外部署成本；门控聚合优于等权平均；对从小模型到大网络的多种骨干都有增益。

#### 缺陷与未解决问题

评述：虚拟 teacher 由同一 backbone 的分支拼装，容量受骨干上限约束，分支间共享底层导致多样性有限，门控并非高质量软目标的保证；增益主要在小模型上显著；方法绑定视觉分类结构，未涉及序贯决策；分支数、门控结构仍需经验设定。

#### 后续影响

确立"共享 backbone + 即时集成 teacher"这一在线蒸馏构件，5.6 的输入扰动软目标、5.7 的特征拼装 ensemble teacher 均在其基础上改造；其单模型多分支部署范式也被后续 OKDDip、FFL 等分支工作沿用。

分类定位：[T4/S1/K1/L1/A4]

### 5.6 Guo 等 2020：Online Knowledge Distillation via Collaborative Learning（[18]）

#### 问题动机

在线互教常假定 peer 容量相近；KDCL 面向容量差距显著的一组 DNN，把所有网络都视为"学生"，单阶段协同训练，并动态构造高质量软目标以同时增益强弱两端 [18]。

#### 结构与角色

多个异构子网络并行受训，对等协作，主码 T2；软目标由子网络输出在线集成构造，兼具 T4 性质。注意：该论文无 arXiv 预印本，本卡唯一来源为 CVPR OpenAccess 的 CVF PDF（证据等级 A，PDF 正文与表格已读；作者题名以 CVF 版为准），不编造 arXiv 号。

#### 状态与样本来源

同一原图经各自独立随机扰动（$h(x,\epsilon)$，$\epsilon$ 为随机种子）后送入各子网络；软目标在这些扰动视图间共享，以鼓励相似输入输出一致。样本来源记 S1（集成构造的 teacher 软目标）。

#### 知识载体

K1：子网络 logits/概率的集成软目标；无中间层特征损失。论文给出四种软目标构造：KDCL-Naive（取 CE 最小者的 logit）、KDCL-Linear（受约束凸优化求最优线性组合）、KDCL-MinLogit（按每行最小偏差元素拼装 logit，工程上无需额外优化）、KDCL-General（在留出验证子集上按误差协方差逆矩阵求加权平均，逐 epoch 更新权重）。

#### 损失与优化目标

多任务总损失为各子网络交叉熵加蒸馏 KL 项：

$$
L=\sum_{i=1}^{m}L_{\mathrm{CE}}^{i}+\gamma L_{\mathrm{KD}}^{i},\qquad L_{\mathrm{KD}}=\tfrac{1}{n}\sum_i T^{2}KL(p_i,q_i).\tag{5.8}
$$

#### 理论或经验结论

评述：作者先以 Table 1 论证 teacher 质量的影响——teacher 未训练好时软目标与真标签冲突，学生受损；因此软目标必须在线估计泛化质量而非简单平均。实验观察到 DML 在容量差距大时会用小模型的噪声预测拖累大模型；KDCL-Linear 与 MinLogit 质量持平且后者更省，KDCL-General 受权重估计不准与逐 epoch 更新所限反而较弱。扰动视图共享软目标带来数据域不变性增益。

#### 基准与主要结果

CIFAR-100、ImageNet-2012，并迁移到 MS COCO 检测；分割增益数字未取得。ImageNet：ResNet-50 与 MobileNetV2 经 KDCL 分别达 78.2% 与 74.0% top-1，较各自基线 +1.4%、+2.0%；Table 2 同协议下 ResNet-50/18：Naive 77.5/72.9，Linear 与 MinLogit 77.8/73.1，General 77.1/72.0；单网 ResNet-18 随子网络数 1→5 准确率 70.1/71.3/71.61/71.75/71.87，增益随数量递减；COCO 上 FPN 检测器 mAP +0.9%。数字均来自 CVF PDF 表格。

#### 优点

支持异构、容量差距大的 peer 协同；多种软目标构造可按工程成本取舍；扰动增强显式提升不变性；预训练表示可迁移到下游检测/分割。

#### 缺陷与未解决问题

评述：软目标质量依赖留出验证子集与扰动策略，General 权重估计粗疏；各网络预测独立，无特征层互补；结论限于视觉识别与迁移任务；四种构造的适用条件只给经验对比，缺少何时选择哪种集成方式的判据。

#### 后续影响

与 DML、ONE 并列构成视觉 OKD 主干谱系；"扰动视图 + 集成软目标"被后续协作式在线蒸馏继承；其容量差距场景的观察也提示：peer 互教的收益并不对称，强弱搭配时需专门处理噪声一方。

分类定位：[T2+T4/S1/K1/L1/A4]

### 5.7 Wu, Gong 2021：Peer Collaborative Learning（[15]）

#### 问题动机

既有在线蒸馏或互教但无高容量 teacher，或在线集成但忽视分支协作、logit 求和阻碍 teacher 进一步优化。PCL 把特征拼装的集成 teacher 与时序均值的 mean teacher 合入统一框架，同时利用在线集成与网络协作 [15]。

#### 结构与角色

$m=3$ 个分支 peer 共享底层、分离高层；两条协作线并行：peer ensemble teacher（T4，特征拼接 + 附加 FC 分类器）与 peer mean teacher（T3，各 peer 权重的时序滑动平均）。主码 T2，副码 T3/T4。

#### 状态与样本来源

同一输入被随机增强 $m$ 次，各 peer 喂不同扰动视图以提升多样性；软目标来自集成 teacher 与 mean teacher，来源记 S1。

#### 知识载体

K1（分支/teacher 软分布）叠加 K3（peer 中间层特征拼接进 ensemble teacher）。

#### 损失与优化目标

总损失由 peer 分类损失、teacher 分类损失、集成蒸馏损失与 mean 蒸馏损失构成：

$$
\mathcal{L}=\mathcal{L}_{\mathrm{ce}}^{p}+\mathcal{L}_{\mathrm{ce}}^{t}+\mathcal{L}_{pe}+\mathcal{L}_{pm}.\tag{5.9}
$$

mean teacher 按平滑系数逐步 EMA 聚合：

$$
\theta_{g}^{t}=\phi(g)\,\theta_{g-1}^{t}+(1-\phi(g))\,\theta_g,\quad \phi(g)=\min(1-1/g,\beta),\ \beta=0.999.\tag{5.10}
$$

$\mathcal{L}_{pe}$ 为 ensemble teacher 到各 peer 的 KL（配 ramp-up 权重 $\omega(e)$ 与 $T^2$）；$\mathcal{L}_{pm}$ 为各 peer 对其余 peer mean teacher 的对称 KL，系数 $1/(m-1)$。

#### 理论或经验结论

评述：集成 teacher 用特征拼接而非 logit 求和，使 teacher 可被进一步训练；mean teacher 借权重时序平均稳定软预测，缓解 peer 间训练误差累积。消融（ResNet-110/CIFAR-100）：骨干 23.79，加两项 CE 23.48，再加 $\mathcal{L}_{pe}$ 21.19，完整模型 20.02；以互教替代 mean 教师为 21.09，以传统半监督 mean model 替代为 26.80，说明两条线不可简单互换。分支方差分析显示早期保持较高多样性、后期随 mean 教师趋稳而收敛。

#### 基准与主要结果

CIFAR-10/100、ImageNet，骨干覆盖 ResNet、VGG、DenseNet、WRN、ResNeXt。CIFAR-100 top-1 误差：ResNet-32 28.72→25.86，ResNet-110 23.79→20.02；CIFAR-10 ResNet-32 6.74→5.67；ImageNet ResNet-18 30.49→29.58。部署时取单个 mean peer，参数量与骨干相同；PCL-E 集成部署在 CIFAR-100 ResNet-110 上 19.49 误差。证据等级 A：全文已读；早期文献表中曾转引的 ResNet110 准确率 76.21→79.98 为二手数字，本卡不采用，只引用原文误差率。

#### 优点

双 teacher 互补：高容量集成提供知识增益，时序均值提供稳定监督；多次输入增强显式维持 peer 多样性；部署无额外推理成本；跨多种骨干一致增益。

#### 缺陷与未解决问题

评述：双 teacher 结构复杂，$\alpha$（ramp-up 阈值）、$\beta$（EMA 系数）、蒸馏权重 $\gamma$、温度 $T$ 等超参依赖经验设定，文中 $\gamma$ 在 CIFAR 与 ImageNet 间取 1.0 与 0.1，迁移时需重调；特征拼接引入附加分类器，训练开销高于纯 logit 集成；mean teacher 与 ensemble teacher 的职责边界、二者权重配比缺少消融之外的理论说明；方法仍属视觉分类域，协作稳定性在非平稳策略环境中未检验。

#### 后续影响

代表了视觉 OKD 中集成 teacher 与互教协作合流的复合形态；其 EMA 稳定化思路与 5.8 DRL 共训中的非平稳监督问题直接相关，也为框架化在线蒸馏提供了"双监督源"的构件模板。

分类定位：[T2（副 T3/T4）/S1/K1+K3/L1+L4/A4]

### 5.8 Yu 等 2024：Online Policy Distillation with Decision-Attention（[7]）

#### 问题动机

策略蒸馏依赖预训练高性能 teacher，student 性能被 teacher 封顶；作者借鉴 OKD，让多条策略在同一环境中学习不同视角并互传知识，省去预训练 teacher。在无强 teacher 的群体共训中，群体派生目标的构造方式成为关键 [7]。

#### 结构与角色

$K=3$ 条 peer 策略（各含 CNN 特征提取器与线性输出层）同环境共训、同步更新，T2；无外部 teacher，亦无静态角色。PPO 情形 actor/critic 共享骨干，DQN 情形为 Q 网络。

#### 状态与样本来源

同一状态输入全部 peer，各策略在同一环境中交互产生 rollout；状态由群体 peer 共同访问，而非单一学生自采样。按定位边界记 S2（共享环境 on-policy 来源），第 6 章将在"学生自采样"与"群体共采"之间细化该格位。

#### 知识载体

K1（各策略动作期望回报/Q 值分布）叠加 K3（CNN 提取器末层中间特征）。

#### 损失与优化目标

Decision-Attention 以当前策略输出为 Query、其余 peer 输出为 Key/Value，为每条 peer 生成差异化组员权重：

$$
W_Q^{j}=\mathrm{softmax}\!\left(\frac{O_Q^{i}O_Q^{j\top}}{\sqrt{d_k}}\right)O_Q^{j},\qquad O_Q^{\mathrm{Tea}}=\sum_{i}^{K-1}W_Q^{i}O_Q^{i}.\tag{5.11}
$$

决策损失对齐加权期望回报（actor/DQN 用 KL，critic 用 MSE），特征损失对齐加权中间特征（MSE）；总损失

$$
L=L_{\mathrm{RL}}+L_{\mathrm{decision}}+L_{\mathrm{feature}}.\tag{5.12}
$$

#### 理论或经验结论

评述：朴素等权聚合为何导致学生同质化？各 peer 独立更新后决策本有差异，等权平均把所有组员压成同一目标，弱决策被反复回传，群体迅速趋同、多样性丧失。Decision-Attention 按查询—键匹配为每条策略生成各自的组员权重，保留决策差异，只吸收与自身当前判断相关的组员信息，从而缓解同质化。消融支持这一解释：去掉决策损失后 DQN SpaceInvader 奖励低 93.75%、PPO Breakout 低 66.67%；去掉特征损失低 6.90%/8.33%；注意力相对等权聚合在 PPO Breakout/BeamRider 高 35.42%/16.67%，DQN Breakout/SpaceInvader 高 26.53%/72.2%。

#### 基准与主要结果

Atari：PPO 在 BeamRider、Breakout，DQN 在 SpaceInvaders、Breakout。表 I（PPO）：Breakout 独立策略 442，实验中的 3 条在线策略 660/650/637（+49.3%/+47.1%/+44.1%）；BeamRider 4512→6768/7000/6688（+50.0%/+55.1%/+48.2%）。表 II（DQN）：SpaceInvader 2435→3161/3401/3039（+29.8%/+39.7%/+24.8%）；Breakout 430→620/610/590（+44.2%/+41.9%/+37.2%）。原文无跨游戏统一分数表，曲线为主。证据等级 A：全文已读；venue 为 IJCNN 2024（IEEE Xplore doc 10651412），arXiv 页 Comments 字段为空。

#### 优点

把 peer 共训范式引入 DRL，不依赖预训练 teacher；注意力加权显式利用策略间决策差异；决策与特征双信号；PPO、DQN 两类算法框架均接入。

#### 缺陷与未解决问题

评述：实验设定 peer 数为 3；群体规模上界与最优 peer 数未讨论；仅 Atari 离散游戏，连续控制、多智能体自博弈未验证；状态在共享环境产生，与单一学生自采样的边界未形式化；双损失权重设定与注意力稳定性缺少分析；报告增益基于少数游戏与有限曲线，方差与可复现性信息不足。

#### 后续影响

是 DRL 侧 T2 群体共训的代表工作，承接 5.2 的策略蒸馏与 5.3–5.7 的在线互教构件；其差异化聚合思路与 LLM/agent 侧多 teacher 加权混合形成跨域对照，留待后文与第 6 章比较。

分类定位：[T2/S2/K1+K3/L1+L4/A1]

**前半章过渡**。前半章沿四条线索推进：Hinton 的静态冻结 teacher（T0）确立软标签范式；Rusu 把蒸馏迁入 RL 但轨迹仍出自 teacher；Anil、Zhang 走向对称 peer 互教；Lan、Guo、Wu 在单/多模型内构造即时集成与复合 teacher；Yu 则把 peer 共训带回 DRL。由此积累的静态→同步→peer→集成线索，将在 5.9–5.16 各卡片展开：理论收敛修正、实时蒸馏、LLM on-policy 与 agent 场景。

### 5.9 Czarnecki 等 2019：Distilling Policy Distillation（[2]）

#### 问题动机
策略蒸馏在深度强化学习中被广泛使用，但实践中并存多种形式化变体，细微写法差别会实质性改变被优化的目标函数，文献缺乏统一对照。本文系统梳理 policy distillation 变体，比较各自的收敛保证、速度、teacher 强度依赖与价值信号使用方式，以理论命题配合网格世界实证检验 [2]。

#### 结构与角色
本文是理论—经验基准，不绑定单一 teacher–student 拓扑，对照七种变体：teacher distillation、on-policy distillation、on-policy distill+R（叠加环境奖励）、entropy regularised distillation、N-distill（带修正奖励项）、expected entropy regularised distillation（本文新提）、teacher V reward（TD+Vπ）；编码同时覆盖 T0 与 T1。

#### 状态与样本来源
变体间首要分野是状态来源：teacher 轨迹监督属 S1，student 自采轨迹监督属 S2。在 $\pi_\theta$ 轨迹上求期望的更新更贴近测试期学生自生成分布，训练—测试偏移更小；代价是目标分布随学生自身演化。

#### 知识载体
主要载体为动作分布/软标签（K1）；teacher V reward 一变体借用 teacher 的状态价值函数 $V_\pi$，属价值类载体（K2）。

#### 损失与优化目标
朴素 on-policy 1-step 蒸馏的更新方向写为

$$
g(\theta)=\mathbb{E}_{\pi_\theta}\!\left[\sum_{t}\nabla_{\theta}\ell\bigl(\pi(\tau_t)\Vert\pi_\theta(\tau_t)\bigr)\right], \tag{5.13}
$$

其中 $\ell$ 为交叉熵或散度。**理论要点**：梯度被置于与被求导变量相同的分布 $\pi_\theta$ 期望之下。Theorem 1 证明，若不存在常数 $\alpha_\tau$ 使 $\nabla_\theta\ell(\tau\mid\theta)=\alpha_\tau\nabla\pi_\theta(\tau)$ 几乎处处成立（价值函数与策略不满足 compatibility 条件），则 $g(\theta)$ 不是任何函数的梯度向量场，判据等价于梯度场 Jacobian 不对称；即更新不对应任何可优化势函数，叠加环境奖励后动力学可能循环震荡、永不收敛（文中给出两状态反例）。

Theorem 2 给出修正：在奖励回路中加入下一步蒸馏损失作为修正项

$$
\hat r_t=-\ell\bigl(\pi(\tau_{t+1})\Vert\pi_\theta(\tau_{t+1})\bigr), \tag{5.14}
$$

完整梯度场由两项期望构成：第一项即式 (5.13) 的 1-step on-policy 蒸馏，第二项 $\mathbb{E}_{\pi_\theta}[\nabla\log\pi_\theta(\tau)\,\ell(\tau\mid\theta)]$ 恰为以 $-\ell$ 充当奖励的标准 RL 目标；补上修正项后更新恢复为合法梯度向量场，可与奖励更新安全组合。

熵正则化路线上，expected entropy regularised distillation 在蒸馏目标中引入策略熵的期望正则项，在收敛保证与学习速度间折中。相对两个流行替代：显式 entropy bonus 只提高探索倾向，不修复式 (5.13) 非梯度场的结构问题；teacher V reward（TD+Vπ）借用 teacher 价值 bootstrap，更新不再优化真实回报，梯度场性质与固定点意义均不明确，仅在有限 MDP 命题下可证明学生期望价值不低于 teacher。

#### 理论或经验结论
评述性判断：本文持久价值在于把“在学生自采轨迹上做分布匹配”从经验直觉提升为可检验的收敛性问题——on-policy 蒸馏收益成立依赖收敛前提，实践中常靠学习率退火、早停掩盖不收敛迹象。收敛证据限于 tabular 策略、有限状态 episodic MDP 与强随机性保证（各动作概率非零、teacher 访问状态均被覆盖），未推广到大规模函数逼近与连续控制；实证为网格世界约 1000 次平均，非标准 Atari 基准，修正项在深度网络、长轨迹下是否收敛本文未给证据。

#### 基准与主要结果
理论命题（Theorem 1/2、Proposition 1、Proposition 3）加网格世界对照实验；全文未报告 Atari 量级任务分数，奖励曲线见原文图 2、图 5（A 级证据，全文已读）。

#### 优点
把分散的蒸馏变体纳入同一方程—性质对照表；首次形式化 on-policy 蒸馏的非梯度场问题并给出可恢复修正项；区分“分布匹配”“奖励优化”“价值 bootstrap”三类知识信号。

#### 缺陷与未解决问题
收敛定理建立在 tabular 与强随机性假设上，深度策略逼近下结论缺失；未讨论序列模型/LLM 语境；修正奖励项在高方差 RL 回路中的调参成本未评估；熵正则强度对保真度与探索性的权衡缺定量刻画。

#### 后续影响
本文是 DRL 侧策略蒸馏少有的理论基准，后续实时、集成蒸馏工作均需回应其稳定性批评；其“采样分布随策略演化”问题在 LLM on-policy 蒸馏中以 exposure bias 重现，两条谱系长期互引不足。

分类定位：[T0/T1/S1/S2/K1+K2/L6/A1/A2]

### 5.10 Sun & Fazli 2019：Real-time Policy Distillation（[6]）

#### 问题动机
既有深度 RL 策略蒸馏需先训练完成 teacher 再压缩学生，链路长、耗时长，效果受学生容量限制。本文提出 real-time policy distillation：teacher 训练与向 student 蒸馏同阶段同步推进，teacher 最新策略实时转移给学生，以缩短训练链路 [6]。

#### 结构与角色
拓扑为 T1（实时同步 teacher–student）：teacher 仍在训练，学生与 teacher 共享同一优化进程；不存在预训练冻结的静态 teacher。这是 2.3.2 节的 2×2 判定表中 **online × off-policy** 一格的代表方法——时序上在线，但监督附着于 teacher 侧产生的行为分布，相对学生当前策略属 off-policy。

#### 状态与样本来源
监督状态来自 teacher 最新策略访问的轨迹与状态（S1），而非学生自采 rollout；学生在 teacher 行为分布上被模仿，未形成自采样回路。

#### 知识载体
动作为离散游戏中的动作分布/软标签（K1）。蒸馏所用散度方向（交叉熵或 KL、forward/reverse）摘要未细化，证据缺口标注中标注为未核实，本卡片不把任一方向写成确定结论。

#### 损失与优化目标
按摘要，训练目标为让 student 拟合 teacher 实时策略输出；环境奖励回路与蒸馏信号如何组合，摘要未给出公式化描述，记为待全文复核项。

#### 理论或经验结论
评述性判断：该方法把“省时间”作为首要目标，代价是 teacher 目标分布全程非平稳——被模仿对象本身还在更新，监督信号随训练阶段漂移，学生在追赶移动目标。这是 Czarnecki 式稳定性批评在 T1 拓扑下的具体表现：实时 teacher 监督不稳定是该格位的核心已知问题，而非偶发工程现象。摘要未报告训练方差与 teacher 退化对学生的影响。

#### 基准与主要结果
基准为 Atari 2600；摘要报告：多数游戏达到 full distillation，压缩比最高可达约 1.7%；蒸馏时间缩短至原来一半甚至更少；极小学生模型可达到专家水平。以上均为摘要报告数字，分游戏分数与基线设置未核实。

#### 优点
消除“先训 teacher 再蒸馏”的串行等待，端到端 one-stage；为容量极受限的学生提供同步学习路径；在 Atari 离散域验证了实时迁移可行性。

#### 缺陷与未解决问题
目标非平稳带来的监督不稳定缺乏系统分析；监督来自 teacher 轨迹，学生训练—测试偏移未处理；证据为摘要级（B/abs），损失方向、方差与超参待全文复核；仅限 Atari 离散控制。

#### 后续影响
作为 T1 实时共训谱系的早期代表，与后续 ensemble teacher、peer 互教工作形成对照：后者试图用聚合或对等结构抑制实时监督波动。

分类定位：[T1/S1/K1/未核实/A1]

### 5.11 Sun & Fazli 2020：Ensemble Policy Distillation（[12]）

#### 问题动机
单一实时 teacher 的监督受自身训练波动影响，目标不稳。本文把多个 teacher（或多分支策略）输出实时聚合成集成虚拟 teacher，向单一紧凑学生迁移，以聚合平滑个体波动、提升泛化与稳健性 [12]。

#### 结构与角色
拓扑为 T4（on-the-fly ensemble 虚拟 teacher）：teacher 分布由多个成员策略输出即时聚合而成，学生单向接受集成软目标监督；成员不构成对称 peer 互教。

#### 状态与样本来源
监督样本来自集成 teacher 行为分布访问的状态（S1）；摘要未描述学生自采样或迭代聚合机制。

#### 知识载体
成员动作分布经聚合形成软标签（K1）。是否同时迁移价值/回报信号，摘要未说明。

#### 损失与优化目标
**证据标注：仅据会议 PDF 摘要，全文未读。** 该文以 ensemble 集成监督缓解实时 teacher 的不稳定性；其损失方向（是否 reverse KL）在可取得的原文中未获证实，本文不作归属断言；散度方向与聚合权重均标记未核实，D4 留空待核。

#### 理论或经验结论
评述性判断：集成聚合抑制单 teacher 波动的机制与视觉 OKD 侧 on-the-fly ensemble 同构（多分支 logits 实时平均），区别仅在成员是独立训练的 RL 策略而非共享 backbone。潜在问题是集成分布与学生策略间仍有失配，多成员在线带来额外推理成本；聚合是否以牺牲任务峰值换取稳健性，摘要层面无法评估。

#### 基准与主要结果
OpenAI Atari 环境、DQN 框架；摘要称学生接近 full distillation，部分任务超过 teacher，并报告泛化/稳健性提升；具体分数、压缩比与成员数量未核实。

#### 优点
用集成平滑实时监督波动；结构直观，可插接不同 RL 算法框架；目标为单一紧凑学生。

#### 缺陷与未解决问题
证据等级 B/abs，损失方向、聚合方式、实验数字均存缺口；多 teacher 在线成本未讨论；学生与集成分布间失配未处理；无连续控制证据。

#### 后续影响
与 5.10 同属 DRL 实时/集成蒸馏谱系，为 T4 拓扑在 RL 域的代表；2022 年后续工作尝试缓解其数据分布失配（见下条简评）。

分类定位：[T4/S1/K1/未核实/A1]

**简评：Sun & Zhang 2022，EPD/DPD 后续（[19]）**

该文为 2020 集成蒸馏的后续工作 [19]，题名为 *Ensemble Policy Distillation with Reduced Data Distribution Mismatch*，发表于 IJCNN 2022，无 arXiv 预印本，IEEE Xplore 条目与作者主页 CV 交叉核对，证据等级 C/B、仅摘要级。方法分两支：EPD 沿用 ensemble teacher 向紧凑学生蒸馏；DPD 针对 teacher 与学生行为分布失配做了缓解设计。设定为 DQN，覆盖 Atari 与连续控制两类环境。摘要称 EPD 学生在多个 Atari 任务上超过 teacher，DPD 同时改善 teacher 自身学习与学生蒸馏过程；分任务分数、损失形式（MSE/散度方向）与连续控制证据均未取得全文复核，本综述不引用其具体数值。从谱系位置看，该文回应了 5.10/5.11 留下的分布失配与稳定性问题，但因全文不可得，其缓解机制的边界与可迁移性只能记为研究线索。

### 5.12 Agarwal 等 2024：Generalized Knowledge Distillation（[3]）

#### 问题动机
自回归序列模型的传统 KD 在固定输出序列上训练学生，而推理时学生在自身生成的上下文上决策，训练与推理分布不一致，即 exposure bias。GKD 让学生在自生成序列上接受 teacher 反馈，把 KD 推广为“带交互专家的模仿学习”，并开放替代损失与 RL 微调回路 [3]。

#### 结构与角色
拓扑为 T0：强 white-box teacher 冻结，参数不随学生更新；学生为较小自回归模型。形式化上，KD 被重述为模仿学习问题：专家不在固定数据集上被查询，而在学生实际走到的状态上被即时查询并给出分布反馈；这与 DAgger 的“学习者状态上征求专家标注”同源，但 teacher 给概率分布级软监督而非硬动作标签 [20]。

#### 状态与样本来源
学生在自生成 rollout 上接受监督（S2），并与固定数据集按序列比例混合：

$$
L=(1-\lambda)\,\mathbb{E}_{x\sim\mathcal{D}}\!\left[D(p_\theta(\cdot\mid x)\,\Vert\,q_\phi(\cdot\mid x))\right]+\lambda\,\mathbb{E}_{x\sim p_\theta}\!\left[D(p_\theta(\cdot\mid x)\,\Vert\,q_\phi(\cdot\mid x))\right], \tag{5.15}
$$

$\lambda$ 为学生自生成序列占比（序列级混合系数）；$\lambda=1$ 退化为纯 on-policy，$\lambda=0$ 为纯固定数据。序列混合在第 2 章编码中记 S3。

#### 知识载体
next-token 概率分布与 soft label（K1），逐 token 监督。

#### 损失与优化目标
GKD 不固定单一散度，提供 forward KL、reverse KL 与 generalized JSD 三种可选目标。generalized JSD 在混合分布 $m=\beta p_\theta+(1-\beta)q_\phi$ 上两侧加权：

$$
D_{\mathrm{JSD},\beta}(p_\theta\Vert q_\phi)=\beta D_{\mathrm{KL}}(p_\theta\Vert m)+(1-\beta)D_{\mathrm{KL}}(q_\phi\Vert m), \tag{5.16}
$$

三者选择逻辑：FKL 在学生支撑上取期望，覆盖压力更强、偏 mode-covering；RKL 在 teacher 支撑上取期望，偏 mode-seeking；JSD 双侧对称、界更紧，在学生表达能力不足以复刻 teacher 全部分布时更稳健。蒸馏可与 RL 微调（RLHF 式回路）无缝结合，对应 L8：蒸馏损失作为稠密信号，与任务/奖励损失联合优化。

#### 理论或经验结论
评述性判断：GKD 的关键贡献是把“监督状态来自学生自身策略”确立为 LLM 蒸馏的一等设定，显著缓解训练—推理分布失配；替代损失的开放设计使散度方向可按任务与容量差调节。摘要层面可观察到：在 WMT en→de 消融中 generalized JSD（最优配置 JSD(0.1)）优于 FKL/RKL；on-policy 与混合序列在 WMT/XSum 观察上优于纯离线数据监督；跨任务普适性、具体数据集划分、各散度设置下的百分数与对照数字摘要未给出，按证据缺口清单禁止填充。

#### 基准与主要结果
摘要覆盖三类任务：摘要生成、翻译、算术推理，以及任务无关的指令微调蒸馏；模型规模与具体分数摘要未给出。

#### 优点
直接闭环训练—推理分布偏移；损失函数可插拔，兼顾覆盖与精确模仿；天然接入 RL 微调回路；作为 LLM on-policy 蒸馏基线被后续工作广泛对照。

#### 缺陷与未解决问题
teacher 虽冻结，但学生自采 rollout 采样成本高；容量差距过大时迁移边界受学生表达力限制；证据为摘要级，散度选择的任务条件结论待全文复核；混合系数 $\lambda$ 调度规则摘要未展开。

#### 后续影响
GKD 是 LLM OPD 谱系的锚点论文：MiniLLM 取 RKL、DistiLLM 取 skew KL 与自适应混合、EOPD 按熵自适应切换方向，均以其设定为对照；框架侧 OPD 实现沿用其“学生 rollout + teacher logprob”的直接反传路径。

分类定位：[T0/S2+S3/K1/L1/L2/L3/A4]

### 5.13 Gu 等 2024：MiniLLM（[21]）

#### 问题动机
已有 LLM 蒸馏要么面向白盒分类模型，要么模仿黑盒 API 输出；如何把白盒 LLM 的知识有效蒸馏进小模型仍欠探索。MiniLLM 的动机是为生成式语言模型设计适配的 on-policy 蒸馏目标：先替换散度方向，再推导对应的 on-policy 优化方法 [21]。

#### 结构与角色
拓扑 T0：white-box LLM teacher 冻结，蒸馏至 smaller language model；方法可跨 120M–13B 参数族扩展（据摘要）。

#### 状态与样本来源
学生在自身生成序列上接受监督（S2）；摘要所述 on-policy 优化即在学生 rollout 上估计目标散度。

#### 知识载体
next-token 分布（K1）。

#### 损失与优化目标
标准 KD 多用 forward KL；MiniLLM 改用 reverse KL：

$$
D_{\mathrm{KL}}(q_\phi\Vert p_\theta)=\sum_v q_\phi(v\mid c_t)\log\frac{q_\phi(v\mid c_t)}{p_\theta(v\mid c_t)}. \tag{5.17}
$$

摘要给出的理由是：生成模型语境下 RKL 可防止学生高估 teacher 分布的低概率区域；随后在该 RKL 目标上推导 on-policy 优化估计量。

#### 理论或经验结论
评述性判断：RKL 的 mode-seeking 性质是双刃剑。正向一面，它把优化集中在 teacher 高概率峰上，避免学生在 teacher 不看好的 token 上分配过多质量；代价一面，**mode-seeking 倾向压缩生成多样性**——teacher 支撑之外的合理备选不被鼓励，学生分布趋同于少数高峰。此外，在序列级对自采 rollout 估计 RKL 存在**方差问题**：长序列上逐 token 散度按轨迹聚合，单条 rollout 的随机性会被放大；摘要报告了质量、暴露偏差、校准与长文本表现的定性改善，但未给序列级方差的系统评估，该问题列为未解决项。

#### 基准与主要结果
指令跟随设定；摘要称学生生成更精确、整体质量更高、exposure bias 更低、校准更好、长文本生成更优；具体基准名、分数与对照模型摘要未给出。

#### 优点
散度方向选择与生成模型特性匹配；on-policy 估计缓解教师强制偏差；规模可扩展性有摘要证据。

#### 缺陷与未解决问题
多样性压缩风险缺乏量化；序列级估计方差与高方差轨迹处理未展开；证据为摘要级，RKL 相对 JSD/FKL 的任务边界结论待全文复核；长文本与指令跟随之外的领域（代码、数学推理）迁移表现摘要未覆盖。

#### 后续影响
MiniLLM 是 RKL 路线的代表，与 GKD 的 FKL/JSD 路线构成对照；其高熵 token 上 RKL 信号不稳的问题，直接引出后续熵感知自适应切换方向的工作（见 5.14 简评）。

分类定位：[T0/S2/K1/L2/A4]

### 5.14 Ko 等 2024：DistiLLM（[22]）

#### 问题动机
自回归 LLM 蒸馏缺乏标准化目标函数；同时，为缓解训练—推理失配而使用学生自生成输出，显著推高计算成本。DistiLLM 同时回应两点：提出新的散度损失，并设计自适应 off-policy 策略提升学生生成输出的利用效率 [22]。

#### 结构与角色
拓扑 T0：teacher → student；两组件为 skew KL 散度损失（附理论性质分析）与 adaptive off-policy 采样利用机制。

#### 状态与样本来源
基础设定仍使用学生自生成序列（S2），但自适应 off-policy 引入对输出的选择/混合机制，部分样本不严格来自当前学生策略；按第 2 章编码归 S2/S3 边界。

#### 知识载体
next-token 分布（K1）。

#### 损失与优化目标
损失为 skew KL，属 JSD/广义散度族（L3）；skew KL 通过两侧不对称加权在 FKL 的覆盖倾向与 RKL 的拟合倾向之间取折中，原文给出的理论性质摘要未展开细节。

#### 理论或经验结论
**on-policy 边界辨析**：方法名义上延续学生生成输出的 OPD 设定，但 adaptive off-policy 明确纳入 off-policy 样本以复用已有输出、降低重采样成本；按严格定义（监督状态分布等于 $\pi_\theta$）它已不是纯 on-policy，按宽松定义属混合采样谱。本综述编码为 S2/S3 边界。效率与分布纯度存在取舍：off-policy 复用减轻采样成本，却重新引入训练—推理偏移，偏移程度取决于混合比例；摘要未报告其对任务质量的影响幅度。

#### 基准与主要结果
指令跟随任务；摘要报告相对近期 KD 方法最高 4.3× 提速；任务分数、规模对照与效率基准设定未核实。

#### 优点
目标散度与采样利用两侧同时优化；skew KL 提供折中方向；工程效率收益明确（据摘要）。

#### 缺陷与未解决问题
自适应 off-policy 的 on-policy 归属需显式声明；效率对比的基线与算力设置待复核；证据为摘要级，skew KL 理论性质的实证支撑不足。

#### 后续影响
与 GKD、MiniLLM 并列 LLM 蒸馏早期三方对照；其“效率—纯度”权衡在后续框架实现中以采样缓存/异步 buffer 形式延续。

分类定位：[T0/S2/S3/K1/L3/A4]

**简评：Jin 等 2026，Entropy-Aware On-Policy Distillation（[29]）**

EOPD 针对 RKL 路线的已知缺陷展开（ICML 2026，arXiv:2603.07079，B/abs）。摘要指出：标准 on-policy 蒸馏多用 reverse KL，鼓励学生匹配 teacher 高置信预测；但其 mode-seeking 性质会压缩生成多样性，且当 teacher 分布熵高时学习信号不稳。方法核心是按 teacher 熵自适应切换：高熵 token 上在 RKL 目标中增补 forward KL，既在低熵处保留精确模仿，又在高熵处覆盖全部合理输出，在 mode-seeking 精度与 mode-covering 稳健性之间平衡，同时不牺牲 on-policy 训练效率。实验为六个数学推理基准，配对 Qwen3-0.6B/1.7B/4B-Base；摘要报告 Pass@8 相对基线 OPD 分别提升 +1.37 / +2.39 / +5.05，并维持 token 级熵、降低高熵 token 上的 FKL。局限：熵阈值 τ、top-k 选择构成额外超参；证据限于数学推理域；分基准数字与稳定性曲线未核实。该工作可视为对 MiniLLM RKL 路线缺陷的直接修补。

### 5.15 Li 等 2026：Guided-OPD 多轮 agent 蒸馏（[4]）

#### 问题动机
多轮 agent 需要规划、调用工具并与环境多轮交互，能力通常依赖大模型，推理成本高昂；OPD 向小学生迁移能力在该设定下有典型失效模式：学生小误差逐轮累积，把轨迹推出 teacher 熟悉的状态分布，恰在学生最需要指导的轮次，teacher 监督反而最不可靠 [4]。

#### 结构与角色
拓扑 T6：按 turn / 课程门控的介入式 teacher。设定为 Qwen3 学生蒸馏自 Qwen3-30B-A3B teacher；单个 rollout 内混合 teacher 生成轮次与 student 生成轮次，teacher 介入概率沿课程衰减至零。

#### 状态与样本来源
同一 rollout 内 teacher 轮与学生轮混合（S3）；早期轨迹被强引导保持在 teacher 分布附近，后期逐步退出、恢复纯学生自采的推理态。

#### 知识载体
逐 token 概率监督（K1）；agent 任务目标（任务成功、工具调用约束等）以联合回路形式进入优化，归 L8。

#### 损失与优化目标
摘要层面为 OPD 稠密 token 监督与任务目标联合；介入概率按课程调度：早期高介入保证轨迹不偏离，后期衰减以恢复推理时的纯 on-policy 条件。具体损失加权与衰减曲线公式摘要未给出。

#### 理论或经验结论
评述性判断：课程介入缓解跨轮误差累积的机制分两层。其一，轮次级混合使 teacher 在学生可能跑偏的早期轮次直接接管动作，避免错误进入后续上下文；其二，介入概率递减使学生在训练后段逐步独立，防止推理时对 teacher 轮次产生依赖。该思路与 DAgger 式迭代聚合相邻，但 teacher 给分布级软监督、退出条件由课程控制。**增益标注**：摘要报告在 ALFWorld、ScienceWorld、WebShop 三环境上，Score 平均相对 +21.1%、Success Rate +25.5%，相对 vanilla OPD；学生越小增益越大。这些是摘要报告的相对增益均值，分任务数字、学生规模与统计显著性未核实，不得跨基准排名。

#### 基准与主要结果
ALFWorld、ScienceWorld、WebShop；teacher 为 Qwen3-30B-A3B；上述相对增益来自摘要，细节待全文复核。

#### 优点
直接针对多轮误差累积与分布漂移这一 agent 特有失效模式；门控介入可解释、课程退出衔接推理设定；为 T6 拓扑在 A5 域提供早期代表。

#### 缺陷与未解决问题
介入概率课程调度需额外调参；退出后稳定性依赖衰减曲线；三环境之外泛化未证；证据为摘要级，跨轮信用分配机制未展开。

#### 后续影响
把 OPD 从单轮序列蒸馏推进到多轮 agent 蒸馏；按 证据缺口记录，agent 多轮蒸馏代表方法不足，turn 级门控、teacher handoff 与恢复仍是研究空白区。

分类定位：[T6/S3/K1/L8/A5]

### 5.16 Wang 等 2026：SMOPD 多奖励专家合并（[16]）

#### 问题动机
多奖励 RL 中，不同奖励粒度互相遮蔽。GDPO 已在聚合前对各奖励维度分别归一化，但摘要实验显示其仍难平衡粒度信号：稠密奖励给 0.1–1.0 细粒度打分，稀疏奖励只给 0/1 二元反馈；稀疏奖励信号不足，对应能力难以被强化。问题在于：如何在不牺牲稠密奖励已学能力的前提下增强稀疏奖励信号 [16]。

#### 结构与角色
拓扑 T5：多 teacher 专家混合。SMOPD 为 Specialize-and-Merge 两阶段方法。Stage1-Specialize：以奖励优先配置分别训练多个 reward-specialized teacher；Stage2-Merge：通过 online policy distillation 把各 teacher 专长合并进单一 student 策略，同时保持任务级优化平衡。

#### 状态与样本来源
Stage2 合并阶段在学生 rollout 上进行（S2）；多 teacher 输出在 token 级加权混合为学生监督目标。

#### 知识载体
next-token 分布（K1），多 teacher 加权聚合。

#### 损失与优化目标
蒸馏与多奖励 RL 目标联合优化（L8）；合并阶段在任务级平衡前提下迁移各专长。归一化与聚合公式摘要未展开。

#### 理论或经验结论
评述性判断：两阶段设计的动机是奖励冲突——把“一个策略同时拟合多个粒度冲突的奖励”拆成“先各专其长、再合并”，避免稀疏奖励被稠密奖励在同一标量化回路中淹没。代价明确：一是两阶段流水线长，专用 teacher 逐个训练成本高；二是合并阶段仍需处理专家间冲突（如 helpful 与 harmless），平衡依赖归一化与聚合权重，归一化不当时专长可能被稀释。

#### 基准与主要结果
两类多奖励设定：互补奖励与冲突奖励；backbone 规模 1.5B / 3B / 7B；摘要报告 SMOPD 在三个规模上均优于 GDPO；具体分数、对照设置与聚合权重未核实。

#### 优点
把奖励冲突显式拆解为专业化与合并两步；多 teacher 专长可分别强化再迁移；覆盖互补与冲突奖励结构。

#### 缺陷与未解决问题
teacher 训练成本与两阶段周期是部署负担；冲突奖励平衡依赖归一化设计；证据为摘要级，合并是否丢失专长、专家覆盖度待全文评估。

#### 后续影响
为 T5 多 teacher 专家混合在 LLM/agent 域提供代表，与 DRL/视觉侧集成 teacher 形成跨域对照；多奖励合并与 L8 联合优化的组合是后续 OPD+RL 工作的常见骨架。

分类定位：[T5/S2/K1/L8/A5/A4]

**简评：verl 框架 OPD 实现（[23]）**

本条为工程框架文档证据（等级 C，doc），只支撑“框架提供何种接口”，不支撑“哪条路径更优”。verl 文档把 OPD 描述为 on-policy RL 的状态对齐与 KD 稠密监督的组合：学生从自身策略采样 rollout，teacher 在学生生成状态上提供 next-token log-prob，学生在这些状态上匹配 teacher 分布。文档明确区分两条更新路径：其一为 GKD 式直接反传，对 distillation loss 直连梯度；其二为 PG OPD，把 reverse KL 的无偏估计取负作为奖励/优势，再走 PPO 式裁剪重要性采样更新；k1 单样本估计量需停梯度，否则 teacher logprob 被求导后信号消失。相关配置接口包括 `use_task_rewards`（是否叠加 PPO/GRPO 任务奖励损失，最终损失为 policy_loss + distillation_loss_coef × distill_loss）、`use_policy_gradient`（false 对应 GKD 路径、true 对应 PG 路径）、`loss_max_clamp`、`clip_ratio` 等；teacher logprob 由独立资源池提供，并支持多 teacher 与异步 on-policy KD trainer。框架另载 top-k 前向 KL 模式，但 PG 路径只移动采样 token 的对数概率，top-k 分布信号基本不被使用（文档警告）。除接口与约束外，文档不提供基准对比结论。

### 5.17 本章判断（5.1–5.16）

本章按谱系评述了从 DRL 策略蒸馏到 LLM/agent on-policy 蒸馏的基干工作。综合前半（5.1–5.8，前半章）与本分册（5.9–5.16），两条支脉在目标函数、监督密度与稳定性风险上的分野如下，证据强度随条目标注。

**目标函数：分布匹配与奖励优化的主次不同。** DRL 支（5.9–5.11 及前半离线蒸馏基线）以策略/动作分布匹配为迁移手段，常与环境奖励、价值 bootstrap 组合；其理论关注点是更新是否构成梯度向量场、与奖励回路组合后是否收敛 [2]。LLM 支（5.12–5.16）以 token 级散度为核心目标（FKL/RKL/JSD/skew KL 或熵自适应切换），蒸馏可与 RL 微调、多奖励目标联合，但奖励回路是叠加项而非主体 [3,21,22]。证据强度：DRL 侧理论命题有 A 级全文支撑，但限于 tabular/网格世界；LLM 侧方法结论多为 B 级摘要级，散度方向选择的任务条件缺乏统一可比实验。

**监督密度：稠密 token 信号 vs 稀疏动作/价值信号。** DRL 支在状态—动作对（必要时加价值估计）上给监督；LLM 支在自生成序列的逐 token 位置给稠密概率监督，agent 工作进一步把监督拆到轮次级 [4]。密度提高了迁移信息量，也带来高方差轨迹估计与长序列聚合问题。

**稳定性：非平稳 teacher vs 分布偏移与模式退化。** DRL 实时/集成拓扑的稳定性风险来自 teacher 目标随训练演化、监督非平稳 [6,12]；LLM 支的稳定性风险来自训练—推理分布偏移（exposure bias）、RKL 模式坍缩与多样性压缩、高熵 token 信号不稳，以及自采 rollout 的估计方差 [21,29]。多轮 agent 上两类风险叠加：误差跨轮累积使监督在最需要处失效 [4]。

**争议与证据缺口。** 其一，on-policy 严格定义：纯学生采样与序列级混合的边界各文献口径不一，GKD、DistiLLM 均含混合成分。其二，散度方向无定论：FKL/RKL/JSD 优劣依赖任务类型、学生容量差与熵分布，现有结论多来自各自基准，不可跨基准排名。其三，agent 多轮与多奖励合并仍处早期，代表方法不足，跨轮信用分配、退出后稳定性、合并中的能力稀释均缺系统证据。其四，工程两条更新路径（直接反传 vs PG 裁剪 IS）目前只有框架文档级证据（C 级），孰优孰劣尚无公开基准结论 [23]。本章摘要级数字在第 7 章复核前均按条件性判断使用。

## 6 细分类型算法综述

### 6.0 章首导读

本章按五维逐轴展开：6.1 沿 D1 时序拓扑，6.2 沿 D2 轨迹/状态来源；D3、D4、D5 由 6.3–6.5 节展开。每小节统一四件套：**机制 → 代表方法（≥2，key+年份+定位码）→ 适用条件 → 失效模式**；不足 2 个代表方法的小节显式标注 `研究空白` 并说明检索情况；论文声称收益与综述条件性判断分开表述。公式按本章连续编号。

### 6.1 按 teacher–student 时序拓扑

#### 6.1.1 T0 冻结单向

**机制**：teacher 预先训练完成，参数 $\phi$ 全程静止；student 参数 $\theta$ 在冻结目标上拟合软标签或示范，蒸馏损失为

$$
L_{\mathrm{KD}}=\mathbb{E}_{(s,a)\sim S}\!\left[D_{\mathrm{KL}}(\pi_\theta\Vert\pi_\phi)\right], \tag{6.1}
$$

其中 $S$ 为监督样本分布（S1 teacher 轨迹或 S2 学生 rollout，见 6.2）。teacher 不接受 student 侧的梯度反馈。

**代表方法**：① [5] 2015 `[T0/S1/K1/L1/A4]`，温度软化软标签的经典范式；② [3] 2024 `[T0/S2/K1/L1/A4]`，冻结 white-box teacher 在学生自生成序列上逐 token 监督；邻近对照：[1] 2015 `[T0/S1/K1/L1/A1]`、[21] 2024 `[T0/S2/K1/L2/A4]`。

**适用条件**：存在容量足够强、可长期驻留的 teacher；迁移目标是压缩或对齐，不需要 teacher 跟随学生分布演化；部署侧可接受 teacher  serving 成本（LLM 侧）。

**失效模式**：teacher 覆盖不到的学生新状态缺乏监督（off-policy 失配）；容量差距过大时软标签信息量不足；冻结目标在学生策略已超过 teacher 的区段不再提供有效梯度。论文声称 on-policy 变体可缓解分布失配 [3]；该结论限于其所测翻译/推理任务，跨长序列与多轮场景的证据不足。

#### 6.1.2 T1 实时同步 teacher–student

**机制**：teacher 仍在训练，与 student 处于同一优化阶段，$\phi_t$ 随训练进程演化；监督目标非平稳，student 需在移动目标上拟合。

**代表方法**：① [6] 2019 `[T1/S1/K1/未核实/A1]`，teacher 训练与蒸馏同步推进，最新策略实时转移；② [2] 2019 `[T1 变体/S1·S2/K1+K2/L6/A1·A2]` 的学生自采样变体，作为理论基准对照。[1] 2015 带 T1 副注（训练中在线跟踪 Q-learning 策略），但主码为 T0。

**研究空白（DRL 侧）**：除上述条目外，**未检索到第二篇以 T1 为主码的独立 DRL 策略蒸馏方法**；已按 检索式记录 检索式在 Atari/连续控制方向回查，Workshop 级零散工作损失方向与数字均未核实。LLM 侧未见 T1 设定在册方法。

**适用条件**：没有可预先训练完成的强 teacher（如从零共训的两阶段团队）；训练预算允许双路策略同步演进；能承受非平稳监督带来的方差。

**失效模式**：非平稳 teacher 的目标震荡会直接传导给 student；朴素的学生自采样蒸馏叠加奖励可导致梯度非向量场、训练震荡，需修正奖励项或熵正则稳定 [2]。实时 teacher 监督不稳定是该格在册工作反复报告的问题；其严重程度在不同基准上不可比（第 7 章评测协议待建）。

#### 6.1.3 T2 对称 peer 互教

**机制**：$K$ 个 peer 策略互为 teacher，角色对等、同时更新；peer 间对称损失按 DML 形式扩展为

$$
L=\sum_{k=1}^{K}\!\left[L_{\mathrm{SL}}^{(k)}+\frac{1}{K-1}\sum_{j\neq k}D_{\mathrm{KL}}(p_k\Vert p_j)\right], \tag{6.2}
$$

其中 $L_{\mathrm{SL}}^{(k)}$ 为第 $k$ 个 peer 的任务损失，$p_k$ 为其输出分布。

**代表方法**：① [14] 2018 `[T2/S3/K1/L1/A4]`，双 peer 对称 KL 互教；② [13] 2018 `[T2/S5/K1/L1/A6]`，并行副本互教并交换陈旧 checkpoint；邻近对照：[18] 2020 `[T2/S1/K1/L1/A4]`、[15] 2021 `[T2/S1/K1+K3/L1+L4/A4]`。

**DRL 侧代表不足**：DRL/策略域 T2 主码在册仅 [7] 2024 `[T2/S2/K1+K3/L1+L4/A1]` 一篇（实验中 3 条 peer policy 同环境共训，Decision-Attention 差异化组员权重）。**研究空白：DRL 侧第二篇对等 peer 共训方法未检索到**；视觉侧 DML/OKD 谱系不能直接作为策略域证据。

**适用条件**：可并行维护 $K$ 份同构模型；peer 间容量接近，避免弱 peer 拖累群体；任务数据或环境轨迹可被各 peer 共享。

**失效模式**：peer 同质化——互教压力使群体收敛到同一解，多样性丧失；弱 peer 成为负向教师；通信与多份训练的算力成本随 $K$ 线性增长。OPD-DA 以 Decision-Attention 差异化组员权重缓解同质化 [7]；该缓解在 Atari 离散域报告，连续控制与 LLM 策略域未验证。

#### 6.1.4 T3 EMA / lagged teacher

**机制**：teacher 权重为 student 或 peer 权重的指数滑动平均，$\bar\phi_t=\alpha\bar\phi_{t-1}+(1-\alpha)\phi_t$；teacher 不独立接受任务梯度，参数滞后于在线模型，目标相对平滑。

**代表方法**：① [15] 2021 `[T2 主码/T3 副码/S1/K1+K3/L1+L4/A4]`，peer 协作中叠加入时序均值 mean teacher；② [24] 2026 `[T3/S2/K1/L7/A4/A5]`，特权 dual teacher 与自 teacher 双路，advantage gap 路由 token 监督。

**研究空白**：T3 主码方法在注册表内仅 [24] 一条；视觉侧 mean teacher 类工作多作为 T2 副码出现，未见以滞后 teacher 为唯一拓扑的策略蒸馏对照。

**适用条件**：需要平滑、低方差的监督目标，但不希望维护独立训练的第二条策略线；滞后引入的偏差可被学生容量吸收。

**失效模式**：EMA 滞后使 teacher 系统性落后于 student 能力，在学生已超越滞后版本的区段提供保守目标；平滑系数 $\alpha$ 与课程节奏耦合，调参依赖经验；特权 teacher 与自 teacher 之间存在“privilege illusion”鸿沟 [24]，特权信息不可压缩到 student 时增益衰减。

#### 6.1.5 T4 on-the-fly ensemble 虚拟 teacher

**机制**：teacher 不由独立训练的模型担任，而由多分支共享 backbone 或多成员输出即时聚合构造；聚合分布取成员 logits 平均或加权平均：

$$
q_{\mathrm{ens}}(v\mid c_t)=\sum_{k=1}^{K}w_k\,q_k(v\mid c_t),\qquad \sum_k w_k=1. \tag{6.3}
$$

**代表方法**：① [17] 2018 `[T4/S1/K1/L1/A4]`，单网络多分支实时 native ensemble；② [12] 2020 `[T4/S1/K1/未核实/A1]`，多 teacher 集成监督紧凑 DQN student；邻近对照：[19] 2022 `[T4/S1/K1+K2/L4/A1/A2]`、[18] 2020 `[T4 副码/S1/K1/L1/A4]`。

**适用条件**：希望以零额外独立 teacher 训练成本获得集成级监督；成员分支/策略可在同一次前向或同一次交互中并行产生。

**失效模式**：虚拟 teacher 容量受限于成员共享的 backbone；集成成员相关性高时聚合增益有限；DRL 侧集成 teacher 仍落在 teacher 轨迹上（S1），与学生自采样结合的格子空白（见 4.2 读数 3）。Sun & Fazli 报告接近 full distillation 水平 [12]；损失方向与具体数字 Workshop PDF 摘要级，未进入可比排名。

#### 6.1.6 T5 多 teacher 专家混合

**机制**：存在两个及以上专长可区分的 teacher，按情境权重或路由混合；混合分布为

$$
q_{\mathrm{mix}}(v\mid c_t)=\sum_{m=1}^{M}w_m(c_t)\,q_m(v\mid c_t), \tag{6.4}
$$

与 T4 的分界不在数量，而在 teacher 是否作为可区分专长角色被显式混合（2.4 节）。

**代表方法**：① [16] 2026 `[T5/S2/K1/L8/A5/A4]`，Stage1 训练多 reward 专用 teacher，Stage2 以 OPD 方式合并入单一 student；② [34] 2026 `[T0 主码/T5 副码/S2/K1/L8/A4/A5]`，单/多 teacher 统一框架，教师视角 outcome-guided margin 校准。

**研究空白**：DRL 与视觉侧 T5 专家混合与 T4 集成的边界对照无在册方法；多 teacher 在 teacher 轨迹（S1）上监督的格子空白（4.2 读数 4）。

**适用条件**：任务可分解为可区分专长（互补奖励、子任务、模态）；具备为各专长分别训练 teacher 的成本；路由权重可由情境或 outcome 信号估计。

**失效模式**：两阶段流水线长，专用 teacher 成本高；冲突奖励下专家权重归一化困难；专家间能力重叠时混合退化为普通集成。SMOPD 报告跨三规模优于 GDPO 对照 [16]；分数未核实，结论限于其互补/冲突奖励设定。

#### 6.1.7 T6 turn 级门控介入 与 T7 自蒸馏边界

**T6 机制**：teacher 不全程在场，按 turn 或课程条件介入、随训练推进退出；介入概率与退出节奏构成课程调度。**代表方法**：① [4] 2026 `[T6/S3/K1/L8/A5]`，多轮 agent 中 teacher 按 turn 介入并按课程衰减，缓解跨轮误差累积；ALFWorld / ScienceWorld / WebShop 三环境报告相对 vanilla OPD 的平均增益（摘要数字，分任务分数待核）。

**研究空白**：T6 主码在册仅此一篇；**第二篇 turn/课程门控介入式蒸馏方法未检索到**；纯 teacher 轨迹或纯学生采样条件下的门控方法未见（4.2 读数 5）。失效模式：介入概率课程需逐环境调参；退出后稳定性依赖衰减节奏；三环境之外的泛化未证。

**T7 机制与边界**：teacher 即 student 的副本或历史版本，不构成独立外部角色；同步性与采样来源都落在连续谱上，故单列退化拓扑，不硬塞入 T0/T1。**代表方法**：① [27] 2024 `[T7/S2/K5/L4/A4]`，SFT 起步后模型与自身历史实例对弈，序列级偏好优化。**研究空白**：T7 主码在册仅此一篇；自蒸馏与 teacher 轨迹结合的情形空白。失效模式：无外部分布监督，上限受初始示范质量约束；自博弈收敛依赖示范与对齐目标分布；序列级信号方差高于 token 级。

### 6.2 按轨迹/状态来源

#### 6.2.1 S0 离线数据集

**机制**：监督来自固定训练集合，样本分布与当前策略无关；teacher 输出或标签附着在静态数据上。

**代表方法**：**研究空白**。注册表内无以 S0 为主来源的 OPD 方法；离线压缩类工作（[30]、[31]、[26]）样本均记 S1（teacher 行为或 teacher-forced 序列）。邻近对照：纯 SFT、行为克隆属相邻概念（2.5 节），不在 OPD 家族内。

**适用条件（谱系层面）**：数据集合规模大、覆盖广，不要求在线采样回路；压缩目标是拟合固定条件分布。

**失效模式**：学生策略偏离数据集分布后无新状态监督，exposure bias 随 rollout 长度累积；数据集覆盖偏差直接成为策略偏差。

#### 6.2.2 S1 teacher 生成的轨迹/状态

**机制**：监督附着在 teacher 策略生成的状态或轨迹上；student 只在 teacher 访问过的区域被模仿，采样分布等于（或逼近）$\pi_\phi$。

**代表方法**：① [1] 2015 `[T0/S1/K1/L1/A1]`，teacher DQN 行为轨迹上的策略蒸馏；② [17] 2018 `[T4/S1/K1/L1/A4]`，分支集成 teacher 输出作软目标；邻近对照：[6] 2019 `[T1/S1/K1/未核实/A1]`、[28] 2023 `[T0/S1/K6+K1/L4/A4]`。

**适用条件**：teacher 行为分布是期望学生逼近的目标分布；teacher 可高频查询生成状态；任务空间覆盖主要由 teacher 保证。

**失效模式**：teacher 未覆盖区域学生无法被纠正；off-policy 失配随训练扩大；实时 teacher 情形下监督还带有非平稳方差。偏差性质：状态分布误差来自 teacher 覆盖不足，而非学生自身探索失败；补齐方向是混合学生采样（S3）或迭代回采（S4）。

#### 6.2.3 S2 student 自身 on-policy rollout

**机制**：监督附着在 student 当前策略 $\pi_\theta$ 生成的状态/上下文上；teacher 只在学生自采状态上给概率或动作监督，目标是把监督分布对齐到学生实际会走到的状态。

**代表方法**：① [3] 2024 `[T0/S2/K1/L1/A4]`，学生自生成序列上逐 token 监督；② [7] 2024 `[T2/S2/K1+K3/L1+L4/A1]`，peer 自采轨迹上的决策损失与特征对齐；邻近对照：[21] 2024 `[T0/S2/K1/L2/A4]`、[23] 2025 `[T0/S2/K1/L8/A4]`。

**适用条件**：学生可低成本自采样 rollout；teacher 可在任意自采状态上查询；主要风险是 exposure bias 与分布失配。

**失效模式**：自采样早期状态质量差，错误累积进监督分布；rollout 成本高；纯 on-policy 下学生未探索区域仍无信号。偏差性质：状态分布误差来自学生自身分布的自确认偏向，监督信号是“在自己走过的状态上被纠正”，而非在目标分布上模仿。

#### 6.2.4 S3 teacher–student 序列级混合采样

**机制**：监督状态来自学生自采样序列与另一分布（数据集或 teacher 行为）的序列级混合，$\lambda$ 为学生自生成序列占比，$\lambda=1$ 为纯 S2，$\lambda=0$ 为纯离线；按第 2 章口径，混合样本不称作纯 on-policy。

**代表方法**：① [14] 2018 `[T2/S3/K1/L1/A4]`，peer 共享样本与互教输出混合；② [3] 2024 `[S3 副码/S2 主码/K1/L1/A4]`，按 $\lambda$ 在自生成序列与数据集序列间做序列级混合；邻近对照：[22] 2024 `[T0/S2/S3/K1/L3/A4]`、[4] 2026 `[T6/S3/K1/L8/A5]`。

**适用条件**：纯自采样覆盖不足，纯 teacher 分布又失配；混合系数 $\lambda$ 可随训练课程调度。

**失效模式**：$\lambda$ 选择引入额外超参；混合后两类状态上的偏差性质不同，损失权重需分别考虑；插值边界上“on-policy 程度”难以严格判定。

#### 6.2.5 S4 DAgger 式迭代聚合

**机制**：迭代地在 student 当前状态上回采专家标注，聚合进数据集再训练；数据集随策略演化逐步覆盖学生实际访问的状态。聚合数据集记为

$$
D_{\mathrm{agg}}=D\cup\{(s,\pi^\star(s)):\ s\sim\pi_\theta\}, \tag{6.5}
$$

其中 $\pi^\star$ 为可查询专家/teacher。

**代表方法**：① [20] 2011 `[—/S4/K5/L4/A2/A5]`，DAgger 归约本身，模仿学习谱系源头；**OPD 家族内 S4 主码方法为研究空白**：未检索到把 DAgger 式迭代聚合与分布级软标签蒸馏结合的在册工作。

**与 S3 的数学相似性与关键差异**：DAgger 聚合与 GKD 的序列混合都在“学生状态”与“目标分布”之间混合；差别在 teacher 是否可查询：DAgger 要求专家在学生走到的新状态上实时给出标注（$\pi^\star(s)$ 可查询），聚合的是硬标签/示范序列（K5）；序列混合混合的是状态来源序列，teacher 在混合状态上给软分布监督（K1）。前者需可查询专家，后者只需 teacher 可在给定状态上推断。

**适用条件**：专家可按学生轨迹回采标注；误差累积随轨迹长度显著；示范序列级信号足以驱动策略改善。

**失效模式**：专家查询成本随迭代轮次增长；聚合数据集偏置早期标注；无分布级软监督时类间相似度信息丢失。

#### 6.2.6 S5 stale checkpoint / 延迟 buffer

**机制**：对端预测来自陈旧权重或异步延迟缓冲；teacher/peer 目标滞后于在线模型，通信以陈旧预测为代价换取带宽与并行度。

**代表方法**：① [13] 2018 `[T2/S5/K1/L1/A6]`，codistillation 副本间交换陈旧 checkpoint 预测；② [23] 2025 `[S5 工程线索/S2 主码/K1/L8/A4]`，异步 on-policy KD Trainer 配方（证据 C 级，仅支撑接口存在性）。

**适用条件**：分布式/异步训练下通信带宽受限；目标滞后方差可被优化器吸收；陈旧程度有界、不跨越训练阶段。

**失效模式**：陈旧过久的 checkpoint 提供错误或过时目标；异步延迟与训练节奏耦合难以诊断；buffer 中轨迹的策略版本不可追溯，信用分配复杂化。

**本章小结（6.1–6.2）**：拓扑轴与来源轴交叉读数与 4.2 矩阵一致——DRL 证据集中在 T1/T2 × S1，LLM 证据集中在 T0 × S2；最稀疏的 T6 行与 S4 列各仅有一篇或谱系源头条目。各小节代表方法多为 B 级摘要证据，机制结论的跨基准稳健性留待第 7 章评测与第 9 章开放问题讨论。

### 6.3 按迁移知识载体

本节沿 D3 维度区分 OPD 家族迁移的知识形态：K1 动作分布/next-token logits/soft label，K2 价值与优势，K3 隐层特征与 attention map，K4 关系型/contrastive 知识，K5 轨迹级行为序列，K6 辅助信号。同一方法可同时携带多种载体（如 K1+K3、K1+K2），定位码在首次出现处按主码+副码标注。

#### 6.3.1 K1：动作分布 / next-token logits / soft label

**机制。** teacher 在给定状态或上下文上输出条件分布（软化后概率），student 拟合该分布而非硬标签；温度 $T$ 软化暴露类间相对相似度（dark knowledge）：

$$q_i^{T}=\frac{\exp(z_{\phi,i}/T)}{\sum_j\exp(z_{\phi,j}/T)},\qquad L_{\mathrm{KD}}=D(p_\theta\Vert q_\phi^{T}) \tag{6.6}$$

**代表方法。** Hinton et al. 2015 soft label 蒸馏是谱系源头 [5]（[T0/S1/K1/L1/A4]）；Rusu et al. 2015 在 Atari 把大 DQN teacher 动作分布压入小 student [1]（[T0/S1/K1/L1/A1]）；DML 以 peer 间对称 KL 互教类别分布 [14]（[T2/S3/K1/L1/A4]）；GKD 在学生自生成序列上接受逐 token 概率监督 [3]（[T0/S2/K1/L1/L2/L3/A4]）；实时策略蒸馏与 OPD-DA 群体共训同以动作分布为首要载体 [6,7]。

**适用条件。** teacher 与 student 共享动作空间或词表；teacher 为白盒，可提供归一化概率或 logits；监督状态两侧可对齐。

**失效模式。** 容量差距过大时软标签相似度难以被小模型吸收；黑盒 teacher 只能返回单点动作/文本，分布载体退化为 K5；teacher 轨迹监督下学生自访问状态的分布失配仍在（见第 7 章）。

#### 6.3.2 K2：Q 值、return、advantage

**机制。** 不直接迁移分布，而迁移价值估计：状态-动作价值 $Q^\pi(s,a)$、回报 $G_t$ 或优势 $A^\pi(s,a)$，典型拟合目标为

$$L_Q=\sum_{s,a}\bigl(Q^{\pi_\theta}(s,a)-Q^{\pi_\phi}(s,a)\bigr)^2 \tag{6.7}$$

**代表方法。** Czarnecki et al. 2019 的理论基准含 teacher V-reward 变体，把价值信号引入策略蒸馏回路 [2]（[T0/T1/S1/S2/K1+K2/L6/A1/A2]，A/full）；Sun & Zhang 2022 的 EPD/DPD 在 DQN 框架下同时使用动作分布与 Q 值监督 [19]（[T4/S1/K1+K2/L4/A1/A2]，全文未取得、目标函数未细化）。

**迁移困难（综述评述）。** 其一，价值尺度无界：概率落在 $[0,1]$，而 $Q$、return 随回报尺度漂移，跨任务不可直接对齐。其二，需解 $Q$ 评估：online teacher 与 peer 价值函数仍在非平稳更新，拟合对象本身在移动。其三，MSE 吞掉小差距：大 $Q$ 动作的平方误差主导损失，策略关键的小幅差距被淹没；Rusu 2015 对比过分布级 KL 与输出拟合目标（摘要级，细节未核实），分布级目标对小差距更敏感。

**K1 转 K2 的回路改造。** Czarnecki et al. 指出朴素 on-policy 蒸馏更新不构成梯度向量场，需引入修正奖励

$$\hat r_t=-\ell\bigl(\pi_\phi(\tau_{t+1})\Vert\pi_\theta(\tau_{t+1})\bigr) \tag{6.8}$$

把分布匹配散度折算成标量奖励，塞回策略梯度回路。从载体角度看，这一做法本质上是把 K1 的分布匹配转写为 K2 风格的回报/优势信号：监督不再以分布损失直接反传，而以可进 PG 回路的标量价值形式参与信用分配。

**适用条件。** 环境有可估计的价值/回报信号；回报尺度可跨任务归一化；student 与 teacher 同构价值头。

**失效模式。** 非平稳 teacher 使 $Q$ 拟合目标震荡；连续控制中价值估计方差更大；纯 MSE 拟合可能学到幅值标定而非策略行为。

#### 6.3.3 K3：隐层特征、attention map、embedding

**机制。** 在中间表示层对齐，而非只对齐输出分布。需区分两类对齐：

- **隐层特征对齐**：逐层（或选定层）对齐激活向量，常见 L2 距离并配合可学习投影 $W_l$ 补偿维度差：

$$L_{\mathrm{feat}}=\sum_l\Vert W_l f^S_l-f^T_l\Vert^2 \tag{6.9}$$

- **attention map 对齐**：对齐注意力权重图（头、层为下标），通常用 L1 或 Frobenius 距离：

$$L_{\mathrm{attn}}=\sum_{h,l}\Vert A^S_{h,l}-A^T_{h,l}\Vert_1 \tag{6.10}$$

**代表方法。** PCL 以 peer 特征拼装出 ensemble teacher，同时携带 logits 与特征两类载体 [15]（[T2/S1/K1+K3/L1+L4/A4]）；DistilBERT 在预训练阶段叠加 cosine 特征距离与 LM、蒸馏三损失 [25]（[T0/S1/K1+K3/L4/A4]）；OPD-DA 的决策损失之外另加中间层特征损失 [7]（[T2/S2/K1+K3/L1+L4/A1]，A/full）。

**前提与失效（综述评述）。** 硬前提是架构可比：层数、通道/隐藏维度、空间或 token 粒度可对应；不可比时需引入投影层，而投影本身可能抹掉可迁移信息。attention map 对齐还要求头数与 token 结构可对应。特征对齐可能拟合 nuisance 表示而非行为策略；视觉离线 KD 中常见，DRL 策略与 LLM 序列策略中的迁移收益证据仍薄。

#### 6.3.4 K4：关系型 / contrastive 知识

**研究空白。** 本批注册表内没有以样本间关系、相对相似度或 contrastive 对齐为主要载体的 OPD 原始方法，无法列出 ≥2 个代表方法。已检索线索：两篇 KD 综述分别把 similarity/关系型知识与 contrastive、cross-modal 条目列入知识类型枚举 [8,9]（A/full，综述口径，D/A 级线索），未形成可引用的原始论文键；按规范不凑数，待核实后再建键。

#### 6.3.5 K5：轨迹级行为序列（示范、经验回放）

**机制。** 迁移对象是整条示范轨迹或序列，student 在序列级拟合 teacher 行为路径，典型为序列似然/行为克隆损失：

$$L_{\mathrm{seq}}=-\sum_{t=1}^{L}\log p_\theta(x_t\mid x_{<t};\tau_\phi) \tag{6.11}$$

**代表方法。** Sequence-Level KD 在 NMT 上以 teacher 生成译文为序列级监督压缩 student [26]（[T0/S1/K5/L4/A4]）；DAgger 作为模仿学习谱系源头，在 learner 访问状态上迭代聚合专家示范，对应 S4/K5，但不是 OPD 方法 [20]（[—/S4/K5/L4/A2/A5]）；SPIN 以模型与自身历史实例对弈，序列级偏好为载体，属自蒸馏退化情形 [27]（[T7/S2/K5/L4/A4]）。

**适用条件。** teacher 可产出完整示范轨迹；评测允许序列级模仿；token/动作级分布不可得（黑盒 teacher）时，K5 是退化可选项。

**失效模式。** 序列级目标不把信用分配到具体动作或 token；teacher-forced 示范在学生自访问状态上产生 exposure bias；自博弈序列偏好缺少显式分布监督，收敛依赖示范质量。

#### 6.3.6 K6：辅助信号（格式、工具调用约束、verifier 反馈）

**机制。** teacher 不提供分布或价值，而提供结构化辅助信号：rationale 步骤、格式约束、工具 schema、验证器反馈等，与主任务损失并行监督。

**代表方法（部分空白）。** 直接以辅助信号为主载体的是 Distilling Step-by-Step：LLM teacher 抽取 rationale，小 student 多任务学习 rationale 生成与标签预测，测试时无需 LLM [28]（[T0/S1/K6+K1/L4/A4]）。对照线索：SMOPD 的工具调用与格式奖励、Uni-OPD 的 outcome margin 校准编码上归入 K1+L8，未单列 K6 [16,34]；Zhang 2026 综述把 verifier 反馈列为反馈类型之一 [11]（综述线索）。**研究空白**：on-policy 设定下以 verifier 反馈或格式约束为独立载体的原始方法，本批未检索到可建键证据。

**失效模式。** 辅助信号质量依赖 teacher；rationale 测试时可能不可得；辅助损失权重失衡会压过策略学习。

### 6.4 按散度与优化目标

本节沿 D4 维度区分匹配准则与优化回路。散度方向的理论性质（模式覆盖/模式搜寻、方差估计）在此只做目标级评述，收敛性与 exposure bias 的深入分析归第 7 章。

#### 6.4.1 L1：forward KL

$$D_{\mathrm{KL}}(p_\theta\Vert q_\phi)=\sum_v p_\theta(v\mid c_t)\log\frac{p_\theta(v\mid c_t)}{q_\phi(v\mid c_t)} \tag{6.12}$$

**梯度/方差性质。** 期望在 student 支撑上取；teacher 有正概率而 student 未覆盖的区域产生覆盖压力，倾向 mode-covering。梯度只在 student 已有质量处非零，低概率 token 贡献被自身概率缩小，方差与学生采样分布绑定。

**代表方法。** Hinton 2015 标准 KL 蒸馏 [5]；DML peer 间 forward KL 互教 [14]；GKD 的 FKL 对照臂 [3]；EOPD 在 teacher 高熵 token 上叠加 forward KL [29]。

**适用条件。** 希望学生覆盖 teacher 的多峰分布；teacher 支撑较宽。

**失效模式。** mode-covering 会把学生拉向自身很少访问的 teacher 峰；学生低概率区域的梯度估计方差大；非平稳 teacher 下覆盖目标反复漂移。

#### 6.4.2 L2：reverse KL

$$D_{\mathrm{KL}}(q_\phi\Vert p_\theta)=\sum_v q_\phi(v\mid c_t)\log\frac{q_\phi(v\mid c_t)}{p_\theta(v\mid c_t)} \tag{6.13}$$

**梯度/方差性质。** 期望在 teacher 支撑上取，学生只需在 teacher 高概率峰上逼近，倾向 mode-seeking；teacher 集中的区域梯度方差较低，但学生遗漏 teacher 尾部模式的风险更高。

**代表方法。** MiniLLM 以 reverse KL 替换标准 forward KL 做 on-policy 蒸馏 [21]（[T0/S2/K1/L2/A4]，B/abs）；GKD 的 RKL 对照臂 [3]；EOPD 以 L2 为主、按熵切换 L1 [29]。

**L1 vs L2 的具体后果（论文声称与综述判断分列）。** MiniLLM 报告 RKL 路径降低 exposure bias、生成更精、校准更好（B/abs，摘要未给表格式分数）；其 mode-seeking 取向同时可能压缩输出多样性，这是综述层面的条件性判断，论文摘要未把多样性损失作为结论报告。GKD 在 WMT en→de 消融中观察到 generalized JSD（最优 JSD(0.1)）优于 FKL/RKL，on-policy 与混合序列在 WMT/XSum 观察上优于纯离线数据监督（B/abs，跨任务普适性与具体百分数待核）。**必须强调**：以上均为各自设置下的观察，不构成 FKL/RKL/JSD 的普适排序；最优方向随任务形态、teacher 熵与容量差距变化，跨方法只在同设置内比较。

#### 6.4.3 L3：JSD / generalized JSD

$$D_{\mathrm{JSD},\beta}(p_\theta\Vert q_\phi)=\beta D_{\mathrm{KL}}(p_\theta\Vert m)+(1-\beta)D_{\mathrm{KL}}(q_\phi\Vert m),\quad m=\beta p_\theta+(1-\beta)q_\phi \tag{6.14}$$

**梯度/方差性质。** 以混合分布 $m$ 为公共参考，削弱方向不对称性；JSD 有界，对极端比值更稳健；$\beta$ 是额外超参。

**代表方法。** GKD 的 generalized JSD 对照臂 [3]；DistiLLM 的 skew KL 归 JSD/广义散度族，配合自适应 off-policy 利用学生生成输出 [22]（[T0/S2/S3/K1/L3/A4]，B/abs）。

**适用条件。** 需要在覆盖与 mode-seeking 之间折中；对散度数值爆炸敏感的大规模词表设定。

**失效模式。** $\beta$ 与 skew 系数需调；自适应 off-policy 混合与严格 on-policy 的边界在论文口径中需说明。

#### 6.4.4 L4：cross-entropy / MSE

交叉熵作用于归一化概率分布：

$$H(q_\phi,p_\theta)=-\sum_v q_\phi(v\mid c_t)\log p_\theta(v\mid c_t) \tag{6.15}$$

MSE 作用于未归一化 logits 或特征向量，不要求 softmax：

$$\ell_{\mathrm{MSE}}=\|z_\theta-z_\phi\|^{2} \tag{6.16}$$

**梯度/方差性质。** CE 等价于固定 teacher 分布下的对数似然，梯度直接指向 teacher 概率质量；MSE 对大幅值 logits/特征敏感，误差平方被大分量主导。

**代表方法。** Model Compression 以 ensemble 标注拟合小网络 [30]（[T0/S1/K1/L4/A6]）；Ba & Caruana 深网输出浅层拟合 [31]（[T0/S1/K1/L4/A4]）；SeqKD 序列级 CE [26]；DistilBERT 三损失组合 [25]；EPD/DPD 的拟合类目标（MSE 未细化，待复核）[19]。

**失效模式。** MSE 吞掉小差距（同 K2 评述）；硬标签 CE 丢失类间相对相似度；CE 要求两侧同为分布，logits 幅值信息在 softmax 后不可恢复。

#### 6.4.5 L5：top-k / 截断支撑集散度

**机制。** 散度只在 teacher（或 student）分布的 top-$k$ 支撑集上计算，裁掉词表长尾的噪声概率质量：

$$D_{\mathrm{KL}}^{\mathrm{top}\text{-}k}(p_\theta\Vert q_\phi)=\sum_{v\in\mathrm{Top}_k(q_\phi)}p_\theta(v\mid c_t)\log\frac{p_\theta(v\mid c_t)}{q_\phi(v\mid c_t)} \tag{6.17}$$

**研究空白与线索。** 本批注册表内没有以截断支撑/top-$k$ logits 蒸馏为正式目标函数的原始论文。已检索线索：verl 框架文档提及 teacher logprob 与 top-$k$ 稀疏分布作为接口配置（C/doc，只支撑“框架提供该选项”，不支撑方法优劣）[23]；EOPD 的 top-$k$ 选择是熵感知切换的附加超参，并非独立截断散度目标 [29]。CleanCM 一类截断支撑蒸馏工作未取得可点开的题录，按 未核实题录清单 规范不建键、不作事实断言，待核实后再纳入。

**失效模式（机制层面）。** 尾部 token 信息被整体丢弃；$k$ 随任务熵变化，固定 $k$ 在高熵推理与低熵格式化任务间不可通约。

#### 6.4.6 L6：熵正则化

$$L=L_{\mathrm{KD}}-\beta\,H(\pi_\theta) \tag{6.18}$$

**梯度/方差性质。** 熵 bonus 对抗蒸馏收敛到单一峰的 mode collapse；Czarnecki et al. 对熵正则估计量的方差有分析（A/full，tabular/网格世界设定）。

**代表方法（部分空白）。** 直接证据为 Czarnecki 2019 的 entropy regularised 与 expected entropy regularised 变体 [2]（A/full）。EOPD 熵感知切换是按 teacher 熵选 KL 方向，属 L1/L2 路由而非熵正则项 [29]。**研究空白**：peer 互教与 LLM on-policy 下以显式熵正则为主目标的第二条代表方法，本批未检索到可建键证据。

**失效模式。** $\beta$ 在保真度与探索强度间折中；过大则学生拒绝收敛到 teacher 行为。

#### 6.4.7 L7：advantage 加权 / PPO 式裁剪重要性采样

**两条工程路径（必须分开陈述）。**

1. **直接反传（GKD 式）**：蒸馏损失作为可微损失直接对 student 策略参数反传，监督附着于 token/状态级分布匹配，不经 PG 优势折算。
2. **PG 式裁剪重要性采样**：把 $-\text{distill\_loss}$ 折算为 advantage，进入 PPO/GRPO 式策略梯度回路，带重要性采样比裁剪：

$$L_{\mathrm{PG}}=\mathbb E_t\bigl[\min(\rho_t\hat A_t^{\mathrm{distill}},\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t^{\mathrm{distill}})\bigr],\quad \rho_t=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)} \tag{6.19}$$

$$\hat A_t^{\mathrm{distill}}=-\ell_{\mathrm{KD},t} \tag{6.20}$$

**代表方法。** DOPD 按 advantage gap 路由 token 监督强度与目标 [24]（[T3/S2/K1/L7/A4/A5]，B/abs）；Pathology 分析论文以 advantage 裁剪、log 尺度压缩缓解长度利用病理 [32]（[T0/S2/K1/L7/A4]，B/abs）；verl 框架文档同时提供上述两条路径的配置项（`use_policy_gradient`、`loss_max_clamp` 等）[23]（C/doc）。**证据边界**：C 级文档只支撑“框架提供该选项”，不支撑“PG 式路径优于直接反传”；本批没有同基准对照实验比较两条路径。

**适用条件。** 已有现成 PG/RL 回路；需要 rollout 或 token 级信用分配；蒸馏信号可折算为标量 advantage。

**失效模式。** 裁剪偏置截断高优势样本更新；advantage 尺度未标定会主导任务梯度；off-policy 采样比漂移破坏重要性采样有效性。

#### 6.4.8 L8：与 RL 奖励或任务损失联合优化

**两类联合方式。**

- **加权求和**：蒸馏损失与任务损失（监督标签或 RL 回报）按权重叠加：

$$L=L_{\mathrm{task}}+\gamma L_{\mathrm{KD}} \tag{6.21}$$

- **蒸馏作为稠密奖励**：分布匹配损失折算为每步稠密奖励，进入奖励最大化回路：

$$r_t^{\mathrm{joint}}=r_t^{\mathrm{task}}+\gamma_{\mathrm{KD}}\bigl(-\ell_{\mathrm{KD},t}\bigr) \tag{6.22}$$

**代表方法。** GKD 可与 RLHF/RL 微调衔接 [3]；Simple-OPD 热身与 OPD 阶段均与任务训练联合 [33]（[T0/S1→S2/K1/L8/A4]）；Uni-OPD 以 outcome margin 校准 token 指导与结果奖励序一致 [34]；G-OPD 把 OPD 形式化为 KL 约束 RL 的特例：奖励与 KL 等权时即标准 OPD，奖励缩放 >1（ExOPD）可外推 [35]（[T0/S2/K1/L8/A4]，“OPD 是 KL 约束 RL 特例”为论文理论主张）；SMOPD 多奖励专家合并进单一 student [16]；Guided-OPD turn 级介入与任务轨迹优化联合 [4]；verl 文档 `use_task_rewards=true` 时最终损失为 $\mathcal L_{\mathrm{policy}}+\lambda_{\mathrm{distill}}\mathcal L_{\mathrm{distill}}$ [23]（C/doc）。

**失效模式。** 奖励与蒸馏权重失配时两条目标互相拉扯；蒸馏稠密奖励可能掩盖真实任务奖励的信用信号；reference model 选择依赖 teacher 预 RL 版本可访问性（G-OPD 自述局限）。

### 6.5 按应用域

本节只做按域的分类定位与代表方法点名：给出各域典型约束、OPD 主要形态与空白；域级案例、基准与部署约束的深描统一放在第 8 章，此处不展开实验细节。

#### 6.5.1 A1：Atari / 离散游戏

离散有限动作空间，回合制可重复采样 rollout；teacher 多为 DQN 或 PPO 策略，白盒可查动作值；算力中等，单局交互成本低，策略网络容量小、压缩空间明确。奖励稀疏程度、生命数与帧堆叠设置直接影响学习曲线，teacher 策略可反复查询，样本复用成本低。本域是 DRL 策略蒸馏与在线共训证据最集中的区域：压缩取向有 Rusu 2015，把大 DQN teacher 的动作分布压入小 student 并支持多任务策略合并 [1]；实时跟踪有 Real-time PD，teacher 训练与 student 蒸馏同步推进 [6]；ensemble 虚拟 teacher 有 Ensemble PD 与 EPD 两条线，以集成分布缓解实时监督不稳定 [12,19]；对称 peer 群体共训有 OPD-DA，实验中 3 条策略同环境互教并以决策注意力加权 [7]。主要形态为动作分布（K1）对齐，辅以特征或 Q 值副载体；损失以 KL、CE 与 MSE 拟合类为主。空白：在线 peer 蒸馏基本局限于 Atari 离散域；评测起始协议不统一导致跨工作数字不可比；连续动作与多任务共训的代表工作在本批证据不足。

#### 6.5.2 A2：连续控制 / 机器人

连续动作空间，策略需输出高维动作向量并常配高斯或混合分布；样本成本高，安全约束强，部署对延迟敏感；teacher 往往是昂贵的专家策略，可查询次数有限，价值估计方差也大于离散域。库内直接证据薄：Czarnecki 2019 在理论基准中讨论连续控制变体与价值信号迁移，但结论基于 tabular/网格世界设定 [2]；Sun & Zhang 2022 触及连续控制任务，IEEE 全文未取得、结论待复核 [19]；DAgger 是可对照的模仿学习谱系源头，在 learner 访问状态上迭代聚合专家示范，而非 OPD 方法 [20]。本域 OPD 的可能形态是连续策略分布对齐与价值/优势迁移，但注册表内没有连续控制上 ensemble 或 peer 蒸馏的代表工作。**研究空白**：连续控制与机器人场景下的在线策略蒸馏代表方法未检索到；样本效率、动作连续性与安全约束如何改变蒸馏目标，缺少同行评议实证，缺口留待第 8.2 节与第 9 章标注。

#### 6.5.3 A3：多智能体 / 自博弈

多个智能体在共享环境中交互，监督对象不仅是单策略性能，还包括群体内协作或对抗关系；核心难点是多智能体信用分配：某个结局归因于哪个 agent、哪一步动作。库内边界案例为 SPIN：模型与自身历史实例对弈，以序列级偏好为载体，属 T7 自蒸馏退化情形，并非显式多智能体互教 [27]；OPD-DA 的三 peer 同环境共训可视为群体共训的相邻形态，但 peer 间是协作互教而非对抗博弈 [7]。**研究空白**：MARL 设定下 agent 间显式蒸馏、自博弈课程中的 teacher 角色演化，本批没有可建键的原始证据；多智能体共训的信用分配与蒸馏信号如何按 agent 拆分，是未形成一致口径的问题。自博弈场景下 teacher 取自历史版本还是对手池、其强度随课程如何变化，也缺少系统对照。

#### 6.5.4 A4：LLM 压缩与指令微调

动作空间为大词表上的 next-token 分布；student 可自生成 rollout，但 rollout 与 teacher 推理成本高；teacher 通常是白盒大模型，token 级 logits 可得是本域主流形态的硬前提。谱系从序列级离线蒸馏 SeqKD 与表示模型蒸馏 DistilBERT 起步 [26,25]，进入 on-policy 阶段后形成 GKD、MiniLLM、DistiLLM、EOPD 及 2026 年一批联合优化、双视角、双教师工作 [3,21,22,29]。载体以 K1 token 分布为主，损失覆盖 FKL/RKL/JSD/CE 与 L8 联合优化。本域方法多以强到弱压缩为目标，student 规模跨十亿至百亿参数族；指令跟随、摘要生成、翻译与数学推理是主流评测任务，评测常区分生成质量、指令遵循与推理正确性三类指标，任务形态影响散度方向与混合采样系数选择。边界情形：黑盒 teacher 拿不到 logits，只能退化为序列级 K5 示范模仿；容量差距、rollout 成本与 teacher 生命周期是本域主要约束，强 teacher 到弱 student 的迁移上限受小模型吸收能力限制。

#### 6.5.5 A5：工具调用 / 规划 / 多轮 agent

任务由多轮交互构成，每轮含观察、决策、工具调用与环境反馈；动作约束包括工具 schema、输出格式与可调用空间；跨轮误差会逐轮累积，teacher 可在轮次级介入或全程监督，部署时需回答 teacher 何时退出。库内代表：Guided-OPD 按 turn 介入并按课程衰减退出概率，缓解跨轮分布漂移 [4]；SMOPD 先训多奖励专用 teacher 再合并进单一 student，token 级多 teacher 加权混合 [16]；Uni-OPD 跨 LLM/MLLM 的 outcome 校准可归入相邻形态 [34]。规划任务还涉及长程决策与子目标分解，工具返回反馈改变后续状态；teacher 给出的工具 schema 与输出格式约束本身也可作为辅助监督信号。载体以 K1 token 监督为主，目标多为 L8 与任务轨迹优化联合。**研究空白**：turn 级信用分配、teacher handoff/recovery、跨轮分布漂移的系统对照工作很少；每子类代表方法不足两个，介入课程与退出准则缺少跨环境通用方案，属第 9 章继续加厚的区域。

#### 6.5.6 A6：部署受限场景（工业控制、无线调度、端侧）

部署端对算力、内存、通信带宽与实时延迟有硬约束；teacher serving 本身是部署成本的一部分，在线蒸馏还需把 teacher 推理或通信纳入端侧预算。库内无直接 OPD 证据：Model Compression 是离线 ensemble 压缩谱系源头，在性能无显著损失下压缩大模型 [30]；Anil 2018 在线蒸馏服务于大规模分布式训练加速，而非任务策略部署 [13]。可引用的工程侧线索来自 verl 框架文档的 teacher logprob 独立资源池设计，属 C 级证据 [23]。端侧 student 通常要求离线部署，在线 teacher 只能以远程接口存在，网络抖动或不可用会直接影响策略稳定性。**研究空白**：工业控制、无线资源调度、端侧部署上的在线/on-policy 蒸馏原始工作未检索到；teacher 通信成本、serving 资源池与端侧 student 的协同约束，目前只有框架级工程经验，缺少同行评议实证；受限场景下是否保留在线 teacher、何时回退为静态蒸馏，也未见系统讨论。

## 7 理论问题与评测

### 7.0 导读

本章把 OPD 家族两侧的理论与评测证据并置对照，回答三个问题：蒸馏在优化理论上到底是什么对象、两侧各自留下了哪些未被证明的问题、现有指标与基准在什么口径下才可比。证据基础为本综述文献库：DRL 侧唯一的 A 级理论基准是 [2]（全文已读），其定理建立在 tabular 策略与随机 MDP/网格世界之上；LLM 侧 2024–2026 年工作数量多、实验规模大，但几乎全部为摘要级证据（B 级），讨论的是方差、稳定性与病理现象，没有收敛性定理。两侧证据极不对称：**DRL 有定理但适用域窄，LLM 有大实验但无收敛结论**。已有四篇综述（[8]、[9]、[10]、[11]）均未把 DRL 侧的梯度向量场、修正奖励与非平稳 teacher 分析接到 LLM 侧的 exposure bias、模式覆盖与方差诊断上；本章的打通是结构性对照，不声称两侧存在文献上的直接传承（谱系关系见 3.3 节）。记号沿用 2.6 节；编码沿用第 4.1 节五维编码。

### 7.1 与模仿学习、策略梯度的关系

**递进谱系：BC → DAgger → on-policy 蒸馏。** 行为克隆（BC）在固定示范数据集上拟合动作/序列的条件分布，样本分布与学生当前策略无关；DAgger 迭代地在学习者当前访问的状态上请求专家标注、聚合进数据集再训练，把监督状态拉回到学生实际会遇到的分布上，对应编码 S4 [20]；on-policy 蒸馏再往前走一步：teacher 不再是固定外部标注者，而是在学生自身 rollout 状态上给出分布级软监督（S2），监督对象是整段动作分布或 next-token 分布，而非单点标签 [3]。GKD 即把蒸馏明确表述为“带交互专家的模仿学习”。三者的分界有两条：其一，DAgger 的专家静止、只给动作/标签，蒸馏的 teacher（冻结或演化）给概率分布；其二，DAgger 是数据集迭代聚合（S4），on-policy 蒸馏是策略自采样回路（S2），3.3 节已辨析二者血缘而非同类方法。

**exposure bias 形式化。** 离线 teacher-forced 训练时，学生见到的上下文/状态来自 teacher 或参考分布 $P_{\pi^*}$；推断时上下文由学生自身策略生成，分布为 $P_{\pi_\theta}$。训练—推断分布偏移记为

$$
D_{\mathrm{visit}}(\pi_\theta\Vert\pi^*)=\mathbb E_{s\sim\pi_\theta}\!\left[d\!\left(P(\cdot\mid s),\,P(\cdot\mid \pi^*)\right)\right], \tag{7.1}
$$

即学生访问状态分布与 teacher 访问状态分布之间的偏差。序列/轨迹越长，单步小误差越容易把后续状态推出 teacher 熟悉的区域，误差沿 horizon 复合。DAgger 文献在归约假设下给出误差随步数增长的量级结论：单步误差 $\epsilon$ 在长度 $T$ 的轨迹上复合为 $O(\epsilon T^2)$ 量级（此为对 [20] 结论的**综述转述**，本综述未重新证明；LLM 序列设定下是否同阶，未见直接证据）。on-policy 蒸馏把监督状态换成学生自采样分布，正是为压低式 (7.1) 的访问分布偏差；GKD 在 WMT/XSum 观察上报告 on-policy 与混合序列优于纯离线数据监督，跨任务普适性与具体数据集、百分数摘要未给出，按证据缺口清单不填充 [3]。

**蒸馏与策略梯度的关系。** 蒸馏本质是分布匹配的监督信号：在给定状态上让学生分布向 teacher 分布靠拢，损失为散度或交叉熵。它可以被当作稠密奖励使用：G-OPD 把 OPD 表述为奖励与 KL 等权的稠密 KL 约束 RL 特例，奖励缩放可大于 1 [35]；verl 框架文档区分两条更新路径，PG 路径把 $-\text{distill\_loss}$ 的无偏估计取负当作 advantage，再走 PPO 式裁剪重要性采样 [23]。但二者的偏差性质不同：策略梯度沿回报梯度优化价值，偏差来自奖励估计、baseline 与重要性采样比率；蒸馏偏差来自散度方向、支撑集失配与容量差距，并不直接对应回报最大化。把蒸馏损失写成奖励项后，是否仍构成合法策略梯度更新，正是 7.4 要讨论的问题；框架文档（C 级）只支撑接口存在，不支撑两条路径孰优。

### 7.2 非平稳 teacher 与 peer 追踪

**目标非平稳。** 冻结 teacher（T0）的监督目标静止；实时同步拓扑（T1）下 teacher 仍在训练，被模仿对象本身随训练阶段移动，学生在追赶一个移动目标，监督信号全程非平稳。实时策略蒸馏把“省训练时间”作为首要目标，代价正是这种非平稳性；摘要未报告训练方差与 teacher 退化对学生的影响 [6]。这不是偶发工程现象，而是 T1 格位的结构性风险。

**双时间尺度与 EMA 稳定化。** 缓解思路之一是让 teacher 一侧演化得更慢：EMA / lagged teacher（T3）把 teacher 权重取为滞后滑动平均，

$$
\bar\phi_t=\alpha\bar\phi_{t-1}+(1-\alpha)\phi_t, \tag{7.2}
$$

teacher 不独立接受任务梯度，参数滞后于学生，软预测因而更平稳；PCL 的 mean teacher 即沿此思路缓解 peer 间训练误差累积 [15]。$\alpha$ 越大目标越稳，但对学生当前状态的响应越慢，稳定性与追随性之间是经验权衡，理论边界未展开。

**陈旧 checkpoint 的偏差—通信折中。** codistillation（T2/S5）中对端预测来自彼此的陈旧 checkpoint，异步情形可用上万步前的预测，大批次同步情形允许陈旧约数十步 [13]。作者的经验判断是：预测对参数精度不敏感、比陈旧梯度更可容忍；陈旧性换来通信节省，代价是监督信号滞后于群体当前状态。这是通信层面的经验结论，不是可证明的收敛性质。

**peer 互相追踪：共同漂移风险。** 对称 peer 互教没有外部大容量 teacher 作为锚点，各 peer 的监督目标来自彼此当前估计。【本综述判断（推断）】：对等动力学缺少外部固定点，互相追踪可能把群体拉向一个共享的平庸不动点，即“共同漂移”而非收敛到更优点；现有证据是经验层面的 peer 同质化观察——DML 中其余 peer 平均成单一集成 teacher 反而更差，OPD-DA 需要 Decision-Attention 差异化加权来缓解等权聚合导致的同质化 [14,7]。该判断尚无定理支撑，属综述推断。

### 7.3 容量失配、模式覆盖与模式搜寻

**散度方向的两种偏向。** forward KL（student 在前，FKL）的期望取在学生支撑上，teacher 为正而学生未覆盖的区域产生覆盖压力，偏 mean-seeking（mode-covering）；reverse KL（teacher 在前，RKL）的期望取在 teacher 支撑上，学生只需在 teacher 高概率峰上逼近，偏 mode-seeking（方向记号见第 2 章式 (2.11)–(2.13)）。后果在两侧可观察：RKL 的 mode-seeking 把优化集中在 teacher 高置信峰上，避免在 teacher 不看好的 token 上分配质量，但倾向压缩生成多样性，teacher 支撑之外的合理备选不被鼓励，并可能改变输出校准 [21]；EOPD 因而按 teacher 熵在高熵 token 上增补 FKL，在精度与覆盖之间平衡 [29]；GKD 在 WMT en→de 消融中对照 FKL/RKL/JSD，观察到 generalized JSD（最优 JSD(0.1)）表现较好，双侧对称、界更紧，在学生表达力不足时更稳健；跨任务结论与数字待核 [3]。

**容量不足时的两种失败。** 【综述判断】学生容量相对 teacher 失配时，失败可分两类：一是“学不像”——学生表达力不足以复刻 teacher 的分布覆盖，支撑集出现缺口，mean-seeking 压力无处安放；二是“学过头”——学生把 teacher 的噪声、过拟合与错误校准一并模仿继承，teacher 自身的缺陷被蒸馏放大。前者对应覆盖缺口，后者对应保真过度；现有工作多在压缩场景下报告前者，后者的系统量化证据不足。

**多 teacher 聚合的容量瓶颈。** 虚拟 teacher 由共享 backbone 的分支即时聚合时，容量受骨干上限约束，分支间共享底层导致多样性有限 [17]；多专家合并（T5）阶段仍需处理专家间冲突，归一化或聚合权重不当时专长可能在合并中被稀释 [16]。聚合结构解决的是“多个信号如何合成监督”，不自动解决合成目标本身的容量与冲突问题。

### 7.4 收敛性与梯度向量场

**Czarnecki 的核心结论。** [2]（A 级全文）[2] 系统比较了 teacher distill、on-policy distill、叠加奖励、熵正则化、N-distill、expected entropy regularised、teacher V reward 等变体。其 Theorem 1 证明：朴素 on-policy 蒸馏更新若不满足 compatibility 条件（即不存在常数 $\alpha_\tau$ 使 $\nabla_\theta\ell(\tau\mid\theta)=\alpha_\tau\nabla\pi_\theta(\tau)$ 几乎处处成立），更新方向的梯度场 Jacobian 不对称，**不构成任何函数的梯度向量场**；叠加环境奖励后动力学可能循环震荡、永不收敛（文中给出两状态反例）。补上修正奖励项

$$
\hat r_t=-\ell\!\left(\pi(\tau_{t+1})\Vert\pi_\theta(\tau_{t+1})\right) \tag{7.3}
$$

后，更新恢复为合法梯度向量场，可与奖励更新安全组合而不损失收敛性；expected entropy regularised distillation 在蒸馏目标中引入策略熵的期望正则项，在收敛保证与学习速度间折中，并在方差性质上优于两个流行替代（显式 entropy bonus 只提高探索倾向、不修复非梯度场结构；teacher V reward 借用 teacher 价值 bootstrap，固定点意义不明确）。

**证据边界。** 上述定理建立在 tabular 策略、强随机性假设与随机 MDP/网格世界实验（1k 次训练平均）之上；深度网络逼近下的对应结论缺失，连续控制证据有限，未覆盖序列模型与 LLM 语境。修正奖励项在高方差 RL 回路中的调参成本、熵正则强度对保真度与探索性的权衡，均无定量刻画。

**LLM 侧的现状：有方差诊断，无收敛定理。** 截至 2026-11，LLM on-policy 蒸馏文献没有给出深度自回归学生的收敛性命题；可定位的稳定化工作都是经验性的：Veto 在 logit 空间构造 teacher–student 几何桥中间目标，抑制低置信 token 上的有害梯度 [36]；Simple-OPD 用 teacher CoT 热身缓解初期 on-policy 状态不稳 [33]；病理分析定位 Student–Teacher Mismatch、Length Exploitation 两类失效并给轻量正则 [32]；受控 token 翻转实验度量 teacher 纠错增益的来源 [37]；公式驱动综述把反馈—更新拆为直接分布损失与 PG 式 log-ratio 两条路线，区分 temporal credit 与 vocabulary routing，但 GAE-OPD、CR-OPD 等仍是假设而非定理 [11]。**研究空白（本综述判断）**：深度自回归策略在 on-policy 分布匹配下的收敛条件、修正项是否需要在序列回路中对应物、长 rollout 上方差与偏差的折中界，均未检索到直接证据。

### 7.5 样本效率与训练成本

**三类成本。** 其一为 rollout 成本：on-policy 设定下每轮更新都要学生自采样序列/轨迹，长序列与多轮 agent 的采样开销显著高于离线 teacher-forced 训练。其二为 teacher 查询成本：白盒访问可拿到完整 next-token logits/动作分布（K1 软监督），黑盒访问只能得到采样输出；全分布匹配依赖白盒，黑盒设定下只能退化为序列级示范（K5）。其三为训练链路成本：离线两阶段需先训完 teacher 再蒸馏，串行等待长；实时/在线拓扑把两阶段并行，但 teacher 训练算力与学生训练算力同时占用。

**已报告的效率数字（按设置分列）。** 策略压缩方向：Rusu 报告单任务策略压缩最高约 15×（部署参数/模型规模口径）[1]；实时策略蒸馏报告蒸馏时间压到原来一半甚至更少、压缩比可达约 1.7%（摘要数字，分游戏设置未核实）[6]；DistilBERT 模型缩减约 40%、推理快约 60% [25]；DistiLLM 报告相对近期 KD 最高约 4.3× 提速（效率基准设定待核）[22]。

**两类收益不得混谈。** 【综述判断】“参数压缩”与“训练算力节省”是两类不同收益：前者指部署时的参数量、显存与推理延迟下降，后者指训练阶段消耗的环境步数、GPU 时长或串行等待减少。压缩比高不等于训练省算力；实时蒸馏省掉的是“先训 teacher”的串行等待，并不消除 teacher 本身的训练开销。跨方法比较时必须先说明数字属于哪一类，把压缩比当作训练效率证据是常见误用。

### 7.6 评测指标

| 指标 | 定义 | 适用域 | 常见误用方式 |
|---|---|---|---|
| 任务回报 / 成功率 | RL 环境累计回报、回合成功率；agent 任务的 Score / Success Rate | A1/A2/A3/A5 | 只报最优种子均值不报方差；把不同奖励归一化口径的分数横向并列；agent 任务把 Score 与 SR 混为一个“总分” |
| 样本效率 | 达到某性能阈值所需环境步数 / 交互回合数 | A1/A2/A3 | 以最终回报代替样本效率；忽略 teacher 预训练步数；不同环境难度下的步数直接比较 |
| 参数与推理延迟 | 参数量、显存、单样本推理时延/吞吐 | A4/A6 | 只报参数量不报延迟；压缩比与推理提速混算；teacher 推理成本不计入部署账 |
| 困惑度 / 校准（ECE） | 序列 perplexity；预期校准误差（ECE）等置信度—准确率偏差 | A4 | 用 PPL 代替任务能力；校准只在单一基准报告；长文本与短序列的 PPL 直接对比 |
| 多样性（熵 / 覆盖率） | 输出分布熵、去重率、候选覆盖度、支撑集覆盖 | A4/A5 | 只报平均熵不报 mode 覆盖；用长度多样性代替语义多样性；RKL 压缩多样性后仍以单一黄金样本命中率为唯一指标 |
| 训练稳定性（方差 / 崩溃率） | 多种子曲线方差、训练震荡、模式崩溃/发散比例 | 全域 | 只展示最优曲线；不报崩溃种子比例；把阶段性震荡当作收敛结论 |
| teacher–student gap | 同基准下 teacher 与 student 的指标差、分布散度 | 全域 | 只比终局 gap 不比达到速度；用不同容量 teacher 的 gap 互相比较；gap 小被直接等同于迁移成功 |
| OOD 泛化 | 训练分布外任务/场景/长度上的保持率 | A4/A5/A2 | 把域内微调结果当 OOD 证据；OOD 集与训练集边界未说明；热身阶段见过的 CoT 分布被当作 OOD |

### 7.7 基准汇总

| 基准 | 域 | 典型指标 | OPD 方法的评测口径 | 口径风险 |
|---|---|---|---|---|
| Atari 2600 | A1 离散游戏 | 人类归一化回报、回合得分、成功率 | DQN/PPO 策略蒸馏、peer 共训；多为学习曲线，部分工作无表格式百分数 [1,6,7] | 起始状态口径不同：人类起始状态（human starts）与空操作起始（null-op / random no-op）分数不可直接比；游戏选择、帧堆叠与奖励归一化各篇不一 |
| MuJoCo / Meta-World | A2 连续控制 | 累计回报、任务成功率 | 集成/双策略蒸馏的连续控制扩展 [19] | 证据多为摘要/文档级；环境子集、动作空间与随机种子未核实；与 Atari 回报不可通约 |
| ALFWorld / ScienceWorld / WebShop | A5 多轮 agent | 任务 Score、Success Rate | turn 级课程介入蒸馏；报告相对 vanilla OPD 的平均相对增益 [4] | 增益为摘要相对均值，分任务数字、学生规模与显著性未核实；三环境外泛化未证；多轮步数与评估协议各篇可能不同 |
| 摘要生成 / 翻译 | A4 序列生成 | ROUGE、BLEU、人工/模型评分 | on-policy 自采样逐 token 监督；散度方向对照 [3,21] | 数据集划分与评分脚本摘要未给出；BLEU/ROUGE 对多样性不敏感；翻译与摘要的散度优劣结论不可互推 |
| 算术 / 数学推理 | A4 推理 | Pass@k、准确率 | 熵感知方向切换、奖励外推、病理分析等 [29,35,32] | Pass@k 的采样数与多数一致性设定影响分数；推理链长度未控制；不同基准的题面难度与验证器口径不一 |

**两侧评测哲学差异。** 【综述判断】RL 侧基准以环境回报与样本效率为核心，关心策略在交互中的累积表现，指标受奖励设计与起始状态口径强烈约束；LLM 侧基准以静态测试集上的任务分数、生成质量与校准为核心，rollout 成本与训练方差通常不作为一等指标。因此 RL 论文报告的“性能更好”与 LLM 论文报告的“质量更高”不在同一度量语言内，跨侧比较只能对照设定结构，不能并列数字。

### 7.8 跨方法比较：怎么读才不失真

跨方法比较存在三条不可比性来源，读表前必须先对齐：

1. **基准与口径。** 环境/数据集、任务划分、指标定义与评估协议不同，分数不可横向并列；同一基准内的数字也需确认是否同设置（同起始状态、同采样数、同评分脚本）。
2. **teacher/student 规模与容量差。** teacher 是冻结大模型、实时策略还是 peer 群体，student 容量与 teacher 的差距大小，直接决定迁移上限与散度方向选择；规模配对不同的结果不能互相印证。
3. **训练预算与超参搜索强度。** 环境步数、rollout 数、学习率/温度/混合系数 $\lambda$/阈值 $\tau$ 等超参的搜索强度不同，最终分数混合了方法效应与调参效应；摘要级工作往往未报告预算与搜索范围。

独立可读的跨方法比较表见 随附《OPD 方法对比表》：该表按五维编码分列方法结构，“报告结果”列只记录可定位的数字并标注设置限定，“局限”列区分作者自述与综述判断；本表正文不重复整张表。阅读顺序建议为先看基准与规模配对，再看指标口径，最后才比较数字；凡证据缺口清单列为缺口的条目，表中一律标注“摘要未给出/未核实”，不得以周边数字推断填充。

### 7.9 本章判断

**证据强度分级如下。** 最厚的是 DRL 理论基准段：[2] 的非梯度向量场判定、修正奖励项与熵正则方差分析有 A 级全文支撑，但适用域限于 tabular/随机 MDP/网格世界，向深度网络与序列策略的推广未被证明。其次是 LLM 侧的现象层证据：exposure bias 缓解、散度方向偏向、多样性压缩、非平稳与方差风险在多篇摘要级工作中被重复观察，但结论依赖各自基准，无统一可比协议，也无收敛性定理。最薄的是两侧理论对接：Czarnecki 的修正项、梯度场分析未被 LLM OPD 综述引用，2026 年公式驱动工作给出的是同构分解与假设；本综述所做的打通是结构对照（访问分布偏差—非平稳监督—模式覆盖—方差诊断），不是已被证明的统一理论。**条件性判断**：在冻结 teacher + 学生自采样设定下，on-policy 分布匹配对训练—推理分布偏差的缓解有多篇经验支持；在实时/peer 共训设定下，非平稳监督与共同漂移风险有结构性理由和局部经验证据，但稳定性保证缺失；在多轮 agent 与多奖励合并设定下，现有证据仅限少数环境与摘要级数字。收敛性理论、深度/序列设定下的修正项对应物、以及跨基准可比的评测协议，是本章确认的三个主要研究空白。

## 8 应用场景与部署实证

### 8.0 导读

本章按 D5 域展开案例与部署实证，与 6.5 互补：6.5 定位形态，本章落到基准、设置与部署约束。证据分级沿用本章口径：A 级仅 Czarnecki 2019 与 OPD-DA 读过全文，DRL 其余条目为 Workshop/摘要级，LLM 2026 工作多为摘要级，verl 为 C 级文档。本章不对跨基准数字排名；口径不同则数字不可比。

### 8.1 离散游戏与 Atari

DRL 策略蒸馏的实证起点是 Rusu et al. 2015：在 Atari 2600 上完成三类部署取向——单任务大 DQN 压缩为小 student、多 teacher 策略合并进单一策略、训练中在线跟踪 Q-learning 策略；摘要级记录单任务压缩最高约 15×，多任务蒸馏策略优于单任务 teacher 与联合训练 DQN（B/abs，表格式数字未复核）[1]。其后沿实时与集成两条线展开：Real-time PD 把 teacher 训练与 student 蒸馏同步推进，摘要记录蒸馏时间减半甚至更少、压缩比可达约 1.7%（B/abs）[6]；Ensemble PD 以多 teacher 集成提供更稳定监督，摘要记录部分任务 student 超过 teacher、泛化与稳健性提升；其损失方向（是否 reverse KL）在可取得原文中未获证实，不作归属断言 [12]；Sun & Zhang 2022 的 EPD/DPD 进一步缓解 ensemble 数据分布失配（C/B/doc，全文未取得）[19]。群体共训一端，OPD-DA 框架记 $T$ 条 peer，实验设定取 3 条策略同环境共训，以 Decision-Attention 差异化组员权重，在 BeamRider、Breakout、SpaceInvaders 上 PPO 与 DQN 学习曲线高于独立训练；全文只给曲线、无表格式百分数（A/full）[7]。

**评测口径差异（部署实证的首要陷阱）**：Atari 评测存在人类起始状态（human start）与 null-op 起始两类协议，开局随机性、有效时长与难度不同；不同论文即使报同一游戏分数，口径不一致则数字不可比。本批库内条目未统一标注协议，第 8 章不据此排列名次；跨工作比较必须先对齐起始状态协议、帧堆叠与奖励归一化。

### 8.2 连续控制与机器人

**研究空白（显式标注）。** 本批库内没有连续控制或机器人场景下 ensemble/peer 蒸馏的代表工作：Czarnecki 2019 的连续控制讨论停留在理论基准与网格世界/tabular 设定 [2]；Sun & Zhang 2022 虽含连续控制任务，但 IEEE 全文未取得，结论待复核 [19]。可作对照的是模仿学习谱系 DAgger：在 learner 当前访问状态上迭代收集专家标注，归约到 no-regret 在线学习，误差累积为 $O(\epsilon T^2)$ 量级（综述转述）；它需要可查询专家、不提供分布级软监督，不是 OPD 方法 [20]。综述判断：连续控制上高斯/混合策略分布对齐、价值迁移与样本效率之间的权衡，目前缺少同行评议实证；把 Atari 上的分布蒸馏结论外推到连续动作空间需谨慎。该空白也意味着连续控制 OPD 在动作连续性约束下的散度选择与样本效率，尚无库内实证可对照。

### 8.3 多智能体与自博弈

库内自博弈边界案例是 SPIN：SFT 起步后模型与自身历史实例对弈，辨别自生成响应与人工示范，序列级偏好损失（DPO 式）更新；摘要记录多基准提升、可超过补充 GPT-4 偏好数据的 DPO，理论上全局最优仅在策略对齐目标分布时达到（B/abs）[27]。它与 OPD 的边界在于：没有外部 teacher 分布监督，teacher 是自身历史版本，归 T7 退化情形。相邻的群体共训形态是 OPD-DA 三 peer 协作互教，peer 间共享环境状态并差异化加权 [7]。**部署级难点**：多智能体信用分配——联合结局如何归因到单个 agent 的单步动作——在蒸馏语境下被放大：蒸馏信号若按群体轨迹折算，无法区分哪个 peer 该被对齐；本批没有按 agent 拆分蒸馏优势的证据。自博弈课程中 teacher 角色（历史版本/对手池）何时强于 student、何时成为瓶颈，也缺少系统分析；群体共训与自博弈的评测同样缺少统一的对手强度协议。

### 8.4 LLM 压缩与指令微调

LLM 侧实证链从离线序列蒸馏延伸到 on-policy：SeqKD 在 NMT 上以 teacher 译文做序列级监督，学生速度约 10× 于 teacher，相对无 KD 基线 greedy/beam 分别 +4.2/+1.7 BLEU，剪枝后参数量约 1/13、BLEU −0.4（B/abs）[26]；DistilBERT 以 LM、蒸馏、cosine 三损失压缩 40% 参数，摘要记录保留 97% 语言理解、快 60%（B/abs）[25]。on-policy 阶段：GKD 让学生在自生成序列上接受 teacher 逐 token 监督，按 $\lambda$ 在自生成序列与数据集序列间做序列级混合，FKL/RKL/JSD 对照并可接 RLHF（B/abs，数据集与百分数待核）[3]；MiniLLM 以 reverse KL 做 on-policy 优化，摘要报告生成更精、exposure bias 更低、校准更好（B/abs）[21]；DistiLLM 以 skew KL 与自适应 off-policy 提升输出利用效率，摘要记录相对近期 KD 最高 4.3× 提速（B/abs，基准设定待核）[22]；EOPD 按 teacher 熵在 RKL/FKL 间切换，六个数学推理基准上 Pass@8 相对基线 OPD +1.37/+2.39/+5.05（0.6B/1.7B/4B，B/abs）[29]。

**硬前提评述**：主流 token 级白盒 logits 蒸馏要求 teacher 可暴露逐 token 概率或 logprob；黑盒 teacher 只能返回文本，分布载体不可得，监督退化为序列级 K5 示范模仿（见 6.3.5）。部署成本集中在学生 rollout 生成与 teacher 逐轮推理两段，on-policy 设定下 teacher 查询率高，是 A4 主要开销来源。

### 8.5 工具调用、规划与多轮 agent

多轮 agent 的实证代表是 Guided-OPD：Qwen3 student 由 Qwen3-30B-A3B teacher 按 turn 介入，介入概率随课程衰减到 0；在 ALFWorld、ScienceWorld、WebShop 上，摘要记录相对 vanilla OPD 的 Score 平均相对增益 21.1%、Success Rate +25.5%，小 student 增益更大（B/abs，分任务分数与学生规模未核实）[4]。SMOPD 走 Specialize-and-Merge 两阶段：先按互补/冲突奖励配置训练多个专用 teacher，再 OPD 合并进单一 student，token 级多 teacher 加权混合；摘要记录在 1.5B/3B/7B backbone 上优于 GDPO，具体分数未核实（B/abs）[16]。

**部署级难点**有二。其一，跨轮误差累积：前几轮小偏差改变后续上下文，介入轮次之外的漂移逐轮放大；turn 级门控即对此的工程回应。其二，teacher 何时退出：衰减过快，student 未学稳即暴露于自生成错误；过慢则保留 serving 成本，退化为准在线监督。退出后纯 on-policy 稳定性依赖衰减安排，本批尚无跨环境退出准则。

### 8.6 部署受限场景（工业控制、无线调度、端侧）

**研究空白（显式标注）。** 本批未检索到工业控制、无线资源调度或端侧部署上 OPD 的同行评议实证；库内相邻条目均为离线压缩或分布式训练：Model Compression 在 KDD 表格/网页类任务上把大型 ensemble 压成小网络（B/abs）[30]；Anil 2018 以并行副本互教在 SGD 加并行失效后，借助额外并行度在大数据集上取得约两倍拟合速度（非固定 wall-clock 加速），服务于分布式训练而非端侧策略部署（B/abs）[13]。

可论述的部署约束（综述判断，非实证结论）：受限场景的部署预算可分解为 student 本地成本与 teacher 查询成本两项，

$$C_{\mathrm{deploy}}=C_{\mathrm{student}}+\rho\,C_{\mathrm{teacher}},\qquad \rho=\frac{\text{teacher 查询次数}}{\text{student 决策次数}} \tag{8.1}$$

在线/on-policy 蒸馏若保持高 $\rho$，teacher 推理与通信即违反端侧延迟与带宽预算；工程上需降低查询频率、缓存 teacher 输出或改用滞后/静态 teacher。C 级工程证据：verl 文档把 teacher logprob 计算放在独立资源池，student 优化复用 PPO/GRPO worker，支持多 teacher 与异步 trainer 三阶段重叠调度 [23]；该证据只支撑“框架如此设计”，不支撑受限部署收益。

### 8.7 本章判断

综述层面的条件性判断如下。**第一，应用侧的真实瓶颈首先是 teacher 可得性与评测不可比，而非蒸馏算法本身。** teacher 是否白盒、能否暴露 logits、可查询次数与成本，决定可选载体与目标函数；Atari 起始协议、LLM 基准与规模设定不统一，使跨方法数字无法横向排名。**第二，证据分布严重不均**：A1 离散游戏与 A4 LLM 压缩有连续方法链，A2、A3、A6 基本处于空白或仅有谱系对照。**第三，部署级问题尚未被系统回答**：teacher 生命周期与退出准则、serving 成本、跨轮误差累积、非平稳 teacher 下的监督可靠性，在库内多为工程经验或摘要级主张。后续实证应在同基准、同口径下报告 teacher 查询率、student 容量与延迟成本，而非只报任务分数。

## 9 挑战、开放问题与前沿方向

### 9.0 导读

本章把在册问题归为四类：**监督可用性**（9.1、9.3）、**群体动力学**（9.2）、**信用分配**（9.4）、**工程约束**（9.5、9.6），分别对应第 4 章矩阵中 T1、T2、T5、T6/S4、A6 等空白格位。证据最厚的是 DRL 理论基准与少量全文工作，最薄的是深度/序列收敛命题与受限部署实证，判断见 9.9。

### 9.1 弱或非平稳 teacher 的稳定监督

**已有证据。** T1 同步拓扑下 teacher 仍在训练，学生追赶移动目标，监督非平稳；实时蒸馏以省时间为首要目标，摘要未报告训练方差与退化影响 [6]（B/abs）。缓解手段：ensemble 多成员分布压低方差 [12]；EMA/lagged teacher 滞后平均 [15]；Veto 构造 logit 几何桥抑制低置信有害梯度 [36]；Simple-OPD 的 teacher CoT 热身 [33]（均 B/abs）。

**未解之处。** 其一，teacher 何时退出无准则：热身长度、α、介入阈值均逐环境调参，无可靠性判据。其二，teacher 噪声、过拟合与错误校准会被继承并放大；翻转实验度量了纠错增益 [37]，但未成状态级指标。现有方法解决不了的原因：默认 teacher 为高质量锚点，监督强度不随局部可信度变化，劣化时无降级保护。

**可行切入点。** 在线估计可靠性（校准误差、奖励一致性、纠错增益），按可信度缩放强度，不可靠时回退自监督或数据分布：

$$
g_t=\sigma\!\left(\beta_0+\beta_1\,\mathrm{reliability}(q_\phi\!\mid c_t)\right),\quad L=L_{\mathrm{task}}+g_t\,\gamma L_{\mathrm{KD}}, \tag{9.1}
$$

度量先在 [37] 翻转框架上扩展为状态级指标，再接入 T1/T3 对照。

### 9.2 peer 多样性与集体同质化

**已有证据。** 对称 peer 互教无外部大容量锚点；DML 中其余 peer 平均成单一集成 teacher 反而更差 [14]；OPD-DA 以 Decision-Attention 差异化加权缓解等权聚合同质化 [7]（A/full）；PCL 以 mean teacher 叠加协作分支缓解误差累积 [15]（均 B/abs）。

**未解之处。** 其一，多样性无统一度量：分布间距、特征距离、回报轨迹差异各说各话，无法跨工作比较。其二，同质化是否必然损害性能未证：DML 劣化可能来自共享容量与优化耦合；【综述推断】对等动力学缺固定点，可能追踪到共享平庸不动点，无定理支撑。其三，DRL 侧 T2 主码在册仅一篇，证据链不闭合。现有方法解决不了的原因：注意力加权只改聚合权重，不强制成员保持差异，缺“多样性—性能”受控对照。

**可行切入点。** 显式多样性正则（成员间分布或特征间距下界）叠加角色分工（探索/利用、专长划分），对照等权互教、注意力加权与正则化三组，报告回报曲线、成员分歧度与最终性能。

### 9.3 多 teacher 冲突与权重学习

**已有证据。** SMOPD 采用 Specialize-and-Merge：先训多个 reward-specialized teacher，再以 token 级加权混合在线蒸馏合并进单一 student [16]（B/abs）；Uni-OPD 以双视角与 outcome margin 校准 token 指导与结果奖励序一致 [34]（B/abs）；KDCL 以 ensemble 软 logits 构造虚拟 teacher [18]（B/abs）。

**未解之处。** 其一，冲突奖励下权重是否存在理论最优未证：现有权重为静态归一化或经验路由，逐样本与逐 token 粒度取舍无结论。其二，合并后专长是否被平均掉缺保留度度量；摘要级工作未报告专长在 student 上的可恢复性。其三，T5×S1 格位空白，现有 T5 方法全部落在 S2。现有方法解决不了的原因：合并目标只约束混合分布与学生的拟合误差，不显式约束能力保留与冲突分解。

**可行切入点。** 逐 token / 逐状态路由替代全局归一化，引入专家分布分歧度作为冲突度量；报告各专长子任务分数保留率与覆盖度，区分“互补合并成功”与“冲突被平均消解”。

### 9.4 长轨迹误差累积、teacher 干预课程与分布漂移

**已有证据。** DAgger 在学习者访问状态上迭代聚合专家示范，是 S4 谱系源头 [20]（B/abs）；Guided-OPD 按 turn 介入并课程衰减退出概率，缓解跨轮漂移，相对增益为摘要均值，分任务数字未核实 [4]（B/abs）；GKD 以学生自采样状态缓解 exposure bias [3]（数字待核）。7.1 节转述：归约假设下单步误差 ε 在长度 T 轨迹上复合为 O(εT²) 量级，序列设定下是否同阶未见证据。

**未解之处。** 其一，退出后回落机制未拆解：状态漂移、对 teacher 轮次的记忆依赖、能力未学稳三种成因各占多少，现有课程无法区分。其二，跨轮信用分配缺轨迹级价值估计：结局成败无法归因到早期介入决策。其三，介入课程逐环境调参，无通用退出准则；T6×S1、T6×S2 与 S4 列均空白。现有方法解决不了的原因：介入调度被当作超参曲线，不与状态风险挂钩，也无轨迹级回报回传通道。

**可行切入点。** 可学习介入调度：按状态不确定性与风险分闸门控，而非固定衰减；配合轨迹级价值估计（return-to-go 或基线修正）回传结局信用，对照固定课程、DAgger 式聚合与学习调度三组。

### 9.5 通信、分布式并行与部署成本

**已有证据。** codistillation 对端预测来自彼此交换的陈旧 checkpoint，异步可用上万步前的预测、大批次同步约陈旧数十步；作者经验判断预测对参数精度不敏感，陈旧性换取通信节省 [13]（B/abs）。verl 文档把 teacher logprob 放在独立资源池，student 优化复用 PPO/GRPO worker，支持多 teacher 与异步 trainer 三阶段重叠 [23]（C/doc，只支撑“框架如此设计”，不支撑收益）。

**未解之处。** 其一，teacher serving 的显存与带宽在端侧、工业控制、无线调度等 A6 场景不可行，本批未检索到该域同行评议实证。其二，工程证据只描述接口与调度，查询率、缓存命中率、延迟等成本指标未进入评测。现有方法解决不了的原因：在册方法链集中于 A1 与 A4，部署约束未作为一等设计目标。

**可行切入点。** teacher 量化与输出缓存、离线 logits 预生成、滞后 teacher 降频；受限场景把 teacher 推理与通信计入部署预算，分项报告查询率、显存、延迟与 student 本地成本。

### 9.6 评测与可复现性

**已有证据。** 跨方法不可比有三条来源：基准与口径、规模与容量配对、训练预算与超参搜索强度（7.8 节）；Atari 的 human start / null-op 起始协议、LLM 基准与规模各自为政，分数不能并列。公式驱动综述给出反馈—更新分解、actionability 诊断与 reporting checklist [11]；Song & Zheng 综述同样把 teacher reliability 与评估协议列为开放问题 [10]。

**未解之处。** 其一，本领域尚无统一协议与报告清单：摘要级工作普遍不报方差、种子数、teacher 预训练步数与查询预算。其二，未核实题录清单 所列一批 2025–2026 工作（OPSD、SDFT、SDPO 等）题录未核实，据综述提及，不作论据，名录可复现性不足。现有工作解决不了的原因：DRL / 视觉 OKD / LLM 三支指标语言不同，RL 看回报与样本效率、LLM 看静态测试集质量，缺跨侧对齐的最小报告集。

**可行切入点。** 对齐 [11] checklist，提出最小报告集：五维编码（D1–D5）、teacher 白盒/黑盒可得性、规模与预算、指标口径与起始协议、多种子方差、查询率与部署成本；同基准内可比，跨侧只对照结构不并列数字。

### 9.7 五个可研究方向

#### 9.7.1 自适应 teacher 选择与退出

**问题。** teacher 全程是否同等可靠、何时退出，目前没有可学习机制，门控与课程均靠人工调参。**已有基础。** EMA 稳定化 [15]、Veto 低置信抑制 [36]、Simple-OPD 热身 [33]、Guided-OPD turn 级衰减 [4] 分别覆盖平稳化、置信门控与阶段退出三个环节。**实验设计。** 在 T0/T1/T3/T6 拓扑上实现状态级可靠性估计（校准误差、奖励一致性、纠错增益），门控强度并自动决定退出时点；对照固定热身、固定课程与学习门控，记录退出后回落曲线与信号校准度。**预期风险。** 可靠性估计本身高方差、状态级标签稀缺；门控过度保守会退回自蒸馏上限；估计器在分布漂移时可能失效，需回退保护。

#### 9.7.2 可验证蒸馏：verifier 反馈与蒸馏的耦合

**问题。** 现有蒸馏多迁移 token/动作分布，正确性验证信号（格式检查、工具 schema、答案校验）作为辅助载体 K6 的在册条目很少。**已有基础。** Distilling step-by-step 以 rationale 辅助信号监督 [28]（B/abs）；verl 文档支持任务奖励进入联合损失 [23]（C/doc）；公式驱动综述把反馈拆为分布损失与 PG 式 log-ratio 两路线 [11]。**实验设计。** 在 agent / 数学推理任务接入可执行 verifier，把验证结果作为 token 级权重或轨迹级回报，与 K1 分布蒸馏联合优化；对照纯分布蒸馏、纯 verifier RL 与耦合三组，报告正确率、格式合规率与验证覆盖率。**预期风险。** verifier 覆盖不全时错误反馈误导蒸馏；验证信号方差高于分布信号；利用校验边界的奖励黑客行为可能被学生继承。

#### 9.7.3 收敛性保证：从向量场结论到深度网络与序列模型

**问题。** Czarnecki 的非梯度向量场判定与修正奖励项建立在 tabular 策略与随机 MDP 上，深度网络逼近与自回归序列策略下的对应结论缺失。**已有基础。** [2]（A/full）给出 Theorem 1 向量场条件、修正奖励项 $\hat r_t$ 与熵正则方差分析；7.4 节已梳理其向 LLM 侧未延伸的边界。**实验设计。** 先在浅层可分析网络与短序列上检验 compatibility 条件是否成立、修正项对应物是否恢复梯度场结构；再在深度自回归学生上测量更新方向 Jacobian 对称性与循环震荡，对比朴素 on-policy 蒸馏、叠加奖励与熵正则变体。**预期风险。** 深度网络更新方向本就非凸可分析，定理可能只给局部近似条件；长 rollout 上方差与偏差折中界难闭合；结论易被超参与规模混淆。

#### 9.7.4 跨域 / 跨模态策略迁移

**问题。** 在册方法集中于 A1 离散游戏与 A4 LLM 压缩，A2 连续控制、A3 多智能体、A6 受限部署基本空白；两支谱系的迁移形态未打通。**已有基础。** Rusu 多任务策略合并 [1]；EPD 集成教师触及连续控制（全文未取得，待复核）[19]（C/B/doc）；GKD 式自采样框架可迁移到序列策略 [3]。**实验设计。** 选一对相邻域（如离散→连续控制、文本 agent→多模态 VLA），固定蒸馏目标与载体，改变状态/动作空间；测量迁移成功率、样本效率与能力缺口，识别哪类载体（K1 分布 / K2 价值 / K3 特征 / K5 序列）跨域保留最好。**预期风险。** 跨域容量失配严重时学生学不像；动作空间不可比使分布对齐无定义；不同域基准口径不同，结果难横向比较。

#### 9.7.5 安全与对齐：蒸馏是否传播 teacher 的有害行为

**问题。** 学生拟合 teacher 分布时，teacher 的偏见、有害输出与错误校准是否被保真继承，在册文献缺系统评测。**已有基础。** 7.3 节区分“学不像”与“学过头”两类失败，后者即保真过度，但量化证据不足；RKL mode-seeking 倾向压缩多样性 [21]（B/abs）；EOPD 按熵切换散度方向 [29]（B/abs）。**实验设计。** 构造带受控缺陷（偏见样本、有害片段、错误校准）的 teacher，同 student 容量下对比 FKL/RKL/JSD 与熵正则目标，度量有害行为继承率、校准偏差与多样性保留；再检验可靠性门控（9.1）能否阻断缺陷传播。**预期风险。** 安全评测集合难构造且易过时；缺陷可能经任务数据间接进入而非蒸馏路径；散度方向与安全的关系可能随任务域反转，结论不宜外推。

### 9.8 研究空白清单表

> “对应空格”标注第 4 章矩阵读数；证据强度沿用 A/B/C/D 与“综述推断”。

| 编号 | 空白 | 已有证据（key） | 为什么难 | 可行切入点 | 证据强度 |
|---|---|---|---|---|---|
| G1 | T1×S2 / T1×S3：实时同步 teacher 附着于学生自采样或混合采样 | [6]（T1×S1，B/abs）；[2]（on-policy 变体对照，A/full） | 实时目标非平稳与学生自采样分布漂移叠加，双时间尺度耦合 | T1 拓扑引入 lagged 门控，对照 T0×S2 测量非平稳代价 | B |
| G2 | T4×S2：on-the-fly 集成虚拟 teacher 与学生自采样 rollout 结合 | [17]、[12]、[19]（均 T4×S1） | 集成成员相关性高时聚合增益有限，自采样状态下成员访问分布更分散 | 分支集成 + 学生 rollout 联合实验，测集成方差与状态覆盖 | B/C |
| G3 | T5×S1：多专家 teacher 在 teacher 轨迹上监督 | [16]、[34]（均 T5×S2，B/abs） | 专家轨迹一侧样本利用率低，专长与状态归属难对齐 | 补 T5×S1 对照条目，比较专家轨迹与学生 rollout 两种来源 | B |
| G4 | T6×S1 / T6×S2：纯 teacher 轨迹或纯学生采样下的课程介入 | [4]（T6×S3 唯一在册，B/abs） | 介入调度需与状态风险挂钩，纯采样条件下无混合缓冲 | 学习式介入闸门（9.4），分别在 S1/S2/S3 对照 | B |
| G5 | S4 列：DAgger 式迭代聚合在 OPD 家族内无直接方法 | [20]（谱系源头，B/abs） | 聚合软标签与迭代专家标注的机制对应关系未建立 | 在学生访问状态上迭代聚合 teacher 软分布，对照固定监督 | B |
| G6 | T7×S1：自蒸馏退化拓扑与 teacher 轨迹结合 | [27]（T7×S2，B/abs） | 无外部分布锚点时上限受初始示范约束 | 历史版本 teacher 与轨迹级示范混合，检验自蒸馏边界 | B |
| G7 | K2×L7（LLM 侧）：Q/advantage 本身作为迁移对象并按优势加权 | [2]、[7]（DRL 侧）；[24]、[32]（LLM 侧载体仍为 K1，B/abs） | 序列模型价值估计方差大，token 级优势归因不清晰 | 价值作为副载体接入 L7 路由，对照 K1-only 方案 | B |
| G8 | K4 整行：关系型 / 对比知识作为显式蒸馏载体 | 矩阵二 K4 行全空 | 关系结构在策略与序列中的表达、与分布损失的联合优化均无在册方案 | 对比式表征对齐作为副损失，检验对泛化与多样性的作用 | 空白（无在册证据） |
| G9 | L5 整列：top-k / 截断支撑集散度 | [11] 综述线索提及；[23] 接口配置（C/doc）；[29] 熵感知切换为附加超参 | 截断阈值引入额外超参，支撑集变化时散度界不紧 | 形式化截断散度目标并对照 FKL/RKL/JSD | C/D |
| G10 | K3×L7/L8：特征对齐与优势加权或 RL 联合回路结合 | [15]、[7]（K3 仅配 L1/L4 拟合目标） | 特征空间与回报回路尺度对齐困难，联合优化易互相干扰 | 特征辅助损失接入 L8 回路，调特征权重并报告回报影响 | B/A |
| G11 | A2 / A6：连续控制、机器人、工业与端侧部署的 OPD 实证 | [19]（全文未取得）；[30]、[13]（离线/训练加速相邻对照） | 部署约束强、样本成本高，teacher serving 成本不可行；缺同行评议实证 | 受限预算下的降频、缓存、离线预生成，分项报告成本指标 | C/B |
| G12 | 评测协议与最小报告集：跨方法不可比，方差与预算普遍缺失 | [11] checklist；[10] 开放问题；证据缺口清单中的数字缺口清单 | 三支谱系指标语言不同，摘要级工作不报设置与方差 | 见 9.6 最小报告集，先同基准内可比、跨侧只对照结构 | A/B |

### 9.9 本章判断

**预计两年内可取得实质进展的三条挑战。** 其一，**评测与最小报告集（9.6 / G12）**：协议与清单属共识性工作，不依赖新理论，已有 [11] checklist 为基础；强度 B。其二，**teacher 可靠性估计与门控（9.1 / G1）**：状态级可信度可在翻转实验框架上扩展为度量，路径清晰；强度 B（端到端门控未证）。其三，**部署降本手段（9.5 / G11）**：量化、缓存、离线 logits 预生成属可组合方案，门槛不在理论；强度 C/B。

**结构性难题（两条）。** 其一，**多 teacher 冲突的权重理论最优与能力保留（9.3 / G3）**：涉及冲突奖励下的分解可识别性与专长保留度量，无现成理论框架；强度 B。其二，**长轨迹跨轮信用分配与退出准则（9.4 / G4、G5）**：轨迹级价值估计在长 rollout 上方差大，回落机制拆解需可控实验，且与 9.7.3 未决理论相连；强度 B。收敛性保证（9.7.3）同属此类：深度/序列梯度场命题短期难闭合，证据仅及 tabular/网格世界（A 级边界清晰）。

**总体条件性判断。** 截至基准日，在册证据仅支持：冻结 teacher + 学生自采样下 on-policy 分布匹配缓解分布偏差有经验支持；实时/peer 共训的非平稳与共同漂移风险有结构性理由和局部观察；多轮 agent 与多奖励合并仅有少数环境的摘要级数字。本章空白首先是在册证据空白，不等于领域不可行。

## 10 结论

本综述把 DRL 在线策略蒸馏与 LLM on-policy 蒸馏两支谱系纳入同一五维框架，梳理五条历史谱系、评述 16 篇基干论文，并并置对照两侧理论与评测证据。以下判断按证据强度分级：A 级有定理或全文可核，B 级多篇摘要级材料一致，C 级单一工程文档或二手线索；每条附成立条件与边界。

**判断一：“online”与“on-policy”是两条独立判定轴，混用是本领域最普遍的术语错误。**（A 级，定义约定；第 2 章形式化）online 约束 teacher 是否同步演化（拓扑），on-policy 约束监督状态是否来自学生当前策略（采样分布）；一个方法可以 online 而 off-policy，也可以 on-policy 而 offline。**条件性**：序列级混合采样落在两轴之间的边界格，各文献对“纯 on-policy”的阈值口径不一；纯学生采样记 S2、混合记 S3 是本综述约定，实证依据有限。

**判断二：在册证据在矩阵上高度分簇——DRL 集中在实时/peer 共训与 teacher 轨迹一侧，LLM 集中在冻结 teacher 与学生自采样一侧，两支几乎不共享格位。**（B 级，基于第 4 章矩阵的在册统计）这一不重叠首先是在册覆盖的结构性事实，不代表机制上不可互通；现有综述也未提供跨支对照实验。**条件性**：2026 年 agent 方向新工作题录尚未逐条核实，补检后 T1×S2、T5×S1 等空格可能被填充；补检完成前，不能把“空格”解读为“机制不可行”。

**判断三：冻结 teacher + 学生自采样设定下，on-policy 分布匹配缓解训练—推理分布偏差有多篇经验支持；但收敛性保证只在 tabular/网格世界尺度被证明过。**（DRL 理论 A 级；LLM 经验 B 级）Czarnecki 等证明朴素 on-policy 更新叠加奖励不构成梯度向量场，修正奖励项可恢复梯度场，但定理建立在 tabular 策略、强随机性假设与随机 MDP 上；深度网络逼近、连续控制与自回归序列策略下的对应结论缺失。**条件性**：“on-policy 优于 off-policy”的报告来自各自基准，跨任务、跨容量差不一定成立；散度方向优劣不可跨基准排名。

**判断四：散度方向选择（FKL/RKL/JSD）没有普适排序，优劣依赖任务形态、容量差与熵分布。**（B 级，多篇摘要级工作一致观察）FKL 偏 mode-covering、RKL 偏 mode-seeking，JSD 双侧对称且界更紧；RKL 模式寻求倾向压缩生成多样性，高熵 token 上信号不稳。**条件性**：现有结论多来自各自基准；熵感知方向切换只在数学推理域验证，长序列、多轮 agent 与代码生成场景的选择准则尚未形成。

**判断五：非平稳 teacher 与 peer 共同漂移是在线/共训拓扑的结构性风险，但稳定性保证缺失。**（B 级 + 综述推断）实时同步 teacher 目标全程移动，peer 互教缺少外部固定锚点，互相追踪可能把群体拉向共享平庸不动点；DML 反向消融与 OPD-DA 差异化加权提供了局部经验证据，但“对等动力学必然收敛到平庸不动点”尚无定理支撑。**条件性**：视觉分类域证据较厚，DRL 连续控制与 LLM 策略域仅有局部观察，多样性量化准则未建立。

**判断六：应用侧的真实瓶颈首先是 teacher 可得性与评测不可比，而非蒸馏算法本身。**（B 级，第 7、8 章对照）teacher 是否白盒、能否暴露 logits、可查询次数与成本，决定可选载体与目标函数；Atari 起始协议、LLM 基准与规模设定不统一，跨方法数字无法横向排名。**条件性**：库内 A2/A3/A6 基本空白，本判断主要由 A1 离散游戏与 A4 LLM 两域证据支持，外推需谨慎。

**判断七：L8（与 RL 奖励或任务损失联合优化）在 2024 年后成为主流，直接动机是自采样 rollout 上的监督可用性，而非已被证明的理论优越性。**（B 级）纯分布匹配在长序列与多轮场景监督稀疏，工程上依托可验证奖励或 outcome 信号提供稠密监督；联合目标的收敛与偏差边界多为摘要级证据。**条件性**：蒸馏权重与奖励权重失配时两目标互相拉扯；reference model 依赖 teacher 预 RL 版本可访问性。

**判断八：agent 多轮蒸馏与多奖励专家合并仍处早期，代表方法不足，跨轮信用分配与退出准则缺系统证据。**（B 级，摘要级数字）turn 级课程介入缓解跨轮误差累积的报告增益仅在三环境验证；多奖励合并的专长保留度、冲突奖励归一化缺保留度度量。**条件性**：21.1% / 25.5% 等相对增益为摘要均值，分任务分数、学生规模与统计显著性未核实；三环境之外的泛化未证，不得外推。

### 10.1 给研究者的建议

1. **先对齐口径再提方法**：首次出现处标明五维定位码（T/S/K/L/A），显式声明监督状态来自谁的策略、teacher 是否同步演化；online 与 on-policy 分开陈述，避免同一标签指代两条不同轴。
2. **优先补收敛性与跨域空白**：在浅层网络与短序列上检验 compatibility 条件与修正项对应物；向连续控制、多智能体与受限部署补可比实证。
3. **报告可比的最小信息集**：同基准内报告多种子方差、teacher 预训练步数与查询预算、规模配对与指标口径；压缩比与算力节省分列。

### 10.2 给工程实践者的建议

1. **先评估 teacher 可得性再选载体**：白盒 teacher 可得逐 token/动作分布时用 K1 软监督；黑盒 teacher 只能退化为序列级示范（K5）；规划预算时把 teacher 查询率 $\rho$ 计入部署成本，必要时降频、缓存输出或改用滞后/静态 teacher。
2. **按任务风险选择散度并监控多样性**：需要覆盖多峰输出时偏向 FKL/JSD，追求精确模仿时可用 RKL，但须同步监控输出熵与模式覆盖，防止 RKL 压缩多样性；高熵 token 上考虑自适应方向切换。
3. **共训/在线拓扑先做稳定性兜底**：采用 EMA 滞后 teacher、集成聚合或热身课程抑制非平稳波动；agent 场景把退出时点与状态可靠性挂钩，保留退出后回落监测。

## 参考文献

> 共 37 个唯一引用键；证据等级 A＝全文已读，B＝摘要/题录级，C＝官方框架文档，D＝二手线索。

[1] **rusu2015policy**（2015）. Andrei A. Rusu, Sergio Gomez Colmenarejo, Caglar Gulcehre, Guillaume Desjardins, James Kirkpatrick, Razvan Pascanu, Volodymyr Mnih, Koray Kavukcuoglu, Raia Hadsell. *Policy Distillation*. 投稿 ICLR 2016（arXiv v2 2016-01-07）. arXiv:1511.06295. https://arxiv.org/abs/1511.06295. 证据等级：A / full。
[2] **czarnecki2019distilling**（2019）. Wojciech Marian Czarnecki, Razvan Pascanu, Simon Osindero, Siddhant M. Jayakumar, Grzegorz Swirszcz, Max Jaderberg. *Distilling Policy Distillation*. AISTATS 2019. arXiv:1902.02186. https://arxiv.org/abs/1902.02186. 证据等级：A / full。
[3] **agarwal2024gkd**（2024）. Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist, Olivier Bachem. *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*. ICLR 2024. arXiv:2306.13649. https://arxiv.org/abs/2306.13649. 证据等级：B / abs。
[4] **li2026guidedopd**（2026）. Gengsheng Li, Mao Zheng, Mingyang Song, Ruiqi Liu, Tianyu Yang, Jie Sun, Qiyong Zhong, Haiyun Guo, Junfeng Fang, Dan Zhang, Jinqiao Wang. *On-Policy Distillation with Curriculum Turn-level Guidance for Multi-turn Agents（Guided-OPD）*. arXiv preprint（v3 2026-11-09）. arXiv:2606.15912. https://arxiv.org/abs/2606.15912. 证据等级：B / abs。
[5] **hinton2015distilling**（2015）. Geoffrey Hinton, Oriol Vinyals, Jeff Dean. *Distilling the Knowledge in a Neural Network*. NIPS 2014 Deep Learning Workshop（2015 arXiv 版）. arXiv:1503.02531. https://arxiv.org/abs/1503.02531. 证据等级：B / abs。
[6] **sun2019rtpd**（2019）. Yuxiang Sun, Pooyan Fazli. *Real-time Policy Distillation in Deep Reinforcement Learning*. NeurIPS 2019 Workshop on ML for Systems. arXiv:1912.12630. https://arxiv.org/abs/1912.12630. 证据等级：B / abs。
[7] **yu2024opdda**（2024）. Xinqiang Yu, Chuanguang Yang, Chengqing Yu, Libo Huang, Zhulin An, Yongjun Xu. *Online Policy Distillation with Decision-Attention*. IJCNN 2024（IEEE Xplore doc 10651412，30 June–5 July 2024）；arXiv Comments 字段为空. arXiv:2406.05488. https://arxiv.org/abs/2406.05488. 证据等级：A / full。
[8] **gou2020kd**（2020/2021）. Jianping Gou, Baosheng Yu, Stephen John Maybank, Dacheng Tao. *Knowledge Distillation: A Survey*. International Journal of Computer Vision (2021). arXiv:2006.05525 ；DOI: 10.1007/s11263-021-01453-z. https://arxiv.org/abs/2006.05525. 证据等级：A / full。
[9] **mansourian2025survey**（2025）. Amir M. Mansourian, Rozhan Ahmadi, Masoud Ghafouri, Amir Mohammad Babaei, Elaheh Badali Golezani, Zeynab Yasamani Ghamchi, Vida Ramezanian, Alireza Taherian, Kimia Dinashi, Amirali Miri, Shohreh Kasaei. *A Comprehensive Survey on Knowledge Distillation*. TMLR 2025（102 页，10 图，17 表；v2 2025-10-11）. arXiv:2503.12067. https://arxiv.org/abs/2503.12067. 证据等级：A / full。
[10] **song2026opdsurvey**（2026）. Mingyang Song, Mao Zheng. *A Survey of On-Policy Distillation for Large Language Models*. Work in Progress（v5 2026-10-21）. arXiv:2604.00626. https://arxiv.org/abs/2604.00626. 证据等级：A / full。
[11] **zhang2026formula**（2026）. Bowen Zhang. *A Formula-Driven Survey and Research Agenda for On-Policy Distillation*. arXiv preprint（v1 2026-06-22；abs 页未给出作者单位）. arXiv:2606.22793. https://arxiv.org/abs/2606.22793. 证据等级：A / full。
[12] **sun2020ensemble**（2020）. Yuxiang Sun, Pooyan Fazli. *Ensemble Policy Distillation in Deep Reinforcement Learning*. AAAI 2020 Workshop on Reinforcement Learning in Games（AAAI20-RLG, paper 34）. 无 arXiv 预印本（未检索到）；损失方向（是否 reverse KL）在可取得的原文中未获证实，本文不作归属断言. http://aaai-rlg.mlanctot.info/2020/papers/AAAI20-RLG_paper_34.pdf ；https://www.pooyanfazli.com/publications/Sun_AAAI20W.pdf. 证据等级：B / abs。
[13] **anil2018large**（2018）. Rohan Anil, Gabriel Pereyra, Alexandre Passos, Robert Ormandi, George E. Dahl, Geoffrey E. Hinton. *Large Scale Distributed Neural Network Training through Online Distillation*. arXiv preprint（v2 2020-08-20）. arXiv:1804.03235. https://arxiv.org/abs/1804.03235. 证据等级：A / full。
[14] **zhang2018deep**（2018）. Ying Zhang, Tao Xiang, Timothy M. Hospedales, Huchuan Lu. *Deep Mutual Learning*. CVPR 2018, pp. 4320–4328. DOI: 10.1109/CVPR.2018.00454；arXiv:1706.00384. https://arxiv.org/abs/1706.00384. 证据等级：A / full。
[15] **wu2021pcl**（2021）. Guile Wu, Shaogang Gong. *Peer Collaborative Learning for Online Knowledge Distillation*. AAAI 2021, 35(12). DOI: 10.1609/aaai.v35i12.17234；arXiv:2006.04147. https://arxiv.org/abs/2006.04147 ；https://aaai.org/papers/10302-peer-collaborative-learning-for-online-knowledge-distillation/. 证据等级：A / full。
[16] **wang2026smopd**（2026）. Wen Wang, Jiahua Bao, Tu Yongsiqi, Yihao Liu, Haotian Zhou, Haoxuan Ma, Mengyu Zhou, Wenkui Fan, Junwei He, Xiaoxi Jiang, Guanjun Jiang. *SMOPD: Multi-Reward Reinforcement Learning via Specialize-and-Merge Online Policy Distillation*. arXiv preprint（v2 2026-08-21，21 页 5 图 12 表）. arXiv:2608.03092. https://arxiv.org/abs/2608.03092. 证据等级：B / abs。
[17] **lan2018one**（2018）. Xu Lan, Xiatian Zhu, Shaogang Gong. *Knowledge Distillation by On-the-Fly Native Ensemble*. NeurIPS 2018（NIPS 2018）. arXiv:1806.04606. https://arxiv.org/abs/1806.04606. 证据等级：A / full。
[18] **guo2020kdcl**（2020）. Qiushan Guo, Xinjiang Wang, Yichao Wu, Zhipeng Yu, Ding Liang, Xiaolin Hu, Ping Luo. *Online Knowledge Distillation via Collaborative Learning*. CVPR 2020, pp. 11020–11029（无 arXiv 预印本）. CVF 全文 PDF 可核. https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Online_Knowledge_Distillation_via_Collaborative_Learning_CVPR_2020_paper.pdf. 证据等级：A / CVF-PDF。
[19] **sun2022epd**（2022）. Yuxiang Sun, Qi Zhang. *Ensemble Policy Distillation with Reduced Data Distribution Mismatch*. IJCNN 2022（18–23 July 2022）；IEEE Xplore 条目 DOI 未核实（待核）. 无 arXiv 预印本（未检索到）；IEEE Xplore 收录. 作者主页 CV: https://qizhg.github.io/files/cv.pdf. 证据等级：C/B / doc。
[20] **ross2011dagger**（2011）. Stephane Ross, Geoffrey Gordon, Drew Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning（DAgger）*. AISTATS 2011, PMLR 15:627–635. PMLR: v15/ross11a. https://proceedings.mlr.press/v15/ross11a.html. 证据等级：B / abs。
[21] **gu2024minillm**（2024）. Yuxian Gu, Li Dong, Furu Wei, Minlie Huang. *MiniLLM: On-Policy Distillation of Large Language Models（v1 题名 Knowledge Distillation of Large Language Models）*. ICLR 2024. arXiv:2306.08543. https://arxiv.org/abs/2306.08543. 证据等级：B / abs。
[22] **ko2024distillm**（2024）. Jongwoo Ko, Sungnyun Kim, Tianyi Chen, Se-Young Yun. *DistiLLM: Towards Streamlined Distillation for Large Language Models*. ICML 2024. arXiv:2402.03898. https://arxiv.org/abs/2402.03898. 证据等级：B / abs。
[23] **verl2025opd**（2025–2026）. verl Project（官方文档，非论文；opd.html 署名 Jacob Helwig，更新 10/03/2026；async recipe 署名 Brilliant Hanabi, furunding，更新 2025-11-08）. *On-Policy Distillation (OPD) — verl documentation；Recipe: Async On-Policy Knowledge Distillation Trainer*. 官方框架文档（Ray/verl）. 无 arXiv/DOI. https://verl.readthedocs.io/en/latest/algo/opd.html ；https://verl.readthedocs.io/en/latest/advance/async-on-policy-distill.html. 证据等级：C / doc。
[24] **yu2026dopd**（2026）. Xinlei Yu, Gen Li, Qingyi Si, Guibin Zhang, Yuqi Xu, Congcong Wang, Shuai Dong, Kaiwen Tuo, Xiangyu Zeng, Kaituo Feng, Qunzhong Wang, Yang Shi, Xiaobin Hu, Xiangyu Yue, Jiaqi Wang, Shuicheng Yan. *DOPD: Dual On-policy Distillation*. arXiv preprint（v1 2026-06-29）. arXiv:2606.30626. https://arxiv.org/abs/2606.30626. 证据等级：B / abs。
[25] **sanh2019distilbert**（2019）. Victor Sanh, Lysandre Debut, Julien Chaumond, Thomas Wolf. *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. NeurIPS 2019 Workshop on Energy Efficient Machine Learning and Cognitive Computing. arXiv:1910.01108. https://arxiv.org/abs/1910.01108. 证据等级：B / abs。
[26] **kim2016seqkd**（2016）. Yoon Kim, Alexander M. Rush. *Sequence-Level Knowledge Distillation*. EMNLP 2016. arXiv:1606.07947. https://arxiv.org/abs/1606.07947. 证据等级：B / abs。
[27] **chen2024spin**（2024）. Zixiang Chen, Yihe Deng, Huizhuo Yuan, Kaixuan Ji, Quanquan Gu. *Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models*. ICML 2024. arXiv:2401.01335. https://arxiv.org/abs/2401.01335. 证据等级：B / abs。
[28] **hsieh2023distillstep**（2023）. Cheng-Yu Hsieh, Chun-Liang Li, Chih-Kuan Yeh, Hootan Nakhost, Yasuhisa Fujii, Alexander Ratner, Ranjay Krishna, Chen-Yu Lee, Tomas Pfister. *Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes*. Findings of ACL 2023. arXiv:2305.02301. https://arxiv.org/abs/2305.02301. 证据等级：B / abs。
[29] **jin2026eopd**（2026）. Woogyeol Jin, Taywon Min, Yongjin Yang, Dennis Wei, Yi Zhou, Swanand Ravindra Kadhe, Nathalie Baracaldo, Kimin Lee. *Entropy-Aware On-Policy Distillation of Language Models*. ICML 2026. arXiv:2603.07079. https://arxiv.org/abs/2603.07079. 证据等级：B / abs。
[30] **bucilua2006model**（2006）. Cristian Buciluǎ, Rich Caruana, Alexandru Niculescu-Mizil. *Model Compression*. KDD '06: Proceedings of the 12th ACM SIGKDD international conference on Knowledge discovery and data mining, pp. 535–541. DOI: 10.1145/1150402.1150464. https://dl.acm.org/doi/abs/10.1145/1150402.1150464 ；https://www.cs.cornell.edu/~caruana/compression.kdd06.pdf. 证据等级：B / abs。
[31] **ba2014do**（2014）. Lei Jimmy Ba, Rich Caruana. *Do Deep Nets Really Need to be Deep?*. NIPS 2014（arXiv v7 2014-10-11）. arXiv:1312.6184. https://arxiv.org/abs/1312.6184. 证据等级：B / abs。
[32] **wang2026pathology**（2026）. Rui Wang, Hongru Wang, Yi Chen, Boyang Xue, Tianqing Fang, Wenhao Yu, Kam-Fai Wong. *Demystifying On-Policy Distillation: Roles, Pathologies, and Regulations*. arXiv preprint（v1 2026-07-15）. arXiv:2607.13399. https://arxiv.org/abs/2607.13399. 证据等级：B / abs。
[33] **liu2026simpleopd**（2026）. Tao Liu, Taiqiang Wu, Mao Zheng, Xuan Luo, Runming Yang, Xuewei Yang, Junjie Wang, Yujiu Yang. *Simple-OPD: Demystifying Warm-up for On-policy Distillation*. arXiv preprint（v1 2026-08-07）. arXiv:2608.06802. https://arxiv.org/abs/2608.06802. 证据等级：B / abs。
[34] **hou2026uniopd**（2026）. Wenjin Hou, Shangpin Peng, Weinong Wang, Zheng Ruan, Yue Zhang, Zhenglin Zhou, Mingqi Gao, Yifei Chen, Kaiqi Wang, Hongming Yang, Chengquan Zhang, Zhuotao Tian, Han Hu, Yi Yang, Fei Wu, Hehe Fan. *Uni-OPD: Unifying On-Policy Distillation with a Dual-Perspective Recipe*. arXiv preprint（v2 2026-07-06）. arXiv:2605.03677. https://arxiv.org/abs/2605.03677. 证据等级：B / abs。
[35] **yang2026gopd**（2026）. Wenkai Yang, Weijie Liu, Ruobing Xie, Kai Yang, Saiyong Yang, Yankai Lin. *Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation（G-OPD / ExOPD）*. arXiv preprint（v2 2026-02-26）. arXiv:2602.12125. https://arxiv.org/abs/2602.12125. 证据等级：B / abs。
[36] **jang2026veto**（2026）. Ijun Jang, Jewon Yeom, Juan Yeo, Hyunggyu Lim, Taesup Kim. *Stable On-Policy Distillation through Adaptive Target Reformulation（Veto）*. Findings of ACL 2026. arXiv:2601.07155. https://arxiv.org/abs/2601.07155. 证据等级：B / abs。
[37] **li2026adv**（2026）. Yiping Li, Fan Zhao, Zhibo Hou, Zhiyu An, Wan Du. *Demystifying On-Policy Distillation: Where Does the Teacher's Advantage Live?*. arXiv preprint（v1 2026-10-13）. arXiv:2610.19145. https://arxiv.org/abs/2610.19145. 证据等级：B / abs。

## 附录 A 术语与记号对照表

> 供不读第 2 章的读者速查；完整定义、成立条件与反例见 2.4、2.6。

| 记号 / 术语 | 含义 | 约束与边界 |
|---|---|---|
| $s_t,a_t,r_t$ | 时刻 $t$ 的状态、动作、奖励 | 离散时间下标一律 $t$ |
| $	au$ | 轨迹 $\{(s_t,a_t,r_t)\}_{t}$ 或 token 序列 | 不分状态/动作轨迹 |
| $\pi_	heta,\pi_\phi$ | student 策略、teacher 策略 | $	heta$ 永远是 student，$\phi$ 永远是 teacher |
| $\pi_{ar\phi}$ | EMA / 滞后 teacher，$ar\phi_t=lphaar\phi_{t-1}+(1-lpha)\phi_t$ | 只用于 EMA 类方法 |
| $\{\pi_{	heta_k}\}_{k=1}^{K}$ | $K$ 个 peer 策略 | $k$ 为 peer 下标，$K$ 为 peer 总数 |
| $T$ | 蒸馏温度 | 不得用于表示时间步或轮数 |
| $c_t$ | 序列模型上下文 $(x_1,\dots,x_t)$ | 不得写作 $s_t$ |
| $p_	heta(v\mid c_t),q_\phi(v\mid c_t)$ | student / teacher 的 next-token 分布 | $p$=student，$q$=teacher |
| $D_{\mathrm{KL}}(p\Vert q)$ | forward KL（student 在前） | 方向写清，禁止只写 “KL” |
| $D_{\mathrm{JSD},\beta}$ | generalized JSD，权重 $\beta\in[0,1]$ | 不得复用 $\lambda$ |
| $\lambda$ | 学生自生成序列占比（序列级混合系数，定义见式 (2.17)） | 不得表示学习率；混合发生在序列级，不是 token 级分布插值 |
| $\eta$ | 学习率 | 唯一用途 |
| $L_{\mathrm{task}},L_{\mathrm{KD}},L_{\mathrm{feat}}$ | 任务损失、蒸馏损失、特征对齐损失 | 总损失 $L=L_{\mathrm{task}}+\gamma L_{\mathrm{KD}}$，$\gamma$ 为蒸馏权重 |
| $Q^\pi(s,a),A^\pi(s,a)$ | 状态-动作价值、优势 | 上标标策略 |
| $\hat r_t$ | Czarnecki 式修正奖励 | 不与 $r_t$ 混用 |
| $H(\cdot)$ | 熵 | — |
| online policy distillation | DRL 脉络：teacher/peer 与 student 同环境共训，无冻结 teacher | 时序拓扑属性；不等同 on-policy |
| on-policy distillation | LLM 脉络：学生在自身当前策略生成的状态/序列上接受 teacher 监督 | 采样分布属性；teacher 可冻结 |
| co-distillation / codistillation | 并行训练的多份模型互为 teacher，交换输出或 checkpoint | 角色对称；单向传授不属于此项 |
| mutual learning | 多个 peer 以对称 KL 相互约束、共同提升 | 与 codistillation 的差别在是否含 checkpoint 交换 |
| ensemble teacher | 多专家模型或多分支 logits 聚合而成的虚拟 teacher | 与 multi-teacher 的差别在聚合构造 vs 专长分工 |
| EMA / mean teacher | teacher 权重为 student 或 peer 权重的指数滑动平均 | 不独立接受任务梯度，归 T3 |
| self-distillation | student 从自身当前输出或历史版本蒸馏 | 退化拓扑 T7；可落在 online 或 offline 两端 |
| multi-teacher distillation | 多个专长可区分的 teacher 向单一 student 迁移知识 | 强调专长分工，区别于集成聚合 |

## 附录 B 分类编码速查

> 五维编码定义见 4.1；定位码形如 `[T2/S2/K1/L3/A4]`，主码入格、副码括注。

| 编码 | 含义 |
|---|---|
| T0 | 冻结静态 teacher（对照基线） |
| T1 | 实时同步 teacher–student（teacher 仍在训练） |
| T2 | 对称 peer 互教（codistillation / DML / 群体协同） |
| T3 | EMA / lagged teacher |
| T4 | on-the-fly ensemble 虚拟 teacher（多分支或 logits 聚合） |
| T5 | 多 teacher 专家混合（specialized mixture） |
| T6 | 按 turn / 课程门控的介入式 teacher |
| T7 | 自蒸馏退化情形（student 即 teacher 的副本/历史版本） |
| S0 | 离线数据集 |
| S1 | teacher 生成的轨迹/状态 |
| S2 | student 自身 on-policy rollout |
| S3 | teacher–student 序列级混合采样 |
| S4 | DAgger 式迭代聚合 |
| S5 | stale checkpoint / 延迟 buffer |
| K1 | 动作分布 / next-token logits / soft label |
| K2 | Q 值、return、advantage |
| K3 | 隐层特征、attention map、embedding |
| K4 | 关系型 / contrastive 知识 |
| K5 | 轨迹级行为序列（示范、经验回放） |
| K6 | 辅助信号（格式、工具调用约束、verifier 反馈） |
| L1 | forward KL |
| L2 | reverse KL |
| L3 | JSD / generalized JSD |
| L4 | cross-entropy / MSE |
| L5 | top-k / 截断支撑集散度 |
| L6 | 熵正则化 |
| L7 | advantage 加权 / PPO 式裁剪重要性采样 |
| L8 | 与 RL 奖励或任务损失联合优化 |
| A1 | Atari / 离散游戏 |
| A2 | 连续控制 / 机器人 |
| A3 | 多智能体 / 自博弈 |
| A4 | LLM 压缩与指令微调 |
| A5 | 工具调用 / 规划 / 多轮 agent |
| A6 | 部署受限场景（工业控制、无线资源调度、端侧） |
