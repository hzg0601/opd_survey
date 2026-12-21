# M3a 模块：第 5 章前半——基干论文深度评述（经典 KD → DRL 政策蒸馏 → 视觉/DRL 在线互教）

> 本文件覆盖 5.0 导读与 5.1–5.8；5.9–5.16 由 M3b 并行撰写。引用键仅用 M0 §5 定稿键；公式按章连续编号 (5.1)…；跨论文不作基准排名。证据等级标注：A=全文已读，B=摘要/题录级。

## 5 基干论文深度评述

### 5.0 章首导读

本章沿谱系选取八篇基干论文，按"静态离线蒸馏 → DRL 策略压缩 → 在线同步互教"的顺序排列：5.1 是经典离线 KD 的源头锚点；5.2 把蒸馏从分类迁入序贯决策，是 DRL 策略蒸馏的起点；5.3–5.7 依次给出分布式 codistillation、peer 互教、on-the-fly 虚拟 teacher、集成软目标与双 teacher 复合结构四条在线互教脉络；5.8 再把 peer 共训范式带回 DRL，构成前半章闭环。每篇卡片按十要素固定结构展开：先交代动机与角色，再写清样本来源、知识载体、损失形式，随后是结论、基准结果与优缺点评述，最后收束到后续影响；卡片末尾的五维定位码对应第 4 章分类框架。需提醒读者：本章数字均来自各自论文原文或摘要，不同论文的游戏、数据集与评测设置互不相同，不得横向排名。

### 5.1 Hinton 等 2015：Distilling the Knowledge in a Neural Network（hinton2015distilling）

**问题动机**。大型模型或集成虽然精度高，但推理时成本与内存难以部署；作者提出把已训练大模型（或集成）的行为压缩到一个小 student 中，同时保留其泛化能力。这一工作奠定了"蒸馏"一词在现代神经网络语境下的含义：迁移对象不是硬标签，而是 teacher 在各类别间的相对判断 [@hinton2015distilling]。

**结构与角色**。teacher 为预先训练完成的大模型或专家集成，student 为同任务上的小模型；二者参数在蒸馏阶段互不更新，teacher 全程静止。按 D1 编码属 T0（冻结静态 teacher），是后续所有在线方法的对照基线，本身不属于 OPD。

**状态与样本来源**。监督样本来自固定训练集或 teacher 行为分布，不依赖 student 当前策略采样，属 S1；对序贯决策而言即 teacher 轨迹一侧。证据等级 B：本卡依据摘要与 workshop 文本级材料，未逐节核对全文表格。

**知识载体**。K1：teacher 在 softmax 上的类别后验分布，即携带"类间相对相似度"的软标签（dark knowledge），而非 one-hot 硬标签。

**损失与优化目标**。设 teacher logits 为 $z_\phi$，温度 $T$ 下的软化分布为

$$
q_i^{T}=\frac{\exp(z_{\phi,i}/T)}{\sum_j\exp(z_{\phi,j}/T)},\tag{5.1}
$$

student 以同类温度软化自身输出 $p_\theta^T$，蒸馏项为二者间的交叉熵/KL 匹配，再与硬标签任务损失加权组合：

$$
L=L_{\mathrm{task}}+\gamma L_{\mathrm{KD}},\qquad L_{\mathrm{KD}}=H(q_\phi^{T},p_\theta^{T}).\tag{5.2}
$$

$T>1$ 时分布被平滑，次要类别的概率质量得以暴露；$T\to 0$ 退化为硬标签。D4 主码 L1（KL 族；原文散度前后项方向按其实现，见 M1 §2.2.2），实践中常以交叉熵实现。

**理论或经验结论**。评述层面：软标签之所以有效，是因为它把 teacher 对错误类别的相对置信度一并传给 student，这一信息量超出标签本身；温度是暴露类间相似度的关键旋钮。原文在 MNIST 上观察到小模型经蒸馏取得意外结果，在商用语音声学模型上由集成蒸馏获得显著提升（百分数摘要未给出，不填充）。这是经验性主张，并非收敛性证明。

**基准与主要结果**。MNIST 手写数字分类；工业级语音声学模型。摘要级证据：蒸馏后的小模型在两类任务上均保持或接近大模型/集成水平；具体精度数字未在摘要中列出，本卡不作引用。

**优点**。范式极简、角色清晰，soft label + 温度的形式被后续几乎所有 KD 工作复用；teacher 与 student 可异构，压缩目标明确，工程门槛低。

**缺陷与未解决问题**。评述：两阶段流水线要求 teacher 先收敛，训练链路长；teacher 一旦过拟合，软标签会把噪声一并迁移；论文未分析蒸馏在何种容量差距、温度区间下成立，也未涉及策略轨迹或自采样状态。离线两阶段的结构性约束，正是后续在线蒸馏要解除的对象。

**后续影响**。作为 KD 谱系总源头，直接引出 Buciluǎ 式模型压缩、序列蒸馏与后续在线互教各分支；5.2 的策略蒸馏在形式上把本节的分类软标签换成动作分布，5.3–5.7 的在线方法则在时序拓扑上取代本节的冻结 teacher 设定。

分类定位：[T0/S1/K1/L1/A4]

### 5.2 Rusu 等 2015：Policy Distillation（rusu2015policy）

**问题动机**。DQN 等深度强化学习模型参数大、样本效率低，作者询问能否把一个训练好的 RL 策略压缩为更小策略，并进一步把多个任务的策略合并进单一网络。该工作首次把 Hinton 式蒸馏明确迁入序贯决策，对象是策略 $\pi_\theta(a\mid s)$ 而非分类后验 [@rusu2015policy]。

**结构与角色**。teacher 为已训练的大 DQN 策略，student 为同环境、同动作空间的小策略；主码 T0（teacher 先训练完成再压缩），但原文自述蒸馏在 Q-learning 训练过程中实时跟踪演化中的策略，构成 T1 性质的副注。论文包含四个并列贡献：①单任务策略压缩；②极端容量压缩；③多任务策略合并；④训练过程中的 online distillation。

**状态与样本来源**。关键事实：原文明确写出"in this work the trajectories are entirely produced by the teacher policy"，轨迹完全由 teacher 策略产生，student 在 teacher 访问过的状态上被模仿。这与 DAgger 在 student 当前状态上迭代收集专家标注（S4）形成对照；因此该工作是 M1 2×2 判定表中 **online × off-policy** 一格的原始出处：时序上可与训练同步，监督状态却来自 teacher 一侧（S1），并非学生自采样。

**知识载体**。K1：动作分布/策略输出；对比实验中亦涉及 Q 值拟合（K2 线索），主线仍是动作后验。

**损失与优化目标**。在四个 Atari 游戏上比较三种拟合准则：KL 散度、均方误差（MSE）与负对数似然（NLL）。同架构下以 %DQN 分数计：Breakout 为 DQN 303.9 / MSE 102.9（33.9%）/ NLL 235.9（77.6%）/ KL 287.8（94.7%）；Freeway 25.8 / 25.7 / 26.2 / 26.7；Pong 16.2 / 15.3 / 15.4 / 16.3；Q*bert 4589.8 / 5607.3 / 6773.5 / 7112.8（155.0%）。结论是 KL 总体最优，MSE 最差，NLL 会放大 teacher 噪声。温度方面，策略蒸馏与分类蒸馏相反：原文明确"low temperature $\tau=0.01$ is best suited"（原文用 $\tau$ 记温度，按本综述记号即 $T=0.01$），需要更尖锐而非更平滑的动作分布。

**理论或经验结论**。评述：为何 RL 需要更尖锐的分布？分类蒸馏要暴露类间相似度，$T>1$ 平滑分布；而策略的功能是在动作间做出抉择，softmax 过软会把探索性的次优动作概率抬高，模仿信号与奖励最大化的决策目标相冲突，因此低温度保留动作偏好的峰度。损失对比的机理是：Q 值差异本身量级小，MSE 对小差异赋予低权重而吞掉关键信号；NLL 以 teacher 概率为权重，teacher 高熵处的噪声被放大；KL 在分布层面对齐，最契合策略匹配。这些是论文给出的经验解释，理论边界未展开。

**基准与主要结果**。Atari 2600 / DQN。压缩档学生参数为 teacher 的 25%、7%、4%：4 倍更小的 Dist-KL-net1（42.8 万参数）反超 DQN；约 1/15 参数时与 teacher 持平；最小档（6.2 万参数）达 teacher 水平的 84%。多任务侧：3 游戏蒸馏的 Multi-Dist-KL 达单任务 teacher 的 116.9%（Multi-Dist-NLL 105.1%），而联合训练的 Multi-DQN 仅 83.5%；10 游戏单网几何均值 89.3%，其中 Q*bert 132.9%、Seaquest 154.7%，Space Invaders 仅 31.8%，任务间干扰仍然存在。评测采用人类专家起始状态（Nair et al. 2015 起点评测），与 null-op 起始分数不可直接比较。证据等级 A：全文（arXiv HTML/PDF）已读，数字来自原文 Table 1 与实验章节。

**优点**。确立策略蒸馏的基本形式；证明小容量策略可由大策略迁移得到，并显示蒸馏优于联合训练的多任务网络；在线跟踪的设定为后续实时策略蒸馏留下接口。

**缺陷与未解决问题**。评述：轨迹全部来自 teacher，student 无法修正 teacher 的分布覆盖缺口，exposure bias 被继承；多任务结果高度依赖任务亲和度，干扰大的游戏增益微弱；三种损失的对比只在四个离散游戏上展开，连续控制证据缺失；online 跟踪时 teacher 仍在演化，非平稳监督的稳定性问题论文未作分析。

**后续影响**。直接引出 Czarnecki 等对策略蒸馏变体的理论清算、Sun & Fazli 的实时/集成策略蒸馏，以及 5.8 把 peer 共训带回 DRL 的工作；其"teacher 轨迹监督"定位也界定了 online 与 on-policy 两条轴线分离的早期坐标。

分类定位：[T0（副 T1）/S1/K1/L1/A1]

### 5.3 Anil 等 2018：Large Scale Distributed Neural Network Training through Online Distillation（anil2018large）

**问题动机**。工业级大模型训练中，数据并行 SGD 随 worker 数增加迅速进入收益递减区，异步 SGD 又受陈旧梯度干扰；作者希望找到一种比梯度通信更延迟容忍的并行协作方式，把蒸馏从两阶段流水线改为训练过程中的在线互教，即 codistillation [@anil2018large]。

**结构与角色**。$n$ 份同构模型在不相交数据子集上并行训练，角色对称、互为 teacher/student，属 T2；每一份的损失中加入对齐其余模型平均预测的项。这不是"大 teacher 带小 student"的压缩设定，而是分布式训练算法。

**状态与样本来源**。各模型读本地数据子集；对端预测来自彼此的陈旧 checkpoint，而非当前同步权重，来源主码 S5（stale checkpoint / 延迟 buffer）。算法先经过一段 burn-in 纯任务训练，再开启蒸馏项以维持模型多样性。

**知识载体**。K1：对端模型在当前 batch 上的类别/词表预测分布；仅提取输出预测，不交换隐层特征。

**损失与优化目标**。第 $i$ 份模型的目标为任务损失 $\ell_{\mathrm{task}}$ 与互教项 $\psi$ 之和：

$$
L_i=\ell_{\mathrm{task}}(y,F(\theta_i,f))+\psi\!\left(\tfrac{1}{N-1}\sum_{j\neq i}F(\theta_j,f),F(\theta_i,f)\right),\tag{5.3}
$$

蒸馏项可取 logits 平方误差或预测分布间 KL，原文实现以 teacher 软目标作交叉熵（L1/L4 族）。关键工程机制是 checkpoint 交换：worker 偶尔落盘参数，他方载入最新可得 checkpoint 计算预测；异步情形可用上万步前的预测，大批次同步情形允许陈旧约 50 步（80 万样本）。

**理论或经验结论**。评述：作者论证陈旧预测比陈旧梯度更可容忍——权值更新只改变少量样本上的预测，输出单元含义由损失与数据统一约束，不像梯度那样受权重置换、旋转等伪对称影响；预测对参数精度也不敏感，可用低精度存储。这是通信层面的经验判断，而非可证明的收敛性质。论文第二个主张是 codistillation 降低 prediction churn：两次重训模型预测之间的平均绝对差可比单模型降低约 35%，接近双模型集成而不增加部署成本。

**基准与主要结果**。Criteo 点击率预测（4300 万样本）、ImageNet、Common Crawl 语言建模（约 $6\times10^{11}$ token，两层 1024 单元 LSTM）。Common Crawl 上同步 SGD 在 128 worker 后再无步数收益；两组各 128 GPU 的两路 codistillation 达到同等验证误差所需步数约为一半，且最终误差更低。ImageNet 上 codistillation（3000 步后开启）以 5250 步达到基线 7250 步的 75% 精度，7250 步时达 75.6%。证据等级 A：全文已读。

**优点**。在 SGD 并行失效之后仍能利用额外算力；通信负载远低于每步交换全量梯度；流程对称、无需人工判定 teacher 何时停止训练；同时保留集成式的预测稳定性收益。

**缺陷与未解决问题**。评述：互教信号依赖陈旧权重，通信陈旧性与模型多样性之间的平衡只给了经验区间；该任务不是策略蒸馏，没有奖励回路与轨迹来源分析；论文自陈相对调好的离线蒸馏，质量增益可能有限，真正价值在分布式训练与可复现性；成对以上的拓扑（环形、全连接）仅作展望，未验证。

**后续影响**。与 5.4 的 DML 同属对称 peer 互教谱系，区别在一者面向分布式通信、一者面向视觉泛化；其"延迟容忍的预测通信"思路被后续异步/框架化 OPD 实现借鉴；陈旧 checkpoint 作为一类样本来源（S5）在分类框架中由该工作定型。

分类定位：[T2/S5/K1/L1/A6]

### 5.4 Zhang 等 2018：Deep Mutual Learning（zhang2018deep）

**问题动机**。传统蒸馏假定存在一个预先强大、容量更大的 teacher；作者追问：若起点上全是未训练的简单学生，互教能否各自变好？DML 让一组 peer 在训练全过程中互为 teacher，以对称 KL 互相约束，省去静态大 teacher [@zhang2018deep]。

**结构与角色**。两个（后扩展到 $K$ 个）peer 网络对等协作，无外部 teacher，T2；可同构亦可异构（ResNet-32、MobileNet、WRN-28-10、InceptionV1 组合均测）。数据为共享训练集，样本来源按 M0 记 S3（共享数据集边界）。

**状态与样本来源**。各 peer 在同一 mini-batch 上计算预测，不引入独立 teacher 数据集，也无 student 自采样回路；监督附着于共享标注样本上的对端软预测。

**知识载体**。K1：peer 的类别后验分布；论文不迁移中间层特征。

**损失与优化目标**。双网络时，$\Theta_1$ 的目标为监督交叉熵加对 $\Theta_2$ 后验的 KL  mimicry 项：

$$
L_{\Theta_1}=L_{C_1}+D_{\mathrm{KL}}(\bm p_2\Vert\bm p_1),\qquad L_{\Theta_2}=L_{C_2}+D_{\mathrm{KL}}(\bm p_1\Vert\bm p_2).\tag{5.4}
$$

注意原文 KL 为 peer/teacher 项在前、被更新网络在后；扩展到 $K$ 个网络时，其余 $K-1$ 个 peer 各自作为教师，配 $1/(K-1)$ 系数：

$$
L_{\Theta_k}=L_{C_k}+\frac{1}{K-1}\sum_{l\neq k}D_{\mathrm{KL}}(\bm p_l\Vert\bm p_k).\tag{5.5}
$$

系数 $1/(K-1)$ 保证监督标签始终主导训练，避免 peer 间软目标压倒真标签。

**理论或经验结论**。评述：容量相同的 peer 之间为何还能涨点？论文的解释是：监督损失把各网络拉向同一真标签，但不同初始条件下次要类别的概率估计各异；互教把群体对次要类别的估计聚合起来，抬高后验熵，引导网络落入更宽、更稳健的极小值。参数噪声扰动实验显示 DML 解的训练损失随扰动上升更缓，即极小值更宽；CIFAR-100 上 DML 模型平均熵 1.7099，独立训练仅 0.2602。反向证据同样来自原文：把其余 peer 平均成单一集成 teacher（DML_e）反而更差，因为平均使后验在真标签上更尖锐，丢掉了高熵次要概率这一教学信号。

**基准与主要结果**。CIFAR-100 top-1 与 Market-1501 行人重识别 mAP/rank-1。CIFAR-100 双网络组合中各 peer 相对独立训练均为正增益：ResNet-32 对 68.99→71.19/70.75；WRN-28-10/MobileNet 组合 78.69/73.65→80.28/77.39；大网络对（WRN-28-10 互教）亦有 1.59/1.39 增益。Market-1501 无 ImageNet 预训练时 MobileNet+DML mAP 52.15、rank-1 76.90，预训练后 68.83/87.73。人数越多，单网均值越高、方差越小。证据等级 A：全文已读，数字来自原文 Table 2/3。

**优点**。one-stage、无冻结大 teacher，流程对称；异构/同构 cohort 均适用；小容量网络受益更明显；cohort 整体还可直接作为集成部署。

**缺陷与未解决问题**。评述：互教本身降低 peer 间多样性，存在同质化风险——若群体过早收敛到相似解，次要概率的互补信息耗尽，增益随之衰减；论文未给出多样性维持的量化准则；损失只在分类后验层面，无特征关系迁移；结论限于视觉识别域，RL 策略场景未触及。

**后续影响**。奠定对称 peer 互教的形式化模板，5.6 的 KDCL、5.7 的 PCL 在协作目标上均与其对话；其"高熵次要概率是教学信号"的观察，也成为后续辨析集成 teacher 是否适宜作监督源的参照点。

分类定位：[T2/S3/K1/L1/A4]

### 5.5 Lan 等 2018：Knowledge Distillation by On-the-Fly Native Ensemble（lan2018one）

**问题动机**。在线互教要么训练多个独立 peer（计算贵、需处理跨网络异步更新），要么缺少高容量 teacher。ONE 在单个多分支网络内即时构造 native ensemble teacher，one-stage 完成训练，测试时移除辅助分支而不增加推理成本 [@lan2018one]。

**结构与角色**。目标网络底层共享，加装 $m$ 个同配置辅助分支（各含独立残差块与分类器）；一个门控组件把 $(m+1)$ 个分支 logits 聚合为虚拟 teacher。分支与 teacher 在同一 batch 内同步更新，主码 T4（on-the-fly ensemble 虚拟 teacher），不存在独立 peer 互教。

**状态与样本来源**。样本为共享标注训练集，分支与虚拟 teacher 读同一输入；teacher 由分支即时聚合而成，来源记 S1（teacher 侧构造的软目标）。

**知识载体**。K1：分支与 teacher 的软化类别分布；门控以分支 logits 加权和形式组合：

$$
\bm z_e=\sum_{i=0}^{m}g_i\,\bm z_i,\tag{5.6}
$$

$g_i$ 为门控学出的分支重要度，而非等权平均。

**损失与优化目标**。各分支与 teacher 各有一项交叉熵，分支再向 teacher 软分布做 KL 对齐，总损失

$$
\mathcal{L}=\sum_{i=0}^{m}\mathcal{L}_{\mathrm{ce}}^{i}+\mathcal{L}_{\mathrm{ce}}^{e}+T^{2}\mathcal{L}_{\mathrm{kl}},\qquad \tilde p_i=\mathrm{softmax}(\bm z_i/T),\ \tilde p_e=\mathrm{softmax}(\bm z_e/T),\tag{5.7}
$$

$T=3$，$T^2$ 系数补偿软目标梯度幅值的缩放。闭环中 teacher 也从蒸馏回传中受益。

**理论或经验结论**。评述：消融显示去掉在线蒸馏后 ResNet-110 误差由 21.62% 升到 24.73%；去掉底层共享增加 83% 训练成本且误差上升 0.83%；去掉门控改用平均集成误差上升 0.64%，说明门控对分支多样性的利用有效。参数扰动实验中 ONE 找到的局部最优宽度优于 DML 与独立训练，这是泛化更好的解释性证据，而非定理。

**基准与主要结果**。CIFAR-10/100、SVHN、ImageNet。CIFAR-100 top-1 误差：ResNet-32 31.18→26.61，ResNet-110 25.33→21.62；CIFAR-10 ResNet-32 6.93→5.99；SVHN ResNet-32 2.11→1.83；ImageNet ResNet-18 top-1 误差 30.48→29.45。对照离线 KD 与 DML，ONE 在误差与训练/测试 FLOPs 上均占优；分支数 1→5 时 ResNet-32 误差 31.18→26.52，增益递减。证据等级 A：全文已读，数字来自原文 Table 1/2/3/5/6。

**优点**。单网络内完成，无跨网络异步编排；测试时辅助分支可摘除，零额外部署成本；门控聚合优于等权平均；对从小模型到大网络的多种骨干都有增益。

**缺陷与未解决问题**。评述：虚拟 teacher 由同一 backbone 的分支拼装，容量受骨干上限约束，分支间共享底层导致多样性有限，门控并非高质量软目标的保证；增益主要在小模型上显著；方法绑定视觉分类结构，未涉及序贯决策；分支数、门控结构仍需经验设定。

**后续影响**。确立"共享 backbone + 即时集成 teacher"这一在线蒸馏构件，5.6 的输入扰动软目标、5.7 的特征拼装 ensemble teacher 均在其基础上改造；其单模型多分支部署范式也被后续 OKDDip、FFL 等分支工作沿用。

分类定位：[T4/S1/K1/L1/A4]

### 5.6 Guo 等 2020：Online Knowledge Distillation via Collaborative Learning（guo2020kdcl）

**问题动机**。在线互教常假定 peer 容量相近；KDCL 面向容量差距显著的一组 DNN，把所有网络都视为"学生"，单阶段协同训练，并动态构造高质量软目标以同时增益强弱两端 [@guo2020kdcl]。

**结构与角色**。多个异构子网络并行受训，对等协作，主码 T2；软目标由子网络输出在线集成构造，兼具 T4 性质。注意：该论文无 arXiv 预印本，本卡唯一来源为 CVPR OpenAccess 的 CVF PDF（证据等级 A，PDF 正文与表格已读；作者题名以 CVF 版为准），不编造 arXiv 号。

**状态与样本来源**。同一原图经各自独立随机扰动（$h(x,\epsilon)$，$\epsilon$ 为随机种子）后送入各子网络；软目标在这些扰动视图间共享，以鼓励相似输入输出一致。样本来源记 S1（集成构造的 teacher 软目标）。

**知识载体**。K1：子网络 logits/概率的集成软目标；无中间层特征损失。论文给出四种软目标构造：KDCL-Naive（取 CE 最小者的 logit）、KDCL-Linear（受约束凸优化求最优线性组合）、KDCL-MinLogit（按每行最小偏差元素拼装 logit，工程上无需额外优化）、KDCL-General（在留出验证子集上按误差协方差逆矩阵求加权平均，逐 epoch 更新权重）。

**损失与优化目标**。多任务总损失为各子网络交叉熵加蒸馏 KL 项：

$$
L=\sum_{i=1}^{m}L_{\mathrm{CE}}^{i}+\gamma L_{\mathrm{KD}}^{i},\qquad L_{\mathrm{KD}}=\tfrac{1}{n}\sum_i T^{2}KL(p_i,q_i).\tag{5.8}
$$

**理论或经验结论**。评述：作者先以 Table 1 论证 teacher 质量的影响——teacher 未训练好时软目标与真标签冲突，学生受损；因此软目标必须在线估计泛化质量而非简单平均。实验观察到 DML 在容量差距大时会用小模型的噪声预测拖累大模型；KDCL-Linear 与 MinLogit 质量持平且后者更省，KDCL-General 受权重估计不准与逐 epoch 更新所限反而较弱。扰动视图共享软目标带来数据域不变性增益。

**基准与主要结果**。CIFAR-100、ImageNet-2012，并迁移到 MS COCO 检测与分割。ImageNet：ResNet-50 与 MobileNetV2 经 KDCL 分别达 78.2% 与 74.0% top-1，较各自基线 +1.4%、+2.0%；Table 2 同协议下 ResNet-50/18：Naive 77.5/72.9，Linear 与 MinLogit 77.8/73.1，General 77.1/72.0；单网 ResNet-18 随子网络数 1→5 准确率 70.1/71.3/71.61/71.75/71.87，增益随数量递减；COCO 上 FPN 检测器 mAP +0.9%。数字均来自 CVF PDF 表格。

**优点**。支持异构、容量差距大的 peer 协同；多种软目标构造可按工程成本取舍；扰动增强显式提升不变性；预训练表示可迁移到下游检测/分割。

**缺陷与未解决问题**。评述：软目标质量依赖留出验证子集与扰动策略，General 权重估计粗疏；各网络预测独立，无特征层互补；结论限于视觉识别与迁移任务；四种构造的适用条件只给经验对比，缺少何时选择哪种集成方式的判据。

**后续影响**。与 DML、ONE 并列构成视觉 OKD 主干谱系；"扰动视图 + 集成软目标"被后续协作式在线蒸馏继承；其容量差距场景的观察也提示：peer 互教的收益并不对称，强弱搭配时需专门处理噪声一方。

分类定位：[T2+T4/S1/K1/L1/A4]

### 5.7 Wu, Gong 2021：Peer Collaborative Learning（wu2021pcl）

**问题动机**。既有在线蒸馏或互教但无高容量 teacher，或在线集成但忽视分支协作、logit 求和阻碍 teacher 进一步优化。PCL 把特征拼装的集成 teacher 与时序均值的 mean teacher 合入统一框架，同时利用在线集成与网络协作 [@wu2021pcl]。

**结构与角色**。$m=3$ 个分支 peer 共享底层、分离高层；两条协作线并行：peer ensemble teacher（T4，特征拼接 + 附加 FC 分类器）与 peer mean teacher（T3，各 peer 权重的时序滑动平均）。主码 T2，副码 T3/T4。

**状态与样本来源**。同一输入被随机增强 $m$ 次，各 peer 喂不同扰动视图以提升多样性；软目标来自集成 teacher 与 mean teacher，来源记 S1。

**知识载体**。K1（分支/teacher 软分布）叠加 K3（peer 中间层特征拼接进 ensemble teacher）。

**损失与优化目标**。总损失由 peer 分类损失、teacher 分类损失、集成蒸馏损失与 mean 蒸馏损失构成：

$$
\mathcal{L}=\mathcal{L}_{\mathrm{ce}}^{p}+\mathcal{L}_{\mathrm{ce}}^{t}+\mathcal{L}_{pe}+\mathcal{L}_{pm}.\tag{5.9}
$$

mean teacher 按平滑系数逐步 EMA 聚合：

$$
\theta_{g}^{t}=\phi(g)\,\theta_{g-1}^{t}+(1-\phi(g))\,\theta_g,\quad \phi(g)=\min(1-1/g,\beta),\ \beta=0.999.\tag{5.10}
$$

$\mathcal{L}_{pe}$ 为 ensemble teacher 到各 peer 的 KL（配 ramp-up 权重 $\omega(e)$ 与 $T^2$）；$\mathcal{L}_{pm}$ 为各 peer 对其余 peer mean teacher 的对称 KL，系数 $1/(m-1)$。

**理论或经验结论**。评述：集成 teacher 用特征拼接而非 logit 求和，使 teacher 可被进一步训练；mean teacher 借权重时序平均稳定软预测，缓解 peer 间训练误差累积。消融（ResNet-110/CIFAR-100）：骨干 23.79，加两项 CE 23.48，再加 $\mathcal{L}_{pe}$ 21.19，完整模型 20.02；以互教替代 mean 教师为 21.09，以传统半监督 mean model 替代为 26.80，说明两条线不可简单互换。分支方差分析显示早期保持较高多样性、后期随 mean 教师趋稳而收敛。

**基准与主要结果**。CIFAR-10/100、ImageNet，骨干覆盖 ResNet、VGG、DenseNet、WRN、ResNeXt。CIFAR-100 top-1 误差：ResNet-32 28.72→25.86，ResNet-110 23.79→20.02；CIFAR-10 ResNet-32 6.74→5.67；ImageNet ResNet-18 30.49→29.58。部署时取单个 mean peer，参数量与骨干相同；PCL-E 集成部署在 CIFAR-100 ResNet-110 上 19.49 误差。证据等级 A：全文已读；M0 表中曾转引的 ResNet110 准确率 76.21→79.98 为二手数字，本卡不采用，只引用原文误差率。

**优点**。双 teacher 互补：高容量集成提供知识增益，时序均值提供稳定监督；多次输入增强显式维持 peer 多样性；部署无额外推理成本；跨多种骨干一致增益。

**缺陷与未解决问题**。评述：双 teacher 结构复杂，$\alpha$（ramp-up 阈值）、$\beta$（EMA 系数）、蒸馏权重 $\gamma$、温度 $T$ 等超参依赖经验设定，文中 $\gamma$ 在 CIFAR 与 ImageNet 间取 1.0 与 0.1，迁移时需重调；特征拼接引入附加分类器，训练开销高于纯 logit 集成；mean teacher 与 ensemble teacher 的职责边界、二者权重配比缺少消融之外的理论说明；方法仍属视觉分类域，协作稳定性在非平稳策略环境中未检验。

**后续影响**。代表了视觉 OKD 中集成 teacher 与互教协作合流的复合形态；其 EMA 稳定化思路与 5.8 DRL 共训中的非平稳监督问题直接相关，也为框架化在线蒸馏提供了"双监督源"的构件模板。

分类定位：[T2（副 T3/T4）/S1/K1+K3/L1+L4/A4]

### 5.8 Yu 等 2024：Online Policy Distillation with Decision-Attention（yu2024opdda）

**问题动机**。策略蒸馏依赖预训练高性能 teacher，student 性能被 teacher 封顶；作者借鉴 OKD，让多条策略在同一环境中学习不同视角并互传知识，省去预训练 teacher。在无强 teacher 的群体共训中，群体派生目标的构造方式成为关键 [@yu2024opdda]。

**结构与角色**。$K=3$ 条 peer 策略（各含 CNN 特征提取器与线性输出层）同环境共训、同步更新，T2；无外部 teacher，亦无静态角色。PPO 情形 actor/critic 共享骨干，DQN 情形为 Q 网络。

**状态与样本来源**。同一状态输入全部 peer，各策略在同一环境中交互产生 rollout；状态由群体 peer 共同访问，而非单一学生自采样。按 M0 边界记 S2（共享环境 on-policy 来源），M4a 需在"学生自采样"与"群体共采"之间细化该格位。

**知识载体**。K1（各策略动作期望回报/Q 值分布）叠加 K3（CNN 提取器末层中间特征）。

**损失与优化目标**。Decision-Attention 以当前策略输出为 Query、其余 peer 输出为 Key/Value，为每条 peer 生成差异化组员权重：

$$
W_Q^{j}=\mathrm{softmax}\!\left(\frac{O_Q^{i}O_Q^{j\top}}{\sqrt{d_k}}\right)O_Q^{j},\qquad O_Q^{\mathrm{Tea}}=\sum_{i}^{K-1}W_Q^{i}O_Q^{i}.\tag{5.11}
$$

决策损失对齐加权期望回报（actor/DQN 用 KL，critic 用 MSE），特征损失对齐加权中间特征（MSE）；总损失

$$
L=L_{\mathrm{RL}}+L_{\mathrm{decision}}+L_{\mathrm{feature}}.\tag{5.12}
$$

**理论或经验结论**。评述：朴素等权聚合为何导致学生同质化？各 peer 独立更新后决策本有差异，等权平均把所有组员压成同一目标，弱决策被反复回传，群体迅速趋同、多样性丧失。Decision-Attention 按查询—键匹配为每条策略生成各自的组员权重，保留决策差异，只吸收与自身当前判断相关的组员信息，从而缓解同质化。消融支持这一解释：去掉决策损失后 DQN SpaceInvader 奖励低 93.75%、PPO Breakout 低 66.67%；去掉特征损失低 6.90%/8.33%；注意力相对等权聚合在 PPO Breakout/BeamRider 高 35.42%/16.67%，DQN Breakout/SpaceInvader 高 26.53%/72.2%。

**基准与主要结果**。Atari：PPO 在 BeamRider、Breakout，DQN 在 SpaceInvaders、Breakout。表 I（PPO）：Breakout 独立策略 442，三条在线策略 660/650/637（+49.3%/+47.1%/+44.1%）；BeamRider 4512→6768/7000/6688（+50.0%/+55.1%/+48.2%）。表 II（DQN）：SpaceInvader 2435→3161/3401/3039（+29.8%/+39.7%/+24.8%）；Breakout 430→620/610/590（+44.2%/+41.9%/+37.2%）。原文无跨游戏统一分数表，曲线为主。证据等级 A：全文已读；venue 据 brief 记 IJCNN 2024，arXiv 页 Comments 未注明，M5 复核。

**优点**。把 peer 共训范式引入 DRL，不依赖预训练 teacher；注意力加权显式利用策略间决策差异；决策与特征双信号；PPO、DQN 两类算法框架均接入。

**缺陷与未解决问题**。评述：peer 数固定为 3，规模上界与最优群体大小未讨论；仅 Atari 离散游戏，连续控制、多智能体自博弈未验证；状态在共享环境产生，与单一学生自采样的边界未形式化；双损失权重设定与注意力稳定性缺少分析；报告增益基于少数游戏与有限曲线，方差与可复现性信息不足。

**后续影响**。是 DRL 侧 T2 群体共训的代表工作，承接 5.2 的策略蒸馏与 5.3–5.7 的在线互教构件；其差异化聚合思路与 LLM/agent 侧多 teacher 加权混合形成跨域对照，留待 M3b 与第 6 章比较。

分类定位：[T2/S2/K1+K3/L1+L4/A1]

**前半章过渡**。前半章沿四条线索推进：Hinton 的静态冻结 teacher（T0）确立软标签范式；Rusu 把蒸馏迁入 RL 但轨迹仍出自 teacher；Anil、Zhang 走向对称 peer 互教；Lan、Guo、Wu 在单/多模型内构造即时集成与复合 teacher；Yu 则把 peer 共训带回 DRL。由此积累的静态→同步→peer→集成线索，将在 5.9–5.16 交给后半章：理论收敛修正、实时蒸馏、LLM on-policy 与 agent 场景。
