# M4b 模块：6.3 知识载体 / 6.4 散度与目标 / 6.5 应用域 / 第 8 章 应用场景与部署实证

> 模块边界：本文件只负责 D3（知识载体）、D4（散度与优化目标）、D5（应用域）三个维度的分类综述，以及第 8 章的域级案例与部署实证深描；第 4 章分类框架、6.1 时序拓扑、6.2 轨迹/状态来源由 M4a 撰写，本文件不重复。
> 证据口径：引用键仅使用 M0 §5 定稿注册表；A=全文已读，B=摘要/题录级，C=官方框架文档，D=综述二手线索。凡 B/C 级条目，正文只陈述其摘要或文档可支撑的内容，不补填未核实数字；跨基准数字不作排名。公式 6.3/6.4 节按 (6.x) 连续编号，第 8 章按 (8.x) 编号。

## 6.3 按迁移知识载体

本节沿 D3 维度区分 OPD 家族迁移的知识形态：K1 动作分布/next-token logits/soft label，K2 价值与优势，K3 隐层特征与 attention map，K4 关系型/contrastive 知识，K5 轨迹级行为序列，K6 辅助信号。同一方法可同时携带多种载体（如 K1+K3、K1+K2），定位码在首次出现处按主码+副码标注。

### 6.3.1 K1：动作分布 / next-token logits / soft label

**机制。** teacher 在给定状态或上下文上输出条件分布（软化后概率），student 拟合该分布而非硬标签；温度 $T$ 软化暴露类间相对相似度（dark knowledge）：

$$q_i^{T}=\frac{\exp(z_{\phi,i}/T)}{\sum_j\exp(z_{\phi,j}/T)},\qquad L_{\mathrm{KD}}=D(p_\theta\Vert q_\phi^{T}) \tag{6.1}$$

**代表方法。** Hinton et al. 2015 soft label 蒸馏是谱系源头 [@hinton2015distilling]（[T0/S1/K1/L1/A4]）；Rusu et al. 2015 在 Atari 把大 DQN teacher 动作分布压入小 student [@rusu2015policy]（[T0/S1/K1/L1/A1]）；DML 以 peer 间对称 KL 互教类别分布 [@zhang2018deep]（[T2/S3/K1/L1/A4]）；GKD 在学生自生成序列上接受逐 token 概率监督 [@agarwal2024gkd]（[T0/S2/K1/L1/L2/L3/A4]）；实时策略蒸馏与 OPD-DA 群体共训同以动作分布为首要载体 [@sun2019rtpd; @yu2024opdda]。

**适用条件。** teacher 与 student 共享动作空间或词表；teacher 为白盒，可提供归一化概率或 logits；监督状态两侧可对齐。

**失效模式。** 容量差距过大时软标签相似度难以被小模型吸收；黑盒 teacher 只能返回单点动作/文本，分布载体退化为 K5；teacher 轨迹监督下学生自访问状态的分布失配仍在（见第 7 章）。

### 6.3.2 K2：Q 值、return、advantage

**机制。** 不直接迁移分布，而迁移价值估计：状态-动作价值 $Q^\pi(s,a)$、回报 $G_t$ 或优势 $A^\pi(s,a)$，典型拟合目标为

$$L_Q=\sum_{s,a}\bigl(Q^{\pi_\theta}(s,a)-Q^{\pi_\phi}(s,a)\bigr)^2 \tag{6.2}$$

**代表方法。** Czarnecki et al. 2019 的理论基准含 teacher V-reward 变体，把价值信号引入策略蒸馏回路 [@czarnecki2019distilling]（[T0/T1/S1/S2/K1+K2/L6/A1/A2]，A/full）；Sun & Zhang 2022 的 EPD/DPD 在 DQN 框架下同时使用动作分布与 Q 值监督 [@sun2022epd]（[T4/S1/K1+K2/L4/A1/A2]，全文未取得、目标函数未细化）。

**迁移困难（综述评述）。** 其一，价值尺度无界：概率落在 $[0,1]$，而 $Q$、return 随回报尺度漂移，跨任务不可直接对齐。其二，需解 $Q$ 评估：online teacher 与 peer 价值函数仍在非平稳更新，拟合对象本身在移动。其三，MSE 吞掉小差距：大 $Q$ 动作的平方误差主导损失，策略关键的小幅差距被淹没；Rusu 2015 对比过分布级 KL 与输出拟合目标（摘要级，细节未核实），分布级目标对小差距更敏感。

**K1 转 K2 的回路改造。** Czarnecki et al. 指出朴素 on-policy 蒸馏更新不构成梯度向量场，需引入修正奖励

$$\hat r_t=-\ell\bigl(\pi_\phi(\tau_{t+1})\Vert\pi_\theta(\tau_{t+1})\bigr) \tag{6.3}$$

把分布匹配散度折算成标量奖励，塞回策略梯度回路。从载体角度看，这一做法本质上是把 K1 的分布匹配转写为 K2 风格的回报/优势信号：监督不再以分布损失直接反传，而以可进 PG 回路的标量价值形式参与信用分配。

**适用条件。** 环境有可估计的价值/回报信号；回报尺度可跨任务归一化；student 与 teacher 同构价值头。

**失效模式。** 非平稳 teacher 使 $Q$ 拟合目标震荡；连续控制中价值估计方差更大；纯 MSE 拟合可能学到幅值标定而非策略行为。

### 6.3.3 K3：隐层特征、attention map、embedding

**机制。** 在中间表示层对齐，而非只对齐输出分布。需区分两类对齐：

- **隐层特征对齐**：逐层（或选定层）对齐激活向量，常见 L2 距离并配合可学习投影 $W_l$ 补偿维度差：

$$L_{\mathrm{feat}}=\sum_l\Vert W_l f^S_l-f^T_l\Vert^2 \tag{6.4}$$

- **attention map 对齐**：对齐注意力权重图（头、层为下标），通常用 L1 或 Frobenius 距离：

$$L_{\mathrm{attn}}=\sum_{h,l}\Vert A^S_{h,l}-A^T_{h,l}\Vert_1 \tag{6.5}$$

**代表方法。** PCL 以 peer 特征拼装出 ensemble teacher，同时携带 logits 与特征两类载体 [@wu2021pcl]（[T2/S1/K1+K3/L1+L4/A4]）；DistilBERT 在预训练阶段叠加 cosine 特征距离与 LM、蒸馏三损失 [@sanh2019distilbert]（[T0/S1/K1+K3/L4/A4]）；OPD-DA 的决策损失之外另加中间层特征损失 [@yu2024opdda]（[T2/S2/K1+K3/L1+L4/A1]，A/full）。

**前提与失效（综述评述）。** 硬前提是架构可比：层数、通道/隐藏维度、空间或 token 粒度可对应；不可比时需引入投影层，而投影本身可能抹掉可迁移信息。attention map 对齐还要求头数与 token 结构可对应。特征对齐可能拟合 nuisance 表示而非行为策略；视觉离线 KD 中常见，DRL 策略与 LLM 序列策略中的迁移收益证据仍薄。

### 6.3.4 K4：关系型 / contrastive 知识

**研究空白。** 本批注册表内没有以样本间关系、相对相似度或 contrastive 对齐为主要载体的 OPD 原始方法，无法列出 ≥2 个代表方法。已检索线索：两篇 KD 综述分别把 similarity/关系型知识与 contrastive、cross-modal 条目列入知识类型枚举 [@gou2020kd; @mansourian2025survey]（A/full，综述口径，D/A 级线索），未形成可引用的原始论文键；按规范不凑数，待核实后再建键。

### 6.3.5 K5：轨迹级行为序列（示范、经验回放）

**机制。** 迁移对象是整条示范轨迹或序列，student 在序列级拟合 teacher 行为路径，典型为序列似然/行为克隆损失：

$$L_{\mathrm{seq}}=-\sum_{t=1}^{L}\log p_\theta(x_t\mid x_{<t};\tau_\phi) \tag{6.6}$$

**代表方法。** Sequence-Level KD 在 NMT 上以 teacher 生成译文为序列级监督压缩 student [@kim2016seqkd]（[T0/S1/K5/L4/A4]）；DAgger 作为模仿学习谱系源头，在 learner 访问状态上迭代聚合专家示范，对应 S4/K5，但不是 OPD 方法 [@ross2011dagger]（[—/S4/K5/L4/A2/A5]）；SPIN 以模型与自身历史实例对弈，序列级偏好为载体，属自蒸馏退化情形 [@chen2024spin]（[T7/S2/K5/L4/A4]）。

**适用条件。** teacher 可产出完整示范轨迹；评测允许序列级模仿；token/动作级分布不可得（黑盒 teacher）时，K5 是退化可选项。

**失效模式。** 序列级目标不把信用分配到具体动作或 token；teacher-forced 示范在学生自访问状态上产生 exposure bias；自博弈序列偏好缺少显式分布监督，收敛依赖示范质量。

### 6.3.6 K6：辅助信号（格式、工具调用约束、verifier 反馈）

**机制。** teacher 不提供分布或价值，而提供结构化辅助信号：rationale 步骤、格式约束、工具 schema、验证器反馈等，与主任务损失并行监督。

**代表方法（部分空白）。** 直接以辅助信号为主载体的是 Distilling Step-by-Step：LLM teacher 抽取 rationale，小 student 多任务学习 rationale 生成与标签预测，测试时无需 LLM [@hsieh2023distillstep]（[T0/S1/K6+K1/L4/A4]）。对照线索：SMOPD 的工具调用与格式奖励、Uni-OPD 的 outcome margin 校准编码上归入 K1+L8，未单列 K6 [@wang2026smopd; @hou2026uniopd]；Zhang 2026 综述把 verifier 反馈列为反馈类型之一 [@zhang2026formula]（综述线索）。**研究空白**：on-policy 设定下以 verifier 反馈或格式约束为独立载体的原始方法，本批未检索到可建键证据。

**失效模式。** 辅助信号质量依赖 teacher；rationale 测试时可能不可得；辅助损失权重失衡会压过策略学习。

## 6.4 按散度与优化目标

本节沿 D4 维度区分匹配准则与优化回路。散度方向的理论性质（模式覆盖/模式搜寻、方差估计）在此只做目标级评述，收敛性与 exposure bias 的深入分析归第 7 章。

### 6.4.1 L1：forward KL

$$D_{\mathrm{KL}}(p_\theta\Vert q_\phi)=\sum_v p_\theta(v\mid c_t)\log\frac{p_\theta(v\mid c_t)}{q_\phi(v\mid c_t)} \tag{6.7}$$

**梯度/方差性质。** 期望在 student 支撑上取；teacher 有正概率而 student 未覆盖的区域产生覆盖压力，倾向 mode-covering。梯度只在 student 已有质量处非零，低概率 token 贡献被自身概率缩小，方差与学生采样分布绑定。

**代表方法。** Hinton 2015 标准 KL 蒸馏 [@hinton2015distilling]；DML peer 间 forward KL 互教 [@zhang2018deep]；GKD 的 FKL 对照臂 [@agarwal2024gkd]；EOPD 在 teacher 高熵 token 上叠加 forward KL [@jin2026eopd]。

**适用条件。** 希望学生覆盖 teacher 的多峰分布；teacher 支撑较宽。

**失效模式。** mode-covering 会把学生拉向自身很少访问的 teacher 峰；学生低概率区域的梯度估计方差大；非平稳 teacher 下覆盖目标反复漂移。

### 6.4.2 L2：reverse KL

$$D_{\mathrm{KL}}(q_\phi\Vert p_\theta)=\sum_v q_\phi(v\mid c_t)\log\frac{q_\phi(v\mid c_t)}{p_\theta(v\mid c_t)} \tag{6.8}$$

**梯度/方差性质。** 期望在 teacher 支撑上取，学生只需在 teacher 高概率峰上逼近，倾向 mode-seeking；teacher 集中的区域梯度方差较低，但学生遗漏 teacher 尾部模式的风险更高。

**代表方法。** MiniLLM 以 reverse KL 替换标准 forward KL 做 on-policy 蒸馏 [@gu2024minillm]（[T0/S2/K1/L2/A4]，B/abs）；GKD 的 RKL 对照臂 [@agarwal2024gkd]；EOPD 以 L2 为主、按熵切换 L1 [@jin2026eopd]。

**L1 vs L2 的具体后果（论文声称与综述判断分列）。** MiniLLM 报告 RKL 路径降低 exposure bias、生成更精、校准更好（B/abs，摘要未给表格式分数）；其 mode-seeking 取向同时可能压缩输出多样性，这是综述层面的条件性判断，论文摘要未把多样性损失作为结论报告。GKD 在其实验设置下报告 JSD 在翻译任务最优、on-policy 普遍优于 off-policy（B/abs，具体数据集与百分数待核）。**必须强调**：以上均为各自设置下的观察，不构成 FKL/RKL/JSD 的普适排序；最优方向随任务形态、teacher 熵与容量差距变化，跨方法只在同设置内比较。

### 6.4.3 L3：JSD / generalized JSD

$$D_{\mathrm{JSD},\beta}(p_\theta\Vert q_\phi)=\beta D_{\mathrm{KL}}(p_\theta\Vert m)+(1-\beta)D_{\mathrm{KL}}(q_\phi\Vert m),\quad m=\beta p_\theta+(1-\beta)q_\phi \tag{6.9}$$

**梯度/方差性质。** 以混合分布 $m$ 为公共参考，削弱方向不对称性；JSD 有界，对极端比值更稳健；$\beta$ 是额外超参。

**代表方法。** GKD 的 generalized JSD 对照臂 [@agarwal2024gkd]；DistiLLM 的 skew KL 归 JSD/广义散度族，配合自适应 off-policy 利用学生生成输出 [@ko2024distillm]（[T0/S2/S3/K1/L3/A4]，B/abs）。

**适用条件。** 需要在覆盖与 mode-seeking 之间折中；对散度数值爆炸敏感的大规模词表设定。

**失效模式。** $\beta$ 与 skew 系数需调；自适应 off-policy 混合与严格 on-policy 的边界在论文口径中需说明。

### 6.4.4 L4：cross-entropy / MSE

交叉熵作用于归一化概率分布：

$$H(q_\phi,p_\theta)=-\sum_v q_\phi(v\mid c_t)\log p_\theta(v\mid c_t) \tag{6.10}$$

MSE 作用于未归一化 logits 或特征向量，不要求 softmax：

$$\ell_{\mathrm{MSE}}=\|z_\theta-z_\phi\|^{2} \tag{6.11}$$

**梯度/方差性质。** CE 等价于固定 teacher 分布下的对数似然，梯度直接指向 teacher 概率质量；MSE 对大幅值 logits/特征敏感，误差平方被大分量主导。

**代表方法。** Model Compression 以 ensemble 标注拟合小网络 [@bucilua2006model]（[T0/S1/K1/L4/A6]）；Ba & Caruana 深网输出浅层拟合 [@ba2014do]（[T0/S1/K1/L4/A4]）；SeqKD 序列级 CE [@kim2016seqkd]；DistilBERT 三损失组合 [@sanh2019distilbert]；EPD/DPD 的拟合类目标（MSE 未细化，待复核）[@sun2022epd]。

**失效模式。** MSE 吞掉小差距（同 K2 评述）；硬标签 CE 丢失类间相对相似度；CE 要求两侧同为分布，logits 幅值信息在 softmax 后不可恢复。

### 6.4.5 L5：top-k / 截断支撑集散度

**机制。** 散度只在 teacher（或 student）分布的 top-$k$ 支撑集上计算，裁掉词表长尾的噪声概率质量：

$$D_{\mathrm{KL}}^{\mathrm{top}\text{-}k}(p_\theta\Vert q_\phi)=\sum_{v\in\mathrm{Top}_k(q_\phi)}p_\theta(v\mid c_t)\log\frac{p_\theta(v\mid c_t)}{q_\phi(v\mid c_t)} \tag{6.12}$$

**研究空白与线索。** 本批注册表内没有以截断支撑/top-$k$ logits 蒸馏为正式目标函数的原始论文。已检索线索：verl 框架文档提及 teacher logprob 与 top-$k$ 稀疏分布作为接口配置（C/doc，只支撑“框架提供该选项”，不支撑方法优劣）[@verl2025opd]；EOPD 的 top-$k$ 选择是熵感知切换的附加超参，并非独立截断散度目标 [@jin2026eopd]。CleanCM 一类截断支撑蒸馏工作未取得可点开的题录，按 M0 §6.3 规范不建键、不作事实断言，待核实后再纳入。

**失效模式（机制层面）。** 尾部 token 信息被整体丢弃；$k$ 随任务熵变化，固定 $k$ 在高熵推理与低熵格式化任务间不可通约。

### 6.4.6 L6：熵正则化

$$L=L_{\mathrm{KD}}-\beta\,H(\pi_\theta) \tag{6.13}$$

**梯度/方差性质。** 熵 bonus 对抗蒸馏收敛到单一峰的 mode collapse；Czarnecki et al. 对熵正则估计量的方差有分析（A/full，tabular/网格世界设定）。

**代表方法（部分空白）。** 直接证据为 Czarnecki 2019 的 entropy regularised 与 expected entropy regularised 变体 [@czarnecki2019distilling]（A/full）。EOPD 熵感知切换是按 teacher 熵选 KL 方向，属 L1/L2 路由而非熵正则项 [@jin2026eopd]。**研究空白**：peer 互教与 LLM on-policy 下以显式熵正则为主目标的第二条代表方法，本批未检索到可建键证据。

**失效模式。** $\beta$ 在保真度与探索强度间折中；过大则学生拒绝收敛到 teacher 行为。

### 6.4.7 L7：advantage 加权 / PPO 式裁剪重要性采样

**两条工程路径（必须分开陈述）。**

1. **直接反传（GKD 式）**：蒸馏损失作为可微损失直接对 student 策略参数反传，监督附着于 token/状态级分布匹配，不经 PG 优势折算。
2. **PG 式裁剪重要性采样**：把 $-\text{distill\_loss}$ 折算为 advantage，进入 PPO/GRPO 式策略梯度回路，带重要性采样比裁剪：

$$L_{\mathrm{PG}}=\mathbb E_t\bigl[\min(\rho_t\hat A_t^{\mathrm{distill}},\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t^{\mathrm{distill}})\bigr],\quad \rho_t=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)} \tag{6.14}$$

$$\hat A_t^{\mathrm{distill}}=-\ell_{\mathrm{KD},t} \tag{6.15}$$

**代表方法。** DOPD 按 advantage gap 路由 token 监督强度与目标 [@yu2026dopd]（[T3/S2/K1/L7/A4/A5]，B/abs）；Pathology 分析论文以 advantage 裁剪、log 尺度压缩缓解长度利用病理 [@wang2026pathology]（[T0/S2/K1/L7/A4]，B/abs）；verl 框架文档同时提供上述两条路径的配置项（`use_policy_gradient`、`loss_max_clamp` 等）[@verl2025opd]（C/doc）。**证据边界**：C 级文档只支撑“框架提供该选项”，不支撑“PG 式路径优于直接反传”；本批没有同基准对照实验比较两条路径。

**适用条件。** 已有现成 PG/RL 回路；需要 rollout 或 token 级信用分配；蒸馏信号可折算为标量 advantage。

**失效模式。** 裁剪偏置截断高优势样本更新；advantage 尺度未标定会主导任务梯度；off-policy 采样比漂移破坏重要性采样有效性。

### 6.4.8 L8：与 RL 奖励或任务损失联合优化

**两类联合方式。**

- **加权求和**：蒸馏损失与任务损失（监督标签或 RL 回报）按权重叠加：

$$L=L_{\mathrm{task}}+\gamma L_{\mathrm{KD}} \tag{6.16}$$

- **蒸馏作为稠密奖励**：分布匹配损失折算为每步稠密奖励，进入奖励最大化回路：

$$r_t^{\mathrm{joint}}=r_t^{\mathrm{task}}+\gamma_{\mathrm{KD}}\bigl(-\ell_{\mathrm{KD},t}\bigr) \tag{6.17}$$

**代表方法。** GKD 可与 RLHF/RL 微调衔接 [@agarwal2024gkd]；Simple-OPD 热身与 OPD 阶段均与任务训练联合 [@liu2026simpleopd]（[T0/S1→S2/K1/L8/A4]）；Uni-OPD 以 outcome margin 校准 token 指导与结果奖励序一致 [@hou2026uniopd]；G-OPD 把 OPD 形式化为 KL 约束 RL 的特例：奖励与 KL 等权时即标准 OPD，奖励缩放 >1（ExOPD）可外推 [@yang2026gopd]（[T0/S2/K1/L8/A4]，“OPD 是 KL 约束 RL 特例”为论文理论主张）；SMOPD 多奖励专家合并进单一 student [@wang2026smopd]；Guided-OPD turn 级介入与任务轨迹优化联合 [@li2026guidedopd]；verl 文档 `use_task_rewards=true` 时最终损失为 $\mathcal L_{\mathrm{policy}}+\lambda_{\mathrm{distill}}\mathcal L_{\mathrm{distill}}$ [@verl2025opd]（C/doc）。

**失效模式。** 奖励与蒸馏权重失配时两条目标互相拉扯；蒸馏稠密奖励可能掩盖真实任务奖励的信用信号；reference model 选择依赖 teacher 预 RL 版本可访问性（G-OPD 自述局限）。

## 6.5 按应用域

本节只做按域的分类定位与代表方法点名：给出各域典型约束、OPD 主要形态与空白；域级案例、基准与部署约束的深描统一放在第 8 章，此处不展开实验细节。

### 6.5.1 A1：Atari / 离散游戏

离散有限动作空间，回合制可重复采样 rollout；teacher 多为 DQN 或 PPO 策略，白盒可查动作值；算力中等，单局交互成本低，策略网络容量小、压缩空间明确。奖励稀疏程度、生命数与帧堆叠设置直接影响学习曲线，teacher 策略可反复查询，样本复用成本低。本域是 DRL 策略蒸馏与在线共训证据最集中的区域：压缩取向有 Rusu 2015，把大 DQN teacher 的动作分布压入小 student 并支持多任务策略合并 [@rusu2015policy]；实时跟踪有 Real-time PD，teacher 训练与 student 蒸馏同步推进 [@sun2019rtpd]；ensemble 虚拟 teacher 有 Ensemble PD 与 EPD 两条线，以集成分布缓解实时监督不稳定 [@sun2020ensemble; @sun2022epd]；对称 peer 群体共训有 OPD-DA，三条策略同环境互教并以决策注意力加权 [@yu2024opdda]。主要形态为动作分布（K1）对齐，辅以特征或 Q 值副载体；损失以 KL、CE 与 MSE 拟合类为主。空白：在线 peer 蒸馏基本局限于 Atari 离散域；评测起始协议不统一导致跨工作数字不可比；连续动作与多任务共训的代表工作在本批证据不足。

### 6.5.2 A2：连续控制 / 机器人

连续动作空间，策略需输出高维动作向量并常配高斯或混合分布；样本成本高，安全约束强，部署对延迟敏感；teacher 往往是昂贵的专家策略，可查询次数有限，价值估计方差也大于离散域。库内直接证据薄：Czarnecki 2019 在理论基准中讨论连续控制变体与价值信号迁移，但结论基于 tabular/网格世界设定 [@czarnecki2019distilling]；Sun & Zhang 2022 触及连续控制任务，IEEE 全文未取得、结论待复核 [@sun2022epd]；DAgger 是可对照的模仿学习谱系源头，在 learner 访问状态上迭代聚合专家示范，而非 OPD 方法 [@ross2011dagger]。本域 OPD 的可能形态是连续策略分布对齐与价值/优势迁移，但注册表内没有连续控制上 ensemble 或 peer 蒸馏的代表工作。**研究空白**：连续控制与机器人场景下的在线策略蒸馏代表方法未检索到；样本效率、动作连续性与安全约束如何改变蒸馏目标，缺少同行评议实证，缺口留待第 8.2 节与 M6 前沿章标注。

### 6.5.3 A3：多智能体 / 自博弈

多个智能体在共享环境中交互，监督对象不仅是单策略性能，还包括群体内协作或对抗关系；核心难点是多智能体信用分配：某个结局归因于哪个 agent、哪一步动作。库内边界案例为 SPIN：模型与自身历史实例对弈，以序列级偏好为载体，属 T7 自蒸馏退化情形，并非显式多智能体互教 [@chen2024spin]；OPD-DA 的三 peer 同环境共训可视为群体共训的相邻形态，但 peer 间是协作互教而非对抗博弈 [@yu2024opdda]。**研究空白**：MARL 设定下 agent 间显式蒸馏、自博弈课程中的 teacher 角色演化，本批没有可建键的原始证据；多智能体共训的信用分配与蒸馏信号如何按 agent 拆分，是未形成一致口径的问题。自博弈场景下 teacher 取自历史版本还是对手池、其强度随课程如何变化，也缺少系统对照。

### 6.5.4 A4：LLM 压缩与指令微调

动作空间为大词表上的 next-token 分布；student 可自生成 rollout，但 rollout 与 teacher 推理成本高；teacher 通常是白盒大模型，token 级 logits 可得是本域主流形态的硬前提。谱系从序列级离线蒸馏 SeqKD 与表示模型蒸馏 DistilBERT 起步 [@kim2016seqkd; @sanh2019distilbert]，进入 on-policy 阶段后形成 GKD、MiniLLM、DistiLLM、EOPD 及 2026 年一批联合优化、双视角、双教师工作 [@agarwal2024gkd; @gu2024minillm; @ko2024distillm; @jin2026eopd]。载体以 K1 token 分布为主，损失覆盖 FKL/RKL/JSD/CE 与 L8 联合优化。本域方法多以强到弱压缩为目标，student 规模跨十亿至百亿参数族；指令跟随、摘要生成、翻译与数学推理是主流评测任务，评测常区分生成质量、指令遵循与推理正确性三类指标，任务形态影响散度方向与混合采样系数选择。边界情形：黑盒 teacher 拿不到 logits，只能退化为序列级 K5 示范模仿；容量差距、rollout 成本与 teacher 生命周期是本域主要约束，强 teacher 到弱 student 的迁移上限受小模型吸收能力限制。

### 6.5.5 A5：工具调用 / 规划 / 多轮 agent

任务由多轮交互构成，每轮含观察、决策、工具调用与环境反馈；动作约束包括工具 schema、输出格式与可调用空间；跨轮误差会逐轮累积，teacher 可在轮次级介入或全程监督，部署时需回答 teacher 何时退出。库内代表：Guided-OPD 按 turn 介入并按课程衰减退出概率，缓解跨轮分布漂移 [@li2026guidedopd]；SMOPD 先训多奖励专用 teacher 再合并进单一 student，token 级多 teacher 加权混合 [@wang2026smopd]；Uni-OPD 跨 LLM/MLLM 的 outcome 校准可归入相邻形态 [@hou2026uniopd]。规划任务还涉及长程决策与子目标分解，工具返回反馈改变后续状态；teacher 给出的工具 schema 与输出格式约束本身也可作为辅助监督信号。载体以 K1 token 监督为主，目标多为 L8 与任务轨迹优化联合。**研究空白**：turn 级信用分配、teacher handoff/recovery、跨轮分布漂移的系统对照工作很少；每子类代表方法不足两个，介入课程与退出准则缺少跨环境通用方案，属 M6 需继续加厚的区域。

### 6.5.6 A6：部署受限场景（工业控制、无线调度、端侧）

部署端对算力、内存、通信带宽与实时延迟有硬约束；teacher serving 本身是部署成本的一部分，在线蒸馏还需把 teacher 推理或通信纳入端侧预算。库内无直接 OPD 证据：Model Compression 是离线 ensemble 压缩谱系源头，在性能无显著损失下压缩大模型 [@bucilua2006model]；Anil 2018 在线蒸馏服务于大规模分布式训练加速，而非任务策略部署 [@anil2018large]。可引用的工程侧线索来自 verl 框架文档的 teacher logprob 独立资源池设计，属 C 级证据 [@verl2025opd]。端侧 student 通常要求离线部署，在线 teacher 只能以远程接口存在，网络抖动或不可用会直接影响策略稳定性。**研究空白**：工业控制、无线资源调度、端侧部署上的在线/on-policy 蒸馏原始工作未检索到；teacher 通信成本、serving 资源池与端侧 student 的协同约束，目前只有框架级工程经验，缺少同行评议实证；受限场景下是否保留在线 teacher、何时回退为静态蒸馏，也未见系统讨论。

## 8 应用场景与部署实证

### 8.0 导读

本章按 D5 域展开案例与部署实证，与 6.5 互补：6.5 定位形态，本章落到基准、设置与部署约束。证据分级沿用 M0 口径：A 级仅 Czarnecki 2019 与 OPD-DA 读过全文，DRL 其余条目为 Workshop/摘要级，LLM 2026 工作多为摘要级，verl 为 C 级文档。本章不对跨基准数字排名；口径不同则数字不可比。

### 8.1 离散游戏与 Atari

DRL 策略蒸馏的实证起点是 Rusu et al. 2015：在 Atari 2600 上完成三类部署取向——单任务大 DQN 压缩为小 student、多 teacher 策略合并进单一策略、训练中在线跟踪 Q-learning 策略；摘要级记录单任务压缩最高约 15×，多任务蒸馏策略优于单任务 teacher 与联合训练 DQN（B/abs，表格式数字未复核）[@rusu2015policy]。其后沿实时与集成两条线展开：Real-time PD 把 teacher 训练与 student 蒸馏同步推进，摘要记录蒸馏时间减半甚至更少、压缩比可达约 1.7%（B/abs）[@sun2019rtpd]；Ensemble PD 以多 teacher 集成提供更稳定监督，摘要记录部分任务 student 超过 teacher、泛化与稳健性提升，损失方向（reverse KL）来自转述、全文未核实 [@sun2020ensemble]；Sun & Zhang 2022 的 EPD/DPD 进一步缓解 ensemble 数据分布失配（C/B/doc，全文未取得）[@sun2022epd]。群体共训一端，OPD-DA 让三条 peer policy 同环境共训，以 Decision-Attention 差异化组员权重，在 BeamRider、Breakout、SpaceInvaders 上 PPO 与 DQN 学习曲线高于独立训练；全文只给曲线、无表格式百分数（A/full）[@yu2024opdda]。

**评测口径差异（部署实证的首要陷阱）**：Atari 评测存在人类起始状态（human start）与 null-op 起始两类协议，开局随机性、有效时长与难度不同；不同论文即使报同一游戏分数，口径不一致则数字不可比。本批库内条目未统一标注协议，第 8 章不据此排列名次；跨工作比较必须先对齐起始状态协议、帧堆叠与奖励归一化。

### 8.2 连续控制与机器人

**研究空白（显式标注）。** 本批库内没有连续控制或机器人场景下 ensemble/peer 蒸馏的代表工作：Czarnecki 2019 的连续控制讨论停留在理论基准与网格世界/tabular 设定 [@czarnecki2019distilling]；Sun & Zhang 2022 虽含连续控制任务，但 IEEE 全文未取得，结论待复核 [@sun2022epd]。可作对照的是模仿学习谱系 DAgger：在 learner 当前访问状态上迭代收集专家标注，归约到 no-regret 在线学习，误差累积为 $O(\epsilon T^2)$ 量级（综述转述）；它需要可查询专家、不提供分布级软监督，不是 OPD 方法 [@ross2011dagger]。综述判断：连续控制上高斯/混合策略分布对齐、价值迁移与样本效率之间的权衡，目前缺少同行评议实证；把 Atari 上的分布蒸馏结论外推到连续动作空间需谨慎。该空白也意味着连续控制 OPD 在动作连续性约束下的散度选择与样本效率，尚无库内实证可对照。

### 8.3 多智能体与自博弈

库内自博弈边界案例是 SPIN：SFT 起步后模型与自身历史实例对弈，辨别自生成响应与人工示范，序列级偏好损失（DPO 式）更新；摘要记录多基准提升、可超过补充 GPT-4 偏好数据的 DPO，理论上全局最优仅在策略对齐目标分布时达到（B/abs）[@chen2024spin]。它与 OPD 的边界在于：没有外部 teacher 分布监督，teacher 是自身历史版本，归 T7 退化情形。相邻的群体共训形态是 OPD-DA 三 peer 协作互教，peer 间共享环境状态并差异化加权 [@yu2024opdda]。**部署级难点**：多智能体信用分配——联合结局如何归因到单个 agent 的单步动作——在蒸馏语境下被放大：蒸馏信号若按群体轨迹折算，无法区分哪个 peer 该被对齐；本批没有按 agent 拆分蒸馏优势的证据。自博弈课程中 teacher 角色（历史版本/对手池）何时强于 student、何时成为瓶颈，也缺少系统分析；群体共训与自博弈的评测同样缺少统一的对手强度协议。

### 8.4 LLM 压缩与指令微调

LLM 侧实证链从离线序列蒸馏延伸到 on-policy：SeqKD 在 NMT 上以 teacher 译文做序列级监督，学生速度约 10× 于 teacher，相对无 KD 基线 greedy/beam 分别 +4.2/+1.7 BLEU，剪枝后参数量约 1/13、BLEU −0.4（B/abs）[@kim2016seqkd]；DistilBERT 以 LM、蒸馏、cosine 三损失压缩 40% 参数，摘要记录保留 97% 语言理解、快 60%（B/abs）[@sanh2019distilbert]。on-policy 阶段：GKD 让学生在自生成序列上接受 teacher 逐 token 监督，$\pi_{\mathrm{mix}}=\lambda p_\theta+(1-\lambda)p_{\mathrm{data}}$ 混合采样，FKL/RKL/JSD 对照并可接 RLHF（B/abs，数据集与百分数待核）[@agarwal2024gkd]；MiniLLM 以 reverse KL 做 on-policy 优化，摘要报告生成更精、exposure bias 更低、校准更好（B/abs）[@gu2024minillm]；DistiLLM 以 skew KL 与自适应 off-policy 提升输出利用效率，摘要记录相对近期 KD 最高 4.3× 提速（B/abs，基准设定待核）[@ko2024distillm]；EOPD 按 teacher 熵在 RKL/FKL 间切换，六个数学推理基准上 Pass@8 相对基线 OPD +1.37/+2.39/+5.05（0.6B/1.7B/4B，B/abs）[@jin2026eopd]。

**硬前提评述**：主流 token 级白盒 logits 蒸馏要求 teacher 可暴露逐 token 概率或 logprob；黑盒 teacher 只能返回文本，分布载体不可得，监督退化为序列级 K5 示范模仿（见 6.3.5）。部署成本集中在学生 rollout 生成与 teacher 逐轮推理两段，on-policy 设定下 teacher 查询率高，是 A4 主要开销来源。

### 8.5 工具调用、规划与多轮 agent

多轮 agent 的实证代表是 Guided-OPD：Qwen3 student 由 Qwen3-30B-A3B teacher 按 turn 介入，介入概率随课程衰减到 0；在 ALFWorld、ScienceWorld、WebShop 上，摘要记录相对 vanilla OPD 的 Score 平均相对增益 21.1%、Success Rate +25.5%，小 student 增益更大（B/abs，分任务分数与学生规模未核实）[@li2026guidedopd]。SMOPD 走 Specialize-and-Merge 两阶段：先按互补/冲突奖励配置训练多个专用 teacher，再 OPD 合并进单一 student，token 级多 teacher 加权混合；摘要记录在 1.5B/3B/7B backbone 上优于 GDPO，具体分数未核实（B/abs）[@wang2026smopd]。

**部署级难点**有二。其一，跨轮误差累积：前几轮小偏差改变后续上下文，介入轮次之外的漂移逐轮放大；turn 级门控即对此的工程回应。其二，teacher 何时退出：衰减过快，student 未学稳即暴露于自生成错误；过慢则保留 serving 成本，退化为准在线监督。退出后纯 on-policy 稳定性依赖衰减安排，本批尚无跨环境退出准则。

### 8.6 部署受限场景（工业控制、无线调度、端侧）

**研究空白（显式标注）。** 本批未检索到工业控制、无线资源调度或端侧部署上 OPD 的同行评议实证；库内相邻条目均为离线压缩或分布式训练：Model Compression 在 KDD 表格/网页类任务上把大型 ensemble 压成小网络（B/abs）[@bucilua2006model]；Anil 2018 以并行副本互教在 SGD 加并行失效后仍提速约 2×，服务于分布式训练而非端侧策略部署（B/abs）[@anil2018large]。

可论述的部署约束（综述判断，非实证结论）：受限场景的部署预算可分解为 student 本地成本与 teacher 查询成本两项，

$$C_{\mathrm{deploy}}=C_{\mathrm{student}}+\rho\,C_{\mathrm{teacher}},\qquad \rho=\frac{\text{teacher 查询次数}}{\text{student 决策次数}} \tag{8.1}$$

在线/on-policy 蒸馏若保持高 $\rho$，teacher 推理与通信即违反端侧延迟与带宽预算；工程上需降低查询频率、缓存 teacher 输出或改用滞后/静态 teacher。C 级工程证据：verl 文档把 teacher logprob 计算放在独立资源池，student 优化复用 PPO/GRPO worker，支持多 teacher 与异步 trainer 三阶段重叠调度 [@verl2025opd]；该证据只支撑“框架如此设计”，不支撑受限部署收益。

### 8.7 本章判断

综述层面的条件性判断如下。**第一，应用侧的真实瓶颈首先是 teacher 可得性与评测不可比，而非蒸馏算法本身。** teacher 是否白盒、能否暴露 logits、可查询次数与成本，决定可选载体与目标函数；Atari 起始协议、LLM 基准与规模设定不统一，使跨方法数字无法横向排名。**第二，证据分布严重不均**：A1 离散游戏与 A4 LLM 压缩有连续方法链，A2、A3、A6 基本处于空白或仅有谱系对照。**第三，部署级问题尚未被系统回答**：teacher 生命周期与退出准则、serving 成本、跨轮误差累积、非平稳 teacher 下的监督可靠性，在库内多为工程经验或摘要级主张。后续实证应在同基准、同口径下报告 teacher 查询率、student 容量与延迟成本，而非只报任务分数。

## 新增引用键申请（M4b）

无。本文件全部引用键来自 M0 §5.1/§5.3 定稿注册表；K4、L5、A2/A3/A6 中标注的未核实线索均未建键，待 M0 回原始渠道核实后由 M7 核准并入。
