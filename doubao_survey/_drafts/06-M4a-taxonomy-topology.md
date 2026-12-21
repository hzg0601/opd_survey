# M4a 模块：第 4 章分类框架 + 6.1 时序拓扑 + 6.2 轨迹/状态来源

> 规范依据：`00-brief.md` §5 五维编码、§4 记号、§8 引用规范、§10 写作规范；定位码与判定理由取自 `01-M0-literature.md` §4；与 `02-M1-definitions.md` §2.3 的 2×2 判定表衔接而不重复其定义。引用键仅用 M0 §5.1 定稿键。
> 证据等级：A 全文已读；B 摘要/题录级；C 官方框架文档；D 二手解读（仅线索）。

---

## 4 分类框架

### 4.0 章首导读

已有四篇对照综述对蒸馏的分类路径各不相同：视觉 KD 综述按知识类别与训练方案罗列方法 [@gou2020kd; @mansourian2025survey]，LLM on-policy 综述按反馈信号、teacher 可访问性与损失粒度组织对照表 [@song2026opdsurvey; @zhang2026formula]。两条脉络各成体系，却没有在同一套坐标下并置——同一标签（如“在线蒸馏”“多教师蒸馏”）在 DRL 侧与 LLM 侧指代不同的机制：前者约束 teacher 是否同步演化，后者约束监督状态是否来自学生自身。把方法压成一维列表，正是“同名异实”反复出现的根源。

本章把分类拆成五条可独立判定的轴：teacher–student 时序拓扑（D1）、轨迹与状态来源（D2）、知识载体（D3）、散度与优化目标（D4）、应用域（D5）。M1 §2.3 已给出 online × on-policy 的 2×2 判定表；本章不重复那一表的定义辨析，而是将其升级为完整的五维编码与两张二维矩阵：先在 4.1 固定逐维判定规则，再以 D1×D2（4.2）与 D3×D4（4.3）两张矩阵定位全部在册方法，4.4 给出可独立阅读的方法定位总表，4.5 提炼矩阵层面可读出的四个结构性结论，4.6 交代框架自身的局限。

### 4.1 五个维度与编码

每个方法在首次出现处标注定位码 `[T?/S?/K?/L?/A?]`。对在册方法 $i$，定位向量记为

$$
\mathbf{m}_i=(T_i,S_i,K_i,L_i,A_i), \tag{4.1}
$$

五维分别按下述可操作提问判定；编码枚举不得改名、不得增删。

**D1 teacher–student 时序拓扑**。核心提问：teacher 参数是否随 student 共同更新？teacher 角色由谁产生？`T0` 冻结静态 teacher：teacher 预先训练完成、参数全程静止，作为对照基线；`T1` 实时同步 teacher–student：teacher 仍在训练，与 student 处于同一优化阶段；`T2` 对称 peer 互教：多个 peer 互为 teacher，角色对等，含 codistillation、DML 与群体协同；`T3` EMA / lagged teacher：teacher 权重为 student 或 peer 权重的指数滑动平均，不独立接受任务梯度；`T4` on-the-fly ensemble 虚拟 teacher：由多分支或多成员 logits 即时聚合而成，无独立可区分专长的专家；`T5` 多 teacher 专家混合：存在两个及以上专长可区分的 teacher，按权重或路由混合；`T6` 按 turn / 课程门控的介入式 teacher：teacher 按轮次或课程条件介入、可退出；`T7` 自蒸馏退化情形：teacher 即 student 的副本或历史版本，不构成独立外部角色。边界情形：EMA teacher 随训练演化但不独立受梯度，单列 T3，不并入 T0 或 T1；兼具对等互教与即时聚合的方法，主码取角色关系更贴近的一维，另一维记副码（见 4.4）。

**D2 轨迹与状态来源**。核心提问：监督附着的样本由谁生成？被监督的状态/上下文分布等于谁的策略？`S0` 离线数据集：固定训练集合，与当前策略无关；`S1` teacher 生成的轨迹/状态；`S2` student 自身 on-policy rollout；`S3` teacher–student 混合插值采样，即式 (2.17) 意义下的 $\pi_{\mathrm{mix}}$；`S4` DAgger 式迭代聚合：在 student 当前状态上回采专家标注，聚合进数据集再训练；`S5` stale checkpoint / 延迟 buffer：对端预测来自陈旧权重或异步延迟缓冲。边界情形：纯学生采样记 S2，混合插值记 S3，不把混合样本称作纯 on-policy；热身—蒸馏两阶段方法按主阶段记主码，过渡阶段记副码。

**D3 知识载体**。核心提问：迁移的知识形态是什么？`K1` 动作分布 / next-token logits / soft label；`K2` Q 值、return、advantage；`K3` 隐层特征、attention map、embedding；`K4` 关系型 / contrastive 知识；`K5` 轨迹级行为序列（示范、经验回放）；`K6` 辅助信号（格式、工具调用约束、verifier 反馈）。同一方法同时迁移分布与特征时记复合码 `K1+K3`，不强行择一。

**D4 散度与优化目标**。核心提问：用什么准则匹配两侧分布？优化是否与任务/奖励回路联合？`L1` forward KL；`L2` reverse KL；`L3` JSD / generalized JSD；`L4` cross-entropy / MSE；`L5` top-k / 截断支撑集散度；`L6` 熵正则化；`L7` advantage 加权 / PPO 式裁剪重要性采样；`L8` 与 RL 奖励或任务损失联合优化。散度方向必须写清前后项，禁止只写“KL”（记号见 M1 §2.2）。

**D5 应用域**。`A1` Atari / 离散游戏；`A2` 连续控制 / 机器人；`A3` 多智能体 / 自博弈；`A4` LLM 压缩与指令微调；`A5` 工具调用 / 规划 / 多轮 agent；`A6` 部署受限场景（工业控制、无线资源调度、端侧）。跨域方法记复合域码。

### 4.2 矩阵一：D1 × D2（拓扑 × 采样来源）

下表 7 行对应 T0–T7，6 列对应 S0–S5；格内为“代表方法 key 年份”，无在册方法的格子显式记 `—`。格内条目只做定位，机制评述见 6.1 与 6.2。

| D1 ＼ D2 | S0 离线数据集 | S1 teacher 轨迹/状态 | S2 student on-policy rollout | S3 混合插值 | S4 DAgger 式聚合 | S5 stale buffer |
|---|---|---|---|---|---|---|
| T0 冻结静态 | — | hinton2015distilling 2015；bucilua2006model 2006；ba2014do 2014；rusu2015policy 2015；kim2016seqkd 2016；sanh2019distilbert 2019；hsieh2023distillstep 2023；liu2026simpleopd 2026（热身段） | agarwal2024gkd 2024；gu2024minillm 2024；ko2024distillm 2024；jin2026eopd 2026；hou2026uniopd 2026；yang2026gopd 2026；jang2026veto 2026；li2026adv 2026；wang2026pathology 2026；verl2025opd 2025 | agarwal2024gkd 2024（副）；ko2024distillm 2024（副） | — | — |
| T1 实时同步 | — | sun2019rtpd 2019；rusu2015policy 2015（T1 副注）；czarnecki2019distilling 2019（变体） | czarnecki2019distilling 2019（on-policy 变体） | — | — | — |
| T2 对称 peer | — | guo2020kdcl 2020；wu2021pcl 2021 | yu2024opdda 2024 | zhang2018deep 2018 | — | anil2018large 2018 |
| T3 EMA/滞后 | — | wu2021pcl 2021（T3 副码） | yu2026dopd 2026 | — | — | — |
| T4 on-the-fly 集成 | — | lan2018one 2018；guo2020kdcl 2020（T4 副码）；wu2021pcl 2021（T4 副码）；sun2020ensemble 2020；sun2022epd 2022 | — | — | — | — |
| T5 多教师专家混合 | — | — | wang2026smopd 2026；hou2026uniopd 2026（T5 副码） | — | — | — |
| T6 turn/课程门控 | — | — | — | li2026guidedopd 2026 | — | — |
| T7 自蒸馏退化 | — | — | chen2024spin 2024 | — | — | — |

> 注：ross2011dagger 2011 为 S4 谱系源头（DAgger 迭代聚合），无 D1 拓扑码，不进入表内行位；verl2025opd 另载异步/延迟 buffer 配方（S5 工程线索，证据 C 级），主码记 S2。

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
6. **S4 列除谱系源头外空白**：DAgger 式迭代聚合在 OPD 家族内无直接在册方法；现仅有 ross2011dagger 作为采样机制对照。
7. **T7×S1 空白**：自蒸馏退化拓扑与 teacher 轨迹结合的情形无在册方法；T7 现有方法只落在学生自采样一侧。

### 4.3 矩阵二：D3 × D4（知识载体 × 目标函数）

下表 6 行对应 K1–K6，8 列对应 L1–L8；格内规则同 4.2。

| D3 ＼ D4 | L1 FKL | L2 RKL | L3 JSD/广义 | L4 CE/MSE | L5 top-k 截断 | L6 熵正则 | L7 advantage 加权/裁剪 IS | L8 与 RL/任务联合 |
|---|---|---|---|---|---|---|---|---|
| K1 分布/logits | hinton2015distilling 2015；rusu2015policy 2015；zhang2018deep 2018；lan2018one 2018；anil2018large 2018；guo2020kdcl 2020；wu2021pcl 2021；yu2024opdda 2024；agarwal2024gkd 2024（主）；jin2026eopd 2026（副）；jang2026veto 2026（副） | gu2024minillm 2024；jin2026eopd 2026（主）；agarwal2024gkd 2024（副）；jang2026veto 2026（副） | ko2024distillm 2024；agarwal2024gkd 2024（副） | bucilua2006model 2006；ba2014do 2014；wu2021pcl 2021（副）；yu2024opdda 2024（副）；sun2022epd 2022 | — | czarnecki2019distilling 2019（变体） | yu2026dopd 2026；wang2026pathology 2026 | liu2026simpleopd 2026；hou2026uniopd 2026；yang2026gopd 2026；li2026guidedopd 2026；wang2026smopd 2026；verl2025opd 2025；agarwal2024gkd 2024（副） |
| K2 Q/return/advantage | czarnecki2019distilling 2019（变体） | — | — | sun2022epd 2022 | — | czarnecki2019distilling 2019（主，修正奖励/熵正则变体） | czarnecki2019distilling 2019（变体）；yu2024opdda 2024（决策损失，回报加权） | — |
| K3 特征/attention/embedding | wu2021pcl 2021（副） | — | — | sanh2019distilbert 2019；wu2021pcl 2021（副）；yu2024opdda 2024（副） | — | — | — | — |
| K4 关系/contrastive | — | — | — | — | — | — | — | — |
| K5 轨迹级行为序列 | — | — | — | kim2016seqkd 2016；chen2024spin 2024；ross2011dagger 2011 | — | — | — | — |
| K6 辅助信号 | — | — | — | hsieh2023distillstep 2023 | — | — | — | — |

**不对称读数**：其一，**K2（Q/advantage）与 L7（advantage 加权 / PPO 式裁剪 IS）的交叉格在 LLM 侧几乎空白，在 DRL 侧集中于 czarnecki2019distilling 的理论变体与 yu2024opdda 的决策损失**；LLM 侧的 L7 条目（yu2026dopd、wang2026pathology）载体仍是 K1 token 分布，按优势缺口路由或裁剪，并未把 Q/advantage 本身作为迁移对象。其二，**K4 整行空白**：在册方法未见以关系型/对比知识为显式载体的蒸馏。其三，**L5 整列空白**：top-k / 截断支撑集散度在注册表内无对应方法条目；该类散度在综述线索中被提及 [@zhang2026formula]，但未取得可核实题录，按反造假红线不入格。其四，K3 特征对齐只出现在 L1/L4 拟合类目标下，未见与 L7/L8 联合回路结合。

### 4.4 方法定位总表

下表把 M0 §4 的定位码整理为可独立阅读的总表；冲突码按“主码加粗、副码括注”表示，判定理由要点保留 M0 口径。证据等级沿用 M0 §6.1：A 全文已读，B 摘要/题录级，C 框架文档。

| key | 年份 | T | S | K | L | A | 一句话机制 | 等级 |
|---|---|---|---|---|---|---|---|---|
| hinton2015distilling | 2015 | **T0** | **S1** | **K1** | **L1** | A4 | 预训练大模型软标签经温度软化后压缩给小 student，离线对照基线 | B |
| bucilua2006model | 2006 | **T0** | **S1** | **K1** | **L4** | A6 | 大型 ensemble 打标后离线压缩为小网络，无温度软标签概念 | B |
| ba2014do | 2014 | **T0** | **S1** | **K1** | **L4** | A4 | 深网输出软模仿给浅层全连接网，无在线/自采样成分 | B |
| rusu2015policy | 2015 | **T0**（T1 副注） | **S1** | **K1** | **L1** | A1 | 大 DQN teacher 蒸馏入小策略；训练中曾在线跟踪 Q-learning 策略，时序介于冻结与同步之间 | B |
| zhang2018deep | 2018 | **T2** | **S3** | **K1** | **L1** | A4 | 多 peer 互为 teacher，对称 KL 互教；状态为共享数据集与 peer 输出的混合边界 | B |
| lan2018one | 2018 | **T4** | **S1** | **K1** | **L1** | A4 | 单网络多分支即时聚合 native ensemble 虚拟 teacher，无独立 peer 互教 | B |
| anil2018large | 2018 | **T2** | **S5** | **K1** | **L1** | A6 | 并行同构模型互教，交换陈旧 checkpoint 预测，支撑分布式训练 | B |
| guo2020kdcl | 2020 | **T2**（T4 副码） | **S1** | **K1** | **L1** | A4 | 各 DNN 对等协同，集成预测加输入扰动构造软目标 | B |
| wu2021pcl | 2021 | **T2**（T3、T4 副码） | **S1** | **K1+K3** | **L1+L4** | A4 | 多分支 peer 协作，特征拼装 ensemble teacher 与时序均值 mean teacher 叠加 | B |
| czarnecki2019distilling | 2019 | **T0/T1** 多变体 | **S1/S2** | **K1+K2** | **L6**（L1/L4 变体） | A1/A2 | 理论-经验基准：系统比较 policy distillation 变体，指出朴素 on-policy 更新非梯度向量场，需修正奖励项 | A |
| sun2020ensemble | 2020 | **T4** | **S1** | **K1** | 未核实 | A1 | 多 teacher 集成监督紧凑 student；损失方向仅 brief 转述，全文未核实 | B |
| sun2019rtpd | 2019 | **T1** | **S1** | **K1** | 未核实 | A1 | teacher 训练与 student 蒸馏同步，最新策略实时转移；D4 摘要未细化 | B |
| sun2022epd | 2022 | **T4** | **S1** | **K1+K2** | **L4**（待复核） | A1/A2 | EPD 集成 teacher；DPD 变体缓解数据分布失配；IEEE 全文未取得 | C/B |
| yu2024opdda | 2024 | **T2** | **S2** | **K1+K3** | **L1+L4** | A1 | 三条 peer policy 同环境共训，Decision-Attention 差异化组员权重，无预训练 teacher | A |
| agarwal2024gkd | 2024 | **T0** | **S2**（S3 副码） | **K1** | **L1**（L2/L3 副码，L8 副码） | A4 | 冻结 white-box teacher 在学生自生成序列上逐 token 监督；$\pi_{\mathrm{mix}}$ 混合；可接 RL 微调 | B |
| gu2024minillm | 2024 | **T0** | **S2** | **K1** | **L2** | A4 | reverse KL 模式寻求式 on-policy 蒸馏，学生自采样 | B |
| ko2024distillm | 2024 | **T0** | **S2/S3** | **K1** | **L3** | A4 | skew KL（广义 JSD 族）加自适应 off-policy 混合 | B |
| jin2026eopd | 2026 | **T0** | **S2** | **K1** | **L2**（L1 副码） | A4 | 按 teacher 熵在 RKL 与 FKL 间自适应切换，高熵 token 保留低 FKL | B |
| kim2016seqkd | 2016 | **T0** | **S1** | **K5** | **L4** | A4 | NMT teacher 序列级示范蒸馏，离线 teacher-forced，exposure bias 未处理 | B |
| sanh2019distilbert | 2019 | **T0** | **S1** | **K1+K3** | **L4** | A4 | BERT 预训练阶段蒸馏，MLM 损失加表示余弦对齐 | B |
| hsieh2023distillstep | 2023 | **T0** | **S1** | **K6+K1** | **L4** | A4 | LLM teacher 抽 rationale 作为辅助信号监督小 student，测试时无需 LLM | B |
| chen2024spin | 2024 | **T7** | **S2** | **K5** | **L4**（DPO 式） | A4 | SFT 起步后模型与自身历史实例对弈，无外部 teacher 分布监督 | B |
| liu2026simpleopd | 2026 | **T0** | **S1→S2** | **K1** | **L8** | A4 | 先 teacher CoT LoRA 热身，再转入 on-policy 蒸馏；与任务训练联合 | B |
| hou2026uniopd | 2026 | **T0**（T5 副码） | **S2** | **K1** | **L8** | A4/A5 | 双视角统一框架：学生视角数据平衡，教师视角 outcome-guided margin 校准 | B |
| yu2026dopd | 2026 | **T3** | **S2** | **K1** | **L7** | A4/A5 | 特权 dual teacher / 自 teacher 双路，advantage gap 路由 token 监督 | B |
| yang2026gopd | 2026 | **T0** | **S2** | **K1** | **L8** | A4 | KL 约束 RL 形式化，奖励缩放；reference model 可替换，专家合并入原 student | B |
| jang2026veto | 2026 | **T0** | **S2** | **K1** | **L1/L2** 目标重构 | A4 | logit 空间几何桥接中间目标，低置信 token 抑制有害梯度 | B |
| li2026guidedopd | 2026 | **T6** | **S3** | **K1** | **L8** | A5 | 多轮 agent 中 teacher 按 turn 介入、课程退出，缓解跨轮误差累积 | B |
| wang2026smopd | 2026 | **T5** | **S2** | **K1** | **L8** | A5/A4 | 两阶段 Specialize-and-Merge：多 reward 专用 teacher 合并入单一 student | B |
| li2026adv | 2026 | **T0**（对照设定） | **S2** | **K1** | 诊断性（非新目标） | A4 | 受控 token 翻转度量 teacher 纠错增益，分析论文无新优化目标 | B |
| wang2026pathology | 2026 | **T0**（对照设定） | **S2** | **K1** | **L7** | A4 | 病理分析：ST Mismatch、Length Exploitation；裁剪/log 压缩作轻量正则 | B |
| ross2011dagger | 2011 | —（S4 谱系源头） | **S4** | **K5** | **L4** | A2/A5 | 学习者策略与专家迭代聚合数据集，DAgger 归约；无分布级软监督，不入 OPD 拓扑码 | B |
| verl2025opd | 2025 | **T0**（teacher serving） | **S2**（另载异步 buffer） | **K1** | **L8** | A4 | 框架两路径：GKD 式直接反传；PG 式把 $-\text{distill\_loss}$ 作 advantage 裁剪 IS | C |

### 4.5 用矩阵能读出的四个结论

**结论一：DRL 侧集中在 T1/T2 × S1，LLM 侧集中在 T0 × S2，两条支在矩阵上几乎不重叠。** 矩阵一中，A1/A2 条目落在 T1×S1（sun2019rtpd、czarnecki2019 变体）、T2×S1（guo2020kdcl、wu2021pcl 视觉邻近格）与 T2×S2（yu2024opdda）；而 A4/A5 条目除热身段外几乎全部落在 T0×S2（agarwal2024gkd、gu2024minillm、ko2024distillm 等）。两支共享的格位只有 T0×S1 这一离线压缩对照区；在“同步演化”与“自采样监督”的交叉区域两侧各自成簇，未见同一格位内 DRL 与 LLM 方法互证。需要强调：这一不重叠是**在册文献覆盖的结构性事实**，不代表机制上不可互通；现有综述亦未提供跨支对照实验 [@song2026opdsurvey; @mansourian2025survey]。

**结论二：T6（turn 级门控）与 S4（DAgger 式聚合）是当前最稀疏的行与列。** T6 整行仅 li2026guidedopd 一篇，且落在 S3 混合格；S4 列除谱系源头 ross2011dagger 外无在册 OPD 方法。对照 4.2 空格读数，T6×S1、T6×S2 与 S4 与各拓扑的交叉均空白。综述层面的条件性判断：稀疏首先反映检索覆盖偏向——2026 年 agent 方向新工作题录尚未逐条核实（M0 §6.3）；在补检完成前，不能把“稀疏”直接解读为“机制不可行”，但可以确认：截至本综述基准日，门控介入与迭代聚合两条路线均缺乏可比较的方法族。

**结论三：K3（特征/attention）在 DRL/视觉侧有、在 LLM 侧被 token 级 logits 挤压。** 矩阵二中 K3 行的在册条目为 wu2021pcl、sanh2019distilbert、yu2024opdda，载体均为隐层特征或中间层对齐，目标限于 L1/L4 拟合；LLM on-policy 主流条目（K1 行）全部以 next-token 分布为迁移对象，未见显式的隐层/attention 对齐作为主载体。条件性判断：这一格局部分源于 LLM 蒸馏评测以生成质量与校准为主，特征对齐的收益缺少可比基准；不能据此断言特征对齐在 LLM 侧无效，只能说在册证据尚未覆盖该格。

**结论四：L8（与 RL 联合）在 2024 年后成为主流，直接原因是监督可用性，而非理论优越性。** 矩阵二 L8 列的在册条目集中在 2024–2026 年（liu2026simpleopd、hou2026uniopd、yang2026gopd、li2026guidedopd、wang2026smopd、verl2025opd，以及 agarwal2024gkd 的副码），载体几乎全为 K1；这些方法把蒸馏损失与任务奖励/RL 回路写进同一目标，工程上依托可验证奖励或 outcome 信号提供稠密监督。综述层面判断：L8 流行的可核实动机是学生在自采样 rollout 上需要任务信号约束，纯分布匹配在长序列与多轮 agent 场景下监督稀疏；理论层面“蒸馏 + RL 联合”的收敛与偏差边界，在册证据多为摘要级（B 级），尚不足以支持 L8 相对纯蒸馏存在理论优势的断言。

### 4.6 本章判断

**编码是否互斥？** 五维在设计上要求每维择一主码，但在册方法普遍带复合码：载体复合（K1+K3）、目标复合（L1+L4）、拓扑副码（T2/T4 叠加）。本章的处理是“主码入格、副码括注”，矩阵只在主码格位计数，避免一个方法在同一轴重复占位；代价是矩阵格子的计数不等同于方法总数，4.4 总表为准。**混合码怎么处理？** 当方法在两个拓扑间摇摆（如 rusu2015policy 介于 T0 与 T1），按 M0 判定理由取时序关系更贴近的一维为主码，另一维注明过渡性质；理论基准类方法（czarnecki2019distilling）覆盖多变体，编码按变体集合标注，不绑定单一格位。**证据强度**：总表 33 条中 A 级 2 条、C 级 1 条，其余为 B 级摘要/题录；矩阵中的“空白”首先是在册证据空白，不等于领域空白。视觉 OKD 转引数字与 2026 年 arXiv 条目结论待全文复核（M0 §6.4）；本章结论均限于在册文献，跨支比较留给第 7 章。

---

## 6 细分类型算法综述

### 6.0 章首导读

本章按五维逐轴展开：6.1 沿 D1 时序拓扑，6.2 沿 D2 轨迹/状态来源；D3、D4、D5 由 M4b 展开。每小节统一四件套：**机制 → 代表方法（≥2，key+年份+定位码）→ 适用条件 → 失效模式**；不足 2 个代表方法的小节显式标注 `研究空白` 并说明检索情况；论文声称收益与综述条件性判断分开表述。公式按本章连续编号。

### 6.1 按 teacher–student 时序拓扑

#### 6.1.1 T0 冻结单向

**机制**：teacher 预先训练完成，参数 $\phi$ 全程静止；student 参数 $\theta$ 在冻结目标上拟合软标签或示范，蒸馏损失为

$$
L_{\mathrm{KD}}=\mathbb{E}_{(s,a)\sim S}\!\left[D_{\mathrm{KL}}(\pi_\theta\Vert\pi_\phi)\right], \tag{6.1}
$$

其中 $S$ 为监督样本分布（S1 teacher 轨迹或 S2 学生 rollout，见 6.2）。teacher 不接受 student 侧的梯度反馈。

**代表方法**：① hinton2015distilling 2015 `[T0/S1/K1/L1/A4]`，温度软化软标签的经典范式；② agarwal2024gkd 2024 `[T0/S2/K1/L1/A4]`，冻结 white-box teacher 在学生自生成序列上逐 token 监督；邻近对照：rusu2015policy 2015 `[T0/S1/K1/L1/A1]`、gu2024minillm 2024 `[T0/S2/K1/L2/A4]`。

**适用条件**：存在容量足够强、可长期驻留的 teacher；迁移目标是压缩或对齐，不需要 teacher 跟随学生分布演化；部署侧可接受 teacher  serving 成本（LLM 侧）。

**失效模式**：teacher 覆盖不到的学生新状态缺乏监督（off-policy 失配）；容量差距过大时软标签信息量不足；冻结目标在学生策略已超过 teacher 的区段不再提供有效梯度。论文声称 on-policy 变体可缓解分布失配 [@agarwal2024gkd]；该结论限于其所测翻译/推理任务，跨长序列与多轮场景的证据待补。

#### 6.1.2 T1 实时同步 teacher–student

**机制**：teacher 仍在训练，与 student 处于同一优化阶段，$\phi_t$ 随训练进程演化；监督目标非平稳，student 需在移动目标上拟合。

**代表方法**：① sun2019rtpd 2019 `[T1/S1/K1/未核实/A1]`，teacher 训练与蒸馏同步推进，最新策略实时转移；② czarnecki2019distilling 2019 `[T1 变体/S1·S2/K1+K2/L6/A1·A2]` 的学生自采样变体，作为理论基准对照。rusu2015policy 2015 带 T1 副注（训练中在线跟踪 Q-learning 策略），但主码为 T0。

**研究空白（DRL 侧）**：除上述条目外，**未检索到第二篇以 T1 为主码的独立 DRL 策略蒸馏方法**；已按 M0 §1.3 检索式在 Atari/连续控制方向回查，Workshop 级零散工作损失方向与数字均未核实。LLM 侧未见 T1 设定在册方法。

**适用条件**：没有可预先训练完成的强 teacher（如从零共训的两阶段团队）；训练预算允许双路策略同步演进；能承受非平稳监督带来的方差。

**失效模式**：非平稳 teacher 的目标震荡会直接传导给 student；朴素的学生自采样蒸馏叠加奖励可导致梯度非向量场、训练震荡，需修正奖励项或熵正则稳定 [@czarnecki2019distilling]。实时 teacher 监督不稳定是该格在册工作反复报告的问题；其严重程度在不同基准上不可比（M5 评测协议待建）。

#### 6.1.3 T2 对称 peer 互教

**机制**：$K$ 个 peer 策略互为 teacher，角色对等、同时更新；peer 间对称损失按 DML 形式扩展为

$$
L=\sum_{k=1}^{K}\!\left[L_{\mathrm{SL}}^{(k)}+\frac{1}{K-1}\sum_{j\neq k}D_{\mathrm{KL}}(p_k\Vert p_j)\right], \tag{6.2}
$$

其中 $L_{\mathrm{SL}}^{(k)}$ 为第 $k$ 个 peer 的任务损失，$p_k$ 为其输出分布。

**代表方法**：① zhang2018deep 2018 `[T2/S3/K1/L1/A4]`，双 peer 对称 KL 互教；② anil2018large 2018 `[T2/S5/K1/L1/A6]`，并行副本互教并交换陈旧 checkpoint；邻近对照：guo2020kdcl 2020 `[T2/S1/K1/L1/A4]`、wu2021pcl 2021 `[T2/S1/K1+K3/L1+L4/A4]`。

**DRL 侧代表不足**：DRL/策略域 T2 主码在册仅 yu2024opdda 2024 `[T2/S2/K1+K3/L1+L4/A1]` 一篇（三条 peer policy 同环境共训，Decision-Attention 差异化组员权重）。**研究空白：DRL 侧第二篇对等 peer 共训方法未检索到**；视觉侧 DML/OKD 谱系不能直接作为策略域证据。

**适用条件**：可并行维护 $K$ 份同构模型；peer 间容量接近，避免弱 peer 拖累群体；任务数据或环境轨迹可被各 peer 共享。

**失效模式**：peer 同质化——互教压力使群体收敛到同一解，多样性丧失；弱 peer 成为负向教师；通信与多份训练的算力成本随 $K$ 线性增长。OPD-DA 以 Decision-Attention 差异化组员权重缓解同质化 [@yu2024opdda]；该缓解在 Atari 离散域报告，连续控制与 LLM 策略域未验证。

#### 6.1.4 T3 EMA / lagged teacher

**机制**：teacher 权重为 student 或 peer 权重的指数滑动平均，$\bar\phi_t=\alpha\bar\phi_{t-1}+(1-\alpha)\phi_t$；teacher 不独立接受任务梯度，参数滞后于在线模型，目标相对平滑。

**代表方法**：① wu2021pcl 2021 `[T2 主码/T3 副码/S1/K1+K3/L1+L4/A4]`，peer 协作中叠加入时序均值 mean teacher；② yu2026dopd 2026 `[T3/S2/K1/L7/A4/A5]`，特权 dual teacher 与自 teacher 双路，advantage gap 路由 token 监督。

**研究空白**：T3 主码方法在注册表内仅 yu2026dopd 一条；视觉侧 mean teacher 类工作多作为 T2 副码出现，未见以滞后 teacher 为唯一拓扑的策略蒸馏对照。

**适用条件**：需要平滑、低方差的监督目标，但不希望维护独立训练的第二条策略线；滞后引入的偏差可被学生容量吸收。

**失效模式**：EMA 滞后使 teacher 系统性落后于 student 能力，在学生已超越滞后版本的区段提供保守目标；平滑系数 $\alpha$ 与课程节奏耦合，调参依赖经验；特权 teacher 与自 teacher 之间存在“privilege illusion”鸿沟 [@yu2026dopd]，特权信息不可压缩到 student 时增益衰减。

#### 6.1.5 T4 on-the-fly ensemble 虚拟 teacher

**机制**：teacher 不由独立训练的模型担任，而由多分支共享 backbone 或多成员输出即时聚合构造；聚合分布取成员 logits 平均或加权平均：

$$
q_{\mathrm{ens}}(v\mid c_t)=\sum_{k=1}^{K}w_k\,q_k(v\mid c_t),\qquad \sum_k w_k=1. \tag{6.3}
$$

**代表方法**：① lan2018one 2018 `[T4/S1/K1/L1/A4]`，单网络多分支实时 native ensemble；② sun2020ensemble 2020 `[T4/S1/K1/未核实/A1]`，多 teacher 集成监督紧凑 DQN student；邻近对照：sun2022epd 2022 `[T4/S1/K1+K2/L4/A1/A2]`、guo2020kdcl 2020 `[T4 副码/S1/K1/L1/A4]`。

**适用条件**：希望以零额外独立 teacher 训练成本获得集成级监督；成员分支/策略可在同一次前向或同一次交互中并行产生。

**失效模式**：虚拟 teacher 容量受限于成员共享的 backbone；集成成员相关性高时聚合增益有限；DRL 侧集成 teacher 仍落在 teacher 轨迹上（S1），与学生自采样结合的格子空白（见 4.2 读数 3）。sun & Fazli 报告接近 full distillation 水平 [@sun2020ensemble]；损失方向与具体数字 Workshop PDF 摘要级，未进入可比排名。

#### 6.1.6 T5 多 teacher 专家混合

**机制**：存在两个及以上专长可区分的 teacher，按情境权重或路由混合；混合分布为

$$
q_{\mathrm{mix}}(v\mid c_t)=\sum_{m=1}^{M}w_m(c_t)\,q_m(v\mid c_t), \tag{6.4}
$$

与 T4 的分界不在数量，而在 teacher 是否作为可区分专长角色被显式混合（M1 §2.4）。

**代表方法**：① wang2026smopd 2026 `[T5/S2/K1/L8/A5/A4]`，Stage1 训练多 reward 专用 teacher，Stage2 以 OPD 方式合并入单一 student；② hou2026uniopd 2026 `[T0 主码/T5 副码/S2/K1/L8/A4/A5]`，单/多 teacher 统一框架，教师视角 outcome-guided margin 校准。

**研究空白**：DRL 与视觉侧 T5 专家混合与 T4 集成的边界对照无在册方法；多 teacher 在 teacher 轨迹（S1）上监督的格子空白（4.2 读数 4）。

**适用条件**：任务可分解为可区分专长（互补奖励、子任务、模态）；具备为各专长分别训练 teacher 的成本；路由权重可由情境或 outcome 信号估计。

**失效模式**：两阶段流水线长，专用 teacher 成本高；冲突奖励下专家权重归一化困难；专家间能力重叠时混合退化为普通集成。SMOPD 报告跨三规模优于 GDPO 对照 [@wang2026smopd]；分数未核实，结论限于其互补/冲突奖励设定。

#### 6.1.7 T6 turn 级门控介入 与 T7 自蒸馏边界

**T6 机制**：teacher 不全程在场，按 turn 或课程条件介入、随训练推进退出；介入概率与退出节奏构成课程调度。**代表方法**：① li2026guidedopd 2026 `[T6/S3/K1/L8/A5]`，多轮 agent 中 teacher 按 turn 介入并按课程衰减，缓解跨轮误差累积；ALFWorld / ScienceWorld / WebShop 三环境报告相对 vanilla OPD 的平均增益（摘要数字，分任务分数待核）。

**研究空白**：T6 主码在册仅此一篇；**第二篇 turn/课程门控介入式蒸馏方法未检索到**；纯 teacher 轨迹或纯学生采样条件下的门控方法未见（4.2 读数 5）。失效模式：介入概率课程需逐环境调参；退出后稳定性依赖衰减节奏；三环境之外的泛化未证。

**T7 机制与边界**：teacher 即 student 的副本或历史版本，不构成独立外部角色；同步性与采样来源都落在连续谱上，故单列退化拓扑，不硬塞入 T0/T1。**代表方法**：① chen2024spin 2024 `[T7/S2/K5/L4/A4]`，SFT 起步后模型与自身历史实例对弈，序列级偏好优化。**研究空白**：T7 主码在册仅此一篇；自蒸馏与 teacher 轨迹结合的情形空白。失效模式：无外部分布监督，上限受初始示范质量约束；自博弈收敛依赖示范与对齐目标分布；序列级信号方差高于 token 级。

### 6.2 按轨迹/状态来源

#### 6.2.1 S0 离线数据集

**机制**：监督来自固定训练集合，样本分布与当前策略无关；teacher 输出或标签附着在静态数据上。

**代表方法**：**研究空白**。注册表内无以 S0 为主来源的 OPD 方法；离线压缩类工作（bucilua2006model、ba2014do、kim2016seqkd）样本均记 S1（teacher 行为或 teacher-forced 序列）。邻近对照：纯 SFT、行为克隆属相邻概念（M1 §2.5），不在 OPD 家族内。

**适用条件（谱系层面）**：数据集合规模大、覆盖广，不要求在线采样回路；压缩目标是拟合固定条件分布。

**失效模式**：学生策略偏离数据集分布后无新状态监督，exposure bias 随 rollout 长度累积；数据集覆盖偏差直接成为策略偏差。

#### 6.2.2 S1 teacher 生成的轨迹/状态

**机制**：监督附着在 teacher 策略生成的状态或轨迹上；student 只在 teacher 访问过的区域被模仿，采样分布等于（或逼近）$\pi_\phi$。

**代表方法**：① rusu2015policy 2015 `[T0/S1/K1/L1/A1]`，teacher DQN 行为轨迹上的策略蒸馏；② lan2018one 2018 `[T4/S1/K1/L1/A4]`，分支集成 teacher 输出作软目标；邻近对照：sun2019rtpd 2019 `[T1/S1/K1/未核实/A1]`、hsieh2023distillstep 2023 `[T0/S1/K6+K1/L4/A4]`。

**适用条件**：teacher 行为分布是期望学生逼近的目标分布；teacher 可高频查询生成状态；任务空间覆盖主要由 teacher 保证。

**失效模式**：teacher 未覆盖区域学生无法被纠正；off-policy 失配随训练扩大；实时 teacher 情形下监督还带有非平稳方差。偏差性质：状态分布误差来自 teacher 覆盖不足，而非学生自身探索失败；补齐方向是混合学生采样（S3）或迭代回采（S4）。

#### 6.2.3 S2 student 自身 on-policy rollout

**机制**：监督附着在 student 当前策略 $\pi_\theta$ 生成的状态/上下文上；teacher 只在学生自采状态上给概率或动作监督，目标是把监督分布对齐到学生实际会走到的状态。

**代表方法**：① agarwal2024gkd 2024 `[T0/S2/K1/L1/A4]`，学生自生成序列上逐 token 监督；② yu2024opdda 2024 `[T2/S2/K1+K3/L1+L4/A1]`，peer 自采轨迹上的决策损失与特征对齐；邻近对照：gu2024minillm 2024 `[T0/S2/K1/L2/A4]`、verl2025opd 2025 `[T0/S2/K1/L8/A4]`。

**适用条件**：学生可低成本自采样 rollout；teacher 可在任意自采状态上查询；主要风险是 exposure bias 与分布失配。

**失效模式**：自采样早期状态质量差，错误累积进监督分布；rollout 成本高；纯 on-policy 下学生未探索区域仍无信号。偏差性质：状态分布误差来自学生自身分布的自确认偏向，监督信号是“在自己走过的状态上被纠正”，而非在目标分布上模仿。

#### 6.2.4 S3 teacher–student 混合插值采样

**机制**：监督状态来自学生自采样与另一分布（数据集或 teacher 行为）的插值混合，$\pi_{\mathrm{mix}}=\lambda p_\theta+(1-\lambda)p_{\mathrm{data}}$，$\lambda=1$ 为纯 S2，$\lambda=0$ 为纯离线；按 M1 口径，混合样本不称作纯 on-policy。

**代表方法**：① zhang2018deep 2018 `[T2/S3/K1/L1/A4]`，peer 共享样本与互教输出混合；② agarwal2024gkd 2024 `[S3 副码/S2 主码/K1/L1/A4]`，$\pi_{\mathrm{mix}}$ 在自生成序列与数据分布间插值；邻近对照：ko2024distillm 2024 `[T0/S2/S3/K1/L3/A4]`、li2026guidedopd 2026 `[T6/S3/K1/L8/A5]`。

**适用条件**：纯自采样覆盖不足，纯 teacher 分布又失配；混合系数 $\lambda$ 可随训练课程调度。

**失效模式**：$\lambda$ 选择引入额外超参；混合后两类状态上的偏差性质不同，损失权重需分别考虑；插值边界上“on-policy 程度”难以严格判定。

#### 6.2.5 S4 DAgger 式迭代聚合

**机制**：迭代地在 student 当前状态上回采专家标注，聚合进数据集再训练；数据集随策略演化逐步覆盖学生实际访问的状态。聚合数据集记为

$$
D_{\mathrm{agg}}=D\cup\{(s,\pi^\star(s)):\ s\sim\pi_\theta\}, \tag{6.5}
$$

其中 $\pi^\star$ 为可查询专家/teacher。

**代表方法**：① ross2011dagger 2011 `[—/S4/K5/L4/A2/A5]`，DAgger 归约本身，模仿学习谱系源头；**OPD 家族内 S4 主码方法为研究空白**：未检索到把 DAgger 式迭代聚合与分布级软标签蒸馏结合的在册工作。

**与 S3 的数学相似性与关键差异**：DAgger 聚合与 GKD 的 $\pi_{\mathrm{mix}}$ 都在“学生状态”与“目标分布”之间混合；差别在 teacher 是否可查询：DAgger 要求专家在学生走到的新状态上实时给出标注（$\pi^\star(s)$ 可查询），聚合的是硬标签/示范序列（K5）；$\pi_{\mathrm{mix}}$ 混合的是状态来源分布，teacher 在混合状态上给软分布监督（K1）。前者需可查询专家，后者只需 teacher 可在给定状态上推断。

**适用条件**：专家可按学生轨迹回采标注；误差累积随轨迹长度显著；示范序列级信号足以驱动策略改善。

**失效模式**：专家查询成本随迭代轮次增长；聚合数据集偏置早期标注；无分布级软监督时类间相似度信息丢失。

#### 6.2.6 S5 stale checkpoint / 延迟 buffer

**机制**：对端预测来自陈旧权重或异步延迟缓冲；teacher/peer 目标滞后于在线模型，通信以陈旧预测为代价换取带宽与并行度。

**代表方法**：① anil2018large 2018 `[T2/S5/K1/L1/A6]`，codistillation 副本间交换陈旧 checkpoint 预测；② verl2025opd 2025 `[S5 工程线索/S2 主码/K1/L8/A4]`，异步 on-policy KD Trainer 配方（证据 C 级，仅支撑接口存在性）。

**适用条件**：分布式/异步训练下通信带宽受限；目标滞后方差可被优化器吸收；陈旧程度有界、不跨越训练阶段。

**失效模式**：陈旧过久的 checkpoint 提供错误或过时目标；异步延迟与训练节奏耦合难以诊断；buffer 中轨迹的策略版本不可追溯，信用分配复杂化。

**本章小结（6.1–6.2）**：拓扑轴与来源轴交叉读数与 4.2 矩阵一致——DRL 证据集中在 T1/T2 × S1，LLM 证据集中在 T0 × S2；最稀疏的 T6 行与 S4 列各仅有一篇或谱系源头条目。各小节代表方法多为 B 级摘要证据，机制结论的跨基准稳健性留待第 7 章评测与第 9 章开放问题讨论。

## 新增引用键申请（M4a）

本模块未使用注册表外的引用键；6.1.2、6.1.3、6.1.7、6.2.5 标注的研究空白待后续补检，补检取得可核实题录后按 M0 §8 流程申请新键。
