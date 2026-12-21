# 在线策略蒸馏（OPD）细粒度分类法（草案 v1.0）

## 构建原则

本分类法不是复制任一仓库的目录，而是把三个仓库与核心综述的维度按因果链正交化：**教师信息来源 → 监督信号形式 → 状态/rollout 出处 → 更新所在阶段 → 主要目标/领域**。取 32 个命名叶类别（T01–T32），每类有明确定义、正例、反例和代表论文。一篇论文有且仅有一个主类；可再标 0–2 个次类。所有叶类别互斥到足以支持「每类算法简介 + 评述」的写作要求。

判定总原则（继承 repo A）：候选工作必须满足 C1 学生从自身（或近自身）策略采样状态，且 C2 教师在这些状态上提供监督；只满足其一者进入相邻类别（T19、T22、T31）并显式说明。

## A. 元研究类（Meta）

### T01 综述、立场与诊断性总览
**定义**：不以提出新训练算法为主要贡献，而是综述、重新定义边界、提出研究议程或给出立场论证的工作。
**正例**：Tencent OPD Survey `[arXiv:2604.00626]`；OPSD Brief Overview `[arXiv:2605.18141]`；Formula-Driven Survey `[arXiv:2606.22793]`；One Symptom, Three Levers `[arXiv:2608.25936]`；When Does Online IL Help `[arXiv:2606.30445]`。
**反例**：提出新 token 选择规则的 TIP（T04）。

### T02 奠基与前驱
**定义**：确立 OPD 形式化、目标函数或同策略模仿学习先例的早期工作，是后续方法的共享起点。
**正例**：MiniLLM `[arXiv:2306.08543]`；GKD `[arXiv:2306.13649]`；DistiLLM `[arXiv:2402.03898]`；Kickstarting Deep RL `[arXiv:1803.03835]`；Autoregressive KD through IL `[arXiv:2009.07253]`；Learning by Distilling Context `[arXiv:2209.15189]`；ULD `[arXiv:2402.12030]`。

## B. 外部教师类（External Teacher）

### T03 白盒 token 级散度直接匹配
**定义**：教师 logits 可得，在学生生成前缀上最小化正向 KL、反向 KL、广义 JSD 或 f-散度。
**正例**：GKD `[arXiv:2306.13649]`；MiniLLM `[arXiv:2306.08543]`；f-Divergence KD `[arXiv:2307.15190]`。
**反例**：只用教师文本/discriminator 的 GAD（T09）。

### T04 自适应散度、token 选择与门控
**定义**：在 T03 基础上按熵、分歧、可靠性或位置动态切换损失分支或筛选监督位置。
**正例**：EOPD `[arXiv:2603.07079]`；AOPD `[arXiv:2605.06387]`；TIP `[arXiv:2604.14084]`；TrOPD `[arXiv:2606.01249]`；DOPD `[arXiv:2606.30626]`；PW-OPSD `[arXiv:2605.21606]`。

### T05 稀疏、无偏与低方差梯度估计
**定义**：解决全词表 KL 或部分 top-k 估计的偏差/方差/成本问题，给出可证明或经验更稳的估计器。
**正例**：TT-OPD `[arXiv:2609.34447]`；ResOPD `[arXiv:2610.04882]`；SparseOPD `[arXiv:2609.34386]`；Look Before You Select `[arXiv:2609.34386]`；LastOPD `[arXiv:2609.28845]`。

### T06 多教师与能力整合
**定义**：多个教师按路由、权重、任务向量或更新投影组合，目标是在学生中保留/合并多种能力。
**正例**：MOPD `[arXiv:2606.30406]`；CaMOPD `[arXiv:2605.27115]`；TrustMOPD `[arXiv:2609.23697]`；Delta-OPD `[arXiv:2610.10460]`；UP-MOPD `[arXiv:2610.08398]`。

### T07 跨分词器与跨模型族接口
**定义**：教师与学生词表/模型族不同，通过对齐、共享单元、字节表示或似然桥接构造可比较监督。
**正例**：ULD `[arXiv:2402.12030]`；DSKD `[arXiv:2504.11426]`；SimCT `[arXiv:2605.07711]`；Byte-Prefix Marginalization `[arXiv:2607.22334]`；CompassOPD `[arXiv:2609.10154]`；Breaking the Tokenizer Barrier `[arXiv:2606.09456]`。

### T08 表示/特征级蒸馏
**定义**：监督目标不是输出分布，而是隐藏状态、低秩桥接后的表示或层间信号。
**正例**：OPRD `[arXiv:2606.06021]`；DSKD `[arXiv:2504.11426]`；LastOPD `[arXiv:2609.28845]`；OISD（内部自教师） `[arXiv:2605.29089]`。

### T09 黑盒判别器与偏好式 OPD
**定义**：无教师 logits，用教师响应训练判别器/奖励模型，再以学生 rollout 上的标量或成对偏好优化。
**正例**：GAD `[arXiv:2511.10643]`；PRISM `[arXiv:2604.28123]`；Revisiting Adversarial Black-Box Distillation `[arXiv:2609.39757]`；SPoT `[arXiv:2603.01683]`。

### T10 黑盒文本反馈与结果式监督
**定义**：教师只能提供文本评分、点评或可验证结果，将其转为学生 rollout 上的稠密或半稠密信号。
**正例**：SODA；ROPD `[arXiv:2605.07396]`；OmniOPD `[arXiv:2606.01476]`；LLM-as-a-Coach `[arXiv:2607.18110]`；Rubrics as Privileged Information `[arXiv:2608.02948]`。

## C. 自蒸馏类（Self-Distillation）

### T11 参考解/特权上下文自教师
**定义**：同一模型在额外答案、轨迹或背景条件下充当教师，监督「无特权」学生策略在同一批 rollout 上的预测。
**正例**：OPSD `[arXiv:2601.18734]`；CaOPD `[arXiv:2604.16830]`；OPCD `[arXiv:2602.12275]`；OEL `[arXiv:2603.16856]`；PAINT `[arXiv:2604.26573]`。

### T12 错误、测试与评判反馈条件自蒸馏
**定义**：教师视图由学生自身错误、执行反馈、评论器或验证器构造，强调从失败中学习。
**正例**：SDPO `[arXiv:2601.20802]`；RLSD `[arXiv:2604.03128]`；CREDIT `[arXiv:2605.11613]`；CriPO `[arXiv:2607.18082]`；ReTeach `[arXiv:2610.11529]`。

### T13 非特权/答案无关自蒸馏
**定义**：不依赖标准答案或更强外部模型，通过自身一致性、熵、修正或对比构造监督。
**正例**：SD-ZERO `[arXiv:2604.12002]`；CAST `[arXiv:2606.00172]`；RISE `[arXiv:2609.05295]`；On-Policy Self-Distillation without Any Supervision `[arXiv:2608.06296]`。

### T14 推理压缩与持续学习
**定义**：目标是压缩 CoT、把上下文/经验内化进权重，或在分布漂移下保持旧能力。
**正例**：CRISP `[arXiv:2603.05433]`；SDFT `[arXiv:2601.19897]`；BIRD `[arXiv:2607.15736]`；SKALD `[arXiv:2608.09826]`；SPEE `[arXiv:2608.02139]`。

### T15 跨深度/潜空间自教师
**定义**：教师视图来自同一模型更深层、末端状态或潜变量，而非外部文本条件。
**正例**：OISD `[arXiv:2605.29089]`；LastOPD `[arXiv:2609.28845]`；LOPD `[arXiv:2608.13040]`；LoopOPD `[arXiv:2610.10623]`。

## D. 强化学习混合类（RL Hybrid）

### T16 散度即奖励 / KL 约束策略优化
**定义**：把教师—参考或教师—学生 log-ratio 作为优势/奖励，在 KL 约束内做策略更新。
**正例**：G-OPD / ExOPD `[arXiv:2602.12125]`；OPD+ `[arXiv:2606.01039]`；G-OPD 的 reward extrapolation；Reinforced Self-Distillation 类工作。

### T17 RL 与 OPD 交错、路由与阶段过渡
**定义**：在训练流水线中交替、按样本路由或在 KD→RL 之间调度，关注何时用哪种信号。
**正例**：BOND `[arXiv:2407.14622]`；LUFFY `[arXiv:2504.14945]`；KETCHUP `[arXiv:2504.19024]`；KDRL `[arXiv:2506.02208]`；PIVOT `[arXiv:2610.11167]`；DRIFT `[arXiv:2606.30345]`；Qwen3 `[arXiv:2505.09388]`（阶段式）。

### T18 验证器耦合与可验证奖励增强
**定义**：用可验证结果/验证器对教师信号做门控、缩放或与 RL 奖励混合。
**正例**：OPDVR `[arXiv:2608.24696]`；Uni-OPD `[arXiv:2605.03677]`；GC-OPD `[arXiv:2608.19181]`；Verify Before You Distill `[arXiv:2609.02998]`。

### T19 自博弈与迭代自举
**定义**：教师是历史 checkpoint 或对抗/自博弈 counterpart，学生通过多轮自我改进；与严格 OPD 相邻。
**正例**：SPIN `[arXiv:2401.01335]`；rStar-Math `[arXiv:2501.04519]`；Self-Rewarding LMs `[arXiv:2401.10020]`；π-Play `[arXiv:2604.14054]`。

## E. 数据、动力学与效率类（Data / Dynamics / Efficiency）

### T20 rollout 前缀、截断与缓存复用
**定义**：改变 rollout 的新鲜度、长度或复用方式（前缀监督、固定缓存、早停、教师重采样）。
**正例**：Prefix OPD `[arXiv:2602.15260]`；Lightning-OPD `[arXiv:2604.13010]`；Semi-OPD `[arXiv:2610.11291]`；ESR `[arXiv:2605.27028]`；BRTS `[arXiv:2605.09725]`。

### T21 计算效率、系统与隐私
**定义**：降低教师调用、显存、通信或训练成本，或加入差分隐私/低比特等约束。
**正例**：NPD `[arXiv:2605.05940]`；Prune-OPD `[arXiv:2605.07804]`；EffOPD `[arXiv:2605.11739]`；DP-OPD `[arXiv:2604.04461]`；AsyncOPD `[arXiv:2606.24143]`；Flash-OPD `[arXiv:2610.06105]`。

### T22 失败模式、几何与理论诊断
**定义**：分析 OPD 何时失效、更新集中在何处、信号如何消失，以及 token 级代理与真实目标之间的差距。
**正例**：Revisiting OPD `[arXiv:2603.25562]`；The Many Faces of OPD `[arXiv:2605.11182]`；On the Geometry of OPD `[arXiv:2606.07082]`；Dense Supervision, Sparse Updates `[arXiv:2606.13657]`；Vanishing Learning Signals `[arXiv:2610.11247]`；When EOS Tokens Disagree `[arXiv:2609.20511]`。

### T23 安全、对齐与隐私风险
**定义**：面向安全对齐、越狱/后门风险或成员推断的 OPD 变体与分析。
**正例**：SafeSteer `[arXiv:2606.02530]`；Constitutional OPSD `[arXiv:2606.03089]`；COPSD `[arXiv:2605.09548]`；Does OPD for Safety Pose Backdoor Risks `[arXiv:2610.07654]`；Leaky Students `[arXiv:2609.33136]`。

## F. 应用与领域类（Application / Domain）

### T24 数学与推理型 OPD
**定义**：以数学、代码或逻辑推理为主要任务，关注长链推理迁移与推理模式兼容性。
**正例**：G-OPD `[arXiv:2602.12125]`；OPD-AVMP `[arXiv:2604.07944]`；Rethinking OPD `[arXiv:2604.13016]`；Demystifying OPD `[arXiv:2607.13399]`。

### T25 多模态视觉/视频 OPD
**定义**：图像、视频或视觉语言模型上的 OPD，关注视觉证据、裁剪、时序与模态不平衡。
**正例**：Vision-OPD `[arXiv:2605.18740]`；Video-OPD `[arXiv:2602.02994]`；OPD-V `[arXiv:2608.05131]`；V-Zero `[arXiv:2606.25319]`；OPD-Aha `[arXiv:2609.16459]`。

### T26 语音、音频与跨模态语音 OPD
**定义**：ASR、TTS、音频推理及音视频联合 OPD。
**正例**：CORD `[arXiv:2601.16547]`；X-OPD `[arXiv:2603.24596]`；Step-Audio-R1 `[arXiv:2511.15848]`；ASR-OPD `[arXiv:2605.28139]`；OPSD-TTS `[arXiv:2610.17838]`。

### T27 扩散、流与生成媒体 OPD
**定义**：扩散语言模型、图像/视频生成与流匹配中的同策略蒸馏。
**正例**：DiMO `[arXiv:2503.15457]`；Flow-OPD `[arXiv:2605.08063]`；DiffusionOPD `[arXiv:2605.15055]`；dOPSD `[arXiv:2607.04428]`；TOPD `[arXiv:2607.16872]`。

### T28 智能体、工具与多轮 OPD
**定义**：工具调用、GUI、搜索、多轮交互中的信用分配、观察掩码与记忆状态重建。
**正例**：SOD `[arXiv:2605.07725]`；MemOPD `[arXiv:2608.07068]`；AgentOPSD `[arXiv:2608.05987]`；GUI-SD `[arXiv:2605.00642]`；SEED `[arXiv:2607.14777]`；MAS-OPD `[arXiv:2609.34234]`。

### T29 具身、VLA 与机器人 OPD
**定义**：视觉-语言-动作模型、机器人控制与具身任务中的同策略蒸馏。
**正例**：VLA-OPD `[arXiv:2603.26666]`；LLM4Teach `[arXiv:2311.13373]`；RPD `[arXiv:2503.05833]`；ROAD-VLA `[arXiv:2606.25800]`。

### T30 投机解码草稿模型蒸馏
**定义**：草稿模型作为学生、目标模型作为验证教师，目标是推理加速而非学生能力迁移。
**正例**：DistillSpec `[arXiv:2310.08461]`；Online Speculative Decoding `[arXiv:2310.07177]`；EAGLE `[arXiv:2503.01840]`；Draft-OPD `[arXiv:2605.29343]`；SpecOPD `[arXiv:2611.02846]`。

### T31 工业与生产模型报告
**定义**：实验室发布的技术报告，OPD 是端到端配方中的一个阶段；整体成绩不能单独归因于 OPD。
**正例**：Qwen3 `[arXiv:2505.09388]`；GLM-4.5 `[arXiv:2508.06471]`；DeepSeek-V4；MiMo-V2-Flash `[arXiv:2601.02780]`；Nemotron-Cascade 2 `[arXiv:2603.19220]`。

### T32 框架、工具与实现
**定义**：训练框架、可复现实现或基准工具，本身不是方法论文。
**正例**：TRL；veRL；ms-swift；KDFlow `[arXiv:2603.01875]`；EasyOPD `[arXiv:2607.11012]`；SpecForge。

## 覆盖规则

- 主类按上表定义裁决；当一篇论文同时明显属于两类时，优先按「机制」而非「领域」选主类（例如多模态 GKD 变体主类为 T03，次类为 T25）。
- 综述/立场/诊断论文优先 T01/T22；奠基论文优先 T02，除非其贡献是特定机制。
- 工业报告优先 T31；框架工具优先 T32。
- 每个叶类别必须至少包含 1 篇主类论文；未覆盖条目归入最接近类别并在覆盖报告中标记。
