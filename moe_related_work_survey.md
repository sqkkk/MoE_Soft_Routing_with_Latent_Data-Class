# 基于潜在数据类的持久化 MoE 路由：相关工作调研

日期：2026-05-21  
对象：`moe_research_plan.pdf` 中的 Latent Class Prior for Persistent MoE Routing

## 0. 结论先行

这个方向有空间，但不能把贡献写成“cluster routing for MoE”。这个表述已经被多条线覆盖，尤其是 MoCE、MoCLE、MoE-LPR、Task-level MoE、DEMix、EMO、Latent Prototype Routing。

更稳的 novelty 是：

> 文档/片段级 latent class posterior `p(c|x)` 不直接决定 expert group，而是作为可退让的 soft prior bias 注入 token-level router logits；同时在 latent class prior 层做 temporal persistence，而不是直接锁定 expert mask 或 hard expert pool。

换句话说，核心区别是：

- 不是 hard class -> hard expert pool。
- 不是 task/language/dataset label 条件路由。
- 不是单纯 prototype router 或 load-balance router。
- 不是直接保持 expert set 的 option-controller。
- 是 `latent data class prior + token router freedom + class-prior persistence` 的组合。

## 1. 你的方案拆解

从 PDF 和图看，方案可以拆成四个可发表部件：

1. `p(c|x)`：从文档/片段表示得到潜在数据类分布。
2. `s_{t,e}=r_{t,e}+beta sum_c p(c|x)b_{c,e}`：类条件 soft expert bias 注入 token-level router。
3. persistence controller：平滑或 hysteresis 地保持 `p_t(c)`，而不是保持具体 expert mask。
4. specialization-aware objective：负载均衡是安全约束，`L_mod` 才是类-专家结构目标。

最关键的论文定位句：

> Unlike cluster-to-expert-group routing, our method keeps the token-level expert candidates globally accessible and injects a persistent latent-class prior only as an additive routing bias.

## 2. 最危险近邻

| 危险度 | 工作 | 机制 | 与你方案的重合点 | 关键区别 |
|---:|---|---|---|---|
| 1 | [Mixture-of-Clustered-Experts, 2025](https://arxiv.org/abs/2509.10513) / [ACL PDF](https://aclanthology.org/2025.emnlp-main.718.pdf) | sequence embedding 经 k-means 得到 cluster，再映射到 expert group，组内 token-level top-k | 片段级 cluster + token-level routing，最像 | 它是 hard cluster -> group；你的方案是 soft prior bias，全局 expert 仍可选，并有 temporal persistence |
| 2 | [EMO, 2026](https://arxiv.org/abs/2605.06663) | 文档内 token 被限制到共享 expert pool，诱导语义模块化 | document-level expert pool，语义专家模块化 | EMO 是 hard shared pool constraint；你的方案不把文档锁进一个 pool |
| 3 | [Temporally Extended MoE, 2026](https://arxiv.org/abs/2604.20156) | option-critic controller 学何时保持/切换 expert set，带 deliberation cost | keep/switch + switch cost，非常接近 persistence | 它直接保持 expert set；你的方案保持 latent class prior |
| 4 | [Task-level MoE, 2021](https://arxiv.org/abs/2110.03742) | task/language-pair 级 hard routing，提高 serving throughput | 粗粒度 routing prior | 类别是显式任务，通常更硬；你的 `c` 是 latent/soft |
| 5 | [MoE-LPR, 2024/2025](https://arxiv.org/abs/2408.11396) | language prior routing，用语言先验指导 MoE | prior-guided routing | 显式语言 prior；你的先验是文档 latent class，可跨 mixed-domain |
| 6 | [Latent Prototype Routing, 2025](https://arxiv.org/abs/2506.21328) | 以 prototype/cluster assignment 改写 routing，主打负载均衡 | clustering/prototype view of routing | 它把 router 本体变成 prototype assignment；你的 prior 是额外上下文 bias |
| 7 | [Routing by Analogy / kNN-MoE, 2026](https://arxiv.org/abs/2601.02144) | 从相似历史 case 检索 expert assignment，与 frozen router 混合 | retrieval-augmented soft router bias | token-wise kNN assignment；不是 document-level latent prior/persistence |
| 8 | [ModuleFormer, 2023](https://arxiv.org/abs/2306.04640) | 用 mutual information 诱导 module specialization | `L_mod` 的目标函数近邻 | 它不使用文档 latent class prior；可借鉴 MI loss |
| 9 | [DEMix, 2022](https://arxiv.org/abs/2108.05036) | 已知 domain provenance 条件激活 domain expert | domain expert routing | 需要显式域标签；你的贡献要避免变成 domain-label routing |
| 10 | [MoCLE, 2023](https://arxiv.org/abs/2312.12379) | instruction clusters 条件激活 LoRA experts，加 universal expert | cluster-conditional expert/adapters | LVLM/LoRA 场景，但命名和机制都危险 |

## 3. 必引基础线

### Sparse / Top-k MoE

- [Sparsely-Gated MoE, 2017](https://arxiv.org/abs/1701.06538)：现代稀疏门控 MoE 源头，noisy top-k 与 load/importance loss。
- [GShard, 2020](https://arxiv.org/abs/2006.16668)：Transformer MoE、大规模 top-2 routing、capacity/drop 风险。
- [Switch Transformer, 2021/2022](https://www.jmlr.org/beta/papers/v23/21-0998.html)：top-1 routing、aux load balancing、router 稳定化。
- [GLaM, 2022](https://proceedings.mlr.press/v162/du22c.html)：LLM MoE 的代表性大规模 top-2 sparse model。
- [ST-MoE, 2022](https://arxiv.org/abs/2202.08906)：router z-loss 与 sparse expert 稳定训练。
- [StableMoE, 2022](https://aclanthology.org/2022.acl-long.489/)：routing fluctuation，可作为 temporal stability 背景。

### Balanced / Global Routing

- [BASE Layers, 2021](https://proceedings.mlr.press/v139/lewis21a.html)：balanced assignment routing。
- [Hash Layers, 2021](https://arxiv.org/abs/2106.04426)：cheap deterministic routing/fallback。
- [Expert Choice Routing, 2022](https://arxiv.org/abs/2202.09368)：expert 选 token，负载由机制保证。
- [Auxiliary-Loss-Free Load Balancing, 2024](https://arxiv.org/abs/2408.15664)：动态 expert bias 做负载平衡。要和你的 class bias 明确区分。

## 4. Cluster / Prototype / Prior Routing

这组是 reviewer 最可能抓的 related work：

- [MoCE, 2025](https://arxiv.org/abs/2509.10513)：sequence-level cluster -> expert group -> token top-k。最危险。
- [Latent Prototype Routing, 2025](https://arxiv.org/abs/2506.21328)：routing-as-clustering/prototype，强调 near-perfect load balance。
- [Tight Clusters Make Specialized Experts, 2025](https://openreview.net/forum?id=5IlxDGpSOl)：Adaptive Clustering router。
- [Routers Learn the Geometry of Their Experts, 2026](https://arxiv.org/abs/2605.12476)：online K-means router。
- [Routing Manifold Alignment, 2025](https://arxiv.org/abs/2511.07419)：task embedding manifold 约束 routing。
- [MoE-LPR, 2024/2025](https://arxiv.org/abs/2408.11396)：language priors routing。
- [DAMEX, 2023](https://arxiv.org/abs/2311.04894)：dataset-aware routing。

你的区别应写成：

> Existing cluster/prototype routers either replace token routing with a cluster/prototype assignment or restrict the candidate expert set. We instead retain the original token router and introduce a document-level posterior only as a soft logit prior.

## 5. Hierarchical / Coarse-to-Fine MoE

相关工作大多是 hard group first：

- [Hierarchical Mixtures of Experts, 1994](https://doi.org/10.1162/neco.1994.6.2.181)：经典 HME。
- [Task-level MoE, 2021](https://arxiv.org/abs/2110.03742)：token/sentence/task 粒度比较。
- [Lingual-SMoE, 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/3b4e1336f775c3dba16ebbb8d2afd258-Abstract-Conference.html)：语言先验选 expert group，再组内 routing。
- [THOR-MoE, 2025](https://arxiv.org/abs/2505.14173)：task/domain 级 expert set，再 token routing。
- [EMO, 2026](https://arxiv.org/abs/2605.06663)：document-level shared expert pool。
- [Hi-MoE, 2026](https://arxiv.org/abs/2605.08292)：inter-group balancing + intra-group specialization。

建议实验一定做：

1. flat token top-k。
2. hard class/group -> token top-k。
3. soft prior -> token top-k。

重点看 mixed-domain 文档和长文档主题漂移，因为这是 hard group 的弱点。

## 6. Temporal Persistence / Switch Cost

最直接近邻：

- [Temporally Extended MoE, 2026](https://arxiv.org/abs/2604.20156)：直接保持/切换 expert set，报告 switch rate 可大幅下降。
- [Oracle-MoE, 2025](https://proceedings.mlr.press/v267/zhou25b.html)：locality-preserving routing，关注 expert swapping。
- [Not All Models Suit Expert Offloading, 2025](https://arxiv.org/abs/2505.16056)：local routing consistency 指标，可借鉴评价。
- [Cache-Conditional Experts, 2024/2025](https://arxiv.org/abs/2412.00099)：cache-aware expert reuse。
- [StableMoE, 2022](https://arxiv.org/abs/2204.08396)：训练中的 routing fluctuation。

非 MoE 类比：

- [Adaptive Computation Time, 2016](https://arxiv.org/abs/1603.08983)：ponder cost。
- [PABEE, 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/d4dd111a4fd973394238aca5c05bebe3-Abstract.html)：patience/hysteresis。
- [Options Framework, 1999](https://www.cs.utexas.edu/~shivaram/readings/b2hd-SuttonPS1999.html) 与 [Deliberation Cost, 2018](https://ojs.aaai.org/index.php/AAAI/article/view/11831)：切换要付费的理论来源。

建议把 `L_switch` 放在 class prior 上：

```tex
L_{\text{switch}} = \sum_t \left(1 - p_t^\top p_{t-1}\right)
```

而不是直接惩罚 expert mask，这样才能和 Temporally Extended MoE 拉开。

## 7. Modularity / Specialization / Balance

`L_mod` 最自然的形式是类-专家互信息：

```tex
J_{ce}=\frac{1}{B}\sum_b q_b(c)p_b(e),\quad
I(C;E)=\sum_{c,e}J_{ce}\log\frac{J_{ce}}{J_cJ_e}.
```

建议目标：

```tex
L_{\text{mod}}=
-I(C;E)
+\lambda_{\text{safe}}\mathrm{KL}(J_E\|U_E)
+\lambda_{\text{soft}}\sum_c [\max(0,h_0-H(E|C=c))]^2.
```

含义：

- 最大化 `I(C;E)` 让类和专家使用相关。
- `KL(J_E||U_E)` 只作为 collapse/overload 安全项。
- entropy floor 防止一类硬绑定一个 expert。

可引用：

- [ModuleFormer, 2023](https://arxiv.org/abs/2306.04640)：MI-style modularity/loss。
- [DeepSeekMoE, 2024](https://arxiv.org/abs/2401.06066)：fine-grained experts + shared experts。
- [DeepSeek-V3, 2024/2025](https://arxiv.org/abs/2412.19437)：auxiliary-loss-free balancing，避免 balance loss 干扰主任务。
- [EMO, 2026](https://arxiv.org/abs/2605.06663)：语义级 expert subset，而非低层 token 模式。
- [The Illusion of Specialization, 2026](https://arxiv.org/abs/2601.03425) 与 [The Myth of Expert Specialization, 2026](https://arxiv.org/abs/2604.09780)：提醒不要把 expert 语义专门化说得过满。

## 8. 现代 LLM MoE 参照

| 模型 | 公开机制 | 对你的启发 |
|---|---|---|
| [Mixtral 8x7B, 2024](https://arxiv.org/abs/2401.04088) | 8 experts, top-2，每 token 可选不同 experts | 现代 decoder-only flat token top-k baseline |
| [DBRX, 2024](https://www.databricks.com/blog/introducing-dbrx-new-state-art-open-llm) | 16 experts, choose 4, 132B total/36B active | 更多 experts/更大 K 不新 |
| [DeepSeekMoE, 2024](https://arxiv.org/abs/2401.06066) | fine-grained routed experts + shared experts | shared/global expert 已是强先例 |
| [DeepSeek-V3, 2024/2025](https://arxiv.org/abs/2412.19437) | 671B total/37B active，aux-loss-free balance | dynamic expert bias 是负载基线 |
| [Qwen3, 2025](https://arxiv.org/abs/2505.09388) / [HF model card](https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507) | 235B total/22B active，128 experts, top-8，no shared expert | 若保留 global fallback，要解释为何优于 no-shared 设计 |
| [JetMoE, 2024](https://arxiv.org/abs/2404.07413) | attention 和 FFN 都稀疏化 | 可思考 prior 是否只作用 FFN |
| [Snowflake Arctic, 2024](https://www.snowflake.com/en/blog/arctic-open-efficient-foundation-language-models-snowflake/) | 10B dense + 128 MoE experts, top-2, 480B total/17B active | global dense path 已被覆盖 |

## 9. Continual / Domain Shift / Latent State 视角

如果想把标题里的“持久化”写得更理论，可以用 latent-state inference：

- [Adaptive Mixtures of Local Experts, 1991](https://www.cs.toronto.edu/~fritz/absps/jjnh91.pdf)：gating 可看作 latent responsibility。
- [Expert Gate, 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Aljundi_Expert_Gate_Lifelong_CVPR_2017_paper.html)：lifelong learning 中用 gate 选择专家。
- [CN-DPM, 2020](https://openreview.net/forum?id=SJxSOJStPr)：task-free continual learning 的 Dirichlet-process expert mixture。
- [TAME, 2022/2024](https://arxiv.org/abs/2210.03869)：task-agnostic multiple experts，基于 shift 统计创建/切换 expert。
- [Sticky HDP-HMM, 2008](https://people.eecs.berkeley.edu/~jordan/papers/fox-etal-icml08.pdf)：self-transition/duration prior，是 persistence prior 的统计来源。
- [Tent, 2021](https://arxiv.org/abs/2006.10726), [CoTTA, 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_Continual_Test-Time_Domain_Adaptation_CVPR_2022_paper.html), [EATA, 2022](https://proceedings.mlr.press/v162/niu22a.html)：online/test-time adaptation 背景。

这条线的定位：

> The router is treated as latent-state inference with a persistence prior, rather than as independent per-token classification.

## 10. 命名风险

不要使用：

- `MoCE`
- `MoCLE`
- `MoEC`
- `MoLE`
- `MoELoRA`
- `Cluster-conditional Experts`
- `Mixture-of-Clustered-Experts`
- `Document-level Expert Pooling`

相对安全的标题/方法名：

- `Persistent Latent-Class Priors for Soft MoE Routing`
- `Latent-Class Prior Routing for Sparse MoE`
- `Persistent Class-Prior Routing`
- `Soft Class-Prior Routing for Mixture-of-Experts`
- `Context-Persistent Prior Routing`

不建议缩写成 `LPR`，因为已有 Language Priors Routing / Latent Prototype Routing。

## 11. 必做实验基线

最小但有说服力的 ablation：

1. Vanilla token-level MoE。
2. MoE + global expert bias。
3. MoE + random class bias。
4. MoE + supervised domain/language label bias。
5. MoE + latent class soft bias。
6. Hard class/group expert pool。
7. Soft class prior without persistence。
8. Soft class prior with class-prior persistence。
9. Expert-set persistence baseline。
10. DeepSeek-style load bias only。
11. With / without global fallback expert。

关键指标：

- validation loss / per-domain validation loss。
- expert switch rate。
- class prior switch rate。
- average prior duration。
- unique experts per 32-token window。
- class-expert mutual information。
- class-expert affinity heatmap。
- dead expert ratio。
- persistent overload count。
- capacity overflow/drop rate。
- fallback usage rate。
- mixed-domain segment recovery：文档先验错时 token router 是否能跨 class/group 修正。

## 12. 推荐 Related Work 结构

1. Sparse MoE routing and load balancing：Shazeer, GShard, Switch, GLaM, BASE, Expert Choice, ST-MoE。
2. Context/domain/cluster-conditioned MoE：Task-MoE, DEMix, MoE-LPR, MoCE, MoCLE, Latent Prototype Routing。
3. Hierarchical and document-level expert pools：HME, Lingual-SMoE, THOR-MoE, EMO, Hi-MoE。
4. Routing stability and temporal persistence：StableMoE, Temporally Extended MoE, Oracle-MoE, offloading/local consistency work, options/deliberation cost。
5. Expert specialization and modularity：ModuleFormer, DeepSeekMoE, EMO, specialization-skeptic papers。

## 13. 最终建议

这个方向不要主打“聚类相关 MoE”，而要主打：

> persistent soft prior over token-level MoE routing。

如果 paper/proposal 里一定要保留“latent data class”，它应是解释 router bias 的中间变量，而不是把专家池硬切开的分组器。实验上必须证明两件事：

1. 相比 hard group/pool，soft prior 在 mixed-domain 或主题漂移输入上更稳。
2. 相比直接 expert-set persistence，你的 class-prior persistence 能降低 switching，同时不明显损害 token-level 自适应和 validation loss。
