# GSQ-BQFA Rec 方法章节草稿

## 3 方法

本文提出一种面向下一物品推荐任务的语义增强序列推荐框架 GSQ-BQFA Rec，即 Global-and-Slot Query Recommendation with Bidirectional Query-Facet Adaptation。该方法并不直接使用生成式大语言模型进行推荐，而是利用冻结的大模型语义编码器提供高质量文本语义表征，以序列推荐模型 SASRec 建模用户协同行为模式，并通过查询式语义读取与候选感知适配机制实现用户语义兴趣与候选物品语义结构之间的细粒度匹配。

给定用户 $u$ 在时刻 $t$ 之前的历史交互序列

$$
S_u^{<t}=[i_1,i_2,\dots,i_L],
$$

其中第 $j$ 个历史位置若存在评论文本，则记为 $r_j$。所有交互与评论均满足时间戳早于 $t$。目标是对候选物品 $i$ 学习评分函数 $s(u,i)$，用于下一物品推荐。

## 3.1 Item侧语义建模

为获得稳定且高质量的物品语义表示，本文首先采用冻结的大模型派生语义编码器对物品文本 $x_i$ 进行编码：

$$
e_i=\mathrm{Enc}(x_i),
$$

其中 $\mathrm{Enc}(\cdot)$ 表示冻结的语义编码器。为将连续语义表示转化为结构化的离散语义单元，本文进一步采用并行多码本向量量化机制，将 $e_i$ 投影到 $F$ 个语义子空间：

$$
[z_{i,1},z_{i,2},\dots,z_{i,F}] = g(e_i),
$$

其中 $g(\cdot)$ 为投影网络。随后，对每个子向量分别通过对应码本进行量化：

$$
t_{i,f}=\mathrm{VQ}_f(z_{i,f}), \quad f=1,\dots,F.
$$

由此得到物品 $i$ 的语义 facet 集合：

$$
T_i=[t_{i,1},t_{i,2},\dots,t_{i,F}].
$$

在此基础上，为支持历史事件构造与全局语义匹配，本文对 facet 表示进行简单聚合，得到物品的连续语义摘要：

$$
\bar t_i = W_p \cdot \mathrm{MeanPool}(T_i),
$$

其中 $W_p$ 为线性映射矩阵。需要说明的是，本文中的向量量化模块采用离线训练方式学习码本；在推荐模型训练阶段，semantic facets 固定，不与主推荐模型进行联合微调，以保证方法结构清晰并降低训练复杂度。

## 3.2 评论感知事件记忆构造

现有基于评论的推荐方法通常直接聚合用户历史评论，难以同时保留交互物品语义、评论语义及时间上下文。为此，本文将用户历史建模为评论感知事件记忆。对于历史序列中第 $j$ 个交互事件，若该位置存在评论文本，则其评论语义表示为

$$
h_j=\mathrm{Enc}(r_j),
$$

若不存在评论，则引入可学习的无评论占位向量 $e_{\text{no-review}}$，即

$$
h_j=e_{\text{no-review}}.
$$

进一步地，将评论语义、交互物品语义摘要、时间差信息与评论存在标记共同融合，构造事件表示：

$$
m_j = W_r h_j + W_i \bar t_{i_j} + p_{\Delta t_j} + e_{flag_j},
$$

其中 $W_r$ 与 $W_i$ 为可学习投影矩阵，$p_{\Delta t_j}$ 表示时间差 embedding，$e_{flag_j}$ 表示评论是否存在的标志 embedding。由此，用户 $u$ 在时刻 $t$ 之前的历史被表示为事件记忆序列：

$$
M_u=[m_1,m_2,\dots,m_L].
$$

该记忆序列本质上构成了一个可查询的语义事件库，为后续稳定偏好读取和多兴趣建模提供统一输入。

## 3.3 Global与Slot查询建模

为了同时刻画用户的长期稳定偏好与多兴趣结构，本文设计了由一个 global query 和 $K$ 个 slot queries 组成的查询模块。

首先，引入一个可学习的全局原型 $q_g^0$，并通过 cross-attention 从事件记忆中读取用户长期稳定偏好：

$$
q_g=\mathrm{CrossAttn}(q_g^0,M_u,M_u).
$$

其中，$q_g$ 主要用于捕获用户整体语义倾向，并为后续融合控制与语义适配提供全局上下文。

随后，引入 $K$ 个可学习的兴趣槽原型

$$
Q^0=[q_1^0,q_2^0,\dots,q_K^0],
$$

并通过同样的 cross-attention 机制从事件记忆中读取多兴趣语义：

$$
\hat Q_u=\mathrm{CrossAttn}(Q^0,M_u,M_u).
$$

考虑到多兴趣查询应受到用户整体偏好的约束，本文进一步利用 global query 对 slot queries 进行条件调制。具体地，先由 $q_g$ 生成调制参数：

$$
[\Gamma,\Beta]=\mathrm{MLP}(q_g),
$$

再对 $\hat Q_u$ 进行仿射变换，得到最终的用户多兴趣查询表示：

$$
Q_u=\Gamma \odot \hat Q_u + \Beta.
$$

其中 $Q_u=[q_1,q_2,\dots,q_K]$，$\odot$ 表示逐元素乘法。通过这种设计，slot queries 不再是彼此独立的兴趣槽，而是在用户全局语义背景下形成的条件化多兴趣表示。

## 3.4 双向 Query-Facet 适配

为提高用户查询与候选物品语义 facet 之间的匹配精度，本文提出双向 Query-Facet Adaptation 模块。不同于静态的 query-to-facet 匹配方式，该模块允许用户查询与候选物品 facet 在候选层面进行轻量双向适配。

首先，对每个 slot query $q_k$，根据候选物品语义摘要 $\bar t_i$ 生成门控向量：

$$
g_k^{(q)}(u,i)=\sigma(\mathrm{MLP}_q([q_k \| \bar t_i \| q_k\odot \bar t_i])),
$$

其中 $\|$ 表示向量拼接，$\sigma(\cdot)$ 为 sigmoid 函数。进而得到候选感知的 query 表示：

$$
\tilde q_k(u,i)=g_k^{(q)}(u,i)\odot q_k.
$$

同时，对候选物品的每个 facet $t_{i,f}$，根据用户 global query $q_g$ 生成用户感知门控：

$$
g_f^{(t)}(u,i)=\sigma(\mathrm{MLP}_t([t_{i,f}\|q_g\|t_{i,f}\odot q_g])),
$$

得到用户感知的 facet 表示：

$$
\tilde t_{i,f}(u)=g_f^{(t)}(u,i)\odot t_{i,f}.
$$

在完成双向适配后，本文采用 late interaction 计算 slot 与 facet 的细粒度匹配分数：

$$
m_k(u,i)=\max_f \frac{\tilde q_k(u,i)^\top \tilde t_{i,f}(u)}{\sqrt d},
$$

其中 $d$ 表示语义表示维度。该设计允许每个兴趣槽自适应选择与其最相关的 facet，从而提高语义匹配的辨别性。

进一步地，不同候选物品对应的有效兴趣槽可能并不相同，因此本文引入候选感知的 slot gate：

$$
\beta_k(u,i)=\mathrm{softmax}_k\Big(\mathrm{MLP}_{\beta}([\tilde q_k \| q_g \| \bar t_i \| \tilde q_k\odot \bar t_i])\Big),
$$

据此得到 slot 级语义分数：

$$
s_{slot}(u,i)=\sum_{k=1}^{K}\beta_k(u,i)\cdot m_k(u,i).
$$

除细粒度匹配外，global query 还与物品语义摘要执行整体匹配，得到全局语义分数：

$$
s_g(u,i)=q_g^\top W_g \bar t_i.
$$

最终，候选物品 $i$ 的语义分数定义为：

$$
s_{sem}(u,i)=s_g(u,i)+\alpha s_{slot}(u,i),
$$

其中 $\alpha$ 为平衡系数。

## 3.5 协同序列主干与自适应融合

在协同建模方面，本文保留纯 ID 的 SASRec 作为主干网络，对用户历史交互序列进行建模：

$$
h_u^{id}=\mathrm{SASRec}(S_u^{<t}),
$$

并与候选物品的 ID embedding 计算协同分数：

$$
s_{id}(u,i)={h_u^{id}}^\top e_i^{id}.
$$

考虑到不同用户在评论覆盖率、历史长度和语义表达充分性方面存在差异，固定融合权重难以兼顾所有场景。为此，本文根据用户当前状态自适应学习语义分支的融合强度。具体地，定义用户状态统计量 $c_u$，其中可包含评论覆盖率、最近评论新鲜度、历史长度以及 slot 激活熵等特征。融合系数由下式给出：

$$
\lambda(u,t)=\sigma(\mathrm{MLP}_f([h_u^{id}\|q_g\|c_u])).
$$

最终，总体推荐分数为：

$$
s(u,i)=s_{id}(u,i)+\lambda(u,t)\cdot s_{sem}(u,i).
$$

通过这种方式，模型能够在语义信息充分时提升语义分支权重，在语义信息稀疏或不可靠时更多依赖协同序列信号。

## 3.6 模型训练

本文采用 sampled softmax 形式的推荐损失进行主任务优化。对于正样本 $i^+$ 及负样本集合 $\mathcal N$，推荐损失定义为：

$$
\mathcal L_{rec}
=
-\log
\frac{\exp(s(u,i^+))}
{\exp(s(u,i^+))+\sum_{j\in \mathcal N}\exp(s(u,j))}.
$$

为增强 global query 与目标物品整体语义之间的一致性，进一步引入 global-to-item 对齐损失：

$$
\mathcal L_g
=
-\log
\frac{
\exp(\mathrm{sim}(q_g,\bar t_{i^+})/\tau)
}{
\sum_{j\in \{i^+\}\cup\mathcal N_{sem}}
\exp(\mathrm{sim}(q_g,\bar t_j)/\tau)
},
$$

其中 $\mathrm{sim}(\cdot,\cdot)$ 表示相似度函数，$\tau$ 为温度系数，$\mathcal N_{sem}$ 表示语义负样本集合。

同时，为强化 slot queries 与目标物品 facet 之间的细粒度对应关系，本文定义 slot-to-facet 对齐损失：

$$
\mathcal L_{slot}
=
-\frac{1}{K}\sum_{k=1}^{K}
\log
\frac{
\exp(\max_f \mathrm{sim}(\tilde q_k,\tilde t_{i^+,f})/\tau)
}{
\sum_{j\in \{i^+\}\cup\mathcal N_{sem}}
\exp(\max_f \mathrm{sim}(\tilde q_k,\tilde t_{j,f})/\tau)
}.
$$

最终，总损失函数写为：

$$
\mathcal L
=
\mathcal L_{rec}
+
\lambda_g \mathcal L_g
+
\lambda_s \mathcal L_{slot},
$$

其中 $\lambda_g$ 与 $\lambda_s$ 为损失权重超参数。

## 3.7 方法特点

与现有方法相比，GSQ-BQFA Rec 具有以下特点。第一，本文利用冻结的大模型语义编码器与离线语义离散化机制，为物品构造稳定的 semantic facets，从而在不引入大规模生成开销的前提下获得高质量语义表示。第二，本文将用户历史构造成评论感知事件记忆，并采用 global query 与 slot queries 分别建模稳定偏好与多兴趣结构。第三，本文提出双向 Query-Facet 适配机制，使用户查询与候选物品 facet 能够在候选层面进行轻量双向适配，从而提升细粒度语义匹配能力。第四，本文通过自适应融合机制将语义分支与 SASRec 协同主干有机结合，实现语义信号与行为信号的动态平衡。
