# 旧方法说明文档

本文档用于说明当前项目中已经跑通过、并取得较稳定结果的旧方法。该方法不是后续尝试的 `GSQ-BQFA`，而是基于 `SASRec + 评论语义分支 + VQ item facets` 的语义增强序列推荐框架。

## 1. 方法概述

旧方法的核心思想是：保留纯 ID 的序列推荐主干 `SASRec`，同时引入由文本语义驱动的辅助分支，对用户评论语义与 item 文本语义进行建模，再将两部分信号融合用于 next-item recommendation。

整体上，这个方法不是生成式推荐，也不是让大语言模型直接做推荐决策，而是：

- 用冻结文本编码器提供高质量文本 embedding
- 用 VQ 对 item 语义进行离散化，形成多个 semantic facets
- 用用户评论聚合得到用户语义表示
- 用可学习 queries 与 item facets 做语义匹配
- 将语义分数与 ID 协同分数融合

## 2. 输入与任务

给定用户 \(u\) 在时刻 \(t\) 之前的交互序列：

\[
S_u^{<t}=[i_1,i_2,\dots,i_L]
\]

其中历史序列中的部分交互伴随评论文本。所有用于构造当前样本的交互与评论都满足时间戳早于目标时刻 \(t\)。模型需要为候选物品 \(i\) 输出得分 \(s(u,i)\)，并据此完成下一物品推荐。

## 3. Item 侧语义建模

### 3.1 文本 embedding

首先，使用冻结文本编码器对 item 文本进行编码，得到连续语义表示：

\[
e_i=\mathrm{Enc}(x_i)
\]

其中 \(x_i\) 表示 item 的文本信息，例如标题、品牌、类别和描述拼接后的文本。

### 3.2 VQ semantic facets

为了把 item 的连续语义表示转化为可结构化利用的多粒度语义单元，项目中采用并行多码本向量量化（VQ）机制，将 item embedding 投影并量化为多个 facet token。设共有 \(F\) 个 facets，则 item \(i\) 会被表示为：

\[
T_i=[t_{i,1},t_{i,2},\dots,t_{i,F}]
\]

其中每个 \(t_{i,f}\) 对应一个离散语义 facet 的向量表示。

这种设计的目的在于：

- 让 item 语义不再是单一向量
- 允许用户语义对 item 不同 facet 进行细粒度匹配
- 为后续的 query-to-facet 交互提供结构化输入

## 4. 用户侧语义建模

### 4.1 评论语义输入

对于用户历史中可用的评论文本，先用同一个冻结文本编码器得到评论 embedding。由于不同用户的评论数量不同，项目中会对当前训练样本下可用评论进行筛选与截断，并构造评论 mask。

### 4.2 Facet-aware 评论聚合

旧方法不是直接对所有评论做简单平均，而是采用 facet-aware 聚合机制。对于每一个 facet，都使用一个独立的投影和注意力参数，从评论集合中提取与该 facet 对应的用户语义：

\[
U_{sem}=[u_1,u_2,\dots,u_F]
\]

其中 \(u_f\) 表示用户在第 \(f\) 个语义 facet 上的兴趣表示。

这种设计的好处是：

- 不同评论可以对不同 facet 贡献不同权重
- 用户语义表示具有更强的结构性
- 可以与 item 的多 facet 表示自然对齐

### 4.3 Learnable queries

在得到 facet-aware 的用户语义表示之后，旧方法进一步引入 \(K\) 个可学习的 query 原型，通过 cross-attention 从用户语义中读取更高层的兴趣查询表示：

\[
Q_u=[q_{u,1},q_{u,2},\dots,q_{u,K}]
\]

这些 queries 可以理解为：

- 用户在当前样本下的多个语义兴趣探针
- 之后将用于和候选 item 的 semantic facets 做匹配

## 5. 语义匹配与打分

### 5.1 Query-to-facet 匹配

对于候选 item \(i\)，旧方法使用用户 queries 与 item 的 facet tokens 做语义匹配。项目中提供了两种匹配形式：

- `simple`
- `gated`

在最常用的 `gated` 形式中，模型先计算 query 与 facet 表示交互后的中间表示，再通过门控网络为不同 query 分配权重，最终汇总得到语义分数：

\[
s_{sem}(u,i)
\]

该语义分数反映的是：

- 当前用户评论语义与候选 item 语义 facets 的匹配程度

### 5.2 对齐与多样性约束

旧方法中还设计了两类辅助约束：

- `AlignmentLoss`
  - 对齐 item 的语义表示与 ID 协同表示

- `DiversityRegularizer`
  - 约束不同 queries 不要学到完全相同的信息

在实际实验中，这两个损失并不是越强越好。根据已有结果，中等或较弱的语义约束往往比强约束更稳定。

## 6. 协同序列主干

旧方法保留纯 ID 的 `SASRec` 作为主干网络。给定用户历史 item 序列，`SASRec` 学习用户的协同行为表示：

\[
h_u^{id}=\mathrm{SASRec}(S_u^{<t})
\]

并与候选 item 的 ID embedding 进行打分：

\[
s_{id}(u,i)
\]

这部分是模型的主干信号，也是旧方法中最稳定的部分。

## 7. 分数融合

最终，旧方法将协同分数与语义分数进行线性融合：

\[
s(u,i)=s_{id}(u,i)+\lambda \cdot s_{sem}(u,i)
\]

其中 \(\lambda\) 表示语义分支的融合强度。在不同实验配置中，\(\lambda\) 的大小不同：

- `id_only` 中相当于 \(\lambda=0\)
- `semantic_mid` 中采用较温和的语义融合
- `semantic_full` 中采用更强的语义融合

从已有实验结果看，语义信号确实有帮助，但过强的语义融合反而会损害整体效果，因此中等强度融合通常更优。

## 8. 训练目标

主训练目标使用 sampled softmax 形式的推荐损失，对正样本 item 与负样本集合进行区分。除此之外，旧方法还可以叠加：

- 语义-协同对齐损失
- query 多样性正则

最终总损失由推荐损失与辅助损失加权求和得到。

## 9. 该方法在项目中的最佳代表

旧方法最有代表性的实验配置是：

- [ablation_semantic_mid.yaml](D:\大模型推荐\毕设\python\semantic_sasrec\configs\ablation_semantic_mid.yaml)

这份配置对应的是：

- `variant: "full"`
- 中等语义融合强度
- 较弱的额外正则

从之前的实验结果看，这一配置比纯 ID 基线更优，也比更强的语义融合版本更稳定。

## 10. 源码对应关系

旧方法对应的核心源码文件如下：

- [semantic_branch.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\models\semantic_branch.py)
  - 用户语义聚合、learnable queries、语义匹配

- [fusion_model.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\models\fusion_model.py)
  - 协同分支与语义分支融合

- [sasrec.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\models\sasrec.py)
  - 纯 ID 的 SASRec 主干

- [build_embeddings.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\build_embeddings.py)
  - 文本 embedding 构建

- [train_vq.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\train_vq.py)
  - item semantic facets 的 VQ 训练

- [train_rec.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\train_rec.py)
  - 推荐模型训练入口

- [evaluate.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\evaluate.py)
  - 评估入口

## 11. 当前建议

如果后续要围绕项目现有结果写论文，建议优先以这套旧方法为主线，而不是继续以更复杂的新结构作为主方法。原因是：

- 这套方法已经有稳定结果支撑
- 结构清晰，容易解释
- 代码链路完整
- 更适合做方法叙述、消融实验和论文收束
