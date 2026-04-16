# 基于 MetaVQ 思路的码本改造方案

本文档用于说明如何借鉴 `metaVQ` 的码本构造思路，对当前项目中的 item 侧语义离散化模块进行改造，并给出改造后整体方法的结构设想。

## 1. 改造背景

当前项目中的 item 侧语义表示构造方式是：

- 使用冻结文本编码器得到 item 的连续语义向量
- 通过一个可训练的并行多码本 VQ 模块，将 item embedding 投影并量化为多个 semantic facet tokens

这一设计最初的动机是希望把一个 item 的整体连续语义表示拆解成多个潜在语义方面，例如不同的功能侧面、风格侧面或属性侧面，再与用户的多兴趣语义表示做细粒度交互。

但在实际研究和讨论中，这一动机存在明显问题：

1. 当前并行多码本 VQ 并不能自然保证不同码本对应不同语义维度。
2. 所谓的多个 facets 更多是模型学到的多个潜在离散子表示，而不是严格意义上的独立语义方面。
3. 现有可训练 VQ 模块存在训练稳定性问题，例如 codebook collapse、dead codes、usage 调参敏感等。
4. 为了让码本稳定，需要额外引入 EMA、usage loss、dead code reset 等机制，使得整个模块偏重工程修补，而不是清晰的方法设计。

因此，有必要重新审视 item 侧离散语义表示的构造逻辑。

## 2. 为什么借鉴 MetaVQ 的码本方法

`metaVQ` 对应的论文是：

- *Generating Long Semantic IDs in Parallel for Recommendation*

它在 item 侧语义 token 构造上采用了更经典也更稳定的思路，即使用 **OPQ / Product Quantization** 对连续语义向量进行离线量化，生成 semantic token sequence。

这一方法相比当前项目的 trainable VQ，有几个明显优点。

### 2.1 方法动机更稳

使用 OPQ/PQ 时，不需要再强调“每个码本对应某个明确语义方面”。  
更合理的表述是：

- 将 item 的连续语义表示离线量化为一串结构化的 semantic tokens
- 每个 token 对应一个离散语义索引位置
- 多个 token 共同组成 item 的 semantic ID 或 semantic token sequence

这比“自动拆分出多个可解释 semantic facets”的说法更加稳妥，也更符合量化方法本身的性质。

### 2.2 训练更稳定

当前项目中的 trainable VQ 需要额外处理：

- codebook collapse
- code usage imbalance
- EMA 更新稳定性
- dead code reset

而 OPQ/PQ 更接近经典量化器：

- 先基于连续向量做离线量化
- 再直接得到 semantic IDs

这样可以避免在主推荐模型训练之前引入过多不稳定因素。

### 2.3 更适合做干净的对照实验

如果只替换 item 侧 tokenization 方法，保留：

- 冻结文本编码器
- 用户评论语义分支
- SASRec ID 分支
- 最终融合框架

那么就可以清楚回答下面这个问题：

> 当前方法的瓶颈，究竟来自 item 侧 semantic token 构造方式，还是来自后续语义匹配与融合结构？

## 3. 改造目标

本次改造不打算完全推翻原有方法，而是采用“局部替换、整体保留”的策略。

### 3.1 保留的部分

以下模块保持不变：

- 冻结文本编码器
- 用户评论语义分支
- SASRec 协同分支
- 语义分支与 ID 分支的融合逻辑
- 推荐训练和评估框架

### 3.2 替换的部分

仅替换 item 侧 semantic token 构造方式：

- 原方式：可训练并行多码本 VQ
- 新方式：离线 OPQ/PQ 量化生成 semantic token sequence

## 4. 改造后的方法长什么样

### 4.1 整体结构

改造后的方法仍然由两条主分支组成：

- 语义分支
- ID 协同分支

区别在于，item 侧不再使用 trainable VQ 学习 semantic facets，而是使用 OPQ/PQ 将连续 item embedding 量化为一串离散 semantic tokens。

### 4.2 改造后的 item 侧

item 侧流程变为：

```text
item meta text
    ↓
冻结文本编码器
    ↓
item embedding
    ↓
OPQ / PQ 离线量化
    ↓
semantic token sequence
```

这里的输出不再强调“facet token”，而更适合称为：

- semantic tokens
- semantic code positions
- semantic ID sequence

每个 item 会被表示为长度为 \(L_c\) 的离散语义 token 序列，例如：

\[
C_i=[c_{i,1}, c_{i,2}, \dots, c_{i,L_c}]
\]

同时，每个位置还可以查表得到对应的 token embedding：

\[
T_i=[t_{i,1}, t_{i,2}, \dots, t_{i,L_c}]
\]

### 4.3 用户侧是否变化

用户侧可以先保持原有方法不变：

- 历史评论文本先经过冻结文本编码器得到 review embeddings
- 再通过 facet-aware 聚合得到多个用户侧语义表示
- 再通过 learnable queries 读取用户条件化兴趣表示

但在论文表述上，需要稍作调整。

原先用户侧是为了和 item 侧的 multi-facet tokens 做对应。  
改造后，更稳妥的说法是：

- 用户侧学习多个潜在兴趣表示
- 这些兴趣表示通过 queries 与 item semantic token sequence 做细粒度匹配

也就是说，用户侧结构可以暂时保留，但 item 侧从“语义 facet 集合”改为“语义 token 序列”。

### 4.4 匹配层如何理解

原有方法中的匹配层可以保留基本思路，但概念上要更新：

- 原说法：query-to-facet matching
- 新说法：query-to-token matching

更准确地说，改造后语义分支的匹配变成：

- 用户 queries 与 item semantic token sequence 做细粒度交互
- 得到语义分数

### 4.5 协同分支与融合

协同分支不变：

```text
历史 item ID 序列
    ↓
SASRec
    ↓
ID 协同分数
```

最终仍然采用与旧方法一致的融合方式：

- 协同分数
- 语义分数
- 最终总分

因此，从大框架上看，改造后的方法仍然属于：

> 语义增强序列推荐框架

只是 item 侧 semantic token 构造从 trainable VQ 改成了离线 OPQ/PQ tokenizer。

## 5. 改造后的方法可以怎样描述

如果后续要写成论文方法，推荐的叙述方式是：

### 5.1 item 侧

本文首先使用冻结文本编码器将 item meta 文本映射为连续语义表示。随后，为了获得稳定且结构化的离散语义表示，采用基于 OPQ/PQ 的离线量化器，将每个 item embedding 转换为一串 semantic tokens。与直接使用单一连续向量相比，这种结构化语义 token 表示更适合后续与用户多兴趣查询进行细粒度交互。

### 5.2 用户侧

在用户侧，仍然利用历史评论文本构造用户语义表示。具体而言，先对评论 embedding 进行方面化聚合，再通过一组可学习 queries 从中读取用户条件化兴趣表示。得到的 queries 用于与候选 item 的 semantic token sequence 做匹配，从而产生语义分数。

### 5.3 整体

最终，将语义分支得到的语义分数与 SASRec 的 ID 协同分数进行融合，完成下一物品推荐。

## 6. 代码改造方案

## 6.1 当前相关代码位置

当前项目中 item 侧 trainable VQ 相关代码主要位于：

- [train_vq.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\train_vq.py)
- [vq_semanticid.py](D:\大模型推荐\毕设\python\semantic_sasrec\vq_semanticid.py)
- [src/models/vq.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\models\vq.py)

推荐模型会消费：

- `item_code_indices.pt`
- `item_tokens.pt`

### 6.2 建议的改造原则

为了最小化对现有训练框架的破坏，建议保留现有下游接口不变。

也就是说，新模块最终仍然输出：

- `item_code_indices.pt`
- `item_tokens.pt`

这样：

- `fusion_model.py`
- `train_rec.py`
- `evaluate.py`

基本可以不做或少做改动。

### 6.3 建议新增的脚本

建议新增一个离线量化脚本，例如：

- `src/train_opq.py`

这个脚本负责：

1. 加载 `item_emb.pt`
2. 对 item embedding 做 OPQ/PQ 量化
3. 输出：
   - `item_code_indices.pt`
   - `item_tokens.pt`
   - `opq_model.pkl` 或等价量化器文件

### 6.4 原有脚本如何处理

有两种方式：

#### 方式 A：新增脚本，不动原有 `train_vq.py`

优点：

- 保留现有 trainable VQ 路径
- 便于做公平对照实验
- 风险最小

缺点：

- 项目中会同时存在两套 item tokenization 路径

#### 方式 B：直接改写 `train_vq.py`

优点：

- 使用统一入口

缺点：

- 容易破坏旧实验复现
- 不利于做新旧方法对照

因此更推荐：

- 保留 `train_vq.py`
- 新增 `train_opq.py`

## 7. 推荐的实验步骤

建议按如下顺序推进。

### 第一步：复用现有 embedding

先不动文本编码器，直接复用已有：

- `item_emb.pt`
- `review_emb.pt`

先验证“码本方法替换”本身的效果。

### 第二步：离线生成 OPQ/PQ semantic tokens

运行：

- `train_opq.py`

输出新的：

- `item_code_indices.pt`
- `item_tokens.pt`

### 第三步：接入原有推荐模型

仍然使用原有：

- `train_rec.py`
- `evaluate.py`

观察在相同用户侧建模、相同融合框架下，新的 item semantic tokenization 是否优于旧的 trainable VQ。

### 第四步：必要时再调整匹配层命名与结构

如果新 tokenization 有效果，再进一步把：

- “facet” 相关命名

逐步调整为：

- “semantic token”
- “semantic code position”

从而让论文表述与实际方法保持一致。

## 8. 改造后的论文叙事建议

改造后，方法的主线建议这样叙述：

1. 使用冻结文本编码器获得 item 与 review 的连续语义表示
2. 使用离线 OPQ/PQ 将 item embedding 转换为 semantic token sequence
3. 使用用户评论建模用户多兴趣语义表示
4. 通过用户 queries 与 item semantic tokens 的细粒度匹配得到语义分数
5. 与 SASRec 的 ID 分支融合完成推荐

这样的方法叙事，比原来“多个可解释语义 facets”的说法更稳，也更容易经得起讨论。

## 9. 当前结论

当前建议不是完全推翻已有方法，而是：

- 保留原有推荐主体结构
- 只替换 item 侧 semantic tokenization 模块
- 将方法重心从“trainable VQ semantic facets”转移到“stable semantic token sequence”

这是一个合理且值得尝试的改造方向。
