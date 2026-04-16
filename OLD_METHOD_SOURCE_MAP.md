# 旧方法源码映射说明

本文档用于说明：在当前项目中，之前已经跑通并取得较好结果的“旧方法”对应哪些配置文件、源码模块和执行链路。

## 1. 旧方法是什么

这里的“旧方法”不是后续尝试的 `GSQ-BQFA`，而是之前已经在项目中跑通并取得较好效果的语义增强序列推荐方法。

其核心结构是：

- `SASRec` 作为纯 ID 协同序列主干
- 用户侧使用评论语义做聚合
- item 侧使用 VQ 得到 semantic facets
- 用户 queries 与 item facets 做语义匹配
- 最终语义分数与 ID 分数进行加权融合

在配置层面，这套旧方法最典型的变体是：

- `variant: "full"`

其中效果最好的配置之一是：

- [ablation_semantic_mid.yaml](D:\大模型推荐\毕设\python\semantic_sasrec\configs\ablation_semantic_mid.yaml)

## 2. 最重要的配置文件

### 2.1 旧方法最佳代表配置

- [ablation_semantic_mid.yaml](D:\大模型推荐\毕设\python\semantic_sasrec\configs\ablation_semantic_mid.yaml)

这是之前在 Office Products 数据上表现较好的旧方法配置，对应：

- `variant: "full"`
- `lambda_fusion: 0.2`
- `lambda_align: 0.01`
- `lambda_div: 0.0`

### 2.2 纯 ID 对照配置

- [ablation_id_only.yaml](D:\大模型推荐\毕设\python\semantic_sasrec\configs\ablation_id_only.yaml)

对应：

- `variant: "sasrec_only"`

### 2.3 强语义融合配置

- [ablation_semantic_full.yaml](D:\大模型推荐\毕设\python\semantic_sasrec\configs\ablation_semantic_full.yaml)

这是旧方法的更强语义版，但之前实验中效果不如 `semantic_mid` 稳定。

## 3. 旧方法的源码位置

### 3.1 总体融合入口

- [fusion_model.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\models\fusion_model.py)

这是旧方法最核心的总装配文件。旧方法主要通过 `SemanticSASRec` 类实现。

在这个文件中：

- `variant == "sasrec_only"` 表示纯 ID 基线
- `variant == "sasrec_semantic_baseline"` 表示直接文本语义匹配基线
- `variant in ["sasrec_vq_simple", "full"]` 表示旧语义增强主方法

其中你之前实际表现最好的就是：

- `variant == "full"`

### 3.2 用户语义分支与语义匹配

- [semantic_branch.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\models\semantic_branch.py)

这个文件定义了旧方法中的语义分支细节，主要包括：

- `FacetAwareAggregator`
  - 对用户评论 embedding 做 facet-aware 聚合

- `LearnableQueryModule`
  - 使用可学习 queries 和 cross-attention 生成用户 queries

- `UserSemanticBranch`
  - 组合评论聚合与 query 生成

- `SemanticMatcher`
  - 计算用户 queries 与 item facet tokens 的语义匹配分数

- `DirectSemanticMatcher`
  - 不用 VQ/query 的直接语义匹配基线

- `DiversityRegularizer`
  - query 多样性约束

- `AlignmentLoss`
  - item 语义表示与 ID 表示的对齐损失

### 3.3 协同主干

- [sasrec.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\models\sasrec.py)

这个文件实现纯 ID 的 SASRec 主干。

关键类包括：

- `SASRecEncoder`
- `SASRec`

旧方法中，语义分支不是替代 SASRec，而是增强 SASRec。

### 3.4 VQ 语义离散化

- [train_vq.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\train_vq.py)
- [vq.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\models\vq.py)
- [vq_semanticid.py](D:\大模型推荐\毕设\python\semantic_sasrec\vq_semanticid.py)

这部分负责把 item 文本 embedding 离散化成多 facet token。

项目当前实际使用的是改进后的 `vq_semanticid.py` 实现，`src/models/vq.py` 更多是对外兼容包装。

### 3.5 文本 embedding 构建

- [build_embeddings.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\build_embeddings.py)

这一步使用冻结的文本编码器，把：

- item 文本编码成 `item_emb.pt`
- review 文本编码成 `review_emb.pt`

旧方法中的语义信号起点就在这里。

## 4. 数据与训练入口

### 4.1 数据预处理

- [preprocess.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\preprocess.py)

负责：

- 原始 Amazon 数据读取
- k-core 过滤
- leave-one-out 划分
- 构造训练/验证/测试样本
- 为每个样本构造可用评论索引

### 4.2 训练入口

- [train_rec.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\train_rec.py)

这是旧方法训练推荐模型的入口。

你之前运行过的命令，例如：

```bash
python -m src.train_rec --config configs/ablation_semantic_mid.yaml
```

就是从这里启动。

### 4.3 评估入口

- [evaluate.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\evaluate.py)

负责：

- sampled ranking
- full ranking
- rerank

之前 full-ranking 中“是否去除历史交互 item”的逻辑也在这里。

## 5. 旧方法的完整执行链路

旧方法完整链路可以概括为：

### 第一步：数据预处理

运行：

```bash
python -m src.preprocess --config <config>
```

对应源码：

- [preprocess.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\preprocess.py)

输出：

- `train.pt`
- `valid.pt`
- `test.pt`
- `reviews.json`
- `item_texts.json`

### 第二步：文本 embedding 构建

运行：

```bash
python -m src.build_embeddings --config <config>
```

对应源码：

- [build_embeddings.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\build_embeddings.py)

输出：

- `item_emb.pt`
- `review_emb.pt`
- `review_meta.pt`

### 第三步：VQ 训练

运行：

```bash
python -m src.train_vq --config configs/vq.yaml
```

对应源码：

- [train_vq.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\train_vq.py)

输出：

- `item_tokens.pt`
- `item_code_indices.pt`
- `vq_model.pt`

### 第四步：推荐模型训练

运行：

```bash
python -m src.train_rec --config configs/ablation_semantic_mid.yaml
```

对应源码：

- [train_rec.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\train_rec.py)
- [fusion_model.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\models\fusion_model.py)
- [semantic_branch.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\models\semantic_branch.py)
- [sasrec.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\models\sasrec.py)

### 第五步：评估

运行：

```bash
python -m src.evaluate --config configs/ablation_semantic_mid.yaml --split test --eval_mode full
```

对应源码：

- [evaluate.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\evaluate.py)

## 6. 如果要写论文，旧方法应如何表述

如果你后续把旧方法作为论文主方法，最适合的表述是：

- 使用冻结文本编码器获取 item 与 review 的连续语义表示
- 使用并行多码本 VQ 学习 item semantic facets
- 使用评论语义聚合与 learnable queries 建模用户语义兴趣
- 使用 query-to-facet 语义匹配得到语义分数
- 与 SASRec 的 ID 协同分数进行融合

这套表述对应的源码就是当前项目中的：

- [semantic_branch.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\models\semantic_branch.py)
- [fusion_model.py](D:\大模型推荐\毕设\python\semantic_sasrec\src\models\fusion_model.py)

## 7. 当前建议

如果你现在要做论文收束，建议优先围绕旧方法展开，而不是继续以 `GSQ-BQFA` 为主线。原因是：

- 旧方法已经有稳定实验结果
- 源码结构已经较成熟
- 可解释性和复现实验路径都更清楚
- 更适合整理成论文主方法和主实验
