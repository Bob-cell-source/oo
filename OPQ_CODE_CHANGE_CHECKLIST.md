# OPQ/PQ 码本改造代码清单

本文档是对 [OPQ_REFACTOR_PLAN.md](D:\大模型推荐\毕设\python\semantic_sasrec\OPQ_REFACTOR_PLAN.md) 的进一步细化，重点说明如果要把当前项目中的 item 侧 trainable VQ 替换为离线 OPQ/PQ tokenization，具体应逐文件如何修改。

## 1. 改造目标

本次改造的目标不是重写整个推荐框架，而是：

- 保留原有推荐主干
- 保留用户侧评论语义建模
- 保留 SASRec 分支
- 只替换 item 侧 semantic token 的构造方式

因此，本次改造的核心原则是：

> 尽量保持下游消费接口不变，只替换上游 tokenization 逻辑。

也就是说，最终仍然希望下游推荐模型拿到和原来相同格式的文件：

- `item_code_indices.pt`
- `item_tokens.pt`

## 2. 总体改造路径

建议采用如下策略：

### 2.1 保留

- `src/build_embeddings.py`
- `src/models/semantic_branch.py`
- `src/models/sasrec.py`
- `src/models/fusion_model.py`
- `src/train_rec.py`
- `src/evaluate.py`

### 2.2 新增

- `src/train_opq.py`
- `src/utils/opq_utils.py` 或等价工具文件
- 对应的 OPQ 配置文件

### 2.3 暂不删除

- `src/train_vq.py`
- `vq_semanticid.py`
- `src/models/vq.py`

原因是旧方法仍然需要保留，便于对照实验。

## 3. 逐文件改造说明

## 3.1 `src/build_embeddings.py`

### 当前作用

负责：

- 生成 `item_emb.pt`
- 生成 `review_emb.pt`
- 生成 `review_meta.pt`

### 改造建议

#### 是否需要改

- 原则上 **不需要改**

#### 为什么

因为 OPQ/PQ 改造发生在 item embedding 之后。  
`build_embeddings.py` 只负责生成连续语义表示，本身与 VQ 或 OPQ 的选择无关。

#### 可选改动

如果后续希望更方便做实验，可以考虑：

- 在输出目录中增加 embedding model 信息
- 避免不同 embedding 模型共用同一个 `item_emb.pt`

但这不是本次必须项。

### 结论

- 先保持不动

## 3.2 `src/train_vq.py`

### 当前作用

负责训练当前项目的 trainable VQ 模块，并输出：

- `item_code_indices.pt`
- `item_tokens.pt`
- `vq_model.pt`

### 改造建议

#### 是否直接修改

- **不建议直接改**

#### 原因

如果直接改掉 `train_vq.py`，会带来两个问题：

1. 旧实验复现路径会被破坏
2. 新旧方法难以公平对照

### 推荐做法

- 保留 `train_vq.py`
- 新增 `src/train_opq.py`

### 结论

- 不动旧文件
- 用新增脚本承接新方法

## 3.3 `vq_semanticid.py`

### 当前作用

这是当前 trainable VQ 的核心实现，包含：

- encoder
- multi-codebook quantizer
- decoder
- EMA 更新
- usage loss
- dead code reset

### 改造建议

#### 是否需要改

- **本次不改**

#### 原因

OPQ/PQ 是全新逻辑，不适合硬塞进当前 `vq_semanticid.py`。  
当前文件过于绑定：

- trainable codebook
- VQ loss
- reconstruction loss

而 OPQ/PQ 更像离线量化器，不需要这些训练组件。

### 结论

- 保留原文件
- 不作为新方法入口

## 3.4 `src/models/vq.py`

### 当前作用

这个文件本质上是对 `vq_semanticid.py` 的兼容包装。

### 改造建议

#### 是否需要改

- **本次不改**

#### 原因

推荐系统主干并不直接依赖这里的训练细节，而是依赖离线生成后的：

- `item_code_indices.pt`
- `item_tokens.pt`

只要新 OPQ 脚本输出格式一致，就不必改这个兼容层。

### 结论

- 暂不修改

## 3.5 `src/models/semantic_branch.py`

### 当前作用

负责用户侧语义分支，包括：

- 评论聚合
- learnable queries
- query-item semantic matching

### 是否必须改

- **短期内不必改**

### 为什么可以先不改

如果新 OPQ/PQ 脚本输出的 `item_tokens.pt` 仍然是：

- `[num_items + 1, L_c, d_code]`

那么这里的匹配层从张量形式上仍然可以工作。  
只是概念上，原先的：

- `facet tokens`

应逐步改理解为：

- `semantic token sequence`

### 建议的最小改法

第一阶段可以只改注释和变量命名，不改逻辑：

- `num_facets` 可以暂时复用，但建议后续改成更中性的名字
- `T_i` 不再解释为 facet 集合，而解释为 semantic token sequence

### 后续可能的增强改动

如果 OPQ token 长度明显增加，例如从 4 提到 8、16、32，那么后续可能需要重新审视：

- query-to-token 匹配方式
- 是否仍然用现在的 `SemanticMatcher`
- 是否需要更轻量的聚合策略

### 结论

- 第一阶段不改逻辑
- 只在文档和解释层面更新概念

## 3.6 `src/models/fusion_model.py`

### 当前作用

负责：

- 组装 SASRec 分支
- 组装语义分支
- 计算语义分数
- 进行最终融合

### 是否必须改

- **第一阶段不一定要改**

### 为什么

只要 `item_tokens.pt` 的张量结构不变，下游读取逻辑就还能继续工作：

- 原先读取的是 item facet tokens
- 现在可以把它解释成 item semantic token sequence

### 建议修改点

第一阶段建议只做非常轻量的改动：

1. 更新注释
2. 在变量命名中减少对“facet”强语义解释的依赖
3. 在配置中允许设定新的 token 长度

### 第二阶段可能需要改的地方

如果新 OPQ/PQ token 长度变长，可能要观察：

- 现有 matcher 对长 token 序列是否仍然稳定
- 是否需要更轻量的匹配聚合

### 结论

- 第一阶段可以基本不动
- 以兼容新 token 张量为主

## 3.7 `src/train_rec.py`

### 当前作用

负责：

- 加载训练数据
- 加载 `item_tokens.pt`
- 训练推荐模型

### 是否必须改

- **基本不需要改**

### 原因

这个文件只关心：

- token 文件是否存在
- token 张量形状是否可用

它不关心这些 token 是 trainable VQ 还是 OPQ/PQ 生成的。

### 可能要检查的地方

如果新 token 长度与旧的 `num_facets` 不一致，需要确保：

- 配置里的相关字段与 `item_tokens.pt` 一致

换句话说，如果 OPQ 输出是 8 个 token，那配置就不能还写 4。

### 结论

- 逻辑大概率不改
- 只需注意配置和 token 维度的一致性

## 3.8 `src/evaluate.py`

### 当前作用

负责：

- 加载最优模型
- 读取 `item_tokens.pt`
- 完成评估

### 改造建议

- 原则上不改

前提仍然是：

- `item_tokens.pt` 输出格式保持兼容

### 结论

- 保持不动

## 3.9 `src/preprocess.py`

### 当前作用

负责：

- 原始数据预处理
- 样本划分
- 评论索引构造

### 是否需要改

- **本次不改**

### 原因

OPQ/PQ 改造只针对 item embedding 到 semantic token 的转换过程，不影响原始交互和评论样本生成逻辑。

### 结论

- 不改

## 3.10 新增 `src/train_opq.py`

### 这是本次改造最核心的新文件

建议新增一个脚本：

- `src/train_opq.py`

### 该文件应承担的职责

1. 加载 `item_emb.pt`
2. 对 item embedding 做可选的归一化
3. 训练或拟合 OPQ/PQ 量化器
4. 为每个 item 生成离散 semantic token IDs
5. 为每个 token ID 查出对应 centroid embedding
6. 输出兼容下游推荐模型的文件

### 推荐输出

- `item_code_indices.pt`
- `item_tokens.pt`
- `opq_model.pkl` 或等价量化器文件
- `opq_stats.json`

### 推荐的输出张量格式

#### `item_code_indices.pt`

建议格式：

- `[num_items + 1, L_c]`

其中：

- 第 0 行留给 padding
- `L_c` 表示 semantic token 长度

#### `item_tokens.pt`

建议格式：

- `[num_items + 1, L_c, d_code]`

这样就能最大程度兼容现有下游模型。

## 3.11 新增 `src/utils/opq_utils.py`

### 建议原因

为了避免 `train_opq.py` 过于臃肿，推荐把 OPQ/PQ 的功能拆到工具文件中。

### 建议包含的函数

- 拟合 OPQ/PQ 量化器
- 对向量做编码
- 从离散 code IDs 重建 token embeddings
- 统计 token 使用情况

### 作用

这样后续如果你要：

- 复现量化
- 调试 token 分布
- 分析 semantic code 使用情况

会更方便。

## 4. 配置文件改造建议

## 4.1 新增 OPQ 配置

建议新增配置文件，例如：

- `configs/opq_beauty_true.yaml`
- `configs/opq_office.yaml`

### 配置中建议加入的字段

```yaml
opq:
  num_codebooks: 8
  codebook_size: 256
  code_dim: 48
  normalize_input: true
  output_dir: "outputs/opq_beauty_true"
```

或者使用更中性的命名：

```yaml
tokenizer:
  type: "opq"
  num_codebooks: 8
  codebook_size: 256
  code_dim: 48
```

### 推荐做法

长期建议把 `vq:` 这块改成更中性的 `tokenizer:`，但第一阶段为了兼容，可以暂时沿用原字段。

## 4.2 推荐模型配置

在推荐模型配置中，建议先保持原结构不动，只要确保：

- token 长度
- token 维度

和 `item_tokens.pt` 一致即可。

## 5. 第一阶段最小可用改造方案

如果目标是先快速验证效果，建议只做下面这些事情：

1. 新增 `src/train_opq.py`
2. 新增 `src/utils/opq_utils.py`
3. 输出与旧 VQ 完全兼容的：
   - `item_code_indices.pt`
   - `item_tokens.pt`
4. 保持 `train_rec.py`、`evaluate.py`、`fusion_model.py`、`semantic_branch.py` 基本不变

这样你就能最快做一组关键实验：

- 旧 trainable VQ
- 新 OPQ/PQ tokenizer

在相同用户侧、相同融合方式下直接比较效果。

## 6. 第二阶段可选改造

如果第一阶段证明 OPQ/PQ 有效果，再考虑以下升级：

1. 把“facet”统一改称为“semantic token positions”
2. 更新 `semantic_branch.py` 和 `fusion_model.py` 中的注释与变量命名
3. 视 token 长度情况调整 matcher 结构
4. 重新整理论文方法叙事

## 7. 文件级优先级总结

### 必须新增

- `src/train_opq.py`
- `src/utils/opq_utils.py`
- OPQ 对应配置文件

### 第一阶段尽量不改

- `src/build_embeddings.py`
- `src/train_rec.py`
- `src/evaluate.py`
- `src/models/semantic_branch.py`
- `src/models/fusion_model.py`

### 保留旧实现，不删除

- `src/train_vq.py`
- `vq_semanticid.py`
- `src/models/vq.py`

## 8. 当前最推荐的执行顺序

建议按下面顺序推进：

1. 新增 `train_opq.py`
2. 让它输出和旧 VQ 一样格式的 token 文件
3. 直接接入现有 `train_rec.py`
4. 先在 Office 数据上做最小验证
5. 如果有效，再扩展到 Beauty true
6. 最后再决定是否需要在命名和 matcher 上做更大规模清理
