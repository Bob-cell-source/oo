# OPQ/PQ 改造开发任务清单

本文档在前面两份方案文档基础上，进一步把改造方案收敛为一套可执行的开发任务清单。重点是把几个关键技术约定先定死，避免实现过程中反复返工。

## 1. 已确定的技术约定

## 1.1 `item_tokens.pt` 的策略

采用两阶段设计，但第一阶段先走最小兼容实现。

### 第一阶段（Phase 1A）

输出以下文件：

- `item_code_indices.pt`
- `item_tokens.pt`
- `codebook_centroids.pt`
- `tokenizer_meta.json`

其中：

- `item_code_indices.pt` 存离散 code 序列
- `item_tokens.pt` 存由 centroid lookup 得到的静态 token 向量
- `codebook_centroids.pt` 存每个 codebook 的 centroid 表

第一阶段目标是：

- 尽量不改下游推荐框架
- 直接兼容现有 `train_rec.py` 和 `evaluate.py`

### 第二阶段（Phase 1B）

后续如果第一阶段有效，再考虑：

- 用 `codebook_centroids.pt` 初始化可训练 token embedding table
- 让下游推荐模型继续学习 semantic token embedding

## 1.2 `code_dim` 的定义

不再把 `code_dim` 作为完全自由超参数，而采用 PQ/OPQ 的标准设定：

- `input_dim = item embedding 维度`
- `num_codebooks = M`
- `sub_dim = input_dim / num_codebooks`

即：

- `sub_dim` 自动推导
- 要求 `input_dim % num_codebooks == 0`

如果以后更换 embedding model 导致不能整除，再单独加前置投影或 PCA。

## 1.3 `item_code_indices.pt` 的编码规则

采用：

- 局部 code id
- `0` 作为 padding
- 真实 code id 从 `1` 开始

也就是说：

- 每个 codebook 的可用 code 范围是 `1 ~ codebook_size`
- 不做全局 offset 编码
- 不共用一个全局大词表

这样更适合当前项目的结构，也更方便后续扩展到 per-codebook embedding table。

## 1.4 第一阶段默认 token 长度

推荐先固定：

- `num_codebooks = 8`

理由：

- 比原有 `4` 个 token 更丰富
- 仍然足够短，便于兼容当前 matcher
- 适合作为第一轮 sanity check 配置

---

## 2. 第一阶段最终输出格式

## 2.1 `item_code_indices.pt`

形状：

- `[num_items + 1, num_codebooks]`

约定：

- 第 0 行对应 padding item，全 0
- 每个位置的取值范围是 `0 ~ codebook_size`
- `0` 为 padding
- `1 ~ codebook_size` 为真实 code

## 2.2 `item_tokens.pt`

形状：

- `[num_items + 1, num_codebooks, sub_dim]`

约定：

- 第 0 行全 0
- 其他 item 的每个位置由对应 codebook centroid lookup 得到

用途：

- 第一阶段直接喂给现有推荐模型

## 2.3 `codebook_centroids.pt`

形状：

- `[num_codebooks, codebook_size + 1, sub_dim]`

约定：

- 第 0 行为 padding centroid，全 0
- 其他行为真实 centroid

用途：

- 记录量化器学习到的 codebook
- 为第二阶段可训练 token embedding 初始化做准备

## 2.4 `tokenizer_meta.json`

建议包含字段：

- `tokenizer_type`
- `input_dim`
- `num_codebooks`
- `codebook_size`
- `sub_dim`
- `normalize_input`
- `use_opq_rotation`
- `padding_idx`
- `code_id_scheme`
- `num_items`
- `source_item_emb_path`

推荐约定：

- `code_id_scheme = "local_with_padding_zero"`

---

## 3. 文件级开发任务

## 3.1 新增 `src/train_opq.py`

### 目标

提供一个新的离线 semantic tokenizer 训练脚本，用于替换现有 trainable VQ 的 item tokenization 过程。

### 职责

1. 读取配置文件
2. 加载 `item_emb.pt`
3. 检查输入维度与 `num_codebooks` 是否可整除
4. 对 item embedding 做可选归一化
5. 拟合 OPQ/PQ 量化器
6. 生成每个 item 的离散 code 序列
7. 生成 centroid token 张量
8. 输出四类文件：
   - `item_code_indices.pt`
   - `item_tokens.pt`
   - `codebook_centroids.pt`
   - `tokenizer_meta.json`

### 必须实现的函数结构建议

建议在脚本内部包含以下逻辑函数：

- `load_config(config_path)`
- `load_item_embeddings(data_dir)`
- `validate_tokenizer_config(item_embeddings, tokenizer_config)`
- `fit_and_encode_opq(item_embeddings, tokenizer_config)`
- `build_output_tensors(assignments, centroids)`
- `save_tokenizer_outputs(...)`
- `main()`

### 第一阶段约束

- 不需要和 `train_vq.py` 共用代码
- 先以能稳定输出兼容文件为目标

---

## 3.2 新增 `src/utils/opq_utils.py`

### 目标

封装 OPQ/PQ 的底层逻辑，避免 `train_opq.py` 过于臃肿。

### 推荐包含的功能

- `normalize_embeddings(x)`
- `check_divisible(input_dim, num_codebooks)`
- `fit_opq_tokenizer(x, num_codebooks, codebook_size, use_opq_rotation=True)`
- `encode_with_tokenizer(x, tokenizer_state)`
- `lookup_centroids(assignments, centroids)`
- `collect_code_usage_stats(assignments, codebook_size)`

### 推荐输出格式

量化器拟合函数建议返回一个统一字典，例如：

```python
{
    "assignments": ...,
    "centroids": ...,
    "rotation": ...,
    "sub_dim": ...,
    "num_codebooks": ...,
    "codebook_size": ...
}
```

这样方便 `train_opq.py` 直接保存中间结果。

---

## 3.3 新增配置文件

### 建议新增

- `configs/opq_office.yaml`
- `configs/opq_beauty_true.yaml`

或者如果想保持和现有配置风格一致，也可以把 tokenizer 配置直接并入推荐配置。

### 推荐配置结构

```yaml
data:
  processed_dir: "data/processed/beauty_true"

tokenizer:
  type: "opq"
  input_dim: 384
  num_codebooks: 8
  codebook_size: 256
  sub_dim: "auto"
  normalize_input: true
  use_opq_rotation: true
  output_dir: "outputs/opq_beauty_true"
```

### 约束

`sub_dim: "auto"` 表示：

- 根据 `input_dim // num_codebooks` 自动推导

---

## 3.4 `src/train_rec.py`

### 第一阶段目标

- 尽量不改逻辑

### 需要做的检查

确认以下两点：

1. 当前模型读取的 `item_tokens.pt` 形状是否只要求：
   - `[num_items + 1, token_len, token_dim]`
2. 推荐模型配置中有关 `num_facets`、`code_dim` 的字段是否必须与新 tokenization 一致

### 具体任务

- 检查模型创建时是否写死依赖旧 VQ 配置
- 确保如果 `num_codebooks = 8`，配置中也同步为 8

### 第一阶段结论

- 逻辑不改
- 只做兼容性检查

---

## 3.5 `src/evaluate.py`

### 第一阶段目标

- 不改评估逻辑

### 需要确认

- 下游读取新 `item_tokens.pt` 后是否能够正常评估

### 结论

- 保持不动

---

## 3.6 `src/models/fusion_model.py`

### 第一阶段目标

- 不改主逻辑

### 需要检查的点

1. 当前实现中是否默认 token 数量很短（例如默认 4）
2. 当前 `num_facets` 是否只作为形状维度使用，还是被写死为语义“方面”数量
3. 当前 `code_dim` 是否必须和 token 维度一致

### 第一阶段建议

- 只要新 token 张量形状兼容，就先不改逻辑
- 先接受“变量名仍叫 facets，但实际解释为 semantic token positions”

### 第二阶段才做的事

- 重命名变量
- 修改注释
- 重新设计 matcher

---

## 3.7 `src/models/semantic_branch.py`

### 第一阶段目标

- 保持不动

### 需要注意的风险

原先 matcher 面向的是：

- 比较短的 facet token 集合

如果改成：

- 更长的 semantic token sequence

可能带来：

- attention 分布变化
- score 聚合变化
- 训练稳定性变化

### 第一阶段建议

- 先不改
- 但要重点观察训练是否不稳定

---

## 3.8 `src/build_embeddings.py`

### 第一阶段目标

- 不改

### 原因

本次改造发生在 item embedding 之后。

---

## 4. 开发顺序

建议按下面顺序推进。

## Step 1

先实现：

- `src/utils/opq_utils.py`

目标：

- 把“拟合量化器、编码、centroid lookup、usage 统计”这几个底层能力先独立出来

## Step 2

再实现：

- `src/train_opq.py`

目标：

- 在不改下游的情况下，稳定输出：
  - `item_code_indices.pt`
  - `item_tokens.pt`
  - `codebook_centroids.pt`
  - `tokenizer_meta.json`

## Step 3

用一小批数据先做 sanity check。

检查：

- 输出形状是否正确
- code 使用是否正常
- padding 是否一致
- item 0 是否全 0

## Step 4

直接接入现有：

- `train_rec.py`
- `evaluate.py`

先在 Office 数据上验证能否跑通。

## Step 5

如果 Office 能跑通，再迁移到：

- Beauty true

做正式实验。

---

## 5. 第一阶段的最小验收标准

在第一阶段，不要求方法一定马上涨点，但至少要满足：

1. 能稳定生成新的 OPQ/PQ semantic token 文件
2. 下游推荐训练可以无报错读取这些文件
3. 输出的 token 张量格式与旧接口兼容
4. token 使用分布没有明显塌缩
5. 推荐结果能形成有效对照

---

## 6. 第一阶段后要重点记录的观察项

跑通后建议重点记录：

1. `num_codebooks = 8` 下的 code 使用情况
2. 与旧 trainable VQ 的推荐性能差异
3. matcher 在更长 token 序列下是否稳定
4. token 长度增加后训练速度与显存变化

---

## 7. 当前可直接执行的任务

当前最先应该开始写的两个文件是：

- `src/utils/opq_utils.py`
- `src/train_opq.py`

并且实现目标已经固定：

- 输入：`item_emb.pt`
- 输出：
  - `item_code_indices.pt`
  - `item_tokens.pt`
  - `codebook_centroids.pt`
  - `tokenizer_meta.json`

其中编码规则固定为：

- 局部 code id
- padding = 0
- `sub_dim = input_dim / num_codebooks`
