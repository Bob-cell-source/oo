# Semantic-SASRec: 语义ID + 评论语义查询 + 协同序列融合推荐系统
  python -m src.train_rec --config configs/ablation_id_only.yaml
  python -m src.train_rec --config configs/ablation_semantic_weak.yaml
  python -m src.train_rec --config configs/ablation_semantic_full.yaml
## 项目概述

本项目实现了一个融合三条分支的序列推荐系统：

1. **物品语义分支**: item 文本 → 冻结文本编码器 → 并行多码本 VQ 量化 → F 个 facet tokens
2. **用户语义分支**: 用户历史评论 → facet-aware 聚合 → K 个 learnable queries → 用户 queries
3. **协同交互分支**: SASRec 对用户历史 item ID 序列建模

融合公式: `s(u,i) = s_id(u,i) + λ * s_sem(u,i)`

## 目录结构

```
semantic_sasrec/
├── README.md
├── requirements.txt
├── configs/
│   ├── beauty.yaml          # 主配置文件
│   └── vq.yaml               # VQ预训练配置
├── data/
│   ├── raw/                  # 原始数据
│   └── processed/            # 处理后数据
├── src/
│   ├── __init__.py
│   ├── preprocess.py         # 数据预处理
│   ├── build_embeddings.py   # Stage0: 离线文本向量
│   ├── train_vq.py           # Stage1: VQ预训练
│   ├── train_rec.py          # Stage2: 推荐模型训练
│   ├── evaluate.py           # 评测脚本
│   ├── models/
│   │   ├── __init__.py
│   │   ├── vq.py             # 并行多码本VQ
│   │   ├── sasrec.py         # SASRec协同分支
│   │   ├── semantic_branch.py # 语义分支
│   │   └── fusion_model.py   # 融合模型
│   ├── dataloading/
│   │   ├── __init__.py
│   │   ├── dataset.py        # 数据集类
│   │   ├── sampler.py        # 采样器
│   │   └── collate.py        # 批处理函数
│   └── utils/
│       ├── __init__.py
│       ├── seed.py           # 随机种子
│       ├── metrics.py        # 评测指标
│       ├── logging_utils.py  # 日志工具
│       └── checkpoint.py     # 检查点管理
└── outputs/                  # 输出目录
```

## 数据格式要求

### 1. 交互数据 (interactions.csv/json)
```json
{"user_id": "A1...", "item_id": "B0...", "timestamp": 1234567890, "rating": 5.0}
```

### 2. 物品元数据 (item_meta.json)
```json
{"item_id": "B0...", "title": "...", "brand": "...", "category": ["..."], "description": "..."}
```

### 3. 评论数据 (reviews.json)
```json
{"user_id": "A1...", "item_id": "B0...", "review_text": "...", "timestamp": 1234567890, "rating": 5.0}
```

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 准备数据

将Amazon Beauty数据放入 `data/raw/` 目录:
- `All_Beauty.json` 或 `Beauty_5.json` (交互+评论数据)
- `meta_All_Beauty.json` (物品元数据)

或使用已处理的数据格式。

### 3. 数据预处理
```bash
python -m src.preprocess --config configs/beauty.yaml
```

输出:
- `data/processed/beauty/user2id.json`
- `data/processed/beauty/item2id.json`
- `data/processed/beauty/train.pt`
- `data/processed/beauty/valid.pt`
- `data/processed/beauty/test.pt`
- `data/processed/beauty/item_texts.json`
- `data/processed/beauty/reviews.json`
- `data/processed/beauty/review_index_cache.pt`

### 4. Stage 0: 构建文本向量
```bash
python -m src.build_embeddings --config configs/beauty.yaml
```

输出:
- `data/processed/beauty/item_emb.pt`
- `data/processed/beauty/review_emb.pt`
- `data/processed/beauty/review_meta.pt`

### 5. Stage 1: VQ预训练
```bash
python -m src.train_vq --config configs/vq.yaml
```

输出:
- `outputs/vq/item_code_indices.pt`
- `outputs/vq/item_tokens.pt`
- `outputs/vq/vq_model.pt`
- `outputs/vq/codebook_stats.json`

### 6. Stage 2: 推荐模型训练
```bash
python -m src.train_rec --config configs/beauty.yaml
```

输出:
- `outputs/beauty/best_model.pt`
- `outputs/beauty/training_log.json`

### 7. 评测
```bash
# 测试集评测
python -m src.evaluate --config configs/beauty.yaml --split test

# Full ranking
python -m src.evaluate --config configs/beauty.yaml --split test --eval_mode full

# Rerank模式
python -m src.evaluate --config configs/beauty.yaml --split test --eval_mode rerank --topk 200
```

## 消融实验配置

在配置文件中设置 `model_variant`:

```yaml
# 仅 SASRec
model_variant: "sasrec_only"

# SASRec + 语义向量直接点积 (无VQ、无queries)
model_variant: "sasrec_semantic_baseline"

# SASRec + VQ tokens + simple score
model_variant: "sasrec_vq_simple"

# SASRec + VQ tokens + queries + gated score (完整模型)
model_variant: "full"
```

## 默认超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| max_len | 20 | 序列最大长度 |
| d_model | 128 | 模型隐藏维度 |
| sasrec_layers | 2 | Transformer层数 |
| sasrec_heads | 2 | 注意力头数 |
| dropout | 0.2 | Dropout率 |
| F | 8 | Facet数量 |
| M | 256 | 每个码本的code数 |
| d | 64 | Code维度 |
| K | 4 | Learnable queries数量 |
| batch_size | 256 | 批大小 |
| lr | 1e-3 | 学习率 |
| negatives | 100 | 负采样数量 |
| lambda_fusion | 1.0 | 融合系数 |
| lambda_align | 0.1 | 对齐损失权重 |
| lambda_div | 0.01 | 多样性正则权重 |
| tau | 0.07 | 温度系数 |

## 时间泄漏防护

本项目严格防止时间泄漏:

1. **训练样本**: 对每个样本 (u, target=i_t)，只使用 timestamp < t 的交互与评论
2. **评论策略**: 支持两种模式:
   - `strategy=A`: 只取历史交互对应的评论
   - `strategy=B`: 取用户在 t 前所有评论
3. **验证检查**: 代码中包含断言检查 `review_ts < target_ts`

## 预期输出示例

### VQ训练日志
```
Epoch 1/100 | Loss: 0.1234 | Recon: 0.1000 | VQ: 0.0234
Codebook Usage:
  Facet 0: usage=85.2%, entropy=6.12, max_code_ratio=5.3%
  Facet 1: usage=82.1%, entropy=5.98, max_code_ratio=6.1%
  ...
```

### 推荐训练日志
```
Epoch 1/50 | Train Loss: 2.345 | Valid HR@10: 0.0523 | Valid NDCG@10: 0.0312
Epoch 2/50 | Train Loss: 1.876 | Valid HR@10: 0.0678 | Valid NDCG@10: 0.0401
...
Best Valid NDCG@10: 0.0856 at Epoch 15
```

### 评测输出
```
Test Results:
  HR@10: 0.0912
  NDCG@10: 0.0534
  HR@20: 0.1234
  NDCG@20: 0.0678
```

## 技术说明

### 并行多码本VQ

- 使用F个独立的codebook，每个codebook有M个code
- Encoder: MLP(e_i) -> (F*d) -> reshape(F, d)
- Quantization: Top-1 nearest (L2距离)
- Straight-through estimator用于反向传播
- 可选EMA更新codebook

### 用户语义分支

1. Facet-aware聚合:
   ```
   α_{r,f} = softmax_r(a_f^T tanh(W_f h_r))
   u_f = Σ_r α_{r,f} * W_f h_r
   ```

2. Learnable Queries:
   ```
   Q_u = CrossAttn(Q0, K=U_sem, V=U_sem)
   ```

### 融合策略

- Simple: `s_sem(u,i) = Σ_k q_{u,k}^T a_{u,i,k}`
- Gated: `β_k = softmax(MLP([q|a|q⊙a])), s_sem = Σ_k β_k * (q^T a)`

## 许可证

MIT License

## 引用

如果本项目对你有帮助，请引用:
```bibtex
@misc{semantic_sasrec,
  title={Semantic-SASRec: Fusing Semantic IDs, Review Queries and Collaborative Sequences},
  year={2024}
}
```
python -m src.train_opq --config configs/opq_office_semantic_mid.yaml
  python -m src.train_rec --config configs/opq_office_semantic_mid.yaml
  python -m src.evaluate --config configs/opq_office_semantic_mid.yaml --split test --eval_mode full