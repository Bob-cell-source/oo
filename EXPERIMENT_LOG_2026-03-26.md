# 实验记录 2026-03-26

## 项目现状

这个项目当前实际跑的是 Office Products 数据，不是 Beauty，只是处理后的目录名仍然叫 `beauty`。

- 交互文件：`data/reviews_Office_Products.json`
- 元数据文件：`data/meta_Office_Products.json`
- 处理后目录：`data/processed/beauty`

当前模型仍然是以 SASRec 为主干，语义分支是在 SASRec 上做增强，不是替换 SASRec。

## 这次主要修了什么

### 1. 推荐侧稳定性修复

修改文件：

- `src/models/semantic_branch.py`
- `src/models/fusion_model.py`
- `src/dataloading/collate.py`
- `src/train_rec.py`
- `src/evaluate.py`

主要改动：

- 没有有效评论的样本不再产生语义信号。
- 没有评论时，融合权重会自动关闭。
- 评论截断改成保留最近的评论，不再取最早的评论。
- `full-ranking` 评估支持是否过滤用户历史交互项。
- 原来的旧评估逻辑仍然保留：
  - `exclude_history_in_full_ranking: false`：旧的 unfiltered 逻辑
  - `exclude_history_in_full_ranking: true`：filtered full-ranking

### 2. VQ 防塌陷修复

修改文件：

- `vq_semanticid.py`
- `src/train_vq.py`
- `src/models/vq.py`
- `configs/vq.yaml`

主要改动：

- 真正启用了 `ema_decay`
- 新增 `usage_loss`，抑制 code 分配过度集中
- 重构目标改为基于归一化语义 embedding
- 训练过程中启用 dead code reset
- 选择 best VQ checkpoint 时不再只看 loss，也看 codebook usage
- `src/models/vq.py` 强制导出当前维护的实现，避免误用旧版兼容实现

### 3. PyTorch 2.6+ checkpoint 兼容

修改文件：

- `src/evaluate.py`
- `src/train_rec.py`
- `src/train_vq.py`
- `src/dataloading/dataset.py`
- `src/utils/checkpoint.py`

主要改动：

- 项目里相关 `torch.load(...)` 全部显式加上 `weights_only=False`
- 避免 PyTorch 2.6 默认 `weights_only=True` 导致旧 `.pt` 文件加载失败

### 4. full-ranking 评估提速

修改文件：

- `src/evaluate.py`
- `configs/ablation_id_only_unfiltered.yaml`
- `configs/ablation_semantic_mid_unfiltered.yaml`

主要改动：

- `evaluate_full()` 新增按候选分块的批量打分路径
- 默认 `full_chunk_size: 512`
- 原来的逐用户慢速逻辑仍然保留：
  - `legacy_full_eval_loop: false`：新批量逻辑
  - `legacy_full_eval_loop: true`：旧逐用户逻辑

## 重要配置

### 主配置

- VQ 训练：`configs/vq.yaml`
- 默认语义推荐：`configs/beauty.yaml`

### 消融配置

- 纯 ID baseline：`configs/ablation_id_only.yaml`
- 弱语义融合：`configs/ablation_semantic_weak.yaml`
- 中等语义融合：`configs/ablation_semantic_mid.yaml`
- 强语义融合：`configs/ablation_semantic_full.yaml`

### unfiltered 评估配置

- `configs/ablation_id_only_unfiltered.yaml`
- `configs/ablation_semantic_mid_unfiltered.yaml`

## 各配置当前含义

### `ablation_id_only`

- `variant: sasrec_only`
- 纯 SASRec baseline

### `ablation_semantic_weak`

- `variant: full`
- `lambda_fusion: 0.1`
- `lambda_align: 0.0`
- `lambda_div: 0.0`

### `ablation_semantic_mid`

- `variant: full`
- `lambda_fusion: 0.2`
- `lambda_align: 0.01`
- `lambda_div: 0.0`

### `ablation_semantic_full`

- `variant: full`
- `lambda_fusion: 0.5`
- `lambda_align: 0.05`
- `lambda_div: 0.01`

## 当前最重要的实验结果

### 1. VQ 结果

最开始 VQ 出现明显 codebook collapse。

修复后，一组代表性的统计如下：

- `avg_usage = 0.9961`
- `avg_entropy = 7.8191`
- `avg_max_ratio = 0.0129`

这说明 VQ 分支现在已经可用，不再是塌陷状态。

### 2. filtered full-ranking

这是目前更推荐使用的标准评估口径。

#### `ablation_semantic_mid`

- HR@10: 0.1166
- NDCG@10: 0.0648
- HR@20: 0.1731
- NDCG@20: 0.0789
- MRR: 0.0598
- Best Valid NDCG@10: 0.0805

#### `ablation_id_only`

- HR@10: 0.1062
- NDCG@10: 0.0596
- HR@20: 0.1623
- NDCG@20: 0.0737
- MRR: 0.0564
- Best Valid NDCG@10: 0.0800

相对 `id_only`，`semantic_mid` 的提升为：

- HR@10: +0.0104
- NDCG@10: +0.0052
- HR@20: +0.0108
- NDCG@20: +0.0052
- MRR: +0.0034

### 3. unfiltered full-ranking

这套口径更接近你之前项目里旧的评估方式，也更接近你参考的那份代码。

#### `ablation_semantic_mid`

- HR@10: 0.1040
- NDCG@10: 0.0465
- HR@20: 0.1629
- NDCG@20: 0.0613
- MRR: 0.0401

#### `ablation_id_only`

- HR@10: 0.0940
- NDCG@10: 0.0426
- HR@20: 0.1531
- NDCG@20: 0.0575
- MRR: 0.0382

相对 `id_only`，`semantic_mid` 的提升为：

- HR@10: +0.0100
- NDCG@10: +0.0039
- HR@20: +0.0098
- NDCG@20: +0.0038
- MRR: +0.0019

### 4. 跨评估口径结论

目前可以比较明确地下结论：

- 在 filtered full-ranking 下，语义分支优于纯 ID baseline
- 在 unfiltered full-ranking 下，语义分支同样优于纯 ID baseline

也就是说，这个提升不是只在某一种评估口径下成立。

## 目前结论

- 这个项目本质上还是“在 SASRec 上做语义增强”
- VQ 已经从塌陷状态修到可用状态
- 当前最好用、最稳的配置是 `ablation_semantic_mid`
- 评论语义和商品语义表示对推荐是有增益的
- 但增益幅度还不算特别大，后面仍然可以继续挖性能

## 推荐复现命令

### 1. 训练 VQ

```powershell
python -m src.train_vq --config configs/vq.yaml
```

### 2. 训练推荐模型

```powershell
python -m src.train_rec --config configs/ablation_id_only.yaml
python -m src.train_rec --config configs/ablation_semantic_weak.yaml
python -m src.train_rec --config configs/ablation_semantic_mid.yaml
python -m src.train_rec --config configs/ablation_semantic_full.yaml
```

### 3. 训练默认语义模型

```powershell
python -m src.train_rec --config configs/beauty.yaml
```

## 评估命令

### filtered full-ranking

这是当前更推荐使用的评估协议。

```powershell
python -m src.evaluate --config configs/ablation_id_only.yaml --split test --eval_mode full
python -m src.evaluate --config configs/ablation_semantic_mid.yaml --split test --eval_mode full
```

### unfiltered full-ranking

这是更接近旧项目和参考代码的评估协议。

```powershell
python -m src.evaluate --config configs/ablation_id_only_unfiltered.yaml --split test --eval_mode full
python -m src.evaluate --config configs/ablation_semantic_mid_unfiltered.yaml --split test --eval_mode full
```

如果显存不够，可以把配置里的：

- `full_chunk_size: 512`

改小到：

- `256`
- `128`

如果想切回原来的慢速逐用户逻辑，可以设：

- `legacy_full_eval_loop: true`

## 当前保存下来的重要文件

- `outputs/vq/vq_model.pt`
- `outputs/ablation_id_only/best_model.pt`
- `outputs/ablation_semantic_mid/best_model.pt`
- `outputs/ablation_semantic_full/best_model.pt`
- `outputs/beauty/best_model.pt`

## 备注

- 当前目录名虽然还是 `beauty`，但实际跑的是 Office Products
- 如果后面看到 valid/test 差距较大，先确认当时使用的是 filtered 还是 unfiltered 评估
- 如果后面要继续提性能，优先考虑：
  - 更强的文本 embedding 模型
  - 连续语义对照，不经过 VQ
  - 更强的语义融合方式
