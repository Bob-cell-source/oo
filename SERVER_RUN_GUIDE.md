# 服务器运行说明

本文档用于在服务器上运行当前实现的 `GSQ-BQFA` 推荐模型。

## 1. 本次需要重跑什么

当前建议只重跑推荐模型训练与评估，不需要重跑全部流水线。

可以直接复用的已有产物：

- `data/processed/beauty/review_emb.pt`
- `data/processed/beauty/review_meta.pt`
- `outputs/vq/item_tokens.pt`
- `data/processed/beauty/train.pt`
- `data/processed/beauty/valid.pt`
- `data/processed/beauty/test.pt`

因此本次只需要重新运行：

- `python -m src.train_rec --config configs/gsq_bqfa.yaml`
- `python -m src.evaluate --config configs/gsq_bqfa.yaml --split test --eval_mode full`

## 2. 需要上传到服务器的内容

至少上传以下内容：

- `src/`
- `configs/`
- `requirements.txt`
- `train_baseline.py`
- `eval_baseline.py`
- `README.md`
- `data/processed/beauty/`
- `outputs/vq/`

如果服务器上还没有原始代码仓库，最简单的方式是直接上传整个项目目录，但建议排除以下内容：

- `outputs/ablation_*`
- `outputs/beauty/`
- `__pycache__/`
- 本地日志文件

## 3. 服务器环境准备

建议使用单独的 Python 环境。

### 3.1 创建环境

如果服务器使用 conda：

```bash
conda create -n semantic_sasrec python=3.10 -y
conda activate semantic_sasrec
```

如果服务器使用 venv：

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3.2 安装依赖

先安装 PyTorch，再安装其余依赖。具体 CUDA 版本按服务器环境调整。

例如：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

如果服务器没有 GPU，就安装 CPU 版 PyTorch，并把配置中的 `device: "cuda"` 改成 `"cpu"`。

## 4. 训练前检查

进入项目根目录后，先确认下面这些文件存在：

```bash
ls configs/gsq_bqfa.yaml
ls data/processed/beauty/review_emb.pt
ls data/processed/beauty/review_meta.pt
ls data/processed/beauty/train.pt
ls data/processed/beauty/valid.pt
ls data/processed/beauty/test.pt
ls outputs/vq/item_tokens.pt
```

还可以先做一次语法检查：

```bash
python -m compileall src
```

## 5. 正式训练命令

### 5.1 训练 GSQ-BQFA

```bash
python -m src.train_rec --config configs/gsq_bqfa.yaml
```

默认输出目录：

```bash
outputs/gsq_bqfa/
```

关键输出包括：

- `outputs/gsq_bqfa/best_model.pt`
- `outputs/gsq_bqfa/final_results.json`
- `outputs/gsq_bqfa/rec_training_history.json`

### 5.2 测试集全量排序评估

```bash
python -m src.evaluate --config configs/gsq_bqfa.yaml --split test --eval_mode full
```

### 5.3 采样评估

```bash
python -m src.evaluate --config configs/gsq_bqfa.yaml --split test --eval_mode sampled
```

### 5.4 Rerank 评估

```bash
python -m src.evaluate --config configs/gsq_bqfa.yaml --split test --eval_mode rerank --topk 200
```

## 6. 建议的首轮对比实验

为了判断新模型是否有效，建议至少跑下面两组：

### 6.1 旧基线

```bash
python -m src.train_rec --config configs/ablation_semantic_mid.yaml
python -m src.evaluate --config configs/ablation_semantic_mid.yaml --split test --eval_mode full
```

### 6.2 新模型

```bash
python -m src.train_rec --config configs/gsq_bqfa.yaml
python -m src.evaluate --config configs/gsq_bqfa.yaml --split test --eval_mode full
```

优先比较以下指标：

- `HR@10`
- `NDCG@10`
- `HR@20`
- `NDCG@20`
- `MRR`

## 7. 当前版本的重要说明

### 7.1 当前没有真实的历史时间差建模

当前处理后的样本里没有保存每个历史位置的时间戳序列，因此这版 `GSQ-BQFA` 里没有使用真实的 `Δt_j`。

当前实现采用的是：

- 基于历史位置的 recency embedding
- 而不是真实时间差 embedding

这不会影响你先跑首轮实验，但需要明确：

- 这版属于可运行的首版
- 如果效果有提升，下一步值得改 `preprocess.py`
- 后续可以把 `history_timestamps` 一并写入 `train.pt / valid.pt / test.pt`

### 7.2 当前训练配置偏保守

为了先保证能跑通，`configs/gsq_bqfa.yaml` 使用了偏保守设置：

- `batch_size: 128`
- `lambda_fusion: 0.2`
- `use_learned_gate: true`
- `lambda_global: 0.02`
- `lambda_slot: 0.02`
- `full_chunk_size: 128`

如果服务器显存充足，可以进一步尝试：

- 把 `batch_size` 调回 `256`
- 把 `full_chunk_size` 提到 `256` 或 `512`

## 8. 常见问题

### 8.1 报错缺少 `torch`

说明当前环境没有正确安装 PyTorch，需要先安装对应 CUDA 版本的 PyTorch。

### 8.2 报错找不到 `item_tokens.pt`

说明服务器上没有上传 `outputs/vq/`，或者路径和配置不一致。

检查：

```bash
ls outputs/vq/item_tokens.pt
```

### 8.3 显存不足

优先修改配置：

- `training.batch_size`
- `evaluation.full_chunk_size`

### 8.4 训练很慢

优先检查：

- 是否真的在 GPU 上运行
- 配置里的 `device` 是否是 `"cuda"`
- `torch.cuda.is_available()` 是否为 `True`

## 9. 推荐执行顺序

建议按下面顺序进行：

1. 上传代码、处理后数据和 VQ 产物
2. 创建环境并安装依赖
3. 执行 `python -m compileall src`
4. 跑 `ablation_semantic_mid` 作为对照
5. 跑 `gsq_bqfa`
6. 比较 `final_results.json`
7. 如果新模型有效，再考虑加入真实时间戳建模
