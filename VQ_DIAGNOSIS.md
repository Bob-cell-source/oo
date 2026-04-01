# VQ码本坍缩问题诊断和修复方案

## 问题现象
所有item经过VQ编码后得到相同的codeword

## 可能原因（按概率排序）

### A. 下标错位问题（最可能）⭐⭐⭐
**症状**：数据item_id是0-based，但item_code_indices是1-based

**原因**：
- train_vq.py训练时跳过padding：`item_embeddings = item_embeddings[1:]`
- 保存时又加回padding：`padded_indices[1:] = item_indices`
- 结果：真实item的codes存在idx[1:]，idx[0]全是0（padding）
- 如果下游使用0-based的item_id直接索引，会频繁取到idx[0]

**诊断方法**：
```bash
python check_index_shift.py
python check_data_alignment.py
```

**预期结果**：
- 如果 `unique rows (exclude padding)` 很多（>100），说明VQ本身正常
- 如果数据中item_id范围是 1~N，则匹配正确
- 如果数据中item_id范围是 0~N-1，则有下标错位问题

**修复方案**：
无需修复VQ，确保下游使用时：
- item_id从1开始，或
- 使用item_code_indices时对0-based的id加1

---

### B. VQ训练坍缩（次可能）⭐⭐
**症状**：VQ训练确实失败，所有item编码为同一个code

**原因**：
1. Encoder输出normalize但codebook初始化scale太大
2. 使用欧氏距离+EMA导致某个code主导
3. 没有dead code处理机制

**诊断方法**：
```bash
python check_index_shift.py
# 查看 "unique rows (exclude padding)"
# 如果只有1个，确认是坍缩
```

查看训练stats：
```bash
cat outputs/vq/stats/codebook_stats_epoch*.json
# 看 max_ratio 是否 > 0.9
```

**修复方案**（已实施✓）：
1. ✅ 使用cosine距离（normalize codebook和encoder输出）
2. ✅ 添加dead codes重置机制（usage < 1%时重置）
3. ✅ 降低EMA decay：0.99 -> 0.95
4. ✅ 增加训练epochs：10 -> 50

重新训练：
```bash
python -m src.train_vq --config configs/vq.yaml
```

---

## 诊断流程

### 步骤1：检查是否下标错位
```bash
python check_index_shift.py
```

**如果看到**：
- `unique rows: 1 / N` → 是VQ坍缩，跳到步骤2
- `unique rows: >100 / N` → VQ正常，是下标问题

### 步骤2：检查数据对齐
```bash
python check_data_alignment.py
```

**如果看到**：
- 数据item_id: 1~N，codes索引: 0~N → ✓ 对齐正确
- 数据item_id: 0~N-1，codes索引: 0~N → ✗ 下标错位

### 步骤3：如果确认VQ坍缩
```bash
# 查看训练统计
ls outputs/vq/stats/

# 重新训练（已修复）
python -m src.train_vq --config configs/vq.yaml
```

---

## 已实施的修复

### 文件: src/models/vq.py
1. **Cosine距离**（line 75-80）
   ```python
   z_norm = F.normalize(z, p=2, dim=-1)
   codebook_norm = F.normalize(self.codebook.weight, p=2, dim=-1)
   similarity = z_norm @ codebook_norm.t()
   indices = similarity.argmax(dim=1)
   ```

2. **Dead codes重置**（line 110-118）
   ```python
   usage_ratio = ema_cluster_size / ema_cluster_size.sum()
   dead_codes = (usage_ratio < 0.01).nonzero()
   if len(dead_codes) > 0:
       # 用随机样本重置
       self.codebook.weight[dead_codes] = z[random_indices]
   ```

3. **移除encoder过早normalize**（line 175）
   - 让VectorQuantizer内部统一处理normalize

### 文件: configs/vq.yaml
- `ema_decay: 0.95` (降低，让码本更快适应)
- `epochs: 50` (增加训练)
- `lr: 0.003`
- `batch_size: 128`

---

## 测试修复效果

### 测试未训练的模型
```bash
python test_vq_fix.py
```
期望看到随机初始化的模型也能产生多样的codes

### 重新训练
```bash
python -m src.train_vq --config configs/vq.yaml
```

### 验证结果
```bash
python check_index_shift.py
```
期望看到：
- `unique rows: >500 / 2420` (>20%)
- 每个facet unique codes >50

---

## 如果仍有问题

### 选项1：关闭EMA
编辑 configs/vq.yaml：
```yaml
use_ema: false
```

### 选项2：更激进的参数
```yaml
ema_decay: 0.9  # 更低
codebook_size: 512  # 更大
lr: 0.005  # 更高
```

### 选项3：检查encoder输出
```bash
python diagnose_vq.py
```
查看encoder输出是否真的不同
