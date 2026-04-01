"""检查原始item embeddings的质量"""
import torch
import torch.nn.functional as F
import json

print("="*70)
print("检查原始Item Embeddings质量")
print("="*70)

# 加载embeddings
item_emb = torch.load('data/processed/beauty/item_emb.pt')
print(f"Shape: {item_emb.shape}")
print(f"  (包含padding: {item_emb.shape[0]} items)")

# 去掉padding
item_emb_no_pad = item_emb[1:]
print(f"\n去掉padding后: {item_emb_no_pad.shape}")

# 基本统计
print(f"\n【基本统计】")
print(f"  Mean: {item_emb_no_pad.mean():.6f}")
print(f"  Std: {item_emb_no_pad.std():.6f}")
print(f"  Min: {item_emb_no_pad.min():.6f}")
print(f"  Max: {item_emb_no_pad.max():.6f}")

# 检查是否normalized
norms = torch.norm(item_emb_no_pad, p=2, dim=-1)
print(f"\n【L2 Norm】")
print(f"  Mean: {norms.mean():.6f}")
print(f"  Std: {norms.std():.6f}")
print(f"  Min: {norms.min():.6f}")
print(f"  Max: {norms.max():.6f}")

if norms.std() < 0.01:
    print("  ✓ Embeddings are normalized (L2 norm ≈ 1)")
else:
    print("  ⚠ Embeddings are NOT normalized")

# 采样检查距离分布
sample_size = min(500, len(item_emb_no_pad))
sample_idx = torch.randperm(len(item_emb_no_pad))[:sample_size]
sample_emb = item_emb_no_pad[sample_idx]

print(f"\n【距离分布】(采样{sample_size}个items)")
dists = torch.cdist(sample_emb, sample_emb, p=2)
dists_no_diag = dists[torch.triu(torch.ones_like(dists), diagonal=1) == 1]

print(f"  欧氏距离:")
print(f"    Mean: {dists_no_diag.mean():.4f}")
print(f"    Std: {dists_no_diag.std():.4f}")
print(f"    Min: {dists_no_diag.min():.4f}")
print(f"    Max: {dists_no_diag.max():.4f}")
print(f"    25%: {torch.quantile(dists_no_diag, 0.25):.4f}")
print(f"    50%: {torch.quantile(dists_no_diag, 0.50):.4f}")
print(f"    75%: {torch.quantile(dists_no_diag, 0.75):.4f}")

# 余弦相似度
sample_emb_norm = F.normalize(sample_emb, p=2, dim=-1)
cosine_sim = sample_emb_norm @ sample_emb_norm.t()
cosine_sim_no_diag = cosine_sim[torch.triu(torch.ones_like(cosine_sim), diagonal=1) == 1]

print(f"\n  余弦相似度:")
print(f"    Mean: {cosine_sim_no_diag.mean():.4f}")
print(f"    Std: {cosine_sim_no_diag.std():.4f}")
print(f"    Min: {cosine_sim_no_diag.min():.4f}")
print(f"    Max: {cosine_sim_no_diag.max():.4f}")

# 检查最相似和最不相似的pairs
with open('data/processed/beauty/item_texts.json', 'r', encoding='utf-8') as f:
    item_texts = json.load(f)

print(f"\n【最相似的5对items】")
flat_idx = torch.triu_indices(len(sample_emb), len(sample_emb), offset=1)
flat_sim = cosine_sim[flat_idx[0], flat_idx[1]]
top5_idx = flat_sim.topk(5).indices

for i in top5_idx:
    idx1, idx2 = flat_idx[0][i].item(), flat_idx[1][i].item()
    real_idx1 = sample_idx[idx1].item() + 1  # +1因为item_texts是1-based
    real_idx2 = sample_idx[idx2].item() + 1
    sim = flat_sim[i].item()
    
    text1 = item_texts.get(str(real_idx1), "N/A")[:80]
    text2 = item_texts.get(str(real_idx2), "N/A")[:80]
    
    print(f"\n  相似度={sim:.4f}")
    print(f"    Item {real_idx1}: {text1}...")
    print(f"    Item {real_idx2}: {text2}...")

print(f"\n【最不相似的5对items】")
bottom5_idx = flat_sim.topk(5, largest=False).indices

for i in bottom5_idx:
    idx1, idx2 = flat_idx[0][i].item(), flat_idx[1][i].item()
    real_idx1 = sample_idx[idx1].item() + 1
    real_idx2 = sample_idx[idx2].item() + 1
    sim = flat_sim[i].item()
    
    text1 = item_texts.get(str(real_idx1), "N/A")[:80]
    text2 = item_texts.get(str(real_idx2), "N/A")[:80]
    
    print(f"\n  相似度={sim:.4f}")
    print(f"    Item {real_idx1}: {text1}...")
    print(f"    Item {real_idx2}: {text2}...")

print("\n" + "="*70)
print("【诊断结论】")
print("="*70)
print("对于normalized embeddings (L2 norm=1):")
print("  - 余弦相似度 > 0.7 → 非常相似（可能是重复或同类产品）")
print("  - 余弦相似度 0.3-0.7 → 中等相似（同品类）")
print("  - 余弦相似度 < 0.3 → 差异较大（不同品类）")
print("\n如果平均相似度 > 0.5，说明美妆产品描述确实比较相似")
print("这是正常的，因为都是美妆品类下的产品")
