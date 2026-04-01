"""随机打印10个item的embedding向量"""
import torch
import numpy as np

# 加载item embeddings
item_emb = torch.load('data/processed/beauty/item_emb.pt')
print(f"Item embeddings shape: {item_emb.shape}")
print(f"Dtype: {item_emb.dtype}\n")

# 跳过padding (index 0)
item_emb = item_emb[1:]
num_items = item_emb.shape[0]

# 随机选择10个item
np.random.seed(42)
random_indices = np.random.choice(num_items, size=10, replace=False)
random_indices = sorted(random_indices)

print("=" * 80)
print("Random 10 Item Embeddings (first 20 dimensions)")
print("=" * 80)

for idx in random_indices:
    emb = item_emb[idx]
    # 显示前20维
    emb_str = ", ".join([f"{v:.4f}" for v in emb[:20].tolist()])
    print(f"\nItem {idx+1}:")
    print(f"  [{emb_str}, ...]")
    print(f"  Sum: {emb.sum():.4f}, Mean: {emb.mean():.4f}, Std: {emb.std():.4f}")
    print(f"  Min: {emb.min():.4f}, Max: {emb.max():.4f}")

# 检查相似度
print("\n" + "=" * 80)
print("Pairwise Cosine Similarities (first 5 items)")
print("=" * 80)

selected_embs = item_emb[random_indices[:5]]
# 归一化
selected_embs_norm = selected_embs / (selected_embs.norm(dim=1, keepdim=True) + 1e-8)
# 计算相似度矩阵
sim_matrix = selected_embs_norm @ selected_embs_norm.t()

print("\n     ", end="")
for i in range(5):
    print(f"Item{random_indices[i]+1:4d} ", end="")
print()

for i in range(5):
    print(f"Item{random_indices[i]+1:4d}: ", end="")
    for j in range(5):
        print(f"{sim_matrix[i, j]:6.3f} ", end="")
    print()

# 检查是否所有向量都相同
print("\n" + "=" * 80)
print("Checking if all embeddings are identical")
print("=" * 80)

# 计算所有embedding与第一个的余弦相似度
first_emb = item_emb[0:1]
first_emb_norm = first_emb / (first_emb.norm() + 1e-8)
all_emb_norm = item_emb / (item_emb.norm(dim=1, keepdim=True) + 1e-8)
similarities = (all_emb_norm @ first_emb_norm.t()).squeeze()

print(f"Similarities with Item 1:")
print(f"  Min: {similarities.min():.6f}")
print(f"  Max: {similarities.max():.6f}")
print(f"  Mean: {similarities.mean():.6f}")
print(f"  Std: {similarities.std():.6f}")

if similarities.std() < 0.01:
    print("\n⚠️  WARNING: All embeddings are extremely similar (std < 0.01)!")
    print("   This explains why VQ encodes them to the same codes.")
else:
    print("\n✓ Embeddings have reasonable diversity.")

# 检查是否有全0的
zero_count = (item_emb.abs().sum(dim=1) < 1e-6).sum().item()
if zero_count > 0:
    print(f"\n⚠️  WARNING: {zero_count} items have near-zero embeddings!")
