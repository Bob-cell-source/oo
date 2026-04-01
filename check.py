import torch
idx = torch.load("./outputs/vq/item_code_indices.pt")   # [num_items+1, F]
tok = torch.load("./outputs/vq/item_tokens.pt")         # [num_items+1, F, d]

print("="*60)
print("1. 检查padding")
print("="*60)
print("idx[0] (padding):", idx[0].tolist())
print("tok[0].abs().sum():", tok[0].abs().sum().item())

print("\n" + "="*60)
print("2. 检查前10个真实item的codes")
print("="*60)
idx1 = idx[1:]  # 去掉padding
for i in range(min(10, len(idx1))):
    print(f"Item {i+1}: {idx1[i].tolist()}")

print("\n" + "="*60)
print("3. 统计每个facet的unique codes")
print("="*60)
for f in range(idx1.shape[1]):
    unique = torch.unique(idx1[:, f])
    print(f"Facet {f}: {unique.numel()} unique codes")
    if unique.numel() <= 10:
        print(f"  具体: {unique.tolist()}")

print("\n" + "="*60)
print("4. 统计unique codeword组合")
print("="*60)
unique_rows = torch.unique(idx1, dim=0)
print(f"总共 {unique_rows.shape[0]} 种不同的codeword / {idx1.shape[0]} 个items")
if unique_rows.shape[0] == 1:
    print("⚠️ 所有item的codes完全相同！严重坍缩！")
    print(f"唯一的codeword: {unique_rows[0].tolist()}")
elif unique_rows.shape[0] < 10:
    print("⚠️ codes种类极少，严重坍缩！")
    for i, row in enumerate(unique_rows):
        count = (idx1 == row).all(dim=1).sum().item()
        print(f"  {i}: {row.tolist()} (出现{count}次)")
else:
    print(f"✓ 有一定多样性 ({unique_rows.shape[0]/idx1.shape[0]*100:.1f}%)")
import torch

idx = torch.load("./outputs/vq/item_code_indices.pt")  # 改成你的实际路径
print("shape:", idx.shape)

print("row0 (padding):", idx[0][:10])
print("row1:", idx[1][:10])
print("row200:", idx[200][:10])

# 看看除了padding以外到底有多少不同的码字组合
unique_rows = torch.unique(idx[1:], dim=0)
print("unique rows (exclude padding):", unique_rows.shape[0])

# 每个facet分别有多少种code被用到
for f in range(idx.shape[1]):
    print(f"facet {f} unique codes:", torch.unique(idx[1:, f]).numel())
