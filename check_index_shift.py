"""检查是下标错位还是真的坍缩"""
import torch

print("="*70)
print("检查 1: 是否下标错位/取到padding")
print("="*70)

idx = torch.load("outputs/vq/item_code_indices.pt")
print(f"shape: {idx.shape}")

print(f"\nrow0 (padding): {idx[0].tolist()}")
print(f"row1: {idx[1].tolist()}")
if idx.shape[0] > 200:
    print(f"row200: {idx[200].tolist()}")
if idx.shape[0] > 500:
    print(f"row500: {idx[500].tolist()}")

print("\n" + "="*70)
print("检查 2: 排除padding后的unique情况")
print("="*70)

# 看看除了padding以外到底有多少不同的码字组合
unique_rows = torch.unique(idx[1:], dim=0)
print(f"unique rows (exclude padding): {unique_rows.shape[0]} / {idx.shape[0]-1} items")

if unique_rows.shape[0] == 1:
    print("\n⚠️⚠️⚠️ 所有真实item的codes完全相同！")
    print(f"唯一的codeword: {unique_rows[0].tolist()}")
    print("\n这是VQ坍缩！需要重新训练！")
elif unique_rows.shape[0] < 10:
    print(f"\n⚠️ codes种类极少（{unique_rows.shape[0]}种），严重坍缩！")
    for i in range(unique_rows.shape[0]):
        count = (idx[1:] == unique_rows[i]).all(dim=1).sum().item()
        pct = count / (idx.shape[0]-1) * 100
        print(f"  Codeword {i}: {unique_rows[i].tolist()} (出现{count}次, {pct:.1f}%)")
elif unique_rows.shape[0] < idx.shape[0] * 0.1:
    print(f"\n⚠️ codes种类偏少 ({unique_rows.shape[0]/idx.shape[0]*100:.1f}%)")
else:
    print(f"\n✓ codes有较好多样性 ({unique_rows.shape[0]/idx.shape[0]*100:.1f}%)")

print("\n" + "="*70)
print("检查 3: 每个facet的unique codes")
print("="*70)

# 每个facet分别有多少种code被用到
for f in range(idx.shape[1]):
    unique_f = torch.unique(idx[1:, f])
    print(f"facet {f}: {unique_f.numel()}/{256} unique codes used")
    if unique_f.numel() == 1:
        print(f"  ⚠️ 只用了1个code: {unique_f.item()}")
    elif unique_f.numel() <= 5:
        print(f"  ⚠️ 只用了少数codes: {unique_f.tolist()}")

print("\n" + "="*70)
print("诊断结论")
print("="*70)

if unique_rows.shape[0] == 1:
    print("【结论】VQ训练完全坍缩，所有item编码为同一个codeword")
    print("【原因】可能是：")
    print("  1. Encoder输出都一样（encoder没学到东西）")
    print("  2. Codebook初始化scale不对（与normalized encoder输出不匹配）")
    print("  3. EMA更新导致码本收敛到同一点")
    print("\n【解决方案】")
    print("  → 我已经修改了vq.py使用cosine距离和dead code处理")
    print("  → 运行: python -m src.train_vq --config configs/vq.yaml 重新训练")
elif unique_rows.shape[0] > idx.shape[0] * 0.5:
    print("【结论】VQ训练正常，codes有良好多样性")
    print("【如果下游仍看到'codes都一样'】")
    print("  → 检查你的item_id是否从1开始（不是0开始）")
    print("  → item_code_indices[0]是padding，真实item从索引1开始")
else:
    print("【结论】VQ有一定多样性但可能还需优化")
    print("  → 建议重新训练以获得更好的码本利用率")
