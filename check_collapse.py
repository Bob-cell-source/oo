"""按照用户提示的两个方向诊断VQ问题"""
import torch
import json
import os

print("="*80)
print("1. 检查 item_code_indices 和 item_tokens 的 padding")
print("="*80)

idx = torch.load("outputs/vq/item_code_indices.pt")   # [num_items+1, F]
tok = torch.load("outputs/vq/item_tokens.pt")         # [num_items+1, F, d]

print(f"idx shape: {idx.shape}")
print(f"tok shape: {tok.shape}")

print(f"\nidx[0] (padding): {idx[0].tolist()}")
print(f"tok[0].abs().sum(): {tok[0].abs().sum().item():.6f}")

print(f"\n前10个item的codes:")
for i in range(1, 11):
    print(f"  Item {i}: {idx[i].tolist()}")

print("\n="*80)
print("2. 统计unique codes（排除padding）")
print("="*80)

idx1 = idx[1:]  # 去掉padding

for f in range(idx1.shape[1]):
    unique_codes = torch.unique(idx1[:, f])
    print(f"Facet {f}: unique codes = {unique_codes.numel()}/{idx.shape[0]-1}")
    print(f"  Used codes: {unique_codes.tolist()[:20]}{'...' if len(unique_codes) > 20 else ''}")

# 整行unique
rows = torch.unique(idx1, dim=0)
print(f"\nUnique codewords (完整的F个code组合): {rows.shape[0]}/{idx1.shape[0]}")
if rows.shape[0] <= 10:
    print("所有unique的codeword组合:")
    for i, row in enumerate(rows):
        print(f"  {i}: {row.tolist()}")

print("\n="*80)
print("3. 检查最新的 codebook_stats")
print("="*80)

stats_dir = "outputs/vq/stats"
if os.path.exists(stats_dir):
    stats_files = sorted([f for f in os.listdir(stats_dir) if f.startswith("codebook_stats")])
    if stats_files:
        latest = stats_files[-1]
        print(f"最新stats文件: {latest}")
        with open(os.path.join(stats_dir, latest), 'r') as f:
            stats = json.load(f)
        
        print("\n每个facet的坍缩指标:")
        for f in range(len(stats.get("per_facet_stats", []))):
            fstats = stats["per_facet_stats"][f]
            print(f"\nFacet {f}:")
            print(f"  usage: {fstats.get('usage', 0):.4f}")
            print(f"  entropy: {fstats.get('entropy', 0):.4f}")
            print(f"  max_ratio: {fstats.get('max_ratio', 0):.4f}")
            if fstats.get('max_ratio', 0) > 0.9:
                print(f"  ⚠️ 严重坍缩！{fstats.get('max_ratio', 0)*100:.1f}% 落在同一个code")
    else:
        print("没有找到codebook_stats文件")
else:
    print(f"Stats目录不存在: {stats_dir}")

print("\n="*80)
print("4. 检查encoder输出多样性")
print("="*80)

# 加载模型和embeddings
item_emb = torch.load('data/processed/beauty/item_emb.pt')[1:][:100]
model = torch.load('outputs/vq/checkpoints/best_model.pt', map_location='cpu')
model.eval()

with torch.no_grad():
    z = model.encoder(item_emb)  # [100, F, d]
    print(f"Encoder output shape: {z.shape}")
    
    # 检查第一个facet
    facet0 = z[:, 0, :]
    
    print(f"\n前5个item在Facet 0的编码 (前8维):")
    for i in range(5):
        vals = facet0[i, :8].tolist()
        print(f"  Item {i}: [{', '.join([f'{v:.4f}' for v in vals])}]")
    
    # 检查是否完全相同
    max_diff = (facet0[1:] - facet0[0]).abs().max().item()
    print(f"\nEncoder输出与第一个item的最大差异: {max_diff:.8f}")
    
    if max_diff < 1e-6:
        print("⚠️ ENCODER输出完全相同！问题在encoder没学到东西！")
    else:
        # 计算encoder输出的距离到codebook
        codebook_f0 = model.quantizers[0].codebook.weight  # [M, d]
        
        print(f"\nFacet 0 codebook shape: {codebook_f0.shape}")
        print(f"Codebook统计: mean={codebook_f0.mean():.4f}, std={codebook_f0.std():.4f}")
        print(f"Encoder输出统计: mean={facet0.mean():.4f}, std={facet0.std():.4f}")
        
        # 计算距离（复现量化过程）
        distances = (
            facet0.pow(2).sum(dim=1, keepdim=True)
            - 2 * facet0 @ codebook_f0.t()
            + codebook_f0.pow(2).sum(dim=1)
        )  # [100, M]
        
        indices_f0 = distances.argmin(dim=1)
        print(f"\nFacet 0 量化到的code indices (前20个item):")
        print(f"  {indices_f0[:20].tolist()}")
        print(f"  Unique codes in这100个item: {torch.unique(indices_f0).numel()}")
        
        # 看最小距离分布
        min_dists = distances.min(dim=1)[0]
        print(f"\n最小距离分布: mean={min_dists.mean():.4f}, std={min_dists.std():.4f}")
        print(f"  min={min_dists.min():.4f}, max={min_dists.max():.4f}")

print("\n" + "="*80)
print("诊断总结")
print("="*80)
print("如果看到:")
print("  - 所有facet的unique codes都是1 → 完全坍缩")
print("  - max_ratio > 0.9 → 严重坍缩")
print("  - encoder输出max_diff < 1e-6 → encoder没学到东西")
print("  - 前10个item codes都一样 → 坍缩")
