"""测试新的VQ实现是否兼容"""
import torch
import sys
sys.path.insert(0, '.')

from vq_semanticid import ParallelMultiCodebookVQ

print("="*70)
print("测试新VQ实现的兼容性")
print("="*70)

# 创建模型
model = ParallelMultiCodebookVQ(
    input_dim=384,
    num_facets=4,
    codebook_size=256,
    code_dim=64,
    use_ema=True,
    ema_decay=0.95
)

print(f"✓ 模型创建成功")
print(f"  Num facets: {model.num_facets}")
print(f"  Codebook size: {model.codebook_size}")
print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

# 测试forward
batch_size = 10
x = torch.randn(batch_size, 384)

print(f"\n测试forward...")
x_recon, quantized, code_indices, losses = model(x)

print(f"✓ Forward成功")
print(f"  x_recon: {x_recon.shape}")
print(f"  quantized: {quantized.shape}")
print(f"  code_indices: {code_indices.shape}")
print(f"  losses: {list(losses.keys())}")

# 测试get_item_tokens
print(f"\n测试get_item_tokens...")
tokens, indices = model.get_item_tokens(x)
print(f"✓ get_item_tokens成功")
print(f"  tokens: {tokens.shape}")
print(f"  indices: {indices.shape}")

# 测试lookup_tokens
print(f"\n测试lookup_tokens...")
looked_up = model.lookup_tokens(indices)
print(f"✓ lookup_tokens成功")
print(f"  looked_up: {looked_up.shape}")

# 测试get_codebook_usage_stats
print(f"\n测试get_codebook_usage_stats...")
# 生成更多样本
x_large = torch.randn(100, 384)
_, _, indices_large, _ = model(x_large)
stats = model.get_codebook_usage_stats(indices_large)
print(f"✓ get_codebook_usage_stats成功")
print(f"  avg_usage: {stats['avg_usage']:.4f}")
print(f"  avg_entropy: {stats['avg_entropy']:.4f}")

# 检查encoder输出多样性
print(f"\n检查encoder输出多样性...")
model.eval()
with torch.no_grad():
    z = model.encoder(x_large)
    z = z.view(100, model.num_facets, model.code_dim)
    
    # 检查第一个facet
    facet0 = z[:, 0, :]
    dists = torch.cdist(facet0, facet0, p=2)
    dists_no_diag = dists[torch.triu(torch.ones_like(dists), diagonal=1) == 1]
    
    print(f"✓ Encoder输出距离: mean={dists_no_diag.mean():.4f}, std={dists_no_diag.std():.4f}")

print("\n" + "="*70)
print("✓ 所有测试通过！新实现与train_vq.py兼容")
print("="*70)
