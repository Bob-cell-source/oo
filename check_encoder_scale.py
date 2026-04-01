"""检查encoder输出的scale和codebook初始化是否匹配"""
import torch
import numpy as np
from src.models.vq import ParallelMultiCodebookVQ

print("="*70)
print("检查Encoder输出和Codebook的scale")
print("="*70)

# 加载embeddings
item_emb = torch.load('data/processed/beauty/item_emb.pt')[1:][:100]
print(f"Item embeddings: {item_emb.shape}")

# 创建模型并加载权重
checkpoint = torch.load('outputs/vq/vq_model.pt', map_location='cpu')

# 从checkpoint中获取配置
if isinstance(checkpoint, dict) and 'config' in checkpoint:
    config = checkpoint['config']
    model = ParallelMultiCodebookVQ(
        input_dim=config.get('input_dim', 384),
        num_facets=config.get('num_facets', 4),
        codebook_size=config.get('codebook_size', 256),
        code_dim=config.get('code_dim', 64),
        encoder_hidden=config.get('encoder_hidden', [512, 512]),
        decoder_hidden=config.get('decoder_hidden', [512, 512]),
        commitment_weight=config.get('commitment_weight', 0.25),
        use_ema=config.get('use_ema', True),
        ema_decay=config.get('ema_decay', 0.95),
        dropout=config.get('dropout', 0.1)
    )
    model.load_state_dict(checkpoint['model_state_dict'])
else:
    # 如果是旧格式，使用默认配置
    model = ParallelMultiCodebookVQ(
        input_dim=384,
        num_facets=4,
        codebook_size=256,
        code_dim=64,
        use_ema=True,
        ema_decay=0.95
    )
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

model.eval()
print(f"Model loaded: {model.num_facets} facets, {model.codebook_size} codes per facet")

with torch.no_grad():
    # Encoder输出
    z = model.encoder(item_emb)  # [100, F, d]
    print(f"\n【Encoder输出】")
    print(f"  Shape: {z.shape}")
    print(f"  Mean: {z.mean().item():.6f}")
    print(f"  Std: {z.std().item():.6f}")
    print(f"  Min: {z.min().item():.6f}")
    print(f"  Max: {z.max().item():.6f}")
    print(f"  Norm per vector: {z.norm(dim=-1).mean().item():.6f}")
    
    # 检查不同items的差异
    facet0 = z[:, 0, :]
    print(f"\n【Facet 0的10个item】")
    for i in range(min(5, len(facet0))):
        print(f"  Item {i}: mean={facet0[i].mean():.4f}, std={facet0[i].std():.4f}, norm={facet0[i].norm():.4f}")
    
    # Pairwise距离
    dists = torch.cdist(facet0, facet0, p=2)
    print(f"\n【Encoder输出的pairwise距离】")
    print(f"  Mean distance: {dists[torch.triu_indices(len(dists), len(dists), offset=1)].mean():.6f}")
    print(f"  Min distance: {dists[dists>0].min():.6f}")
    print(f"  Max distance: {dists.max():.6f}")

# Codebook统计
print(f"\n【Codebook初始化】")
for f in range(model.num_facets):
    cb = model.quantizers[f].codebook.weight
    print(f"\nFacet {f}:")
    print(f"  Shape: {cb.shape}")
    print(f"  Mean: {cb.mean().item():.6f}")
    print(f"  Std: {cb.std().item():.6f}")
    print(f"  Norm per code: {cb.norm(dim=-1).mean().item():.6f}")
    
    # Codebook内部距离
    cb_dists = torch.cdist(cb, cb, p=2)
    print(f"  Pairwise distance: mean={cb_dists[torch.triu_indices(len(cb_dists), len(cb_dists), offset=1)].mean():.4f}")

print("\n" + "="*70)
print("【诊断】")
print("="*70)
print("如果看到:")
print("  1. Encoder输出norm << Codebook norm → scale不匹配，需要降低codebook初始化")
print("  2. Encoder输出的items距离很小 → Encoder没学到差异")
print("  3. Codebook内部距离很大 → 初始化太分散")
