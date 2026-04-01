"""诊断VQ模型为什么所有item编码结果都一样"""
import torch
import torch.nn.functional as F
import numpy as np
from src.models.vq import ParallelMultiCodebookVQ

print("加载数据和模型...")
item_emb = torch.load('data/processed/beauty/item_emb.pt')[1:]  # 跳过padding
vq_model = torch.load('outputs/vq/checkpoints/best_model.pt', map_location='cpu')
vq_model.eval()

print(f"Item embeddings: {item_emb.shape}")
print(f"Model: {vq_model}")

# 随机采样一些item
np.random.seed(42)
sample_indices = np.random.choice(len(item_emb), 10, replace=False)
sample_emb = item_emb[sample_indices]

print("\n" + "="*80)
print("1. 检查Encoder输出")
print("="*80)

with torch.no_grad():
    # 获取encoder输出（未量化）
    z = vq_model.encoder(sample_emb)  # [10, F, d]
    print(f"Encoder输出shape: {z.shape}")
    print(f"Encoder输出统计:")
    print(f"  Min: {z.min().item():.6f}")
    print(f"  Max: {z.max().item():.6f}")
    print(f"  Mean: {z.mean().item():.6f}")
    print(f"  Std: {z.std().item():.6f}")
    
    # 检查每个facet的encoder输出
    print(f"\n每个facet的第一个item的编码 (前10维):")
    for f in range(z.shape[1]):
        facet_vec = z[0, f, :10]
        print(f"  Facet {f}: [{', '.join([f'{v:.4f}' for v in facet_vec.numpy()])}...]")
    
    # 检查不同item在同一facet上的编码是否不同
    print(f"\n检查10个item在Facet 0上的编码差异:")
    facet0_encodings = z[:, 0, :]  # [10, d]
    for i in range(5):
        vec = facet0_encodings[i, :10]
        print(f"  Item {sample_indices[i]}: [{', '.join([f'{v:.4f}' for v in vec.numpy()])}...]")
    
    # 计算encoder输出之间的相似度
    print(f"\nEncoder输出的pairwise余弦相似度 (Facet 0):")
    sims = []
    for i in range(len(facet0_encodings)):
        for j in range(i+1, len(facet0_encodings)):
            sim = F.cosine_similarity(facet0_encodings[i:i+1], facet0_encodings[j:j+1])
            sims.append(sim.item())
    print(f"  Mean: {np.mean(sims):.6f}, Std: {np.std(sims):.6f}")
    print(f"  Min: {np.min(sims):.6f}, Max: {np.max(sims):.6f}")

print("\n" + "="*80)
print("2. 检查码本状态")
print("="*80)

for f, quantizer in enumerate(vq_model.quantizers):
    codebook = quantizer.codebook.weight  # [M, d]
    print(f"\nFacet {f} 码本:")
    print(f"  Shape: {codebook.shape}")
    print(f"  统计: Mean={codebook.mean().item():.6f}, Std={codebook.std().item():.6f}")
    
    # 检查码本向量之间的相似度
    cb_norm = F.normalize(codebook, p=2, dim=-1)
    sims = cb_norm @ cb_norm.t()
    sims_off_diag = sims[~torch.eye(sims.shape[0], dtype=bool)]
    print(f"  码本向量间余弦相似度: Mean={sims_off_diag.mean().item():.6f}, "
          f"Std={sims_off_diag.std().item():.6f}")
    
    # 显示前3个码本向量
    print(f"  前3个码本向量 (前10维):")
    for i in range(3):
        vec = codebook[i, :10]
        print(f"    Code {i}: [{', '.join([f'{v:.4f}' for v in vec.numpy()])}...]")

print("\n" + "="*80)
print("3. 检查量化过程")
print("="*80)

with torch.no_grad():
    # 对样本进行完整的前向传播
    x_recon, quantized, code_indices, losses = vq_model(sample_emb)
    
    print(f"Code indices shape: {code_indices.shape}")
    print(f"\n10个样本的code indices:")
    for i in range(len(code_indices)):
        codes = code_indices[i].tolist()
        print(f"  Item {sample_indices[i]}: {codes}")
    
    # 检查第一个facet的量化过程
    print(f"\nFacet 0 量化细节:")
    z_facet0 = z[:, 0, :]  # [10, d]
    codebook_facet0 = vq_model.quantizers[0].codebook.weight  # [M, d]
    
    # 计算距离
    distances = (
        z_facet0.pow(2).sum(dim=1, keepdim=True)
        - 2 * z_facet0 @ codebook_facet0.t()
        + codebook_facet0.pow(2).sum(dim=1)
    )  # [10, M]
    
    print(f"  距离矩阵shape: {distances.shape}")
    print(f"  距离统计: Mean={distances.mean():.4f}, Std={distances.std():.4f}")
    
    # 每个样本最小的5个距离
    print(f"\n  每个样本到码本的最小5个距离:")
    for i in range(5):
        top5_dists, top5_indices = distances[i].topk(5, largest=False)
        print(f"    Item {sample_indices[i]}: indices={top5_indices.tolist()}, "
              f"distances={[f'{d:.4f}' for d in top5_dists.tolist()]}")

print("\n" + "="*80)
print("4. 检查所有item的编码分布")
print("="*80)

with torch.no_grad():
    # 批量处理所有item
    batch_size = 256
    all_codes = []
    
    for i in range(0, len(item_emb), batch_size):
        batch = item_emb[i:i+batch_size]
        _, _, codes, _ = vq_model(batch)
        all_codes.append(codes)
    
    all_codes = torch.cat(all_codes, dim=0)  # [N, F]
    
    print(f"所有codes shape: {all_codes.shape}")
    
    # 统计每个facet的code分布
    for f in range(all_codes.shape[1]):
        facet_codes = all_codes[:, f]
        unique_codes = torch.unique(facet_codes)
        print(f"\nFacet {f}:")
        print(f"  使用的不同code数: {len(unique_codes)}/{vq_model.quantizers[f].num_codes}")
        
        # 统计最常用的codes
        code_counts = torch.bincount(facet_codes, minlength=vq_model.quantizers[f].num_codes)
        top5_counts, top5_codes = code_counts.topk(5)
        print(f"  最常用的5个codes:")
        for code, count in zip(top5_codes.tolist(), top5_counts.tolist()):
            pct = count / len(facet_codes) * 100
            print(f"    Code {code}: {count}次 ({pct:.2f}%)")

print("\n诊断完成!")
