"""测试修复后的VQ模型能否产生不同的codes"""
import torch
from src.models.vq import ParallelMultiCodebookVQ

print("创建VQ模型...")
model = ParallelMultiCodebookVQ(
    input_dim=384,
    num_facets=8,
    codebook_size=256,
    code_dim=64,
    use_ema=True,
    ema_decay=0.95
)

print("\n生成测试数据（不同的embeddings）...")
batch_size = 100
test_emb = torch.randn(batch_size, 384)

# 确保输入是不同的
print(f"输入embedding统计:")
print(f"  第1个item (前5维): {test_emb[0, :5].tolist()}")
print(f"  第2个item (前5维): {test_emb[1, :5].tolist()}")
print(f"  不同items的余弦相似度范围: [{(test_emb @ test_emb.t()).fill_diagonal_(0).min():.4f}, {(test_emb @ test_emb.t()).fill_diagonal_(0).max():.4f}]")

print("\n前向传播...")
model.eval()
with torch.no_grad():
    x_recon, quantized, code_indices, losses = model(test_emb)

print(f"\nCode indices shape: {code_indices.shape}")
print(f"前10个item的codes:")
for i in range(10):
    print(f"  Item {i}: {code_indices[i].tolist()}")

print(f"\n统计每个facet的unique codes:")
for f in range(code_indices.shape[1]):
    unique = torch.unique(code_indices[:, f])
    print(f"  Facet {f}: {len(unique)}/{model.quantizers[f].num_codes} unique codes used")
    if len(unique) <= 10:
        print(f"    具体codes: {unique.tolist()}")

# 检查整体unique
unique_rows = torch.unique(code_indices, dim=0)
print(f"\n总共{len(unique_rows)}种不同的codeword组合（batch size={batch_size}）")
if len(unique_rows) < 5:
    print("⚠️ 警告：codes仍然很少，可能需要训练！")
elif len(unique_rows) > batch_size * 0.5:
    print("✓ 好消息：codes有较好的多样性！")
else:
    print("→ codes有一定多样性，需要继续训练提升")
