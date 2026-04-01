"""检查数据集中item_id的范围和对齐"""
import torch

print("="*70)
print("检查数据集中的item_id范围")
print("="*70)

# 加载训练数据
train = torch.load('data/processed/beauty/train.pt')
print(f"\nTrain data keys: {train.keys()}")
print(f"Train history_seqs shape: {train['history_seqs'].shape}")
print(f"Train target_items shape: {train['target_items'].shape}")

# 检查item_id范围
all_items = torch.cat([
    train['history_seqs'].flatten(),
    train['target_items'].flatten()
])
all_items = all_items[all_items > 0]  # 去除padding

print(f"\nItem ID 统计:")
print(f"  Min: {all_items.min().item()}")
print(f"  Max: {all_items.max().item()}")
print(f"  Unique items: {torch.unique(all_items).numel()}")

# 检查item_code_indices
idx = torch.load("outputs/vq/item_code_indices.pt")
print(f"\nitem_code_indices shape: {idx.shape}")
print(f"  -> 支持的item_id范围: 0 到 {idx.shape[0]-1}")
print(f"  -> idx[0] (padding): {idx[0].tolist()}")

# 检查是否匹配
max_item_id = all_items.max().item()
if max_item_id >= idx.shape[0]:
    print(f"\n⚠️ 警告：数据中最大item_id ({max_item_id}) >= item_code_indices长度 ({idx.shape[0]})")
    print("   会导致索引越界！")
elif max_item_id == idx.shape[0] - 1:
    print(f"\n✓ item_id范围与item_code_indices长度匹配")
    print(f"  数据使用的item_id范围: 1 到 {max_item_id}")
    print(f"  item_code_indices索引范围: 0 到 {idx.shape[0]-1}")
else:
    print(f"\n信息：item_code_indices可以覆盖所有数据中的item")
    print(f"  数据最大item_id: {max_item_id}")
    print(f"  item_code_indices长度: {idx.shape[0]}")

# 检查一些具体的item
print(f"\n随机检查5个真实item的codes:")
sample_ids = torch.unique(all_items)[torch.randperm(torch.unique(all_items).numel())[:5]]
for item_id in sample_ids:
    item_id = item_id.item()
    if item_id < idx.shape[0]:
        print(f"  Item {item_id}: {idx[item_id].tolist()}")
    else:
        print(f"  Item {item_id}: 超出范围！")
