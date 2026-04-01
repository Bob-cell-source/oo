"""检查VQ编码结果"""
import torch
import json
import numpy as np

print("=" * 60)
print("Checking VQ Code Indices")
print("=" * 60)

# 加载code indices
indices_path = 'outputs/vq/item_code_indices.pt'
try:
    item_indices = torch.load(indices_path)
    print(f"✓ Loaded item_code_indices.pt")
    print(f"  Shape: {item_indices.shape}")  # 应该是 [num_items+1, F]
    
    # 跳过padding (index 0)
    item_indices = item_indices[1:]
    num_items, num_facets = item_indices.shape
    
    print(f"\n  Num items: {num_items}")
    print(f"  Num facets: {num_facets}")
    
    # 分析每个facet
    print("\n" + "-" * 60)
    print("Facet-wise Analysis:")
    print("-" * 60)
    
    all_same = True
    for f in range(num_facets):
        codes = item_indices[:, f].numpy()
        unique_codes = np.unique(codes)
        
        print(f"\nFacet {f}:")
        print(f"  Unique codes used: {len(unique_codes)} / 256")
        print(f"  Most common code: {np.bincount(codes).argmax()} (used {np.bincount(codes).max()} times)")
        print(f"  Distribution: min={codes.min()}, max={codes.max()}, mean={codes.mean():.2f}")
        
        # 检查是否所有item都用同一个code
        if len(unique_codes) == 1:
            print(f"  ⚠️  WARNING: All items map to the same code ({unique_codes[0]})!")
        else:
            all_same = False
            print(f"  ✓ Codes are diverse")
    
    # 整体分析
    print("\n" + "-" * 60)
    print("Overall Analysis:")
    print("-" * 60)
    
    if all_same:
        print("❌ PROBLEM: All facets map all items to single codes!")
        print("   This means VQ training failed to learn diverse representations.")
    else:
        # 检查每个item的code组合是否唯一
        codes_tuples = [tuple(item_indices[i].tolist()) for i in range(num_items)]
        unique_combinations = len(set(codes_tuples))
        print(f"Unique code combinations: {unique_combinations} / {num_items}")
        
        if unique_combinations < num_items * 0.1:
            print(f"⚠️  WARNING: Very few unique combinations ({unique_combinations}/{num_items})")
            print("   Items are being encoded to very similar codes")
        elif unique_combinations < num_items * 0.5:
            print(f"⚠️  Low diversity: {unique_combinations}/{num_items} unique combinations")
        else:
            print(f"✓ Good diversity: {unique_combinations}/{num_items} unique combinations")
    
    # 显示前几个item的codes
    print("\n" + "-" * 60)
    print("Sample codes (first 10 items):")
    print("-" * 60)
    for i in range(min(10, num_items)):
        codes_str = ", ".join([str(item_indices[i, f].item()) for f in range(num_facets)])
        print(f"  Item {i+1}: [{codes_str}]")
    
except FileNotFoundError:
    print(f"❌ File not found: {indices_path}")
    print("   Please run VQ training first:")
    print("   python -m src.train_vq --config configs/vq.yaml")
except Exception as e:
    print(f"❌ Error loading file: {e}")
    import traceback
    traceback.print_exc()

# 检查统计文件
print("\n" + "=" * 60)
print("Checking Codebook Stats")
print("=" * 60)

stats_path = 'outputs/vq/codebook_stats.json'
try:
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    
    print(f"✓ Loaded {stats_path}")
    print(f"\nAverage usage rate: {stats.get('avg_usage', 0):.2%}")
    print(f"Average entropy: {stats.get('avg_entropy', 0):.2f}")
    print(f"Average max ratio: {stats.get('avg_max_ratio', 0):.2%}")
    
    if stats.get('avg_usage', 0) < 0.1:
        print("\n⚠️  WARNING: Very low codebook usage (<10%)!")
        print("   Most codes are not being used.")
    
    if stats.get('avg_max_ratio', 0) > 0.5:
        print("\n⚠️  WARNING: One code dominates (>50% usage)!")
        print("   The codebook is not well distributed.")
    
except FileNotFoundError:
    print(f"File not found: {stats_path}")
except Exception as e:
    print(f"Error: {e}")
