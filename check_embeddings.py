"""检查embedding文件"""
import torch
import json
import os

# 检查item_emb.pt
print("=" * 60)
print("Checking item_emb.pt...")
print("=" * 60)

emb_path = 'data/processed/beauty/item_emb.pt'
if os.path.exists(emb_path):
    item_emb = torch.load(emb_path)
    print(f"Shape: {item_emb.shape}")
    print(f"Dtype: {item_emb.dtype}")
    print(f"Min: {item_emb.min():.6f}")
    print(f"Max: {item_emb.max():.6f}")
    print(f"Mean: {item_emb.mean():.6f}")
    print(f"Std: {item_emb.std():.6f}")
    print(f"\nPadding (index 0) sum: {item_emb[0].sum():.6f}")
    print(f"First 3 items (index 1-3):")
    for i in range(1, min(4, len(item_emb))):
        print(f"  Item {i}: sum={item_emb[i].sum():.6f}, mean={item_emb[i].mean():.6f}")
    
    # 检查是否全0
    if item_emb[1:].sum() == 0:
        print("\n⚠️  WARNING: All non-padding embeddings are ZERO!")
    else:
        print(f"\n✓ Embeddings look valid (non-zero)")
else:
    print(f"File not found: {emb_path}")

# 检查item_texts.json
print("\n" + "=" * 60)
print("Checking item_texts.json...")
print("=" * 60)

texts_path = 'data/processed/beauty/item_texts.json'
if os.path.exists(texts_path):
    with open(texts_path, 'r', encoding='utf-8') as f:
        item_texts = json.load(f)
    
    print(f"Total items: {len(item_texts)}")
    print(f"\nFirst 3 item texts:")
    for i in range(1, min(4, len(item_texts) + 1)):
        key = str(i)
        if key in item_texts:
            text = item_texts[key]
            print(f"  Item {i}: {text[:100]}...")
        else:
            print(f"  Item {i}: NOT FOUND")
else:
    print(f"File not found: {texts_path}")

# 测试sentence-transformers
print("\n" + "=" * 60)
print("Testing sentence-transformers...")
print("=" * 60)

try:
    from sentence_transformers import SentenceTransformer
    print("✓ sentence-transformers is installed")
    
    # 测试加载模型
    try:
        model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        print("✓ Model loaded successfully")
        
        # 测试编码
        test_texts = ["This is a test sentence.", "Another test."]
        embeddings = model.encode(test_texts, convert_to_numpy=True)
        print(f"✓ Test encoding successful: shape={embeddings.shape}")
        print(f"  Mean: {embeddings.mean():.6f}, Std: {embeddings.std():.6f}")
        
    except Exception as e:
        print(f"✗ Failed to load/use model: {e}")
        
except ImportError as e:
    print(f"✗ sentence-transformers not installed: {e}")
    print("  Please install: pip install sentence-transformers")
