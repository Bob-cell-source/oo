"""
简易版build_embeddings - 用于调试

直接运行测试embedding生成
"""
import torch
import json
import numpy as np

print("Step 1: Loading item texts...")
with open('data/processed/beauty/item_texts.json', 'r', encoding='utf-8') as f:
    item_texts = json.load(f)

print(f"Found {len(item_texts)} items")
print(f"Sample text (item 1): {item_texts.get('1', 'NOT FOUND')[:100]}...")

print("\nStep 2: Testing sentence-transformers...")
try:
    from sentence_transformers import SentenceTransformer
    
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    print("Model loaded!")
    
    # 测试单个编码
    test_text = item_texts.get('1', 'Test item')
    test_emb = model.encode([test_text], convert_to_numpy=True, show_progress_bar=False)
    print(f"Test embedding shape: {test_emb.shape}")
    print(f"Test embedding sum: {test_emb.sum():.4f}")
    
    if test_emb.sum() == 0:
        print("❌ ERROR: Test embedding is all zeros!")
    else:
        print("✓ Test embedding looks valid")
        
        # 编码前5个item
        print("\nStep 3: Encoding first 5 items...")
        texts = [item_texts.get(str(i), f"Item {i}") for i in range(1, 6)]
        embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        
        print(f"Embeddings shape: {embeddings.shape}")
        print(f"Mean: {embeddings.mean():.4f}, Std: {embeddings.std():.4f}")
        
        print("\n✓ All tests passed! Ready to build full embeddings.")
        print("\nRun: python -m src.build_embeddings --config configs/beauty.yaml")
        
except ImportError:
    print("❌ sentence-transformers not installed!")
    print("Install with: pip install sentence-transformers")
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
