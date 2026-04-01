"""快速诊断：检查encoder输出是否都一样"""
import torch
import torch.nn.functional as F

print("Loading...")
item_emb = torch.load('data/processed/beauty/item_emb.pt')[1:][:100]  # 只看前100个
model = torch.load('outputs/vq/checkpoints/best_model.pt', map_location='cpu')
model.eval()

print("Checking encoder output...")
with torch.no_grad():
    z = model.encoder(item_emb)  # [100, F, d]
    print(f"Encoder output shape: {z.shape}")
    
    # 检查第一个facet
    facet0 = z[:, 0, :]  # [100, d]
    
    # 显示前5个item的编码
    print("\nFirst 5 items, Facet 0, first 10 dims:")
    for i in range(5):
        print(f"  Item {i}: {facet0[i, :10].numpy()}")
    
    # 检查是否所有编码都一样
    first = facet0[0:1]  # [1, d]
    all_same = True
    for i in range(1, len(facet0)):
        if not torch.allclose(facet0[i], first[0], atol=1e-6):
            all_same = False
            break
    
    if all_same:
        print("\n*** 问题找到！所有encoder输出都一样！***")
        print("这说明encoder没有学到任何东西")
    else:
        # 计算相似度
        norms = F.normalize(facet0, p=2, dim=-1)
        sim_to_first = (norms @ norms[0]).abs()
        print(f"\nEncoder outputs are different")
        print(f"Cosine similarity to first item: mean={sim_to_first.mean():.4f}, std={sim_to_first.std():.4f}")
        
        # 检查量化结果
        _, _, codes, _ = model(item_emb)
        print(f"\nCode indices for first 10 items:")
        for i in range(10):
            print(f"  Item {i}: {codes[i].tolist()}")
        
        # 统计unique codes
        unique_per_facet = []
        for f in range(codes.shape[1]):
            unique_per_facet.append(len(torch.unique(codes[:, f])))
        print(f"\nUnique codes per facet: {unique_per_facet}")
