"""
Stage 0: 离线文本向量构建

使用冻结的SentenceTransformer编码:
1. Item文本 -> item_emb.pt
2. 评论文本 -> review_emb.pt

用法:
python -m src.build_embeddings --config configs/beauty.yaml
"""
import os
import json
import argparse
from typing import List, Dict
import numpy as np
import torch
from tqdm import tqdm
import yaml


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def batch_encode(
    texts: List[str],
    model,
    batch_size: int = 64,
    max_length: int = 256,
    show_progress: bool = True
) -> np.ndarray:
    """
    批量编码文本
    
    Args:
        texts: 文本列表
        model: SentenceTransformer模型
        batch_size: 批大小
        max_length: 最大文本长度
        show_progress: 是否显示进度
    
    Returns:
        [num_texts, dim] embedding数组
    """
    all_embeddings = []
    
    iterator = range(0, len(texts), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="Encoding", total=(len(texts) + batch_size - 1) // batch_size)
    
    for i in iterator:
        batch_texts = texts[i:i + batch_size]
        
        # 截断过长文本
        batch_texts = [t[:max_length * 4] if len(t) > max_length * 4 else t for t in batch_texts]
        
        with torch.no_grad():
            embeddings = model.encode(
                batch_texts,
                convert_to_numpy=True,
                show_progress_bar=False
            )
        
        all_embeddings.append(embeddings)
    
    return np.vstack(all_embeddings)


def build_item_embeddings(
    data_dir: str,
    output_dir: str,
    model_name: str,
    batch_size: int = 64,
    max_length: int = 256,
    device: str = "cuda"
):
    """
    构建item文本embedding
    
    Args:
        data_dir: 处理后数据目录
        output_dir: 输出目录
        model_name: SentenceTransformer模型名
        batch_size: 批大小
        max_length: 最大文本长度
        device: 设备
    """
    print("Building item embeddings...")
    
    # 加载item文本
    item_texts_path = os.path.join(data_dir, 'item_texts.json')
    with open(item_texts_path, 'r', encoding='utf-8') as f:
        item_texts = json.load(f)
    
    # 加载统计信息
    stats_path = os.path.join(data_dir, 'stats.json')
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    
    num_items = stats['num_items']
    
    # 加载模型
    print(f"Loading model: {model_name}")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name, device=device)
    except Exception as e:
        print(f"Failed to load SentenceTransformer: {e}")
        print("Using random embeddings instead...")
        
        # 使用随机embedding作为fallback
        emb_dim = 384
        item_embeddings = np.random.randn(num_items + 1, emb_dim).astype(np.float32)
        item_embeddings[0] = 0  # padding
        
        os.makedirs(output_dir, exist_ok=True)
        torch.save(torch.from_numpy(item_embeddings), os.path.join(output_dir, 'item_emb.pt'))
        print(f"Saved random item embeddings: {item_embeddings.shape}")
        return emb_dim
    
    # 按顺序获取item文本 (item_id从1开始)
    texts = []
    for i in range(1, num_items + 1):
        text = item_texts.get(str(i), item_texts.get(i, f"Item {i}"))
        texts.append(text)
    
    print(f"Prepared {len(texts)} item texts for encoding")
    print(f"Sample text (item 1): {texts[0][:100]}...")
    
    # 编码
    print("Starting encoding...")
    embeddings = batch_encode(texts, model, batch_size, max_length)
    
    print(f"✓ Encoding complete: {embeddings.shape}")
    print(f"Embeddings stats: min={embeddings.min():.4f}, max={embeddings.max():.4f}, mean={embeddings.mean():.4f}, std={embeddings.std():.4f}")
    
    # 检查是否全0
    if embeddings.sum() == 0:
        print("⚠️  WARNING: All embeddings are ZERO! This should not happen.")
    
    # 添加padding位置 (index 0)
    emb_dim = embeddings.shape[1]
    padded_embeddings = np.zeros((num_items + 1, emb_dim), dtype=np.float32)
    padded_embeddings[1:] = embeddings
    
    # 保存
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'item_emb.pt')
    torch.save(torch.from_numpy(padded_embeddings), output_path)
    
    print(f"✓ Saved item embeddings to {output_path}")
    print(f"  Shape: {padded_embeddings.shape}")
    print(f"  Non-padding mean: {padded_embeddings[1:].mean():.4f}, std: {padded_embeddings[1:].std():.4f}")
    
    return emb_dim


def build_review_embeddings(
    data_dir: str,
    output_dir: str,
    model_name: str,
    batch_size: int = 64,
    max_length: int = 256,
    device: str = "cuda"
):
    """
    构建评论文本embedding
    
    Args:
        data_dir: 处理后数据目录
        output_dir: 输出目录
        model_name: SentenceTransformer模型名
        batch_size: 批大小
        max_length: 最大文本长度
        device: 设备
    """
    print("Building review embeddings...")
    
    # 加载评论
    reviews_path = os.path.join(data_dir, 'reviews.json')
    with open(reviews_path, 'r', encoding='utf-8') as f:
        reviews = json.load(f)
    
    if len(reviews) == 0:
        print("No reviews found, skipping...")
        return
    
    # 加载模型
    print(f"Loading model: {model_name}")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name, device=device)
    except Exception as e:
        print(f"Failed to load SentenceTransformer: {e}")
        print("Using random embeddings instead...")
        
        emb_dim = 384
        review_embeddings = np.random.randn(len(reviews), emb_dim).astype(np.float32)
        
        os.makedirs(output_dir, exist_ok=True)
        torch.save(torch.from_numpy(review_embeddings), os.path.join(output_dir, 'review_emb.pt'))
        
        # 保存评论元信息
        review_meta = {
            'review_user': torch.tensor([r['user_id'] for r in reviews], dtype=torch.long),
            'review_item': torch.tensor([r['item_id'] for r in reviews], dtype=torch.long),
            'review_ts': torch.tensor([r['timestamp'] for r in reviews], dtype=torch.long)
        }
        torch.save(review_meta, os.path.join(output_dir, 'review_meta.pt'))
        
        print(f"Saved random review embeddings: {review_embeddings.shape}")
        return
    
    # 获取评论文本
    texts = [r['review_text'] for r in reviews]
    
    # 编码
    embeddings = batch_encode(texts, model, batch_size, max_length)
    
    # 保存embedding
    os.makedirs(output_dir, exist_ok=True)
    torch.save(torch.from_numpy(embeddings.astype(np.float32)), os.path.join(output_dir, 'review_emb.pt'))
    
    # 保存评论元信息
    review_meta = {
        'review_user': torch.tensor([r['user_id'] for r in reviews], dtype=torch.long),
        'review_item': torch.tensor([r['item_id'] for r in reviews], dtype=torch.long),
        'review_ts': torch.tensor([r['timestamp'] for r in reviews], dtype=torch.long)
    }
    torch.save(review_meta, os.path.join(output_dir, 'review_meta.pt'))
    
    print(f"Saved review embeddings: {embeddings.shape}")
    print(f"Saved review metadata")


def main():
    parser = argparse.ArgumentParser(description="Build text embeddings")
    parser.add_argument('--config', type=str, default='configs/beauty.yaml', help='Config file path')
    parser.add_argument('--items-only', action='store_true', help='Only build item embeddings')
    parser.add_argument('--reviews-only', action='store_true', help='Only build review embeddings')
    args = parser.parse_args()
    
    config = load_config(args.config)
    data_config = config.get('data', {})
    emb_config = config.get('embedding', {})
    
    data_dir = data_config.get('processed_dir', 'data/processed/beauty')
    output_dir = data_dir  # 输出到同一目录
    
    model_name = emb_config.get('model_name', 'sentence-transformers/all-MiniLM-L6-v2')
    batch_size = emb_config.get('batch_size', 64)
    max_length = emb_config.get('max_text_length', 256)
    device = emb_config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Using device: {device}")
    print(f"Model: {model_name}")
    
    if not args.reviews_only:
        emb_dim = build_item_embeddings(
            data_dir, output_dir, model_name, batch_size, max_length, device
        )
        
        # 更新配置中的embedding维度
        print(f"Embedding dimension: {emb_dim}")
    
    if not args.items_only:
        build_review_embeddings(
            data_dir, output_dir, model_name, batch_size, max_length, device
        )
    
    print("Done!")


if __name__ == '__main__':
    main()
