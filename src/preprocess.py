"""
数据预处理脚本

功能:
1. 加载原始数据 (交互、元数据、评论)
2. 过滤正反馈 (rating >= min_rating)
3. K-core过滤
4. 按用户按时间排序
5. Leave-one-out划分
6. 生成训练样本 (包含时间戳对齐的评论索引)
7. 保存处理后的数据

用法:
python -m src.preprocess --config configs/beauty.yaml
"""
import os
import json
import argparse
import gzip
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Any
import numpy as np
import torch
from tqdm import tqdm
import yaml
import ast

def _np_converter(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Type {type(o)} not JSON serializable")

def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_amazon_data(data_dir: str, interactions_file: str, meta_file: str) -> Tuple[List, List, List]:
    """
    加载Amazon数据集
    
    支持多种格式: .json, .json.gz
    
    Returns:
        interactions: 交互列表
        meta: 元数据列表
        reviews: 评论列表 (从交互中提取)
    """
    interactions = []
    meta = []
    reviews = []
    
    # 加载交互/评论数据
    int_path = os.path.join(data_dir, interactions_file)
    print(f"Loading interactions from {int_path}")
    
    if int_path.endswith('.gz'):
        open_fn = gzip.open
    else:
        open_fn = open
    
    with open_fn(int_path, 'rt', encoding='utf-8') as f:
        for line in tqdm(f, desc="Loading interactions"):
            try:
                item = json.loads(line.strip())
                
                # 提取交互信息
                interaction = {
                    'user_id': item.get('reviewerID', item.get('user_id')),
                    'item_id': item.get('asin', item.get('item_id')),
                    'timestamp': item.get('unixReviewTime', item.get('timestamp', 0)),
                    'rating': item.get('overall', item.get('rating', 5.0))
                }
                
                if interaction['user_id'] and interaction['item_id']:
                    interactions.append(interaction)
                
                # 提取评论信息
                review_text = item.get('reviewText', item.get('review_text', ''))
                if review_text:
                    review = {
                        'user_id': interaction['user_id'],
                        'item_id': interaction['item_id'],
                        'review_text': review_text,
                        'timestamp': interaction['timestamp'],
                        'rating': interaction['rating']
                    }
                    reviews.append(review)
            except:
                continue
    
    print(f"Loaded {len(interactions)} interactions, {len(reviews)} reviews")
    
    # 加载元数据
    meta_path = os.path.join(data_dir, meta_file)
    if os.path.exists(meta_path):
        print(f"Loading metadata from {meta_path}")
        
        if meta_path.endswith('.gz'):
            open_fn = gzip.open
        else:
            open_fn = open
        # Try line-delimited JSON first; if that yields nothing, try full-file JSON
        try:
            with open_fn(meta_path, 'rt', encoding='utf-8') as f:
                for line in tqdm(f, desc="Loading metadata (line-delimited)"):
                    raw = line.strip()
                    if not raw:
                        continue

                    parsed = None
                    # try JSON first
                    try:
                        parsed = json.loads(raw)
                    except Exception:
                        # fallback: some meta files use Python single-quoted dicts
                        # and may concatenate dicts like "}{" on the same line.
                        # Split by '}{' and try ast.literal_eval on each segment.
                        parts = raw.replace('}{', '}\n{').splitlines()
                        for part in parts:
                            part = part.strip()
                            if not part:
                                continue
                            try:
                                parsed = ast.literal_eval(part)
                            except Exception:
                                parsed = None
                            if parsed is not None:
                                break

                    if parsed is None:
                        # nothing parsed from this line
                        continue

                    item = parsed
                    meta_item = {
                        'item_id': item.get('asin', item.get('item_id')),
                        'title': item.get('title', ''),
                        'brand': item.get('brand', ''),
                        'category': item.get('category', item.get('categories', [])),
                        'description': item.get('description', '')
                    }
                    if meta_item['item_id']:
                        meta.append(meta_item)

            # 如果line-delimited解析没有得到内容，尝试读取为完整JSON
            if len(meta) == 0:
                print("No metadata parsed as line-delimited JSON; trying full-file JSON parse...")
                with open_fn(meta_path, 'rt', encoding='utf-8') as f:
                    try:
                        data_obj = json.load(f)
                        # data_obj can be a dict mapping ids->meta, or a list of items
                        if isinstance(data_obj, dict):
                            items_iter = data_obj.values()
                        elif isinstance(data_obj, list):
                            items_iter = data_obj
                        else:
                            items_iter = []

                        for item in tqdm(items_iter, desc="Loading metadata (full JSON)"):
                            try:
                                meta_item = {
                                    'item_id': item.get('asin', item.get('item_id')),
                                    'title': item.get('title', ''),
                                    'brand': item.get('brand', ''),
                                    'category': item.get('category', item.get('categories', [])),
                                    'description': item.get('description', '')
                                }
                                if meta_item['item_id']:
                                    meta.append(meta_item)
                            except Exception:
                                continue
                    except Exception as e:
                        print(f"Failed to parse metadata file as full JSON: {e}")

        except Exception as e:
            print(f"Error loading metadata file: {e}")

        print(f"Loaded {len(meta)} metadata items")
    
    return interactions, meta, reviews


def filter_by_rating(
    interactions: List[Dict],
    reviews: List[Dict],
    min_rating: float = 4.0
) -> Tuple[List[Dict], List[Dict]]:
    """过滤正反馈"""
    filtered_interactions = [x for x in interactions if x['rating'] >= min_rating]
    filtered_reviews = [x for x in reviews if x['rating'] >= min_rating]
    
    print(f"After rating filter: {len(filtered_interactions)} interactions, {len(filtered_reviews)} reviews")
    
    return filtered_interactions, filtered_reviews


def k_core_filter(
    interactions: List[Dict],
    k: int = 5
) -> Tuple[List[Dict], Set[str], Set[str]]:
    """
    K-core过滤
    
    确保每个用户和物品都至少有k次交互
    """
    print(f"Applying {k}-core filtering...")
    
    prev_len = 0
    while len(interactions) != prev_len:
        prev_len = len(interactions)
        
        # 统计用户和物品的交互次数
        user_counts = defaultdict(int)
        item_counts = defaultdict(int)
        
        for x in interactions:
            user_counts[x['user_id']] += 1
            item_counts[x['item_id']] += 1
        
        # 过滤
        valid_users = {u for u, c in user_counts.items() if c >= k}
        valid_items = {i for i, c in item_counts.items() if c >= k}
        
        interactions = [
            x for x in interactions
            if x['user_id'] in valid_users and x['item_id'] in valid_items
        ]
    
    # 最终的用户和物品集合
    final_users = set()
    final_items = set()
    for x in interactions:
        final_users.add(x['user_id'])
        final_items.add(x['item_id'])
    
    print(f"After {k}-core: {len(interactions)} interactions, {len(final_users)} users, {len(final_items)} items")
    
    return interactions, final_users, final_items


def create_mappings(
    users: Set[str],
    items: Set[str]
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """创建ID映射 (从1开始，0保留给padding)"""
    user2id = {u: i + 1 for i, u in enumerate(sorted(users))}
    item2id = {i: j + 1 for j, i in enumerate(sorted(items))}
    
    return user2id, item2id


def build_user_sequences(
    interactions: List[Dict],
    user2id: Dict[str, int],
    item2id: Dict[str, int]
) -> Dict[int, List[Tuple[int, int]]]:
    """
    构建用户序列
    
    Returns:
        {user_id: [(item_id, timestamp), ...]} 按时间排序
    """
    user_seqs = defaultdict(list)
    
    for x in interactions:
        uid = user2id[x['user_id']]
        iid = item2id[x['item_id']]
        ts = x['timestamp']
        user_seqs[uid].append((iid, ts))
    
    # 按时间排序
    for uid in user_seqs:
        user_seqs[uid].sort(key=lambda x: x[1])
    
    return dict(user_seqs)


def leave_one_out_split(
    user_seqs: Dict[int, List[Tuple[int, int]]]
) -> Tuple[Dict, Dict, Dict]:
    """
    Leave-one-out划分
    
    每个用户:
    - 最后一个交互 -> test
    - 倒数第二个 -> valid
    - 其余 -> train
    
    Returns:
        train_data, valid_data, test_data
    """
    train_data = {}
    valid_data = {}
    test_data = {}
    
    for uid, seq in user_seqs.items():
        if len(seq) < 3:
            # 序列太短，全部放入train
            train_data[uid] = seq
            valid_data[uid] = []
            test_data[uid] = []
        else:
            train_data[uid] = seq[:-2]
            valid_data[uid] = [seq[-2]]
            test_data[uid] = [seq[-1]]
    
    return train_data, valid_data, test_data


def build_review_index(
    reviews: List[Dict],
    user2id: Dict[str, int],
    item2id: Dict[str, int],
    valid_users: Set[str],
    valid_items: Set[str]
) -> Tuple[List[Dict], Dict[int, List[Tuple[int, int, int]]]]:
    """
    构建评论索引
    
    Returns:
        filtered_reviews: 过滤后的评论列表 (带索引)
        user_reviews: {user_id: [(review_idx, timestamp), ...]}
    """
    filtered_reviews = []
    user_reviews = defaultdict(list)
    
    for review in reviews:
        if review['user_id'] not in valid_users:
            continue
        if review['item_id'] not in valid_items:
            continue
        
        idx = len(filtered_reviews)
        uid = user2id[review['user_id']]
        
        review_entry = {
            'idx': idx,
            'user_id': uid,
            'item_id': item2id[review['item_id']],
            'review_text': review['review_text'],
            'timestamp': review['timestamp']
        }
        filtered_reviews.append(review_entry)
        # store (review_idx, timestamp, item_id) to allow filtering by item later
        user_reviews[uid].append((idx, review['timestamp'], review_entry['item_id']))
    
    # 按时间排序
    for uid in user_reviews:
        user_reviews[uid].sort(key=lambda x: x[1])
    
    print(f"Built review index: {len(filtered_reviews)} reviews")
    
    return filtered_reviews, dict(user_reviews)


def generate_samples(
    user_seqs: Dict[int, List[Tuple[int, int]]],
    user_reviews: Dict[int, List[Tuple[int, int, int]]],
    max_len: int,
    review_strategy: str = "interaction_only"
) -> List[Dict]:
    """
    生成训练样本
    
    对于每个用户的每个位置t，生成:
    - history_items: 位置t之前的item序列 (最多max_len个)
    - target_item: 位置t的item
    - target_ts: 位置t的时间戳
    - review_indices: timestamp < target_ts的评论索引
    
    Args:
        review_strategy: 
            "interaction_only" (A): 只取历史交互对应的评论
            "all_reviews" (B): 取用户在t前的所有评论
    """
    samples = []
    
    for uid, seq in tqdm(user_seqs.items(), desc="Generating samples"):
        if len(seq) < 1:
            continue
        
        user_review_list = user_reviews.get(uid, [])
        
        for t in range(1, len(seq)):
            target_item, target_ts = seq[t]
            
            # 历史序列
            history = seq[max(0, t - max_len):t]
            history_items = [x[0] for x in history]
            
            # Padding到max_len
            if len(history_items) < max_len:
                history_items = [0] * (max_len - len(history_items)) + history_items
            
            # 获取可用评论
            history_item_set = set(x[0] for x in history)
            if review_strategy == "interaction_only":
                # 只取历史交互对应item的评论（同时满足时间约束）
                review_indices = [
                    r_idx for r_idx, r_ts, r_item in user_review_list
                    if r_ts < target_ts and r_item in history_item_set
                ]
            else:  # all_reviews
                # 取用户在t前的所有评论（只要时间早于target）
                review_indices = [
                    r_idx for r_idx, r_ts, _ in user_review_list
                    if r_ts < target_ts
                ]
            
            sample = {
                'user_id': uid,
                'history_items': history_items,
                'target_item': target_item,
                'target_ts': target_ts,
                'review_indices': review_indices
            }
            samples.append(sample)
    
    return samples


def samples_to_tensors(samples: List[Dict]) -> Dict[str, Any]:
    """将样本列表转换为tensor格式"""
    return {
        'user_ids': torch.tensor([s['user_id'] for s in samples], dtype=torch.long),
        'history_seqs': torch.tensor([s['history_items'] for s in samples], dtype=torch.long),
        'target_items': torch.tensor([s['target_item'] for s in samples], dtype=torch.long),
        'target_ts': torch.tensor([s['target_ts'] for s in samples], dtype=torch.long),
        'review_indices': [s['review_indices'] for s in samples]  # 保持为list of lists
    }


def verify_no_time_leakage(
    samples: List[Dict],
    reviews: List[Dict]
) -> bool:
    """验证没有时间泄漏"""
    print("Verifying no time leakage...")
    
    for sample in tqdm(samples, desc="Checking"):
        target_ts = sample['target_ts']
        for r_idx in sample['review_indices']:
            review_ts = reviews[r_idx]['timestamp']
            if review_ts >= target_ts:
                print(f"Time leakage detected! Sample target_ts={target_ts}, review_ts={review_ts}")
                return False
    
    print("No time leakage detected!")
    return True


def save_processed_data(
    output_dir: str,
    user2id: Dict[str, int],
    item2id: Dict[str, int],
    train_samples: Dict,
    valid_samples: Dict,
    test_samples: Dict,
    reviews: List[Dict],
    meta: List[Dict],
    item2id_reverse: Dict[int, str]
):
    """保存处理后的数据"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存映射
    with open(os.path.join(output_dir, 'user2id.json'), 'w') as f:
        json.dump(user2id, f, default=_np_converter)
    
    with open(os.path.join(output_dir, 'item2id.json'), 'w') as f:
        json.dump(item2id, f, default=_np_converter)
    
    # 保存样本
    torch.save(train_samples, os.path.join(output_dir, 'train.pt'))
    torch.save(valid_samples, os.path.join(output_dir, 'valid.pt'))
    torch.save(test_samples, os.path.join(output_dir, 'test.pt'))
    
    # 保存评论
    with open(os.path.join(output_dir, 'reviews.json'), 'w', encoding='utf-8') as f:
        json.dump(reviews, f, ensure_ascii=False, default=_np_converter)
    
    # 构建item文本
    item_texts = {}
    meta_dict = {m['item_id']: m for m in meta}
    
    for orig_id, new_id in item2id.items():
        if orig_id in meta_dict:
            m = meta_dict[orig_id]
            text_parts = []
            if m.get('title'):
                text_parts.append(m['title'])
            if m.get('brand'):
                text_parts.append(f" | {m['brand']}")
            if m.get('category'):
                cats = m['category']
                if isinstance(cats, list):
                    if cats and isinstance(cats[0], list):
                        cats = cats[0]  # 取第一层
                    text_parts.append(f"| {', '.join(cats)}|")
            if m.get('description'):
                desc = m['description']
                if isinstance(desc, list):
                    desc = ' '.join(desc)
                text_parts.append(desc)  # 限制长度
            
            item_texts[new_id] = ' '.join(text_parts)
        else:
            item_texts[new_id] = f"Item {new_id}"
    
    with open(os.path.join(output_dir, 'item_texts.json'), 'w', encoding='utf-8') as f:
        json.dump(item_texts, f, ensure_ascii=False, default=_np_converter)
    
    # 保存统计信息
    stats = {
        'num_users': len(user2id),
        'num_items': len(item2id),
        'num_train_samples': len(train_samples['user_ids']),
        'num_valid_samples': len(valid_samples['user_ids']),
        'num_test_samples': len(test_samples['user_ids']),
        'num_reviews': len(reviews)
    }
    
    with open(os.path.join(output_dir, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=2, default=_np_converter)
    
    print(f"Saved processed data to {output_dir}")
    print(f"Stats: {stats}")


def create_demo_data(output_dir: str):
    """
    创建演示数据（当没有原始数据时使用）
    """
    print("Creating demo data...")
    os.makedirs(output_dir, exist_ok=True)
    
    np.random.seed(42)
    
    num_users = 100
    num_items = 200
    num_interactions = 2000
    
    # 生成随机交互
    user2id = {f"user_{i}": i + 1 for i in range(num_users)}
    item2id = {f"item_{i}": i + 1 for i in range(num_items)}
    
    # 生成用户序列
    user_seqs = {}
    for uid in range(1, num_users + 1):
        seq_len = np.random.randint(5, 30)
        items = np.random.choice(range(1, num_items + 1), size=seq_len, replace=False)
        timestamps = sorted(np.random.randint(1000000, 2000000, size=seq_len))

        user_seqs[uid] = list(zip(list(items), list(timestamps)))
    
    # Leave-one-out划分
    train_data, valid_data, test_data = leave_one_out_split(user_seqs)
    
    # 生成评论
    reviews = []
    user_reviews = defaultdict(list)
    
    for uid, seq in user_seqs.items():
        for item, ts in seq:
            if np.random.random() < 0.5:  # 50%的交互有评论
                review = {
                    'idx': len(reviews),
                    'user_id': uid,
                    'item_id': item,
                    'review_text': f"This is a review for item {item} by user {uid}.",
                    'timestamp': ts - np.random.randint(0, 1000)  # 评论时间略早于交互
                }
                reviews.append(review)
                # store (review_idx, timestamp, item_id) to match build_review_index format
                user_reviews[uid].append((review['idx'], review['timestamp'], review['item_id']))
    
    # 按时间排序评论
    for uid in user_reviews:
        user_reviews[uid].sort(key=lambda x: x[1])
    
    # 生成样本
    max_len = 20
    train_samples = generate_samples(train_data, dict(user_reviews), max_len, "all_reviews")
    valid_samples = generate_samples(valid_data, dict(user_reviews), max_len, "all_reviews")
    test_samples = generate_samples(test_data, dict(user_reviews), max_len, "all_reviews")
    
    # 转换为tensor
    train_tensors = samples_to_tensors(train_samples)
    valid_tensors = samples_to_tensors(valid_samples)
    test_tensors = samples_to_tensors(test_samples)
    
    # 生成item文本
    item_texts = {i: f"Item {i} is a product with various features." for i in range(1, num_items + 1)}
    
    # 保存
    with open(os.path.join(output_dir, 'user2id.json'), 'w') as f:
        json.dump(user2id, f, default=_np_converter)
    
    with open(os.path.join(output_dir, 'item2id.json'), 'w') as f:
        json.dump(item2id, f, default=_np_converter)
    
    torch.save(train_tensors, os.path.join(output_dir, 'train.pt'))
    torch.save(valid_tensors, os.path.join(output_dir, 'valid.pt'))
    torch.save(test_tensors, os.path.join(output_dir, 'test.pt'))
    
    with open(os.path.join(output_dir, 'reviews.json'), 'w', encoding='utf-8') as f:
        json.dump(reviews, f, ensure_ascii=False, default=_np_converter)
    
    with open(os.path.join(output_dir, 'item_texts.json'), 'w', encoding='utf-8') as f:
        json.dump(item_texts, f, ensure_ascii=False, default=_np_converter)
    
    stats = {
        'num_users': num_users,
        'num_items': num_items,
        'num_train_samples': len(train_samples),
        'num_valid_samples': len(valid_samples),
        'num_test_samples': len(test_samples),
        'num_reviews': len(reviews)
    }
    
    with open(os.path.join(output_dir, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=2, default=_np_converter)
    
    print(f"Created demo data in {output_dir}")
    print(f"Stats: {stats}")
    
    return stats


def main():
    parser = argparse.ArgumentParser(description="Preprocess data")
    parser.add_argument('--config', type=str, default='configs/beauty.yaml', help='Config file path')
    parser.add_argument('--demo', action='store_true', help='Create demo data')
    args = parser.parse_args()
    
    config = load_config(args.config)
    data_config = config.get('data', {})
    
    raw_dir = data_config.get('raw_dir', 'data/raw')
    output_dir = data_config.get('processed_dir', 'data/processed/beauty')
    
    if args.demo or not os.path.exists(raw_dir):
        print("Creating demo data (no raw data found)...")
        create_demo_data(output_dir)
        return
    
    # 加载数据
    interactions_file = data_config.get('interactions_file', 'All_Beauty.json')
    meta_file = data_config.get('meta_file', 'meta_All_Beauty.json')
    
    interactions, meta, reviews = load_amazon_data(raw_dir, interactions_file, meta_file)
    
    # 过滤
    min_rating = data_config.get('min_rating', 4.0)
    k_core = data_config.get('k_core', 5)
    max_len = data_config.get('max_len', 20)
    review_strategy = data_config.get('review_strategy', 'interaction_only')
    
    interactions, reviews = filter_by_rating(interactions, reviews, min_rating)
    interactions, valid_users, valid_items = k_core_filter(interactions, k_core)
    
    # 创建映射
    user2id, item2id = create_mappings(valid_users, valid_items)
    
    # 过滤评论并构建索引
    reviews, user_reviews = build_review_index(reviews, user2id, item2id, valid_users, valid_items)
    
    # 构建用户序列
    user_seqs = build_user_sequences(interactions, user2id, item2id)
    
    # Leave-one-out划分
    train_data, valid_data, test_data = leave_one_out_split(user_seqs)
    
    # 生成样本
    print("Generating training samples...")
    train_samples = generate_samples(train_data, user_reviews, max_len, review_strategy)
    
    print("Generating validation samples...")
    # 对于valid/test，需要用所有历史
    valid_seqs = {}
    for uid, seq in train_data.items():
        if valid_data.get(uid):
            valid_seqs[uid] = seq + valid_data[uid]
    valid_samples = generate_samples(
        {uid: [valid_data[uid][0]] for uid in valid_data if valid_data[uid]},
        user_reviews, max_len, review_strategy
    )
    # 修正: valid样本的历史应该包含train
    valid_samples_fixed = []
    for uid in valid_data:
        if not valid_data[uid]:
            continue
        target_item, target_ts = valid_data[uid][0]
        history = train_data.get(uid, [])[-max_len:]
        history_items = [x[0] for x in history]
        if len(history_items) < max_len:
            history_items = [0] * (max_len - len(history_items)) + history_items
        
        review_indices = [
            r_idx for r_idx, r_ts, _ in user_reviews.get(uid, [])
            if r_ts < target_ts
        ]
        
        valid_samples_fixed.append({
            'user_id': uid,
            'history_items': history_items,
            'target_item': target_item,
            'target_ts': target_ts,
            'review_indices': review_indices
        })
    valid_samples = valid_samples_fixed
    
    print("Generating test samples...")
    test_samples_fixed = []
    for uid in test_data:
        if not test_data[uid]:
            continue
        target_item, target_ts = test_data[uid][0]
        # test的历史包含train + valid
        history = train_data.get(uid, [])
        if valid_data.get(uid):
            history = history + valid_data[uid]
        history = history[-max_len:]
        history_items = [x[0] for x in history]
        if len(history_items) < max_len:
            history_items = [0] * (max_len - len(history_items)) + history_items
        
        review_indices = [
            r_idx for r_idx, r_ts, _ in user_reviews.get(uid, [])
            if r_ts < target_ts
        ]
        
        test_samples_fixed.append({
            'user_id': uid,
            'history_items': history_items,
            'target_item': target_item,
            'target_ts': target_ts,
            'review_indices': review_indices
        })
    test_samples = test_samples_fixed
    
    # 验证时间泄漏
    verify_no_time_leakage(train_samples + valid_samples + test_samples, reviews)
    
    # 转换为tensor
    train_tensors = samples_to_tensors(train_samples)
    valid_tensors = samples_to_tensors(valid_samples)
    test_tensors = samples_to_tensors(test_samples)
    
    # 保存
    item2id_reverse = {v: k for k, v in item2id.items()}
    save_processed_data(
        output_dir,
        user2id,
        item2id,
        train_tensors,
        valid_tensors,
        test_tensors,
        reviews,
        meta,
        item2id_reverse
    )


if __name__ == '__main__':
    main()
