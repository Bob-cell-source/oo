"""
批处理函数
"""
import torch
from typing import Dict, List, Optional
from torch.nn.utils.rnn import pad_sequence


def seq_rec_collate_fn(
    batch: List[Dict],
    max_reviews: int = 50
) -> Dict[str, torch.Tensor]:
    """
    序列推荐数据集的collate函数
    
    Args:
        batch: 样本列表
        max_reviews: 每个样本最大评论数
    
    Returns:
        批处理后的数据字典
    """
    user_ids = torch.stack([b['user_id'] for b in batch])
    history_seqs = torch.stack([b['history_seq'] for b in batch])
    target_items = torch.stack([b['target_item'] for b in batch])
    target_ts = torch.stack([b['target_ts'] for b in batch])
    indices = torch.tensor([b['idx'] for b in batch])
    
    # 处理评论索引 - 需要padding
    review_indices_list = [b['review_indices'] for b in batch]
    
    # 计算每个样本的评论数量
    review_counts = torch.tensor([min(len(r), max_reviews) for r in review_indices_list])
    
    # Padding评论索引
    batch_size = len(batch)
    review_indices_padded = torch.zeros(batch_size, max_reviews, dtype=torch.long)
    review_mask = torch.zeros(batch_size, max_reviews, dtype=torch.bool)
    
    for i, reviews in enumerate(review_indices_list):
        num = min(len(reviews), max_reviews)
        if num > 0:
            # Keep the most recent reviews instead of the oldest ones.
            selected_reviews = reviews[-num:]
            review_indices_padded[i, :num] = torch.tensor(selected_reviews)
            review_mask[i, :num] = True
    
    return {
        'user_ids': user_ids,
        'history_seqs': history_seqs,
        'target_items': target_items,
        'target_ts': target_ts,
        'review_indices': review_indices_padded,
        'review_mask': review_mask,
        'review_counts': review_counts,
        'indices': indices
    }


def eval_collate_fn(
    batch: List[Dict],
    max_reviews: int = 50
) -> Dict[str, torch.Tensor]:
    """
    评测数据集的collate函数
    
    Args:
        batch: 样本列表
        max_reviews: 每个样本最大评论数
    
    Returns:
        批处理后的数据字典
    """
    user_ids = torch.stack([b['user_id'] for b in batch])
    history_seqs = torch.stack([b['history_seq'] for b in batch])
    target_items = torch.stack([b['target_item'] for b in batch])
    target_ts = torch.stack([b['target_ts'] for b in batch])
    indices = torch.tensor([b['idx'] for b in batch])
    
    # 候选集 - 需要处理不同长度
    candidates_list = [b['candidates'] for b in batch]
    
    # 如果是sampled模式，候选集长度相同
    if all(len(c) == len(candidates_list[0]) for c in candidates_list):
        candidates = torch.stack(candidates_list)
    else:
        # full模式，需要padding
        max_cands = max(len(c) for c in candidates_list)
        candidates = torch.zeros(len(batch), max_cands, dtype=torch.long)
        for i, c in enumerate(candidates_list):
            candidates[i, :len(c)] = c
    
    # 处理评论索引
    review_indices_list = [b['review_indices'] for b in batch]
    review_counts = torch.tensor([min(len(r), max_reviews) for r in review_indices_list])
    
    batch_size = len(batch)
    review_indices_padded = torch.zeros(batch_size, max_reviews, dtype=torch.long)
    review_mask = torch.zeros(batch_size, max_reviews, dtype=torch.bool)
    
    for i, reviews in enumerate(review_indices_list):
        num = min(len(reviews), max_reviews)
        if num > 0:
            selected_reviews = reviews[-num:]
            review_indices_padded[i, :num] = torch.tensor(selected_reviews)
            review_mask[i, :num] = True
    
    return {
        'user_ids': user_ids,
        'history_seqs': history_seqs,
        'target_items': target_items,
        'target_ts': target_ts,
        'candidates': candidates,
        'review_indices': review_indices_padded,
        'review_mask': review_mask,
        'review_counts': review_counts,
        'indices': indices
    }


def vq_collate_fn(batch: List) -> tuple:
    """
    VQ数据集的collate函数
    
    Args:
        batch: (idx, embedding) 元组列表
    
    Returns:
        (indices, embeddings)
    """
    indices = torch.tensor([b[0] for b in batch])
    embeddings = torch.stack([b[1] for b in batch])
    return indices, embeddings


class CollateWithReviews:
    """
    带评论embedding的collate函数封装类
    """
    
    def __init__(
        self,
        review_embeddings: torch.Tensor,
        max_reviews: int = 50
    ):
        """
        Args:
            review_embeddings: [num_reviews, emb_dim]
            max_reviews: 每个样本最大评论数
        """
        self.review_embeddings = review_embeddings
        self.max_reviews = max_reviews
        self.emb_dim = review_embeddings.shape[1]
    
    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        处理batch并添加评论embedding
        """
        # 基础collate
        result = seq_rec_collate_fn(batch, self.max_reviews)
        
        batch_size = len(batch)
        
        # 获取评论embedding
        review_embs = torch.zeros(batch_size, self.max_reviews, self.emb_dim)
        
        for i in range(batch_size):
            review_indices = result['review_indices'][i]
            mask = result['review_mask'][i]
            
            valid_indices = review_indices[mask]
            if len(valid_indices) > 0:
                review_embs[i, :len(valid_indices)] = self.review_embeddings[valid_indices]
        
        result['review_embeddings'] = review_embs
        
        return result
