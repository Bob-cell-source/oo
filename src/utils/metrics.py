"""
评测指标计算工具
"""
import numpy as np
import torch
from typing import Dict, List, Optional


def hit_at_k(pred_ranks: np.ndarray, k: int = 10) -> float:
    """
    计算 Hit Rate @ K
    
    Args:
        pred_ranks: 正样本的排名数组 (0-indexed)
        k: top-K
    
    Returns:
        HR@K值
    """
    return np.mean(pred_ranks < k)


def ndcg_at_k(pred_ranks: np.ndarray, k: int = 10) -> float:
    """
    计算 NDCG @ K (只有一个正样本的情况)
    
    Args:
        pred_ranks: 正样本的排名数组 (0-indexed)
        k: top-K
    
    Returns:
        NDCG@K值
    """
    dcg = np.where(pred_ranks < k, 1.0 / np.log2(pred_ranks + 2), 0.0)
    return np.mean(dcg)


def mrr(pred_ranks: np.ndarray) -> float:
    """
    计算 Mean Reciprocal Rank
    
    Args:
        pred_ranks: 正样本的排名数组 (0-indexed)
    
    Returns:
        MRR值
    """
    return np.mean(1.0 / (pred_ranks + 1))


def compute_metrics(
    pred_ranks: np.ndarray,
    ks: List[int] = [10, 20]
) -> Dict[str, float]:
    """
    计算所有评测指标
    
    Args:
        pred_ranks: 正样本的排名数组 (0-indexed)
        ks: top-K列表
    
    Returns:
        包含所有指标的字典
    """
    metrics = {}
    
    for k in ks:
        metrics[f'HR@{k}'] = hit_at_k(pred_ranks, k)
        metrics[f'NDCG@{k}'] = ndcg_at_k(pred_ranks, k)
    
    metrics['MRR'] = mrr(pred_ranks)
    
    return metrics


def get_rank_from_scores(
    scores: torch.Tensor,
    target_idx: int = 0
) -> int:
    """
    从分数中获取目标item的排名
    
    Args:
        scores: 所有候选item的分数 [num_candidates]
        target_idx: 目标item在候选列表中的索引（默认为0，即正样本在最前面）
    
    Returns:
        目标item的排名 (0-indexed)
    """
    # 降序排列的索引
    sorted_indices = torch.argsort(scores, descending=True)
    # 找到目标item的排名
    rank = (sorted_indices == target_idx).nonzero(as_tuple=True)[0].item()
    return rank


def batch_get_ranks(
    scores: torch.Tensor,
    target_indices: Optional[torch.Tensor] = None
) -> np.ndarray:
    """
    批量获取目标item的排名

    Args:
        scores: [batch_size, num_candidates] 分数矩阵
        target_indices: [batch_size] 每个样本的目标索引，默认为0

    Returns:
        [batch_size] 排名数组 (0-indexed)
    """
    batch_size = scores.shape[0]

    if target_indices is None:
        target_indices = torch.zeros(batch_size, dtype=torch.long, device=scores.device)

    # 降序排序
    sorted_indices = torch.argsort(scores, dim=1, descending=True)

    # Vectorized: 在 sorted_indices 中找 target_indices 的位置
    # 构造 [batch_size, num_candidates] 的布尔掩码
    # mask[i, j] = True 表示 sorted_indices[i, j] == target_indices[i]
    target_expanded = target_indices.unsqueeze(1)  # [batch_size, 1]
    mask = (sorted_indices == target_expanded)  # [batch_size, num_candidates]

    # argmax(dim=1) 找到第一个 True 的位置（排名）
    ranks = mask.long().argmax(dim=1)  # [batch_size]

    return ranks.cpu().numpy()


def compute_codebook_usage(
    code_indices: torch.Tensor,
    num_codes: int
) -> Dict[str, float]:
    """
    计算codebook使用统计
    
    Args:
        code_indices: [num_items, num_facets] code索引
        num_codes: 每个码本的code数量
    
    Returns:
        包含使用率、熵、最大比例的统计字典
    """
    num_items, num_facets = code_indices.shape
    stats = {}
    
    for f in range(num_facets):
        facet_codes = code_indices[:, f].cpu().numpy()
        
        # 计算每个code的使用次数
        counts = np.bincount(facet_codes, minlength=num_codes)
        
        # 使用率: 被使用的code数量 / 总code数量
        usage_rate = np.sum(counts > 0) / num_codes
        
        # 熵
        probs = counts / counts.sum()
        probs = probs[probs > 0]  # 过滤零概率
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        
        # 最频繁code的占比
        max_ratio = counts.max() / counts.sum()
        
        stats[f'facet_{f}_usage'] = usage_rate
        stats[f'facet_{f}_entropy'] = entropy
        stats[f'facet_{f}_max_ratio'] = max_ratio
    
    # 平均统计
    stats['avg_usage'] = np.mean([stats[f'facet_{f}_usage'] for f in range(num_facets)])
    stats['avg_entropy'] = np.mean([stats[f'facet_{f}_entropy'] for f in range(num_facets)])
    stats['avg_max_ratio'] = np.mean([stats[f'facet_{f}_max_ratio'] for f in range(num_facets)])
    
    return stats
