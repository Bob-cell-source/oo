"""
数据集类定义
"""
import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple


class SeqRecDataset(Dataset):
    """
    序列推荐数据集
    
    每个样本包含:
    - user_id: 用户ID
    - history_items: 历史交互item序列 [max_len]
    - target_item: 目标item
    - target_ts: 目标交互时间戳
    - review_indices: 该样本可用的评论索引列表
    """
    
    def __init__(
        self,
        data_path: str,
        max_len: int = 20,
        num_items: int = None
    ):
        """
        Args:
            data_path: 数据文件路径 (.pt文件)
            max_len: 序列最大长度
            num_items: item总数
        """
        self.max_len = max_len
        self.num_items = num_items
        
        # 加载数据
        data = torch.load(data_path, weights_only=False)
        
        self.user_ids = data['user_ids']           # [N]
        self.history_seqs = data['history_seqs']   # [N, max_len]
        self.target_items = data['target_items']   # [N]
        self.target_ts = data['target_ts']         # [N]
        self.review_indices = data['review_indices']  # List of Lists
        
        self.num_samples = len(self.user_ids)
        
        # 验证数据
        assert len(self.history_seqs) == self.num_samples
        assert len(self.target_items) == self.num_samples
        assert len(self.target_ts) == self.num_samples
        assert len(self.review_indices) == self.num_samples
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取单个样本
        
        Returns:
            包含样本信息的字典
        """
        return {
            'user_id': self.user_ids[idx],
            'history_seq': self.history_seqs[idx],  # [max_len]
            'target_item': self.target_items[idx],
            'target_ts': self.target_ts[idx],
            'review_indices': self.review_indices[idx],  # List[int]
            'idx': idx
        }


class VQDataset(Dataset):
    """
    VQ预训练数据集
    
    每个样本是一个item的文本embedding
    """
    
    def __init__(self, item_emb_path: str):
        """
        Args:
            item_emb_path: item embedding文件路径
        """
        self.item_embeddings = torch.load(item_emb_path, weights_only=False)  # [num_items, emb_dim]
        self.num_items = self.item_embeddings.shape[0]
    
    def __len__(self) -> int:
        return self.num_items
    
    def __getitem__(self, idx: int) -> Tuple[int, torch.Tensor]:
        return idx, self.item_embeddings[idx]


class EvalDataset(Dataset):
    """
    评测数据集
    
    支持sampled ranking和full ranking两种模式
    """
    
    def __init__(
        self,
        data_path: str,
        num_items: int,
        mode: str = "sampled",
        num_neg_samples: int = 99,
        user_history: Optional[Dict[int, List[int]]] = None
    ):
        """
        Args:
            data_path: 数据文件路径
            num_items: item总数
            mode: "sampled" 或 "full"
            num_neg_samples: 负采样数量 (sampled模式)
            user_history: 用户历史交互 (用于排除已交互item)
        """
        self.num_items = num_items
        self.mode = mode
        self.num_neg_samples = num_neg_samples
        self.user_history = user_history or {}
        
        # 加载数据
        data = torch.load(data_path, weights_only=False)
        
        self.user_ids = data['user_ids']
        self.history_seqs = data['history_seqs']
        self.target_items = data['target_items']
        self.target_ts = data['target_ts']
        self.review_indices = data['review_indices']
        
        self.num_samples = len(self.user_ids)
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        user_id = self.user_ids[idx].item() if torch.is_tensor(self.user_ids[idx]) else self.user_ids[idx]
        target_item = self.target_items[idx].item() if torch.is_tensor(self.target_items[idx]) else self.target_items[idx]
        
        if self.mode == "sampled":
            # 采样负例
            neg_items = self._sample_negatives(user_id, target_item)
            # 候选集: [正例, 负例...]
            candidates = [target_item] + neg_items
        else:  # full
            # 全量item作为候选 (排除已交互)
            history = set(self.user_history.get(user_id, []))
            candidates = [target_item]  # 正例放第一个
            for i in range(1, self.num_items + 1):
                if i != target_item and i not in history:
                    candidates.append(i)
        
        return {
            'user_id': self.user_ids[idx],
            'history_seq': self.history_seqs[idx],
            'target_item': self.target_items[idx],
            'target_ts': self.target_ts[idx],
            'review_indices': self.review_indices[idx],
            'candidates': torch.tensor(candidates, dtype=torch.long),
            'idx': idx
        }
    
    def _sample_negatives(self, user_id: int, target_item: int) -> List[int]:
        """采样负例"""
        history = set(self.user_history.get(user_id, []))
        history.add(target_item)
        
        neg_items = []
        while len(neg_items) < self.num_neg_samples:
            item = np.random.randint(1, self.num_items + 1)
            if item not in history:
                neg_items.append(item)
        
        return neg_items


class ReviewEmbeddingCache:
    """
    评论embedding缓存管理
    
    用于快速获取样本对应的评论向量
    """
    
    def __init__(
        self,
        review_emb_path: str,
        review_meta_path: str
    ):
        """
        Args:
            review_emb_path: 评论embedding路径
            review_meta_path: 评论元信息路径
        """
        self.embeddings = torch.load(review_emb_path, weights_only=False)  # [num_reviews, emb_dim]
        
        meta = torch.load(review_meta_path, weights_only=False)
        self.review_user = meta['review_user']    # [num_reviews]
        self.review_item = meta['review_item']    # [num_reviews]
        self.review_ts = meta['review_ts']        # [num_reviews]
        
        self.num_reviews = self.embeddings.shape[0]
        self.emb_dim = self.embeddings.shape[1]
    
    def get_review_embeddings(
        self,
        review_indices: List[int],
        max_reviews: int = 50
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取指定索引的评论embedding
        
        Args:
            review_indices: 评论索引列表
            max_reviews: 最大评论数
        
        Returns:
            (embeddings, mask)
            embeddings: [max_reviews, emb_dim]
            mask: [max_reviews] bool, True表示有效
        """
        num_reviews = min(len(review_indices), max_reviews)
        
        embeddings = torch.zeros(max_reviews, self.emb_dim)
        mask = torch.zeros(max_reviews, dtype=torch.bool)
        
        if num_reviews > 0:
            indices = review_indices[:num_reviews]
            embeddings[:num_reviews] = self.embeddings[indices]
            mask[:num_reviews] = True
        
        return embeddings, mask
    
    def verify_no_leakage(
        self,
        review_indices: List[int],
        target_ts: int
    ) -> bool:
        """
        验证是否存在时间泄漏
        
        Args:
            review_indices: 评论索引
            target_ts: 目标时间戳
        
        Returns:
            True如果没有泄漏
        """
        for idx in review_indices:
            if self.review_ts[idx] >= target_ts:
                return False
        return True
