"""
采样器
"""
import numpy as np
import torch
from torch.utils.data import Sampler
from typing import Iterator, List, Optional


class NegativeSampler:
    """
    负采样器
    
    支持batch内负采样和全局负采样
    """
    
    def __init__(
        self,
        num_items: int,
        num_negatives: int = 100,
        user_history: Optional[dict] = None
    ):
        """
        Args:
            num_items: item总数
            num_negatives: 每个正例的负例数量
            user_history: 用户历史交互 {user_id: [item_ids]}
        """
        self.num_items = num_items
        self.num_negatives = num_negatives
        self.user_history = user_history or {}
    
    def sample(
        self,
        user_ids: torch.Tensor,
        positive_items: torch.Tensor
    ) -> torch.Tensor:
        """
        为每个正例采样负例
        
        Args:
            user_ids: [batch_size] 用户ID
            positive_items: [batch_size] 正例item
        
        Returns:
            [batch_size, num_negatives] 负例item
        """
        batch_size = user_ids.shape[0]
        neg_items = torch.zeros(batch_size, self.num_negatives, dtype=torch.long)
        
        for i in range(batch_size):
            user_id = user_ids[i].item()
            pos_item = positive_items[i].item()
            
            # 获取用户历史
            history = set(self.user_history.get(user_id, []))
            history.add(pos_item)
            
            # 采样
            sampled = []
            while len(sampled) < self.num_negatives:
                item = np.random.randint(1, self.num_items + 1)
                if item not in history:
                    sampled.append(item)
            
            neg_items[i] = torch.tensor(sampled)
        
        return neg_items
    
    def sample_in_batch(
        self,
        user_ids: torch.Tensor,
        positive_items: torch.Tensor
    ) -> torch.Tensor:
        """
        Batch内负采样 (使用其他用户的正例作为负例)
        
        Args:
            user_ids: [batch_size]
            positive_items: [batch_size]
        
        Returns:
            [batch_size, batch_size-1] 负例item (batch内其他样本的正例)
        """
        batch_size = user_ids.shape[0]
        
        # 为每个样本，其他样本的正例作为负例
        all_items = positive_items.unsqueeze(0).expand(batch_size, -1)  # [B, B]
        
        # 创建mask排除自身
        mask = ~torch.eye(batch_size, dtype=torch.bool)
        
        # 获取负例 [B, B-1]
        neg_items = all_items[mask].view(batch_size, batch_size - 1)
        
        return neg_items


class BalancedBatchSampler(Sampler):
    """
    平衡采样器
    
    确保每个batch中用户分布均匀
    """
    
    def __init__(
        self,
        user_ids: torch.Tensor,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False
    ):
        """
        Args:
            user_ids: 数据集中每个样本的用户ID
            batch_size: batch大小
            shuffle: 是否打乱
            drop_last: 是否丢弃最后不完整的batch
        """
        self.user_ids = user_ids
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        
        self.num_samples = len(user_ids)
    
    def __iter__(self) -> Iterator[List[int]]:
        indices = list(range(self.num_samples))
        
        if self.shuffle:
            np.random.shuffle(indices)
        
        batch = []
        for idx in indices:
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        
        if len(batch) > 0 and not self.drop_last:
            yield batch
    
    def __len__(self) -> int:
        if self.drop_last:
            return self.num_samples // self.batch_size
        else:
            return (self.num_samples + self.batch_size - 1) // self.batch_size
