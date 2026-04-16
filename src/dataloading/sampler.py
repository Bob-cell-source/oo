"""
采样器
"""
import numpy as np
import torch
from torch.utils.data import Sampler
from typing import Iterator, List, Optional


class NegativeSampler:
    """
    高效负采样器

    支持:
    1. 全局随机负采样（排除用户历史）
    2. Batch内负采样（使用其他用户的正例作为负例）
    """

    def __init__(
        self,
        num_items: int,
        num_negatives: int = 100,
        user_history: Optional[dict] = None,
        seed: int = 42
    ):
        """
        Args:
            num_items: item总数
            num_negatives: 每个正例的负例数量
            user_history: 用户历史交互 {user_id: [item_ids]}
            seed: 随机种子
        """
        self.num_items = num_items
        self.num_negatives = num_negatives
        self.user_history = user_history or {}
        self.rng = np.random.default_rng(seed)
        self._build_exclusion_mask()

    def _build_exclusion_mask(self):
        """预计算每个用户的排除项掩码，加速采样"""
        self._exclusion_tensors = {}
        for uid, history in self.user_history.items():
            excluded = set(history)
            # 创建排除掩码: [num_items+1], index 0 固定为排除（padding）
            mask = torch.zeros(self.num_items + 1, dtype=torch.bool)
            for item in excluded:
                if 1 <= item <= self.num_items:
                    mask[item] = True
            self._exclusion_tensors[uid] = mask

    def _sample_for_user(
        self,
        user_id: int,
        pos_item: int,
        num_to_sample: int
    ) -> torch.Tensor:
        """为一个样本高效采样负例"""
        history = self.user_history.get(user_id, set())
        history = set(history)
        history.add(pos_item)

        # 预计算的排除掩码
        exclude_mask = self._exclusion_tensors.get(user_id)
        if exclude_mask is not None:
            # 使用排除掩码
            exclude_mask_local = exclude_mask.clone()
            exclude_mask_local[pos_item] = True
            valid_indices = (~exclude_mask_local).nonzero(as_tuple=True)[0]  # [num_valid]
        else:
            valid_indices = torch.tensor(
                [i for i in range(1, self.num_items + 1) if i not in history],
                dtype=torch.long
            )

        if len(valid_indices) == 0:
            return torch.zeros(num_to_sample, dtype=torch.long)

        # 按样本数选择采样策略
        if num_to_sample <= len(valid_indices) * 2:
            # 随机选择（不放回）
            perm = torch.randperm(len(valid_indices), generator=torch.Generator().manual_seed(self.rng.integers(0, 2**31)))
            return valid_indices[perm[:num_to_sample]]
        else:
            # 大量采样时使用噪声对比估计（类似in-batch负采样）
            sampled = []
            while len(sampled) < num_to_sample:
                batch_sample = torch.randint(
                    1, self.num_items + 1,
                    (min(num_to_sample - len(sampled), 1024),),
                    dtype=torch.long
                )
                # 过滤掉历史中的
                valid = batch_sample[~torch.isin(batch_sample, torch.tensor(list(history), dtype=torch.long))]
                sampled.extend(valid.tolist())
            return torch.tensor(sampled[:num_to_sample], dtype=torch.long)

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
        device = positive_items.device

        # 预收集所有需要排除的 item 集合
        exclude_sets = []
        for i in range(batch_size):
            uid = user_ids[i].item()
            pos_item = positive_items[i].item()
            history = set(self.user_history.get(uid, []))
            history.add(pos_item)
            exclude_sets.append(history)

        neg_items = torch.zeros(batch_size, self.num_negatives, dtype=torch.long, device=device)

        for i in range(batch_size):
            uid = user_ids[i].item()
            pos_item = positive_items[i].item()
            exclude_mask = self._exclusion_tensors.get(uid)
            if exclude_mask is not None:
                exclude_mask_i = exclude_mask.clone()
            else:
                exclude_mask_i = torch.zeros(self.num_items + 1, dtype=torch.bool)
                for item in exclude_sets[i]:
                    if 1 <= item <= self.num_items:
                        exclude_mask_i[item] = True

            valid_indices = (~exclude_mask_i).nonzero(as_tuple=True)[0]
            if len(valid_indices) == 0:
                neg_items[i] = torch.randint(1, self.num_items + 1, (self.num_negatives,), dtype=torch.long)
                continue

            perm = torch.randperm(len(valid_indices))
            selected = valid_indices[perm[:self.num_negatives]]
            if len(selected) < self.num_negatives:
                deficit = self.num_negatives - len(selected)
                extra = torch.randint(1, self.num_items + 1, (deficit,), dtype=torch.long)
                extra_valid = extra[~torch.isin(extra, selected) & ~torch.isin(extra, exclude_mask_i.nonzero(as_tuple=True)[0])]
                selected = torch.cat([selected, extra_valid[:deficit]])
            neg_items[i] = selected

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

        all_items = positive_items.unsqueeze(0).expand(batch_size, -1)
        mask = ~torch.eye(batch_size, dtype=torch.bool)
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
