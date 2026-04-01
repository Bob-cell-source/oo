"""
检查点管理工具
"""
import os
import json
import torch
from typing import Any, Dict, Optional


class CheckpointManager:
    """检查点管理器"""
    
    def __init__(
        self,
        checkpoint_dir: str,
        max_keep: int = 5,
        metric_name: str = "valid_ndcg"
    ):
        """
        Args:
            checkpoint_dir: 检查点保存目录
            max_keep: 最多保留的检查点数量
            metric_name: 用于选择最佳模型的指标名
        """
        self.checkpoint_dir = checkpoint_dir
        self.max_keep = max_keep
        self.metric_name = metric_name
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        self.checkpoints = []  # [(path, metric_value, epoch)]
        self.best_metric = None
        self.best_path = None
    
    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metric: float,
        config: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        保存检查点
        
        Args:
            model: 模型
            optimizer: 优化器
            epoch: 当前epoch
            metric: 当前指标值
            config: 配置信息
            extra: 额外信息
        
        Returns:
            保存的检查点路径
        """
        # 构建检查点数据
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metric': metric,
            'metric_name': self.metric_name
        }
        
        if config:
            checkpoint['config'] = config
        
        if extra:
            checkpoint.update(extra)
        
        # 保存路径
        filename = f"checkpoint_epoch_{epoch}_{self.metric_name}_{metric:.4f}.pt"
        path = os.path.join(self.checkpoint_dir, filename)
        
        torch.save(checkpoint, path)
        
        # 更新检查点列表
        self.checkpoints.append((path, metric, epoch))
        
        # 更新最佳模型
        if self.best_metric is None or metric > self.best_metric:
            self.best_metric = metric
            self.best_path = path
            
            # 保存best model的软链接或复制
            best_path = os.path.join(self.checkpoint_dir, "best_model.pt")
            if os.path.exists(best_path):
                os.remove(best_path)
            torch.save(checkpoint, best_path)
        
        # 清理旧检查点
        self._cleanup()
        
        return path
    
    def _cleanup(self):
        """清理旧的检查点，保留最新的max_keep个"""
        if len(self.checkpoints) > self.max_keep:
            # 按epoch排序
            self.checkpoints.sort(key=lambda x: x[2])
            
            # 删除最旧的检查点（但保留best）
            while len(self.checkpoints) > self.max_keep:
                old_path, _, _ = self.checkpoints.pop(0)
                if old_path != self.best_path and os.path.exists(old_path):
                    os.remove(old_path)
    
    def load_best(self, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """加载最佳模型"""
        best_path = os.path.join(self.checkpoint_dir, "best_model.pt")
        return self.load(best_path, model, optimizer)
    
    def load(
        self,
        path: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        strict: bool = True
    ) -> Dict[str, Any]:
        """
        加载检查点
        
        Args:
            path: 检查点路径
            model: 模型
            optimizer: 优化器（可选）
            strict: 是否严格匹配state_dict
        
        Returns:
            检查点数据
        """
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        
        model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
        
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        return checkpoint
    
    def save_vq(
        self,
        model: torch.nn.Module,
        epoch: int,
        loss: float,
        item_code_indices: torch.Tensor,
        item_tokens: torch.Tensor,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        保存VQ模型和缓存
        
        Args:
            model: VQ模型
            epoch: 当前epoch
            loss: 当前损失
            item_code_indices: [num_items, F] code索引
            item_tokens: [num_items, F, d] token向量
            config: 配置
        """
        # 保存模型
        model_path = os.path.join(self.checkpoint_dir, "vq_model.pt")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'loss': loss,
            'config': config
        }, model_path)
        
        # 保存缓存
        torch.save(item_code_indices, os.path.join(self.checkpoint_dir, "item_code_indices.pt"))
        torch.save(item_tokens, os.path.join(self.checkpoint_dir, "item_tokens.pt"))
    
    def load_vq_cache(self) -> tuple:
        """
        加载VQ缓存
        
        Returns:
            (item_code_indices, item_tokens)
        """
        indices_path = os.path.join(self.checkpoint_dir, "item_code_indices.pt")
        tokens_path = os.path.join(self.checkpoint_dir, "item_tokens.pt")
        
        item_code_indices = torch.load(indices_path, map_location='cpu', weights_only=False)
        item_tokens = torch.load(tokens_path, map_location='cpu', weights_only=False)
        
        return item_code_indices, item_tokens


def save_json(data: Dict[str, Any], path: str):
    """保存JSON文件"""
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str) -> Dict[str, Any]:
    """加载JSON文件"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
