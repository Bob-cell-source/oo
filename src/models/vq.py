"""
并行多码本VQ (Vector Quantization) 模块

将item的文本embedding压缩为F个facet token

注意：此模块已废弃，使用改进的vq_semanticid实现
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Dict, Tuple, Optional,List
import sys
import os
import torch
# 导入新的改进实现
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from vq_semanticid import ParallelMultiCodebookVQ as _NewParallelMultiCodebookVQ
from torch import nn
# 保留旧代码作为备份，但不再使用
_OLD_IMPLEMENTATION = """
旧实现已移除，使用vq_semanticid.ParallelMultiCodebookVQ替代

主要改进：
1. 使用cosine similarity而不是欧氏距离
2. Normalize输入embeddings
3. 更强的encoder架构（3层 + LayerNorm）
4. 更好的dead code处理
5. 完整的usage tracking
"""

# 导出新实现
__all__ = ['ParallelMultiCodebookVQ']



class VectorQuantizer(nn.Module):
    """
    单个码本的向量量化器
    
    支持两种更新方式:
    - 梯度更新 (use_ema=False)
    - EMA更新 (use_ema=True)
    """
    
    def __init__(
        self,
        num_codes: int,
        code_dim: int,
        commitment_weight: float = 0.25,
        use_ema: bool = True,
        ema_decay: float = 0.99,
        epsilon: float = 1e-5
    ):
        """
        Args:
            num_codes: 码本大小 M
            code_dim: code维度 d
            commitment_weight: commitment loss权重
            use_ema: 是否使用EMA更新
            ema_decay: EMA衰减率
            epsilon: 数值稳定性
        """
        super().__init__()
        
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.commitment_weight = commitment_weight
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        self.epsilon = epsilon
        
        # 码本向量 - 使用小的初始化以匹配encoder输出scale
        self.codebook = nn.Embedding(num_codes, code_dim)
        nn.init.normal_(self.codebook.weight, mean=0.0, std=1.0 / np.sqrt(code_dim))
        
        if use_ema:
            # EMA相关参数
            self.register_buffer('ema_cluster_size', torch.zeros(num_codes))
            self.register_buffer('ema_w', self.codebook.weight.clone())
            self.codebook.weight.requires_grad = False
    
    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        batch_size = z.shape[0]
        
        # --- 【修复 1】 移除 Cosine，改用欧氏距离 ---
        # 欧氏距离公式: ||z - e||^2 = ||z||^2 + ||e||^2 - 2 * z @ e.T
        # 不需要 F.normalize
        
        # [batch, 1]
        z_flattened = z.view(-1, self.code_dim)
        d_z = torch.sum(z_flattened ** 2, dim=1, keepdim=True)
        # [num_codes]
        d_c = torch.sum(self.codebook.weight ** 2, dim=1)
        
        # 计算距离矩阵 [batch, num_codes]
        # dist = z^2 + e^2 - 2ze
        distances = (
            d_z 
            + d_c.unsqueeze(0) 
            - 2 * torch.matmul(z_flattened, self.codebook.weight.t())
        )
        
        # 选择距离最小的 (argmin instead of argmax)
        indices = torch.argmin(distances, dim=1)
        
        # 获取量化向量
        quantized = self.codebook(indices)
        
        # --- 计算损失 (保持不变) ---
        if self.use_ema and self.training:
            # EMA更新逻辑...
            with torch.no_grad():
                encodings = F.one_hot(indices, self.num_codes).float()
                
                self.ema_cluster_size.mul_(self.ema_decay).add_(
                    encodings.sum(0), alpha=1 - self.ema_decay
                )
                
                dw = encodings.t() @ z_flattened
                self.ema_w.mul_(self.ema_decay).add_(dw, alpha=1 - self.ema_decay)
                
                n = self.ema_cluster_size.sum()
                cluster_size = (
                    (self.ema_cluster_size + self.epsilon)
                    / (n + self.num_codes * self.epsilon) * n
                )
                self.codebook.weight.data.copy_(self.ema_w / cluster_size.unsqueeze(1))
                
                # --- 【修复 2】 Dead Codes 重启策略改进 ---
                # 降低threshold，不要太激进
                usage_threshold = 0.01  # 1%而不是10%
                usage_ratio = self.ema_cluster_size / (self.ema_cluster_size.sum() + 1e-8)
                dead_codes = (usage_ratio < usage_threshold).nonzero(as_tuple=True)[0]
                
                if len(dead_codes) > 0 and batch_size > 0:
                    # 随机选择 batch 中的样本
                    random_indices = torch.randint(0, batch_size, (len(dead_codes),), device=z.device)
                    selected_z = z_flattened[random_indices].detach()
                    
                    # 加入小噪声扰动，防止所有 dead codes 都变成同一个向量
                    noise = torch.randn_like(selected_z) * 0.01
                    self.codebook.weight.data[dead_codes] = selected_z + noise
                    
                    # 重置统计量
                    self.ema_cluster_size[dead_codes] = self.ema_cluster_size.mean()
                    self.ema_w[dead_codes] = self.codebook.weight.data[dead_codes] * self.ema_cluster_size[dead_codes].unsqueeze(1)
            
            vq_loss = torch.tensor(0.0, device=z.device)
            commitment_loss = F.mse_loss(z, quantized.detach())
        else:
            vq_loss = F.mse_loss(quantized, z.detach())
            commitment_loss = F.mse_loss(z, quantized.detach())
        
        # Straight-through estimator
        quantized = z + (quantized - z).detach()
        
        losses = {
            'vq_loss': vq_loss,
            'commitment_loss': commitment_loss * self.commitment_weight
        }
        
        return quantized, indices, losses

class ParallelVQEncoder(nn.Module):
    """
    并行多码本VQ编码器
    
    将item embedding编码为F个facet token
    """
    
    def __init__(
        self,
        input_dim: int,
        num_facets: int,
        code_dim: int,
        hidden_dims: List[int] = [512, 512],
        dropout: float = 0.1
    ):
        """
        Args:
            input_dim: 输入维度 (text embedding维度)
            num_facets: facet数量 F
            code_dim: code维度 d
            hidden_dims: MLP隐藏层维度
            dropout: dropout率
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.num_facets = num_facets
        self.code_dim = code_dim
        
        # 构建MLP encoder
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # 输出层: 映射到 F*d 维
        layers.append(nn.Linear(prev_dim, num_facets * code_dim))
        
        self.encoder = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: [batch, input_dim] item embedding
        
        Returns:
            [batch, num_facets, code_dim] 编码后的向量
        """
        batch_size = x.shape[0]
        
        # MLP编码
        z = self.encoder(x)  # [batch, F*d]
        
        # reshape为facet形式
        z = z.view(batch_size, self.num_facets, self.code_dim)  # [batch, F, d]
        
        # 【移除】不在encoder输出时normalize，让模型学习合适的scale
        # VectorQuantizer内部会在计算距离时normalize
        
        return z


class ParallelVQDecoder(nn.Module):
    """
    并行多码本VQ解码器
    
    从F个facet token重构原始embedding
    """
    
    def __init__(
        self,
        output_dim: int,
        num_facets: int,
        code_dim: int,
        hidden_dims: List[int] = [512, 512],
        dropout: float = 0.1
    ):
        """
        Args:
            output_dim: 输出维度 (text embedding维度)
            num_facets: facet数量 F
            code_dim: code维度 d
            hidden_dims: MLP隐藏层维度
            dropout: dropout率
        """
        super().__init__()
        
        self.output_dim = output_dim
        self.num_facets = num_facets
        self.code_dim = code_dim
        
        # 构建MLP decoder
        layers = []
        prev_dim = num_facets * code_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.decoder = nn.Sequential(*layers)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            z: [batch, num_facets, code_dim] facet tokens
        
        Returns:
            [batch, output_dim] 重构的embedding
        """
        batch_size = z.shape[0]
        
        # flatten facets
        z = z.view(batch_size, -1)  # [batch, F*d]
        
        # 解码
        x_recon = self.decoder(z)  # [batch, output_dim]
        
        return x_recon


class ParallelMultiCodebookVQ(nn.Module):
    """
    完整的并行多码本VQ模块
    
    包含:
    - Encoder: item embedding -> F个latent向量
    - F个独立的Codebook
    - Decoder: F个量化token -> 重构embedding
    """
    
    def __init__(
        self,
        input_dim: int,
        num_facets: int = 8,
        codebook_size: int = 256,
        code_dim: int = 64,
        encoder_hidden: List[int] = [512, 512],
        decoder_hidden: List[int] = [512, 512],
        commitment_weight: float = 0.25,
        use_ema: bool = True,
        ema_decay: float = 0.99,
        dropout: float = 0.1
    ):
        """
        Args:
            input_dim: 输入维度 (text embedding维度)
            num_facets: facet数量 F
            codebook_size: 每个码本的code数量 M
            code_dim: code维度 d
            encoder_hidden: encoder MLP隐藏层
            decoder_hidden: decoder MLP隐藏层
            commitment_weight: commitment loss权重
            use_ema: 是否使用EMA更新
            ema_decay: EMA衰减率
            dropout: dropout率
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.num_facets = num_facets
        self.codebook_size = codebook_size
        self.code_dim = code_dim
        
        # Encoder
        self.encoder = ParallelVQEncoder(
            input_dim=input_dim,
            num_facets=num_facets,
            code_dim=code_dim,
            hidden_dims=encoder_hidden,
            dropout=dropout
        )
        
        # F个独立的量化器
        self.quantizers = nn.ModuleList([
            VectorQuantizer(
                num_codes=codebook_size,
                code_dim=code_dim,
                commitment_weight=commitment_weight,
                use_ema=use_ema,
                ema_decay=ema_decay
            )
            for _ in range(num_facets)
        ])
        
        # Decoder
        self.decoder = ParallelVQDecoder(
            output_dim=input_dim,
            num_facets=num_facets,
            code_dim=code_dim,
            hidden_dims=decoder_hidden,
            dropout=dropout
        )
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        编码 (不量化)
        
        Args:
            x: [batch, input_dim]
        
        Returns:
            [batch, F, d] 编码后的向量
        """
        return self.encoder(x)
    
    def quantize(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        对编码向量进行量化
        
        Args:
            z: [batch, F, d] 编码后的向量
        
        Returns:
            quantized: [batch, F, d] 量化后的向量
            indices: [batch, F] 选中的code索引
            losses: 损失字典
        """
        batch_size = z.shape[0]
        
        quantized_list = []
        indices_list = []
        total_vq_loss = 0.0
        total_commitment_loss = 0.0
        
        for f in range(self.num_facets):
            z_f = z[:, f, :]  # [batch, d]
            q_f, idx_f, losses_f = self.quantizers[f](z_f)
            
            quantized_list.append(q_f)
            indices_list.append(idx_f)
            total_vq_loss = total_vq_loss + losses_f['vq_loss']
            total_commitment_loss = total_commitment_loss + losses_f['commitment_loss']
        
        quantized = torch.stack(quantized_list, dim=1)  # [batch, F, d]
        indices = torch.stack(indices_list, dim=1)  # [batch, F]
        
        losses = {
            'vq_loss': total_vq_loss / self.num_facets,
            'commitment_loss': total_commitment_loss / self.num_facets
        }
        
        return quantized, indices, losses
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        解码
        
        Args:
            z: [batch, F, d]
        
        Returns:
            [batch, input_dim] 重构的embedding
        """
        return self.decoder(z)
    
    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        完整前向传播
        
        Args:
            x: [batch, input_dim] item embedding
        
        Returns:
            x_recon: [batch, input_dim] 重构的embedding
            quantized: [batch, F, d] 量化后的facet tokens
            indices: [batch, F] code索引
            losses: 损失字典
        """
        # 编码
        z = self.encode(x)  # [batch, F, d]
        
        # 量化
        quantized, indices, losses = self.quantize(z)  # [batch, F, d], [batch, F]
        
        # 解码
        x_recon = self.decode(quantized)  # [batch, input_dim]
        
        # 重构损失
        recon_loss = F.mse_loss(x_recon, x)
        losses['recon_loss'] = recon_loss
        
        # 总损失
        losses['total_loss'] = recon_loss + losses['vq_loss'] + losses['commitment_loss']
        
        return x_recon, quantized, indices, losses
    
    def get_item_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取item的facet tokens (用于推理/缓存)
        
        Args:
            x: [batch, input_dim]
        
        Returns:
            tokens: [batch, F, d]
            indices: [batch, F]
        """
        with torch.no_grad():
            z = self.encode(x)
            quantized, indices, _ = self.quantize(z)
        return quantized, indices
    
    def lookup_tokens(self, indices: torch.Tensor) -> torch.Tensor:
        """
        根据索引查找tokens
        
        Args:
            indices: [batch, F] code索引
        
        Returns:
            [batch, F, d] facet tokens
        """
        batch_size = indices.shape[0]
        tokens = []
        
        for f in range(self.num_facets):
            token_f = self.quantizers[f].codebook(indices[:, f])  # [batch, d]
            tokens.append(token_f)
        
        return torch.stack(tokens, dim=1)  # [batch, F, d]
    
    def get_codebook_usage_stats(self, indices: torch.Tensor) -> Dict[str, float]:
        """
        计算码本使用统计
        
        Args:
            indices: [num_items, F] 所有item的code索引
        
        Returns:
            统计字典
        """
        stats = {}
        num_items = indices.shape[0]
        
        for f in range(self.num_facets):
            codes = indices[:, f].cpu().numpy()
            
            # 使用次数统计
            counts = np.bincount(codes, minlength=self.codebook_size)
            
            # 使用率
            usage_rate = np.sum(counts > 0) / self.codebook_size
            
            # 熵
            probs = counts / counts.sum()
            probs = probs[probs > 0]
            entropy = -np.sum(probs * np.log2(probs + 1e-10))
            
            # 最大code占比
            max_ratio = counts.max() / counts.sum()
            
            stats[f'facet_{f}_usage'] = usage_rate
            stats[f'facet_{f}_entropy'] = entropy
            stats[f'facet_{f}_max_ratio'] = max_ratio
        
        # 平均
        stats['avg_usage'] = np.mean([stats[f'facet_{f}_usage'] for f in range(self.num_facets)])
        stats['avg_entropy'] = np.mean([stats[f'facet_{f}_entropy'] for f in range(self.num_facets)])
        stats['avg_max_ratio'] = np.mean([stats[f'facet_{f}_max_ratio'] for f in range(self.num_facets)])
        
        return stats


# Force exports to use the maintained implementation from the repository root.
ParallelMultiCodebookVQ = _NewParallelMultiCodebookVQ
