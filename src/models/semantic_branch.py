"""
语义分支模块

包含:
1. 用户语义分支: 评论 -> facet-aware聚合 -> learnable queries
2. 物品语义分支: 基于VQ tokens的表示
3. 语义匹配打分: simple / gated
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class FacetAwareAggregator(nn.Module):
    """
    Facet-aware 评论聚合器
    
    对每个facet f，使用注意力机制聚合用户的历史评论:
    α_{r,f} = softmax_r(a_f^T tanh(W_f h_r))
    u_f = Σ_r α_{r,f} * W_f h_r
    """
    
    def __init__(
        self,
        review_dim: int,
        num_facets: int,
        code_dim: int
    ):
        """
        Args:
            review_dim: 评论embedding维度
            num_facets: facet数量 F
            code_dim: 输出维度 d (与VQ code_dim一致)
        """
        super().__init__()
        
        self.review_dim = review_dim
        self.num_facets = num_facets
        self.code_dim = code_dim
        
        # 每个facet有独立的投影矩阵和注意力向量
        self.W = nn.ModuleList([
            nn.Linear(review_dim, code_dim) for _ in range(num_facets)
        ])
        self.a = nn.ParameterList([
            nn.Parameter(torch.randn(code_dim)) for _ in range(num_facets)
        ])
        
        # 初始化
        for i in range(num_facets):
            nn.init.xavier_normal_(self.W[i].weight)
            nn.init.zeros_(self.W[i].bias)
            nn.init.normal_(self.a[i], std=0.01)
    
    def forward(
        self,
        review_embs: torch.Tensor,
        review_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            review_embs: [batch, max_reviews, review_dim] 评论embedding
            review_mask: [batch, max_reviews] bool, True表示有效评论
        
        Returns:
            U_sem: [batch, F, d] 用户语义表示
        """
        batch_size = review_embs.shape[0]
        max_reviews = review_embs.shape[1]
        device = review_embs.device
        
        u_facets = []
        
        for f in range(self.num_facets):
            # 投影: [batch, max_reviews, d]
            h_proj = self.W[f](review_embs)
            
            # 计算注意力分数: [batch, max_reviews]
            attn_scores = torch.tanh(h_proj) @ self.a[f]
            
            # Mask无效位置
            attn_scores = attn_scores.masked_fill(~review_mask, float('-inf'))
            
            # Softmax
            attn_weights = F.softmax(attn_scores, dim=1)  # [batch, max_reviews]
            
            # 处理全部mask的情况
            attn_weights = attn_weights.masked_fill(torch.isnan(attn_weights), 0.0)
            
            # 加权聚合: [batch, d]
            u_f = (attn_weights.unsqueeze(-1) * h_proj).sum(dim=1)
            u_facets.append(u_f)
        
        U_sem = torch.stack(u_facets, dim=1)  # [batch, F, d]
        
        return U_sem


class LearnableQueryModule(nn.Module):
    """
    Learnable Queries + Cross-Attention
    
    使用K个全局共享的learnable queries，通过cross-attention
    与用户的facet表示交互，生成用户特定的queries
    """
    
    def __init__(
        self,
        num_queries: int,
        num_facets: int,
        code_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        """
        Args:
            num_queries: query数量 K
            num_facets: facet数量 F
            code_dim: 维度 d
            num_heads: cross-attention头数
            dropout: dropout率
        """
        super().__init__()
        
        self.num_queries = num_queries
        self.num_facets = num_facets
        self.code_dim = code_dim
        
        # Learnable queries: [K, d]
        self.query_tokens = nn.Parameter(torch.randn(num_queries, code_dim))
        nn.init.normal_(self.query_tokens, std=0.02)
        
        # Cross-attention: Q=queries, K=V=U_sem
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=code_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.layernorm = nn.LayerNorm(code_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, U_sem: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            U_sem: [batch, F, d] 用户语义表示
        
        Returns:
            Q_u: [batch, K, d] 用户特定queries
        """
        batch_size = U_sem.shape[0]
        
        # 扩展queries到batch: [batch, K, d]
        queries = self.query_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Cross-attention
        # Q: [batch, K, d], K/V: [batch, F, d]
        Q_u, _ = self.cross_attn(queries, U_sem, U_sem)
        
        # Residual + LayerNorm
        Q_u = self.layernorm(queries + self.dropout(Q_u))
        
        return Q_u


class SemanticMatcher(nn.Module):
    """
    语义匹配模块
    
    计算用户queries与物品facet tokens之间的匹配分数
    """
    
    def __init__(
        self,
        num_queries: int,
        num_facets: int,
        code_dim: int,
        score_type: str = "gated",
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        """
        Args:
            num_queries: query数量 K
            num_facets: facet数量 F
            code_dim: 维度 d
            score_type: "simple" 或 "gated"
            num_heads: cross-attention头数
            dropout: dropout率
        """
        super().__init__()
        
        self.num_queries = num_queries
        self.num_facets = num_facets
        self.code_dim = code_dim
        self.score_type = score_type
        
        # Cross-attention: Q=Q_u, K/V=T_i
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=code_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        if score_type == "gated":
            # Gated scoring: β_k = softmax(MLP([q|a|q⊙a]))
            self.gate_mlp = nn.Sequential(
                nn.Linear(code_dim * 3, code_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(code_dim, 1)
            )
    
    def forward(
        self,
        Q_u: torch.Tensor,
        T_i: torch.Tensor
    ) -> torch.Tensor:
        """
        计算语义匹配分数
        
        Args:
            Q_u: [batch, K, d] 用户queries
            T_i: [batch, F, d] 物品facet tokens
        
        Returns:
            s_sem: [batch] 语义匹配分数
        """
        batch_size = Q_u.shape[0]
        
        # Cross-attention: A_{u,i} ∈ [batch, K, d]
        A_ui, _ = self.cross_attn(Q_u, T_i, T_i)
        
        if self.score_type == "simple":
            # Simple: s_sem = Σ_k q_{u,k}^T a_{u,i,k}
            scores = (Q_u * A_ui).sum(dim=-1)  # [batch, K]
            s_sem = scores.sum(dim=1)  # [batch]
        
        else:  # gated
            # Gated: β_k = softmax(MLP([q|a|q⊙a])), s_sem = Σ_k β_k * (q^T a)
            
            # 拼接特征: [batch, K, 3d]
            concat_feat = torch.cat([Q_u, A_ui, Q_u * A_ui], dim=-1)
            
            # 计算gate: [batch, K, 1]
            gate_logits = self.gate_mlp(concat_feat)
            beta = F.softmax(gate_logits, dim=1)  # [batch, K, 1]
            
            # 加权得分
            scores = (Q_u * A_ui).sum(dim=-1, keepdim=True)  # [batch, K, 1]
            s_sem = (beta * scores).sum(dim=1).squeeze(-1)  # [batch]
        
        return s_sem
    
    def forward_batch_items(
        self,
        Q_u: torch.Tensor,
        T_items: torch.Tensor
    ) -> torch.Tensor:
        """
        对batch中的多个候选item计算分数
        
        Args:
            Q_u: [batch, K, d] 用户queries
            T_items: [batch, num_items, F, d] 候选items的facet tokens
        
        Returns:
            s_sem: [batch, num_items] 语义匹配分数
        """
        batch_size = Q_u.shape[0]
        num_items = T_items.shape[1]
        
        scores = []
        for i in range(num_items):
            T_i = T_items[:, i, :, :]  # [batch, F, d]
            s_i = self.forward(Q_u, T_i)  # [batch]
            scores.append(s_i)
        
        return torch.stack(scores, dim=1)  # [batch, num_items]


class UserSemanticBranch(nn.Module):
    """
    用户语义分支
    
    评论 -> Facet-aware聚合 -> Learnable Queries
    """
    
    def __init__(
        self,
        review_dim: int,
        num_facets: int,
        code_dim: int,
        num_queries: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.facet_aggregator = FacetAwareAggregator(
            review_dim=review_dim,
            num_facets=num_facets,
            code_dim=code_dim
        )
        
        self.query_module = LearnableQueryModule(
            num_queries=num_queries,
            num_facets=num_facets,
            code_dim=code_dim,
            num_heads=num_heads,
            dropout=dropout
        )
    
    def forward(
        self,
        review_embs: torch.Tensor,
        review_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            review_embs: [batch, max_reviews, review_dim]
            review_mask: [batch, max_reviews]
        
        Returns:
            U_sem: [batch, F, d] 用户语义表示
            Q_u: [batch, K, d] 用户queries
        """
        U_sem = self.facet_aggregator(review_embs, review_mask)
        Q_u = self.query_module(U_sem)

        # No valid reviews means no personalized semantic signal.
        has_reviews = review_mask.any(dim=1, keepdim=True).unsqueeze(-1).float()
        U_sem = U_sem * has_reviews
        Q_u = Q_u * has_reviews
        
        return U_sem, Q_u


class DirectSemanticMatcher(nn.Module):
    """
    直接语义匹配（baseline）
    
    不使用VQ和queries，直接计算用户评论表示与item表示的相似度
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256
    ):
        super().__init__()
        
        # 用户评论聚合
        self.review_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Item编码
        self.item_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def forward(
        self,
        review_embs: torch.Tensor,
        review_mask: torch.Tensor,
        item_embs: torch.Tensor
    ) -> torch.Tensor:
        """
        计算语义匹配分数
        
        Args:
            review_embs: [batch, max_reviews, dim]
            review_mask: [batch, max_reviews]
            item_embs: [batch, dim] 或 [batch, num_items, dim]
        
        Returns:
            分数
        """
        # 平均池化评论
        mask = review_mask.unsqueeze(-1).float()
        review_sum = (review_embs * mask).sum(dim=1)
        review_count = mask.sum(dim=1).clamp(min=1)
        review_mean = review_sum / review_count  # [batch, dim]
        
        # 编码
        user_repr = self.review_encoder(review_mean)  # [batch, hidden_dim]
        has_reviews = (review_mask.sum(dim=1, keepdim=True) > 0).float()
        user_repr = user_repr * has_reviews
        
        if item_embs.dim() == 2:
            item_repr = self.item_encoder(item_embs)  # [batch, hidden_dim]
            score = (user_repr * item_repr).sum(dim=-1)  # [batch]
        else:
            item_repr = self.item_encoder(item_embs)  # [batch, num_items, hidden_dim]
            score = (user_repr.unsqueeze(1) * item_repr).sum(dim=-1)  # [batch, num_items]
        
        return score


class DiversityRegularizer(nn.Module):
    """
    多样性正则化
    
    对learnable queries施加正则，鼓励不同query学习不同的信息
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, Q: torch.Tensor) -> torch.Tensor:
        """
        计算多样性正则损失
        
        Args:
            Q: [batch, K, d] 或 [K, d] queries
        
        Returns:
            diversity loss (越小越好)
        """
        if Q.dim() == 2:
            Q = Q.unsqueeze(0)
        
        # 归一化
        Q_norm = F.normalize(Q, p=2, dim=-1)  # [batch, K, d]
        
        # 计算成对相似度
        sim_matrix = Q_norm @ Q_norm.transpose(-1, -2)  # [batch, K, K]
        
        # 去除对角线
        K = Q.shape[1]
        mask = ~torch.eye(K, dtype=torch.bool, device=Q.device)
        
        # 平均非对角线相似度（希望最小化）
        div_loss = sim_matrix[:, mask].mean()
        
        return div_loss


class AlignmentLoss(nn.Module):
    """
    对齐损失 (InfoNCE)
    
    对齐item的语义表示(VQ tokens)与协同表示(ID embedding)
    """
    
    def __init__(
        self,
        semantic_dim: int,
        collab_dim: int,
        tau: float = 0.07
    ):
        """
        Args:
            semantic_dim: 语义表示维度 (F*d)
            collab_dim: 协同表示维度 (d_model)
            tau: 温度系数
        """
        super().__init__()
        
        self.tau = tau
        
        # 投影到相同维度
        proj_dim = min(semantic_dim, collab_dim)
        self.sem_proj = nn.Linear(semantic_dim, proj_dim)
        self.collab_proj = nn.Linear(collab_dim, proj_dim)
    
    def forward(
        self,
        sem_repr: torch.Tensor,
        collab_repr: torch.Tensor
    ) -> torch.Tensor:
        """
        计算对齐损失
        
        Args:
            sem_repr: [batch, F, d] 语义表示
            collab_repr: [batch, d_model] 协同表示
        
        Returns:
            InfoNCE loss
        """
        batch_size = sem_repr.shape[0]
        
        # 展平语义表示
        sem_flat = sem_repr.view(batch_size, -1)  # [batch, F*d]
        
        # 投影
        z_sem = F.normalize(self.sem_proj(sem_flat), p=2, dim=-1)  # [batch, proj_dim]
        z_collab = F.normalize(self.collab_proj(collab_repr), p=2, dim=-1)
        
        # 计算相似度矩阵
        sim = z_sem @ z_collab.t() / self.tau  # [batch, batch]
        
        # 对角线是正例
        labels = torch.arange(batch_size, device=sem_repr.device)
        
        # 双向InfoNCE
        loss = (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels)) / 2
        
        return loss
