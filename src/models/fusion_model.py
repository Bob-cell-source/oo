"""
融合模型

将SASRec协同分支与语义分支融合
支持多种模型变体用于消融实验
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from .sasrec import SASRec
from .semantic_branch import (
    UserSemanticBranch,
    SemanticMatcher,
    DirectSemanticMatcher,
    DiversityRegularizer,
    AlignmentLoss
)


class SemanticSASRec(nn.Module):
    """
    语义增强SASRec
    
    融合三条分支:
    1. 协同分支 (SASRec)
    2. 用户语义分支 (评论 -> queries)
    3. 物品语义分支 (VQ tokens)
    
    支持的模型变体:
    - sasrec_only: 仅SASRec
    - sasrec_semantic_baseline: SASRec + 直接语义匹配
    - sasrec_vq_simple: SASRec + VQ + simple score
    - full: 完整模型 (SASRec + VQ + queries + gated score)
    """
    
    def __init__(
        self,
        num_items: int,
        num_users: int,
        max_len: int = 20,
        d_model: int = 128,
        sasrec_layers: int = 2,
        sasrec_heads: int = 2,
        dropout: float = 0.2,
        # VQ相关
        num_facets: int = 8,
        code_dim: int = 64,
        # 语义分支相关
        review_dim: int = 384,
        num_queries: int = 4,
        semantic_score: str = "gated",
        # 融合相关
        lambda_fusion: float = 1.0,
        use_learned_gate: bool = False,
        # 损失相关
        lambda_align: float = 0.1,
        lambda_div: float = 0.01,
        tau: float = 0.07,
        # 模型变体
        variant: str = "full",
        # 预计算的item tokens (可选)
        item_tokens: Optional[torch.Tensor] = None
    ):
        """
        Args:
            num_items: item数量
            num_users: 用户数量
            max_len: 序列最大长度
            d_model: SASRec隐藏维度
            sasrec_layers: SASRec层数
            sasrec_heads: SASRec头数
            dropout: dropout率
            num_facets: facet数量 F
            code_dim: code维度 d
            review_dim: 评论embedding维度
            num_queries: learnable queries数量 K
            semantic_score: "simple" 或 "gated"
            lambda_fusion: 语义分数融合权重
            use_learned_gate: 是否使用学习的gate
            lambda_align: 对齐损失权重
            lambda_div: 多样性正则权重
            tau: 温度系数
            variant: 模型变体
            item_tokens: [num_items+1, F, d] 预计算的item tokens
        """
        super().__init__()
        
        self.num_items = num_items
        self.num_users = num_users
        self.variant = variant
        self.lambda_fusion = lambda_fusion
        self.use_learned_gate = use_learned_gate
        self.lambda_align = lambda_align
        self.lambda_div = lambda_div
        
        # 协同分支 (SASRec)
        self.sasrec = SASRec(
            num_items=num_items,
            max_len=max_len,
            d_model=d_model,
            num_layers=sasrec_layers,
            num_heads=sasrec_heads,
            dropout=dropout,
            norm_first=True
        )
        
        # 根据变体初始化不同组件
        if variant == "sasrec_only":
            # 仅SASRec，不需要语义分支
            pass
        
        elif variant == "sasrec_semantic_baseline":
            # SASRec + 直接语义匹配
            self.direct_matcher = DirectSemanticMatcher(
                input_dim=review_dim,
                hidden_dim=d_model
            )
            # 需要item embedding (从文本embedding)
            self.register_buffer('item_text_embs', torch.zeros(num_items + 1, review_dim))
        
        elif variant in ["sasrec_vq_simple", "full"]:
            # 完整语义分支
            self.user_semantic = UserSemanticBranch(
                review_dim=review_dim,
                num_facets=num_facets,
                code_dim=code_dim,
                num_queries=num_queries,
                num_heads=4,
                dropout=dropout
            )
            
            score_type = "simple" if variant == "sasrec_vq_simple" else semantic_score
            self.semantic_matcher = SemanticMatcher(
                num_queries=num_queries,
                num_facets=num_facets,
                code_dim=code_dim,
                score_type=score_type,
                num_heads=4,
                dropout=dropout
            )
            
            # 注册item tokens buffer
            if item_tokens is not None:
                self.register_buffer('item_tokens', item_tokens)
            else:
                self.register_buffer('item_tokens', torch.zeros(num_items + 1, num_facets, code_dim))
            
            # 多样性正则
            self.diversity_reg = DiversityRegularizer()
            
            # 对齐损失
            if lambda_align > 0:
                self.alignment_loss = AlignmentLoss(
                    semantic_dim=num_facets * code_dim,
                    collab_dim=d_model,
                    tau=tau
                )
        
        # 学习的融合gate (可选)
        if use_learned_gate:
            self.fusion_gate = nn.Sequential(
                nn.Linear(3, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid()
            )
        
        self.num_facets = num_facets
        self.code_dim = code_dim
        self.d_model = d_model
    
    def set_item_tokens(self, item_tokens: torch.Tensor):
        """设置预计算的item tokens"""
        self.item_tokens = item_tokens.to(self.item_tokens.device)
    
    def set_item_text_embs(self, item_text_embs: torch.Tensor):
        """设置item文本embedding (用于baseline)"""
        if hasattr(self, 'item_text_embs'):
            self.item_text_embs = item_text_embs.to(self.item_text_embs.device)
    
    def forward(
        self,
        log_seqs: torch.Tensor,
        target_items: torch.Tensor,
        neg_items: torch.Tensor,
        review_embs: Optional[torch.Tensor] = None,
        review_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        训练时的前向传播
        
        Args:
            log_seqs: [batch, max_len] 历史item序列
            target_items: [batch] 目标item
            neg_items: [batch, num_neg] 负例item
            review_embs: [batch, max_reviews, review_dim] 评论embedding
            review_mask: [batch, max_reviews] 评论mask
        
        Returns:
            包含各种分数和损失的字典
        """
        batch_size = log_seqs.shape[0]
        num_neg = neg_items.shape[1]
        
        # 协同分支
        user_repr = self.sasrec.get_user_repr(log_seqs)  # [batch, d_model]
        
        # 协同分数
        all_items = torch.cat([target_items.unsqueeze(1), neg_items], dim=1)  # [batch, 1+num_neg]
        s_collab = self.sasrec.predict(log_seqs, all_items)  # [batch, 1+num_neg]
        
        results = {
            'user_repr': user_repr,
            's_collab': s_collab,
            's_collab_pos': s_collab[:, 0],
            's_collab_neg': s_collab[:, 1:]
        }
        
        if self.variant == "sasrec_only":
            # 仅协同分数
            results['s_total'] = s_collab
            results['s_total_pos'] = results['s_collab_pos']
            results['s_total_neg'] = results['s_collab_neg']
        
        elif self.variant == "sasrec_semantic_baseline":
            # 直接语义匹配
            item_embs = self.item_text_embs[all_items]  # [batch, 1+num_neg, dim]
            s_sem = self.direct_matcher(review_embs, review_mask, item_embs)  # [batch, 1+num_neg]
            
            results['s_semantic'] = s_sem
            results['s_semantic_pos'] = s_sem[:, 0]
            results['s_semantic_neg'] = s_sem[:, 1:]
            
            # 融合
            lambda_val = self._get_fusion_lambda(user_repr, review_mask)
            results['s_total'] = s_collab + lambda_val * s_sem
            results['s_total_pos'] = results['s_total'][:, 0]
            results['s_total_neg'] = results['s_total'][:, 1:]
        
        elif self.variant in ["sasrec_vq_simple", "full"]:
            # 用户语义分支
            U_sem, Q_u = self.user_semantic(review_embs, review_mask)
            
            results['U_sem'] = U_sem
            results['Q_u'] = Q_u
            
            # 获取item tokens
            item_tokens = self.item_tokens[all_items]  # [batch, 1+num_neg, F, d]
            
            # 语义匹配分数
            s_sem = self.semantic_matcher.forward_batch_items(Q_u, item_tokens)  # [batch, 1+num_neg]
            
            results['s_semantic'] = s_sem
            results['s_semantic_pos'] = s_sem[:, 0]
            results['s_semantic_neg'] = s_sem[:, 1:]
            
            # 融合
            lambda_val = self._get_fusion_lambda(user_repr, review_mask)
            results['lambda'] = lambda_val
            results['s_total'] = s_collab + lambda_val * s_sem
            results['s_total_pos'] = results['s_total'][:, 0]
            results['s_total_neg'] = results['s_total'][:, 1:]
            
            # 多样性损失
            div_loss = self.diversity_reg(Q_u)
            results['div_loss'] = div_loss
            
            # 对齐损失
            if self.lambda_align > 0:
                # 使用正例item的语义表示
                pos_tokens = item_tokens[:, 0, :, :]  # [batch, F, d]
                pos_item_id_emb = self.sasrec.get_item_emb()(target_items)  # [batch, d_model]
                align_loss = self.alignment_loss(pos_tokens, pos_item_id_emb)
                results['align_loss'] = align_loss
        
        return results
    
    def _get_fusion_lambda(
        self,
        user_repr: torch.Tensor,
        review_mask: Optional[torch.Tensor]
    ) -> torch.Tensor | float:
        """获取融合系数"""
        if review_mask is None:
            if not self.use_learned_gate:
                return self.lambda_fusion

            batch_size = user_repr.shape[0]
            gate_input = torch.cat([
                user_repr.norm(dim=-1, keepdim=True),
                torch.zeros(batch_size, 1, device=user_repr.device),
                torch.ones(batch_size, 1, device=user_repr.device)
            ], dim=-1)
            return self.fusion_gate(gate_input)

        has_reviews = review_mask.any(dim=1, keepdim=True).float()

        if not self.use_learned_gate:
            return has_reviews * self.lambda_fusion
        
        batch_size = user_repr.shape[0]
        
        # 特征: [seq_len, num_reviews, ||p_u||]
        # 简化: 只用用户表示的范数
        user_norm = user_repr.norm(dim=-1, keepdim=True)  # [batch, 1]
        
        if review_mask is not None:
            num_reviews = review_mask.sum(dim=1, keepdim=True).float()
        else:
            num_reviews = torch.zeros(batch_size, 1, device=user_repr.device)
        
        # 简化的gate输入
        gate_input = torch.cat([
            user_norm,
            num_reviews,
            torch.ones(batch_size, 1, device=user_repr.device)  # bias
        ], dim=-1)  # [batch, 3]
        
        lambda_val = self.fusion_gate(gate_input)  # [batch, 1]

        return lambda_val * has_reviews
    
    def predict(
        self,
        log_seqs: torch.Tensor,
        candidate_items: torch.Tensor,
        review_embs: Optional[torch.Tensor] = None,
        review_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        预测候选item的分数
        
        Args:
            log_seqs: [batch, max_len]
            candidate_items: [batch, num_candidates]
            review_embs: [batch, max_reviews, review_dim]
            review_mask: [batch, max_reviews]
        
        Returns:
            [batch, num_candidates] 分数
        """
        # 协同分数
        s_collab = self.sasrec.predict(log_seqs, candidate_items)
        
        if self.variant == "sasrec_only":
            return s_collab
        
        elif self.variant == "sasrec_semantic_baseline":
            item_embs = self.item_text_embs[candidate_items]
            s_sem = self.direct_matcher(review_embs, review_mask, item_embs)
            return s_collab + self.lambda_fusion * s_sem
        
        elif self.variant in ["sasrec_vq_simple", "full"]:
            U_sem, Q_u = self.user_semantic(review_embs, review_mask)
            item_tokens = self.item_tokens[candidate_items]
            s_sem = self.semantic_matcher.forward_batch_items(Q_u, item_tokens)
            return s_collab + self.lambda_fusion * s_sem
    
    def compute_loss(
        self,
        results: Dict[str, torch.Tensor],
        loss_type: str = "sampled_softmax"
    ) -> Dict[str, torch.Tensor]:
        """
        计算训练损失
        
        Args:
            results: forward返回的结果
            loss_type: "sampled_softmax" 或 "bpr"
        
        Returns:
            损失字典
        """
        s_pos = results['s_total_pos']  # [batch]
        s_neg = results['s_total_neg']  # [batch, num_neg]
        
        if loss_type == "sampled_softmax":
            # Sampled softmax: -log(exp(s_pos) / (exp(s_pos) + Σexp(s_neg)))
            logits = torch.cat([s_pos.unsqueeze(1), s_neg], dim=1)  # [batch, 1+num_neg]
            labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
            rec_loss = F.cross_entropy(logits, labels)
        
        else:  # bpr
            # BPR: -log(sigmoid(s_pos - s_neg))
            diff = s_pos.unsqueeze(1) - s_neg  # [batch, num_neg]
            rec_loss = -F.logsigmoid(diff).mean()
        
        losses = {'rec_loss': rec_loss}
        total_loss = rec_loss
        
        # 添加正则损失
        if 'div_loss' in results:
            div_loss = results['div_loss']
            losses['div_loss'] = div_loss
            total_loss = total_loss + self.lambda_div * div_loss
        
        if 'align_loss' in results:
            align_loss = results['align_loss']
            losses['align_loss'] = align_loss
            total_loss = total_loss + self.lambda_align * align_loss
        
        losses['total_loss'] = total_loss
        
        return losses


class ModelFactory:
    """模型工厂类"""
    
    @staticmethod
    def create_model(config: dict, item_tokens: Optional[torch.Tensor] = None) -> SemanticSASRec:
        """
        根据配置创建模型
        
        Args:
            config: 配置字典
            item_tokens: 预计算的item tokens
        
        Returns:
            模型实例
        """
        model_config = config.get('model', {})
        data_config = config.get('data', {})
        vq_config = config.get('vq', {})
        
        return SemanticSASRec(
            num_items=config.get('num_items', 10000),
            num_users=config.get('num_users', 1000),
            max_len=data_config.get('max_len', 20),
            d_model=model_config.get('d_model', 128),
            sasrec_layers=model_config.get('sasrec_layers', 2),
            sasrec_heads=model_config.get('sasrec_heads', 2),
            dropout=model_config.get('dropout', 0.2),
            num_facets=vq_config.get('num_facets', 8),
            code_dim=vq_config.get('code_dim', 64),
            review_dim=config.get('embedding', {}).get('dim', 384),
            num_queries=model_config.get('num_queries', 4),
            semantic_score=model_config.get('semantic_score', 'gated'),
            lambda_fusion=model_config.get('lambda_fusion', 1.0),
            use_learned_gate=model_config.get('use_learned_gate', False),
            lambda_align=model_config.get('lambda_align', 0.1),
            lambda_div=model_config.get('lambda_div', 0.01),
            tau=model_config.get('tau', 0.07),
            variant=model_config.get('variant', 'full'),
            item_tokens=item_tokens
        )
