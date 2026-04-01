"""
SASRec (Self-Attentive Sequential Recommendation) 模块

协同交互分支：对用户历史item ID序列建模
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class PointWiseFeedForward(nn.Module):
    """Position-wise Feed-Forward Network"""
    
    def __init__(self, hidden_units: int, dropout_rate: float = 0.2):
        super().__init__()
        
        self.conv1 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = nn.Dropout(p=dropout_rate)
    
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: [batch, seq_len, hidden_units]
        
        Returns:
            [batch, seq_len, hidden_units]
        """
        outputs = self.dropout2(
            self.conv2(
                self.relu(
                    self.dropout1(
                        self.conv1(inputs.transpose(-1, -2))
                    )
                )
            )
        )
        outputs = outputs.transpose(-1, -2)
        return outputs


class SASRecEncoder(nn.Module):
    """
    SASRec编码器
    
    使用Transformer encoder对用户历史序列建模
    """
    
    def __init__(
        self,
        num_items: int,
        max_len: int = 20,
        d_model: int = 128,
        num_layers: int = 2,
        num_heads: int = 2,
        dropout: float = 0.2,
        norm_first: bool = True
    ):
        """
        Args:
            num_items: item数量
            max_len: 序列最大长度
            d_model: 隐藏维度
            num_layers: Transformer层数
            num_heads: 注意力头数
            dropout: dropout率
            norm_first: 是否使用pre-norm
        """
        super().__init__()
        
        self.num_items = num_items
        self.max_len = max_len
        self.d_model = d_model
        self.num_layers = num_layers
        self.norm_first = norm_first
        
        # Item embedding (0作为padding)
        self.item_emb = nn.Embedding(num_items + 1, d_model, padding_idx=0)
        
        # Position embedding
        self.pos_emb = nn.Embedding(max_len + 1, d_model, padding_idx=0)
        
        # Embedding dropout
        self.emb_dropout = nn.Dropout(p=dropout)
        
        # Transformer layers
        self.attention_layernorms = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        self.forward_layernorms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()
        
        for _ in range(num_layers):
            self.attention_layernorms.append(nn.LayerNorm(d_model, eps=1e-8))
            self.attention_layers.append(
                nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=False)
            )
            self.forward_layernorms.append(nn.LayerNorm(d_model, eps=1e-8))
            self.forward_layers.append(PointWiseFeedForward(d_model, dropout))
        
        # Final layer norm
        self.last_layernorm = nn.LayerNorm(d_model, eps=1e-8)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for name, param in self.named_parameters():
            try:
                nn.init.xavier_normal_(param.data)
            except:
                pass
        
        # padding位置的embedding为0
        self.pos_emb.weight.data[0, :] = 0
        self.item_emb.weight.data[0, :] = 0
    
    def forward(
        self,
        log_seqs: torch.Tensor,
        return_all_hidden: bool = False
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            log_seqs: [batch, max_len] item序列 (0为padding)
            return_all_hidden: 是否返回所有位置的hidden state
        
        Returns:
            如果return_all_hidden:
                [batch, max_len, d_model] 所有位置的表示
            否则:
                [batch, d_model] 最后一个位置的表示
        """
        batch_size = log_seqs.shape[0]
        seq_len = log_seqs.shape[1]
        device = log_seqs.device
        
        # Item embedding
        seqs = self.item_emb(log_seqs)  # [batch, seq_len, d_model]
        seqs *= self.d_model ** 0.5  # scale
        
        # Position embedding
        positions = torch.arange(1, seq_len + 1, device=device).unsqueeze(0)  # [1, seq_len]
        positions = positions * (log_seqs != 0).long()  # padding位置为0
        seqs = seqs + self.pos_emb(positions)
        
        seqs = self.emb_dropout(seqs)
        
        # Causal mask
        attention_mask = ~torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
        
        # Transformer layers
        for i in range(self.num_layers):
            # transpose for MultiheadAttention: [seq_len, batch, d_model]
            seqs = seqs.transpose(0, 1)
            
            if self.norm_first:
                # Pre-norm
                x = self.attention_layernorms[i](seqs)
                mha_output, _ = self.attention_layers[i](x, x, x, attn_mask=attention_mask)
                seqs = seqs + mha_output
                seqs = seqs.transpose(0, 1)  # [batch, seq_len, d_model]
                seqs = seqs + self.forward_layers[i](self.forward_layernorms[i](seqs))
            else:
                # Post-norm
                mha_output, _ = self.attention_layers[i](seqs, seqs, seqs, attn_mask=attention_mask)
                seqs = self.attention_layernorms[i](seqs + mha_output)
                seqs = seqs.transpose(0, 1)
                seqs = self.forward_layernorms[i](seqs + self.forward_layers[i](seqs))
        
        log_feats = self.last_layernorm(seqs)  # [batch, seq_len, d_model]
        
        if return_all_hidden:
            return log_feats
        else:
            # 只返回最后一个位置
            return log_feats[:, -1, :]  # [batch, d_model]
    
    def get_item_embeddings(self, item_ids: torch.Tensor) -> torch.Tensor:
        """
        获取item embedding
        
        Args:
            item_ids: [batch] 或 [batch, num_items]
        
        Returns:
            对应的embedding
        """
        return self.item_emb(item_ids)


class SASRec(nn.Module):
    """
    完整的SASRec模型
    
    用于协同交互分支的打分
    """
    
    def __init__(
        self,
        num_items: int,
        max_len: int = 20,
        d_model: int = 128,
        num_layers: int = 2,
        num_heads: int = 2,
        dropout: float = 0.2,
        norm_first: bool = True
    ):
        super().__init__()
        
        self.encoder = SASRecEncoder(
            num_items=num_items,
            max_len=max_len,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            norm_first=norm_first
        )
        
        self.num_items = num_items
        self.d_model = d_model
    
    def forward(
        self,
        log_seqs: torch.Tensor,
        pos_items: Optional[torch.Tensor] = None,
        neg_items: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, ...]:
        """
        训练时的前向传播
        
        Args:
            log_seqs: [batch, max_len] item序列
            pos_items: [batch] 或 [batch, max_len] 正例item
            neg_items: [batch, num_neg] 负例item
        
        Returns:
            user_repr: [batch, d_model] 用户表示
            pos_logits: 正例分数 (如果提供pos_items)
            neg_logits: 负例分数 (如果提供neg_items)
        """
        # 获取用户表示
        user_repr = self.encoder(log_seqs, return_all_hidden=False)  # [batch, d_model]
        
        results = [user_repr]
        
        if pos_items is not None:
            pos_embs = self.encoder.get_item_embeddings(pos_items)  # [batch, d_model] 或 [batch, max_len, d_model]
            if pos_embs.dim() == 2:
                pos_logits = (user_repr * pos_embs).sum(dim=-1)  # [batch]
            else:
                # 序列训练模式
                all_hidden = self.encoder(log_seqs, return_all_hidden=True)  # [batch, max_len, d_model]
                pos_logits = (all_hidden * pos_embs).sum(dim=-1)  # [batch, max_len]
            results.append(pos_logits)
        
        if neg_items is not None:
            neg_embs = self.encoder.get_item_embeddings(neg_items)  # [batch, num_neg, d_model]
            if neg_embs.dim() == 2:
                neg_logits = (user_repr * neg_embs).sum(dim=-1)
            else:
                neg_logits = user_repr.unsqueeze(1) @ neg_embs.transpose(1, 2)  # [batch, 1, num_neg]
                neg_logits = neg_logits.squeeze(1)  # [batch, num_neg]
            results.append(neg_logits)
        
        return tuple(results)
    
    def predict(
        self,
        log_seqs: torch.Tensor,
        candidate_items: torch.Tensor
    ) -> torch.Tensor:
        """
        预测候选item的分数
        
        Args:
            log_seqs: [batch, max_len] item序列
            candidate_items: [batch, num_candidates] 候选item
        
        Returns:
            [batch, num_candidates] 分数
        """
        # 用户表示
        user_repr = self.encoder(log_seqs, return_all_hidden=False)  # [batch, d_model]
        
        # 候选item embedding
        cand_embs = self.encoder.get_item_embeddings(candidate_items)  # [batch, num_cands, d_model]
        
        # 计算分数
        logits = user_repr.unsqueeze(1) @ cand_embs.transpose(1, 2)  # [batch, 1, num_cands]
        logits = logits.squeeze(1)  # [batch, num_cands]
        
        return logits
    
    def get_user_repr(self, log_seqs: torch.Tensor) -> torch.Tensor:
        """获取用户表示"""
        return self.encoder(log_seqs, return_all_hidden=False)
    
    def get_item_emb(self) -> nn.Embedding:
        """获取item embedding层"""
        return self.encoder.item_emb
