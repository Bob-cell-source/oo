import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EventMemoryBuilder(nn.Module):
    """Build comment-aware event memory from history items and aligned reviews."""

    def __init__(
        self,
        review_dim: int,
        code_dim: int,
        max_len: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.code_dim = code_dim
        self.max_len = max_len

        self.review_proj = nn.Linear(review_dim, code_dim)
        self.item_proj = nn.Linear(code_dim, code_dim)
        self.no_review = nn.Parameter(torch.zeros(code_dim))
        self.review_flag_emb = nn.Embedding(2, code_dim)
        self.recency_emb = nn.Embedding(max_len + 1, code_dim, padding_idx=0)
        self.layernorm = nn.LayerNorm(code_dim)
        self.dropout = nn.Dropout(dropout)

        nn.init.normal_(self.no_review, std=0.02)

    def _build_recency_ids(self, history_mask: torch.Tensor) -> torch.Tensor:
        max_len = history_mask.shape[1]
        base = torch.arange(max_len, 0, -1, device=history_mask.device).unsqueeze(0)
        return base * history_mask.long()

    def forward(
        self,
        history_item_summary: torch.Tensor,
        step_review_embs: torch.Tensor,
        step_review_mask: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        review_repr = self.review_proj(step_review_embs)
        no_review = self.no_review.view(1, 1, -1)
        review_repr = torch.where(step_review_mask.unsqueeze(-1), review_repr, no_review)

        review_flag_ids = (step_review_mask & history_mask).long()
        recency_ids = self._build_recency_ids(history_mask)

        memory = (
            self.item_proj(history_item_summary)
            + review_repr
            + self.review_flag_emb(review_flag_ids)
            + self.recency_emb(recency_ids)
        )
        memory = self.layernorm(self.dropout(memory))
        memory = memory * history_mask.unsqueeze(-1).float()

        history_len = history_mask.sum(dim=1, keepdim=True).float().clamp(min=1.0)
        reviewed_mask = step_review_mask & history_mask
        review_count = reviewed_mask.sum(dim=1, keepdim=True).float()
        review_coverage = review_count / history_len

        recency_float = recency_ids.float()
        fill_value = torch.full_like(recency_float, float(self.max_len + 1))
        review_recency = torch.where(reviewed_mask, recency_float, fill_value)
        min_review_dist = review_recency.min(dim=1, keepdim=True).values
        has_review = reviewed_mask.any(dim=1, keepdim=True).float()
        freshness = ((self.max_len + 1 - min_review_dist) / max(1, self.max_len)) * has_review
        history_density = history_len / max(1, self.max_len)

        state_features = torch.cat([review_coverage, freshness, history_density], dim=-1)
        return memory, state_features


class GlobalSlotQueryEncoder(nn.Module):
    """Read stable preference and multiple interests from event memory."""

    def __init__(
        self,
        code_dim: int,
        num_queries: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.code_dim = code_dim
        self.num_queries = num_queries

        self.global_query = nn.Parameter(torch.randn(1, code_dim) * 0.02)
        self.slot_queries = nn.Parameter(torch.randn(num_queries, code_dim) * 0.02)

        self.global_attn = nn.MultiheadAttention(
            embed_dim=code_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.slot_attn = nn.MultiheadAttention(
            embed_dim=code_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.global_norm = nn.LayerNorm(code_dim)
        self.slot_norm = nn.LayerNorm(code_dim)
        self.global_dropout = nn.Dropout(dropout)
        self.slot_dropout = nn.Dropout(dropout)

        self.slot_modulator = nn.Sequential(
            nn.Linear(code_dim, code_dim),
            nn.GELU(),
            nn.Linear(code_dim, 2 * num_queries * code_dim),
        )

    def forward(self, memory: torch.Tensor, history_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = memory.shape[0]
        key_padding_mask = ~history_mask

        global_query = self.global_query.unsqueeze(0).expand(batch_size, -1, -1)
        global_ctx, _ = self.global_attn(global_query, memory, memory, key_padding_mask=key_padding_mask)
        q_global = self.global_norm(global_query + self.global_dropout(global_ctx)).squeeze(1)

        slot_query = self.slot_queries.unsqueeze(0).expand(batch_size, -1, -1)
        slot_ctx, _ = self.slot_attn(slot_query, memory, memory, key_padding_mask=key_padding_mask)
        q_slots = self.slot_norm(slot_query + self.slot_dropout(slot_ctx))

        modulation = self.slot_modulator(q_global).view(batch_size, 2, self.num_queries, self.code_dim)
        gamma = torch.sigmoid(modulation[:, 0])
        beta = modulation[:, 1]
        q_slots = gamma * q_slots + beta
        return q_global, q_slots


class BidirectionalQueryFacetAdapter(nn.Module):
    """Candidate-aware bidirectional adaptation between queries and facets."""

    def __init__(
        self,
        code_dim: int,
        num_queries: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.code_dim = code_dim
        self.num_queries = num_queries
        hidden_dim = max(code_dim, 64)

        self.query_gate = nn.Sequential(
            nn.Linear(code_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, code_dim),
        )
        self.facet_gate = nn.Sequential(
            nn.Linear(code_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, code_dim),
        )
        self.slot_gate = nn.Sequential(
            nn.Linear(code_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.global_proj = nn.Linear(code_dim, code_dim, bias=False)

    def forward(
        self,
        q_global: torch.Tensor,
        q_slots: torch.Tensor,
        candidate_tokens: torch.Tensor,
        candidate_summary: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        batch_size, num_candidates, num_facets, code_dim = candidate_tokens.shape
        num_queries = q_slots.shape[1]
        scale = math.sqrt(code_dim)

        q_slots_exp = q_slots.unsqueeze(1).expand(-1, num_candidates, -1, -1)
        summary_exp = candidate_summary.unsqueeze(2).expand(-1, -1, num_queries, -1)

        q_gate_in = torch.cat([q_slots_exp, summary_exp, q_slots_exp * summary_exp], dim=-1)
        q_gate = torch.sigmoid(self.query_gate(q_gate_in))
        q_adapt = q_gate * q_slots_exp

        q_global_exp = q_global.unsqueeze(1).unsqueeze(2).expand(-1, num_candidates, num_facets, -1)
        facet_gate_in = torch.cat(
            [candidate_tokens, q_global_exp, candidate_tokens * q_global_exp],
            dim=-1,
        )
        facet_gate = torch.sigmoid(self.facet_gate(facet_gate_in))
        t_adapt = facet_gate * candidate_tokens

        raw_slot_scores = torch.einsum("bnkd,bnfd->bnkf", q_adapt, t_adapt) / scale
        slot_match = raw_slot_scores.max(dim=-1).values

        slot_gate_in = torch.cat(
            [
                q_adapt,
                q_global.unsqueeze(1).unsqueeze(2).expand(-1, num_candidates, num_queries, -1),
                summary_exp,
                q_adapt * summary_exp,
            ],
            dim=-1,
        )
        slot_logits = self.slot_gate(slot_gate_in).squeeze(-1)
        beta = F.softmax(slot_logits, dim=-1)
        slot_scores = (beta * slot_match).sum(dim=-1)

        global_scores = torch.einsum(
            "bd,bnd->bn",
            self.global_proj(q_global),
            candidate_summary,
        )

        q_global_norm = F.normalize(q_global, dim=-1)
        summary_norm = F.normalize(candidate_summary, dim=-1)
        global_align_scores = torch.einsum("bd,bnd->bn", q_global_norm, summary_norm)

        q_adapt_norm = F.normalize(q_adapt, dim=-1)
        t_adapt_norm = F.normalize(t_adapt, dim=-1)
        slot_align_scores = torch.einsum("bnkd,bnfd->bnkf", q_adapt_norm, t_adapt_norm).max(dim=-1).values

        return {
            "semantic_scores": global_scores + slot_scores,
            "global_scores": global_scores,
            "slot_scores": slot_scores,
            "slot_weights": beta,
            "slot_match": slot_match,
            "global_align_scores": global_align_scores,
            "slot_align_scores": slot_align_scores,
        }


class GSQBQFASemanticModel(nn.Module):
    """Semantic branch for GSQ-BQFA recommendation."""

    def __init__(
        self,
        review_dim: int,
        code_dim: int,
        num_queries: int,
        num_facets: int,
        max_len: int,
        dropout: float = 0.1,
        num_heads: int = 4,
        semantic_alpha: float = 1.0,
    ):
        super().__init__()
        self.semantic_alpha = semantic_alpha
        self.memory_builder = EventMemoryBuilder(
            review_dim=review_dim,
            code_dim=code_dim,
            max_len=max_len,
            dropout=dropout,
        )
        self.query_encoder = GlobalSlotQueryEncoder(
            code_dim=code_dim,
            num_queries=num_queries,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.matcher = BidirectionalQueryFacetAdapter(
            code_dim=code_dim,
            num_queries=num_queries,
            dropout=dropout,
        )
        self.num_facets = num_facets

    def summarize_item_tokens(self, item_tokens: torch.Tensor) -> torch.Tensor:
        return item_tokens.mean(dim=-2)

    def forward(
        self,
        history_item_tokens: torch.Tensor,
        history_mask: torch.Tensor,
        step_review_embs: torch.Tensor,
        step_review_mask: torch.Tensor,
        candidate_item_tokens: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        history_item_summary = self.summarize_item_tokens(history_item_tokens)
        candidate_summary = self.summarize_item_tokens(candidate_item_tokens)

        memory, state_features = self.memory_builder(
            history_item_summary=history_item_summary,
            step_review_embs=step_review_embs,
            step_review_mask=step_review_mask,
            history_mask=history_mask,
        )
        q_global, q_slots = self.query_encoder(memory, history_mask)
        match_outputs = self.matcher(q_global, q_slots, candidate_item_tokens, candidate_summary)

        semantic_scores = match_outputs["global_scores"] + self.semantic_alpha * match_outputs["slot_scores"]

        return {
            "memory": memory,
            "state_features": state_features,
            "q_global": q_global,
            "q_slots": q_slots,
            "candidate_summary": candidate_summary,
            "semantic_scores": semantic_scores,
            **match_outputs,
        }
