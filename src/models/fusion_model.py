import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

from .gsq_bqfa import GSQBQFASemanticModel
from .sasrec import SASRec
from .semantic_branch import (
    AlignmentLoss,
    DirectSemanticMatcher,
    DiversityRegularizer,
    SemanticMatcher,
    UserSemanticBranch,
)


class SemanticSASRec(nn.Module):
    """SASRec with optional semantic branches."""

    def __init__(
        self,
        num_items: int,
        num_users: int,
        max_len: int = 20,
        d_model: int = 128,
        sasrec_layers: int = 2,
        sasrec_heads: int = 2,
        dropout: float = 0.2,
        num_facets: int = 8,
        code_dim: int = 64,
        review_dim: int = 384,
        num_queries: int = 4,
        semantic_score: str = "gated",
        lambda_fusion: float = 1.0,
        use_learned_gate: bool = False,
        lambda_align: float = 0.1,
        lambda_div: float = 0.01,
        tau: float = 0.07,
        variant: str = "full",
        item_tokens: Optional[torch.Tensor] = None,
        semantic_alpha: float = 1.0,
        lambda_global: float = 0.01,
        lambda_slot: float = 0.01,
    ):
        super().__init__()
        self.num_items = num_items
        self.num_users = num_users
        self.variant = variant
        self.lambda_fusion = lambda_fusion
        self.use_learned_gate = use_learned_gate
        self.lambda_align = lambda_align
        self.lambda_div = lambda_div
        self.lambda_global = lambda_global
        self.lambda_slot = lambda_slot
        self.tau = tau
        self.num_facets = num_facets
        self.code_dim = code_dim
        self.d_model = d_model
        self.review_dim = review_dim

        self.sasrec = SASRec(
            num_items=num_items,
            max_len=max_len,
            d_model=d_model,
            num_layers=sasrec_layers,
            num_heads=sasrec_heads,
            dropout=dropout,
            norm_first=True,
        )

        if variant == "sasrec_only":
            pass
        elif variant == "sasrec_semantic_baseline":
            self.direct_matcher = DirectSemanticMatcher(
                input_dim=review_dim,
                hidden_dim=d_model,
            )
            self.register_buffer("item_text_embs", torch.zeros(num_items + 1, review_dim))
        elif variant in ["sasrec_vq_simple", "full"]:
            self.user_semantic = UserSemanticBranch(
                review_dim=review_dim,
                num_facets=num_facets,
                code_dim=code_dim,
                num_queries=num_queries,
                num_heads=4,
                dropout=dropout,
            )
            score_type = "simple" if variant == "sasrec_vq_simple" else semantic_score
            self.semantic_matcher = SemanticMatcher(
                num_queries=num_queries,
                num_facets=num_facets,
                code_dim=code_dim,
                score_type=score_type,
                num_heads=4,
                dropout=dropout,
            )
            self.register_buffer(
                "item_tokens",
                item_tokens if item_tokens is not None else torch.zeros(num_items + 1, num_facets, code_dim),
            )
            self.diversity_reg = DiversityRegularizer()
            if lambda_align > 0:
                self.alignment_loss = AlignmentLoss(
                    semantic_dim=num_facets * code_dim,
                    collab_dim=d_model,
                    tau=tau,
                )
        elif variant == "gsq_bqfa":
            self.gsq_semantic = GSQBQFASemanticModel(
                review_dim=review_dim,
                code_dim=code_dim,
                num_queries=num_queries,
                num_facets=num_facets,
                max_len=max_len,
                dropout=dropout,
                num_heads=4,
                semantic_alpha=semantic_alpha,
            )
            self.register_buffer(
                "item_tokens",
                item_tokens if item_tokens is not None else torch.zeros(num_items + 1, num_facets, code_dim),
            )
            gate_hidden = max(128, d_model)
            self.gsq_fusion_gate = nn.Sequential(
                nn.Linear(d_model + code_dim + 3, gate_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(gate_hidden, gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, 1),
            )
        else:
            raise ValueError(f"Unsupported variant: {variant}")

        if use_learned_gate and variant != "gsq_bqfa":
            self.fusion_gate = nn.Sequential(
                nn.Linear(3, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid(),
            )

    def set_item_tokens(self, item_tokens: torch.Tensor):
        if hasattr(self, "item_tokens"):
            self.item_tokens = item_tokens.to(self.item_tokens.device)

    def set_item_text_embs(self, item_text_embs: torch.Tensor):
        if hasattr(self, "item_text_embs"):
            self.item_text_embs = item_text_embs.to(self.item_text_embs.device)

    def _get_fusion_lambda(
        self,
        user_repr: torch.Tensor,
        review_mask: Optional[torch.Tensor],
    ) -> torch.Tensor | float:
        if review_mask is None:
            if not self.use_learned_gate:
                return self.lambda_fusion

            batch_size = user_repr.shape[0]
            gate_input = torch.cat(
                [
                    user_repr.norm(dim=-1, keepdim=True),
                    torch.zeros(batch_size, 1, device=user_repr.device),
                    torch.ones(batch_size, 1, device=user_repr.device),
                ],
                dim=-1,
            )
            return self.fusion_gate(gate_input)

        has_reviews = review_mask.any(dim=1, keepdim=True).float()
        if not self.use_learned_gate:
            return has_reviews * self.lambda_fusion

        batch_size = user_repr.shape[0]
        user_norm = user_repr.norm(dim=-1, keepdim=True)
        num_reviews = review_mask.sum(dim=1, keepdim=True).float()
        gate_input = torch.cat(
            [
                user_norm,
                num_reviews,
                torch.ones(batch_size, 1, device=user_repr.device),
            ],
            dim=-1,
        )
        return self.fusion_gate(gate_input) * has_reviews

    def _get_gsq_lambda(
        self,
        user_repr: torch.Tensor,
        q_global: torch.Tensor,
        state_features: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_learned_gate:
            return torch.full(
                (user_repr.shape[0], 1),
                self.lambda_fusion,
                device=user_repr.device,
                dtype=user_repr.dtype,
            )

        gate_input = torch.cat([user_repr, q_global, state_features], dim=-1)
        raw_gate = self.gsq_fusion_gate(gate_input)
        return (self.lambda_fusion * torch.sigmoid(raw_gate)).clamp(max=2.0)

    def _build_empty_step_reviews(self, log_seqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len = log_seqs.shape
        device = log_seqs.device
        return (
            torch.zeros(batch_size, seq_len, self.review_dim, device=device),
            torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device),
        )

    def _forward_gsq_semantic(
        self,
        log_seqs: torch.Tensor,
        candidate_items: torch.Tensor,
        step_review_embs: Optional[torch.Tensor],
        step_review_mask: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if step_review_embs is None or step_review_mask is None:
            step_review_embs, step_review_mask = self._build_empty_step_reviews(log_seqs)

        history_mask = log_seqs.ne(0)
        history_item_tokens = self.item_tokens[log_seqs]
        candidate_item_tokens = self.item_tokens[candidate_items]
        return self.gsq_semantic(
            history_item_tokens=history_item_tokens,
            history_mask=history_mask,
            step_review_embs=step_review_embs,
            step_review_mask=step_review_mask,
            candidate_item_tokens=candidate_item_tokens,
        )

    def forward(
        self,
        log_seqs: torch.Tensor,
        target_items: torch.Tensor,
        neg_items: torch.Tensor,
        review_embs: Optional[torch.Tensor] = None,
        review_mask: Optional[torch.Tensor] = None,
        step_review_embs: Optional[torch.Tensor] = None,
        step_review_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        user_repr = self.sasrec.get_user_repr(log_seqs)
        all_items = torch.cat([target_items.unsqueeze(1), neg_items], dim=1)
        s_collab = self.sasrec.predict(log_seqs, all_items)

        results = {
            "user_repr": user_repr,
            "s_collab": s_collab,
            "s_collab_pos": s_collab[:, 0],
            "s_collab_neg": s_collab[:, 1:],
        }

        if self.variant == "sasrec_only":
            results["s_total"] = s_collab
            results["s_total_pos"] = s_collab[:, 0]
            results["s_total_neg"] = s_collab[:, 1:]
            return results

        if self.variant == "sasrec_semantic_baseline":
            item_embs = self.item_text_embs[all_items]
            s_sem = self.direct_matcher(review_embs, review_mask, item_embs)
            lambda_val = self._get_fusion_lambda(user_repr, review_mask)
            results["s_semantic"] = s_sem
            results["s_total"] = s_collab + lambda_val * s_sem
            results["s_total_pos"] = results["s_total"][:, 0]
            results["s_total_neg"] = results["s_total"][:, 1:]
            return results

        if self.variant in ["sasrec_vq_simple", "full"]:
            u_sem, q_u = self.user_semantic(review_embs, review_mask)
            item_tokens = self.item_tokens[all_items]
            s_sem = self.semantic_matcher.forward_batch_items(q_u, item_tokens)

            results["U_sem"] = u_sem
            results["Q_u"] = q_u
            results["s_semantic"] = s_sem

            lambda_val = self._get_fusion_lambda(user_repr, review_mask)
            results["lambda"] = lambda_val
            results["s_total"] = s_collab + lambda_val * s_sem
            results["s_total_pos"] = results["s_total"][:, 0]
            results["s_total_neg"] = results["s_total"][:, 1:]

            div_loss = self.diversity_reg(q_u)
            results["div_loss"] = div_loss

            if self.lambda_align > 0:
                pos_tokens = item_tokens[:, 0]
                pos_item_id_emb = self.sasrec.get_item_emb()(target_items)
                results["align_loss"] = self.alignment_loss(pos_tokens, pos_item_id_emb)
            return results

        gsq_outputs = self._forward_gsq_semantic(
            log_seqs=log_seqs,
            candidate_items=all_items,
            step_review_embs=step_review_embs,
            step_review_mask=step_review_mask,
        )
        lambda_val = self._get_gsq_lambda(
            user_repr=user_repr,
            q_global=gsq_outputs["q_global"],
            state_features=gsq_outputs["state_features"],
        )
        s_sem = gsq_outputs["semantic_scores"]
        s_total = s_collab + lambda_val * s_sem

        results.update(gsq_outputs)
        results["lambda"] = lambda_val
        results["s_semantic"] = s_sem
        results["s_total"] = s_total
        results["s_total_pos"] = s_total[:, 0]
        results["s_total_neg"] = s_total[:, 1:]
        return results

    def predict(
        self,
        log_seqs: torch.Tensor,
        candidate_items: torch.Tensor,
        review_embs: Optional[torch.Tensor] = None,
        review_mask: Optional[torch.Tensor] = None,
        step_review_embs: Optional[torch.Tensor] = None,
        step_review_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        s_collab = self.sasrec.predict(log_seqs, candidate_items)

        if self.variant == "sasrec_only":
            return s_collab

        if self.variant == "sasrec_semantic_baseline":
            item_embs = self.item_text_embs[candidate_items]
            s_sem = self.direct_matcher(review_embs, review_mask, item_embs)
            return s_collab + self.lambda_fusion * s_sem

        if self.variant in ["sasrec_vq_simple", "full"]:
            _, q_u = self.user_semantic(review_embs, review_mask)
            item_tokens = self.item_tokens[candidate_items]
            s_sem = self.semantic_matcher.forward_batch_items(q_u, item_tokens)
            return s_collab + self.lambda_fusion * s_sem

        user_repr = self.sasrec.get_user_repr(log_seqs)
        gsq_outputs = self._forward_gsq_semantic(
            log_seqs=log_seqs,
            candidate_items=candidate_items,
            step_review_embs=step_review_embs,
            step_review_mask=step_review_mask,
        )
        lambda_val = self._get_gsq_lambda(
            user_repr=user_repr,
            q_global=gsq_outputs["q_global"],
            state_features=gsq_outputs["state_features"],
        )
        return s_collab + lambda_val * gsq_outputs["semantic_scores"]

    def compute_loss(
        self,
        results: Dict[str, torch.Tensor],
        loss_type: str = "sampled_softmax",
    ) -> Dict[str, torch.Tensor]:
        s_pos = results["s_total_pos"]
        s_neg = results["s_total_neg"]

        if loss_type == "sampled_softmax":
            logits = torch.cat([s_pos.unsqueeze(1), s_neg], dim=1)
            labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
            rec_loss = F.cross_entropy(logits, labels)
        else:
            diff = s_pos.unsqueeze(1) - s_neg
            rec_loss = -F.logsigmoid(diff).mean()

        losses = {"rec_loss": rec_loss}
        total_loss = rec_loss

        if "div_loss" in results:
            div_loss = results["div_loss"]
            losses["div_loss"] = div_loss
            total_loss = total_loss + self.lambda_div * div_loss

        if "align_loss" in results:
            align_loss = results["align_loss"]
            losses["align_loss"] = align_loss
            total_loss = total_loss + self.lambda_align * align_loss

        if "global_align_scores" in results:
            global_logits = results["global_align_scores"] / self.tau
            labels = torch.zeros(global_logits.shape[0], dtype=torch.long, device=global_logits.device)
            global_loss = F.cross_entropy(global_logits, labels)
            losses["global_loss"] = global_loss
            total_loss = total_loss + self.lambda_global * global_loss

        if "slot_align_scores" in results:
            slot_logits = results["slot_align_scores"] / self.tau
            labels = torch.zeros(slot_logits.shape[0], dtype=torch.long, device=slot_logits.device)
            slot_loss = 0.0
            for k in range(slot_logits.shape[-1]):
                slot_loss = slot_loss + F.cross_entropy(slot_logits[:, :, k], labels)
            slot_loss = slot_loss / slot_logits.shape[-1]
            losses["slot_loss"] = slot_loss
            total_loss = total_loss + self.lambda_slot * slot_loss

        losses["total_loss"] = total_loss
        return losses


class ModelFactory:
    @staticmethod
    def create_model(config: dict, item_tokens: Optional[torch.Tensor] = None) -> SemanticSASRec:
        model_config = config.get("model", {})
        data_config = config.get("data", {})
        vq_config = config.get("vq", {})

        return SemanticSASRec(
            num_items=config.get("num_items", 10000),
            num_users=config.get("num_users", 1000),
            max_len=data_config.get("max_len", 20),
            d_model=model_config.get("d_model", 128),
            sasrec_layers=model_config.get("sasrec_layers", 2),
            sasrec_heads=model_config.get("sasrec_heads", 2),
            dropout=model_config.get("dropout", 0.2),
            num_facets=vq_config.get("num_facets", 8),
            code_dim=vq_config.get("code_dim", 64),
            review_dim=config.get("embedding", {}).get("dim", 384),
            num_queries=model_config.get("num_queries", 4),
            semantic_score=model_config.get("semantic_score", "gated"),
            lambda_fusion=model_config.get("lambda_fusion", 1.0),
            use_learned_gate=model_config.get("use_learned_gate", False),
            lambda_align=model_config.get("lambda_align", 0.1),
            lambda_div=model_config.get("lambda_div", 0.01),
            tau=model_config.get("tau", 0.07),
            variant=model_config.get("variant", "full"),
            item_tokens=item_tokens,
            semantic_alpha=model_config.get("semantic_alpha", 1.0),
            lambda_global=model_config.get("lambda_global", 0.01),
            lambda_slot=model_config.get("lambda_slot", 0.01),
        )
