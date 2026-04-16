"""
Evaluation script for recommendation models.
"""
import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from .dataloading.collate import CollateWithReviews
from .dataloading.dataset import SeqRecDataset
from .dataloading.sampler import NegativeSampler
from .models.fusion_model import SemanticSASRec
from .utils.metrics import batch_get_ranks, compute_metrics
from .utils.seed import set_seed


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model_and_data(config: dict, device: str):
    data_config = config.get("data", {})
    model_config = config.get("model", {})
    vq_config = config.get("vq", {})

    data_dir = data_config.get("processed_dir", "data/processed/beauty")
    vq_dir = vq_config.get("checkpoint_dir", "outputs/vq")
    output_dir = data_config.get("output_dir", "outputs/beauty")

    with open(os.path.join(data_dir, "stats.json"), "r", encoding="utf-8") as f:
        stats = json.load(f)

    review_emb_path = os.path.join(data_dir, "review_emb.pt")
    review_emb = (
        torch.load(review_emb_path, weights_only=False)
        if os.path.exists(review_emb_path)
        else torch.zeros(1, 384)
    )
    review_meta_path = os.path.join(data_dir, "review_meta.pt")
    review_item_ids = None
    if os.path.exists(review_meta_path):
        review_meta = torch.load(review_meta_path, weights_only=False)
        review_item_ids = review_meta.get("review_item")

    item_tokens_path = os.path.join(vq_dir, "item_tokens.pt")
    item_tokens = (
        torch.load(item_tokens_path, weights_only=False)
        if os.path.exists(item_tokens_path)
        else None
    )

    item_emb_path = os.path.join(data_dir, "item_emb.pt")
    item_emb = (
        torch.load(item_emb_path, weights_only=False)
        if os.path.exists(item_emb_path)
        else None
    )

    review_dim = review_emb.shape[1] if review_emb.dim() > 1 else 384
    model = SemanticSASRec(
        num_items=stats["num_items"],
        num_users=stats["num_users"],
        max_len=data_config.get("max_len", 20),
        d_model=model_config.get("d_model", 128),
        sasrec_layers=model_config.get("sasrec_layers", 2),
        sasrec_heads=model_config.get("sasrec_heads", 2),
        dropout=model_config.get("dropout", 0.2),
        num_facets=vq_config.get("num_facets", 8),
        code_dim=vq_config.get("code_dim", 64),
        review_dim=review_dim,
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
    ).to(device)

    if item_emb is not None and model_config.get("variant") == "sasrec_semantic_baseline":
        model.set_item_text_embs(item_emb.to(device))

    best_model_path = os.path.join(output_dir, "best_model.pt")
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded model from {best_model_path}")
    else:
        print(f"Warning: best_model.pt not found in {output_dir}")

    user_history = {}
    for split in ["train", "valid", "test"]:
        split_path = os.path.join(data_dir, f"{split}.pt")
        if not os.path.exists(split_path):
            continue
        split_data = torch.load(split_path, weights_only=False)
        for i in range(len(split_data["user_ids"])):
            uid = split_data["user_ids"][i].item()
            if uid not in user_history:
                user_history[uid] = set()
            for item in split_data["history_seqs"][i]:
                if item > 0:
                    user_history[uid].add(item.item())
            user_history[uid].add(split_data["target_items"][i].item())

    user_history = {uid: list(items) for uid, items in user_history.items()}
    return model, review_emb, review_item_ids, user_history, stats


@torch.no_grad()
def evaluate_sampled(
    model: SemanticSASRec,
    dataloader: DataLoader,
    neg_sampler: NegativeSampler,
    device: str,
    topks: List[int],
) -> tuple:
    model.eval()
    all_ranks = []
    total_review_count = 0
    total_step_review_count = 0
    total_samples = 0

    for batch in tqdm(dataloader, desc="Evaluating (sampled)"):
        user_ids = batch["user_ids"].to(device)
        history_seqs = batch["history_seqs"].to(device)
        target_items = batch["target_items"].to(device)
        review_embs = batch.get("review_embeddings")
        review_mask = batch.get("review_mask")
        step_review_embs = batch.get("step_review_embeddings")
        step_review_mask = batch.get("step_review_mask")

        if review_mask is not None:
            total_review_count += review_mask.sum().item()
        if step_review_mask is not None:
            total_step_review_count += step_review_mask.sum().item()
        total_samples += user_ids.shape[0]

        if review_embs is not None:
            review_embs = review_embs.to(device)
            review_mask = review_mask.to(device)
        if step_review_embs is not None:
            step_review_embs = step_review_embs.to(device)
            step_review_mask = step_review_mask.to(device)

        neg_items = neg_sampler.sample(user_ids, target_items)
        candidates = torch.cat([target_items.unsqueeze(1), neg_items], dim=1).to(device)
        scores = model.predict(
            history_seqs,
            candidates,
            review_embs,
            review_mask,
            step_review_embs,
            step_review_mask,
        )
        ranks = batch_get_ranks(scores, target_indices=None)
        all_ranks.extend(ranks.tolist())

    metrics = compute_metrics(np.array(all_ranks), topks)
    coverage = {
        "review_coverage": total_review_count / max(1, total_samples),
        "step_review_coverage": total_step_review_count / max(1, total_samples),
    }
    return metrics, coverage


@torch.no_grad()
def evaluate_full(
    model: SemanticSASRec,
    dataloader: DataLoader,
    num_items: int,
    user_history: Dict[int, List[int]],
    device: str,
    topks: List[int],
    exclude_history_in_full_ranking: bool = True,
    candidate_chunk_size: int = 512,
    legacy_user_loop: bool = False,
) -> tuple:
    model.eval()
    all_ranks = []
    all_items = torch.arange(1, num_items + 1, dtype=torch.long, device=device)
    total_review_count = 0
    total_step_review_count = 0
    total_samples = 0

    for batch in tqdm(dataloader, desc="Evaluating (full)"):
        user_ids = batch["user_ids"].to(device)
        history_seqs = batch["history_seqs"].to(device)
        target_items = batch["target_items"].to(device)
        review_embs = batch.get("review_embeddings")
        review_mask = batch.get("review_mask")
        step_review_embs = batch.get("step_review_embeddings")
        step_review_mask = batch.get("step_review_mask")

        if review_mask is not None:
            total_review_count += review_mask.sum().item()
        if step_review_mask is not None:
            total_step_review_count += step_review_mask.sum().item()
        total_samples += user_ids.shape[0]

        if review_embs is not None:
            review_embs = review_embs.to(device)
            review_mask = review_mask.to(device)
        if step_review_embs is not None:
            step_review_embs = step_review_embs.to(device)
            step_review_mask = step_review_mask.to(device)

        batch_size = user_ids.shape[0]

        if not legacy_user_loop:
            chunks = []
            for start in range(0, num_items, max(1, candidate_chunk_size)):
                end = min(start + candidate_chunk_size, num_items)
                candidate_chunk = all_items[start:end].unsqueeze(0).expand(batch_size, -1)
                chunk_scores = model.predict(
                    history_seqs,
                    candidate_chunk,
                    review_embs,
                    review_mask,
                    step_review_embs,
                    step_review_mask,
                )
                chunks.append(chunk_scores)

            scores = torch.cat(chunks, dim=1)
            if exclude_history_in_full_ranking:
                for i in range(batch_size):
                    uid = user_ids[i].item()
                    target = target_items[i].item()
                    history = set(user_history.get(uid, []))
                    history.discard(target)
                    if history:
                        history_idx = torch.tensor(
                            [item - 1 for item in history if 1 <= item <= num_items],
                            dtype=torch.long,
                            device=device,
                        )
                        if history_idx.numel() > 0:
                            scores[i, history_idx] = float("-inf")

            ranks = batch_get_ranks(scores, target_indices=target_items - 1)
            all_ranks.extend(ranks.tolist())
            continue

        for i in range(batch_size):
            uid = user_ids[i].item()
            target = target_items[i].item()
            history = set(user_history.get(uid, []))
            history.discard(target)

            candidates = [target]
            for item in range(1, num_items + 1):
                if item == target:
                    continue
                if exclude_history_in_full_ranking and item in history:
                    continue
                candidates.append(item)

            candidate_tensor = torch.tensor(candidates, dtype=torch.long, device=device).unsqueeze(0)
            score = model.predict(
                history_seqs[i : i + 1],
                candidate_tensor,
                review_embs[i : i + 1] if review_embs is not None else None,
                review_mask[i : i + 1] if review_mask is not None else None,
                step_review_embs[i : i + 1] if step_review_embs is not None else None,
                step_review_mask[i : i + 1] if step_review_mask is not None else None,
            )
            rank = batch_get_ranks(score, target_indices=None)[0]
            all_ranks.append(rank)

    metrics = compute_metrics(np.array(all_ranks), topks)
    coverage = {
        "review_coverage": total_review_count / max(1, total_samples),
        "step_review_coverage": total_step_review_count / max(1, total_samples),
    }
    return metrics, coverage


@torch.no_grad()
def evaluate_rerank(
    model: SemanticSASRec,
    dataloader: DataLoader,
    num_items: int,
    user_history: Dict[int, List[int]],
    device: str,
    topk: int,
    final_topks: List[int],
) -> Dict[str, float]:
    model.eval()
    all_ranks = []
    all_items = torch.arange(1, num_items + 1, dtype=torch.long, device=device)

    for batch in tqdm(dataloader, desc=f"Evaluating (rerank top{topk})"):
        user_ids = batch["user_ids"].to(device)
        history_seqs = batch["history_seqs"].to(device)
        target_items = batch["target_items"].to(device)
        review_embs = batch.get("review_embeddings")
        review_mask = batch.get("review_mask")
        step_review_embs = batch.get("step_review_embeddings")
        step_review_mask = batch.get("step_review_mask")

        if review_embs is not None:
            review_embs = review_embs.to(device)
            review_mask = review_mask.to(device)
        if step_review_embs is not None:
            step_review_embs = step_review_embs.to(device)
            step_review_mask = step_review_mask.to(device)

        batch_size = user_ids.shape[0]
        collab_scores = model.sasrec.predict(history_seqs, all_items.unsqueeze(0).expand(batch_size, -1))

        for i in range(batch_size):
            uid = user_ids[i].item()
            target = target_items[i].item()
            history = set(user_history.get(uid, []))
            history.discard(target)

            masked_scores = collab_scores[i].clone()
            if history:
                history_idx = torch.tensor(
                    [item - 1 for item in history if 1 <= item <= num_items],
                    dtype=torch.long,
                    device=device,
                )
                if history_idx.numel() > 0:
                    masked_scores[history_idx] = float("-inf")

            _, top_indices = torch.topk(masked_scores, k=min(topk, num_items))
            rerank_candidates = top_indices + 1
            if target not in rerank_candidates:
                rerank_candidates = torch.cat([torch.tensor([target], device=device), rerank_candidates[:-1]])

            rerank_candidates = rerank_candidates.unsqueeze(0)
            rerank_scores = model.predict(
                history_seqs[i : i + 1],
                rerank_candidates,
                review_embs[i : i + 1] if review_embs is not None else None,
                review_mask[i : i + 1] if review_mask is not None else None,
                step_review_embs[i : i + 1] if step_review_embs is not None else None,
                step_review_mask[i : i + 1] if step_review_mask is not None else None,
            )
            rank = batch_get_ranks(rerank_scores, target_indices=(rerank_candidates == target).nonzero()[:, 1])[0]
            all_ranks.append(rank)

    return compute_metrics(np.array(all_ranks), final_topks)


def main():
    parser = argparse.ArgumentParser(description="Evaluate model")
    parser.add_argument("--config", type=str, default="configs/beauty.yaml", help="Config file path")
    parser.add_argument("--split", type=str, default="test", choices=["valid", "test"])
    parser.add_argument("--eval_mode", type=str, default="sampled", choices=["sampled", "full", "rerank"])
    parser.add_argument("--topk", type=int, default=200, help="Top-K for rerank mode")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config.get("seed", 42))
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, review_emb, review_item_ids, user_history, stats = load_model_and_data(config, device)
    data_config = config.get("data", {})
    data_dir = data_config.get("processed_dir", "data/processed/beauty")
    max_len = data_config.get("max_len", 20)

    dataset = SeqRecDataset(
        os.path.join(data_dir, f"{args.split}.pt"),
        max_len=max_len,
        num_items=stats["num_items"],
    )
    collate_fn = CollateWithReviews(review_emb, review_item_ids=review_item_ids, max_reviews=50)
    dataloader = DataLoader(
        dataset,
        batch_size=config.get("training", {}).get("batch_size", 256),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    topks = config.get("evaluation", {}).get("topk", [10, 20])
    exclude_history = config.get("evaluation", {}).get("exclude_history_in_full_ranking", True)
    full_chunk_size = config.get("evaluation", {}).get("full_chunk_size", 512)
    legacy_full_eval_loop = config.get("evaluation", {}).get("legacy_full_eval_loop", False)

    if args.eval_mode == "sampled":
        neg_sampler = NegativeSampler(
            num_items=stats["num_items"],
            num_negatives=config.get("evaluation", {}).get("num_neg_samples", 99),
            user_history=user_history,
        )
        metrics, coverage = evaluate_sampled(model, dataloader, neg_sampler, device, topks)
    elif args.eval_mode == "full":
        metrics, coverage = evaluate_full(
            model,
            dataloader,
            stats["num_items"],
            user_history,
            device,
            topks,
            exclude_history_in_full_ranking=exclude_history,
            candidate_chunk_size=full_chunk_size,
            legacy_user_loop=legacy_full_eval_loop,
        )
    else:
        metrics = evaluate_rerank(
            model,
            dataloader,
            stats["num_items"],
            user_history,
            device,
            args.topk,
            topks,
        )
        coverage = {}

    print(f"\n{'=' * 50}")
    print(f"{args.split.capitalize()} Results ({args.eval_mode} mode)")
    print(f"{'=' * 50}")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    if coverage:
        print(f"  Review coverage: {coverage.get('review_coverage', 0):.2f}")
        print(f"  Step-review coverage: {coverage.get('step_review_coverage', 0):.2f}")

    output_dir = config.get("data", {}).get("output_dir", "outputs/beauty")
    os.makedirs(output_dir, exist_ok=True)
    results_file = os.path.join(output_dir, f"{args.split}_{args.eval_mode}_results.json")
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nResults saved to {results_file}")


if __name__ == "__main__":
    main()
