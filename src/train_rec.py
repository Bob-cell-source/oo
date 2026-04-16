"""
Stage 2: train recommendation model.
"""
import argparse
import json
import os
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from .dataloading.collate import CollateWithReviews
from .dataloading.dataset import SeqRecDataset
from .dataloading.sampler import NegativeSampler
from .models.fusion_model import SemanticSASRec
from .utils.checkpoint import CheckpointManager
from .utils.logging_utils import TrainingLogger
from .utils.metrics import batch_get_ranks, compute_metrics
from .utils.seed import set_seed, worker_init_fn


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data(data_dir: str, vq_dir: str) -> Dict:
    data = {}
    with open(os.path.join(data_dir, "stats.json"), "r", encoding="utf-8") as f:
        data["stats"] = json.load(f)

    data["train"] = torch.load(os.path.join(data_dir, "train.pt"), weights_only=False)
    data["valid"] = torch.load(os.path.join(data_dir, "valid.pt"), weights_only=False)
    data["test"] = torch.load(os.path.join(data_dir, "test.pt"), weights_only=False)

    review_emb_path = os.path.join(data_dir, "review_emb.pt")
    if os.path.exists(review_emb_path):
        data["review_emb"] = torch.load(review_emb_path, weights_only=False)
    else:
        data["review_emb"] = torch.zeros(1, 384)

    review_meta_path = os.path.join(data_dir, "review_meta.pt")
    if os.path.exists(review_meta_path):
        review_meta = torch.load(review_meta_path, weights_only=False)
        data["review_item_ids"] = review_meta.get("review_item")
    else:
        data["review_item_ids"] = None

    item_tokens_path = os.path.join(vq_dir, "item_tokens.pt")
    data["item_tokens"] = (
        torch.load(item_tokens_path, weights_only=False)
        if os.path.exists(item_tokens_path)
        else None
    )

    item_emb_path = os.path.join(data_dir, "item_emb.pt")
    data["item_emb"] = (
        torch.load(item_emb_path, weights_only=False)
        if os.path.exists(item_emb_path)
        else None
    )

    user_history = {}
    for split in ["train", "valid", "test"]:
        split_data = data[split]
        for i in range(len(split_data["user_ids"])):
            uid = split_data["user_ids"][i].item()
            if uid not in user_history:
                user_history[uid] = set()

            for item in split_data["history_seqs"][i]:
                if item > 0:
                    user_history[uid].add(item.item())

            user_history[uid].add(split_data["target_items"][i].item())

    data["user_history"] = {uid: list(items) for uid, items in user_history.items()}
    return data


def train_epoch(
    model: SemanticSASRec,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    neg_sampler: NegativeSampler,
    device: str,
    config: dict,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_rec_loss = 0.0
    total_aux_a = 0.0
    total_aux_b = 0.0
    num_batches = 0
    total_review_count = 0
    total_step_review_count = 0
    total_samples = 0

    use_amp = config.get("training", {}).get("use_amp", False)
    grad_clip = config.get("training", {}).get("grad_clip", 1.0)

    for batch in tqdm(dataloader, desc="Training"):
        user_ids = batch["user_ids"].to(device)
        history_seqs = batch["history_seqs"].to(device)
        target_items = batch["target_items"].to(device)
        review_embs = batch.get("review_embeddings")
        review_mask = batch.get("review_mask")
        step_review_embs = batch.get("step_review_embeddings")
        step_review_mask = batch.get("step_review_mask")

        # Track review coverage for diagnostics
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

        neg_items = neg_sampler.sample(user_ids, target_items).to(device)
        optimizer.zero_grad()

        if use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                results = model(
                    history_seqs,
                    target_items,
                    neg_items,
                    review_embs,
                    review_mask,
                    step_review_embs,
                    step_review_mask,
                )
                losses = model.compute_loss(results, loss_type="sampled_softmax")
            scaler.scale(losses["total_loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            results = model(
                history_seqs,
                target_items,
                neg_items,
                review_embs,
                review_mask,
                step_review_embs,
                step_review_mask,
            )
            losses = model.compute_loss(results, loss_type="sampled_softmax")
            losses["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += losses["total_loss"].item()
        total_rec_loss += losses["rec_loss"].item()
        total_aux_a += losses.get("div_loss", losses.get("slot_loss", torch.tensor(0.0, device=device))).item()
        total_aux_b += losses.get("align_loss", losses.get("global_loss", torch.tensor(0.0, device=device))).item()
        num_batches += 1

    review_coverage = total_review_count / max(1, total_samples)
    step_review_coverage = total_step_review_count / max(1, total_samples)

    return {
        "total_loss": total_loss / max(1, num_batches),
        "rec_loss": total_rec_loss / max(1, num_batches),
        "div_loss": total_aux_a / max(1, num_batches),
        "align_loss": total_aux_b / max(1, num_batches),
        "review_coverage": review_coverage,
        "step_review_coverage": step_review_coverage,
    }


@torch.no_grad()
def evaluate(
    model: SemanticSASRec,
    dataloader: DataLoader,
    neg_sampler: NegativeSampler,
    device: str,
    num_items: int,
    topks: list = [10, 20],
    use_full_ranking: bool = True,
    user_history: Optional[Dict[int, list]] = None,
    exclude_history_in_full_ranking: bool = False,
) -> Dict[str, float]:
    model.eval()
    all_ranks = []
    total_review_count = 0
    total_step_review_count = 0
    total_samples = 0

    for batch in tqdm(dataloader, desc="Evaluating"):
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

        if review_mask is not None:
            total_review_count += review_mask.sum().item()
        if step_review_mask is not None:
            total_step_review_count += step_review_mask.sum().item()
        total_samples += user_ids.shape[0]

        batch_size = user_ids.shape[0]
        if use_full_ranking:
            candidates = torch.arange(1, num_items + 1, device=device).unsqueeze(0).expand(batch_size, -1)
            scores = model.predict(
                history_seqs,
                candidates,
                review_embs,
                review_mask,
                step_review_embs,
                step_review_mask,
            )

            if exclude_history_in_full_ranking and user_history is not None:
                for i in range(batch_size):
                    uid = user_ids[i].item()
                    target = target_items[i].item()
                    history = user_history.get(uid, [])
                    history_items = [item for item in history if item != target and 1 <= item <= num_items]
                    if history_items:
                        history_idx = torch.tensor([item - 1 for item in history_items], device=device, dtype=torch.long)
                        scores[i, history_idx] = float("-inf")

            ranks = batch_get_ranks(scores, target_indices=target_items - 1)
        else:
            neg_items = neg_sampler.sample(user_ids, target_items).to(device)
            candidates = torch.cat([target_items.unsqueeze(1), neg_items], dim=1)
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

    return compute_metrics(np.array(all_ranks), topks), {
        "review_coverage": total_review_count / max(1, total_samples),
        "step_review_coverage": total_step_review_count / max(1, total_samples),
    }


def main():
    parser = argparse.ArgumentParser(description="Train recommendation model")
    parser.add_argument("--config", type=str, default="configs/beauty.yaml", help="Config file path")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    args = parser.parse_args()

    config = load_config(args.config)
    data_config = config.get("data", {})
    model_config = config.get("model", {})
    training_config = config.get("training", {})
    eval_config = config.get("evaluation", {})
    vq_config = config.get("vq", {})

    set_seed(config.get("seed", 42))
    device = config.get("device", "cuda")
    print(f"Using device: {device}")

    data_dir = data_config.get("processed_dir", "data/processed/beauty")
    vq_dir = vq_config.get("checkpoint_dir", "outputs/vq")
    output_dir = data_config.get("output_dir", "outputs/beauty")
    os.makedirs(output_dir, exist_ok=True)

    data = load_data(data_dir, vq_dir)
    num_users = data["stats"]["num_users"]
    num_items = data["stats"]["num_items"]
    max_len = data_config.get("max_len", 20)
    max_reviews = 50

    print(f"Users: {num_users}, Items: {num_items}")
    print(f"Train samples: {len(data['train']['user_ids'])}")
    print(f"Valid samples: {len(data['valid']['user_ids'])}")
    print(f"Test samples: {len(data['test']['user_ids'])}")

    train_dataset = SeqRecDataset(os.path.join(data_dir, "train.pt"), max_len=max_len, num_items=num_items)
    valid_dataset = SeqRecDataset(os.path.join(data_dir, "valid.pt"), max_len=max_len, num_items=num_items)

    review_embs = data["review_emb"]
    collate_fn = CollateWithReviews(
        review_embeddings=review_embs,
        review_item_ids=data.get("review_item_ids"),
        max_reviews=max_reviews,
    )

    batch_size = training_config.get("batch_size", 256)
    num_workers = config.get("num_workers", 0)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        worker_init_fn=worker_init_fn,
        pin_memory=True,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    review_dim = review_embs.shape[1] if review_embs.dim() > 1 else 384
    config["num_items"] = num_items
    config["num_users"] = num_users
    config["embedding"] = {"dim": review_dim}

    model = SemanticSASRec(
        num_items=num_items,
        num_users=num_users,
        max_len=max_len,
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
        item_tokens=data["item_tokens"],
        semantic_alpha=model_config.get("semantic_alpha", 1.0),
        lambda_global=model_config.get("lambda_global", 0.01),
        lambda_slot=model_config.get("lambda_slot", 0.01),
    ).to(device)

    if data["item_emb"] is not None and model_config.get("variant") == "sasrec_semantic_baseline":
        model.set_item_text_embs(data["item_emb"].to(device))

    print(f"Model variant: {model_config.get('variant', 'full')}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config.get("lr", 1e-3),
        weight_decay=training_config.get("weight_decay", 0.0),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
    )
    scaler = torch.cuda.amp.GradScaler() if training_config.get("use_amp", False) else None

    neg_sampler = NegativeSampler(
        num_items=num_items,
        num_negatives=training_config.get("num_negatives", 100),
        user_history=data["user_history"],
    )

    logger = TrainingLogger(output_dir, name="rec_training")
    logger.log_config(config)
    ckpt_manager = CheckpointManager(output_dir, max_keep=5, metric_name="valid_ndcg10")

    start_epoch = 1
    if args.resume:
        checkpoint = ckpt_manager.load(args.resume, model, optimizer)
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resumed from epoch {checkpoint['epoch']}")

    epochs = training_config.get("epochs", 50)
    patience = training_config.get("patience", 10)
    eval_interval = training_config.get("eval_interval", 1)
    topks = eval_config.get("topk", [10, 20])
    exclude_history = eval_config.get("exclude_history_in_full_ranking", False)

    best_metric = 0.0
    patience_counter = 0

    for epoch in range(start_epoch, epochs + 1):
        print(f"\n{'=' * 50}")
        print(f"Epoch {epoch}/{epochs}")
        print(f"{'=' * 50}")

        train_metrics = train_epoch(model, train_loader, optimizer, neg_sampler, device, config, scaler)
        print(f"Train Loss: {train_metrics['total_loss']:.4f}")
        print(
            f"  Review coverage: {train_metrics.get('review_coverage', 0):.2f} | "
            f"Step-review coverage: {train_metrics.get('step_review_coverage', 0):.2f}"
        )

        if epoch % eval_interval == 0:
            valid_metrics, eval_coverage = evaluate(
                model=model,
                dataloader=valid_loader,
                neg_sampler=neg_sampler,
                device=device,
                num_items=num_items,
                topks=topks,
                use_full_ranking=True,
                user_history=data["user_history"],
                exclude_history_in_full_ranking=exclude_history,
            )
            print(
                f"  [Eval] Review coverage: {eval_coverage['review_coverage']:.2f} | "
                f"Step-review coverage: {eval_coverage['step_review_coverage']:.2f}"
            )

            logger.log_epoch(
                epoch,
                train_metrics["total_loss"],
                valid_metrics=valid_metrics,
                extra={
                    "rec_loss": train_metrics["rec_loss"],
                    "div_loss": train_metrics["div_loss"],
                    "align_loss": train_metrics["align_loss"],
                    "lr": optimizer.param_groups[0]["lr"],
                    "review_coverage": train_metrics.get("review_coverage", 0),
                    "step_review_coverage": train_metrics.get("step_review_coverage", 0),
                },
            )
            scheduler.step(valid_metrics["NDCG@10"])

            current_metric = valid_metrics["NDCG@10"]
            ckpt_manager.save(
                model,
                optimizer,
                epoch,
                current_metric,
                config=config,
                extra={"valid_metrics": valid_metrics},
            )

            if current_metric > best_metric:
                best_metric = current_metric
                patience_counter = 0
                logger.update_best(current_metric, epoch, "NDCG@10")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

    print("\nLoading best model for final evaluation...")
    ckpt_manager.load_best(model)

    test_dataset = SeqRecDataset(os.path.join(data_dir, "test.pt"), max_len=max_len, num_items=num_items)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    test_metrics, _ = evaluate(
        model=model,
        dataloader=test_loader,
        neg_sampler=neg_sampler,
        device=device,
        num_items=num_items,
        topks=topks,
        use_full_ranking=True,
        user_history=data["user_history"],
        exclude_history_in_full_ranking=exclude_history,
    )

    print("\nTest Results:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    final_results = {
        "best_valid_metric": best_metric,
        "test_metrics": test_metrics,
        "config": config,
    }
    with open(os.path.join(output_dir, "final_results.json"), "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2, default=str)

    logger.save_history()
    print("\nTraining completed!")
    print(f"Best Valid NDCG@10: {best_metric:.4f}")
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
