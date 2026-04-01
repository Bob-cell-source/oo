"""
Stage 2: 推荐模型训练

训练融合模型 (SASRec + 语义分支)

用法:
python -m src.train_rec --config configs/beauty.yaml
"""
import os
import json
import argparse
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from .models.fusion_model import SemanticSASRec, ModelFactory
from .dataloading.dataset import SeqRecDataset
from .dataloading.sampler import NegativeSampler
from .dataloading.collate import CollateWithReviews
from .utils.seed import set_seed, worker_init_fn
from .utils.metrics import compute_metrics, batch_get_ranks
from .utils.logging_utils import TrainingLogger
from .utils.checkpoint import CheckpointManager


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_data(data_dir: str, vq_dir: str) -> Dict:
    """加载所有需要的数据"""
    data = {}
    
    # 加载统计信息
    with open(os.path.join(data_dir, 'stats.json'), 'r') as f:
        stats = json.load(f)
    data['stats'] = stats
    
    # 加载训练/验证/测试数据
    data['train'] = torch.load(os.path.join(data_dir, 'train.pt'), weights_only=False)
    data['valid'] = torch.load(os.path.join(data_dir, 'valid.pt'), weights_only=False)
    data['test'] = torch.load(os.path.join(data_dir, 'test.pt'), weights_only=False)
    
    # 加载评论embedding
    review_emb_path = os.path.join(data_dir, 'review_emb.pt')
    if os.path.exists(review_emb_path):
        data['review_emb'] = torch.load(review_emb_path, weights_only=False)
    else:
        # 创建空的评论embedding
        data['review_emb'] = torch.zeros(1, 384)
    
    # 加载item tokens (来自VQ阶段)
    item_tokens_path = os.path.join(vq_dir, 'item_tokens.pt')
    if os.path.exists(item_tokens_path):
        data['item_tokens'] = torch.load(item_tokens_path, weights_only=False)
    else:
        print(f"Warning: item_tokens.pt not found in {vq_dir}")
        data['item_tokens'] = None
    
    # 加载item text embedding (用于baseline)
    item_emb_path = os.path.join(data_dir, 'item_emb.pt')
    if os.path.exists(item_emb_path):
        data['item_emb'] = torch.load(item_emb_path, weights_only=False)
    else:
        data['item_emb'] = None
    
    # 构建用户历史 (用于负采样)
    user_history = {}
    for split in ['train', 'valid', 'test']:
        for i in range(len(data[split]['user_ids'])):
            uid = data[split]['user_ids'][i].item()
            if uid not in user_history:
                user_history[uid] = set()
            
            # 添加历史item
            seq = data[split]['history_seqs'][i]
            for item in seq:
                if item > 0:
                    user_history[uid].add(item.item())
            
            # 添加目标item
            target = data[split]['target_items'][i].item()
            user_history[uid].add(target)
    
    data['user_history'] = {k: list(v) for k, v in user_history.items()}
    
    return data


def train_epoch(
    model: SemanticSASRec,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    neg_sampler: NegativeSampler,
    device: str,
    config: dict,
    scaler: Optional[torch.cuda.amp.GradScaler] = None
) -> Dict[str, float]:
    """训练一个epoch"""
    model.train()
    
    total_loss = 0.0
    total_rec_loss = 0.0
    total_div_loss = 0.0
    total_align_loss = 0.0
    num_batches = 0
    
    use_amp = config.get('training', {}).get('use_amp', False)
    grad_clip = config.get('training', {}).get('grad_clip', 1.0)
    
    for batch in tqdm(dataloader, desc="Training"):
        # 移动数据到设备
        user_ids = batch['user_ids'].to(device)
        history_seqs = batch['history_seqs'].to(device)
        target_items = batch['target_items'].to(device)
        review_embs = batch.get('review_embeddings')
        review_mask = batch.get('review_mask')
        
        if review_embs is not None:
            review_embs = review_embs.to(device)
            review_mask = review_mask.to(device)
        
        # 负采样
        neg_items = neg_sampler.sample(user_ids, target_items)
        neg_items = neg_items.to(device)
        
        optimizer.zero_grad()
        
        if use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                results = model(
                    history_seqs, target_items, neg_items,
                    review_embs, review_mask
                )
                losses = model.compute_loss(results, loss_type="sampled_softmax")
        else:
            results = model(
                history_seqs, target_items, neg_items,
                review_embs, review_mask
            )
            losses = model.compute_loss(results, loss_type="sampled_softmax")
        
        loss = losses['total_loss']
        
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        
        total_loss += loss.item()
        total_rec_loss += losses['rec_loss'].item()
        
        if 'div_loss' in losses:
            total_div_loss += losses['div_loss'].item()
        if 'align_loss' in losses:
            total_align_loss += losses['align_loss'].item()
        
        num_batches += 1
    
    return {
        'total_loss': total_loss / num_batches,
        'rec_loss': total_rec_loss / num_batches,
        'div_loss': total_div_loss / num_batches,
        'align_loss': total_align_loss / num_batches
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
    exclude_history_in_full_ranking: bool = False
) -> Dict[str, float]:
    """
    评估模型
    
    Args:
        use_full_ranking: True=全样本评估，False=负采样评估
    """
    model.eval()
    
    all_ranks = []
    
    for batch in tqdm(dataloader, desc="Evaluating"):
        user_ids = batch['user_ids'].to(device)
        history_seqs = batch['history_seqs'].to(device)
        target_items = batch['target_items'].to(device)
        review_embs = batch.get('review_embeddings')
        review_mask = batch.get('review_mask')
        
        if review_embs is not None:
            review_embs = review_embs.to(device)
            review_mask = review_mask.to(device)
        
        batch_size = user_ids.shape[0]
        
        if use_full_ranking:
            # 全样本评估：对所有items打分
            all_items = torch.arange(1, num_items + 1, device=device)  # [1, 2, ..., num_items]
            # 扩展为batch
            candidates = all_items.unsqueeze(0).expand(batch_size, -1)  # [batch, num_items]
            
            # 预测分数
            scores = model.predict(
                history_seqs, candidates,
                review_embs, review_mask
            )  # [batch, num_items]

            if exclude_history_in_full_ranking and user_history is not None:
                for i in range(batch_size):
                    uid = user_ids[i].item()
                    target = target_items[i].item()
                    history = user_history.get(uid, [])
                    if not history:
                        continue

                    history_items = [
                        item for item in history
                        if item != target and 1 <= item <= num_items
                    ]
                    if history_items:
                        history_indices = torch.tensor(
                            [item - 1 for item in history_items],
                            device=device,
                            dtype=torch.long
                        )
                        scores[i, history_indices] = float('-inf')
            
            # 找到target在candidates中的位置
            target_indices = target_items - 1  # 因为candidates从1开始，索引从0开始
            
            # 获取排名
            ranks = batch_get_ranks(scores, target_indices)
        else:
            # 负采样评估
            neg_items = neg_sampler.sample(user_ids, target_items)
            candidates = torch.cat([target_items.unsqueeze(1).to(device), neg_items.to(device)], dim=1)
            
            scores = model.predict(
                history_seqs, candidates,
                review_embs, review_mask
            )
            
            ranks = batch_get_ranks(scores, target_indices=None)  # target在index 0
        
        all_ranks.extend(ranks.tolist())
    
    # 计算指标
    all_ranks = np.array(all_ranks)
    metrics = compute_metrics(all_ranks, topks)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train recommendation model")
    parser.add_argument('--config', type=str, default='configs/beauty.yaml', help='Config file path')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    data_config = config.get('data', {})
    model_config = config.get('model', {})
    training_config = config.get('training', {})
    eval_config = config.get('evaluation', {})
    vq_config = config.get('vq', {})
    
    # 设置随机种子
    seed = config.get('seed', 42)
    set_seed(seed)
    
    device = config.get('device', 'cuda' )
    print(f"Using device: {device}")
    
    # 数据路径
    data_dir = data_config.get('processed_dir', 'data/processed/beauty')
    vq_dir = vq_config.get('checkpoint_dir', 'outputs/vq')
    output_dir = data_config.get('output_dir', 'outputs/beauty')
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载数据
    print("Loading data...")
    data = load_data(data_dir, vq_dir)
    
    num_users = data['stats']['num_users']
    num_items = data['stats']['num_items']
    
    print(f"Users: {num_users}, Items: {num_items}")
    print(f"Train samples: {len(data['train']['user_ids'])}")
    print(f"Valid samples: {len(data['valid']['user_ids'])}")
    print(f"Test samples: {len(data['test']['user_ids'])}")
    
    # 创建数据集
    max_len = data_config.get('max_len', 20)
    max_reviews = 50
    
    train_dataset = SeqRecDataset(
        os.path.join(data_dir, 'train.pt'),
        max_len=max_len,
        num_items=num_items
    )
    
    valid_dataset = SeqRecDataset(
        os.path.join(data_dir, 'valid.pt'),
        max_len=max_len,
        num_items=num_items
    )
    
    # Collate函数
    review_embs = data['review_emb']
    collate_fn = CollateWithReviews(review_embs, max_reviews=max_reviews)
    
    # DataLoader
    batch_size = training_config.get('batch_size', 256)
    num_workers = config.get('num_workers', 0)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        worker_init_fn=worker_init_fn,
        pin_memory=True
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # 创建模型
    review_dim = review_embs.shape[1] if review_embs.dim() > 1 else 384
    
    # 更新配置
    config['num_items'] = num_items
    config['num_users'] = num_users
    config['embedding'] = {'dim': review_dim}
    
    model = SemanticSASRec(
        num_items=num_items,
        num_users=num_users,
        max_len=max_len,
        d_model=model_config.get('d_model', 128),
        sasrec_layers=model_config.get('sasrec_layers', 2),
        sasrec_heads=model_config.get('sasrec_heads', 2),
        dropout=model_config.get('dropout', 0.2),
        num_facets=vq_config.get('num_facets', 8),
        code_dim=vq_config.get('code_dim', 64),
        review_dim=review_dim,
        num_queries=model_config.get('num_queries', 4),
        semantic_score=model_config.get('semantic_score', 'gated'),
        lambda_fusion=model_config.get('lambda_fusion', 1.0),
        use_learned_gate=model_config.get('use_learned_gate', False),
        lambda_align=model_config.get('lambda_align', 0.1),
        lambda_div=model_config.get('lambda_div', 0.01),
        tau=model_config.get('tau', 0.07),
        variant=model_config.get('variant', 'full'),
        item_tokens=data['item_tokens']
    ).to(device)
    
    # 设置item text embeddings (用于baseline)
    if data['item_emb'] is not None and model_config.get('variant') == 'sasrec_semantic_baseline':
        model.set_item_text_embs(data['item_emb'].to(device))
    
    print(f"Model variant: {model_config.get('variant', 'full')}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 优化器
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config.get('lr', 0.001),
        weight_decay=training_config.get('weight_decay', 0.0)
    )
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=5,
        # verbose=True
    )
    
    # 混合精度
    use_amp = training_config.get('use_amp', False)
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    
    # 负采样器
    num_negatives = training_config.get('num_negatives', 100)
    neg_sampler = NegativeSampler(
        num_items=num_items,
        num_negatives=num_negatives,
        user_history=data['user_history']
    )
    
    # 日志和检查点
    logger = TrainingLogger(output_dir, name="rec_training")
    logger.log_config(config)
    
    ckpt_manager = CheckpointManager(
        output_dir,
        max_keep=5,
        metric_name="valid_ndcg10"
    )
    
    # 加载检查点
    start_epoch = 1
    if args.resume:
        checkpoint = ckpt_manager.load(args.resume, model, optimizer)
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resumed from epoch {checkpoint['epoch']}")
    
    # 训练
    epochs = training_config.get('epochs', 50)
    patience = training_config.get('patience', 10)
    eval_interval = training_config.get('eval_interval', 1)
    topks = eval_config.get('topk', [10, 20])
    exclude_history_in_full_ranking = eval_config.get(
        'exclude_history_in_full_ranking',
        False
    )
    
    best_metric = 0.0
    patience_counter = 0
    
    for epoch in range(start_epoch, epochs + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{epochs}")
        print(f"{'='*50}")
        
        # 训练
        train_metrics = train_epoch(
            model, train_loader, optimizer, neg_sampler,
            device, config, scaler
        )
        
        print(f"Train Loss: {train_metrics['total_loss']:.4f}")
        
        # 评估
        if epoch % eval_interval == 0:
            valid_metrics = evaluate(
                model, valid_loader, neg_sampler, device,
                num_items=num_items,
                topks=topks,
                use_full_ranking=True,  # 全样本评估
                user_history=data['user_history'],
                exclude_history_in_full_ranking=exclude_history_in_full_ranking
            )
            
            # 日志
            logger.log_epoch(
                epoch,
                train_metrics['total_loss'],
                valid_metrics=valid_metrics,
                extra={
                    'rec_loss': train_metrics['rec_loss'],
                    'div_loss': train_metrics['div_loss'],
                    'align_loss': train_metrics['align_loss'],
                    'lr': optimizer.param_groups[0]['lr']
                }
            )
            
            # 学习率调度
            scheduler.step(valid_metrics['NDCG@10'])
            
            # 保存检查点
            current_metric = valid_metrics['NDCG@10']
            ckpt_manager.save(
                model, optimizer, epoch, current_metric,
                config=config,
                extra={'valid_metrics': valid_metrics}
            )
            
            # Early stopping
            if current_metric > best_metric:
                best_metric = current_metric
                patience_counter = 0
                logger.update_best(current_metric, epoch, "NDCG@10")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
    
    # 加载最佳模型进行测试
    print("\nLoading best model for final evaluation...")
    ckpt_manager.load_best(model)
    
    test_dataset = SeqRecDataset(
        os.path.join(data_dir, 'test.pt'),
        max_len=max_len,
        num_items=num_items
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    test_metrics = evaluate(
        model, test_loader, neg_sampler, device,
        num_items=num_items,
        topks=topks,
        use_full_ranking=True,  # 全样本评估
        user_history=data['user_history'],
        exclude_history_in_full_ranking=exclude_history_in_full_ranking
    )
    
    print("\nTest Results:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # 保存最终结果
    final_results = {
        'best_valid_metric': best_metric,
        'test_metrics': test_metrics,
        'config': config
    }
    
    with open(os.path.join(output_dir, 'final_results.json'), 'w') as f:
        json.dump(final_results, f, indent=2, default=str)
    
    logger.save_history()
    
    print(f"\nTraining completed!")
    print(f"Best Valid NDCG@10: {best_metric:.4f}")
    print(f"Results saved to {output_dir}")


if __name__ == '__main__':
    main()
