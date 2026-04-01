"""
评测脚本

支持三种评测模式:
1. sampled: 1正例 + N负例
2. full: 对全量item打分
3. rerank: 先用协同分支召回topK，再用完整模型重排

用法:
python -m src.evaluate --config configs/beauty.yaml --split test
python -m src.evaluate --config configs/beauty.yaml --split test --eval_mode full
python -m src.evaluate --config configs/beauty.yaml --split test --eval_mode rerank --topk 200
"""
import os
import json
import argparse
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from .models.fusion_model import SemanticSASRec
from .dataloading.dataset import SeqRecDataset
from .dataloading.sampler import NegativeSampler
from .dataloading.collate import CollateWithReviews
from .utils.seed import set_seed
from .utils.metrics import compute_metrics, batch_get_ranks


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_model_and_data(config: dict, device: str) -> tuple:
    """加载模型和数据"""
    data_config = config.get('data', {})
    model_config = config.get('model', {})
    vq_config = config.get('vq', {})
    
    data_dir = data_config.get('processed_dir', 'data/processed/beauty')
    vq_dir = vq_config.get('checkpoint_dir', 'outputs/vq')
    output_dir = data_config.get('output_dir', 'outputs/beauty')
    
    # 加载统计信息
    with open(os.path.join(data_dir, 'stats.json'), 'r') as f:
        stats = json.load(f)
    
    num_users = stats['num_users']
    num_items = stats['num_items']
    
    # 加载评论embedding
    review_emb_path = os.path.join(data_dir, 'review_emb.pt')
    if os.path.exists(review_emb_path):
        review_emb = torch.load(review_emb_path, weights_only=False)
    else:
        review_emb = torch.zeros(1, 384)
    
    review_dim = review_emb.shape[1] if review_emb.dim() > 1 else 384
    
    # 加载item tokens
    item_tokens_path = os.path.join(vq_dir, 'item_tokens.pt')
    if os.path.exists(item_tokens_path):
        item_tokens = torch.load(item_tokens_path, weights_only=False)
    else:
        item_tokens = None
    
    # 加载item text embedding
    item_emb_path = os.path.join(data_dir, 'item_emb.pt')
    if os.path.exists(item_emb_path):
        item_emb = torch.load(item_emb_path, weights_only=False)
    else:
        item_emb = None
    
    max_len = data_config.get('max_len', 20)
    
    # 创建模型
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
        item_tokens=item_tokens
    ).to(device)
    
    # 设置item text embeddings
    if item_emb is not None and model_config.get('variant') == 'sasrec_semantic_baseline':
        model.set_item_text_embs(item_emb.to(device))
    
    # 加载最佳模型
    best_model_path = os.path.join(output_dir, 'best_model.pt')
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from {best_model_path}")
    else:
        print(f"Warning: best_model.pt not found in {output_dir}")
    
    # 构建用户历史
    user_history = {}
    for split in ['train', 'valid', 'test']:
        data_path = os.path.join(data_dir, f'{split}.pt')
        if os.path.exists(data_path):
            data = torch.load(data_path, weights_only=False)
            for i in range(len(data['user_ids'])):
                uid = data['user_ids'][i].item()
                if uid not in user_history:
                    user_history[uid] = set()
                
                seq = data['history_seqs'][i]
                for item in seq:
                    if item > 0:
                        user_history[uid].add(item.item())
                
                target = data['target_items'][i].item()
                user_history[uid].add(target)
    
    user_history = {k: list(v) for k, v in user_history.items()}
    
    return model, review_emb, user_history, stats


@torch.no_grad()
def evaluate_sampled(
    model: nn.Module,
    dataloader: DataLoader,
    neg_sampler: NegativeSampler,
    device: str,
    topks: List[int] = [10, 20]
) -> Dict[str, float]:
    """Sampled ranking评测"""
    model.eval()
    
    all_ranks = []
    
    for batch in tqdm(dataloader, desc="Evaluating (sampled)"):
        user_ids = batch['user_ids'].to(device)
        history_seqs = batch['history_seqs'].to(device)
        target_items = batch['target_items'].to(device)
        review_embs = batch.get('review_embeddings')
        review_mask = batch.get('review_mask')
        
        if review_embs is not None:
            review_embs = review_embs.to(device)
            review_mask = review_mask.to(device)
        
        # 采样负例
        neg_items = neg_sampler.sample(user_ids, target_items)
        
        # 候选集: [正例, 负例...]
        candidates = torch.cat([target_items.unsqueeze(1), neg_items], dim=1).to(device)
        
        # 预测分数
        scores = model.predict(
            history_seqs, candidates,
            review_embs, review_mask
        )
        
        # 获取正例排名
        ranks = batch_get_ranks(scores, target_indices=None)
        all_ranks.extend(ranks.tolist())
    
    # 计算指标
    all_ranks = np.array(all_ranks)
    metrics = compute_metrics(all_ranks, topks)
    
    return metrics


@torch.no_grad()
def evaluate_full(
    model: nn.Module,
    dataloader: DataLoader,
    num_items: int,
    user_history: Dict[int, List[int]],
    device: str,
    topks: List[int] = [10, 20],
    exclude_history_in_full_ranking: bool = True,
    candidate_chunk_size: int = 512,
    legacy_user_loop: bool = False
) -> Dict[str, float]:
    """Full ranking评测"""
    model.eval()
    
    all_ranks = []
    all_items = torch.arange(1, num_items + 1, dtype=torch.long, device=device)
    
    for batch in tqdm(dataloader, desc="Evaluating (full)"):
        user_ids = batch['user_ids'].to(device)
        history_seqs = batch['history_seqs'].to(device)
        target_items = batch['target_items'].to(device)
        review_embs = batch.get('review_embeddings')
        review_mask = batch.get('review_mask')
        
        if review_embs is not None:
            review_embs = review_embs.to(device)
            review_mask = review_mask.to(device)
        
        batch_size = user_ids.shape[0]

        if not legacy_user_loop:
            step = max(1, candidate_chunk_size)
            score_chunks = []
            for start in range(0, num_items, step):
                end = min(start + step, num_items)
                candidate_chunk = all_items[start:end].unsqueeze(0).expand(batch_size, -1)
                chunk_scores = model.predict(
                    history_seqs,
                    candidate_chunk,
                    review_embs,
                    review_mask
                )
                score_chunks.append(chunk_scores)

            scores = torch.cat(score_chunks, dim=1)

            if exclude_history_in_full_ranking:
                for i in range(batch_size):
                    uid = user_ids[i].item()
                    target = target_items[i].item()
                    history = set(user_history.get(uid, []))
                    history.discard(target)
                    if not history:
                        continue

                    history_idx = torch.tensor(
                        [item - 1 for item in history if 1 <= item <= num_items],
                        dtype=torch.long,
                        device=device
                    )
                    if history_idx.numel() > 0:
                        scores[i, history_idx] = float('-inf')

            target_indices = target_items - 1
            ranks = batch_get_ranks(scores, target_indices=target_indices)
            all_ranks.extend(ranks.tolist())
            continue
        
        for i in range(batch_size):
            uid = user_ids[i].item()
            target = target_items[i].item()
            
            # 获取用户历史
            history = set(user_history.get(uid, []))
            history.discard(target)  # 排除目标item
            
            # 构建候选集
            candidates = [target]  # 正例在最前面
            for item in range(1, num_items + 1):
                if item == target:
                    continue
                if exclude_history_in_full_ranking and item in history:
                    continue
                candidates.append(item)
            
            candidates = torch.tensor(candidates, dtype=torch.long, device=device).unsqueeze(0)
            
            # 单样本预测
            single_seq = history_seqs[i:i+1]
            single_review_embs = review_embs[i:i+1] if review_embs is not None else None
            single_review_mask = review_mask[i:i+1] if review_mask is not None else None
            
            scores = model.predict(
                single_seq, candidates,
                single_review_embs, single_review_mask
            )
            
            # 正例排名
            rank = batch_get_ranks(scores, target_indices=None)[0]
            all_ranks.append(rank)
    
    # 计算指标
    all_ranks = np.array(all_ranks)
    metrics = compute_metrics(all_ranks, topks)
    
    return metrics


@torch.no_grad()
def evaluate_rerank(
    model: nn.Module,
    dataloader: DataLoader,
    num_items: int,
    user_history: Dict[int, List[int]],
    device: str,
    topk: int = 200,
    final_topks: List[int] = [10, 20]
) -> Dict[str, float]:
    """
    Rerank评测
    
    先用协同分支召回topK，再用完整模型重排
    """
    model.eval()
    
    all_ranks = []
    
    for batch in tqdm(dataloader, desc=f"Evaluating (rerank top{topk})"):
        user_ids = batch['user_ids'].to(device)
        history_seqs = batch['history_seqs'].to(device)
        target_items = batch['target_items'].to(device)
        review_embs = batch.get('review_embeddings')
        review_mask = batch.get('review_mask')
        
        if review_embs is not None:
            review_embs = review_embs.to(device)
            review_mask = review_mask.to(device)
        
        batch_size = user_ids.shape[0]
        
        for i in range(batch_size):
            uid = user_ids[i].item()
            target = target_items[i].item()
            
            # 获取用户历史
            history = set(user_history.get(uid, []))
            history.discard(target)
            
            # 构建全量候选集
            all_candidates = [item for item in range(1, num_items + 1) 
                            if item not in history]
            all_candidates = torch.tensor(all_candidates, dtype=torch.long, device=device).unsqueeze(0)
            
            # 单样本
            single_seq = history_seqs[i:i+1]
            
            # Stage 1: 协同分支召回
            collab_scores = model.sasrec.predict(single_seq, all_candidates)
            
            # 获取topK
            _, topk_indices = collab_scores[0].topk(min(topk, len(all_candidates[0])))
            topk_items = all_candidates[0][topk_indices].unsqueeze(0)
            
            # 检查目标是否在topK中
            target_in_topk = target in topk_items[0].tolist()
            
            if not target_in_topk:
                # 如果目标不在召回集中，将其加入
                topk_items = torch.cat([
                    torch.tensor([[target]], device=device),
                    topk_items[:, :-1]
                ], dim=1)
            
            # Stage 2: 完整模型重排
            single_review_embs = review_embs[i:i+1] if review_embs is not None else None
            single_review_mask = review_mask[i:i+1] if review_mask is not None else None
            
            final_scores = model.predict(
                single_seq, topk_items,
                single_review_embs, single_review_mask
            )
            
            # 获取目标的排名
            target_idx = (topk_items[0] == target).nonzero(as_tuple=True)[0]
            if len(target_idx) > 0:
                target_idx = target_idx[0].item()
                sorted_indices = final_scores[0].argsort(descending=True)
                rank = (sorted_indices == target_idx).nonzero(as_tuple=True)[0].item()
            else:
                rank = topk  # 不在召回集中
            
            all_ranks.append(rank)
    
    # 计算指标
    all_ranks = np.array(all_ranks)
    metrics = compute_metrics(all_ranks, final_topks)
    
    return metrics


def run_ablation(
    config: dict,
    device: str,
    split: str = "test"
):
    """
    运行消融实验
    
    测试四种模型变体:
    1. sasrec_only
    2. sasrec_semantic_baseline
    3. sasrec_vq_simple
    4. full
    """
    variants = [
        'sasrec_only',
        'sasrec_semantic_baseline',
        'sasrec_vq_simple',
        'full'
    ]
    
    results = {}
    
    for variant in variants:
        print(f"\n{'='*50}")
        print(f"Evaluating variant: {variant}")
        print(f"{'='*50}")
        
        # 更新配置
        config['model']['variant'] = variant
        
        # 加载模型和数据
        model, review_emb, user_history, stats = load_model_and_data(config, device)
        
        # 创建数据加载器
        data_config = config.get('data', {})
        data_dir = data_config.get('processed_dir', 'data/processed/beauty')
        max_len = data_config.get('max_len', 20)
        
        dataset = SeqRecDataset(
            os.path.join(data_dir, f'{split}.pt'),
            max_len=max_len,
            num_items=stats['num_items']
        )
        
        collate_fn = CollateWithReviews(review_emb, max_reviews=50)
        
        dataloader = DataLoader(
            dataset,
            batch_size=config.get('training', {}).get('batch_size', 256),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn
        )
        
        # 负采样器
        neg_sampler = NegativeSampler(
            num_items=stats['num_items'],
            num_negatives=config.get('evaluation', {}).get('num_neg_samples', 99),
            user_history=user_history
        )
        
        # 评测
        topks = config.get('evaluation', {}).get('topk', [10, 20])
        metrics = evaluate_sampled(model, dataloader, neg_sampler, device, topks)
        
        results[variant] = metrics
        
        print(f"Results for {variant}:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate model")
    parser.add_argument('--config', type=str, default='configs/beauty.yaml', help='Config file path')
    parser.add_argument('--split', type=str, default='test', choices=['valid', 'test'])
    parser.add_argument('--eval_mode', type=str, default='sampled', 
                       choices=['sampled', 'full', 'rerank'])
    parser.add_argument('--topk', type=int, default=200, help='Top-K for rerank mode')
    parser.add_argument('--ablation', action='store_true', help='Run ablation study')
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 设置随机种子
    seed = config.get('seed', 42)
    set_seed(seed)
    
    device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 运行消融实验
    if args.ablation:
        results = run_ablation(config, device, args.split)
        
        # 保存结果
        output_dir = config.get('data', {}).get('output_dir', 'outputs/beauty')
        with open(os.path.join(output_dir, 'ablation_results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        
        print("\n" + "="*50)
        print("Ablation Results Summary")
        print("="*50)
        for variant, metrics in results.items():
            print(f"{variant}:")
            for k, v in metrics.items():
                print(f"  {k}: {v:.4f}")
        
        return
    
    # 加载模型和数据
    model, review_emb, user_history, stats = load_model_and_data(config, device)
    
    # 创建数据加载器
    data_config = config.get('data', {})
    data_dir = data_config.get('processed_dir', 'data/processed/beauty')
    max_len = data_config.get('max_len', 20)
    
    dataset = SeqRecDataset(
        os.path.join(data_dir, f'{args.split}.pt'),
        max_len=max_len,
        num_items=stats['num_items']
    )
    
    collate_fn = CollateWithReviews(review_emb, max_reviews=50)
    
    dataloader = DataLoader(
        dataset,
        batch_size=config.get('training', {}).get('batch_size', 256),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )
    
    topks = config.get('evaluation', {}).get('topk', [10, 20])
    exclude_history_in_full_ranking = config.get('evaluation', {}).get(
        'exclude_history_in_full_ranking',
        True
    )
    full_chunk_size = config.get('evaluation', {}).get('full_chunk_size', 512)
    legacy_full_eval_loop = config.get('evaluation', {}).get('legacy_full_eval_loop', False)
    
    # 评测
    if args.eval_mode == 'sampled':
        neg_sampler = NegativeSampler(
            num_items=stats['num_items'],
            num_negatives=config.get('evaluation', {}).get('num_neg_samples', 99),
            user_history=user_history
        )
        metrics = evaluate_sampled(model, dataloader, neg_sampler, device, topks)
    
    elif args.eval_mode == 'full':
        metrics = evaluate_full(
            model, dataloader, stats['num_items'],
            user_history, device, topks,
            exclude_history_in_full_ranking=exclude_history_in_full_ranking,
            candidate_chunk_size=full_chunk_size,
            legacy_user_loop=legacy_full_eval_loop
        )
    
    elif args.eval_mode == 'rerank':
        metrics = evaluate_rerank(
            model, dataloader, stats['num_items'],
            user_history, device, args.topk, topks
        )
    
    # 输出结果
    print(f"\n{'='*50}")
    print(f"{args.split.capitalize()} Results ({args.eval_mode} mode)")
    print(f"{'='*50}")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # 保存结果
    output_dir = config.get('data', {}).get('output_dir', 'outputs/beauty')
    results_file = os.path.join(output_dir, f'{args.split}_{args.eval_mode}_results.json')
    with open(results_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\nResults saved to {results_file}")


if __name__ == '__main__':
    main()
