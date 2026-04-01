"""
Stage 1: 并行多码本VQ预训练

训练VQ模型，将item的文本embedding压缩为F个facet tokens

输出:
- item_code_indices.pt: [num_items, F] code索引
- item_tokens.pt: [num_items, F, d] facet tokens
- vq_model.pt: 模型checkpoint

用法:
python -m src.train_vq --config configs/vq.yaml
"""
import os
import json
import argparse
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import yaml

from .models.vq import ParallelMultiCodebookVQ
from .utils.seed import set_seed
from .utils.logging_utils import TrainingLogger
from .utils.checkpoint import CheckpointManager


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    log_interval: int = 50
) -> Dict[str, float]:
    """训练一个epoch"""
    model.train()
    
    total_loss = 0.0
    total_recon = 0.0
    total_vq = 0.0
    total_commitment = 0.0
    total_usage = 0.0
    num_batches = 0
    
    for batch_idx, (indices, embeddings) in enumerate(dataloader):
        embeddings = embeddings.to(device)
        
        optimizer.zero_grad()
        
        x_recon, quantized, code_indices, losses = model(embeddings)
        
        loss = losses['total_loss']
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        total_recon += losses['recon_loss'].item()
        total_vq += losses['vq_loss'].item()
        total_commitment += losses['commitment_loss'].item()
        total_usage += losses.get('usage_loss', torch.tensor(0.0)).item()
        num_batches += 1
        
        if (batch_idx + 1) % log_interval == 0:
            print(f"  Batch {batch_idx + 1}/{len(dataloader)} | "
                  f"Loss: {loss.item():.4f} | "
                  f"Recon: {losses['recon_loss'].item():.4f} | "
                  f"VQ: {losses['vq_loss'].item():.4f}")
    
    return {
        'total_loss': total_loss / num_batches,
        'recon_loss': total_recon / num_batches,
        'vq_loss': total_vq / num_batches,
        'commitment_loss': total_commitment / num_batches,
        'usage_loss': total_usage / num_batches
    }


def save_vq_artifacts(
    model: nn.Module,
    item_embeddings: torch.Tensor,
    num_items: int,
    output_dir: str,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss_value: float,
    config: dict,
    batch_size: int,
    device: str
) -> tuple:
    """Save model checkpoint and cached item tokens/indices."""
    item_tokens, item_indices = extract_all_tokens(
        model, item_embeddings, batch_size, device
    )

    padded_tokens = torch.zeros(num_items + 1, item_tokens.shape[1], item_tokens.shape[2])
    padded_tokens[1:] = item_tokens

    padded_indices = torch.zeros(num_items + 1, item_indices.shape[1], dtype=torch.long)
    padded_indices[1:] = item_indices

    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss_value,
        'config': config
    }, os.path.join(output_dir, 'vq_model.pt'))

    torch.save(padded_indices, os.path.join(output_dir, 'item_code_indices.pt'))
    torch.save(padded_tokens, os.path.join(output_dir, 'item_tokens.pt'))

    return item_tokens, item_indices


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: str
) -> Dict[str, float]:
    """评估模型"""
    model.eval()
    
    total_loss = 0.0
    total_recon = 0.0
    num_batches = 0
    
    for indices, embeddings in dataloader:
        embeddings = embeddings.to(device)
        
        x_recon, quantized, code_indices, losses = model(embeddings)
        
        total_loss += losses['total_loss'].item()
        total_recon += losses['recon_loss'].item()
        num_batches += 1
    
    return {
        'total_loss': total_loss / num_batches,
        'recon_loss': total_recon / num_batches
    }


@torch.no_grad()
def extract_all_tokens(
    model: nn.Module,
    item_embeddings: torch.Tensor,
    batch_size: int = 256,
    device: str = "cuda"
) -> tuple:
    """
    提取所有item的tokens和indices
    
    Returns:
        item_tokens: [num_items, F, d]
        item_indices: [num_items, F]
    """
    model.eval()
    
    num_items = item_embeddings.shape[0]
    all_tokens = []
    all_indices = []
    
    for i in range(0, num_items, batch_size):
        batch = item_embeddings[i:i + batch_size].to(device)
        tokens, indices = model.get_item_tokens(batch)
        all_tokens.append(tokens.cpu())
        all_indices.append(indices.cpu())
    
    item_tokens = torch.cat(all_tokens, dim=0)
    item_indices = torch.cat(all_indices, dim=0)
    
    return item_tokens, item_indices


def main():
    parser = argparse.ArgumentParser(description="Train VQ model")
    parser.add_argument('--config', type=str, default='configs/vq.yaml', help='Config file path')
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    vq_config = config.get('vq', {})
    data_config = config.get('data', {})
    
    # 设置随机种子
    seed = config.get('seed', 42)
    set_seed(seed)
    
    device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 数据路径
    data_dir = data_config.get('processed_dir', 'data/processed/beauty')
    output_dir = vq_config.get('checkpoint_dir', data_config.get('output_dir', 'outputs/vq'))
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载item embeddings
    item_emb_path = os.path.join(data_dir, 'item_emb.pt')
    print(f"Loading item embeddings from {item_emb_path}")
    item_embeddings = torch.load(item_emb_path, weights_only=False)
    
    # 跳过padding (index 0)
    item_embeddings = item_embeddings[1:]  # [num_items, emb_dim]
    num_items, input_dim = item_embeddings.shape
    print(f"Loaded {num_items} items with dimension {input_dim}")
    
    # 创建数据集和dataloader
    dataset = TensorDataset(
        torch.arange(num_items),
        item_embeddings
    )
    
    batch_size = vq_config.get('batch_size', 256)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    # 创建模型
    model = ParallelMultiCodebookVQ(
        input_dim=input_dim,
        num_facets=vq_config.get('num_facets', 8),
        codebook_size=vq_config.get('codebook_size', 256),
        code_dim=vq_config.get('code_dim', 64),
        encoder_hidden=vq_config.get('encoder_hidden', [512, 512]),
        decoder_hidden=vq_config.get('decoder_hidden', [512, 512]),
        commitment_weight=vq_config.get('commitment_weight', 0.1),
        use_ema=vq_config.get('use_ema', True),
        ema_decay=vq_config.get('ema_decay', 0.99),
        usage_loss_weight=vq_config.get('usage_loss_weight', 0.1),
        assignment_temp=vq_config.get('assignment_temp', 0.2)
    ).to(device)
    
    print(f"Model: {model}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 优化器
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=vq_config.get('lr', 0.001),
        weight_decay=vq_config.get('weight_decay', 0.0001)
    )
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=vq_config.get('epochs', 100),
        eta_min=1e-6
    )
    
    # 日志
    logger = TrainingLogger(output_dir, name="vq_training")
    logger.log_config(config)
    
    # 训练
    epochs = vq_config.get('epochs', 100)
    log_interval = vq_config.get('log_interval', 50)
    save_interval = vq_config.get('save_interval', 10)
    dead_code_reset_interval = vq_config.get('dead_code_reset_interval', 5)
    dead_code_threshold = vq_config.get('dead_code_threshold', 2)
    dead_code_warmup = vq_config.get('dead_code_warmup', 5)
    min_usage_for_best = vq_config.get('min_usage_for_best', 0.05)
    
    best_loss = float('inf')
    best_usage = -1.0
    latest_stats = None
    item_embeddings_np = item_embeddings.cpu().numpy()
    
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")

        if hasattr(model, 'reset_usage_stats'):
            model.reset_usage_stats()
        
        # 训练
        train_metrics = train_epoch(
            model, dataloader, optimizer, device, log_interval
        )
        
        # 更新学习率
        scheduler.step()
        
        # 日志
        logger.log_epoch(
            epoch,
            train_metrics['total_loss'],
            extra={
                'recon_loss': train_metrics['recon_loss'],
                'vq_loss': train_metrics['vq_loss'],
                'usage_loss': train_metrics['usage_loss'],
                'lr': scheduler.get_last_lr()[0]
            }
        )

        if (
            hasattr(model, 'reset_dead_codes')
            and epoch >= dead_code_warmup
            and dead_code_reset_interval > 0
            and epoch % dead_code_reset_interval == 0
        ):
            reset_count = model.reset_dead_codes(
                item_embeddings_np,
                threshold=dead_code_threshold
            )
            print(f"Dead code reset: {reset_count}")
        
        # 码本统计
        if epoch % save_interval == 0 or epoch == epochs:
            # 提取所有tokens用于统计
            item_tokens, item_indices = extract_all_tokens(
                model, item_embeddings, batch_size, device
            )
            
            # 计算使用统计
            stats = model.get_codebook_usage_stats(item_indices)
            latest_stats = stats
            logger.log_vq_stats(epoch, stats)
            
            # 保存统计
            stats_path = os.path.join(output_dir, f'codebook_stats_epoch{epoch}.json')
            with open(stats_path, 'w') as f:
                json.dump(stats, f, indent=2)

            current_usage = stats.get('avg_usage', 0.0)
            current_loss = train_metrics['total_loss']

            should_save = False
            if current_usage >= min_usage_for_best:
                if current_usage > best_usage + 1e-8:
                    should_save = True
                elif abs(current_usage - best_usage) <= 1e-8 and current_loss < best_loss:
                    should_save = True
            elif best_usage < min_usage_for_best and current_loss < best_loss:
                should_save = True

            if should_save:
                best_loss = current_loss
                best_usage = current_usage
                save_vq_artifacts(
                    model,
                    item_embeddings,
                    num_items,
                    output_dir,
                    optimizer,
                    epoch,
                    best_loss,
                    vq_config,
                    batch_size,
                    device
                )
                print(
                    f"Saved best model | loss={best_loss:.4f} | "
                    f"avg_usage={best_usage:.4f}"
                )
    
    # 保存最终统计
    final_stats_path = os.path.join(output_dir, 'codebook_stats.json')
    with open(final_stats_path, 'w') as f:
        json.dump(latest_stats or {}, f, indent=2)
    
    logger.save_history()
    
    print(f"\nTraining completed!")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Outputs saved to {output_dir}")


if __name__ == '__main__':
    main()
