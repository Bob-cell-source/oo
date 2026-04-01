"""
单元测试

测试:
1. 时间泄漏检查
2. 关键张量shape检查
3. 模型前向传播检查
"""
import os
import sys
import json
import torch
import numpy as np

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_time_leakage():
    """测试时间泄漏检查"""
    print("Testing time leakage check...")
    
    # 创建模拟数据
    samples = [
        {
            'target_ts': 1000,
            'review_indices': [0, 1, 2]
        },
        {
            'target_ts': 2000,
            'review_indices': [0, 1, 2, 3]
        }
    ]
    
    reviews = [
        {'timestamp': 500},   # OK
        {'timestamp': 800},   # OK
        {'timestamp': 950},   # OK
        {'timestamp': 1500},  # OK for sample 1, 应该OK for sample 2
    ]
    
    # 验证没有泄漏
    has_leakage = False
    for sample in samples:
        target_ts = sample['target_ts']
        for r_idx in sample['review_indices']:
            review_ts = reviews[r_idx]['timestamp']
            if review_ts >= target_ts:
                has_leakage = True
                print(f"  Leakage: target_ts={target_ts}, review_ts={review_ts}")
    
    assert not has_leakage, "Time leakage detected!"
    print("  PASSED: No time leakage")


def test_tensor_shapes():
    """测试关键张量shape"""
    print("Testing tensor shapes...")
    
    from src.models.vq import ParallelMultiCodebookVQ
    from src.models.sasrec import SASRec
    from src.models.semantic_branch import UserSemanticBranch, SemanticMatcher
    from src.models.fusion_model import SemanticSASRec
    
    # 参数
    batch_size = 4
    num_items = 100
    num_users = 50
    max_len = 20
    d_model = 64
    num_facets = 8
    code_dim = 32
    num_queries = 4
    input_dim = 128
    review_dim = 128
    max_reviews = 10
    
    # VQ模型
    vq = ParallelMultiCodebookVQ(
        input_dim=input_dim,
        num_facets=num_facets,
        codebook_size=64,
        code_dim=code_dim
    )
    
    x = torch.randn(batch_size, input_dim)
    x_recon, quantized, indices, losses = vq(x)
    
    assert x_recon.shape == (batch_size, input_dim), f"x_recon shape: {x_recon.shape}"
    assert quantized.shape == (batch_size, num_facets, code_dim), f"quantized shape: {quantized.shape}"
    assert indices.shape == (batch_size, num_facets), f"indices shape: {indices.shape}"
    print(f"  VQ: x_recon={x_recon.shape}, quantized={quantized.shape}, indices={indices.shape}")
    
    # SASRec
    sasrec = SASRec(
        num_items=num_items,
        max_len=max_len,
        d_model=d_model
    )
    
    log_seqs = torch.randint(0, num_items + 1, (batch_size, max_len))
    user_repr = sasrec.get_user_repr(log_seqs)
    
    assert user_repr.shape == (batch_size, d_model), f"user_repr shape: {user_repr.shape}"
    print(f"  SASRec: user_repr={user_repr.shape}")
    
    # 语义分支
    user_sem = UserSemanticBranch(
        review_dim=review_dim,
        num_facets=num_facets,
        code_dim=code_dim,
        num_queries=num_queries
    )
    
    review_embs = torch.randn(batch_size, max_reviews, review_dim)
    review_mask = torch.ones(batch_size, max_reviews, dtype=torch.bool)
    
    U_sem, Q_u = user_sem(review_embs, review_mask)
    
    assert U_sem.shape == (batch_size, num_facets, code_dim), f"U_sem shape: {U_sem.shape}"
    assert Q_u.shape == (batch_size, num_queries, code_dim), f"Q_u shape: {Q_u.shape}"
    print(f"  UserSemanticBranch: U_sem={U_sem.shape}, Q_u={Q_u.shape}")
    
    # 语义匹配
    matcher = SemanticMatcher(
        num_queries=num_queries,
        num_facets=num_facets,
        code_dim=code_dim,
        score_type="gated"
    )
    
    T_i = torch.randn(batch_size, num_facets, code_dim)
    s_sem = matcher(Q_u, T_i)
    
    assert s_sem.shape == (batch_size,), f"s_sem shape: {s_sem.shape}"
    print(f"  SemanticMatcher: s_sem={s_sem.shape}")
    
    # 批量item匹配
    num_cands = 5
    T_items = torch.randn(batch_size, num_cands, num_facets, code_dim)
    s_sem_batch = matcher.forward_batch_items(Q_u, T_items)
    
    assert s_sem_batch.shape == (batch_size, num_cands), f"s_sem_batch shape: {s_sem_batch.shape}"
    print(f"  SemanticMatcher (batch): s_sem_batch={s_sem_batch.shape}")
    
    print("  PASSED: All tensor shapes correct")


def test_fusion_model():
    """测试融合模型"""
    print("Testing fusion model...")
    
    from src.models.fusion_model import SemanticSASRec
    
    # 参数
    batch_size = 4
    num_items = 100
    num_users = 50
    max_len = 20
    d_model = 64
    num_facets = 8
    code_dim = 32
    num_queries = 4
    review_dim = 128
    max_reviews = 10
    num_neg = 10
    
    # 创建模型
    item_tokens = torch.randn(num_items + 1, num_facets, code_dim)
    
    model = SemanticSASRec(
        num_items=num_items,
        num_users=num_users,
        max_len=max_len,
        d_model=d_model,
        num_facets=num_facets,
        code_dim=code_dim,
        review_dim=review_dim,
        num_queries=num_queries,
        variant="full",
        item_tokens=item_tokens
    )
    
    # 准备输入
    log_seqs = torch.randint(0, num_items + 1, (batch_size, max_len))
    target_items = torch.randint(1, num_items + 1, (batch_size,))
    neg_items = torch.randint(1, num_items + 1, (batch_size, num_neg))
    review_embs = torch.randn(batch_size, max_reviews, review_dim)
    review_mask = torch.ones(batch_size, max_reviews, dtype=torch.bool)
    
    # 前向传播
    results = model(log_seqs, target_items, neg_items, review_embs, review_mask)
    
    assert 's_total_pos' in results
    assert 's_total_neg' in results
    assert results['s_total_pos'].shape == (batch_size,)
    assert results['s_total_neg'].shape == (batch_size, num_neg)
    print(f"  Forward: s_total_pos={results['s_total_pos'].shape}, s_total_neg={results['s_total_neg'].shape}")
    
    # 计算损失
    losses = model.compute_loss(results)
    
    assert 'total_loss' in losses
    assert losses['total_loss'].requires_grad
    print(f"  Loss: total_loss={losses['total_loss'].item():.4f}")
    
    # 预测
    candidates = torch.randint(1, num_items + 1, (batch_size, 5))
    scores = model.predict(log_seqs, candidates, review_embs, review_mask)
    
    assert scores.shape == (batch_size, 5)
    print(f"  Predict: scores={scores.shape}")
    
    print("  PASSED: Fusion model works correctly")


def test_variants():
    """测试不同模型变体"""
    print("Testing model variants...")
    
    from src.models.fusion_model import SemanticSASRec
    
    # 参数
    batch_size = 4
    num_items = 100
    num_users = 50
    max_len = 20
    d_model = 64
    num_facets = 8
    code_dim = 32
    num_queries = 4
    review_dim = 128
    max_reviews = 10
    num_neg = 10
    
    # 准备输入
    log_seqs = torch.randint(0, num_items + 1, (batch_size, max_len))
    target_items = torch.randint(1, num_items + 1, (batch_size,))
    neg_items = torch.randint(1, num_items + 1, (batch_size, num_neg))
    review_embs = torch.randn(batch_size, max_reviews, review_dim)
    review_mask = torch.ones(batch_size, max_reviews, dtype=torch.bool)
    
    item_tokens = torch.randn(num_items + 1, num_facets, code_dim)
    item_text_embs = torch.randn(num_items + 1, review_dim)
    
    variants = ['sasrec_only', 'sasrec_semantic_baseline', 'sasrec_vq_simple', 'full']
    
    for variant in variants:
        print(f"  Testing variant: {variant}")
        
        model = SemanticSASRec(
            num_items=num_items,
            num_users=num_users,
            max_len=max_len,
            d_model=d_model,
            num_facets=num_facets,
            code_dim=code_dim,
            review_dim=review_dim,
            num_queries=num_queries,
            variant=variant,
            item_tokens=item_tokens
        )
        
        if variant == 'sasrec_semantic_baseline':
            model.set_item_text_embs(item_text_embs)
        
        # 前向传播
        results = model(log_seqs, target_items, neg_items, review_embs, review_mask)
        losses = model.compute_loss(results)
        
        assert losses['total_loss'].requires_grad
        print(f"    loss={losses['total_loss'].item():.4f}")
    
    print("  PASSED: All variants work correctly")


def test_dataset_collate():
    """测试数据集和collate函数"""
    print("Testing dataset and collate...")
    
    from src.dataloading.collate import seq_rec_collate_fn, CollateWithReviews
    
    # 模拟batch数据
    batch = [
        {
            'user_id': torch.tensor(1),
            'history_seq': torch.tensor([1, 2, 3, 0, 0]),
            'target_item': torch.tensor(4),
            'target_ts': torch.tensor(1000),
            'review_indices': [0, 1],
            'idx': 0
        },
        {
            'user_id': torch.tensor(2),
            'history_seq': torch.tensor([5, 6, 0, 0, 0]),
            'target_item': torch.tensor(7),
            'target_ts': torch.tensor(2000),
            'review_indices': [2, 3, 4],
            'idx': 1
        }
    ]
    
    result = seq_rec_collate_fn(batch, max_reviews=10)
    
    assert result['user_ids'].shape == (2,)
    assert result['history_seqs'].shape == (2, 5)
    assert result['target_items'].shape == (2,)
    assert result['review_indices'].shape == (2, 10)
    assert result['review_mask'].shape == (2, 10)
    
    print(f"  user_ids={result['user_ids'].shape}")
    print(f"  history_seqs={result['history_seqs'].shape}")
    print(f"  review_indices={result['review_indices'].shape}")
    print(f"  review_mask={result['review_mask'].shape}")
    
    # 测试带评论embedding的collate
    review_embeddings = torch.randn(10, 64)
    collate_with_reviews = CollateWithReviews(review_embeddings, max_reviews=10)
    
    result2 = collate_with_reviews(batch)
    
    assert 'review_embeddings' in result2
    assert result2['review_embeddings'].shape == (2, 10, 64)
    print(f"  review_embeddings={result2['review_embeddings'].shape}")
    
    print("  PASSED: Dataset and collate work correctly")


def run_all_tests():
    """运行所有测试"""
    print("="*50)
    print("Running all unit tests")
    print("="*50)
    
    test_time_leakage()
    print()
    
    test_tensor_shapes()
    print()
    
    test_fusion_model()
    print()
    
    test_variants()
    print()
    
    test_dataset_collate()
    print()
    
    print("="*50)
    print("All tests PASSED!")
    print("="*50)


if __name__ == '__main__':
    run_all_tests()
