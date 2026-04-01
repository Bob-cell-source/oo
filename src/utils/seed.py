"""
随机种子设置工具，确保实验可复现
"""
import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    """
    设置所有随机种子以确保可复现性
    
    Args:
        seed: 随机种子值
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 确保CUDA操作的确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int):
    """
    DataLoader worker初始化函数，确保多进程数据加载的可复现性
    
    Args:
        worker_id: worker编号
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
