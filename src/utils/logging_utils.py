"""
日志工具
"""
import os
import json
import logging
from datetime import datetime
from typing import Any, Dict, Optional


def setup_logger(
    name: str,
    log_dir: str,
    level: int = logging.INFO,
    console: bool = True
) -> logging.Logger:
    """
    设置日志器
    
    Args:
        name: 日志器名称
        log_dir: 日志保存目录
        level: 日志级别
        console: 是否输出到控制台
    
    Returns:
        配置好的logger
    """
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers = []  # 清除已有handlers
    
    # 文件handler
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(level)
    
    # 格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # 控制台handler
    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    return logger


class TrainingLogger:
    """训练日志记录器"""
    
    def __init__(self, log_dir: str, name: str = "training"):
        """
        Args:
            log_dir: 日志保存目录
            name: 日志名称
        """
        self.log_dir = log_dir
        self.name = name
        os.makedirs(log_dir, exist_ok=True)
        
        self.logger = setup_logger(name, log_dir)
        self.history = {
            'train_loss': [],
            'valid_metrics': [],
            'test_metrics': [],
            'epochs': []
        }
        self.best_metric = None
        self.best_epoch = None
    
    def log(self, message: str, level: str = "info"):
        """记录日志消息"""
        getattr(self.logger, level)(message)
    
    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        valid_metrics: Optional[Dict[str, float]] = None,
        test_metrics: Optional[Dict[str, float]] = None,
        extra: Optional[Dict[str, Any]] = None
    ):
        """
        记录epoch级别的日志
        
        Args:
            epoch: 当前epoch
            train_loss: 训练损失
            valid_metrics: 验证集指标
            test_metrics: 测试集指标
            extra: 额外信息
        """
        self.history['epochs'].append(epoch)
        self.history['train_loss'].append(train_loss)
        
        msg = f"Epoch {epoch} | Train Loss: {train_loss:.4f}"
        
        if valid_metrics:
            self.history['valid_metrics'].append(valid_metrics)
            for k, v in valid_metrics.items():
                msg += f" | Valid {k}: {v:.4f}"
        
        if test_metrics:
            self.history['test_metrics'].append(test_metrics)
            for k, v in test_metrics.items():
                msg += f" | Test {k}: {v:.4f}"
        
        if extra:
            for k, v in extra.items():
                if isinstance(v, float):
                    msg += f" | {k}: {v:.4f}"
                else:
                    msg += f" | {k}: {v}"
        
        self.logger.info(msg)
    
    def log_vq_stats(self, epoch: int, stats: Dict[str, float]):
        """记录VQ码本统计"""
        msg = f"Epoch {epoch} Codebook Stats:\n"
        
        num_facets = sum(1 for k in stats if k.startswith('facet_') and k.endswith('_usage'))
        
        for f in range(num_facets):
            usage = stats.get(f'facet_{f}_usage', 0)
            entropy = stats.get(f'facet_{f}_entropy', 0)
            max_ratio = stats.get(f'facet_{f}_max_ratio', 0)
            msg += f"  Facet {f}: usage={usage*100:.1f}%, entropy={entropy:.2f}, max_code_ratio={max_ratio*100:.1f}%\n"
        
        msg += f"  Average: usage={stats['avg_usage']*100:.1f}%, entropy={stats['avg_entropy']:.2f}"
        
        self.logger.info(msg)
    
    def update_best(self, metric: float, epoch: int, metric_name: str = "NDCG@10"):
        """更新最佳指标"""
        if self.best_metric is None or metric > self.best_metric:
            self.best_metric = metric
            self.best_epoch = epoch
            self.logger.info(f"New best {metric_name}: {metric:.4f} at epoch {epoch}")
            return True
        return False
    
    def save_history(self):
        """保存训练历史"""
        history_file = os.path.join(self.log_dir, f"{self.name}_history.json")
        
        save_data = {
            'history': self.history,
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch
        }
        
        with open(history_file, 'w') as f:
            json.dump(save_data, f, indent=2)
    
    def log_config(self, config: Dict[str, Any]):
        """保存配置"""
        config_file = os.path.join(self.log_dir, "config.json")
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2, default=str)
        
        self.logger.info(f"Config saved to {config_file}")
