"""
并行多码本VQ (Vector Quantization) 模块

将item的文本embedding压缩为F个facet token

注意：此模块已废弃，使用 vq_semanticid.py 中的改进实现
"""
import os
import sys

# 确保能正确导入 vq_semanticid
_repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from vq_semanticid import ParallelMultiCodebookVQ

__all__ = ['ParallelMultiCodebookVQ']
