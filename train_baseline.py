"""
训练仅ID分支的SASRec基线模型（消融实验）
"""
import os

print("="*70)
print("训练SASRec ID-only基线模型")
print("="*70)

# 训练命令
cmd = "python -m src.train_rec --config configs/sasrec_only.yaml"

print(f"\n执行命令: {cmd}\n")
print("此模型仅使用item ID embedding，不使用任何文本/语义信息")
print("用于对比完整模型的效果\n")

os.system(cmd)
