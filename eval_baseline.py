"""
快速评估ID-only基线
"""
import os
import sys

print("="*70)
print("评估SASRec ID-only基线")
print("="*70)

checkpoint_path = "outputs/sasrec_only/checkpoints/best_model.pt"

if not os.path.exists(checkpoint_path):
    print(f"\n错误：找不到checkpoint: {checkpoint_path}")
    print("请先训练模型: python train_baseline.py")
    sys.exit(1)

# 评估命令
cmd = f"python -m src.evaluate --config configs/sasrec_only.yaml --checkpoint {checkpoint_path}"

print(f"\n执行命令: {cmd}\n")
os.system(cmd)

print("\n" + "="*70)
print("提示：可以与完整模型对比效果")
print("完整模型配置: configs/beauty.yaml (variant=full)")
print("="*70)
