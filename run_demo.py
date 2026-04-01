"""
运行完整流程的演示脚本

Usage:
    python run_demo.py [--gpu 0]
"""
import os
import sys
import argparse
import subprocess


def run_command(cmd, desc):
    """运行命令"""
    print("\n" + "="*60)
    print(f"Step: {desc}")
    print(f"Command: {cmd}")
    print("="*60 + "\n")
    
    result = subprocess.run(cmd, shell=True, cwd=os.path.dirname(os.path.abspath(__file__)))
    
    if result.returncode != 0:
        print(f"\nError: {desc} failed with return code {result.returncode}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID')
    parser.add_argument('--skip-preprocess', action='store_true', help='Skip preprocessing')
    parser.add_argument('--skip-embeddings', action='store_true', help='Skip embedding building')
    parser.add_argument('--skip-vq', action='store_true', help='Skip VQ training')
    parser.add_argument('--skip-train', action='store_true', help='Skip model training')
    parser.add_argument('--skip-eval', action='store_true', help='Skip evaluation')
    args = parser.parse_args()
    
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    
    print("="*60)
    print("Semantic SASRec Demo Pipeline")
    print("="*60)
    
    # 1. 运行测试
    print("\n>>> Running unit tests...")
    if not run_command("python -m tests.test_models", "Unit Tests"):
        print("Unit tests failed, but continuing...")
    
    # 2. 数据预处理
    if not args.skip_preprocess:
        if not run_command(
            "python -m src.preprocess --config configs/beauty.yaml --demo",
            "Data Preprocessing (Demo Mode)"
        ):
            return
    
    # 3. 构建文本嵌入
    if not args.skip_embeddings:
        if not run_command(
            "python -m src.build_embeddings --config configs/beauty.yaml",
            "Build Text Embeddings (Stage 0)"
        ):
            return
    
    # 4. 训练VQ
    if not args.skip_vq:
        if not run_command(
            "python -m src.train_vq --config configs/vq.yaml",
            "Train VQ Model (Stage 1)"
        ):
            return
    
    # 5. 训练推荐模型
    if not args.skip_train:
        if not run_command(
            "python -m src.train_rec --config configs/beauty.yaml --epochs 5",
            "Train Recommendation Model (Stage 2)"
        ):
            return
    
    # 6. 评测
    if not args.skip_eval:
        if not run_command(
            "python -m src.evaluate --config configs/beauty.yaml --split test --mode sampled",
            "Evaluate Model (Sampled)"
        ):
            return
    
    print("\n" + "="*60)
    print("Demo pipeline completed successfully!")
    print("="*60)


if __name__ == '__main__':
    main()
