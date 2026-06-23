"""
train_phase2.py — Phase 2: Treadmill 活动标定
===============================================
加载 Phase 1 checkpoint，用 Treadmill HR + MET 双信号全参数微调 L_model。
直接复用 HR2METDataset 数据管道。

用法:
  python train_phase2.py                                    # 默认配置
  python train_phase2.py --epochs 30 --lr_scale 0.05
"""

import os, sys, argparse
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.l_model import LModel, LModelConfig
from trainers.l_model_trainer import LModelTrainer, LModelTrainerConfig
from data.build_treadmill import load_treadmill_dataset, make_treadmill_datasets


def main():
    parser = argparse.ArgumentParser(description="L_model Phase 2: Treadmill 活动标定")
    parser.add_argument("--phase1_ckpt", type=str, default="checkpoints/l_model_phase1/best.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr_scale", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--ode_dt", type=float, default=0.5)
    parser.add_argument("--lambda_de", type=float, default=0.2)
    parser.add_argument("--lambda_reg", type=float, default=0.01)
    parser.add_argument("--chunk_size", type=int, default=180, help="HR2METDataset chunk 长度 (s)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/l_model_phase2")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")

    # ── 加载 Phase 1 checkpoint ──
    print("\n" + "=" * 60)
    print("  Phase 2: 加载 Phase 1 checkpoint")
    print("=" * 60)
    if not os.path.exists(args.phase1_ckpt):
        print(f"❌ Phase 1 checkpoint 不存在: {args.phase1_ckpt}")
        print("   请先运行 train_phase1.py")
        return

    model = LModel(LModelConfig(dt=args.ode_dt)).to(device)
    config = LModelTrainerConfig(
        n_epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=3e-3, ode_dt=args.ode_dt,
        lambda_co=1.0, lambda_sv=1.0, lambda_hr=1.0,
        lambda_de=args.lambda_de, lambda_reg=args.lambda_reg,
        early_stop_patience=10, lr_patience=5,
        checkpoint_dir=args.checkpoint_dir, device=args.device,
    )
    trainer = LModelTrainer(model, config)
    trainer.load_checkpoint(args.phase1_ckpt)
    print(f"  已加载: {args.phase1_ckpt}")

    # ── Treadmill 数据 ──
    print("\n" + "=" * 60)
    print("  加载 Treadmill 数据")
    print("=" * 60)
    dataset = load_treadmill_dataset()
    (tm_train_dl, tm_val_dl, _), norm_stats, _, _ = make_treadmill_datasets(
        dataset, phases=("ramp_up", "drop_off"),
        batch_size=args.batch_size, train_ratio=0.8,
        chunk_size=args.chunk_size, stride=args.chunk_size)

    trainer._tm_norm = {"hr_mean": norm_stats["hr_mean"], "hr_std": norm_stats["hr_std"],
                         "met_mean": norm_stats["met_mean"], "met_std": norm_stats["met_std"]}
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # ── 训练 ──
    trainer.fit_treadmill(tm_train_dl, tm_val_dl, lr_scale=args.lr_scale)

    print("\nPhase 2 训练后稳态验证:")
    demo = torch.zeros(1, 3, device=device)
    for _ in range(3):
        trainer.check_steady_state(demographics=demo, duration=30.0)

    print("\n" + "=" * 60)
    print("  Phase 2 完成!")
    print(f"  Checkpoint: {args.checkpoint_dir}/best_phase2.pt")
    print("=" * 60)

if __name__ == "__main__":
    main()
