"""
train_phase1.py — Phase 1: HeartCycle 静息标定
================================================
用 HeartCycle 逐拍 HR/CO/SV 数据 + ΔE 软约束，全参数训练 L_model 静息工作点。

用法:
  python train_phase1.py                     # 默认配置
  python train_phase1.py --epochs 100 --lr 1e-3
"""

import os, sys, argparse
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.l_model import LModel, LModelConfig
from trainers.l_model_trainer import LModelTrainer, LModelTrainerConfig
from data.build_heartcycle import make_heartcycle_dataloaders
from visualize.plot_l_model import plot_l_model_forward, plot_phase1_sample


def main():
    parser = argparse.ArgumentParser(description="L_model Phase 1: HeartCycle 静息标定")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--ode_dt", type=float, default=0.1)
    parser.add_argument("--lambda_de", type=float, default=0.5, help="ΔE 软约束权重")
    parser.add_argument("--lambda_reg", type=float, default=0.01, help="L2 正则系数")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/l_model_phase1")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")

    # ── 数据 ──
    print("\n" + "=" * 60)
    print("  Phase 1: 加载 HeartCycle 数据")
    print("=" * 60)
    train_dl, val_dl, subject_id_to_idx, n_subjects, norm_stats = make_heartcycle_dataloaders(
        batch_size=args.batch_size, train_ratio=0.8)

    # ── 模型 ──
    print("\n" + "=" * 60)
    print("  构建 L_model")
    print("=" * 60)
    model = LModel(LModelConfig(dt=args.ode_dt))
    print(f"  Total params: {sum(p.numel() for p in model.parameters())}")

    # ── Trainer ──
    config = LModelTrainerConfig(
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        ode_dt=args.ode_dt,
        lambda_co=1.0,
        lambda_sv=1.0,
        lambda_hr=1.0,
        lambda_de=args.lambda_de,
        lambda_reg=args.lambda_reg,
        early_stop_patience=30,
        lr_patience=15,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        norm_stats=norm_stats,
    )
    trainer = LModelTrainer(model, config)

    # ── 训练 ──
    trainer.fit_heartcycle(train_dl, val_dl)

    # ── 稳态验证 ──
    print("\n" + "=" * 60)
    print("  验证标定后稳态")
    print("=" * 60)
    demo = torch.zeros(1, 3, device=device)
    for _ in range(3):
        trainer.check_steady_state(demographics=demo, duration=30.0)

    # ── 可视化 ──
    print("\n生成 Phase 1 可视化...")
    os.makedirs("figures", exist_ok=True)

    # 稳态图
    activity = torch.zeros(1, 1, device=device)
    result = model.forward(activity, demo, t_span=(0, 60), dt=args.ode_dt, return_states=True)
    plot_l_model_forward(result, save_path="figures/l_model_phase1_resting.png",
                         title="L_model Resting Steady-State (Phase 1)")

    # 训练集样本对比
    train_batch = next(iter(train_dl))
    plot_phase1_sample(train_batch, model, norm_stats, device, args.ode_dt,
                       title="Phase 1: Train Sample — Pred vs True",
                       save_path="figures/l_model_phase1_train_sample.png")

    # 验证集样本对比
    val_batch = next(iter(val_dl))
    plot_phase1_sample(val_batch, model, norm_stats, device, args.ode_dt,
                       title="Phase 1: Val Sample — Pred vs True",
                       save_path="figures/l_model_phase1_val_sample.png")

    print("\n" + "=" * 60)
    print("  Phase 1 完成!")
    print(f"  Checkpoint: {args.checkpoint_dir}/best.pt")
    print(f"  个体化参数: {n_subjects} 人")
    print("=" * 60)


if __name__ == "__main__":
    main()
