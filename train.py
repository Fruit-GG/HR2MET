"""
Step 3.3: HR2MET v1 训练脚本
=============================
加载 dataloader.py 处理好的 dataset.pt，训练 Encoder-Decoder 模型。

用法:
  /home/ljp/miniconda3/envs/apple-model/bin/python train.py
"""

import os, sys, json, pickle, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

# ---- 路径 ----
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from dataloader import hr2met_collate_fn
from hr2met_model import HR2METModel, HR2METODEModel, HR2METModelConfig

MODEL_VERSION = "v2"  # "v1" 或 "v2", 切换版本只需改这里

OUT_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


def load_data():
    """加载预处理的 samples.pkl，构建 DataLoader。"""
    data = pickle.load(open(OUT_DIR / "samples.pkl", "rb"))
    
    class FastDataset(torch.utils.data.Dataset):
        def __init__(self, samples):
            self.samples = samples
        def __len__(self):
            return len(self.samples)
        def __getitem__(self, i):
            return self.samples[i]
    
    train_ds = FastDataset(data["train_samples"])
    val_ds   = FastDataset(data["val_samples"])
    test_ds  = FastDataset(data["test_samples"])
    
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True,
                               drop_last=True, collate_fn=hr2met_collate_fn)
    val_loader   = DataLoader(val_ds, batch_size=128, shuffle=False,
                               collate_fn=hr2met_collate_fn)
    test_loader  = DataLoader(test_ds, batch_size=128, shuffle=False,
                               collate_fn=hr2met_collate_fn)
    
    ns = json.load(open(OUT_DIR / "norm_stats.json"))
    ds_cfg = json.load(open(OUT_DIR / "dataset_config.json"))
    # 转为简单对象以兼容 dataclass
    from types import SimpleNamespace
    ds_cfg = SimpleNamespace(**ds_cfg)
    return train_loader, val_loader, test_loader, ns, ds_cfg


def compute_metrics(pred, true, ns):
    """计算 MSE (标准化空间) 和 RMSE (原始 MET 空间)。"""
    # pred, true: (B, 30) 标准化后的值
    met_std = ns["met_std"]
    met_mean = ns["met_mean"]
    pred_raw = pred * met_std + met_mean
    true_raw = true * met_std + met_mean
    mse = nn.functional.mse_loss(pred, true).item()
    rmse = torch.sqrt(((pred_raw - true_raw) ** 2).mean()).item()
    return mse, rmse


def train_epoch(model, loader, optimizer, ns, device):
    model.train()
    total_loss, total_mse, total_rmse = 0.0, 0.0, 0.0
    n_batches = 0
    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        optimizer.zero_grad()
        pred = model(batch)
        loss = nn.functional.mse_loss(pred, batch["activity"])
        loss = loss + model.config.embedding_l2 * model.embedding_l2_loss() / batch["activity"].shape[0]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        
        mse, rmse = compute_metrics(pred.detach(), batch["activity"], ns)
        total_loss += loss.item()
        total_mse += mse
        total_rmse += rmse
        n_batches += 1
    return total_loss / n_batches, total_mse / n_batches, total_rmse / n_batches


@torch.no_grad()
def eval_epoch(model, loader, ns, device):
    model.eval()
    total_loss, total_mse, total_rmse = 0.0, 0.0, 0.0
    n_batches = 0
    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        pred = model(batch)
        loss = nn.functional.mse_loss(pred, batch["activity"])
        mse, rmse = compute_metrics(pred, batch["activity"], ns)
        total_loss += loss.item()
        total_mse += mse
        total_rmse += rmse
        n_batches += 1
    return total_loss / n_batches, total_mse / n_batches, total_rmse / n_batches


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    print("\n加载数据...")
    train_loader, val_loader, test_loader, ns, ds_cfg = load_data()
    
    print("\n构建模型...")
    model_config = HR2METModelConfig(
        chunk_size=ds_cfg.chunk_size,
        context_size=ds_cfg.context_size)
    if MODEL_VERSION == "v1":
        model = HR2METModel(model_config).to(device)
    else:
        model = HR2METODEModel(model_config).to(device)
    print(f"  版本: {MODEL_VERSION}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {n_params:,}")
    
    optimizer = Adam(model.parameters(), lr=model_config.learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.7,
                                   patience=5)
    
    def to_device(batch):
        return {k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()}
    
    best_val_loss = float("inf")
    patience_counter = 0
    patience_limit = 15                # 连续 15 epoch 不降就停
    n_epochs = 50
    
    print("\n开始训练...")
    print(f"{'Epoch':>5s}  {'Train Loss':>12s}  {'Train RMSE':>12s}  "
          f"{'Val Loss':>12s}  {'Val RMSE':>12s}  {'Time':>8s}")
    print("-" * 65)
    
    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        train_loss, train_mse, train_rmse = train_epoch(
            model, train_loader, optimizer, ns, device)
        val_loss, val_mse, val_rmse = eval_epoch(
            model, val_loader, ns, device)
        elapsed = time.time() - t0
        
        scheduler.step(val_loss)
        
        print(f"{epoch:5d}  {train_loss:12.4f}  {train_rmse:12.4f}  "
              f"{val_loss:12.4f}  {val_rmse:12.4f}  {elapsed:7.1f}s")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), MODEL_DIR / f"hr2met_{MODEL_VERSION}_best.pt")
        else:
            patience_counter += 1
        
        if patience_counter >= patience_limit:
            print(f"\n  Early stopping at epoch {epoch} (val loss 不再下降)")
            break
    
    # 最终测试
    print("\n加载最佳模型，测试集评估...")
    model.load_state_dict(torch.load(MODEL_DIR / f"hr2met_{MODEL_VERSION}_best.pt"))
    test_loader_dev = test_loader
    test_loss, test_mse, test_rmse = eval_epoch(model, test_loader, ns, device)
    print(f"\n  Test Loss: {test_loss:.4f}  |  Test RMSE: {test_rmse:.2f} MET")
    
    # 保存
    torch.save({
        "model_state": model.state_dict(),
        "model_config": model_config,
        "norm_stats": ns,
    }, MODEL_DIR / "hr2met_v1_final.pt")
    print(f"\n  → 模型保存到 {MODEL_DIR}/")


if __name__ == "__main__":
    main()
