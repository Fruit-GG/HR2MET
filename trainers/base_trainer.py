"""
BaseTrainer: 共享训练基础设施
==============================
提供:
  - train/val loop
  - checkpoint save/load
  - early stopping
  - learning rate scheduling
  - 日志记录

用法:
  class MyTrainer(BaseTrainer):
      def compute_loss(self, batch):
          ...
          return loss, metrics_dict
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, List
import time


@dataclass
class TrainerConfig:
    # 训练
    n_epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    gradient_clip: float = 5.0
    
    # 调度
    lr_patience: int = 10
    lr_factor: float = 0.5
    
    # 早停
    early_stop_patience: int = 20
    early_stop_min_delta: float = 0.0
    
    # 保存
    checkpoint_dir: str = "checkpoints"
    save_best_only: bool = True
    log_interval: int = 10  # 每 N 个 batch 打印一次
    
    # 设备
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class BaseTrainer:
    """共享训练基类。子类重写 compute_loss() 和 configure_optimizers()。"""
    
    def __init__(self, model: nn.Module, config: TrainerConfig = None):
        self.model = model
        self.cfg = config or TrainerConfig()
        self.device = torch.device(self.cfg.device)
        self.model.to(self.device)
        
        self.optimizer = None
        self.scheduler = None
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.patience_counter = 0
        
        # 日志
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.metrics_history: List[Dict] = []
        
        self.checkpoint_dir = Path(self.cfg.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def configure_optimizers(self):
        """子类可重写。默认 Adam + ReduceLROnPlateau。"""
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=self.cfg.lr_factor,
            patience=self.cfg.lr_patience, min_lr=1e-6)
    
    def compute_loss(self, batch) -> tuple:
        """
        子类必须重写。
        
        Returns
        -------
        loss : Tensor (scalar)
        metrics : dict[str, float]
        """
        raise NotImplementedError
    
    def train_epoch(self, dataloader) -> Dict[str, float]:
        """训练一个 epoch。"""
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        all_metrics = {}
        
        t0 = time.time()
        for batch_idx, batch in enumerate(dataloader):
            # 将 batch 移到 device
            batch = self._to_device(batch)
            
            self.optimizer.zero_grad()
            loss, metrics = self.compute_loss(batch)
            loss.backward()
            
            if self.cfg.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.gradient_clip)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
            for k, v in metrics.items():
                all_metrics[k] = all_metrics.get(k, 0.0) + v
            
            if batch_idx % self.cfg.log_interval == 0:
                print(f"  batch {batch_idx:>4d}: loss={loss.item():.4f}  "
                      + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        
        avg_loss = total_loss / max(n_batches, 1)
        avg_metrics = {k: v / max(n_batches, 1) for k, v in all_metrics.items()}
        elapsed = time.time() - t0
        print(f"  train: loss={avg_loss:.4f}  "
              + "  ".join(f"{k}={v:.4f}" for k, v in avg_metrics.items())
              + f"  ({elapsed:.0f}s)")
        return {"loss": avg_loss, **avg_metrics}
    
    @torch.no_grad()
    def validate(self, dataloader) -> Dict[str, float]:
        """验证。"""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        all_metrics = {}
        
        for batch in dataloader:
            batch = self._to_device(batch)
            loss, metrics = self.compute_loss(batch)
            total_loss += loss.item()
            n_batches += 1
            for k, v in metrics.items():
                all_metrics[k] = all_metrics.get(k, 0.0) + v
        
        avg_loss = total_loss / max(n_batches, 1)
        avg_metrics = {k: v / max(n_batches, 1) for k, v in all_metrics.items()}
        print(f"  val:   loss={avg_loss:.4f}  "
              + "  ".join(f"{k}={v:.4f}" for k, v in avg_metrics.items()))
        return {"loss": avg_loss, **avg_metrics}
    
    def fit(self, train_dl, val_dl=None):
        """主训练循环。"""
        if self.optimizer is None:
            self.configure_optimizers()
        
        for epoch in range(self.cfg.n_epochs):
            self.current_epoch = epoch
            print(f"\nEpoch {epoch+1}/{self.cfg.n_epochs}")
            print("-" * 40)
            
            train_metrics = self.train_epoch(train_dl)
            self.train_losses.append(train_metrics["loss"])
            
            val_metrics = {}
            if val_dl is not None:
                val_metrics = self.validate(val_dl)
                val_loss = val_metrics["loss"]
                self.val_losses.append(val_loss)
            else:
                val_loss = train_metrics["loss"]
                self.val_losses.append(val_loss)
            
            # LR 调度
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # 早停检查
            improved = (self.best_val_loss - val_loss) > self.cfg.early_stop_min_delta
            if improved:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.patience_counter = 0
                self.save_checkpoint("best.pt")
            else:
                self.patience_counter += 1
            
            # 定期保存
            if not self.cfg.save_best_only and epoch % 10 == 0:
                self.save_checkpoint(f"epoch_{epoch}.pt")
            
            if self.patience_counter >= self.cfg.early_stop_patience:
                print(f"\n早停: {self.cfg.early_stop_patience} epochs 无改善")
                break
        
        # 加载最佳模型
        best_path = self.checkpoint_dir / "best.pt"
        if best_path.exists():
            self.load_checkpoint(str(best_path))
            print(f"\n加载最佳模型: epoch {self.best_epoch+1}, loss={self.best_val_loss:.4f}")
    
    def save_checkpoint(self, filename: str):
        """保存 checkpoint。"""
        path = self.checkpoint_dir / filename
        torch.save({
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer else None,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }, str(path))
        print(f"  → checkpoint: {path}")
    
    def load_checkpoint(self, path: str):
        """加载 checkpoint。"""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if self.optimizer and "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.current_epoch = ckpt.get("epoch", 0)
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        self.best_epoch = ckpt.get("best_epoch", 0)
        self.train_losses = ckpt.get("train_losses", [])
        self.val_losses = ckpt.get("val_losses", [])
    
    def _to_device(self, batch):
        """递归将 batch 移到 device。"""
        if isinstance(batch, torch.Tensor):
            return batch.to(self.device)
        elif isinstance(batch, dict):
            return {k: self._to_device(v) for k, v in batch.items()}
        elif isinstance(batch, (list, tuple)):
            return type(batch)(self._to_device(v) for v in batch)
        return batch
