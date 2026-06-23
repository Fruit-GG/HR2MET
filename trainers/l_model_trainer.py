"""
LModelTrainer: L_model 训练器
=============================
Phase 1 (HeartCycle): activity=0, CO/SV/HR + ΔE=0
Phase 2 (Treadmill):  activity=MET, HR/MET + ΔE=0
共用 BaseTrainer.fit()
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from dataclasses import dataclass

from trainers.base_trainer import BaseTrainer, TrainerConfig


@dataclass
class LModelTrainerConfig(TrainerConfig):
    lambda_co: float = 1.0
    lambda_sv: float = 1.0
    lambda_hr: float = 1.0
    lambda_de: float = 0.5
    lambda_reg: float = 0.01
    ode_dt: float = 0.1
    norm_stats: dict = None


class LModelTrainer(BaseTrainer):

    def __init__(self, model: nn.Module, config: LModelTrainerConfig = None):
        super().__init__(model, config or LModelTrainerConfig())
        self.cfg: LModelTrainerConfig = self.cfg
        self._phase = 1
        self._tm_norm = {}

    def configure_optimizers(self):
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=self.cfg.lr_factor,
            patience=self.cfg.lr_patience, min_lr=1e-6)

    def compute_loss(self, batch) -> tuple:
        return self._loss_heartcycle(batch) if self._phase == 1 else self._loss_treadmill(batch)

    # ── Phase 1 ──
    def fit_heartcycle(self, train_dl, val_dl=None):
        self._phase = 1
        print("=" * 60)
        print("  Phase 1: HeartCycle 静息标定")
        print(f"  Params: {sum(p.numel() for p in self.model.parameters())}")
        print("=" * 60)
        self.fit(train_dl, val_dl)
        print("\n个体化参数:")
        with torch.no_grad():
            demo = next(iter(train_dl))["demographics"][:1].to(self.device)
            for k, v in self.model.encoder(demo).items():
                print(f"  {k}: {v.squeeze().tolist()}")

    def _loss_heartcycle(self, batch):
        hr_n, co_n, sv_n = batch["hr"], batch["co"], batch["sv"]
        t_stamps = batch["t_stamps"]
        mask = batch.get("mask", torch.ones_like(hr_n))
        demos = batch["demographics"]

        B, T_obs = hr_n.shape
        t_end = max(t_stamps.max().item(), 1.0)

        activity = torch.zeros(B, 1, device=hr_n.device)
        result = self.model.forward(activity, demos, t_span=(0.0, t_end),
                                    dt=self.cfg.ode_dt, return_states=True)
        t_grid = torch.arange(0.0, t_end, self.cfg.ode_dt, device=hr_n.device)
        hr_p = _interp(t_grid, result["HR"], t_stamps)
        co_p = _interp(t_grid, result["CO"], t_stamps)
        sv_p = _interp(t_grid, result["SV"], t_stamps)
        de_p = _interp(t_grid, result["DeltaE"], t_stamps)

        ns = self.cfg.norm_stats or {}
        def _norm(v, k): return (v - ns.get(f"{k}_mean",0)) / max(ns.get(f"{k}_std",1), 1e-8)
        def _denorm(v, k): return v * max(ns.get(f"{k}_std",1), 1e-8) + ns.get(f"{k}_mean",0)
        def _mse(p, o): return ((p-o)**2 * mask).sum() / mask.sum().clamp(min=1)

        loss_co = _mse(_norm(co_p,"co"), co_n)
        loss_sv = _mse(_norm(sv_p,"sv"), sv_n)
        loss_hr = _mse(_norm(hr_p,"hr"), hr_n)
        loss_de = _mse(de_p, torch.zeros_like(de_p))
        reg = sum((p**2).sum() for p in self.model.parameters()) * 0.5

        loss = (self.cfg.lambda_co*loss_co + self.cfg.lambda_sv*loss_sv +
                self.cfg.lambda_hr*loss_hr + self.cfg.lambda_de*loss_de +
                self.cfg.lambda_reg*reg)
        return loss, {"co_rmse": _mse(co_p, _denorm(co_n,"co")).sqrt().item(),
                       "sv_rmse": _mse(sv_p, _denorm(sv_n,"sv")).sqrt().item(),
                       "hr_rmse": _mse(hr_p, _denorm(hr_n,"hr")).sqrt().item()}

    # ── Phase 2 ──
    def fit_treadmill(self, train_dl, val_dl=None, lr_scale=0.1):
        self._phase = 2
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.cfg.learning_rate * lr_scale,
            weight_decay=self.cfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=self.cfg.lr_factor,
            patience=self.cfg.lr_patience, min_lr=1e-6)
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.patience_counter = 0
        Path(self.cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        print("=" * 60)
        print("  Phase 2: Treadmill 活动标定")
        print(f"  lr = {self.cfg.learning_rate*lr_scale:.1e} (×{lr_scale})")
        print("=" * 60)
        self.fit(train_dl, val_dl)

    def _loss_treadmill(self, batch):
        hr_n = batch["heart_rate"]
        met_n = batch["activity"]
        demos = batch["static"]
        t_stamps = batch["time"]

        tm = self._tm_norm
        hr_obs = hr_n * tm.get("hr_std", 1.0) + tm.get("hr_mean", 0.0)
        met_obs = met_n * tm.get("met_std", 1.0) + tm.get("met_mean", 0.0)

        # time 是归一化的 (0~1), 1Hz 数据实际秒数 = chunk_size
        t_end = float(hr_obs.shape[1])
        t_obs = t_stamps * t_end  # 归一化时间 → 秒
        result = self.model.forward(met_obs, demos, t_span=(0.0, t_end),
                                    dt=self.cfg.ode_dt, return_states=True)
        t_grid = torch.arange(0.0, t_end, self.cfg.ode_dt, device=hr_n.device)
        hr_p = _interp(t_grid, result["HR"], t_obs)
        met_p = _interp(t_grid, result["MET"], t_obs)
        de_p = _interp(t_grid, result["DeltaE"], t_obs)

        def _mse(p, o): return ((p-o)**2).mean()
        loss_hr = _mse(hr_p, hr_obs)
        loss_met = _mse(met_p, met_obs)
        loss_de = _mse(de_p, torch.zeros_like(de_p))
        reg = sum((p**2).sum() for p in self.model.parameters()) * 0.5

        loss = (self.cfg.lambda_hr*loss_hr + self.cfg.lambda_co*loss_met +
                self.cfg.lambda_de*loss_de + self.cfg.lambda_reg*reg)
        return loss, {"hr_rmse": loss_hr.sqrt().item(),
                       "met_rmse": loss_met.sqrt().item()}

    # ── 逆推工具 ──
    def inverse_treadmill(self, hr_obs, demographics, t_span,
                          n_steps=200, lr=0.01, ode_dt=None):
        if ode_dt is None: ode_dt = self.cfg.ode_dt
        self.model.train()
        if hr_obs.dim() == 1: hr_obs = hr_obs.unsqueeze(0)
        if demographics.dim() == 1: demographics = demographics.unsqueeze(0)
        T_obs = hr_obs.shape[1]; device = hr_obs.device
        t_grid = torch.arange(t_span[0], t_span[1], ode_dt, device=device)
        bl = self.model.encoder(demographics)
        init_act = max(0.0, (hr_obs.mean().item() - bl["HR_0"].item()) / 10.0)
        activity = torch.full((1, len(t_grid)), init_act, device=device, requires_grad=True)
        opt = torch.optim.Adam([activity], lr=lr)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=n_steps//2, gamma=0.3)
        for step in range(n_steps):
            opt.zero_grad()
            r = self.model.forward(activity, demographics, t_span=t_span, dt=ode_dt, return_states=False)
            t_obs_grid = torch.linspace(t_span[0], t_span[1], T_obs, device=device)
            loss = nn.functional.mse_loss(_interp(t_grid, r["HR"], t_obs_grid.unsqueeze(0)), hr_obs)
            if len(t_grid) > 1: loss = loss + 0.001*((activity[:,1:]-activity[:,:-1])**2).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_([activity], 10.0); opt.step(); sched.step()
            if step % 50 == 0:
                print(f"  inverse {step:>4d}: loss={loss.item():.1f}  act={activity.mean().item():.1f}")
        with torch.no_grad():
            r = self.model.forward(activity.detach(), demographics, t_span=t_span, dt=ode_dt, return_states=True)
        return {"activity": activity.detach().squeeze(0), "hr_pred": r["HR"].squeeze(0),
                "N_s": r["N_s"].squeeze(0), "N_p": r["N_p"].squeeze(0),
                "MET": r["MET"].squeeze(0), "DeltaE": r["DeltaE"].squeeze(0)}

    def check_steady_state(self, demographics=None, duration=120.0):
        self.model.eval()
        with torch.no_grad():
            d = demographics if demographics is not None else torch.zeros(1,3,device=self.device)
            r = self.model.forward(torch.zeros(1,1,device=self.device), d,
                                   t_span=(0,duration), dt=self.cfg.ode_dt, return_states=True)
            print(f"Steady-state: HR {r['HR'][0,0]:.1f}→{r['HR'][0,-1]:.1f} bpm, "
                  f"ΔE {r['DeltaE'][0,0]:.3f}→{r['DeltaE'][0,-1]:.3f}")
        return r


def _interp(t_src, y_src, t_tgt):
    B, T_src = y_src.shape; T_tgt = t_tgt.shape[1]; device = y_src.device
    y_out = torch.zeros(B, T_tgt, device=device)
    for b in range(B):
        idx_r = torch.searchsorted(t_src, t_tgt[b]).clamp(1, T_src-1); idx_l = idx_r-1
        denom = (t_src[idx_r]-t_src[idx_l]).clamp(min=1e-10)
        w_r = (t_tgt[b]-t_src[idx_l])/denom
        y_out[b] = (1-w_r)*y_src[b,idx_l] + w_r*y_src[b,idx_r]
    return y_out
