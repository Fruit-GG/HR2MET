"""
可视化工具: L_model 训练和评估
==============================
共享绘图函数，用于 trainer 和 evaluation 脚本。

用法:
  from visualize.plot_l_model import plot_training_curves, plot_ns_np_comparison
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


def plot_training_curves(train_losses, val_losses, save_path=None):
    """绘制训练/验证 loss 曲线。"""
    fig, ax = plt.subplots(figsize=(10, 5))
    epochs = np.arange(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, "b-", label="Train", alpha=0.8)
    if val_losses:
        ax.plot(epochs, val_losses, "r-", label="Val", alpha=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Curves")
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_l_model_forward(result, save_path=None, title=""):
    """
    绘制 L_model 前向模拟结果。
    
    Parameters
    ----------
    result : dict
        L_model.forward() 的输出 (return_states=True)
    save_path : str or None
    title : str
    """
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    
    t = np.arange(len(result["HR"][0])) * 0.1  # 假设 dt=0.1
    
    # Panel 1: HR
    def _n(x):
        return x.detach().cpu().numpy() if hasattr(x, 'detach') else x
    
    axes[0, 0].plot(t, _n(result["HR"][0]), "r-", linewidth=1)
    axes[0, 0].set_ylabel("HR (bpm)")
    axes[0, 0].set_title("Heart Rate")
    axes[0, 0].grid(True, alpha=0.2)
    
    # Panel 2: CO + SV
    ax2 = axes[0, 1]
    ax2.plot(t, _n(result["CO"][0]), "b-", linewidth=1, label="CO (L/min)")
    ax2.set_ylabel("CO (L/min)", color="b")
    ax2b = ax2.twinx()
    ax2b.plot(t, _n(result["SV"][0]), "g-", linewidth=1, label="SV (mL)")
    ax2b.set_ylabel("SV (mL)", color="g")
    ax2.set_title("Cardiac Output + Stroke Volume")
    ax2.grid(True, alpha=0.2)
    
    # Panel 3: Ns + Np
    axes[1, 0].plot(t, _n(result["N_s"][0]), "r-", linewidth=1, label="Ns (symp)")
    axes[1, 0].plot(t, _n(result["N_p"][0]), "b-", linewidth=1, label="Np (parasymp)")
    axes[1, 0].set_ylabel("Neural Activity")
    axes[1, 0].set_title("Autonomic Neural Activity")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.2)
    
    # Panel 4: E, D, ΔE
    axes[1, 1].plot(t, _n(result["E"][0]), "g-", linewidth=1, label="E (supply)")
    axes[1, 1].plot(t, _n(result["D"][0]), "r--", linewidth=1, label="D (demand)")
    axes[1, 1].plot(t, _n(result["DeltaE"][0]), "k:", linewidth=1, label="ΔE")
    axes[1, 1].set_ylabel("Energy")
    axes[1, 1].set_title("Energy Metabolism")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.2)
    
    # Panel 5: R_f
    axes[2, 0].plot(t, _n(result["R_f"][0]), "purple", linewidth=1)
    axes[2, 0].set_ylabel("R_f")
    axes[2, 0].set_xlabel("Time (s)")
    axes[2, 0].set_title("Cardiac Reserve")
    axes[2, 0].grid(True, alpha=0.2)
    
    # Panel 6: MET
    axes[2, 1].plot(t, _n(result["MET"][0]), "orange", linewidth=1)
    axes[2, 1].set_ylabel("MET")
    axes[2, 1].set_xlabel("Time (s)")
    axes[2, 1].set_title("Metabolic Equivalent")
    axes[2, 1].grid(True, alpha=0.2)
    
    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_ns_np_vs_hrv(t, ns, np_, hrv_sdnn=None, hrv_rmssd=None,
                      hrv_lfhf=None, hr=None, t_hrv=None, phases=None,
                      save_path=None):
    """
    核心对比图: Ns/Np vs HRV @ 运动恢复期。
    
    Parameters
    ----------
    t : ndarray
    ns, np_ : ndarray
    hrv_sdnn, hrv_rmssd, hrv_lfhf : ndarray or None
    hr : ndarray or None
    phases : dict or None
        {"warm_up": (t0,t1), "ramp_up": (t1,t2), "drop_off": (t2,t3)}
    """
    n_panels = 2 + sum(1 for x in [hrv_sdnn, hrv_rmssd, hrv_lfhf, hr] if x is not None)
    fig, axes = plt.subplots(n_panels, 1, figsize=(14, 2.5 * n_panels), sharex=True)
    if n_panels == 1:
        axes = [axes]
    
    idx = 0
    
    # Panel 1: Ns + Np
    ax = axes[idx]; idx += 1
    ax.plot(t, ns, "r-", linewidth=1.5, label="N_s (Sympathetic)")
    ax.plot(t, np_, "b-", linewidth=1.5, label="N_p (Parasympathetic)")
    ax.set_ylabel("Neural Activity")
    ax.set_title("L_model Inferred Autonomic Activity")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.2)
    
    # Panel 2: HR
    if hr is not None:
        ax = axes[idx]; idx += 1
        ax.plot(t, hr, "k-", linewidth=1)
        ax.set_ylabel("HR (bpm)")
        ax.set_title("Observed Heart Rate")
        ax.grid(True, alpha=0.2)
    
    # Panel 3: HRV metrics
    th = t_hrv if t_hrv is not None else t
    if hrv_sdnn is not None:
        ax = axes[idx]; idx += 1
        ax.plot(th, hrv_sdnn, "g-", linewidth=1)
        ax.set_ylabel("SDNN (ms)"); ax.set_title("HRV: SDNN"); ax.grid(True, alpha=0.2)
    if hrv_rmssd is not None:
        ax = axes[idx]; idx += 1
        ax.plot(th, hrv_rmssd, "purple", linewidth=1)
        ax.set_ylabel("RMSSD (ms)"); ax.set_title("HRV: RMSSD"); ax.grid(True, alpha=0.2)
    if hrv_lfhf is not None:
        ax = axes[idx]; idx += 1
        ax.plot(th, hrv_lfhf, "orange", linewidth=1)
        ax.set_ylabel("LF/HF"); ax.set_title("HRV: LF/HF Ratio"); ax.grid(True, alpha=0.2)
    
    # Phase shading
    if phases is not None:
        for ax in axes:
            colors = {"warm_up": "lightblue", "ramp_up": "lightcoral",
                      "drop_off": "lightgreen"}
            for phase_name, (t0, t1) in phases.items():
                ax.axvspan(t0, t1, alpha=0.15, color=colors.get(phase_name, "gray"),
                          label=phase_name if ax == axes[0] else "")
        if len(axes) > 0:
            axes[0].legend(fontsize=7, loc="upper left")
    
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_l_model_vs_truth(t_obs, hr_pred, co_pred, sv_pred,
                           hr_true, co_true, sv_true,
                           save_path=None, title=""):
    """
    L_model 预测 vs 真实标签对比图 (HR / CO / SV 三面板)。

    Parameters
    ----------
    t_obs : ndarray (T,)  观测时间点 (秒)
    hr_pred, co_pred, sv_pred : ndarray (T,)  ODE 预测值 (物理单位)
    hr_true, co_true, sv_true : ndarray (T,)  真实标签 (物理单位)
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    for ax, pred, true, ylabel, name in [
        (axes[0], hr_pred, hr_true, "HR (bpm)", "Heart Rate"),
        (axes[1], co_pred, co_true, "CO (L/min)", "Cardiac Output"),
        (axes[2], sv_pred, sv_true, "SV (mL)", "Stroke Volume"),
    ]:
        ax.plot(t_obs, true, "k-", linewidth=1, alpha=0.7, label="True")
        ax.plot(t_obs, pred, "r-", linewidth=1, alpha=0.8, label="Pred")
        ax.set_ylabel(ylabel)
        ax.set_title(name)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)
        rmse = np.sqrt(np.mean((pred - true) ** 2))
        ax.text(0.98, 0.92, f"RMSE={rmse:.2f}", transform=ax.transAxes,
                fontsize=9, ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    axes[-1].set_xlabel("Time (s)")
    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_phase1_sample(batch, model, norm_stats, device, ode_dt,
                       title="", save_path=None):
    """
    Phase 1 样本对比: 取 batch 第一条, ODE 前向 (activity=0), 绘制 HR/CO/SV pred vs true。

    Parameters
    ----------
    batch : dict  HeartCycle batch, 含 hr, co, sv, demographics, t_stamps, mask
    model : LModel
    norm_stats : dict  {hr_mean, hr_std, co_mean, co_std, sv_mean, sv_std}
    device, ode_dt
    title, save_path
    """
    import torch

    model.eval()
    with torch.no_grad():
        hr_n  = batch["hr"][:1].to(device)
        co_n  = batch["co"][:1].to(device)
        sv_n  = batch["sv"][:1].to(device)
        demos = batch["demographics"][:1].to(device)
        t_obs = batch["t_stamps"][:1].to(device)
        mask  = batch.get("mask", torch.ones_like(hr_n))[:1].to(device)

        # 截取有效长度 (去掉 padding)
        valid_len = int(mask[0].sum().item())
        t_obs = t_obs[0, :valid_len]
        hr_n  = hr_n[0, :valid_len]
        co_n  = co_n[0, :valid_len]
        sv_n  = sv_n[0, :valid_len]

        t_end = t_obs[-1].item()
        activity = torch.zeros(1, 1, device=device)
        result = model.forward(activity, demos, t_span=(0.0, t_end + 1.0),
                               dt=ode_dt, return_states=True)

        t_grid = torch.arange(0.0, t_end + 1.0, ode_dt, device=device)

        def _interp_1d(y_src):
            T = len(t_grid)
            idx_r = torch.searchsorted(t_grid, t_obs).clamp(1, T - 1)
            idx_l = idx_r - 1
            denom = (t_grid[idx_r] - t_grid[idx_l]).clamp(min=1e-10)
            w_r = (t_obs - t_grid[idx_l]) / denom
            return (1 - w_r) * y_src[idx_l] + w_r * y_src[idx_r]

        hr_pred = _interp_1d(result["HR"][0])
        co_pred = _interp_1d(result["CO"][0])
        sv_pred = _interp_1d(result["SV"][0])

        ns = norm_stats or {}

        def _de(v, k):
            return v * max(ns.get(f"{k}_std", 1.0), 1e-8) + ns.get(f"{k}_mean", 0.0)

        hr_true = _de(hr_n.cpu(), "hr").numpy()
        co_true = _de(co_n.cpu(), "co").numpy()
        sv_true = _de(sv_n.cpu(), "sv").numpy()

        plot_l_model_vs_truth(
            t_obs.cpu().numpy(),
            hr_pred.detach().cpu().numpy(),
            co_pred.detach().cpu().numpy(),
            sv_pred.detach().cpu().numpy(),
            hr_true, co_true, sv_true,
            save_path=save_path, title=title)
