"""
V2 ODE 模型：整段 HR+MET 全轨迹预测可视化
===========================================
类似 step2 的 visualize_single_test，画出单个 ID_test 的完整三阶段
(warm_up + ramp_up + drop_off) 的 HR、真实 MET、V2 预测 MET。

用法:
  /home/ljp/miniconda3/envs/apple-model/bin/python visualize_predictions.py
"""

import pickle, sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from finished.data_exploration.data_loader import load_treadmill_dataset
from models.hr2met import HR2METODEModel, HR2METModelConfig

# ---- 路径 ----
PKL_PATH = BASE_DIR / "data_exploration" / "clean_data" / "treadmill_dataset.pkl"
MODEL_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PHASE_COLORS = {"warm_up": "#2ca02c", "ramp_up": "#1f77b4", "drop_off": "#d62728"}
PHASE_ORDER  = ["warm_up", "ramp_up", "drop_off"]


def load_model():
    ckpt = torch.load(MODEL_DIR / "hr2met_v1_final.pt", map_location=DEVICE,
                      weights_only=False)
    ns = ckpt["norm_stats"]
    cfg = ckpt["model_config"]
    model = HR2METODEModel(cfg).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ns, cfg


def get_test_workouts():
    """从 samples.pkl 获取测试集中的 workout_id 列表。"""
    data = pickle.load(open(BASE_DIR / "data" / "processed" / "samples.pkl", "rb"))
    test_wids = sorted(set(s["workout_id"] for s in data["test_samples"]))
    return test_wids


def build_full_trajectory(record):
    """
    将单个 treadmill record 的三个阶段拼接为连续轨迹。
    返回: hr, met, times, phases, subject_info
    """
    sid = record["subject_info"]
    hr_parts, met_parts, time_parts = [], [], []
    phases = []
    offset = 0

    for ph in PHASE_ORDER:
        p = record["measures"][ph]
        if len(p["timestamps"]) == 0:
            continue
        n = len(p["timestamps"])
        hr_parts.append(np.array(p["HR"], dtype=np.float32))
        met_parts.append(np.array(p["MET"], dtype=np.float32))
        time_parts.append(np.array(p["timestamps"], dtype=np.float32))
        phases.append((ph, offset, offset + n))
        offset += n

    hr = np.concatenate(hr_parts)
    met = np.concatenate(met_parts)
    times = np.concatenate(time_parts)
    return hr, met, times, phases, sid


@torch.no_grad()
def predict_trajectory(model, hr_raw, met_raw, ns, cfg, phases, stride=30):
    """
    只对 ramp_up 阶段做滑动窗口预测，其余阶段设为 NaN。
    返回: pred_met_raw (T,) 原始尺度 MET，非 ramp_up 为 NaN。
    """
    cs = cfg.chunk_size
    ctx = cfg.context_size
    T = len(hr_raw)

    # 找到 ramp_up 的起止索引
    ru_start = ru_end = None
    for ph, si, ei in phases:
        if ph == "ramp_up":
            ru_start, ru_end = si, ei
            break

    hr_n = (hr_raw - ns["hr_mean"]) / ns["hr_std"]
    met_n = (met_raw - ns["met_mean"]) / ns["met_std"]

    # 全部初始化为 NaN，只填充 ramp_up 段
    pred_raw_full = np.full(T, np.nan, dtype=np.float32)

    if ru_start is None or ru_end - ru_start < cs:
        return pred_raw_full

    pred_sum = np.zeros(T, dtype=np.float64)
    pred_cnt = np.zeros(T, dtype=np.float64)

    # 只在 ramp_up 范围内生成预测窗口
    positions = list(range(max(ctx, ru_start), ru_end - cs, stride))
    if not positions or positions[-1] + cs < ru_end:
        positions.append(max(ru_start, ru_end - cs))

    for t_start in positions:
        if t_start + cs > T:
            continue
        hr_ctx = hr_n[t_start - ctx:t_start].copy()
        met_ctx = met_n[t_start - ctx:t_start].copy()
        hr_target = hr_n[t_start:t_start + cs].copy()

        if len(hr_ctx) < ctx:
            hr_ctx = np.pad(hr_ctx, (ctx - len(hr_ctx), 0), mode="edge" if len(hr_ctx) > 0 else "constant")
        if len(met_ctx) < ctx:
            met_ctx = np.pad(met_ctx, (ctx - len(met_ctx), 0), mode="edge" if len(met_ctx) > 0 else "constant")
        if len(hr_target) < cs:
            hr_target = np.pad(hr_target, (0, cs - len(hr_target)), mode="edge" if len(hr_target) > 0 else "constant")

        static = np.zeros(3, dtype=np.float32)

        batch = {
            "hr_context": torch.as_tensor(hr_ctx).unsqueeze(0).to(DEVICE),
            "met_context": torch.as_tensor(met_ctx).unsqueeze(0).to(DEVICE),
            "heart_rate": torch.as_tensor(hr_target).unsqueeze(0).to(DEVICE),
            "static": torch.as_tensor(static).unsqueeze(0).to(DEVICE),
            "subject_idx": torch.tensor([-1], device=DEVICE),
            "scene": torch.tensor([2], device=DEVICE),
        }

        pred_n = model(batch).squeeze(0).cpu().numpy()
        pred_raw = pred_n * ns["met_std"] + ns["met_mean"]

        L = min(cs, T - t_start)
        pred_sum[t_start:t_start + L] += pred_raw[:L]
        pred_cnt[t_start:t_start + L] += 1.0

    # 仅对 ramp_up 段做平均 & 插值
    ru_mask = np.zeros(T, dtype=bool)
    ru_mask[ru_start:ru_end] = True
    valid = (pred_cnt > 0) & ru_mask
    if valid.any():
        valid_idx = np.where(valid)[0]
        valid_val = pred_sum[valid_idx] / pred_cnt[valid_idx]
        pred_raw_full[ru_start:ru_end] = np.interp(
            np.arange(ru_start, ru_end), valid_idx, valid_val)
        pred_raw_full = np.clip(pred_raw_full, 0, 30)

    return pred_raw_full.astype(np.float32)


def plot_full_trajectory(hr, met_true, met_pred, times, phases, sid, id_test, save_path):
    """绘制整段轨迹：HR (上) + MET 真值 & 预测 (下)，含阶段背景。"""
    fig, (ax_hr, ax_met) = plt.subplots(2, 1, figsize=(18, 10), sharex=True)

    # ---- HR ----
    ax_hr.plot(times, hr, color="#d62728", linewidth=1.2, alpha=0.9)
    ax_hr.set_ylabel("HR (bpm)", color="#d62728", fontsize=12)
    ax_hr.tick_params(axis="y", labelcolor="#d62728")
    ax_hr.grid(True, alpha=0.2)

    # ---- MET ----
    ax_met.plot(times, met_true, "k-", linewidth=2.0, label="True MET", alpha=0.85)
    ax_met.plot(times, met_pred, "#ff7f0e", linewidth=1.8, linestyle="--",
                label="V2 Predicted MET", alpha=0.85)
    ax_met.fill_between(times, met_true, met_pred, alpha=0.08, color="gray")
    ax_met.set_ylabel("MET", fontsize=12)
    ax_met.legend(loc="upper left", fontsize=10)
    ax_met.grid(True, alpha=0.2)

    # ---- RMSE: 只算 ramp_up 段 ----
    ru_mask = ~np.isnan(met_pred)
    if ru_mask.any():
        rmse = np.sqrt(np.mean((met_pred[ru_mask] - met_true[ru_mask]) ** 2))
    else:
        rmse = float("nan")
    ylim_hr = ax_hr.get_ylim()

    for ph, si, ei in phases:
        t0, t1 = times[si], times[ei - 1]
        c = PHASE_COLORS[ph]
        for ax in [ax_hr, ax_met]:
            ax.axvspan(t0, t1, alpha=0.08, color=c)
            ax.axvline(t0, color=c, linestyle="--", linewidth=1.5, alpha=0.7)
            ax.axvline(t1, color=c, linestyle="--", linewidth=1.5, alpha=0.7)
        mid = (t0 + t1) / 2
        ax_hr.text(mid, ylim_hr[1] * 0.92, ph, ha="center", va="top",
                   fontsize=11, fontweight="bold", color=c,
                   bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    ax_hr.set_xlim(times[0], times[-1])
    ax_hr.set_title(
        f"ID_test = {id_test}  |  Age={sid['Age']:.0f}  BMI={sid['BMI']:.1f}  "
        f"Sex={'F' if sid['Sex']==0 else 'M'}  |  "
        f"RMSE = {rmse:.2f} MET",
        fontsize=14, fontweight="bold")
    ax_met.set_xlabel("Time (seconds)", fontsize=12)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → 保存 {save_path}  (RMSE={rmse:.2f} MET)")
    return rmse


def main():
    print(f"Device: {DEVICE}")

    print("\n加载模型...")
    model, ns, cfg = load_model()
    print(f"  chunk_size={cfg.chunk_size}, context_size={cfg.context_size}")

    print("\n加载 treadmill 数据集...")
    dataset = load_treadmill_dataset(str(PKL_PATH))
    rec_by_id = {r["id_test"]: r for r in dataset}

    print("\n获取测试集 workout_id...")
    test_wids = get_test_workouts()
    print(f"  测试集 workout 数: {len(test_wids)}")

    # 对每个测试 workout 做全轨迹预测
    results = []
    print("\n预测测试集全轨迹...")
    for i, wid in enumerate(test_wids):
        if wid not in rec_by_id:
            continue
        rec = rec_by_id[wid]
        hr, met_true, times, phases, sid = build_full_trajectory(rec)
        if len(hr) < cfg.chunk_size + cfg.context_size:
            continue

        met_pred = predict_trajectory(model, hr, met_true, ns, cfg, phases)
        ru_mask = ~np.isnan(met_pred)
        rmse = (np.sqrt(np.mean((met_pred[ru_mask] - met_true[ru_mask]) ** 2))
                if ru_mask.any() else float("inf"))
        results.append((rmse, wid, hr, met_true, met_pred, times, phases, sid))

        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(test_wids)} done...")

    results.sort(key=lambda x: x[0])
    n = len(results)
    print(f"\n  有效测试 workout: {n}")
    print(f"  RMSE: mean={np.mean([r[0] for r in results]):.2f}, "
          f"median={np.median([r[0] for r in results]):.2f}, "
          f"min={results[0][0]:.2f}, max={results[-1][0]:.2f}")

    picks = {
        "Low":  results[0],
        "Mid":  results[n // 2],
        "High": results[-1],
    }

    for label, (rmse, wid, hr, met_true, met_pred, times, phases, sid) in picks.items():
        print(f"\n  绘制 {label} RMSE: {wid} (RMSE={rmse:.2f})")
        plot_full_trajectory(
            hr, met_true, met_pred, times, phases, sid, wid,
            FIG_DIR / f"v2_full_trajectory_rmse_{label.lower()}.png")

    print(f"\n完成！图片保存在 {FIG_DIR}/")


if __name__ == "__main__":
    main()
