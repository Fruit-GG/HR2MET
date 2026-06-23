"""
外部数据集预测可视化：HR + 活动 + True MET + Predicted MET
==========================================================
加载训练好的模型，在 PAMAP2 / PPG_FieldStudy 外部数据上预测 MET，
与活动标签 MET、心率一起绘制。

用法:
  python visualize_external.py          # 默认 PPG_S6
  python visualize_external.py pamap2 101  # PAMAP2 subject 101
  python visualize_external.py ppg S1       # PPG S1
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

from finished.data_exploration.data_loader import (load_pamap2_subject,
                                          load_ppg_subject,
                                          PAMAP2_ACTIVITY_LABELS,
                                          PPG_ACTIVITY_LABELS)
from models.hr2met import HR2METModel, HR2METModelConfig

# ---- 路径 ----
MODEL_DIR = BASE_DIR / "models"
EXT_DATA = BASE_DIR / "data" / "external" / "external_dataset.pkl"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 活动颜色
PAMAP2_COLORS = {0:"#eee",1:"#a8e6cf",2:"#b4e7f7",3:"#dcedc1",4:"#f0e68c",
    5:"#ffaaa5",6:"#ffd3b6",7:"#c7ceea",9:"#e8e8e8",10:"#d5d5d5",11:"#cfcfcf",
    12:"#fdffab",13:"#ffe0b2",16:"#e1bee7",17:"#ce93d8",18:"#f8bbd0",19:"#b2dfdb",
    20:"#ffcc80",24:"#ef9a9a"}
PPG_COLORS = {0:"#eee",1:"#a8e6cf",2:"#fdffab",3:"#ffd3b6",4:"#ffaaa5",
    5:"#dcedc1",6:"#c7ceea",7:"#f0e68c",8:"#b4e7f7"}


def load_model(version="v2"):
    ckpt = torch.load(MODEL_DIR / "hr2met_v1_final.pt", map_location=DEVICE,
                      weights_only=False)
    ns = ckpt["norm_stats"]
    cfg = ckpt["model_config"]
    if version == "v2":
        from models.hr2met import HR2METODEModel
        model = HR2METODEModel(cfg).to(DEVICE)
    else:
        model = HR2METModel(cfg).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ns, cfg


@torch.no_grad()
def predict_trajectory(model, hr_raw, met_raw_ctx, ns, cfg, stride=30):
    """滑动窗口预测整条轨迹的 MET，返回原始尺度。"""
    cs = cfg.chunk_size
    ctx = cfg.context_size
    T = len(hr_raw)

    hr_n = (hr_raw - ns["hr_mean"]) / ns["hr_std"]
    met_n = (met_raw_ctx - ns["met_mean"]) / ns["met_std"]

    pred_sum = np.zeros(T, dtype=np.float64)
    pred_cnt = np.zeros(T, dtype=np.float64)

    positions = list(range(ctx, T - cs, stride))
    if not positions or positions[-1] + cs < T:
        positions.append(max(0, T - cs))

    for t_start in positions:
        hr_ctx = hr_n[t_start - ctx:t_start].copy()
        met_ctx = met_n[t_start - ctx:t_start].copy()
        hr_target = hr_n[t_start:t_start + cs].copy()

        if len(hr_ctx) < ctx:
            hr_ctx = np.pad(hr_ctx, (ctx - len(hr_ctx), 0),
                            mode="edge" if len(hr_ctx) > 0 else "constant")
        if len(met_ctx) < ctx:
            met_ctx = np.pad(met_ctx, (ctx - len(met_ctx), 0),
                             mode="edge" if len(met_ctx) > 0 else "constant")
        if len(hr_target) < cs:
            hr_target = np.pad(hr_target, (0, cs - len(hr_target)),
                               mode="edge" if len(hr_target) > 0 else "constant")

        batch = {
            "hr_context": torch.as_tensor(hr_ctx, dtype=torch.float32).unsqueeze(0).to(DEVICE),
            "met_context": torch.as_tensor(met_ctx, dtype=torch.float32).unsqueeze(0).to(DEVICE),
            "heart_rate": torch.as_tensor(hr_target, dtype=torch.float32).unsqueeze(0).to(DEVICE),
            "static": torch.zeros(1, 3, device=DEVICE),
            "subject_idx": torch.tensor([-1], device=DEVICE),
            "scene": torch.tensor([2], device=DEVICE),
        }
        pred_n = model(batch).squeeze(0).cpu().numpy()
        pred_raw = pred_n * ns["met_std"] + ns["met_mean"]
        L = min(cs, T - t_start)
        pred_sum[t_start:t_start + L] += pred_raw[:L]
        pred_cnt[t_start:t_start + L] += 1.0

    mask = pred_cnt == 0
    if mask.any():
        vi = np.where(~mask)[0]
        pred = np.interp(np.arange(T), vi, pred_sum[vi] / pred_cnt[vi])
    else:
        pred = pred_sum / pred_cnt
    return np.clip(pred, 0, 30).astype(np.float32)


def plot_pamap2(subject_id):
    """PAMAP2 可视化：HR + 活动 + True MET + Predicted MET"""
    print(f"\n加载 PAMAP2 subject {subject_id}...")
    data = load_pamap2_subject(subject_id, "Protocol")
    df = data["data"]
    timestamps = df["timestamp"].values.astype(np.float64)
    act_ids = df["activityID"].values.astype(int)
    hr_raw = df["heart_rate"].values.astype(np.float64)
    hr_raw[hr_raw == 0] = np.nan

    # 插值到 1Hz
    t_new = np.arange(np.ceil(timestamps[0]), np.floor(timestamps[-1]), 1.0)
    mask_hr = ~np.isnan(hr_raw)
    hr_1hz = np.interp(t_new, timestamps[mask_hr], hr_raw[mask_hr])
    act_1hz = np.interp(t_new, timestamps, act_ids.astype(float),
                        left=0, right=0).astype(int)

    # True MET
    from prepare_external import PAMAP2_MET_MAP
    met_true = np.array([PAMAP2_MET_MAP.get(a, 1.0) for a in act_1hz])

    # 预测
    print("  模型预测中...")
    model, ns, cfg = load_model()
    met_pred = predict_trajectory(model, hr_1hz, met_true, ns, cfg)

    # 活动段
    change_idx = np.where(np.diff(act_ids) != 0)[0] + 1
    seg_starts = np.concatenate([[0], change_idx])
    seg_ends = np.concatenate([change_idx, [len(df)]])
    total_min = timestamps[-1] / 60

    # ---- 画图 ----
    fig, (ax_hr, ax_met) = plt.subplots(2, 1, figsize=(22, 10), sharex=True)

    # 活动背景
    legend_added = set()
    for i in range(len(seg_starts)):
        s, e = seg_starts[i], seg_ends[i]
        act = int(act_ids[s])
        label = PAMAP2_ACTIVITY_LABELS.get(act, f"ID {act}")
        c = PAMAP2_COLORS.get(act, "#ccc")
        t0, t1 = timestamps[s] / 60, timestamps[e - 1] / 60
        dur = t1 - t0
        for ax in [ax_hr, ax_met]:
            ax.axvspan(t0, t1, alpha=0.3, color=c, linewidth=0,
                       label=label if label not in legend_added else "")
        legend_added.add(label)
        if act != 0 and dur > 0.5:
            ax_hr.text((t0 + t1) / 2, 208, label, ha="center", va="top", fontsize=7,
                       color="#333", style="italic",
                       bbox=dict(boxstyle="round,pad=0.12", facecolor="w", alpha=0.75))

    # HR
    ax_hr.plot(t_new / 60, np.clip(hr_1hz, 30, 250), color="#d62728", linewidth=0.8)
    ax_hr.set_ylabel("HR (bpm)", fontsize=12)
    ax_hr.set_ylim(40, 220)
    ax_hr.grid(True, alpha=0.2)

    # MET
    ax_met.plot(t_new / 60, met_true, "k-", linewidth=1.5, label="True MET (activity)")
    ax_met.plot(t_new / 60, met_pred, "#ff7f0e", linewidth=1.5, linestyle="--",
                label="V2 Predicted MET")
    ax_met.set_ylabel("MET", fontsize=12)
    ax_met.set_ylim(0, 12)
    ax_met.legend(loc="upper left", fontsize=9)
    ax_met.grid(True, alpha=0.2)

    rmse = np.sqrt(np.mean((met_pred - met_true) ** 2))
    ax_hr.set_title(f"PAMAP2 subject {subject_id} — HR & MET Prediction  "
                    f"(RMSE={rmse:.2f} MET, ~{total_min:.0f} min)",
                    fontsize=14, fontweight="bold")
    ax_met.set_xlabel("Time (min)", fontsize=12)
    ax_met.set_xlim(0, total_min)

    # 图例
    handles, labels = ax_hr.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax_hr.legend(by_label.values(), by_label.keys(), loc="upper right",
                 fontsize=6, ncol=5, framealpha=0.8, title="Activity")

    fig.tight_layout()
    path = FIG_DIR / f"pamap2_{subject_id}_met_prediction.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path}  (RMSE={rmse:.2f})")


def plot_ppg(subject_id):
    """PPG 可视化：HR + 活动 + True MET + Predicted MET"""
    print(f"\n加载 PPG {subject_id}...")
    data = load_ppg_subject(subject_id)
    ecg = data["signals"]["raw"]["channel_1"]
    fs = data["signals"]["sampling_rate_hz"]
    activity = data["activity_labels"]
    total_sec = len(ecg) / fs

    # --- HR 提取 ---
    from scipy.signal import butter, filtfilt, find_peaks

    def ecg_hr(ecg_raw, seg_s=2):
        nyq = 0.5 * fs
        b, a = butter(3, [0.5 / nyq, 30 / nyq], btype="band")
        ecg_f = filtfilt(b, a, ecg_raw)
        n, ss = len(ecg_f), int(seg_s * fs)
        ht, hb = [], []
        for i in range(n // ss):
            seg = ecg_f[i * ss:(i + 1) * ss]
            th = 0.6 * np.max(np.abs(seg))
            pks, _ = find_peaks(seg, height=th, distance=int(fs * 0.25))
            ht.append(i * seg_s + seg_s / 2)
            hb.append(60.0 / np.mean(np.diff(pks) / fs) if len(pks) >= 2 else np.nan)
        return np.array(ht), np.array(hb)

    print("  提取心率 (ECG R-peak)...")
    hr_t, hr_bpm = ecg_hr(ecg)
    from scipy.ndimage import median_filter
    hr_smooth = median_filter(np.nan_to_num(hr_bpm, nan=np.nanmean(hr_bpm)),
                              size=15, mode="nearest")
    mask = ~np.isnan(hr_bpm)
    t_1hz = np.arange(0, total_sec, 1.0)
    hr_1hz = np.interp(t_1hz, hr_t[mask], hr_smooth[mask])
    hr_1hz = np.clip(hr_1hz, 30, 250)

    # --- 活动 → True MET ---
    from prepare_external import PPG_MET_MAP

    def act_name_to_id(name):
        n = name.lower().replace("_", " ")
        if "no_activity" in n: return 0
        if "baseline" in n: return 1
        if "stairs" in n: return 2
        if "soccer" in n: return 3
        if "cycling" in n: return 4
        if "driving" in n: return 5
        if "lunch" in n: return 6
        if "walking" in n: return 7
        if "working" in n or "clean" in n: return 8
        return 0

    starts = activity["start_sec"].values.astype(float)
    durations = np.diff(starts, append=total_sec)
    met_true = np.ones(len(t_1hz), dtype=np.float32)
    act_1hz = np.zeros(len(t_1hz), dtype=int)
    for _, row in activity.iterrows():
        a_id = act_name_to_id(row["activity"])
        t0 = row["start_sec"]
        t1 = t0 + durations[list(activity.index).index(row.name)]
        mask_t = (t_1hz >= t0) & (t_1hz < t1)
        met_true[mask_t] = PPG_MET_MAP.get(a_id, 1.0)
        act_1hz[mask_t] = a_id

    # 预测
    print("  模型预测中...")
    model, ns_m, cfg = load_model()
    met_pred = predict_trajectory(model, hr_1hz, met_true, ns_m, cfg)

    # ---- 画图 ----
    fig, (ax_hr, ax_met) = plt.subplots(2, 1, figsize=(22, 10), sharex=True)

    legend_added = set()
    for i, (_, row) in enumerate(activity.iterrows()):
        a_id = act_name_to_id(row["activity"])
        label = PPG_ACTIVITY_LABELS.get(a_id, row["activity"])
        c = PPG_COLORS.get(a_id, "#eee")
        t0 = starts[i] / 60
        t1 = (starts[i] + durations[i]) / 60
        dur = durations[i] / 60
        for ax in [ax_hr, ax_met]:
            ax.axvspan(t0, t1, alpha=0.3, color=c, linewidth=0,
                       label=label if label not in legend_added else "")
        legend_added.add(label)
        if a_id != 0 and dur > 1.5:
            ax_hr.text((t0 + t1) / 2, 172, f"{label}\n{durations[i]:.0f}s",
                       ha="center", va="top", fontsize=8, color="#333",
                       bbox=dict(boxstyle="round,pad=0.15", facecolor="w", alpha=0.7))

    # HR
    ax_hr.plot(t_1hz / 60, hr_1hz, color="#d62728", linewidth=0.8)
    ax_hr.set_ylabel("HR (bpm)", fontsize=12)
    ax_hr.set_ylim(40, 185)
    ax_hr.grid(True, alpha=0.2)

    # MET
    ax_met.plot(t_1hz / 60, met_true, "k-", linewidth=1.5, label="True MET (activity)")
    ax_met.plot(t_1hz / 60, met_pred, "#ff7f0e", linewidth=1.5, linestyle="--",
                label="V2 Predicted MET")
    ax_met.set_ylabel("MET", fontsize=12)
    ax_met.set_ylim(0, 10)
    ax_met.legend(loc="upper left", fontsize=9)
    ax_met.grid(True, alpha=0.2)

    rmse = np.sqrt(np.mean((met_pred - met_true) ** 2))
    ax_hr.set_title(f"{subject_id} — HR & MET Prediction  "
                    f"(RMSE={rmse:.2f} MET, ~{total_sec / 60:.0f} min)",
                    fontsize=14, fontweight="bold")
    ax_met.set_xlabel("Time (min)", fontsize=12)
    ax_met.set_xlim(0, total_sec / 60)

    handles, labels = ax_hr.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax_hr.legend(by_label.values(), by_label.keys(), loc="upper right",
                 fontsize=7, ncol=3, framealpha=0.8, title="Activity")

    fig.tight_layout()
    path = FIG_DIR / f"{subject_id}_met_prediction.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path}  (RMSE={rmse:.2f})")


def main():
    ds = sys.argv[1].lower() if len(sys.argv) > 1 else "ppg"
    sid = sys.argv[2] if len(sys.argv) > 2 else ("S6" if ds == "ppg" else "101")

    print(f"Device: {DEVICE} | Dataset: {ds.upper()} | Subject: {sid}")
    if ds.startswith("pamap"):
        plot_pamap2(int(sid))
    else:
        plot_ppg(sid)


if __name__ == "__main__":
    main()
