"""
PAMAP2 心率 + 活动时间线可视化
=============================
展示单个 PAMAP2 受试者的心率随时间变化，叠加活动标签。

数据特点（来自 readme.docx）:
  - IMU 采样率: 100 Hz（每 0.01s 一行）
  - HR 采样率: ~9 Hz（约每 11 行更新一次，0 = 缺失）
  - Protocol: 12 种必做活动（所有 9 名受试者）
  - Optional: 6 种选做活动（部分受试者）
  - 同一受试者的 Protocol + Optional 合起来才是完整记录

用法:
  python visualize_PAMAP2.py          # 默认 subject 101 (Protocol)
  python visualize_PAMAP2.py 106      # subject 106 (Protocol)
  python visualize_PAMAP2.py 101 Optional  # Optional 目录

修改 main() 中的 subject_id / directory 也可切换。
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finished.data_exploration.data_loader import load_pamap2_subject, PAMAP2_ACTIVITY_LABELS

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 活动颜色映射（按 PAMAP2 activity ID）
ACTIVITY_COLORS = {
    0:  "#eeeeee",   # transient
    1:  "#a8e6cf",   # lying
    2:  "#b4e7f7",   # sitting
    3:  "#dcedc1",   # standing
    4:  "#f0e68c",   # walking
    5:  "#ffaaa5",   # running
    6:  "#ffd3b6",   # cycling
    7:  "#c7ceea",   # Nordic walking
    9:  "#e8e8e8",   # watching TV
    10: "#d5d5d5",   # computer work
    11: "#cfcfcf",   # car driving
    12: "#fdffab",   # ascending stairs
    13: "#ffe0b2",   # descending stairs
    16: "#e1bee7",   # vacuum cleaning
    17: "#ce93d8",   # ironing
    18: "#f8bbd0",   # folding laundry
    19: "#b2dfdb",   # house cleaning
    20: "#ffcc80",   # playing soccer
    24: "#ef9a9a",   # rope jumping
}


def main(subject_id=101, directory="Protocol"):
    print(f"加载 PAMAP2 subject {subject_id} ({directory})...")
    data = load_pamap2_subject(subject_id, directory)
    df = data["data"]
    
    # HR 处理：0 → NaN（README: "missing HR-values are indicated with 0"）
    hr_raw = df["heart_rate"].values.astype(np.float64)
    hr_raw[hr_raw == 0] = np.nan
    hr_raw[(hr_raw < 30) | (hr_raw > 220)] = np.nan  # 生理异常值
    
    timestamps = df["timestamp"].values.astype(np.float64)
    activity_ids = df["activityID"].values
    
    total_min = timestamps[-1] / 60 if len(timestamps) > 0 else 0
    n_hr_valid = np.sum(~np.isnan(hr_raw))
    
    # 活动段边界
    change_idx = np.where(np.diff(activity_ids) != 0)[0] + 1
    segment_starts = np.concatenate([[0], change_idx])
    segment_ends = np.concatenate([change_idx, [len(df)]])
    
    n_activities = len(df["activityID"].unique())
    n_segments = len(segment_starts)
    print(f"  总行数: {len(df):,} (IMU @ 100 Hz, HR @ ~9 Hz)")
    print(f"  HR 有效: {n_hr_valid:,} / {len(hr_raw):,} "
          f"({100*n_hr_valid/len(hr_raw):.1f}%)")
    print(f"  HR 范围: [{np.nanmin(hr_raw):.0f}, {np.nanmax(hr_raw):.0f}] bpm")
    print(f"  活动类型数: {n_activities}, 活动段数: {n_segments}")
    print(f"  总时长: {total_min:.1f} min ({timestamps[-1]:.0f}s)")
    
    # ---- 绘图 ----
    print("生成图表...")
    fig, ax = plt.subplots(1, 1, figsize=(22, 8))
    
    legend_added = set()
    
    for i in range(n_segments):
        s, e = segment_starts[i], segment_ends[i]
        act_id = int(activity_ids[s])
        label = PAMAP2_ACTIVITY_LABELS.get(act_id, f"ID {act_id}")
        color = ACTIVITY_COLORS.get(act_id, "#cccccc")
        
        t_start = timestamps[s] / 60
        t_end = timestamps[e - 1] / 60
        t_center = (t_start + t_end) / 2
        dur_min = t_end - t_start
        
        # 背景色带
        ax.axvspan(t_start, t_end, alpha=0.35, color=color, linewidth=0,
                   label=label if label not in legend_added else "")
        legend_added.add(label)
        
        # 活动文字（宽度 > 0.5 min 才标注）
        if act_id != 0 and dur_min > 0.5:
            ax.text(t_center, 208, label, ha="center", va="top",
                    fontsize=7, color="#333333", style="italic",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                              alpha=0.75, edgecolor="none"))
            ax.text(t_center, 195, f"{dur_min:.1f}min", ha="center", va="top",
                    fontsize=6, color="#666666",
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="white",
                              alpha=0.65, edgecolor="none"))
    
    # HR 曲线 —— 分两步：
    # 1) 只画有效 HR 散点（稀疏但真实）
    valid_mask = ~np.isnan(hr_raw)
    ax.scatter(timestamps[valid_mask] / 60, hr_raw[valid_mask],
               s=3, color="#d62728", alpha=0.6, zorder=9, label="HR (raw, ~9 Hz)")

    # 2) 按 10 秒窗口重采样求均值，画平滑 HR 趋势
    bin_sec = 10.0
    bin_edges = np.arange(0, timestamps[-1] + bin_sec, bin_sec)
    hr_binned = []
    bin_centers = []
    for j in range(len(bin_edges) - 1):
        mask_bin = (timestamps >= bin_edges[j]) & (timestamps < bin_edges[j + 1])
        hr_in_bin = hr_raw[mask_bin]
        hr_valid = hr_in_bin[~np.isnan(hr_in_bin)]
        if len(hr_valid) >= 2:
            hr_binned.append(np.mean(hr_valid))
            bin_centers.append((bin_edges[j] + bin_edges[j + 1]) / 2 / 60)
    hr_binned = np.array(hr_binned)
    bin_centers = np.array(bin_centers)
    # 对分箱后的 HR 做轻量平滑
    hr_trend = median_filter(hr_binned, size=5, mode="nearest")
    ax.plot(bin_centers, hr_trend, linewidth=1.5, color="#8b0000",
            alpha=0.95, zorder=10, label="HR (10s-bin trend)")
    
    ax.set_xlabel("Time (min)", fontsize=12)
    ax.set_ylabel("Heart Rate (bpm)", fontsize=12)
    ax.set_title(f"PAMAP2 — subject {subject_id} ({directory})  "
                 f"HR & Activity (~{total_min:.0f} min)",
                 fontsize=14, fontweight="bold")
    ax.set_ylim(40, 220)
    ax.set_xlim(0, total_min)
    ax.grid(True, alpha=0.2, zorder=0)
    
    # 图例
    handles, labels = ax.get_legend_handles_labels()
    by_label = {}
    for h, l in zip(handles, labels):
        if l and l not in by_label:
            by_label[l] = h
    ax.legend(by_label.values(), by_label.keys(),
              loc="upper right", fontsize=6, ncol=4,
              framealpha=0.85, title="Activity")
    
    plt.tight_layout()
    fname = f"pamap2_{directory}_subject{subject_id}_hr_activity.png"
    outpath = os.path.join(OUTPUT_DIR, fname)
    fig.savefig(outpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"✅ 保存: {outpath}")


if __name__ == "__main__":
    # ===== 修改这里切换受试者 =====
    subject_id = 101          # 受试者编号: 101-109
    directory  = "Protocol"   # "Protocol" 或 "Optional"
    # ============================
    
    main(subject_id, directory)
