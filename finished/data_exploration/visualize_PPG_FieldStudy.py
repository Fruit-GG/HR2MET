"""
S7 心率 + 活动时间线可视化
=========================
从 RespiBAN ECG (channel_1 @ 700Hz) 提取瞬时心率，
叠加活动标签，生成综合视图。

用法: python visualize_s7_hr.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

# 确保 data_loader 可导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finished.data_exploration.data_loader import load_ppg_subject, PPG_ACTIVITY_LABELS

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 活动颜色映射
ACTIVITY_COLORS = {
    0: "#eeeeee",  # transient - light gray
    1: "#a8e6cf",  # sitting - green
    2: "#fdffab",  # stairs - yellow
    3: "#ffd3b6",  # table soccer - peach
    4: "#ffaaa5",  # cycling - red
    5: "#dcedc1",  # driving - olive
    6: "#c7ceea",  # lunch - lavender
    7: "#f0e68c",  # walking - khaki
    8: "#b4e7f7",  # working - light blue
}


def bandpass_filter(signal, lowcut, highcut, fs, order=3):
    """Butterworth 带通滤波"""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal)


def ecg_to_hr(ecg_raw, fs, segment_sec=2):
    """
    从原始 ECG 提取瞬时心率（bpm）。
    
    策略：分段做 R-peak 检测，计算每段平均 HR。
    segment_sec=2 秒 → 与 README 的 8s 窗 / 2s 步长一致。
    
    Returns
    -------
    hr_time : np.ndarray  时间轴（秒）
    hr_bpm  : np.ndarray  心率（bpm）
    """
    # 带通滤波 0.5-30 Hz（ECG 典型范围）
    ecg_filt = bandpass_filter(ecg_raw, 0.5, 30.0, fs)
    
    # 每 segment_sec 秒一个窗口
    seg_samples = int(segment_sec * fs)
    n_segs = len(ecg_filt) // seg_samples
    
    hr_time = []
    hr_bpm = []
    
    for i in range(n_segs):
        start = i * seg_samples
        end = start + seg_samples
        seg = ecg_filt[start:end]
        
        # 自适应阈值 R-peak 检测
        thresh = 0.6 * np.max(np.abs(seg))
        peaks, _ = find_peaks(seg, height=thresh, distance=int(fs * 0.25))
        
        if len(peaks) >= 2:
            rr_intervals = np.diff(peaks) / fs  # 秒
            hr = 60.0 / np.mean(rr_intervals)   # bpm
        else:
            hr = np.nan
        
        hr_time.append(start / fs + segment_sec / 2)  # 窗口中心
        hr_bpm.append(hr)
    
    return np.array(hr_time), np.array(hr_bpm)


def activity_name_to_id(act_name):
    """根据活动名称推断活动 ID 和显示标签"""
    name_lower = act_name.lower().replace("_", " ")
    if "no_activity" in name_lower:
        return 0, "transient"
    elif "baseline" in name_lower:
        return 1, "sitting"
    elif "stairs" in name_lower:
        return 2, "stairs"
    elif "soccer" in name_lower:
        return 3, "soccer"
    elif "cycling" in name_lower:
        return 4, "cycling"
    elif "driving" in name_lower:
        return 5, "driving"
    elif "lunch" in name_lower:
        return 6, "lunch"
    elif "walking" in name_lower:
        return 7, "walking"
    elif "working" in name_lower or "clean" in name_lower:
        return 8, "working"
    return 0, act_name


def main():
    subject_id = "S6"
    print(f"加载 {subject_id} 数据...")
    data = load_ppg_subject(subject_id)
    
    ecg = data["signals"]["raw"]["channel_1"]
    fs = data["signals"]["sampling_rate_hz"]  # 700 Hz
    activity = data["activity_labels"]
    total_sec = len(ecg) / fs
    
    print(f"  ECG 采样点: {len(ecg):,}, 采样率: {fs} Hz, 时长: {total_sec/60:.1f} min")
    print(f"  活动段数: {len(activity)}")
    
    # ---- 提取心率 ----
    print("提取心率 (ECG R-peak detection)...")
    hr_time, hr_bpm = ecg_to_hr(ecg, fs)
    
    from scipy.ndimage import median_filter
    hr_smooth = median_filter(hr_bpm, size=15, mode="nearest")
    
    print(f"  HR 数据点: {len(hr_time)}, "
          f"范围: [{np.nanmin(hr_bpm):.0f}, {np.nanmax(hr_bpm):.0f}] bpm")
    
    # ---- 计算每段活动的结束时间 ----
    starts = activity["start_sec"].values.astype(float)
    durations_sec = np.diff(starts, append=total_sec)
    
    # ---- 绘图：单图 HR + 活动背景色 + 活动文字 ----
    print("生成图表...")
    fig, ax = plt.subplots(1, 1, figsize=(22, 8))
    
    # 用来去重的图例追踪
    legend_added = set()
    
    for i, (_, row) in enumerate(activity.iterrows()):
        act_name = row["activity"]
        t_start_sec = starts[i]
        t_end_sec = t_start_sec + durations_sec[i]
        t_center_sec = (t_start_sec + t_end_sec) / 2
        
        color_id, label = activity_name_to_id(act_name)
        color = ACTIVITY_COLORS.get(color_id, "#eeeeee")
        
        # 背景色带
        ax.axvspan(t_start_sec / 60, t_end_sec / 60,
                   alpha=0.35, color=color, linewidth=0,
                   label=label if label not in legend_added else "")
        legend_added.add(label)
        
        # 活动文字（写在色带顶部，只对非 transient 且宽度足够的段标注）
        dur_min = durations_sec[i] / 60
        if color_id != 0 and dur_min > 1.5:
            ax.text(t_center_sec / 60, 172+8, label,
                    ha="center", va="top", fontsize=17,
                    color="#333333", style="italic",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                              alpha=0.7, edgecolor="none"))
            ax.text(t_center_sec / 60, 172-8, f"{durations_sec[i]:.0f}s",
                    ha="center", va="top", fontsize=17,
                    color="#333333", style="italic",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                              alpha=0.7, edgecolor="none"))
    
    # HR 曲线（画在背景色之上）
    ax.plot(hr_time / 60, hr_smooth, linewidth=0.9, color="#d62728", alpha=0.95, zorder=10)
    ax.set_xlabel("Time (min)", fontsize=12)
    ax.set_ylabel("Heart Rate (bpm)", fontsize=12)
    ax.set_title(f"S7 — Heart Rate & Activity Timeline (~{total_sec/60:.0f} min)",
                 fontsize=14, fontweight="bold")
    ax.set_ylim(40, 180)
    ax.set_xlim(0, total_sec / 60)
    ax.grid(True, alpha=0.25, zorder=0)
    
    # 图例（去重，按 ID 排序）
    handles, labels = ax.get_legend_handles_labels()
    by_label = {}
    for h, l in zip(handles, labels):
        if l and l not in by_label:
            by_label[l] = h
    ax.legend(by_label.values(), by_label.keys(),
              loc="upper right", fontsize=7, ncol=3,
              framealpha=0.85, title="Activity")
    
    plt.tight_layout()
    outpath = os.path.join(OUTPUT_DIR, "{}_hr_activity.png").format(subject_id)
    fig.savefig(outpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"✅ 保存: {outpath}")


if __name__ == "__main__":
    main()
