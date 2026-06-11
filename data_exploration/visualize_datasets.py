# HR2MET 数据可视化脚本（v2 — 使用 data_loader 模块）
# 功能：为三个数据源提供可视化方案

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from data_loader import (
    load_treadmill_subjects,
    load_treadmill_measures,
    load_treadmill_single_test,
    list_ppg_subjects,
    load_ppg_subject,
    list_pamap2_subjects,
    load_pamap2_subject,
    PAMAP2_ACTIVITY_LABELS,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "data_exploration", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 10,
                     "axes.titlesize": 12, "axes.labelsize": 10})
sns.set_style("whitegrid")


# ============================================================
# 1. Treadmill 可视化
# ============================================================
def visualize_treadmill():
    print("Generating Treadmill visualization...")

    df_subj = load_treadmill_subjects()
    df_meas = load_treadmill_measures()

    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

    # (1) Age distribution
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(df_subj["Age"], bins=30, color="steelblue", edgecolor="white", alpha=0.8)
    ax1.axvline(df_subj["Age"].median(), color="red", linestyle="--",
                label=f'Median={df_subj["Age"].median():.0f}')
    ax1.set_xlabel("Age (years)"); ax1.set_ylabel("Count")
    ax1.set_title("Age Distribution"); ax1.legend(fontsize=8)

    # (2) BMI distribution
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(df_subj["BMI"], bins=30, color="coral", edgecolor="white", alpha=0.8)
    ax2.axvline(df_subj["BMI"].median(), color="red", linestyle="--",
                label=f'Median={df_subj["BMI"].median():.1f}')
    ax2.set_xlabel("BMI (kg/m^2)"); ax2.set_ylabel("Count")
    ax2.set_title("BMI Distribution"); ax2.legend(fontsize=8)

    # (3) Sex ratio
    ax3 = fig.add_subplot(gs[0, 2])
    sex_counts = df_subj["Sex"].value_counts().sort_index()
    ax3.pie(sex_counts.values, labels=["Female (0)", "Male (1)"], autopct="%1.1f%%",
            colors=["lightcoral", "steelblue"], startangle=90)
    ax3.set_title(f"Sex Distribution (n={len(df_subj)})")

    # (4) HR vs Speed scatter
    ax4 = fig.add_subplot(gs[1, 0])
    sample = df_meas.sample(min(5000, len(df_meas)), random_state=42)
    ax4.scatter(sample["Speed"], sample["HR"], alpha=0.3, s=5, c="steelblue")
    ax4.set_xlabel("Speed (km/h)"); ax4.set_ylabel("HR (bpm)")
    ax4.set_title("HR vs Speed")

    # (5) VO2 vs HR
    ax5 = fig.add_subplot(gs[1, 1])
    sample_clean = sample.dropna(subset=["VO2", "HR"])
    ax5.scatter(sample_clean["HR"], sample_clean["VO2"], alpha=0.3, s=5, c="coral")
    ax5.set_xlabel("HR (bpm)"); ax5.set_ylabel("VO2 (mL/min)")
    ax5.set_title("VO2 vs HR")

    # (6) Speed distribution
    ax6 = fig.add_subplot(gs[1, 2])
    speed_dist = df_meas["Speed"].value_counts().sort_index()
    ax6.bar(speed_dist.index, speed_dist.values, color="mediumseagreen", edgecolor="white")
    ax6.set_xlabel("Speed (km/h)"); ax6.set_ylabel("Count")
    ax6.set_title("Speed Distribution")

    # (7) Single subject trajectory example
    ax7 = fig.add_subplot(gs[2, :])
    id_test_example = df_meas["ID_test"].value_counts().index[0]
    df_example = df_meas[df_meas["ID_test"] == id_test_example].copy()
    ax7.plot(df_example["time"] / 60, df_example["HR"], label="HR (bpm)",
             color="steelblue", alpha=0.8)
    ax7_twin = ax7.twinx()
    ax7_twin.plot(df_example["time"] / 60, df_example["Speed"], label="Speed (km/h)",
                  color="coral", alpha=0.8)
    ax7.set_xlabel("Time (min)")
    ax7.set_ylabel("HR (bpm)", color="steelblue")
    ax7_twin.set_ylabel("Speed (km/h)", color="coral")
    ax7.set_title(f"Example Trajectory: ID_test = {id_test_example}")
    lines1, labels1 = ax7.get_legend_handles_labels()
    lines2, labels2 = ax7_twin.get_legend_handles_labels()
    ax7.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

    fig.suptitle("Treadmill Dataset Overview", fontsize=14, fontweight="bold", y=1.01)
    outpath = os.path.join(OUTPUT_DIR, "treadmill_overview.png")
    fig.savefig(outpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"   -> {outpath}")


# ============================================================
# 2. PPG_FieldStudy 可视化
# ============================================================
def visualize_ppg():
    print("Generating PPG_FieldStudy visualization...")

    subjects = list_ppg_subjects()

    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    subj = subjects[0]
    data = load_ppg_subject(subj)
    signals = data["signals"]
    activity = data["activity_labels"]
    fs = signals["sampling_rate_hz"]

    ch_names = list(signals["raw"].keys())
    print(f"   Channels: {ch_names}")

    # (1) ECG (channel_1)
    ax1 = fig.add_subplot(gs[0, 0])
    ecg = signals["raw"].get("channel_1")
    if ecg is not None:
        n_show = min(int(fs * 5), len(ecg))  # 5 seconds
        t = np.arange(n_show) / fs
        ax1.plot(t, ecg[:n_show], linewidth=0.5, color="steelblue")
        ax1.set_xlabel("Time (s)"); ax1.set_ylabel("ADC")
        ax1.set_title(f"{subj}: ECG (channel_1, first 5s)")

    # (2) PPG + ACC overlay
    ax2 = fig.add_subplot(gs[0, 1])
    ppg = signals["raw"].get("channel_2")
    acc_x = signals["raw"].get("channel_3")
    if ppg is not None:
        n_show2 = min(int(fs * 5), len(ppg))
        t2 = np.arange(n_show2) / fs
        ax2.plot(t2, ppg[:n_show2], linewidth=0.5, color="green", alpha=0.7, label="PPG (ch2)")
        if acc_x is not None:
            ax2.plot(t2, acc_x[:n_show2], linewidth=0.5, color="coral", alpha=0.7, label="ACC_X (ch3)")
        ax2.set_xlabel("Time (s)"); ax2.set_ylabel("ADC")
        ax2.set_title(f"{subj}: PPG + ACC (first 5s)")
        ax2.legend(fontsize=7)

    # (3) Activity timeline (Gantt-style)
    ax3 = fig.add_subplot(gs[1, 0])
    if len(activity) > 0:
        act_names = activity["activity"].values
        starts = activity["start_sample"].values.astype(float)
        total_samples = signals["total_samples"]
        durations = np.diff(starts, append=total_samples)
        # Convert to minutes
        starts_min = starts / fs / 60
        durations_min = durations / fs / 60
        colors = plt.cm.tab20(np.linspace(0, 1, len(act_names)))
        ax3.barh(range(len(act_names)), durations_min, left=starts_min,
                 color=colors, edgecolor="white", height=0.6)
        ax3.set_yticks(range(len(act_names)))
        ax3.set_yticklabels(act_names, fontsize=7)
        ax3.set_xlabel("Time (min)")
        ax3.set_title(f"{subj}: Activity Timeline")

    # (4) Signal duration per subject
    ax4 = fig.add_subplot(gs[1, 1])
    durations = []; subj_labels = []
    for s in subjects:
        try:
            sd = load_ppg_subject(s)
            durations.append(sd["signals"]["total_samples"] / fs / 60)
            subj_labels.append(s)
        except Exception:
            pass
    ax4.bar(subj_labels, durations, color="steelblue", edgecolor="white")
    ax4.set_xlabel("Subject"); ax4.set_ylabel("Duration (min)")
    ax4.set_title("Recording Duration per Subject")
    ax4.tick_params(axis="x", rotation=45)

    fig.suptitle("PPG_FieldStudy Dataset Overview", fontsize=14, fontweight="bold", y=1.01)
    outpath = os.path.join(OUTPUT_DIR, "ppg_fieldstudy_overview.png")
    fig.savefig(outpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"   -> {outpath}")


# ============================================================
# 3. PAMAP2 可视化
# ============================================================
def visualize_pamap2():
    print("Generating PAMAP2 visualization...")

    subj_ids = list_pamap2_subjects("Protocol")
    if not subj_ids:
        print("   WARNING: No PAMAP2 Protocol data")
        return

    data = load_pamap2_subject(subj_ids[0], "Protocol")
    df = data["data"]

    fig = plt.figure(figsize=(18, 14))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.3)

    # (1) Activity distribution
    ax1 = fig.add_subplot(gs[0, 0])
    act_counts = df["activityID"].value_counts().sort_index()
    labels = [f"{k}\n{PAMAP2_ACTIVITY_LABELS.get(k, '?')}" for k in act_counts.index]
    ax1.bar(range(len(act_counts)), act_counts.values,
            color=plt.cm.tab20(np.linspace(0, 1, len(act_counts))))
    ax1.set_xticks(range(len(act_counts)))
    ax1.set_xticklabels(labels, fontsize=6, rotation=45)
    ax1.set_ylabel("Count")
    ax1.set_title(f"subject{subj_ids[0]}: Activity Distribution")

    # (2) HR over time
    ax2 = fig.add_subplot(gs[0, 1:])
    hr = df["heart_rate"].replace(0, np.nan)
    ax2.plot(df["timestamp"], hr, linewidth=0.5, color="coral", alpha=0.8)
    ax2.set_xlabel("Timestamp (s)"); ax2.set_ylabel("HR (bpm)")
    ax2.set_title(f"subject{subj_ids[0]}: Heart Rate Over Time")

    # (3) Chest accelerometer
    ax3 = fig.add_subplot(gs[1, 0])
    for axis, color in [("x", "r"), ("y", "g"), ("z", "b")]:
        col = f"chest_acc16_{axis}"
        if col in df.columns:
            ax3.plot(df["timestamp"], df[col], linewidth=0.3, alpha=0.7,
                     color=color, label=axis.upper())
    ax3.set_xlabel("Timestamp (s)"); ax3.set_ylabel("Acc (g)")
    ax3.set_title("Chest IMU: Acc 16g"); ax3.legend(fontsize=7)

    # (4) Chest gyroscope
    ax4 = fig.add_subplot(gs[1, 1])
    for axis, color in [("x", "r"), ("y", "g"), ("z", "b")]:
        col = f"chest_gyro_{axis}"
        if col in df.columns:
            ax4.plot(df["timestamp"], df[col], linewidth=0.3, alpha=0.7,
                     color=color, label=axis.upper())
    ax4.set_xlabel("Timestamp (s)"); ax4.set_ylabel("Gyro (deg/s)")
    ax4.set_title("Chest IMU: Gyroscope"); ax4.legend(fontsize=7)

    # (5) Ankle accelerometer
    ax5 = fig.add_subplot(gs[1, 2])
    for axis, color in [("x", "r"), ("y", "g"), ("z", "b")]:
        col = f"ankle_acc16_{axis}"
        if col in df.columns:
            ax5.plot(df["timestamp"], df[col], linewidth=0.3, alpha=0.7,
                     color=color, label=axis.upper())
    ax5.set_xlabel("Timestamp (s)"); ax5.set_ylabel("Acc (g)")
    ax5.set_title("Ankle IMU: Acc 16g"); ax5.legend(fontsize=7)

    # (6) HR by activity (boxplot)
    ax6 = fig.add_subplot(gs[2, 0])
    hr_by_act = {}
    for act_id in act_counts.index[:8]:
        hr_vals = df.loc[df["activityID"] == act_id, "heart_rate"].replace(0, np.nan).dropna()
        if len(hr_vals) > 0:
            hr_by_act[PAMAP2_ACTIVITY_LABELS.get(act_id, str(act_id))] = hr_vals.values
    if hr_by_act:
        ax6.boxplot(list(hr_by_act.values()), labels=list(hr_by_act.keys()))
        ax6.set_ylabel("HR (bpm)"); ax6.set_title("HR by Activity")
        ax6.tick_params(axis="x", rotation=45, labelsize=7)

    # (7) Top 10 activities time share
    ax7 = fig.add_subplot(gs[2, 1])
    time_per_act = df["activityID"].value_counts().sort_index()
    top_acts = time_per_act.nlargest(10)
    labels_top = [PAMAP2_ACTIVITY_LABELS.get(k, str(k)) for k in top_acts.index]
    ax7.pie(top_acts.values, labels=labels_top, autopct="%1.1f%%",
            colors=plt.cm.tab10(np.linspace(0, 1, len(top_acts))),
            textprops={"fontsize": 7})
    ax7.set_title("Top 10 Activities (Time %)")

    # (8) Acc magnitude: chest vs ankle
    ax8 = fig.add_subplot(gs[2, 2])
    chest_mag = np.sqrt(df["chest_acc16_x"]**2 + df["chest_acc16_y"]**2 + df["chest_acc16_z"]**2)
    ankle_mag = np.sqrt(df["ankle_acc16_x"]**2 + df["ankle_acc16_y"]**2 + df["ankle_acc16_z"]**2)
    ax8.hist(chest_mag.clip(0, 3), bins=50, alpha=0.5, label="Chest",
             color="steelblue", density=True)
    ax8.hist(ankle_mag.clip(0, 3), bins=50, alpha=0.5, label="Ankle",
             color="coral", density=True)
    ax8.set_xlabel("Acc Magnitude (g)"); ax8.set_ylabel("Density")
    ax8.set_title("Acc Magnitude: Chest vs Ankle"); ax8.legend(fontsize=8)

    fig.suptitle(f"PAMAP2 Dataset Overview (subject{subj_ids[0]})",
                 fontsize=14, fontweight="bold", y=1.01)
    outpath = os.path.join(OUTPUT_DIR, "pamap2_overview.png")
    fig.savefig(outpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"   -> {outpath}")


# ============================================================
# 4. Summary plan
# ============================================================
def visualize_summary():
    print("Generating visualization summary...")

    fig, axes = plt.subplots(3, 1, figsize=(10, 12))
    for ax in axes:
        ax.axis("off")

    plans = [
        ("Treadmill", "lightblue", [
            "1. Age/BMI/Sex distribution: histogram + pie",
            "2. HR vs Speed scatter: check linear correlation",
            "3. VO2 vs HR scatter: gold standard relationship",
            "4. Single-subject trajectory: HR+Speed dual Y-axis",
            "5. Speed distribution: bar chart",
            "6. HR distribution by Speed: boxplot",
            "7. Phase-annotated trajectory: Rest/Transition/Exercise",
        ]),
        ("PPG_FieldStudy", "lightgreen", [
            "1. ECG raw signal: time-series (5s snippet)",
            "2. PPG + ACC overlay: dual-channel comparison",
            "3. Activity timeline: Gantt-style horizontal bars",
            "4. Recording duration per subject: bar chart",
            "5. Multi-channel spectrogram: frequency domain",
            "6. ACC magnitude by activity: boxplot",
        ]),
        ("PAMAP2", "lightyellow", [
            "1. Activity distribution: horizontal bar chart",
            "2. HR full time-series: color-coded by activity",
            "3. IMU signals: 3-axis acc/gyro overlay (chest/wrist/ankle)",
            "4. HR boxplot by activity: intensity comparison",
            "5. Acc magnitude histogram: chest vs ankle",
            "6. Activity transition matrix: confusion-style heatmap",
        ]),
    ]

    for i, (name, color, methods) in enumerate(plans):
        axes[i].text(0.5, 0.5, name + "\n\n" + "\n".join(methods),
                     transform=axes[i].transAxes, ha="center", va="center",
                     fontsize=9, family="monospace",
                     bbox=dict(boxstyle="round", facecolor=color, alpha=0.3))
        axes[i].set_title(f"{name} - Visualization Plan", fontsize=12,
                          fontweight="bold", loc="left")

    fig.suptitle("HR2MET Data Visualization Plan", fontsize=14, fontweight="bold", y=1.01)
    outpath = os.path.join(OUTPUT_DIR, "visualization_plan.png")
    fig.savefig(outpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"   -> {outpath}")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  HR2MET Data Visualization (v2)")
    print("=" * 60)
    print(f"  Output: {OUTPUT_DIR}")

    for func in [visualize_treadmill, visualize_ppg,
                 visualize_pamap2, visualize_summary]:
        try:
            func()
        except Exception as e:
            print(f"   ERROR [{func.__name__}]: {e}")

    print(f"\nDone. Figures saved to: {OUTPUT_DIR}")
