# HR2MET 数据可视化脚本
# 功能：为三个数据源提供可视化方案

import os
import numpy as np
import pandas as pd
import h5py
import matplotlib
matplotlib.use("Agg")  # 无 GUI 后端，用于服务器环境
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ============================================================
# 路径配置
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRA_DATA = os.path.join(BASE_DIR, "extra_data")
OUTPUT_DIR = os.path.join(BASE_DIR, "data_exploration", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 全局样式
plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
})
sns.set_style("whitegrid")

TREADMILL_DIR = os.path.join(EXTRA_DATA, "Treadmill")
PPG_DIR = os.path.join(EXTRA_DATA, "PPG_FieldStudy")
PAMAP2_DIR = os.path.join(EXTRA_DATA, "PAMAP2_Dataset")

# ============================================================
# 1. Treadmill 可视化
# ============================================================
def visualize_treadmill():
    """Treadmill 数据集可视化方案"""
    print("📊 生成 Treadmill 可视化...")

    df_subj = pd.read_csv(os.path.join(TREADMILL_DIR, "subject-info.csv"))
    # BMI 需要计算: Weight(kg) / (Height(m))^2
    df_subj["BMI"] = df_subj["Weight"] / ((df_subj["Height"] / 100) ** 2)
    df_meas = pd.read_csv(os.path.join(TREADMILL_DIR, "test_measure.csv"))

    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

    # (1) 受试者年龄分布
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(df_subj["Age"], bins=30, color="steelblue", edgecolor="white", alpha=0.8)
    ax1.axvline(df_subj["Age"].median(), color="red", linestyle="--", label=f'Median={df_subj["Age"].median():.0f}')
    ax1.set_xlabel("Age (years)")
    ax1.set_ylabel("Count")
    ax1.set_title("Age Distribution")
    ax1.legend(fontsize=8)

    # (2) BMI 分布
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(df_subj["BMI"], bins=30, color="coral", edgecolor="white", alpha=0.8)
    ax2.axvline(df_subj["BMI"].median(), color="red", linestyle="--", label=f'Median={df_subj["BMI"].median():.1f}')
    ax2.set_xlabel("BMI (kg/m²)")
    ax2.set_ylabel("Count")
    ax2.set_title("BMI Distribution")
    ax2.legend(fontsize=8)

    # (3) 性别比例
    ax3 = fig.add_subplot(gs[0, 2])
    sex_counts = df_subj["Sex"].value_counts().sort_index()
    ax3.pie(sex_counts.values, labels=["Female (0)", "Male (1)"], autopct="%1.1f%%",
            colors=["lightcoral", "steelblue"], startangle=90)
    ax3.set_title(f"Sex Distribution (n={len(df_subj)})")

    # (4) HR vs Speed 散点图（抽样）
    ax4 = fig.add_subplot(gs[1, 0])
    sample = df_meas.sample(min(5000, len(df_meas)), random_state=42)
    ax4.scatter(sample["Speed"], sample["HR"], alpha=0.3, s=5, c="steelblue")
    ax4.set_xlabel("Speed (km/h)")
    ax4.set_ylabel("HR (bpm)")
    ax4.set_title("HR vs Speed")

    # (5) VO2 vs HR
    ax5 = fig.add_subplot(gs[1, 1])
    sample_clean = sample.dropna(subset=["VO2", "HR"])
    ax5.scatter(sample_clean["HR"], sample_clean["VO2"], alpha=0.3, s=5, c="coral")
    ax5.set_xlabel("HR (bpm)")
    ax5.set_ylabel("VO₂ (mL/min)")
    ax5.set_title("VO₂ vs HR")

    # (6) Speed 分布
    ax6 = fig.add_subplot(gs[1, 2])
    speed_dist = df_meas["Speed"].value_counts().sort_index()
    ax6.bar(speed_dist.index, speed_dist.values, color="mediumseagreen", edgecolor="white")
    ax6.set_xlabel("Speed (km/h)")
    ax6.set_ylabel("Count")
    ax6.set_title("Speed Distribution")

    # (7) 单个受试者的轨迹示例
    ax7 = fig.add_subplot(gs[2, :])
    # 找一个有代表性的 ID_test
    id_test_example = df_meas["ID_test"].value_counts().index[0]
    df_example = df_meas[df_meas["ID_test"] == id_test_example].copy()
    ax7.plot(df_example["time"] / 60, df_example["HR"], label="HR (bpm)", color="steelblue", alpha=0.8)
    ax7_twin = ax7.twinx()
    ax7_twin.plot(df_example["time"] / 60, df_example["Speed"], label="Speed (km/h)", color="coral", alpha=0.8)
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
    print(f"   ✅ 保存: {outpath}")

# ============================================================
# 2. PPG_FieldStudy 可视化
# ============================================================
def visualize_ppg():
    """PPG_FieldStudy 可视化方案"""
    print("📊 生成 PPG_FieldStudy 可视化...")

    subjects = sorted([d for d in os.listdir(PPG_DIR) if d.startswith("S")])

    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    # 用第一个受试者做示范
    subj = subjects[0]
    h5_path = os.path.join(PPG_DIR, subj, f"{subj}_RespiBAN.h5")
    act_path = os.path.join(PPG_DIR, subj, f"{subj}_activity.csv")

    with h5py.File(h5_path, "r") as f:
        # 递归收集所有 dataset 路径
        def collect_datasets(name, obj):
            if isinstance(obj, h5py.Dataset):
                ds_list.append((name, obj))

        ds_list = []
        f.visititems(collect_datasets)
        keys = [name for name, _ in ds_list]
        print(f"   H5 keys for {subj}: {len(keys)} datasets, top-level: {list(f.keys())}")

        # 辅助函数：按路径获取 dataset
        def get_ds(path):
            for name, obj in ds_list:
                if name == path:
                    return obj
            return None

        # (1) 找一个合适的信号展示
        ax1 = fig.add_subplot(gs[0, 0])
        sig_key = None
        for candidate in ["raw/channel_1", "raw/channel_2", "digital/digital_1"]:
            ds = get_ds(candidate)
            if ds is not None:
                sig_key = candidate
                break
        if sig_key is None:
            sig_key = keys[0]  # fallback

        ds = get_ds(sig_key)
        signal = ds[:]
        if signal.ndim > 1:
            signal = signal.flatten()
        n_show = min(5000, len(signal))
        ax1.plot(np.arange(n_show), signal[:n_show], linewidth=0.5, color="steelblue")
        ax1.set_xlabel("Sample")
        ax1.set_ylabel("Amplitude")
        ax1.set_title(f"{subj}: {sig_key} (first {n_show} samples)")

        # (2) 另一个通道对比
        ax2 = fig.add_subplot(gs[0, 1])
        sig_key2 = None
        for candidate in ["raw/channel_3", "raw/channel_4", "raw/channel_5"]:
            ds2 = get_ds(candidate)
            if ds2 is not None:
                sig_key2 = candidate
                break
        if sig_key2 is None and len(keys) > 1:
            sig_key2 = keys[1]

        if sig_key2:
            ds2 = get_ds(sig_key2)
            signal2 = ds2[:]
            if signal2.ndim > 1:
                signal2 = signal2.flatten()
            n_show2 = min(5000, len(signal2))
            ax2.plot(np.arange(n_show2), signal2[:n_show2], linewidth=0.5, color="coral")
            ax2.set_xlabel("Sample")
            ax2.set_ylabel("Amplitude")
            ax2.set_title(f"{subj}: {sig_key2}")

        # (3) 活动标签时间线 - 自定义解析 # 注释格式
        ax3 = fig.add_subplot(gs[1, 0])
        with open(act_path, 'r') as fh:
            act_lines = [line.strip().lstrip('#').strip() for line in fh if line.strip() and ',' in line]
        # 第一行是 SUBJECT_ID 信息，跳过
        data_lines = [l for l in act_lines if not l.startswith('SUBJECT_ID')]
        if data_lines:
            act_names = []
            start_samples = []
            for dl in data_lines:
                parts = dl.split(',')
                act_names.append(parts[0].strip())
                start_samples.append(int(parts[1].strip()))

            first_ds_obj = get_ds(list(ds_list)[0][0]) if ds_list else None
            total_len = first_ds_obj.shape[0] if first_ds_obj else start_samples[-1] + 1000
            starts = np.array(start_samples)
            durations = np.diff(starts, append=total_len)
            colors = plt.cm.tab20(np.linspace(0, 1, len(act_names)))
            y_pos = range(len(act_names))
            ax3.barh(y_pos, durations, left=starts, color=colors, edgecolor="white", height=0.6)
            ax3.set_yticks(y_pos)
            ax3.set_yticklabels(act_names, fontsize=7)
            ax3.set_xlabel("Sample index")
            ax3.set_title(f"{subj}: Activity Timeline")
        else:
            ax3.text(0.5, 0.5, "No activity data", transform=ax3.transAxes, ha="center")
            ax3.set_title(f"{subj}: Activity Labels")

        # (4) 各受试者 H5 信号时长对比
        ax4 = fig.add_subplot(gs[1, 1])
        durations = []
        subj_labels = []
        for s in subjects:
            hp = os.path.join(PPG_DIR, s, f"{s}_RespiBAN.h5")
            if os.path.exists(hp):
                with h5py.File(hp, "r") as ff:
                    # 递归找第一个 dataset
                    first_ds = None
                    def find_first(name, obj):
                        nonlocal first_ds
                        if first_ds is None and isinstance(obj, h5py.Dataset):
                            first_ds = obj
                    ff.visititems(find_first)
                    if first_ds is not None:
                        dur = first_ds.shape[0]
                        durations.append(dur)
                        subj_labels.append(s)
        ax4.bar(subj_labels, durations, color="steelblue", edgecolor="white")
        ax4.set_xlabel("Subject")
        ax4.set_ylabel("Signal Length (samples)")
        ax4.set_title("Signal Duration per Subject")
        ax4.tick_params(axis="x", rotation=45)

    fig.suptitle("PPG_FieldStudy Dataset Overview", fontsize=14, fontweight="bold", y=1.01)
    outpath = os.path.join(OUTPUT_DIR, "ppg_fieldstudy_overview.png")
    fig.savefig(outpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"   ✅ 保存: {outpath}")

# ============================================================
# 3. PAMAP2 可视化
# ============================================================
def visualize_pamap2():
    """PAMAP2 可视化方案"""
    print("📊 生成 PAMAP2 可视化...")

    PAMAP2_COLS = [
        "timestamp", "activityID", "heart_rate",
        "hand_temp", "hand_acc16_x", "hand_acc16_y", "hand_acc16_z",
        "hand_acc6_x", "hand_acc6_y", "hand_acc6_z",
        "hand_gyro_x", "hand_gyro_y", "hand_gyro_z",
        "hand_mag_x", "hand_mag_y", "hand_mag_z",
        "hand_ori_x", "hand_ori_y", "hand_ori_z", "hand_ori_w",
        "chest_temp", "chest_acc16_x", "chest_acc16_y", "chest_acc16_z",
        "chest_acc6_x", "chest_acc6_y", "chest_acc6_z",
        "chest_gyro_x", "chest_gyro_y", "chest_gyro_z",
        "chest_mag_x", "chest_mag_y", "chest_mag_z",
        "chest_ori_x", "chest_ori_y", "chest_ori_z", "chest_ori_w",
        "ankle_temp", "ankle_acc16_x", "ankle_acc16_y", "ankle_acc16_z",
        "ankle_acc6_x", "ankle_acc6_y", "ankle_acc6_z",
        "ankle_gyro_x", "ankle_gyro_y", "ankle_gyro_z",
        "ankle_mag_x", "ankle_mag_y", "ankle_mag_z",
        "ankle_ori_x", "ankle_ori_y", "ankle_ori_z", "ankle_ori_w",
    ]

    ACTIVITY_LABELS = {
        0: "transient", 1: "lying", 2: "sitting", 3: "standing",
        4: "walking", 5: "running", 6: "cycling", 7: "Nordic walking",
        9: "watching TV", 10: "computer work", 11: "car driving",
        12: "ascending stairs", 13: "descending stairs",
        16: "vacuum cleaning", 17: "ironing", 18: "folding laundry",
        19: "house cleaning", 20: "playing soccer", 24: "rope jumping",
    }

    protocol_dir = os.path.join(PAMAP2_DIR, "Protocol")
    dat_files = sorted([f for f in os.listdir(protocol_dir) if f.endswith(".dat")])

    if not dat_files:
        print("   ⚠️ PAMAP2 Protocol 目录无 .dat 文件")
        return

    # 用第一个受试者做示范
    dat_file = dat_files[0]
    fpath = os.path.join(protocol_dir, dat_file)
    df = pd.read_csv(fpath, sep=r"\s+", header=None)
    n_cols = min(len(PAMAP2_COLS), df.shape[1])
    df.columns = PAMAP2_COLS[:n_cols]

    fig = plt.figure(figsize=(18, 14))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.3)

    # (1) 活动分布
    ax1 = fig.add_subplot(gs[0, 0])
    act_counts = df["activityID"].value_counts().sort_index()
    labels = [f"{k}\n{ACTIVITY_LABELS.get(k, '?')}" for k in act_counts.index]
    ax1.bar(range(len(act_counts)), act_counts.values, color=plt.cm.tab20(np.linspace(0, 1, len(act_counts))))
    ax1.set_xticks(range(len(act_counts)))
    ax1.set_xticklabels(labels, fontsize=6, rotation=45)
    ax1.set_ylabel("Count")
    ax1.set_title(f"{dat_file}: Activity Distribution")

    # (2) HR 随时间变化
    ax2 = fig.add_subplot(gs[0, 1:])
    hr = df["heart_rate"].replace(0, np.nan)
    ax2.plot(df["timestamp"], hr, linewidth=0.5, color="coral", alpha=0.8)
    ax2.set_xlabel("Timestamp (s)")
    ax2.set_ylabel("HR (bpm)")
    ax2.set_title(f"{dat_file}: Heart Rate Over Time")

    # (3) 胸部加速度 (3 轴)
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(df["timestamp"], df["chest_acc16_x"], linewidth=0.3, alpha=0.7, label="X")
    ax3.plot(df["timestamp"], df["chest_acc16_y"], linewidth=0.3, alpha=0.7, label="Y")
    ax3.plot(df["timestamp"], df["chest_acc16_z"], linewidth=0.3, alpha=0.7, label="Z")
    ax3.set_xlabel("Timestamp (s)")
    ax3.set_ylabel("Acceleration (g)")
    ax3.set_title("Chest IMU: Acc 16g")
    ax3.legend(fontsize=7)

    # (4) 胸部陀螺仪
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(df["timestamp"], df["chest_gyro_x"], linewidth=0.3, alpha=0.7, label="X")
    ax4.plot(df["timestamp"], df["chest_gyro_y"], linewidth=0.3, alpha=0.7, label="Y")
    ax4.plot(df["timestamp"], df["chest_gyro_z"], linewidth=0.3, alpha=0.7, label="Z")
    ax4.set_xlabel("Timestamp (s)")
    ax4.set_ylabel("Gyro (deg/s)")
    ax4.set_title("Chest IMU: Gyroscope")
    ax4.legend(fontsize=7)

    # (5) 踝部加速度
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.plot(df["timestamp"], df["ankle_acc16_x"], linewidth=0.3, alpha=0.7, label="X")
    ax5.plot(df["timestamp"], df["ankle_acc16_y"], linewidth=0.3, alpha=0.7, label="Y")
    ax5.plot(df["timestamp"], df["ankle_acc16_z"], linewidth=0.3, alpha=0.7, label="Z")
    ax5.set_xlabel("Timestamp (s)")
    ax5.set_ylabel("Acceleration (g)")
    ax5.set_title("Ankle IMU: Acc 16g")
    ax5.legend(fontsize=7)

    # (6) 不同活动的 HR 分布（箱线图）
    ax6 = fig.add_subplot(gs[2, 0])
    hr_by_act = {}
    for act_id in act_counts.index[:8]:  # 只取前 8 种活动
        hr_vals = df.loc[df["activityID"] == act_id, "heart_rate"].replace(0, np.nan).dropna()
        if len(hr_vals) > 0:
            hr_by_act[ACTIVITY_LABELS.get(act_id, str(act_id))] = hr_vals
    if hr_by_act:
        ax6.boxplot(hr_by_act.values(), labels=hr_by_act.keys(), vert=True)
        ax6.set_ylabel("HR (bpm)")
        ax6.set_title("HR by Activity")
        ax6.tick_params(axis="x", rotation=45, labelsize=7)

    # (7) 不同活动的时间占比
    ax7 = fig.add_subplot(gs[2, 1])
    time_per_act = df["activityID"].value_counts().sort_index()
    top_acts = time_per_act.nlargest(10)
    labels_top = [ACTIVITY_LABELS.get(k, str(k)) for k in top_acts.index]
    ax7.pie(top_acts.values, labels=labels_top, autopct="%1.1f%%",
            colors=plt.cm.tab10(np.linspace(0, 1, len(top_acts))),
            textprops={"fontsize": 7})
    ax7.set_title("Top 10 Activities (Time %)")

    # (8) 加速度幅值对比（胸部 vs 踝部）
    ax8 = fig.add_subplot(gs[2, 2])
    chest_acc_mag = np.sqrt(df["chest_acc16_x"]**2 + df["chest_acc16_y"]**2 + df["chest_acc16_z"]**2)
    ankle_acc_mag = np.sqrt(df["ankle_acc16_x"]**2 + df["ankle_acc16_y"]**2 + df["ankle_acc16_z"]**2)
    ax8.hist(chest_acc_mag.clip(0, 3), bins=50, alpha=0.5, label="Chest", color="steelblue", density=True)
    ax8.hist(ankle_acc_mag.clip(0, 3), bins=50, alpha=0.5, label="Ankle", color="coral", density=True)
    ax8.set_xlabel("Acceleration Magnitude (g)")
    ax8.set_ylabel("Density")
    ax8.set_title("Acc Magnitude: Chest vs Ankle")
    ax8.legend(fontsize=8)

    fig.suptitle(f"PAMAP2 Dataset Overview ({dat_file})", fontsize=14, fontweight="bold", y=1.01)
    outpath = os.path.join(OUTPUT_DIR, "pamap2_overview.png")
    fig.savefig(outpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"   ✅ 保存: {outpath}")

# ============================================================
# 4. 各数据源如何可视化 — 方案总结图
# ============================================================
def visualize_summary():
    """生成可视化方案总结图"""
    print("📊 生成可视化方案总结...")

    fig, axes = plt.subplots(3, 1, figsize=(10, 12))

    # Treadmill 可视化方案
    ax0 = axes[0]
    ax0.axis("off")
    treadmill_methods = [
        "1. 受试者画像分布: 直方图 (Age, BMI) + 饼图 (Sex)",
        "2. HR vs Speed 散点图: 观察线性相关性",
        "3. VO₂ vs HR 散点图: 金标准关系",
        "4. 单受试者轨迹: HR + Speed 双 Y 轴时间序列",
        "5. Speed 分布: 柱状图看各速度级的时间占比",
        "6. 分 Speed 的 HR 分布: 箱线图",
        "7. 阶段划分图: 标出 Rest/Transition/Exercise",
    ]
    ax0.text(0.5, 0.5, "Treadmill\n\n" + "\n".join(treadmill_methods),
             transform=ax0.transAxes, ha="center", va="center",
             fontsize=10, family="monospace",
             bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.3))

    # PPG_FieldStudy 可视化方案
    ax1 = axes[1]
    ax1.axis("off")
    ppg_methods = [
        "1. PPG/ECG 原始信号: 时间序列折线图 (片段)",
        "2. ACC 加速度信号: 3 轴叠加折线图",
        "3. 活动标签时间线: 水平柱状图 (Gantt 风格)",
        "4. 各受试者信号时长对比: 柱状图",
        "5. HRV 特征: 时域/频域指标对比图",
        "6. 不同活动下的 PPG 频谱: 子图对比",
    ]
    ax1.text(0.5, 0.5, "PPG_FieldStudy\n\n" + "\n".join(ppg_methods),
             transform=ax1.transAxes, ha="center", va="center",
             fontsize=10, family="monospace",
             bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.3))

    # PAMAP2 可视化方案
    ax2 = axes[2]
    ax2.axis("off")
    pamap2_methods = [
        "1. 活动分布: 柱状图 (各活动样本数)",
        "2. HR 全程时间序列: 按活动着色",
        "3. IMU 信号: 3 轴 acc/gyro 叠加图 (胸/腕/踝)",
        "4. 不同活动的 HR 箱线图: 对比活动强度",
        "5. 加速度幅值直方图: 胸部 vs 踝部",
        "6. 活动间转移: 混淆矩阵/迁移图",
    ]
    ax2.text(0.5, 0.5, "PAMAP2\n\n" + "\n".join(pamap2_methods),
             transform=ax2.transAxes, ha="center", va="center",
             fontsize=10, family="monospace",
             bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.3))

    for i, title in enumerate(["Treadmill", "PPG_FieldStudy", "PAMAP2"]):
        axes[i].set_title(f"{title} — 可视化方案", fontsize=13, fontweight="bold", loc="left")

    fig.suptitle("HR2MET 数据可视化方案总览", fontsize=15, fontweight="bold", y=1.01)
    outpath = os.path.join(OUTPUT_DIR, "visualization_plan.png")
    fig.savefig(outpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"   ✅ 保存: {outpath}")

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  HR2MET 数据可视化")
    print("=" * 60)
    print(f"  输出目录: {OUTPUT_DIR}")

    try:
        visualize_treadmill()
    except Exception as e:
        print(f"   ⚠️ Treadmill 可视化失败: {e}")

    try:
        visualize_ppg()
    except Exception as e:
        print(f"   ⚠️ PPG_FieldStudy 可视化失败: {e}")

    try:
        visualize_pamap2()
    except Exception as e:
        print(f"   ⚠️ PAMAP2 可视化失败: {e}")

    try:
        visualize_summary()
    except Exception as e:
        print(f"   ⚠️ 方案总结失败: {e}")

    print(f"\n✅ 可视化完成。图片保存至: {OUTPUT_DIR}")
