# HR2MET 数据探索脚本
# 功能：统计三个数据源的形状、特征列表，并给出可视化方案

import os
import sys
import numpy as np
import pandas as pd
import h5py

# ============================================================
# 路径配置
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRA_DATA = os.path.join(BASE_DIR, "extra_data")
TREADMILL_DIR = os.path.join(EXTRA_DATA, "Treadmill")
PPG_DIR = os.path.join(EXTRA_DATA, "PPG_FieldStudy")
PAMAP2_DIR = os.path.join(EXTRA_DATA, "PAMAP2_Dataset")

def print_section(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

# ============================================================
# 1. Treadmill 数据集
# ============================================================
print_section("1. Treadmill 数据集")

# --- subject-info ---
subj_path = os.path.join(TREADMILL_DIR, "subject-info.csv")
df_subj = pd.read_csv(subj_path)
print(f"\n📄 subject-info.csv")
print(f"   形状: {df_subj.shape[0]} 行 × {df_subj.shape[1]} 列")
print(f"   特征: {list(df_subj.columns)}")
print(f"   数据类型:\n{df_subj.dtypes.to_string()}")
print(f"\n   统计摘要:")
print(df_subj.describe().to_string())

# --- test_measure ---
meas_path = os.path.join(TREADMILL_DIR, "test_measure.csv")
# 只读前几行看结构，然后分块统计
df_meas_sample = pd.read_csv(meas_path, nrows=5)
print(f"\n📄 test_measure.csv")
print(f"   特征: {list(df_meas_sample.columns)}")
print(f"   前 5 行:\n{df_meas_sample.to_string()}")

# 分块统计行数和基本统计量
n_total = 0
n_nan_hr = 0
n_nan_vo2 = 0
chunk_size = 50000
hr_vals = []
speed_vals = []
vo2_vals = []

for chunk in pd.read_csv(meas_path, chunksize=chunk_size):
    n_total += len(chunk)
    n_nan_hr += chunk["HR"].isna().sum()
    n_nan_vo2 += chunk["VO2"].isna().sum()
    hr_vals.append(chunk["HR"].dropna().agg(["min", "max", "mean"]))
    speed_vals.append(chunk["Speed"].dropna().agg(["min", "max", "mean"]))
    vo2_vals.append(chunk["VO2"].dropna().agg(["min", "max", "mean"]))

hr_summary = pd.DataFrame(hr_vals).agg(["min", "max", "mean"])
speed_summary = pd.DataFrame(speed_vals).agg(["min", "max", "mean"])
vo2_summary = pd.DataFrame(vo2_vals).agg(["min", "max", "mean"])

print(f"\n   总行数: {n_total:,}")
print(f"   HR 缺失: {n_nan_hr:,} ({100*n_nan_hr/n_total:.2f}%)")
print(f"   VO2 缺失: {n_nan_vo2:,} ({100*n_nan_vo2/n_total:.2f}%)")
print(f"   HR 范围: [{hr_summary.loc['min','min']:.1f}, {hr_summary.loc['max','max']:.1f}] bpm")
speed_min = speed_summary.loc['min'].min()
speed_max = speed_summary.loc['max'].max()
print(f"   Speed 范围: [{speed_min:.1f}, {speed_max:.1f}] km/h")
print(f"   VO2 范围: [{vo2_summary.loc['min','min']:.1f}, {vo2_summary.loc['max','max']:.1f}] mL/min")

# 唯一 subject / ID_test 数量
unique_ids = set()
unique_id_tests = set()
for chunk in pd.read_csv(meas_path, chunksize=chunk_size, usecols=["ID", "ID_test"]):
    unique_ids.update(chunk["ID"].unique())
    unique_id_tests.update(chunk["ID_test"].unique())

print(f"\n   唯一受试者 (ID): {len(unique_ids)}")
print(f"   唯一测试段 (ID_test): {len(unique_id_tests)}")
print(f"   subject-info 中受试者数: {df_subj['ID'].nunique()}")

# ============================================================
# 2. PPG_FieldStudy 数据集
# ============================================================
print_section("2. PPG_FieldStudy 数据集")

subjects = sorted([d for d in os.listdir(PPG_DIR) if d.startswith("S")])
print(f"\n   共 {len(subjects)} 名受试者: {', '.join(subjects)}")

# 遍历所有受试者
all_activity_cols = set()
all_quest_cols = set()
h5_shapes = {}
h5_keys_set = set()

for subj in subjects:
    subj_dir = os.path.join(PPG_DIR, subj)

    # activity.csv (所有行以 # 开头，格式: # ACTIVITY, START_SAMPLE)
    act_path = os.path.join(subj_dir, f"{subj}_activity.csv")
    if os.path.exists(act_path):
        with open(act_path, 'r') as fh:
            lines = [line.strip().lstrip('#').strip() for line in fh if line.strip()]
        if lines:
            # 第一行可能是 SUBJECT_ID 元信息
            data_lines = [l for l in lines if ',' in l and not l.startswith('SUBJECT_ID')]
            all_activity_cols.update(['activity', 'start_sample'])

    # quest.csv (所有行以 # 开头，格式: # KEY, VALUE)
    quest_path = os.path.join(subj_dir, f"{subj}_quest.csv")
    if os.path.exists(quest_path):
        with open(quest_path, 'r') as fh:
            qlines = [line.strip().lstrip('#').strip() for line in fh if line.strip()]
        for ql in qlines:
            if ',' in ql:
                key = ql.split(',')[0].strip()
                all_quest_cols.add(key)

    # RespiBAN.h5 - 递归遍历 HDF5 Groups/Datasets
    h5_path = os.path.join(subj_dir, f"{subj}_RespiBAN.h5")
    if os.path.exists(h5_path):
        with h5py.File(h5_path, "r") as f:
            def walk_h5(name, obj):
                if isinstance(obj, h5py.Dataset):
                    h5_keys_set.add(name)
                    h5_shapes[f"{subj}/{name}"] = (obj.shape, obj.dtype)
            f.visititems(walk_h5)

# 展示 S1 详细内容
print(f"\n📄 活动标签 (*_activity.csv) — 以 S1 为例:")
with open(os.path.join(PPG_DIR, "S1", "S1_activity.csv"), 'r') as fh:
    act_lines = [line.strip() for line in fh if line.strip()]
for al in act_lines:
    print(f"   {al}")
print(f"\n   所有 activity.csv 解析出的列: {all_activity_cols}")

print(f"\n📄 问卷 (*_quest.csv) — 以 S1 为例:")
with open(os.path.join(PPG_DIR, "S1", "S1_quest.csv"), 'r') as fh:
    q_lines = [line.strip() for line in fh if line.strip()]
for ql in q_lines:
    print(f"   {ql}")
print(f"\n   所有 quest.csv 的键: {sorted(all_quest_cols)}")

print(f"\n📄 RespiBAN.h5 信号 — HDF5 内部结构:")
# 展示 H5 内容（递归遍历 Groups）
sample_h5 = os.path.join(PPG_DIR, subjects[0], f"{subjects[0]}_RespiBAN.h5")
with h5py.File(sample_h5, "r") as f:
    print(f"\n   文件: {subjects[0]}_RespiBAN.h5")
    def print_h5_structure(name, obj, indent=0):
        prefix = "   " + "│  " * indent
        if isinstance(obj, h5py.Dataset):
            print(f"{prefix}├─ {name.split('/')[-1]}: shape={obj.shape}, dtype={obj.dtype}")
        elif isinstance(obj, h5py.Group):
            print(f"{prefix}├─ {name.split('/')[-1]}/  (Group)")
    f.visititems(lambda name, obj: print_h5_structure(name, obj, indent=name.count('/')))

# 汇总所有 H5 文件形状
print(f"\n   H5 信号汇总 (所有受试者):")
h5_summary = {}
for key_path, (shape, dtype) in sorted(h5_shapes.items()):
    subj, key = key_path.split("/", 1)
    if key not in h5_summary:
        h5_summary[key] = []
    h5_summary[key].append((subj, shape, dtype))

for key, entries in sorted(h5_summary.items()):
    shapes = [e[1] for e in entries]
    dtypes = set(str(e[2]) for e in entries)
    sample_shape = shapes[0]
    n_subjs = len(entries)
    print(f"   {key}: {n_subjs} 受试者, 典型 shape={sample_shape}, dtype={dtypes}")

# ============================================================
# 3. PAMAP2 数据集
# ============================================================
print_section("3. PAMAP2 数据集")

# PAMAP2 列名（根据官方文档）
PAMAP2_COLS = [
    "timestamp", "activityID", "heart_rate",
    # IMU hand: temp, acc16g_x,y,z, acc6g_x,y,z, gyro_x,y,z, mag_x,y,z, orientation_x,y,z,w
    "hand_temp", "hand_acc16_x", "hand_acc16_y", "hand_acc16_z",
    "hand_acc6_x", "hand_acc6_y", "hand_acc6_z",
    "hand_gyro_x", "hand_gyro_y", "hand_gyro_z",
    "hand_mag_x", "hand_mag_y", "hand_mag_z",
    "hand_ori_x", "hand_ori_y", "hand_ori_z", "hand_ori_w",
    # IMU chest
    "chest_temp", "chest_acc16_x", "chest_acc16_y", "chest_acc16_z",
    "chest_acc6_x", "chest_acc6_y", "chest_acc6_z",
    "chest_gyro_x", "chest_gyro_y", "chest_gyro_z",
    "chest_mag_x", "chest_mag_y", "chest_mag_z",
    "chest_ori_x", "chest_ori_y", "chest_ori_z", "chest_ori_w",
    # IMU ankle
    "ankle_temp", "ankle_acc16_x", "ankle_acc16_y", "ankle_acc16_z",
    "ankle_acc6_x", "ankle_acc6_y", "ankle_acc6_z",
    "ankle_gyro_x", "ankle_gyro_y", "ankle_gyro_z",
    "ankle_mag_x", "ankle_mag_y", "ankle_mag_z",
    "ankle_ori_x", "ankle_ori_y", "ankle_ori_z", "ankle_ori_w",
]

# 活动标签映射
ACTIVITY_LABELS = {
    0: "transient",
    1: "lying",
    2: "sitting",
    3: "standing",
    4: "walking",
    5: "running",
    6: "cycling",
    7: "Nordic walking",
    9: "watching TV",
    10: "computer work",
    11: "car driving",
    12: "ascending stairs",
    13: "descending stairs",
    16: "vacuum cleaning",
    17: "ironing",
    18: "folding laundry",
    19: "house cleaning",
    20: "playing soccer",
    24: "rope jumping",
}

# Protocol 目录
protocol_dir = os.path.join(PAMAP2_DIR, "Protocol")
optional_dir = os.path.join(PAMAP2_DIR, "Optional")

for dir_label, data_dir in [("Protocol", protocol_dir), ("Optional", optional_dir)]:
    if not os.path.exists(data_dir):
        continue
    dat_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".dat")])
    print(f"\n📁 {dir_label}/ ({len(dat_files)} 个 .dat 文件)")

    for dat_file in dat_files:
        fpath = os.path.join(data_dir, dat_file)
        df = pd.read_csv(fpath, sep=r"\s+", header=None, names=PAMAP2_COLS[:54])  # 按实际列数
        n_rows, n_cols_actual = df.shape

        # 活动分布
        act_counts = df["activityID"].value_counts().sort_index()
        act_labels_str = ", ".join(
            f"{ACTIVITY_LABELS.get(k, '?')}({k}):{v}"
            for k, v in act_counts.items()
        )

        # HR 统计
        hr = df["heart_rate"].replace(0, np.nan).dropna()
        hr_info = f"HR 有效={len(hr)}/{n_rows}, HR=[{hr.min():.0f},{hr.max():.0f}] bpm" if len(hr) > 0 else "HR 无数据"

        print(f"   {dat_file}: {n_rows:,} 行 × {n_cols_actual} 列, {hr_info}, 活动: {act_labels_str}")

# ============================================================
# 汇总
# ============================================================
print_section("数据源汇总")

print(f"""
┌─────────────────┬──────────┬──────────────────────────────────────┐
│ 数据源           │ 规模      │ 核心特征                              │
├─────────────────┼──────────┼──────────────────────────────────────┤
│ Treadmill        │ 992 人   │ HR, Speed, VO₂, VCO₂, RR, VE,      │
│                  │ 575K 行  │ Age, Weight, Height, BMI, Sex       │
├─────────────────┼──────────┼──────────────────────────────────────┤
│ PPG_FieldStudy   │ 15 人    │ 多通道 PPG/ECG/ACC (HDF5),         │
│                  │          │ 活动标签, 个体问卷                    │
├─────────────────┼──────────┼──────────────────────────────────────┤
│ PAMAP2           │ 9+5 人   │ HR, 3×IMU (acc/gyro/mag/ori),      │
│                  │          │ 18 种活动标签                        │
└─────────────────┴──────────┴──────────────────────────────────────┘
""")

print("✅ 数据探索完成。运行 visualize_datasets.py 查看可视化方案。\n")
