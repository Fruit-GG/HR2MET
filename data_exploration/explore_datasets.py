"""
HR2MET 数据探索脚本（v2 — 使用 data_loader 模块）
=================================================
功能：统计三个数据源的形状、特征列表。
所有加载逻辑委托给 data_loader.py，此脚本仅负责汇总和打印。
"""

import os
import sys
import numpy as np
import pandas as pd

# 导入我们的数据加载模块
from data_loader import (
    load_treadmill_subjects,
    load_treadmill_measures,
    load_treadmill_single_test,
    list_ppg_subjects,
    load_ppg_subject,
    load_ppg_questionnaire,
    list_pamap2_subjects,
    load_pamap2_subject,
)


def print_section(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


# ============================================================
# 1. Treadmill 数据集
# ============================================================
print_section("1. Treadmill 数据集")

print("\n📄 subject-info.csv （通过 load_treadmill_subjects()）")
df_subj = load_treadmill_subjects()
print(f"   形状: {df_subj.shape[0]} 行 × {df_subj.shape[1]} 列")
print(f"   特征: {list(df_subj.columns)}")
print(f"   数据类型:\n{df_subj.dtypes.to_string()}")
print(f"\n   统计摘要:")
print(df_subj.describe().to_string())

print(f"\n📄 test_measure.csv （通过 load_treadmill_measures()）")
df_meas = load_treadmill_measures()
print(f"   形状: {df_meas.shape[0]:,} 行 × {df_meas.shape[1]} 列")
print(f"   特征: {list(df_meas.columns)}")
print(f"   前 5 行:\n{df_meas.head().to_string()}")

# 缺失统计
hr_nan = df_meas["HR"].isna().sum()
vo2_nan = df_meas["VO2"].isna().sum()
print(f"\n   HR 缺失: {hr_nan:,} ({100*hr_nan/len(df_meas):.2f}%)")
print(f"   VO2 缺失: {vo2_nan:,} ({100*vo2_nan/len(df_meas):.2f}%)")
print(f"   HR 范围: [{df_meas['HR'].min():.0f}, {df_meas['HR'].max():.0f}] bpm")
print(f"   Speed 范围: [{df_meas['Speed'].min():.0f}, {df_meas['Speed'].max():.0f}] km/h")
print(f"   VO2 范围: [{df_meas['VO2'].min():.0f}, {df_meas['VO2'].max():.0f}] mL/min")

# 唯一值统计
print(f"\n   唯一受试者 (ID): {df_meas['ID'].nunique()}")
print(f"   唯一测试段 (ID_test): {df_meas['ID_test'].nunique()}")
print(f"   subject-info 中受试者数: {df_subj['ID'].nunique()}")

# 单次测试示例
print(f"\n📄 单次测试示例: load_treadmill_single_test('2_1')")
example = load_treadmill_single_test("2_1")
print(f"   受试者信息: {example['subject_info']}")
print(f"   测量数据形状: {example['measures'].shape}")
print(f"   MET_true 范围: [{example['measures']['MET_true'].min():.2f}, "
      f"{example['measures']['MET_true'].max():.2f}]")


# ============================================================
# 2. PPG_FieldStudy 数据集
# ============================================================
print_section("2. PPG_FieldStudy 数据集")

subjects = list_ppg_subjects()
print(f"\n   共 {len(subjects)} 名受试者: {', '.join(subjects)}")

# 展示 S1 的完整数据
print(f"\n📄 以 S1 为例 — load_ppg_subject('S1')")
s1 = load_ppg_subject("S1")
print(f"   {s1['summary']}")

# 展示问卷键（全部受试者）
print(f"\n📄 问卷键汇总 (所有受试者):")
all_quest_keys = set()
for sid in subjects:
    try:
        q = load_ppg_questionnaire(sid)
        all_quest_keys.update(q.keys())
    except Exception:
        pass
print(f"   {sorted(all_quest_keys)}")

# 活动标签示例
print(f"\n📄 活动标签示例 (S1):")
print(s1["activity_labels"].to_string())

# 信号概要
sig = s1["signals"]
print(f"\n📄 H5 信号概要:")
print(f"   采样率: {sig['sampling_rate_hz']} Hz")
print(f"   总采样点: {sig['total_samples']:,}")
print(f"   时长: {sig['total_samples']/sig['sampling_rate_hz']:.0f} 秒 "
      f"({sig['total_samples']/sig['sampling_rate_hz']/60:.1f} 分钟)")
print(f"   通道:")
for ch_name, info in sig["channel_info"].items():
    arr = sig["raw"][ch_name]
    print(f"     {ch_name}: {info.get('desc','?')}, "
          f"范围=[{arr.min():.2f}, {arr.max():.2f}], "
          f"shape={arr.shape}")


# ============================================================
# 3. PAMAP2 数据集
# ============================================================
print_section("3. PAMAP2 数据集")

for dir_label in ["Protocol", "Optional"]:
    subj_ids = list_pamap2_subjects(dir_label)
    if not subj_ids:
        continue
    print(f"\n📁 {dir_label}/ ({len(subj_ids)} 名受试者: {subj_ids})")

    for sid in subj_ids:
        data = load_pamap2_subject(sid, dir_label)
        df = data["data"]
        hr = data["hr_summary"]
        print(f"   subject{sid}: {data['total_rows']:,} 行 × {df.shape[1]} 列, "
              f"HR=[{hr['min_bpm']:.0f},{hr['max_bpm']:.0f}] bpm "
              f"(有效 {hr['valid_ratio']:.1%})")
        # 活动分布（紧凑格式）
        act_strs = []
        for _, row in data["activity_summary"].iterrows():
            act_strs.append(f"{row['activity_name']}({row['activity_id']}):{row['count']}")
        print(f"          活动: {', '.join(act_strs)}")


# ============================================================
# 汇总
# ============================================================
print_section("数据源汇总")

# 统计
n_treadmill_subj = df_subj["ID"].nunique()
n_treadmill_tests = df_subj["ID_test"].nunique()
n_treadmill_rows = len(df_meas)

n_ppg_subj = len(subjects)
# 所有 PPG H5 通道
ppg_channels = set()
for sid in subjects[:1]:
    s = load_ppg_subject(sid)
    ppg_channels = set(s["signals"]["channel_info"].keys())

n_pamap2_protocol = len(list_pamap2_subjects("Protocol"))
n_pamap2_optional = len(list_pamap2_subjects("Optional"))
pamap2_all_activities = set()
for sid in list_pamap2_subjects("Protocol") + list_pamap2_subjects("Optional"):
    try:
        d = load_pamap2_subject(sid,
            "Protocol" if sid in list_pamap2_subjects("Protocol") else "Optional")
        pamap2_all_activities.update(d["activity_summary"]["activity_name"].values)
    except Exception:
        pass

print(f"""
┌─────────────────┬──────────┬──────────────────────────────────────┐
│ 数据源           │ 规模      │ 核心特征                              │
├─────────────────┼──────────┼──────────────────────────────────────┤
│ Treadmill        │ {n_treadmill_subj} 人    │ HR, Speed, VO₂, VCO₂, RR, VE,      │
│                  │ {n_treadmill_tests} 测试段 │ Age, Weight, Height, BMI, Sex       │
│                  │ {n_treadmill_rows:,} 行  │                                      │
├─────────────────┼──────────┼──────────────────────────────────────┤
│ PPG_FieldStudy   │ {n_ppg_subj} 人     │ {len(ppg_channels)} 通道: {', '.join(sorted(ppg_channels))} │
│                  │          │ 活动标签, 个体问卷                    │
├─────────────────┼──────────┼──────────────────────────────────────┤
│ PAMAP2           │ {n_pamap2_protocol}+{n_pamap2_optional} 人   │ HR, 3×IMU (acc/gyro/mag/ori),      │
│                  │          │ {len(pamap2_all_activities)} 种活动标签                        │
└─────────────────┴──────────┴──────────────────────────────────────┘
""")

print("✅ 数据探索完成。")
print("   加载函数见 data_loader.py")
print("   可视化脚本: python data_exploration/visualize_datasets.py")
