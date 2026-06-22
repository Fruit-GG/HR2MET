"""
HR2MET 数据加载模块
====================
为三个数据源提供清晰的、模块化的加载函数。
每个数据源都有独立的加载函数，返回结构清晰的 dict 或 DataFrame。

数据源:
  1. Treadmill    — CSV 表格数据（跑步机测试）
  2. PPG_FieldStudy — HDF5 生理信号 + CSV 活动标签/问卷
  3. PAMAP2       — 空格分隔的 .dat 文件（IMU + HR）
"""

import os
import numpy as np
import pandas as pd
import h5py
import pickle
from pathlib import Path
from collections import OrderedDict

# ============================================================
# 路径配置
# ============================================================
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRA_DATA = os.path.join(_BASE_DIR, "extra_data")
TREADMILL_DIR = os.path.join(EXTRA_DATA, "Treadmill")
PPG_DIR = os.path.join(EXTRA_DATA, "PPG_FieldStudy")
PAMAP2_DIR = os.path.join(EXTRA_DATA, "PAMAP2_Dataset")


# ============================================================
# 1. Treadmill 数据集加载
# ============================================================
def check_treadmill_quality():
    """
    Treadmill 数据质量检查，打印完整报告。
    """
    print("=" * 60)
    print("  Treadmill 数据质量检查")
    print("=" * 60)

    subj = pd.read_csv(f"{TREADMILL_DIR}/subject-info.csv")
    meas = pd.read_csv(f"{TREADMILL_DIR}/test_measure.csv")
    n_total = len(meas)

    # ---- 1. 缺失率 ----
    print("\n── 1. 缺失率 ──")
    for col in ["HR", "Speed", "VO2", "VCO2", "RR", "VE"]:
        n_miss = meas[col].isna().sum()
        pct = 100 * n_miss / n_total
        flag = " ⚠️" if pct > 5 else ""
        print(f"   {col:6s}: {n_miss:>8,} / {n_total:,} ({pct:.2f}%){flag}")

    # ---- 2. 值域异常 ----
    print("\n── 2. 值域异常 ──")
    # HR: 有效范围 30~220 bpm（0 也视为异常）
    hr_bad_low  = ((meas["HR"] < 30) & meas["HR"].notna()).sum()
    hr_bad_high = (meas["HR"] > 220).sum()
    print(f"   HR < 30 bpm : {hr_bad_low:>8,} ({100*hr_bad_low/n_total:.2f}%)")
    print(f"   HR > 220 bpm: {hr_bad_high:>8,} ({100*hr_bad_high/n_total:.2f}%)")

    # Speed: 不应为负
    speed_neg = (meas["Speed"] < 0).sum()
    print(f"   Speed < 0    : {speed_neg:>8,} ({100*speed_neg/n_total:.2f}%)")

    # VO2: 不应 ≤ 0
    vo2_bad = ((meas["VO2"] <= 0) & meas["VO2"].notna()).sum()
    print(f"   VO2 <= 0     : {vo2_bad:>8,} ({100*vo2_bad/n_total:.2f}%)")

    # ---- 3. 时序检查（按 ID_test 分组）----
    print("\n── 3. 时序一致性（按 ID_test）──")
    n_time_jumps = 0
    n_backwards = 0
    durations = []
    n_points_per_test = []

    for id_test, grp in meas.groupby("ID_test"):
        t = grp["time"].values
        n_points_per_test.append(len(t))
        durations.append(t[-1] - t[0] if len(t) > 1 else 0)

        # 时间倒退
        if np.any(np.diff(t) < 0):
            n_backwards += 1

        # 时间跳跃 > 30s（超出正常采样间隔）
        jumps = np.diff(t)
        if np.any(jumps > 30):
            n_time_jumps += 1

    n_tests = len(durations)
    print(f"   测试段总数       : {n_tests}")
    print(f"   时间倒退的测试段 : {n_backwards} ({100*n_backwards/max(1,n_tests):.1f}%)")
    print(f"   有 >30s 跳跃的段 : {n_time_jumps} ({100*n_time_jumps/max(1,n_tests):.1f}%)")

    durations = np.array(durations)
    n_points = np.array(n_points_per_test)
    print(f"   时长: min={durations.min():.0f}s, median={np.median(durations):.0f}s, "
          f"max={durations.max():.0f}s")
    print(f"   点数: min={n_points.min()}, median={np.median(n_points):.0f}, "
          f"max={n_points.max()}")

    # ---- 4. 短测试段 ----
    print("\n── 4. 过短测试段 (< 90s) ──")
    short_tests = n_tests - np.sum(durations >= 90)
    print(f"   时长 < 90s 的测试段: {short_tests} / {n_tests} ({100*short_tests/max(1,n_tests):.1f}%)")

    # ---- 5. 受试者画像 ----
    print("\n── 5. 受试者画像 ──")
    subj["BMI"] = subj["Weight"] / ((subj["Height"] / 100) ** 2)
    print(f"   Age  : [{subj['Age'].min():.0f}, {subj['Age'].max():.0f}] 岁, "
          f"median={subj['Age'].median():.0f}")
    print(f"   BMI  : [{subj['BMI'].min():.1f}, {subj['BMI'].max():.1f}], "
          f"median={subj['BMI'].median():.1f}")
    # BMI 极端值
    bmi_extreme = ((subj["BMI"] < 15) | (subj["BMI"] > 45)).sum()
    print(f"   BMI <15 或 >45: {bmi_extreme} 人")
    sex_dist = subj["Sex"].value_counts().to_dict()
    print(f"   Sex  : 0(女)={sex_dist.get(0,0)}, 1(男)={sex_dist.get(1,0)}")

    # ---- 6. ID 匹配 ----
    print("\n── 6. ID 一致性 ──")
    meas_ids = set(meas["ID"].unique())
    subj_ids = set(subj["ID"].unique())
    orphan_in_meas = meas_ids - subj_ids
    orphan_in_subj = subj_ids - meas_ids
    print(f"   measures 中无 subject-info 的 ID: {len(orphan_in_meas)}")
    print(f"   subject-info 中无 measures 的 ID: {len(orphan_in_subj)}")
    if orphan_in_meas:
        print(f"     孤立 ID: {sorted(orphan_in_meas)[:10]}...")

    # ---- 7. 汇总建议 ----
    print("\n── 7. 汇总建议 ──")
    issues = []
    if hr_bad_low + hr_bad_high > n_total * 0.05:
        issues.append("HR 异常值比例较高，建议清洗时过滤 HR<30 或 HR>220")
    if n_backwards > 0:
        issues.append(f"{n_backwards} 个测试段时间倒退，建议检查原始数据")
    if short_tests > 0:
        issues.append(f"{short_tests} 个测试段<90s，不适合构建 30s 窗口特征")
    if bmi_extreme > 0:
        issues.append(f"{bmi_extreme} 人 BMI 极端，可能是录入错误")
    if orphan_in_meas:
        issues.append(f"{len(orphan_in_meas)} 个 ID 缺少受试者画像，无法计算 BMI")

    if issues:
        for i, iss in enumerate(issues, 1):
            print(f"   {i}. {iss}")
    else:
        print("   ✅ 未发现明显质量问题。")

    print("\n" + "=" * 60)
    print("  检查完成。")
    print("=" * 60)


def data_clean(df):
    """
    清洗单次测试的时序 DataFrame。
    
    规则:
      1. 去掉 HR 为空的行
      2. 去掉 HR 小于30 大于230 的行
    
    Parameters
    ----------
    df : pd.DataFrame
        原始测试段数据，至少包含 "HR" 列
    
    Returns
    -------
    pd.DataFrame
        清洗后的数据
    
    Raises
    ------
    ValueError
        如果清洗后数据为空
    """
    n_before = len(df)

    # 1. 去掉 HR 为空的行
    df = df.dropna(subset=["HR"])
    
    # 2. 去掉 HR 小于30 大于230 的行
    df = df[(df["HR"] >= 30) & (df["HR"] <= 230)]

    n_after = len(df)
    if n_after == 0:
        raise ValueError("清洗后无有效数据")
    if n_after < n_before:
        print(f"   [清洗] {n_before} → {n_after} 行 "
              f"(去除 {n_before - n_after}, {100*(n_before-n_after)/n_before:.1f}%)")

    return df

def Speed2MET(Speed_array):
    """
    Speed (km/h) → MET 线性插值。
    
    基于跑步机校准表：Speed 范围为 [6.6, 22.5] km/h 对应 MET [6.5, 23.0]。
    超出范围的值做边界填充（Speed=0 → MET=1.0 静息，高速外推保持边界值）。
    
    Parameters
    ----------
    Speed_array : np.ndarray
        速度数组 (km/h)
    
    Returns
    -------
    np.ndarray
        MET 估计值，与输入同 shape
    """
    # 校准表：Speed (km/h) → MET
    speed_knots = np.array([0.0, 6.6, 7.3, 8.2, 9.1, 9.9, 10.8, 11.3,
                            12.1, 12.9, 13.8, 14.5, 16.1, 17.7,
                            19.3, 20.9, 22.5], dtype=np.float64)
    met_knots   = np.array([1.0, 6.5, 7.8, 8.5, 9.0, 9.3, 10.5, 11.0,
                            11.8, 12.0, 12.5, 13.0, 14.8, 16.8,
                            18.5, 19.8, 23.0], dtype=np.float64)
    
    Speed_array = np.asarray(Speed_array, dtype=np.float64)
    return np.interp(Speed_array, speed_knots, met_knots)

def _segment_speed_phases(speeds, warmup_thresh_factor=1.3):
    """
    根据 Speed 曲线将单次测试划分为三阶段。
    
    阶段:
      warm_up:  开始 → Speed 首次超过基线×倍数
      ramp_up:  warm_up 结束 → Speed 达到峰值
      drop_off: Speed 峰值 → 结束
    
    Parameters
    ----------
    speeds : np.ndarray
    warmup_thresh_factor : float
        Speed 超过 (基线×factor) 认为 warmup 结束。
        默认 1.3，即 Speed > 5×1.3 = 6.5 km/h 时结束热身。
    
    Returns
    -------
    tuple[int, int]  (warmup_end_idx, peak_idx)
    """
    # 基线 Speed = 前 30s 的中位数（或整体众数）
    n_baseline = min(30, len(speeds))
    baseline_speed = float(np.median(speeds[:n_baseline]))
    
    # warm_up 结束: 第一个超过 baseline * factor 的点
    threshold = baseline_speed * warmup_thresh_factor
    warmup_end = 0
    for i, s in enumerate(speeds):
        if s > threshold:
            warmup_end = i
            break
    
    if warmup_end == 0:
        warmup_end = n_baseline  # fallback: 用前 30s
    
    # 峰值位置
    peak_idx = int(np.argmax(speeds))
    
    return warmup_end, peak_idx


def load_treadmill_single_test_v2(id_test):
    """
    组合 subject-info 个人信息和 test_measure 时序数据，整理单次完整测试数据。
    按 Speed 曲线划分为 warm_up / ramp_up / drop_off 三阶段。
    
    Returns
    -------
    dict
        {
            "id_test": str,
            "id": int,
            "subject_info": {"Sex": int, "Age": float, "BMI": float},
            "measures": {
                "warm_up":  {"timestamps": array, "MET": array, "HR": array},
                "ramp_up":  {"timestamps": array, "MET": array, "HR": array},
                "drop_off": {"timestamps": array, "MET": array, "HR": array},
            }
        }
    """
    # ---- 加载原始数据 ----
    info_path = os.path.join(TREADMILL_DIR, "subject-info.csv")
    subj_raw = pd.read_csv(info_path)
    meas_path = os.path.join(TREADMILL_DIR, "test_measure.csv")
    meas = pd.read_csv(meas_path)

    # 该测试段
    mask = meas["ID_test"] == id_test
    df = meas.loc[mask].copy()
    if df.empty:
        raise ValueError(f"ID_test '{id_test}' 不存在")

    # 数据清洗
    df = data_clean(df)
    df = df.reset_index(drop=True)  # reset index for clean slicing

    id_val = df["ID"].iloc[0]
    subj_row = subj_raw[subj_raw["ID"] == id_val].iloc[0]

    # Speed → MET 线性插值
    speeds = df["Speed"].values.astype(np.float64)
    met_all = Speed2MET(speeds)
    hr_all = df["HR"].values.astype(np.float64)
    t_all = df["time"].values.astype(np.float64)

    # 三阶段划分
    warmup_end, peak_idx = _segment_speed_phases(speeds)
    
    # 边界保护
    if warmup_end >= peak_idx:
        warmup_end = max(30, len(df) // 10)
    if peak_idx <= warmup_end:
        peak_idx = len(df) - 1

    def _phase(i0, i1):
        return {
            "timestamps": t_all[i0:i1],
            "MET": met_all[i0:i1],
            "HR": hr_all[i0:i1],
        }

    return {
        "id_test": id_test,
        "id": int(id_val),
        "subject_info": {
            "Sex": int(subj_row["Sex"]),
            "Age": float(subj_row["Age"]),
            "BMI": float(subj_row["Weight"] / ((subj_row["Height"] / 100) ** 2)),
        },
        "measures": {
            "warm_up":  _phase(0, warmup_end),
            "ramp_up":  _phase(warmup_end, peak_idx),
            "drop_off": _phase(peak_idx, len(df)),
        },
    }

def build_treadmill_dataset(save_path="treadmill_dataset.pkl"):
    """
    遍历所有 ID_test，构建 list-of-dicts，保存为 pkl。
    一次性加载 CSV，避免重复 I/O。
    """
    # 一次性加载
    subj_raw = pd.read_csv(os.path.join(TREADMILL_DIR, "subject-info.csv"))
    meas = pd.read_csv(os.path.join(TREADMILL_DIR, "test_measure.csv"))
    
    all_id_tests = meas["ID_test"].unique()
    n_total = len(all_id_tests)
    dataset = []
    
    for i, id_test in enumerate(all_id_tests):
        try:
            df = meas[meas["ID_test"] == id_test].copy()
            if df.empty:
                continue
            # 清洗
            df = data_clean(df)
            df = df.reset_index(drop=True)
            
            id_val = df["ID"].iloc[0]
            subj_row = subj_raw[subj_raw["ID"] == id_val]
            if subj_row.empty:
                continue
            subj_row = subj_row.iloc[0]
            
            # Speed → MET
            speeds = df["Speed"].values.astype(np.float64)
            met_all = Speed2MET(speeds)
            hr_all = df["HR"].values.astype(np.float64)
            t_all = df["time"].values.astype(np.float64)
            
            # 三阶段
            w_end, peak = _segment_speed_phases(speeds)
            if w_end >= peak:
                w_end = max(30, len(df) // 10)
            if peak <= w_end:
                peak = len(df) - 1
            
            def _ph(i0, i1):
                return {
                    "timestamps": t_all[i0:i1],
                    "MET": met_all[i0:i1],
                    "HR": hr_all[i0:i1],
                }
            
            dataset.append({
                "id_test": id_test,
                "id": int(id_val),
                "subject_info": {
                    "Sex": int(subj_row["Sex"]),
                    "Age": float(subj_row["Age"]),
                    "BMI": float(subj_row["Weight"] / ((subj_row["Height"] / 100) ** 2)),
                },
                "measures": {
                    "warm_up":  _ph(0, w_end),
                    "ramp_up":  _ph(w_end, peak),
                    "drop_off": _ph(peak, len(df)),
                },
            })
        except Exception as e:
            print(f"跳过 {id_test}: {e}")
        
        if (i + 1) % 100 == 0:
            print(f"  已处理 {i+1}/{n_total}...")
    
    with open(save_path, "wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f"✅ 保存完成: {save_path}")
    print(f"   测试段数: {len(dataset)}")
    print(f"   文件大小: {Path(save_path).stat().st_size / 1024 / 1024:.1f} MB")
    return dataset

# 加载预构建的 Treadmill 数据集
def load_treadmill_dataset(pkl_path="treadmill_dataset.pkl"):
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


# ============================================================
# 2. PPG_FieldStudy 数据集加载
# 注意S6的数据只有前面1.5h有效
# ============================================================


# RespiBAN 设备通道说明（基于 README §III.1: ECG + Respiration + 3-axis ACC @ 700 Hz）
# channel_6~8 为 dummy 数据，应丢弃
_RESPBAN_CHANNEL_INFO = {
    "raw/channel_1": {"label": "CH1", "sensor": "ECG",  "desc": "心电信号 (ECG)"},
    "raw/channel_2": {"label": "CH2", "sensor": "RESP", "desc": "呼吸 (Respiration)"},
    "raw/channel_3": {"label": "CH3", "sensor": "ACC",  "desc": "加速度 X 轴"},
    "raw/channel_4": {"label": "CH4", "sensor": "ACC",  "desc": "加速度 Y 轴"},
    "raw/channel_5": {"label": "CH5", "sensor": "ACC",  "desc": "加速度 Z 轴"},
    "raw/channel_6": {"label": "CH6", "sensor": "DUMMY", "desc": "[DUMMY] 丢弃"},
    "raw/channel_7": {"label": "CH7", "sensor": "DUMMY", "desc": "[DUMMY] 丢弃"},
    "raw/channel_8": {"label": "CH8", "sensor": "DUMMY", "desc": "[DUMMY] 丢弃"},
}

# PPG_FieldStudy 活动标签映射（README §II, §III.3）
PPG_ACTIVITY_LABELS = {
    0: "transient",
    1: "sitting",
    2: "stairs",
    3: "table soccer",
    4: "cycling",
    5: "driving",
    6: "lunch break",
    7: "walking",
    8: "working",
}

# PPG_FieldStudy 活动 → MET 映射（基于 2024 Adult Compendium）
PPG_ACTIVITY_MET = {
    0: None,     # transient — 过渡期，不赋值
    1: 1.0,      # sitting (09030)
    2: 7.5,      # stairs (17138)
    3: 4.0,      # table soccer → table tennis (15660)
    4: 6.8,      # cycling ~19 km/h (01020)
    5: 2.0,      # driving (16010)
    6: 1.5,      # lunch break → eating, sitting (13030)
    7: 3.8,      # walking ~3 mph (20037)
    8: 1.3,      # working → computer work (11582)
}


def list_ppg_subjects():
    """
    列出所有 PPG_FieldStudy 受试者 ID。
    
    Returns
    -------
    list[str]
        如 ['S1', 'S2', ..., 'S15']
    """
    return sorted([
        d for d in os.listdir(PPG_DIR)
        if d.startswith("S") and os.path.isdir(os.path.join(PPG_DIR, d))
    ])


def load_ppg_questionnaire(subject_id):
    """
    加载单个受试者的问卷数据。
    
    Parameters
    ----------
    subject_id : str
        受试者 ID，如 'S1'
    
    Returns
    -------
    dict
        {
            "SUBJECT_ID": "S1",
            "AGE": 34,
            "GENDER": "m",
            "HEIGHT_cm": 182,
            "WEIGHT_kg": 78,
            "SKIN": 3,
            "SPORT": 6,
        }
    """
    path = os.path.join(PPG_DIR, subject_id, f"{subject_id}_quest.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"问卷文件不存在: {path}")
    
    result = {}
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            # 去掉开头的 #
            line = line.lstrip("#").strip()
            if "," not in line:
                continue
            key, value = line.split(",", 1)
            key = key.strip()
            value = value.strip()
            # 尝试转换为数字
            try:
                if "." in value:
                    result[key] = float(value)
                else:
                    result[key] = int(value)
            except ValueError:
                result[key] = value
    
    # 统一键名
    if "HEIGHT" in result:
        result["HEIGHT_cm"] = result.pop("HEIGHT")
    if "WEIGHT" in result:
        result["WEIGHT_kg"] = result.pop("WEIGHT")
    
    return result


def load_ppg_activity_labels(subject_id):
    """
    加载单个受试者的活动标签。
    
    Parameters
    ----------
    subject_id : str
        受试者 ID，如 'S1'
    
    Returns
    -------
    pd.DataFrame
        列:
          - activity: str, 活动名称 (BASELINE, WALKING, CYCLING, ...)
          - start_sec: float, 该活动开始的时刻（秒，相对于 RespiBAN 记录起点）
        行按时间顺序排列。
        
    Notes
    -----
    README §I.3: "time is given in seconds" — 原始 CSV 中的数值是秒，
    不是采样点序号。
    """
    path = os.path.join(PPG_DIR, subject_id, f"{subject_id}_activity.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"活动标签文件不存在: {path}")
    
    records = []
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            line = line.lstrip("#").strip()
            if "," not in line or line.startswith("SUBJECT_ID"):
                continue
            activity, start_str = line.split(",", 1)
            records.append({
                "activity": activity.strip(),
                "start_sec": float(start_str.strip()),
            })
    
    return pd.DataFrame(records)


def load_ppg_h5_signals(subject_id, channels=None):
    """
    加载单个受试者的 HDF5 生理信号。
    
    Parameters
    ----------
    subject_id : str
        受试者 ID，如 'S1'
    channels : list[str] or None
        要加载的通道列表，如 ['raw/channel_1', 'raw/channel_2']。
        如果为 None，默认加载有效通道 channel_1 ~ channel_5（跳过 dummy 6~8）。
    
    Returns
    -------
    dict
        {
            "raw": {
                "channel_1": np.ndarray (N,),  # ECG @ 700 Hz
                "channel_2": np.ndarray (N,),  # Respiration @ 700 Hz
                "channel_3": np.ndarray (N,),  # ACC_X @ 700 Hz
                ...
            },
            "nSeq": np.ndarray (N,),          # 数据包序号
            "sampling_rate_hz": float,          # 700 Hz (RespiBAN)
            "total_samples": int,
            "channel_info": dict,              # 通道说明
        }
    """
    path = os.path.join(PPG_DIR, subject_id, f"{subject_id}_RespiBAN.h5")
    if not os.path.exists(path):
        raise FileNotFoundError(f"H5 文件不存在: {path}")
    
    result = {"raw": OrderedDict(), "channel_info": {}}
    
    with h5py.File(path, "r") as f:
        # 找到 MAC 地址组（根下唯一的 Group）
        mac_group = None
        for key in f.keys():
            if isinstance(f[key], h5py.Group):
                mac_group = f[key]
                break
        
        if mac_group is None:
            raise ValueError("H5 文件中未找到设备 MAC 地址 Group")
        
        # 确定要加载的通道（默认只加载有效通道 1~5，跳过 dummy 6~8）
        if channels is None:
            channels = [f"raw/channel_{i}" for i in range(1, 6)]
        
        for ch_path in channels:
            if ch_path in mac_group:
                ds = mac_group[ch_path]
                ch_name = ch_path.split("/")[-1]  # channel_1, channel_2, ...
                data = ds[:].flatten().astype(np.float64)
                result["raw"][ch_name] = data
                # 收集通道属性
                info = {"label": ds.attrs.get("label", ""),
                        "sensor": ds.attrs.get("sensor", "")}
                info.update(_RESPBAN_CHANNEL_INFO.get(ch_path, {}))
                result["channel_info"][ch_name] = info
        
        # nSeq（数据包序号，非逐样本索引）
        if "raw/nSeq" in mac_group:
            result["nSeq"] = mac_group["raw/nSeq"][:].flatten()
        
        # RespiBAN 采样率 700 Hz（README §III.1）
        result["sampling_rate_hz"] = 700.0
        
        # 总采样点数（取第一个通道的长度）
        if result["raw"]:
            first_ch = list(result["raw"].keys())[0]
            result["total_samples"] = len(result["raw"][first_ch])
        else:
            result["total_samples"] = 0
    
    return result


def load_ppg_subject(subject_id):
    """
    加载单个受试者的全部数据：问卷 + 活动标签 + 生理信号。
    
    这是最常用的入口函数。
    
    Parameters
    ----------
    subject_id : str
        受试者 ID，如 'S1'
    
    Returns
    -------
    dict
        {
            "subject_id": "S1",
            "questionnaire": dict,       # 来自 quest.csv
            "activity_labels": pd.DataFrame,  # 来自 activity.csv
            "signals": dict,             # 来自 RespiBAN.h5 (load_ppg_h5_signals 的输出)
            "summary": str,              # 一段人类可读的摘要
        }
    
    Example
    -------
    >>> data = load_ppg_subject("S1")
    >>> print(data["summary"])
    >>> ecg = data["signals"]["raw"]["channel_1"]  # ECG 信号
    >>> ppg = data["signals"]["raw"]["channel_2"]  # PPG 信号
    >>> print(data["activity_labels"])
    """
    quest = load_ppg_questionnaire(subject_id)
    activity = load_ppg_activity_labels(subject_id)
    signals = load_ppg_h5_signals(subject_id)
    
    # 生成摘要
    ch_info = signals.get("channel_info", {})
    ch_lines = []
    for ch_name, info in ch_info.items():
        ch_lines.append(f"    {ch_name}: {info.get('desc', info.get('sensor', '?'))}")
    
    summary = (
        f"受试者 {subject_id}:\n"
        f"  年龄={quest.get('AGE', '?')}, "
        f"性别={quest.get('GENDER', '?')}, "
        f"身高={quest.get('HEIGHT_cm', '?')}cm, "
        f"体重={quest.get('WEIGHT_kg', '?')}kg\n"
        f"  信号总时长≈{signals['total_samples'] / signals['sampling_rate_hz']:.0f}s, "
        f"采样率≈{signals['sampling_rate_hz']:.0f}Hz\n"
        f"  活动段数: {len(activity)}\n"
        f"  通道:\n" + "\n".join(ch_lines)
    )
    
    return {
        "subject_id": subject_id,
        "questionnaire": quest,
        "activity_labels": activity,
        "signals": signals,
        "summary": summary,
    }


# ============================================================
# 3. PAMAP2 数据集加载
# ============================================================

PAMAP2_COLUMNS = [
    "timestamp", "activityID", "heart_rate",
    # IMU hand (手腕)
    "hand_temp", "hand_acc16_x", "hand_acc16_y", "hand_acc16_z",
    "hand_acc6_x", "hand_acc6_y", "hand_acc6_z",
    "hand_gyro_x", "hand_gyro_y", "hand_gyro_z",
    "hand_mag_x", "hand_mag_y", "hand_mag_z",
    "hand_ori_x", "hand_ori_y", "hand_ori_z", "hand_ori_w",
    # IMU chest (胸部)
    "chest_temp", "chest_acc16_x", "chest_acc16_y", "chest_acc16_z",
    "chest_acc6_x", "chest_acc6_y", "chest_acc6_z",
    "chest_gyro_x", "chest_gyro_y", "chest_gyro_z",
    "chest_mag_x", "chest_mag_y", "chest_mag_z",
    "chest_ori_x", "chest_ori_y", "chest_ori_z", "chest_ori_w",
    # IMU ankle (脚踝)
    "ankle_temp", "ankle_acc16_x", "ankle_acc16_y", "ankle_acc16_z",
    "ankle_acc6_x", "ankle_acc6_y", "ankle_acc6_z",
    "ankle_gyro_x", "ankle_gyro_y", "ankle_gyro_z",
    "ankle_mag_x", "ankle_mag_y", "ankle_mag_z",
    "ankle_ori_x", "ankle_ori_y", "ankle_ori_z", "ankle_ori_w",
]

PAMAP2_ACTIVITY_LABELS = {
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


def list_pamap2_subjects(directory="Protocol"):
    """
    列出 PAMAP2 指定目录下的受试者。
    
    Parameters
    ----------
    directory : str
        'Protocol' 或 'Optional'
    
    Returns
    -------
    list[int]
        受试者编号列表
    """
    data_dir = os.path.join(PAMAP2_DIR, directory)
    if not os.path.exists(data_dir):
        return []
    return sorted([
        int(f.replace("subject", "").replace(".dat", ""))
        for f in os.listdir(data_dir)
        if f.endswith(".dat")
    ])


def load_pamap2_subject(subject_id, directory="Protocol"):
    """
    加载单个 PAMAP2 受试者的数据。
    
    Parameters
    ----------
    subject_id : int
        受试者编号，如 101
    directory : str
        'Protocol' 或 'Optional'
    
    Returns
    -------
    dict
        {
            "subject_id": int,
            "directory": str,
            "data": pd.DataFrame,     # 完整时序数据，54 列
            "activity_summary": pd.DataFrame,  # 各活动的时间占比
            "hr_summary": dict,        # HR 统计: min, max, mean, valid_ratio
            "total_rows": int,
        }
    """
    fpath = os.path.join(PAMAP2_DIR, directory, f"subject{subject_id}.dat")
    if not os.path.exists(fpath):
        raise FileNotFoundError(f"PAMAP2 数据文件不存在: {fpath}")
    
    # 空格分隔，无表头
    df = pd.read_csv(fpath, sep=r"\s+", header=None)
    n_cols = min(len(PAMAP2_COLUMNS), df.shape[1])
    df.columns = PAMAP2_COLUMNS[:n_cols]
    
    # HR 统计（0 表示无数据）
    hr = df["heart_rate"].replace(0, np.nan)
    hr_summary = {
        "min_bpm": float(hr.min()),
        "max_bpm": float(hr.max()),
        "mean_bpm": float(hr.mean()),
        "valid_ratio": float(hr.notna().mean()),
    }
    
    # 活动分布
    act_counts = df["activityID"].value_counts().sort_index()
    activity_summary = pd.DataFrame({
        "activity_id": act_counts.index,
        "activity_name": [PAMAP2_ACTIVITY_LABELS.get(k, f"unknown_{k}") for k in act_counts.index],
        "count": act_counts.values,
        "ratio": act_counts.values / len(df),
    })
    
    return {
        "subject_id": subject_id,
        "directory": directory,
        "data": df,
        "activity_summary": activity_summary,
        "hr_summary": hr_summary,
        "total_rows": len(df),
    }


# ============================================================
# 4. HeartCycle 数据集加载 (ICG + ECG, 静息态, 17 名健康受试者)
# ============================================================
# ID 体系:
#   CHCXX  = subject_id (人口学 key), 如 CHC07
#   CHXX   = 文件名前缀 (与 CHCXX 一一对应), 如 CH07 ↔ CHC07
#   CHXX_<session>_s<NNNNNNN>.h5 = 单次短记录 (≈9 心拍, ≈8s ECG, 非传统 workout)
#
# 可用信号 (@200Hz, 每个 .h5 约 7-13 个 hemodynamic 采样点):
#   HR (R-peaks _032 → RR → bpm)
#   CO (_005 DC, L/min)
#   SV (_022 VE, mL 或 CO/HR×1000)
#   ECG raw (_030, mV)
#   Load (_003, W) — 全部为 0 (静息态)
#
# ⚠️ 不可用信号 (全部 = -1 占位符):
#   SBP (_014), DBP (_012), MAP (_013), SVR (_019)

HEARTCYCLE_DIR = os.path.join(EXTRA_DATA, "heartcycle", "1.0.0")
HEARTCYCLE_SESSIONS = ["59146237", "59146238", "59146239"]


def _parse_heartcycle_demographics():
    """从所有 session 的 SubjectMetadata.md 解析 Age/BMI/Sex。
    
    Returns
    -------
    dict[str, dict]
        {subject_id: {"Age": float, "BMI": float, "Sex": int (0=F,1=M)}}
    """
    demos = {}
    for session in HEARTCYCLE_SESSIONS:
        md = os.path.join(HEARTCYCLE_DIR, session, f"{session}_SubjectMetadata.md")
        if not os.path.exists(md):
            continue
        with open(md) as f:
            text = f.read()
        in_table = False
        for line in text.split("\n"):
            if "Subject ID" in line:
                in_table = True
                continue
            if in_table and line.strip().startswith("|") and "CHC" in line:
                parts = [p.strip() for p in line.split("|") if p.strip()]
                if len(parts) >= 6:
                    try:
                        demos[parts[0]] = {
                            "Age": float(parts[1]),
                            "BMI": float(parts[5]),
                            "Sex": 0 if parts[2].upper() == "F" else 1}
                    except ValueError:
                        pass
    return demos


_heartcycle_demos_cache = None


def list_heartcycle_subjects():
    """列出所有 HeartCycle 受试者 ID (CHC01~CHC17)。"""
    global _heartcycle_demos_cache
    if _heartcycle_demos_cache is None:
        _heartcycle_demos_cache = _parse_heartcycle_demographics()
    return sorted(_heartcycle_demos_cache.keys())


def list_heartcycle_files(subject_id=None):
    """列出 HeartCycle .h5 文件。
    
    Parameters
    ----------
    subject_id : str or None
        如 'CHC07'。为 None 时列出全部 212 个文件。
    
    Returns
    -------
    list[dict]
        [{subject_id, session, filename, filepath}, ...]
    """
    global _heartcycle_demos_cache
    if _heartcycle_demos_cache is None:
        _heartcycle_demos_cache = _parse_heartcycle_demographics()
    
    # subject_id → file prefix 映射: CHC07 → CH07
    target_prefix = None
    if subject_id is not None:
        if subject_id not in _heartcycle_demos_cache:
            raise ValueError(f"未知受试者: {subject_id}")
        parts = subject_id[3:]
        target_prefix = f"CH{int(parts):02d}" if parts.isdigit() else f"CH{parts}"
    
    files = []
    for session in HEARTCYCLE_SESSIONS:
        md = os.path.join(HEARTCYCLE_DIR, session, "measure")
        if not os.path.isdir(md):
            continue
        for fn in sorted(os.listdir(md)):
            if not fn.endswith(".h5"):
                continue
            if target_prefix is not None and not fn.startswith(target_prefix + "_"):
                continue
            fpath = os.path.join(md, fn)
            # 反向映射: CH07 → CHC07
            ch = fn.split("_")[0]
            s_id = "CHC" + ch[2:]
            files.append({
                "subject_id": s_id,
                "session": session,
                "filename": fn,
                "filepath": fpath,
            })
    return files


def load_heartcycle_file(filepath):
    """加载单个 .h5 文件，提取所有可用信号。
    
    HeartCycle 数据格式说明:
      - R-peak 位置 (_032 data) 单位为 秒，不是 ms
      - 血流动力学参数的 "time" 数组是拍序号 (1,2,3,...)，不是真实时间
      - ECG (_030) 采样率固定为 200 Hz (Niccomo 设备规格)
      - _007 (FC/HR) 是设备直接给出的逐拍 HR，与 _032→RR→HR 一致
    
    Returns
    -------
    dict
        {
            "filename": str,
            "hr": np.ndarray (N_beats-1,)  — HR from R-peak intervals (bpm)
            "co": np.ndarray (N_hemo,)      — Cardiac Output (L/min)
            "sv": np.ndarray (N_hemo,)      — Stroke Volume (mL), from _022
            "ecg": np.ndarray (N_ecg,)      — raw ECG (mV)
            "ecg_fs": float                 — ECG sampling rate = 200 Hz
            "n_beats": int                  — number of HR samples (RR intervals)
            "duration_s": float             — ECG duration in seconds
            "load": np.ndarray              — Load (W), always 0
            "has_valid_bp": bool            — always False (BP = -1)
        }
    """
    with h5py.File(filepath, "r") as f:
        mv = f["measure"]["value"]
        result = {"filename": os.path.basename(filepath), "has_valid_bp": False}
        
        # HR from R-peak timestamps (_032) — data is in SECONDS
        if "_032" in mv:
            rp_sec = mv["_032"]["value"]["data"]["value"][:].flatten().astype(np.float64)
            rr_sec = np.diff(rp_sec)  # RR interval in seconds
            # HR = 60 / RR(s), clip between 20-200 bpm (RR 0.3-3.0 s)
            result["hr"] = 60.0 / np.clip(rr_sec, 0.3, 3.0)
            result["n_beats"] = len(result["hr"])
        else:
            result["hr"] = np.array([])
            result["n_beats"] = 0
        
        # CO (_005 DC, L/min)
        if "_005" in mv:
            result["co"] = mv["_005"]["value"]["data"]["value"][:].flatten().astype(np.float64)
        
        # SV (_022 VE, mL) — 直接用设备给出的 SV
        if "_022" in mv:
            result["sv"] = mv["_022"]["value"]["data"]["value"][:].flatten().astype(np.float64)
        
        # Load (_003, W)
        if "_003" in mv:
            result["load"] = mv["_003"]["value"]["data"]["value"][:].flatten().astype(np.float64)
        
        # ECG raw (_030, mV) — Niccomo @ 200 Hz
        if "_030" in mv:
            ecg = mv["_030"]["value"]["data"]["value"][:].flatten().astype(np.float64)
            result["ecg"] = ecg
            result["ecg_fs"] = 200.0
            result["duration_s"] = len(ecg) / 200.0
    
    return result


def load_heartcycle_subject(subject_id):
    """加载受试者所有文件，汇总 HR/CO/SV 逐拍序列 + 每条文件级信息。
    
    Parameters
    ----------
    subject_id : str
        如 'CHC07'
    
    Returns
    -------
    dict
        {
            "subject_id": str,
            "demographics": {"Age": float, "BMI": float, "Sex": int},
            "hr": np.ndarray,        # 所有文件拼接的 HR
            "co": np.ndarray,        # 所有文件拼接的 CO
            "sv": np.ndarray,        # 所有文件拼接的 SV
            "ecg": np.ndarray or None,  # 第一个文件的 ECG 波形
            "n_files": int,
            "n_beats": int,
            "file_list": list[dict],    # 每条文件的元信息
            "summary": str,
        }
    """
    global _heartcycle_demos_cache
    if _heartcycle_demos_cache is None:
        _heartcycle_demos_cache = _parse_heartcycle_demographics()
    if subject_id not in _heartcycle_demos_cache:
        raise ValueError(f"未知受试者: {subject_id}")
    
    d = _heartcycle_demos_cache[subject_id]
    file_metas = list_heartcycle_files(subject_id)
    
    all_hr, all_co, all_sv, first_ecg = [], [], [], None
    file_details = []
    
    for meta in file_metas:
        try:
            r = load_heartcycle_file(meta["filepath"])
            n_beats = r.get("n_beats", 0)
            dur = r.get("duration_s", 0)
            file_details.append({
                "filename": meta["filename"],
                "session": meta["session"],
                "n_beats": n_beats,
                "duration_s": dur,
                "hr_median": float(np.median(r["hr"])) if n_beats > 0 else np.nan,
                "co_median": float(np.median(r.get("co", []))) if "co" in r else np.nan,
                "sv_median": float(np.median(r.get("sv", []))) if "sv" in r else np.nan,
            })
            if n_beats > 0:
                all_hr.append(r["hr"])  # N-1 samples (RR intervals)
                co_raw = r.get("co", np.array([]))
                sv_raw = r.get("sv", np.array([]))
                # 对齐: HR 有 N_beats-1 个, CO/SV 有 N_hemo 个 → 取 min 长度
                n_align = min(len(r["hr"]), len(co_raw), len(sv_raw))
                all_co.append(co_raw[:n_align] if len(co_raw) > 0 else np.full(n_beats, np.nan))
                all_sv.append(sv_raw[:n_align] if len(sv_raw) > 0 else np.full(n_beats, np.nan))
                if first_ecg is None and r.get("ecg") is not None:
                    first_ecg = r["ecg"]
        except Exception as e:
            file_details.append({
                "filename": meta["filename"], "session": meta["session"],
                "error": str(e),
            })
    
    n_files = len([fd for fd in file_details if "error" not in fd])
    if n_files == 0:
        raise ValueError(f"未找到 {subject_id} 的有效数据")
    
    hr = np.concatenate(all_hr) if all_hr else np.array([])
    co = np.concatenate(all_co) if all_co else np.array([])
    sv = np.concatenate(all_sv) if all_sv else np.array([])
    
    return {
        "subject_id": subject_id,
        "demographics": d,
        "hr": hr, "co": co, "sv": sv,
        "ecg": first_ecg,
        "n_files": n_files,
        "n_beats": len(hr),
        "file_list": file_details,
        "summary": (
            f"HeartCycle {subject_id}: Age={d['Age']:.0f}, BMI={d['BMI']:.1f}, "
            f"Sex={'F' if d['Sex']==0 else 'M'} | "
            f"Files={n_files}, Beats={len(hr)} | "
            f"HR [{np.nanmin(hr):.0f},{np.nanmax(hr):.0f}] bpm, "
            f"CO [{np.nanmin(co):.1f},{np.nanmax(co):.1f}] L/min, "
            f"SV [{np.nanmin(sv):.0f},{np.nanmax(sv):.0f}] mL"
        ),
    }


def build_heartcycle_dataset(save_path=None):
    """构建 HeartCycle 数据集 pkl，格式对齐 treadmill_dataset.pkl。
    
    每条记录结构:
      {
        "id_test": str,           # .h5 文件名 (如 CH07_59146237_s0000029.h5)
        "id": int,                # 受试者整数编号 (1~17)
        "subject_info": {
            "Sex": int (0=F, 1=M),
            "Age": float,
            "BMI": float
        },
        "measures": {
            "rest": {             # 静息态，仅一个阶段
                "timestamps": np.ndarray,  # R-peak 位置 (秒)
                "MET": np.ndarray,         # 全 1.0 (静息)
                "HR": np.ndarray,          # HR from RR intervals (bpm)
                "CO": np.ndarray,          # Cardiac Output (L/min), 可选
                "SV": np.ndarray,          # Stroke Volume (mL), 可选
            }
        }
      }
    
    Parameters
    ----------
    save_path : str or None
        输出路径。默认为 data_exploration/clean_data/heartcycle_dataset.pkl
    
    Returns
    -------
    list[dict]
    """
    global _heartcycle_demos_cache
    if _heartcycle_demos_cache is None:
        _heartcycle_demos_cache = _parse_heartcycle_demographics()
    
    if save_path is None:
        save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "clean_data", "heartcycle_dataset.pkl")
    
    # 建立 subject_id → 整数 id 映射 (对齐 treadmill 风格)
    all_subjects = sorted(_heartcycle_demos_cache.keys())  # CHC01..CHC17
    subject_to_int = {s: i + 1 for i, s in enumerate(all_subjects)}
    
    all_files = list_heartcycle_files()  # 212 条
    dataset = []
    skipped = 0
    
    for fmeta in all_files:
        try:
            r = load_heartcycle_file(fmeta["filepath"])
            if r.get("n_beats", 0) == 0:
                skipped += 1
                continue
            
            sid = fmeta["subject_id"]
            d = _heartcycle_demos_cache[sid]
            
            # R-peak 时间戳 (秒) — 从 _032 获取
            # 用 r["hr"] 的长度反推 R-peak 位置
            # 实际上我们需要重新读取 R-peak 原始位置
            import h5py
            with h5py.File(fmeta["filepath"], "r") as f:
                rp_sec = f["measure"]["value"]["_032"]["value"]["data"]["value"][:].flatten().astype(np.float64)
            
            n_hr = r["n_beats"]  # N-1 HR 值
            # HR 对应 RR 间隔（两个 R-peak 之间），时间戳取 R-peak 中点或起点
            # 对齐: timestamps[i] = 第 i 个 RR 区间的起点 R-peak
            timestamps = rp_sec[:n_hr]  # 前 N-1 个 R-peak 作为 HR 时间戳
            
            # MET 全 1.0
            met = np.full(n_hr, 1.0, dtype=np.float64)
            
            # CO/SV 对齐到 HR 长度
            co_raw = r.get("co", np.array([]))
            sv_raw = r.get("sv", np.array([]))
            n_align = min(n_hr, len(co_raw), len(sv_raw))
            
            dataset.append({
                "id_test": fmeta["filename"],
                "id": subject_to_int[sid],
                "subject_info": {
                    "Sex": d["Sex"],
                    "Age": d["Age"],
                    "BMI": d["BMI"],
                },
                "measures": {
                    "rest": {
                        "timestamps": timestamps[:n_align],
                        "MET": met[:n_align],
                        "HR": r["hr"][:n_align],
                        "CO": co_raw[:n_align] if len(co_raw) > 0 else np.array([]),
                        "SV": sv_raw[:n_align] if len(sv_raw) > 0 else np.array([]),
                    }
                }
            })
        except Exception as e:
            skipped += 1
            print(f"  跳过 {fmeta['filename']}: {e}")
    
    # 保存
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    # 统计
    total_beats = sum(len(rec["measures"]["rest"]["HR"]) for rec in dataset)
    total_co_avail = sum(1 for rec in dataset if len(rec["measures"]["rest"]["CO"]) > 0)
    total_sv_avail = sum(1 for rec in dataset if len(rec["measures"]["rest"]["SV"]) > 0)
    
    print(f"✅ HeartCycle 数据集保存: {save_path}")
    print(f"   记录数: {len(dataset)} workouts (跳过 {skipped})")
    print(f"   受试者: {len(all_subjects)} 人")
    print(f"   总心拍: {total_beats}")
    print(f"   CO 可用: {total_co_avail}/{len(dataset)}")
    print(f"   SV 可用: {total_sv_avail}/{len(dataset)}")
    print(f"   MET: 全部 1.0 (静息)")
    print(f"   文件大小: {os.path.getsize(save_path) / 1024:.1f} KB")
    
    return dataset


def load_heartcycle_dataset(pkl_path=None):
    """加载预构建的 HeartCycle 数据集 pkl。"""
    if pkl_path is None:
        pkl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "clean_data", "heartcycle_dataset.pkl")
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def summarize_heartcycle():
    """打印 HeartCycle 数据集全局统计报告。
    
    涵盖：受试者画像、文件分布、信号可用性、数据质量问题。
    """
    global _heartcycle_demos_cache
    if _heartcycle_demos_cache is None:
        _heartcycle_demos_cache = _parse_heartcycle_demographics()
    
    # 收集所有文件的元信息
    all_files = list_heartcycle_files()
    n_total = len(all_files)
    
    # 按受试者汇总
    subj_stats = {}
    for fmeta in all_files:
        sid = fmeta["subject_id"]
        if sid not in subj_stats:
            subj_stats[sid] = {"n_files": 0, "n_beats": 0, "total_dur": 0}
        subj_stats[sid]["n_files"] += 1
        try:
            r = load_heartcycle_file(fmeta["filepath"])
            subj_stats[sid]["n_beats"] += r.get("n_beats", 0)
            subj_stats[sid]["total_dur"] += r.get("duration_s", 0)
        except Exception:
            pass
    
    # ── 报告 ──
    print("=" * 78)
    print("  HeartCycle 数据集全局统计")
    print("=" * 78)
    
    # 1. 总体
    import datetime
    demos = _heartcycle_demos_cache
    ages = [d["Age"] for d in demos.values()]
    bmis = [d["BMI"] for d in demos.values()]
    sexes = [d["Sex"] for d in demos.values()]
    
    print(f"\n  受试者: {len(demos)} 人 (CHC01–CHC17)")
    print(f"  文件总数: {n_total}")
    print(f"  Session: {HEARTCYCLE_SESSIONS}")
    print(f"  Age:  [{min(ages):.0f}, {max(ages):.0f}] yr, "
          f"median={np.median(ages):.0f}")
    print(f"  BMI:  [{min(bmis):.1f}, {max(bmis):.1f}], "
          f"median={np.median(bmis):.1f}")
    print(f"  Sex:  F={sexes.count(0)}, M={sexes.count(1)}")
    
    # 2. 信号可用性（抽样检查）
    total_beats = sum(s["n_beats"] for s in subj_stats.values())
    total_dur = sum(s["total_dur"] for s in subj_stats.values())
    print(f"\n  总心拍数: ~{total_beats} (HR samples)")
    print(f"  总ECG时长: ~{total_dur:.0f} s ({total_dur/60:.1f} min)")
    
    # 检查 3 个文件确认信号
    sample_signals = set()
    for fmeta in all_files[:5]:
        try:
            r = load_heartcycle_file(fmeta["filepath"])
            for k in r:
                if r[k] is not None and not isinstance(r[k], str):
                    sample_signals.add(k)
        except Exception:
            pass
    print(f"  可用信号: {sorted(sample_signals)}")
    print(f"  ⚠️  SBP/DBP/MAP/SVR: 全部为 -1 (占位符, 不可用)")
    print(f"  ℹ️  所有文件 Load=0 (静息态)")
    
    # 3. 逐受试者明细
    print(f"\n  {'Subject':>7s}  {'Files':>6s}  {'Beats':>7s}  "
          f"{'ECG(s)':>7s}  {'Age':>5s}  {'BMI':>6s}  {'Sex':>4s}")
    print("  " + "-" * 56)
    for sid in sorted(subj_stats.keys()):
        s = subj_stats[sid]
        d = demos[sid]
        print(f"  {sid:>7s}  {s['n_files']:>6d}  {s['n_beats']:>7d}  "
              f"{s['total_dur']:>6.0f}s  {d['Age']:>4.0f}  {d['BMI']:>5.1f}  "
              f"{'F' if d['Sex']==0 else 'M':>4s}")
    
    # 4. 潜在问题
    print(f"\n  ── 潜在问题 ──")
    issues = []
    # 检查是否有文件缺失 ECG
    n_no_ecg = 0
    for fmeta in all_files:
        try:
            r = load_heartcycle_file(fmeta["filepath"])
            if r.get("ecg") is None or len(r["ecg"]) == 0:
                n_no_ecg += 1
        except Exception:
            n_no_ecg += 1
    if n_no_ecg > 0:
        issues.append(f"{n_no_ecg} 个文件无 ECG 信号")
    
    # BP 全部无效
    issues.append("SBP/DBP/MAP/SVR 全部 = -1 → bp 模块需从其他来源标定")
    # Load 全部为 0
    issues.append("所有文件 Load=0 (纯静息) → met 模块无法标定 E(D) 曲线")
    
    for i, iss in enumerate(issues, 1):
        print(f"    {i}. {iss}")
    
    print("\n" + "=" * 78)


def print_heartcycle_info(subject_id="CHC07"):
    print(load_heartcycle_subject(subject_id)["summary"])
def print_ppg_info(subject_id="S1"):
    """打印 PPG_FieldStudy 单个受试者概览。"""
    data = load_ppg_subject(subject_id)
    print(data["summary"])


def print_pamap2_info(subject_id=101, directory="Protocol"):
    """打印 PAMAP2 单个受试者概览。"""
    data = load_pamap2_subject(subject_id, directory)
    hr = data["hr_summary"]
    print("=" * 60)
    print(f"  PAMAP2 subject{subject_id} ({directory})")
    print("=" * 60)
    print(f"  总行数: {data['total_rows']:,}")
    print(f"  HR: [{hr['min_bpm']:.0f}, {hr['max_bpm']:.0f}] bpm, "
          f"均值={hr['mean_bpm']:.0f}, 有效率={hr['valid_ratio']:.1%}")
    print(f"  活动分布:")
    for _, row in data["activity_summary"].iterrows():
        print(f"    {row['activity_name']:20s}  {row['count']:>8d}  ({row['ratio']:.1%})")


# ============================================================
# 快速测试
# ============================================================
if __name__ == "__main__":
    # 1. 确保输出目录存在
    output_dir = os.path.join(_BASE_DIR, "data_exploration", "clean_data")
    os.makedirs(output_dir, exist_ok=True)

    # 2. 如果 pkl 文件不存在，构建并保存
    pkl_save_path = os.path.join(output_dir, "treadmill_dataset.pkl")
    if not os.path.exists(pkl_save_path):
        print("首次构建 treadmill_dataset.pkl ...")
        build_treadmill_dataset(pkl_save_path)

    # 3. 加载并检查
    # dataset = load_treadmill_dataset(pkl_save_path)
    # print(dataset[0]["id_test"])                    # '2_1'
    # print(dataset[0]["subject_info"])               # {'Sex': 0, 'Age': 33.8, 'BMI': 23.2}
    # print(dataset[0]["measures"]["HR"][:10])        # HR 前 10 个值
    # print(dataset[0]["measures"]["MET"][:10])  
    
    
    # PPG
    # print("\n>>> load_ppg_subject('S1')")
    # ppg = load_ppg_subject("S1")
    # print(ppg["summary"])
    
    # # PAMAP2
    # print("\n>>> load_pamap2_subject(101)")
    # pamap2 = load_pamap2_subject(101)
    # print(f"   shape={pamap2['data'].shape}")
    # print(f"   HR summary={pamap2['hr_summary']}")
    # print(f"   Activities: {len(pamap2['activity_summary'])} types")
    
    # print("\n✅ 所有加载函数自检通过。")
    pass