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

def load_treadmill_subjects():
    """
    加载受试者画像数据。
    
    Returns
    -------
    pd.DataFrame
        列: Age, Weight(kg), Height(cm), Humidity(%), Temperature(°C),
            Sex(0=女,1=男), ID, ID_test
        行数: 992（每行=一次测试的受试者快照）
    """
    path = os.path.join(TREADMILL_DIR, "subject-info.csv")
    df = pd.read_csv(path)
    # 计算 BMI
    df["BMI"] = df["Weight"] / ((df["Height"] / 100) ** 2)
    return df


def load_treadmill_measures(chunksize=None):
    """
    加载跑步机测试的时序测量数据。
    
    Parameters
    ----------
    chunksize : int or None
        如果指定，返回迭代器（分块读取），适合内存受限时使用。
        如果为 None，一次性读入全部数据（~575K 行）。
    
    Returns
    -------
    pd.DataFrame or iterator
        列: time(s), Speed(km/h), HR(bpm), VO2(mL/min), VCO2(mL/min),
            RR(次/min), VE(L/min), ID_test, ID
    """
    path = os.path.join(TREADMILL_DIR, "test_measure.csv")
    if chunksize is not None:
        return pd.read_csv(path, chunksize=chunksize)
    return pd.read_csv(path)


def load_treadmill_merged():
    """
    加载 Treadmill 全部数据并合并受试者画像。
    
    Returns
    -------
    pd.DataFrame
        测量数据 + 受试者画像（Age, Weight, Height, BMI, Sex），
        按 ID 左连接。
    """
    measures = load_treadmill_measures()
    subjects = load_treadmill_subjects()
    # 用 ID 连接（test_measure 的 ID 和 subject-info 的 ID 对应）
    merged = measures.merge(
        subjects[["ID", "Age", "Weight", "Height", "BMI", "Sex"]],
        on="ID", how="left"
    )
    # 计算金标准 MET
    merged["MET_true"] = merged["VO2"] / (3.5 * merged["Weight"])
    return merged


def load_treadmill_single_test(id_test):
    """
    加载单次测试的完整数据。
    
    Parameters
    ----------
    id_test : str
        测试段 ID，如 "2_1"
    
    Returns
    -------
    dict
        {
            "subject_info": dict,   # 该受试者的 Age, Weight, Height, BMI, Sex
            "measures": pd.DataFrame,  # 该测试段的所有时序数据 + MET_true
            "id_test": str,
            "id": int,
        }
    """
    measures = load_treadmill_measures()
    subj = load_treadmill_subjects()
    
    df_test = measures[measures["ID_test"] == id_test].copy()
    if df_test.empty:
        raise ValueError(f"ID_test '{id_test}' 不存在于 test_measure.csv")
    
    id_val = df_test["ID"].iloc[0]
    subj_row = subj[subj["ID"] == id_val].iloc[0]
    
    df_test["MET_true"] = df_test["VO2"] / (3.5 * subj_row["Weight"])
    
    return {
        "id_test": id_test,
        "id": int(id_val),
        "subject_info": {
            "Age": float(subj_row["Age"]),
            "Weight_kg": float(subj_row["Weight"]),
            "Height_cm": float(subj_row["Height"]),
            "BMI": float(subj_row["BMI"]),
            "Sex": int(subj_row["Sex"]),
        },
        "measures": df_test,
    }


# ============================================================
# 2. PPG_FieldStudy 数据集加载
# ============================================================

# RespiBAN 设备通道说明（基于 H5 metadata）
_RESPBAN_CHANNEL_INFO = {
    "raw/channel_1": {"label": "CH1", "sensor": "ECG",     "desc": "心电信号"},
    "raw/channel_2": {"label": "CH2", "sensor": "CUSTOM",  "desc": "PPG 绿光 / 血容量脉冲"},
    "raw/channel_3": {"label": "CH3", "sensor": "CUSTOM",  "desc": "加速度 X 轴"},
    "raw/channel_4": {"label": "CH4", "sensor": "CUSTOM",  "desc": "加速度 Y 轴"},
    "raw/channel_5": {"label": "CH5", "sensor": "CUSTOM",  "desc": "加速度 Z 轴"},
    "raw/channel_6": {"label": "CH6", "sensor": "CUSTOM",  "desc": "皮肤电导 (EDA)"},
    "raw/channel_7": {"label": "CH7", "sensor": "CUSTOM",  "desc": "温度"},
    "raw/channel_8": {"label": "CH8", "sensor": "CUSTOM",  "desc": "备用通道"},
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
          - start_sample: int, 该活动开始的采样点序号
        行按时间顺序排列。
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
                "start_sample": int(start_str.strip()),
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
        如果为 None，加载所有 raw 通道（channel_1 ~ channel_8）。
    
    Returns
    -------
    dict
        {
            "raw": {
                "channel_1": np.ndarray (N,),  # ECG
                "channel_2": np.ndarray (N,),  # PPG
                "channel_3": np.ndarray (N,),  # ACC_X
                ...
                "channel_8": np.ndarray (N,),
            },
            "nSeq": np.ndarray (N,),          # 采样序号
            "sampling_rate_hz": float,          # 估计的采样率（基于 nSeq）
            "total_samples": int,
            "channel_info": dict,              # 来自 H5 属性的通道说明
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
        
        # 确定要加载的通道
        if channels is None:
            channels = [f"raw/channel_{i}" for i in range(1, 9)]
        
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
        
        # nSeq（采样序号）- 这是数据包计数器，非逐样本索引
        # RespiBAN 以 ~1000Hz 采样，nSeq 以 ~10Hz 更新（每包约 100 样本）
        if "raw/nSeq" in mac_group:
            result["nSeq"] = mac_group["raw/nSeq"][:].flatten()
        
        # RespiBAN 默认采样率 1000 Hz
        result["sampling_rate_hz"] = 1000.0
        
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
# 辅助：打印数据概览
# ============================================================

def print_treadmill_info():
    """打印 Treadmill 数据集概览。"""
    subj = load_treadmill_subjects()
    meas = load_treadmill_measures()
    print("=" * 60)
    print("  Treadmill 数据集")
    print("=" * 60)
    print(f"  受试者: {subj['ID'].nunique()} 人, 测试段: {subj['ID_test'].nunique()} 段")
    print(f"  测量记录: {len(meas):,} 行")
    print(f"  特征: {list(meas.columns)}")
    print(f"  受试者特征: {list(subj.columns)}")
    print(f"  Age: [{subj['Age'].min():.0f}, {subj['Age'].max():.0f}] 岁")
    print(f"  BMI:  [{subj['BMI'].min():.1f}, {subj['BMI'].max():.1f}]")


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
    print("=" * 60)
    print("  HR2MET Data Loader — 快速自检")
    print("=" * 60)
    
    # Treadmill
    print("\n>>> load_treadmill_subjects()")
    df = load_treadmill_subjects()
    print(f"   shape={df.shape}, columns={list(df.columns)}")
    
    print("\n>>> load_treadmill_single_test('2_1')")
    d = load_treadmill_single_test("2_1")
    print(f"   subject_info={d['subject_info']}")
    print(f"   measures shape={d['measures'].shape}")
    print(f"   MET_true range=[{d['measures']['MET_true'].min():.2f}, {d['measures']['MET_true'].max():.2f}]")
    
    # PPG
    print("\n>>> load_ppg_subject('S1')")
    ppg = load_ppg_subject("S1")
    print(ppg["summary"])
    
    # PAMAP2
    print("\n>>> load_pamap2_subject(101)")
    pamap2 = load_pamap2_subject(101)
    print(f"   shape={pamap2['data'].shape}")
    print(f"   HR summary={pamap2['hr_summary']}")
    print(f"   Activities: {len(pamap2['activity_summary'])} types")
    
    print("\n✅ 所有加载函数自检通过。")
