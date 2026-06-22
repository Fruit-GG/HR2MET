"""
Step 3.5: PAMAP2 + PPG_FieldStudy 数据适配器
=============================================
将两个外部数据集统一为 treadmill_dataset.pkl 格式，供模型评估使用。

输出格式 (每个 record 为 dict):
  {
    "id_test": "PAMAP2_subject101" / "PPG_S1",
    "id": 外部统一编号,
    "subject_info": {"Age": float, "BMI": float, "Sex": 0/1},
    "measures": {
      "full": {"timestamps": [], "HR": [], "MET": []}
    }
  }

MET 映射:
  PAMAP2: activity_id → MET (基于 2011 Compendium)
  PPG:     activity_label → MET (基于 2024 Adult Compendium)

用法:
  python data_adapters.py
"""

import os, pickle, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import interp1d

BASE_DIR = Path(__file__).resolve().parent
EXTRA_DIR = BASE_DIR / "extra_data"
OUT_DIR = BASE_DIR / "data" / "external"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- MET 映射表 ----

# PAMAP2: activity_id → MET (2011 Compendium)
# 参考: extra_data/PAMAP2_Dataset/PerformedActivitiesSummary.pdf
PAMAP2_MET_MAP = {
    0:  1.0,  # transient / other
    1:  1.0,  # lying
    2:  1.3,  # sitting (07021)
    3:  1.8,  # standing (07041)
    4:  3.5,  # walking, self-paced ~4 km/h (17170)
    5:  8.0,  # running, general ~8 km/h (12040)
    6:  6.8,  # cycling, moderate effort (01020)
    7:  4.8,  # nordic walking (12150)
    9:  1.0,  # watching TV (07030)
    10: 1.5,  # computer work (11580)
    11: 2.0,  # car driving (16010)
    12: 8.0,  # ascending stairs, moderate (17128)
    13: 3.5,  # descending stairs (17130)
    16: 3.3,  # vacuum cleaning (05020)
    17: 1.8,  # ironing (05064)
    18: 2.0,  # folding laundry (05056)
    19: 3.0,  # house cleaning, general (05030)
    20: 7.0,  # playing soccer, casual (15650)
    24: 10.0, # rope jumping, moderate (15560)
}

# PPG: activity_label → MET (2024 Adult Compendium)
# 参考: data_exploration/data_loader.py §PPG_ACTIVITY_MET
PPG_MET_MAP = {
    0: 1.0,  # transient → fallback 1.0 (transition period)
    1: 1.0,  # sitting (09030)
    2: 7.5,  # stairs (17138)
    3: 4.0,  # table soccer → table tennis (15660)
    4: 6.8,  # cycling ~19 km/h (01020)
    5: 2.0,  # driving (16010)
    6: 1.5,  # lunch break → eating, sitting (13030)
    7: 3.8,  # walking ~3 mph (20037)
    8: 1.3,  # working → computer work (11582)
}


# ============================================================
# PAMAP2
# ============================================================
def process_pamap2():
    """处理 PAMAP2 所有 Protocol 受试者，输出 treadmill 格式 records。"""
    print("=== 处理 PAMAP2 ===")
    records = []
    proto_dir = EXTRA_DIR / "PAMAP2_Dataset" / "Protocol"

    for fpath in sorted(proto_dir.glob("subject*.dat")):
        sid = fpath.stem.replace("subject", "")
        data = np.loadtxt(fpath)
        # data columns: ts, activity_id, HR, ... (54 cols)
        ts = data[:, 0]
        act_id = data[:, 1]
        hr = data[:, 2]

        # 1. HR 插值到 1Hz (原始 ~9Hz，大量 NaN)
        mask_hr = ~np.isnan(hr)
        if mask_hr.sum() < 10:
            continue
        ts_hr = ts[mask_hr]
        hr_vals = hr[mask_hr]
        t_new = np.arange(np.ceil(ts[0]), np.floor(ts[-1]), 1.0)
        hr_1hz = interp1d(ts_hr, hr_vals, kind="linear",
                          bounds_error=False, fill_value="extrapolate")(t_new)
        hr_1hz = np.clip(hr_1hz, 30, 250)

        # 2. 活动标签插值到 1Hz
        act_1hz = interp1d(ts, act_id, kind="nearest",
                           bounds_error=False, fill_value="extrapolate")(t_new)

        # 3. 活动标签 → MET
        met_1hz = np.array([PAMAP2_MET_MAP.get(int(a), 1.0) for a in act_1hz])

        # 4. 构造 record (PAMAP2 无 Age/BMI/Sex 信息)
        records.append({
            "id_test": f"PAMAP2_{sid}",
            "id": 1000 + int(sid),
            "subject_info": {"Age": 30.0, "BMI": 25.0, "Sex": 1},
            "measures": {
                "full": {
                    "timestamps": t_new.tolist(),
                    "HR": hr_1hz.astype(np.float32).tolist(),
                    "MET": met_1hz.astype(np.float32).tolist(),
                }
            }
        })
        print(f"  PAMAP2_{sid}: {len(t_new)}s, HR=[{hr_1hz.min():.0f},{hr_1hz.max():.0f}], "
              f"MET=[{met_1hz.min():.1f},{met_1hz.max():.1f}]")

    return records


# ============================================================
# PPG_FieldStudy
# ============================================================
def process_ppg():
    """处理 PPG_FieldStudy 所有受试者，输出 treadmill 格式 records。"""
    print("\n=== 处理 PPG_FieldStudy ===")
    records = []
    ppg_dir = EXTRA_DIR / "PPG_FieldStudy"

    for sdir in sorted(ppg_dir.glob("S*")):
        if not sdir.is_dir():
            continue
        sname = sdir.name
        pkl_path = sdir / f"{sname}.pkl"
        if not pkl_path.exists():
            continue

        with open(pkl_path, "rb") as f:
            d = pickle.load(f, encoding="latin1")

        # --- 受试者信息 ---
        q = d["questionnaire"]
        age = float(q["AGE"])
        height_cm = float(q["HEIGHT"])
        weight_kg = float(q["WEIGHT"])
        bmi = weight_kg / ((height_cm / 100) ** 2)
        gender_str = q["Gender"].strip().lower()
        sex = 0 if gender_str == "f" else 1

        # --- HR (label, 每 8s 一个值, 2s 滑动) → 1Hz ---
        hr_label = d["label"].flatten()  # (L,) HR values
        t_hr = np.arange(len(hr_label)) * 2.0 + 4.0  # 窗口中心时间
        t_end = t_hr[-1] + 4
        t_new = np.arange(0, t_end, 1.0)
        hr_1hz = interp1d(t_hr, hr_label, kind="linear",
                          bounds_error=False, fill_value="extrapolate")(t_new)
        hr_1hz = np.clip(hr_1hz, 30, 250)

        # --- 活动标签 (4Hz) → 1Hz ---
        act_raw = d["activity"].flatten()  # (M,) values 0-8
        t_act = np.arange(len(act_raw)) / 4.0
        act_1hz = interp1d(t_act, act_raw, kind="nearest",
                           bounds_error=False, fill_value="extrapolate")(t_new[:len(hr_1hz)])

        # --- 活动标签 → MET ---
        met_1hz = np.array([PPG_MET_MAP.get(int(a), 1.0) for a in act_1hz])

        # 对齐长度
        min_len = min(len(t_new), len(hr_1hz), len(met_1hz))
        t_new = t_new[:min_len]
        hr_1hz = hr_1hz[:min_len]
        met_1hz = met_1hz[:min_len]

        records.append({
            "id_test": f"PPG_{sname}",
            "id": 2000 + int(sname[1:]),
            "subject_info": {"Age": age, "BMI": bmi, "Sex": sex},
            "measures": {
                "full": {
                    "timestamps": t_new.tolist(),
                    "HR": hr_1hz.astype(np.float32).tolist(),
                    "MET": met_1hz.astype(np.float32).tolist(),
                }
            }
        })
        print(f"  PPG_{sname}: {min_len}s, Age={age:.0f}, BMI={bmi:.1f}, Sex={sex}, "
              f"HR=[{hr_1hz.min():.0f},{hr_1hz.max():.0f}], "
              f"MET=[{met_1hz.min():.1f},{met_1hz.max():.1f}]")

    return records


# ============================================================
# Main
# ============================================================
def main():
    pamap2_records = process_pamap2()
    ppg_records = process_ppg()

    all_records = pamap2_records + ppg_records
    print(f"\n总计: {len(pamap2_records)} PAMAP2 + {len(ppg_records)} PPG "
          f"= {len(all_records)} records")

    out_path = OUT_DIR / "external_dataset.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(all_records, f)
    print(f"\n→ 保存到 {out_path}")


if __name__ == "__main__":
    main()
