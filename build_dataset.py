"""
Step 3: 数据处理 — 校准上下文 + 四种场景 + Subject Embedding
==============================================================
将 treadmill_dataset.pkl 转为 PyTorch Dataset。

核心设计:
  每个 workout 随机采样 60s 校准段 (calibration context, HR+MET)
  target chunk 可部分与校准段重叠 → 重叠部分补零
  
  四种场景:
    A: 内部用户 + 有校准 (50%)  — CalibrationEncoder + SubjectEmbedding
    B: 内部用户 + 无校准 (20%)  — SubjectEmbedding + static
    C: 外部用户 + 有校准 (20%)  — CalibrationEncoder + static
    D: 外部用户 + 无校准 (10%)  — 仅 static

用法:
  python build_dataset.py
"""

import os, sys, json, pickle
from dataclasses import dataclass
from typing import Optional, List
import numpy as np
import pandas as pd
import torch
import torch.utils.data
from torch.utils.data import DataLoader
from pathlib import Path

# ---- 路径 ----
BASE_DIR = Path(__file__).resolve().parent
EXTRA_DIR = BASE_DIR / "extra_data"
TREADMILL_DIR = EXTRA_DIR / "Treadmill"
PKL_PATH = BASE_DIR / "data" / "clean_data" / "treadmill_dataset.pkl"
OUT_DIR  = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# 四种场景的采样比例 (A/B/C/D)
SCENE_WEIGHTS = [0.50, 0.20, 0.20, 0.10]


# ============================================================
# 0. Treadmill 原始数据 → pkl (内联自 data_exploration/data_loader.py)
# ============================================================
def _data_clean(df):
    """清洗单次测试: 去掉 HR 缺失 / <30 / >230 的行。"""
    n_before = len(df)
    df = df.dropna(subset=["HR"])
    df = df[(df["HR"] >= 30) & (df["HR"] <= 230)]
    if len(df) == 0:
        raise ValueError("清洗后无有效数据")
    return df


def _speed_to_met(speed_array):
    """Speed (km/h) → MET 线性插值 (跑步机校准表)。"""
    sk = np.array([0.0,6.6,7.3,8.2,9.1,9.9,10.8,11.3,12.1,12.9,13.8,14.5,16.1,17.7,19.3,20.9,22.5])
    mk = np.array([1.0,6.5,7.8,8.5,9.0,9.3,10.5,11.0,11.8,12.0,12.5,13.0,14.8,16.8,18.5,19.8,23.0])
    return np.interp(np.asarray(speed_array, dtype=np.float64), sk, mk)


def _segment_speed_phases(speeds):
    """按 Speed 划分 warm_up / ramp_up / drop_off。返回 (warmup_end, peak_idx)。"""
    n_bl = min(30, len(speeds))
    baseline = float(np.median(speeds[:n_bl]))
    w_end = next((i for i, s in enumerate(speeds) if s > baseline * 1.3), n_bl)
    peak = int(np.argmax(speeds))
    if w_end >= peak:
        w_end = max(30, len(speeds) // 10)
    if peak <= w_end:
        peak = len(speeds) - 1
    return w_end, peak


def build_treadmill_dataset(save_path=None):
    """遍历所有 ID_test，生成 list-of-dicts，保存为 pkl。"""
    if save_path is None:
        save_path = str(PKL_PATH)
    subj_raw = pd.read_csv(TREADMILL_DIR / "subject-info.csv")
    meas = pd.read_csv(TREADMILL_DIR / "test_measure.csv")
    all_ids = meas["ID_test"].unique()
    dataset = []
    for i, id_test in enumerate(all_ids):
        try:
            df = meas[meas["ID_test"] == id_test].copy()
            if df.empty:
                continue
            df = _data_clean(df).reset_index(drop=True)
            id_val = df["ID"].iloc[0]
            sr = subj_raw[subj_raw["ID"] == id_val].iloc[0]
            speeds = df["Speed"].values.astype(np.float64)
            met_all = _speed_to_met(speeds)
            hr_all = df["HR"].values.astype(np.float64)
            t_all = df["time"].values.astype(np.float64)
            w_end, peak = _segment_speed_phases(speeds)
            def _ph(i0, i1):
                return {"timestamps": t_all[i0:i1], "MET": met_all[i0:i1], "HR": hr_all[i0:i1]}
            dataset.append({
                "id_test": id_test, "id": int(id_val),
                "subject_info": {"Sex": int(sr["Sex"]), "Age": float(sr["Age"]),
                                 "BMI": float(sr["Weight"] / ((sr["Height"] / 100) ** 2))},
                "measures": {"warm_up": _ph(0, w_end), "ramp_up": _ph(w_end, peak),
                             "drop_off": _ph(peak, len(df))},
            })
        except Exception as e:
            print(f"跳过 {id_test}: {e}")
        if (i + 1) % 100 == 0:
            print(f"  已处理 {i+1}/{len(all_ids)}...")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"✅ 保存: {save_path} ({len(dataset)} 测试段)")
    return dataset


def load_treadmill_dataset(pkl_path=None):
    """加载预构建的 treadmill pkl。"""
    path = pkl_path or str(PKL_PATH)
    with open(path, "rb") as f:
        return pickle.load(f)


# ============================================================
# Config dataclass
# ============================================================
@dataclass
class HR2METDatasetConfig:
    subject_id_column: str = "subject_id"
    workout_id_column: str = "workout_id"
    heart_rate_column: str = "heart_rate"
    activity_columns: List[str] = None
    static_columns: List[str] = None
    time_column: str = "time"

    chunk_size: int = 180          # ◀── target 窗口长度s
    stride: int = 60               # ◀── 窗口步长s
    context_size: int = 180        # ◀── 校准段长度s

    def __post_init__(self):
        if self.activity_columns is None:
            self.activity_columns = ["met"]
        if self.static_columns is None:
            self.static_columns = ["age", "bmi", "sex"]


# ============================================================
# 1. 插值到 1Hz
# ============================================================
def interpolate_to_1hz(t_raw, hr_raw, met_raw):
    t_u, idx_u = np.unique(t_raw, return_inverse=True)
    hr_u  = np.bincount(idx_u, weights=hr_raw) / np.bincount(idx_u)
    met_u = np.bincount(idx_u, weights=met_raw) / np.bincount(idx_u)
    if len(t_u) < 2:
        return np.array([]), np.array([])
    t_grid = np.arange(np.ceil(t_u[0]), np.floor(t_u[-1]) + 1, 1.0)
    min_len = HR2METDatasetConfig.context_size + HR2METDatasetConfig.chunk_size
    if len(t_grid) < min_len:
        return np.array([]), np.array([])
    hr_1hz  = np.interp(t_grid, t_u, hr_u).astype(np.float32)
    met_1hz = np.interp(t_grid, t_u, met_u).astype(np.float32)
    return hr_1hz, met_1hz


# ============================================================
# 2. 构建 DataFrame
# ============================================================
def build_dataframe(dataset, phases=("ramp_up",)):
    rows = []
    for rec in dataset:
        sid = rec["subject_info"]
        for ph in phases:
            p = rec["measures"][ph]
            t_raw = np.asarray(p["timestamps"], dtype=np.float64)
            hr_1hz, met_1hz = interpolate_to_1hz(
                t_raw,
                np.asarray(p["HR"], dtype=np.float64),
                np.asarray(p["MET"], dtype=np.float64))
            if len(hr_1hz) == 0:
                continue
            rows.append({
                "subject_id": rec["id"],
                "workout_id": rec["id_test"],
                "heart_rate": hr_1hz,
                "met": met_1hz,
                "time": np.arange(len(hr_1hz), dtype=np.float32),
                "age": float(sid["Age"]),
                "bmi": float(sid["BMI"]),
                "sex": int(sid["Sex"]),
            })
    df = pd.DataFrame(rows)
    print(f"  DataFrame: {len(df)} workouts, columns={list(df.columns)}")
    return df


# ============================================================
# 3. 校准段 + chunk 生成工具
# ============================================================
def _sample_calibration(full_len, context_size, rng):
    """随机采样校准段起始位置。返回 (start, end)。"""
    max_start = full_len - context_size
    start = rng.integers(0, max_start + 1) if max_start >= 0 else 0
    return start, start + context_size


def _chunk_straddles_calibration(chunk_start, chunk_end, cal_start, cal_end):
    """检测 chunk 是否跨越校准段（两端非校准、中间校准）。"""
    return (chunk_start < cal_start) and (chunk_end > cal_end)


def _generate_chunks_with_calibration(hr_arr, met_arr, cal_start, cal_end,
                                       chunk_size, stride):
    """
    生成 target chunk 列表，与校准段重叠的部分补零。
    跳过跨越校准段的 chunk。
    
    Returns:
        list of (hr_chunk, met_chunk) 均为 (chunk_size,) float32
    """
    full_len = len(hr_arr)
    chunks_hr, chunks_met = [], []

    indices = list(range(0, full_len - chunk_size, stride))
    if indices and indices[-1] + chunk_size < full_len:
        indices.append(full_len - chunk_size)

    for start in indices:
        end = start + chunk_size

        # 跨越检测
        if _chunk_straddles_calibration(start, end, cal_start, cal_end):
            continue

        hr_c = hr_arr[start:end].copy()
        met_c = met_arr[start:end].copy()

        # 与校准段重叠部分补零
        if end > cal_start and start < cal_end:
            o_start = max(0, cal_start - start)
            o_end   = min(chunk_size, cal_end - start)
            hr_c[o_start:o_end] = 0.0
            met_c[o_start:o_end] = 0.0

        chunks_hr.append(hr_c)
        chunks_met.append(met_c)

    return chunks_hr, chunks_met


# ============================================================
# 4. PyTorch Dataset
# ============================================================
class HR2METDataset(torch.utils.data.Dataset):
    """
    __getitem__ 返回 dict:
        subject_id, workout_id, subject_idx, scene,
        hr_context:   (context_size,)  — 校准段 HR，场景 B/D 时全零
        met_context:  (context_size,)  — 校准段 MET
        heart_rate:   (chunk_size,)    — target HR 窗口
        activity:     (chunk_size,)    — target MET
        time:         (chunk_size,)    — 相对时间
        static:       (3,)            — Age, BMI, Sex (z-score)
    """

    def __init__(self, df: pd.DataFrame, config: HR2METDatasetConfig,
                 hr_mean=0.0, hr_std=1.0, met_mean=0.0, met_std=1.0,
                 age_mean=0.0, age_std=1.0, bmi_mean=0.0, bmi_std=1.0,
                 subject_id_to_idx: dict = None):
        self.config = config
        self.df = df.copy()
        self.rng = np.random.default_rng(RANDOM_SEED)
        self._scene_rng = np.random.default_rng(RANDOM_SEED + 1)

        # 标准化
        self.hr_mean, self.hr_std = hr_mean, hr_std
        self.met_mean, self.met_std = met_mean, met_std
        self.age_mean, self.age_std = age_mean, age_std
        self.bmi_mean, self.bmi_std = bmi_mean, bmi_std
        self.cs = config.chunk_size
        self.ctx_sz = config.context_size
        self.stride = config.stride

        # subject_idx 映射
        if subject_id_to_idx is None:
            all_ids = sorted(df["subject_id"].unique())
            subject_id_to_idx = {sid: i for i, sid in enumerate(all_ids)}
        self.subject_id_to_idx = subject_id_to_idx
        self.n_subjects = len(subject_id_to_idx)

        # 收集所有样本
        self.samples = []  # list of dicts
        self._prepare_data()

    def _norm(self, val, mean, std):
        return (val - mean) / std

    def _prepare_data(self):
        for i in range(len(self.df)):
            row = self.df.iloc[i]
            subj_id = row[self.config.subject_id_column]
            w_id    = row[self.config.workout_id_column]
            hr_arr  = np.array(row[self.config.heart_rate_column])
            met_arr = np.array(row[self.config.activity_columns[0]])
            full_len = len(hr_arr)

            # 静态特征
            age_n = self._norm(float(row["age"]), self.age_mean, self.age_std)
            bmi_n = self._norm(float(row["bmi"]), self.bmi_mean, self.bmi_std)
            sex_v = float(row["sex"])
            static = np.array([age_n, bmi_n, sex_v], dtype=np.float32)

            # subject_idx
            subj_idx = self.subject_id_to_idx.get(subj_id, -1)

            # 随机采样校准段
            cal_s, cal_e = _sample_calibration(full_len, self.ctx_sz, self.rng)
            hr_calib = hr_arr[cal_s:cal_e]
            met_calib = met_arr[cal_s:cal_e]

            # 生成 target chunks
            chunks_hr, chunks_met = _generate_chunks_with_calibration(
                hr_arr, met_arr, cal_s, cal_e, self.cs, self.stride)

            if not chunks_hr:
                continue

            # 标准化校准段
            hr_calib_n = self._norm(hr_calib, self.hr_mean, self.hr_std)
            met_calib_n = self._norm(met_calib, self.met_mean, self.met_std)
            zeros_ctx = np.zeros(self.ctx_sz, dtype=np.float32)

            # 为每个 chunk 生成 4 种场景样本
            for hr_c, met_c in zip(chunks_hr, chunks_met):
                hr_n = self._norm(hr_c, self.hr_mean, self.hr_std)
                met_n = self._norm(met_c, self.met_mean, self.met_std)
                time_rel = np.arange(self.cs, dtype=np.float32) / self.cs

                base = {
                    "subject_id": subj_id, "workout_id": w_id,
                    "heart_rate": hr_n.astype(np.float32),
                    "activity": met_n.astype(np.float32),
                    "time": time_rel, "static": static,
                }

                # A: 内部 + 校准
                self.samples.append({**base,
                    "scene": 0, "subject_idx": subj_idx,
                    "hr_context": hr_calib_n.astype(np.float32),
                    "met_context": met_calib_n.astype(np.float32)})

                # B: 内部 + 无校准
                self.samples.append({**base,
                    "scene": 1, "subject_idx": subj_idx,
                    "hr_context": zeros_ctx, "met_context": zeros_ctx})

                # C: 外部 + 校准
                self.samples.append({**base,
                    "scene": 2, "subject_idx": -1,
                    "hr_context": hr_calib_n.astype(np.float32),
                    "met_context": met_calib_n.astype(np.float32)})

                # D: 外部 + 无校准
                self.samples.append({**base,
                    "scene": 3, "subject_idx": -1,
                    "hr_context": zeros_ctx, "met_context": zeros_ctx})

    def __getitem__(self, i):
        # 按场景比例随机采样
        scene = self._scene_rng.choice(4, p=SCENE_WEIGHTS)
        # 找到该场景的样本 (同一 chunk 的 4 种变体中选一个)
        base_i = (i // 4) * 4  # 同一 chunk 的起始索引
        idx = min(base_i + scene, len(self.samples) - 1)
        return self.samples[idx]

    def __len__(self):
        # 有效样本数 = 4 场景平均
        return len(self.samples)


# ============================================================
# 5. Collate function
# ============================================================
def hr2met_collate_fn(batch):
    res = {}
    for k in batch[0]:
        if k in ["heart_rate", "activity", "time",
                 "hr_context", "met_context"]:
            lengths = [len(a[k]) for a in batch]
            if len(set(lengths)) == 1:
                res[k] = torch.stack([torch.as_tensor(a[k]) for a in batch])
            else:
                res[k] = torch.nn.utils.rnn.pad_sequence(
                    [torch.as_tensor(a[k]) for a in batch], batch_first=True)
        elif k in ["static"]:
            res[k] = torch.as_tensor(np.array([a[k] for a in batch]))
        elif k in ["subject_idx", "scene"]:
            res[k] = torch.as_tensor(np.array([a[k] for a in batch]))
        else:
            res[k] = [a[k] for a in batch]
    return res


# ============================================================
# 6. Dataloader 工厂
# ============================================================
def make_dataloaders(train_ds, val_ds, test_ds, batch_size=256):
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              collate_fn=hr2met_collate_fn,
                              shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size,
                              collate_fn=hr2met_collate_fn,
                              shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=batch_size,
                              collate_fn=hr2met_collate_fn,
                              shuffle=False)
    return train_loader, val_loader, test_loader


# ============================================================
# 7. 主流程
# ============================================================
def main():
    print("=" * 60)
    print("  Step 3: 数据处理 (Calibration + 4 Scenes)")
    print("=" * 60)
    
    print("\n构建 treadmill 数据集...")
    if not PKL_PATH.exists():
        build_treadmill_dataset(str(PKL_PATH))

    print(f"\n加载 {PKL_PATH}...")
    dataset = load_treadmill_dataset(str(PKL_PATH))
    print(f"  加载 {len(dataset)} 个测试段")

    print("\n插值到 1Hz + 构建 DataFrame...")
    df_all = build_dataframe(dataset)

    # 按 ID 划分
    all_ids = sorted(df_all["subject_id"].unique())
    n = len(all_ids)
    rng = np.random.default_rng(RANDOM_SEED)
    shuffled = rng.permutation(all_ids)
    n_train = int(n * 0.70)
    n_val   = int(n * 0.15)
    train_ids = set(shuffled[:n_train])
    val_ids   = set(shuffled[n_train:n_train + n_val])
    test_ids  = set(shuffled[n_train + n_val:])

    df_train = df_all[df_all["subject_id"].isin(train_ids)].copy()
    df_val   = df_all[df_all["subject_id"].isin(val_ids)].copy()
    df_test  = df_all[df_all["subject_id"].isin(test_ids)].copy()
    print(f"\n  受试者: {n} → Train {len(train_ids)} / Val {len(val_ids)} / Test {len(test_ids)}")
    print(f"  Workouts: Train {len(df_train)} / Val {len(df_val)} / Test {len(df_test)}")

    # 标准化统计量 (训练集)
    all_hr  = np.concatenate([np.array(v) for v in df_train["heart_rate"]])
    all_met = np.concatenate([np.array(v) for v in df_train["met"]])
    hr_mean, hr_std   = float(all_hr.mean()), float(all_hr.std())
    met_mean, met_std  = float(all_met.mean()), float(all_met.std())
    age_mean, age_std  = float(df_train["age"].mean()), float(df_train["age"].std())
    bmi_mean, bmi_std  = float(df_train["bmi"].mean()), float(df_train["bmi"].std())

    norm_stats = {
        "hr_mean": hr_mean, "hr_std": hr_std,
        "met_mean": met_mean, "met_std": met_std,
        "age_mean": age_mean, "age_std": age_std,
        "bmi_mean": bmi_mean, "bmi_std": bmi_std,
    }
    with open(OUT_DIR / "norm_stats.json", "w") as f:
        json.dump(norm_stats, f, indent=2)
    print(f"\n  标准化: HR μ={hr_mean:.1f} σ={hr_std:.1f} | MET μ={met_mean:.2f} σ={met_std:.2f}")

    # subject_idx 映射 (全局)
    all_ids_global = sorted(df_all["subject_id"].unique())
    subject_id_to_idx = {sid: i for i, sid in enumerate(all_ids_global)}
    print(f"  Subject 总数: {len(subject_id_to_idx)}")

    # 构建 Dataset
    config = HR2METDatasetConfig()
    train_ds = HR2METDataset(df_train, config, hr_mean, hr_std, met_mean, met_std,
                             age_mean, age_std, bmi_mean, bmi_std, subject_id_to_idx)
    val_ds   = HR2METDataset(df_val,   config, hr_mean, hr_std, met_mean, met_std,
                             age_mean, age_std, bmi_mean, bmi_std, subject_id_to_idx)
    test_ds  = HR2METDataset(df_test,  config, hr_mean, hr_std, met_mean, met_std,
                             age_mean, age_std, bmi_mean, bmi_std, subject_id_to_idx)
    print(f"\n  Dataset (含4场景): Train {len(train_ds):,} / Val {len(val_ds):,} / Test {len(test_ds):,} samples")

    # 场景分布
    for name, ds in [("Train", train_ds), ("Val", val_ds), ("Test", test_ds)]:
        scenes = np.array([s["scene"] for s in ds.samples])
        counts = [int(np.sum(scenes == i)) for i in range(4)]
        print(f"    {name} scenes A/B/C/D: {counts}")

    # DataLoader 验证
    train_loader, val_loader, test_loader = make_dataloaders(train_ds, val_ds, test_ds, batch_size=64)
    batch = next(iter(train_loader))
    print(f"\n  Batch keys: {list(batch.keys())}")
    for k in ["heart_rate", "activity", "time", "hr_context", "met_context", "static", "subject_idx", "scene"]:
        print(f"    {k:14s}: {batch[k].shape}")

    # 保存
    print("\n保存样本数据...")
    pickle.dump({
        "train_samples": train_ds.samples,
        "val_samples": val_ds.samples,
        "test_samples": test_ds.samples,
    }, open(OUT_DIR / "samples.pkl", "wb"))
    
    # 保存 config 为 JSON (供 train.py 读取)
    json.dump({"chunk_size": config.chunk_size, "stride": config.stride,
               "context_size": config.context_size},
              open(OUT_DIR / "dataset_config.json", "w"))
    
    torch.save({"train_df": df_train, "val_df": df_val, "test_df": df_test,
                "norm_stats": norm_stats, "config": config,
                "subject_id_to_idx": subject_id_to_idx},
               OUT_DIR / "dataset.pt")
    print(f"  → 保存到 {OUT_DIR}/")
    print("\n" + "=" * 60)
    print("  Step 3 完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
