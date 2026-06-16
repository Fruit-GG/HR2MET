"""
Step 3.1: 数据处理 — 参照 ode/data.py 的 WorkoutDataset 模式
================================================================
将 treadmill_dataset.pkl 转为 PyTorch Dataset，遵循 Apple ODE 的数据组织方式。

流水线:
  1. 加载 pkl → 对每个 ID_test 的 ramp_up 插值到 1Hz
  2. 构建 DataFrame (每行 = 一个 ID_test)
  3. 按 ID 划分 70/15/15
  4. HR2METDataset: chunk-based 采样 + collate
  5. 保存标准化统计量

用法:
  /home/ljp/miniconda3/envs/apple-model/bin/python step3_data.py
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
sys.path.insert(0, str(BASE_DIR / "data_exploration"))
from data_loader import load_treadmill_dataset

PKL_PATH = BASE_DIR / "data_exploration" / "clean_data" / "treadmill_dataset.pkl"
OUT_DIR  = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42


# ============================================================
# Config dataclass (参照 WorkoutDatasetConfig)
# ============================================================
@dataclass
class HR2METDatasetConfig:
    """
    HR2MET 数据集配置。
    
    参照 WorkoutDatasetConfig，适配 HR→MET 场景:
      - heart_rate_column: 输入的 HR 时间序列
      - activity_columns:  输出的 MET 时间序列 (原 Apple 代码中是输入活动量)
      - static_columns:    个体静态特征 (Age, BMI, Sex)，类似 weather
      - chunk_size: 滑动窗口长度 (samples)
      - stride:     窗口步长
    """
    subject_id_column: str = "subject_id"
    workout_id_column: str = "workout_id"
    heart_rate_column: str = "heart_rate"
    activity_columns: List[str] = None       # MET target
    static_columns: List[str] = None         # Age, BMI, Sex
    time_column: str = "time"
    
    chunk_size: Optional[int] = 30   # ◀── 改窗口长度只需改这里
    stride: Optional[int] = 5        # ◀── 改步长只需改这里
    
    def __post_init__(self):
        if self.activity_columns is None:
            self.activity_columns = ["met"]
        if self.static_columns is None:
            self.static_columns = ["age", "bmi", "sex"]


# ============================================================
# 1. 插值到 1Hz
# ============================================================
def interpolate_to_1hz(t_raw, hr_raw, met_raw):
    """去重 + 线性插值到 uniform 1Hz。"""
    # 对重复时间戳取均值
    t_u, idx_u = np.unique(t_raw, return_inverse=True)
    hr_u  = np.bincount(idx_u, weights=hr_raw) / np.bincount(idx_u)
    met_u = np.bincount(idx_u, weights=met_raw) / np.bincount(idx_u)
    
    if len(t_u) < 2:
        return np.array([]), np.array([])
    
    t_grid = np.arange(np.ceil(t_u[0]), np.floor(t_u[-1]) + 1, 1.0)
    if len(t_grid) < 32:
        return np.array([]), np.array([])
    
    hr_1hz  = np.interp(t_grid, t_u, hr_u).astype(np.float32)
    met_1hz = np.interp(t_grid, t_u, met_u).astype(np.float32)
    return hr_1hz, met_1hz


# ============================================================
# 2. 构建 DataFrame (每行 = 一个 ID_test，参照 Apple 格式)
# ============================================================
def build_dataframe(dataset, phases=("ramp_up",)):
    """
    将 pkl 转为 DataFrame，每行包含一个 ID_test 的完整时序数组。
    
    Returns:
        df: columns = [subject_id, workout_id, heart_rate, met, time, age, bmi, sex]
    """
    rows = []
    for rec in dataset:
        sid = rec["subject_info"]
        subj_id = rec["id"]
        id_test = rec["id_test"]
        
        for ph in phases:
            p = rec["measures"][ph]
            t_raw = np.asarray(p["timestamps"], dtype=np.float64)
            if len(t_raw) < 35:
                continue
            
            hr_1hz, met_1hz = interpolate_to_1hz(
                t_raw,
                np.asarray(p["HR"], dtype=np.float64),
                np.asarray(p["MET"], dtype=np.float64),
            )
            if len(hr_1hz) < 32:
                continue
            
            rows.append({
                "subject_id": subj_id,
                "workout_id": id_test,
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
# 3. PyTorch Dataset (参照 WorkoutDataset)
# ============================================================
class HR2METDataset(torch.utils.data.Dataset):
    """
    HR→MET 数据集，组织方式参照 WorkoutDataset。
    
    每个 workout 的时序数据被切分为固定长度的 chunk (chunk_size=30, stride=5)。
    
    __getitem__ 返回 dict:
        subject_id, workout_id,
        heart_rate: (chunk_size,)       — 输入 HR 窗口
        activity:   (chunk_size,)       — MET target (一维)
        time:       (chunk_size,)       — 相对时间 [0/30, 1/30, ..., 29/30] (ODE solver 用)
        static:     (3,)               — Age, BMI, Sex (z-score)
    """

    def __init__(self, df: pd.DataFrame, config: HR2METDatasetConfig,
                 hr_mean: float = 0.0, hr_std: float = 1.0,
                 met_mean: float = 0.0, met_std: float = 1.0,
                 age_mean: float = 0.0, age_std: float = 1.0,
                 bmi_mean: float = 0.0, bmi_std: float = 1.0):
        self.config = config
        self.df = df.copy()
        
        # 标准化参数
        self.hr_mean, self.hr_std = hr_mean, hr_std
        self.met_mean, self.met_std = met_mean, met_std
        self.age_mean, self.age_std = age_mean, age_std
        self.bmi_mean, self.bmi_std = bmi_mean, bmi_std
        
        self.chunk_size = config.chunk_size
        self.stride = config.stride
        
        self.subject_ids = []
        self.workout_ids = []
        self.heart_rates = []
        self.activity = []
        self.times = []
        self.statics = []
        
        self._prepare_data()
    
    def _add_chunk(self, subject_id, workout_id, hr_arr, met_arr,
                   static_arr, start, end):
        self.subject_ids.append(subject_id)
        self.workout_ids.append(workout_id)
        # 标准化: HR/MET → z-score; time → 相对时间 / chunk_size (ODE 用, [0, 1))
        hr_chunk = (hr_arr[start:end] - self.hr_mean) / self.hr_std
        met_chunk = (met_arr[start:end] - self.met_mean) / self.met_std
        self.heart_rates.append(hr_chunk.astype(np.float32))
        self.activity.append(met_chunk.astype(np.float32))          # (30,) 一维
        # 每个 chunk 用独立的相对时间 [0/30, 1/30, ..., 29/30]
        self.times.append((np.arange(self.chunk_size, dtype=np.float32) / self.chunk_size))
        self.statics.append(static_arr.astype(np.float32))
    
    def _prepare_data(self):
        for i in range(len(self.df)):
            row = self.df.iloc[i]
            subject_id = row[self.config.subject_id_column]
            workout_id = row[self.config.workout_id_column]
            hr_arr  = np.array(row[self.config.heart_rate_column])
            met_arr = np.array(row[self.config.activity_columns[0]])

            # 静态特征标准化
            age = (float(row["age"]) - self.age_mean) / self.age_std
            bmi = (float(row["bmi"]) - self.bmi_mean) / self.bmi_std
            sex = float(row["sex"])
            static_arr = np.array([age, bmi, sex])
            
            full_len = len(hr_arr)
            
            # chunk 采样 (参照 WorkoutDataset.prepare_data)
            indices = list(range(0, full_len - self.chunk_size, self.stride))
            if indices and indices[-1] + self.chunk_size < full_len:
                indices.append(full_len - self.chunk_size)
            indices = torch.LongTensor(indices)
            
            for j in indices:
                j = int(j)
                self._add_chunk(subject_id, workout_id,
                               hr_arr, met_arr, static_arr,
                               j, j + self.chunk_size)
        
        self.subject_ids = np.array(self.subject_ids)
        self.workout_ids = np.array(self.workout_ids)
        self.heart_rates = np.array(self.heart_rates)
        self.activity = np.array(self.activity)
        self.times = np.array(self.times)
        self.statics = np.array(self.statics)
    
    def __getitem__(self, i):
        return {
            "subject_id": self.subject_ids[i],
            "workout_id": self.workout_ids[i],
            "heart_rate": self.heart_rates[i],
            "activity": self.activity[i],
            "time": self.times[i],
            "static": self.statics[i],
        }
    
    def __len__(self):
        return len(self.subject_ids)


# ============================================================
# 4. Collate function (参照 workout_dataset_collate_fn)
# ============================================================
def hr2met_collate_fn(batch):
    """自定义 collate: 对齐变长序列 (虽然我们固定 chunk_size，预留灵活性)。"""
    res = {}
    for k in batch[0]:
        if k in ["heart_rate", "activity", "time"]:
            lengths = [len(a[k]) for a in batch]
            if len(set(lengths)) == 1:
                res[k] = torch.stack([torch.as_tensor(a[k]) for a in batch])
            else:
                res[k] = torch.nn.utils.rnn.pad_sequence(
                    [torch.as_tensor(a[k]) for a in batch], batch_first=True)
        elif k in ["static"]:
            res[k] = torch.as_tensor(np.array([a[k] for a in batch]))
        else:
            res[k] = [a[k] for a in batch]
    return res


# ============================================================
# 5. Dataloader 工厂 (参照 make_dataloaders)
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
# 6. 主流程
# ============================================================
def main():
    print("=" * 60)
    print("  Step 3.1: 数据处理 (WorkoutDataset 模式)")
    print("=" * 60)
    
    # 加载
    print(f"\n加载 {PKL_PATH}...")
    dataset = load_treadmill_dataset(str(PKL_PATH))
    print(f"  加载 {len(dataset)} 个测试段")
    
    # 构建 DataFrame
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
    
    # 计算训练集标准化统计量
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
    
    # 构建 Dataset (chunk_size/stride 在 HR2METDatasetConfig 默认值中定义)
    config = HR2METDatasetConfig()
    train_ds = HR2METDataset(df_train, config, hr_mean, hr_std, met_mean, met_std,
                             age_mean, age_std, bmi_mean, bmi_std)
    val_ds   = HR2METDataset(df_val,   config, hr_mean, hr_std, met_mean, met_std,
                             age_mean, age_std, bmi_mean, bmi_std)
    test_ds  = HR2METDataset(df_test,  config, hr_mean, hr_std, met_mean, met_std,
                             age_mean, age_std, bmi_mean, bmi_std)
    print(f"\n  Dataset: Train {len(train_ds):,} / Val {len(val_ds):,} / Test {len(test_ds):,} chunks")
    
    # 构建 DataLoader 并验证
    train_loader, val_loader, test_loader = make_dataloaders(train_ds, val_ds, test_ds, batch_size=64)
    
    batch = next(iter(train_loader))
    print(f"\n  Batch keys: {list(batch.keys())}")
    print(f"    heart_rate: {batch['heart_rate'].shape}")
    print(f"    activity:   {batch['activity'].shape}")
    print(f"    static:     {batch['static'].shape}")
    print(f"    time:       {batch['time'].shape}")
    
    # 保存 Dataset 对象
    torch.save({"train_df": df_train, "val_df": df_val, "test_df": df_test,
                "norm_stats": norm_stats, "config": config},
               OUT_DIR / "dataset.pt")
    print(f"\n  → 保存到 {OUT_DIR}/")
    print("\n" + "=" * 60)
    print("  Step 3.1 完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
