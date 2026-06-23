"""
Step 3.3: HR2MET v1 模型 — Encoder-Decoder + Calibration
=========================================================
v1 架构: 四路径编码器 + MET Decoder，纯监督学习。
v2 路线: 后续用 ODE solver 替代 Decoder。

复用 Apple ode/ 代码的 CausalCNN / CNNEncoder / DenseNN。

用法:
  from hr2met_model import HR2METModel, HR2METModelConfig
"""

import torch
import torch.nn as nn
from dataclasses import dataclass, field

# 复用 Apple 模块 (相对导入)
import sys, os
_ode_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ode")
if _ode_dir not in sys.path:
    sys.path.insert(0, _ode_dir)
from modules_cnn import CausalCNN, CNNEncoder
from modules_dense_nn import DenseNN


# ============================================================
# Config
# ============================================================
@dataclass
class HR2METModelConfig:
    # 数据尺寸 (由 train.py 从 dataset_config.json 读取，无默认值)
    chunk_size: int                  # target 窗口长度
    context_size: int                # 校准段长度

    # embedding
    embedding_dim: int = 32            # 回到第一版
    n_subjects: int = 855

    # encoder channels (回到第一版 4 层)
    calib_encoder_channels: tuple = (2, 64, 128, 256)
    hr_encoder_channels: tuple = (1, 64, 128, 256)

    # decoder
    decoder_layers: tuple = (128, 64)
    dropout: float = 0.0              # 不加 dropout

    # regularization
    embedding_l2: float = 0.01        # 回到第一版
    learning_rate: float = 1e-3

    # ODE 配置 (v2 专用)
    ode_hidden: int = 16            # ODE 参数解码器隐藏层
    ode_step_size: float = 0.5      # ODE solver 子步长
    target_mlp_hidden: int = 8      # MLP(HR) 隐藏层维度

    # ODE 参数约束 (output_bounds 风格: sigmoid → [low, high])
    ode_param_bounds: dict = field(default_factory=lambda: {
        "k1_base": (0.0, 10.0), "k1_delta": (0.0, 8.0), "k2": (0.0, 25.0),
        "k_ff": (0.0, 5.0), "mlp_out": (-5.0, 5.0)})

    # training
    seed: int = 42


# ============================================================
# CalibrationEncoder: HR+MET 双通道 → z_calib
# ============================================================
class CalibrationEncoder(nn.Module):
    """
    校准段 HR+MET → 个人生理特征向量。
    CNN 自动适配任意长度输入。
    
    Input:  hr_context (B, L), met_context (B, L)
    Output: (B, d)
    """
    def __init__(self, channels=(2, 64, 128, 256), embedding_dim=32, kernel_size=6):
        super().__init__()
        self.cnn = CNNEncoder(
            *channels,
            dim_output_embedding=embedding_dim,
            kernel_size=kernel_size)
    
    def forward(self, hr_context, met_context):
        # hr_context: (B, 60), met_context: (B, 60)
        # CNNEncoder 内部 transpose → 需要 (B, L, C) 输入
        x = torch.stack([hr_context, met_context], dim=-1)  # (B, 60, 2)
        return self.cnn(x)


# ============================================================
# HR Target Encoder: HR 窗口 → h_HR
# ============================================================
class HRTargetEncoder(nn.Module):
    """
    target HR 窗口 → 时序特征向量。
    CNN 自动适配任意长度输入。
    
    Input:  (B, L)
    Output: (B, d)
    """
    def __init__(self, channels=(1, 64, 128, 256), embedding_dim=32, kernel_size=6):
        super().__init__()
        self.cnn = CNNEncoder(
            *channels,
            dim_output_embedding=embedding_dim,
            kernel_size=kernel_size)
    
    def forward(self, hr_target):
        # hr_target: (B, 30) → (B, 30, 1)
        x = hr_target.unsqueeze(-1)
        return self.cnn(x)


# ============================================================
# Static MLP: Age/BMI/Sex → z_static
# ============================================================
class StaticEncoder(nn.Module):
    def __init__(self, dim_in=3, embedding_dim=32):
        super().__init__()
        self.mlp = DenseNN(dim_in, 16, embedding_dim)
    
    def forward(self, static):
        return self.mlp(static)


# ============================================================
# HR2MET v1 主模型
# ============================================================
class HR2METModel(nn.Module):
    """
    v1: Encoder-Decoder + Calibration
    
    四个编码器 → 求和 → MET Decoder → MET_pred
    
    场景处理:
      scene=0 (A): 全部编码器激活
      scene=1 (B): CalibrationEncoder 输入全零 → 输出≈0
      scene=2 (C): SubjectEmbedding idx=-1 → 输出零向量
      scene=3 (D): 两者都跳过
    """

    def __init__(self, config: HR2METModelConfig):
        super().__init__()
        d = config.embedding_dim
        torch.manual_seed(config.seed)

        self.calib_encoder = CalibrationEncoder(
            config.calib_encoder_channels, d)
        self.hr_encoder = HRTargetEncoder(
            config.hr_encoder_channels, d)
        self.subject_embedding = nn.Embedding(
            config.n_subjects, d, max_norm=5.0)
        self.static_encoder = StaticEncoder(3, d)

        # Decoder: 输入四个 z 求和 → dropout → MET
        self.dropout = nn.Dropout(config.dropout)
        self.met_decoder = DenseNN(d, *config.decoder_layers, config.chunk_size)

        self.config = config
    
    def forward(self, batch):
        """
        batch keys (尺寸由 HR2METModelConfig 决定):
          hr_context:  (B, ctx)  校准段 HR, ctx = config.context_size
          met_context: (B, ctx)  校准段 MET
          heart_rate:  (B, cs)   target HR, cs = config.chunk_size
          static:      (B, 3)    Age, BMI, Sex
          subject_idx: (B,)      0~854 或 -1
          scene:       (B,)      0/1/2/3
        """
        B = batch["heart_rate"].shape[0]
        d = self.config.embedding_dim
        device = batch["heart_rate"].device

        # 1. CalibrationEncoder
        z_calib = self.calib_encoder(
            batch["hr_context"], batch["met_context"])
        # 场景 B/D: 已通过输入全零自然得到近似零输出

        # 2. HR Encoder
        h_hr = self.hr_encoder(batch["heart_rate"])

        # 3. SubjectEmbedding
        idx = batch["subject_idx"].clone()
        # -1 → 0 (Embedding 不接受负数，用 dummy 0 再 mask)
        mask_unknown = (idx < 0)
        idx = idx.clamp(min=0)
        z_subj = self.subject_embedding(idx)
        z_subj[mask_unknown] = 0.0

        # 4. Static Encoder
        z_static = self.static_encoder(batch["static"])

        # 求和 + dropout
        z = self.dropout(h_hr + z_calib + z_subj + z_static)

        # MET Decoder
        met_pred = self.met_decoder(z)

        return met_pred

    def embedding_l2_loss(self):
        """Subject Embedding 的 L2 正则。"""
        return (self.subject_embedding.weight ** 2).sum() * 0.5


# ============================================================
# HR2MET v2 模型：神经 ODE
# ============================================================
class HR2METODEModel(nn.Module):
    """
    v2.2: 两状态 ODE + 自适应 k₁ + 非线性 MLP(HR)

    编码器同 v1，ODE 替代 Decoder:

      dMET/dt = k₁(|dHR/dt|, z) · (D - MET) + k_ff · d(MLP(HR))/dt  ← 前馈补偿滞后
      dD/dt   = k₂(z)            · (MLP(HR) - D)
      MET(0)  = met_context[-1], D(0) = MET(0)

    k₁ = k₁_base + k₁_delta · |dHR/dt|  — 自适应速率
    k_ff: 前馈增益 — 目标变化时直接“预判”MET 走向，消除纯反馈的固有滞后
    """

    def __init__(self, config: HR2METModelConfig):
        super().__init__()
        d = config.embedding_dim
        h = config.ode_hidden
        mh = config.target_mlp_hidden
        torch.manual_seed(config.seed)

        # 复用 v1 编码器
        self.calib_encoder = CalibrationEncoder(config.calib_encoder_channels, d)
        self.hr_encoder = HRTargetEncoder(config.hr_encoder_channels, d)
        self.subject_embedding = nn.Embedding(config.n_subjects, d, max_norm=5.0)
        self.static_encoder = StaticEncoder(3, d)

        # MLP(HR): 非线性稳态 HR→MET 映射
        self.target_mlp = nn.Sequential(
            nn.Linear(1, mh), nn.Softplus(),
            nn.Linear(mh, 1))

        # ODE 参数解码器: z → (k1_base, k1_delta, k2, k_ff)
        self.ode_param_decoder = nn.Sequential(
            nn.Linear(d, h), nn.Softplus(),
            nn.Linear(h, 4))

        self.config = config

    def _encode(self, batch):
        z_calib = self.calib_encoder(batch["hr_context"], batch["met_context"])
        h_hr = self.hr_encoder(batch["heart_rate"])
        idx = batch["subject_idx"].clone()
        mask = (idx < 0)
        idx = idx.clamp(min=0)
        z_subj = self.subject_embedding(idx)
        z_subj[mask] = 0.0
        z_static = self.static_encoder(batch["static"])
        return h_hr + z_calib + z_subj + z_static

    def forward(self, batch):
        z = self._encode(batch)                     # (B, d)
        hr = batch["heart_rate"]                     # (B, T) 标准化

        # --- MLP(HR): 稳态目标 (B, T) ---
        hr_flat = hr.reshape(-1, 1)
        target_flat = self.target_mlp(hr_flat)       # (B*T, 1)
        s_mlp = torch.sigmoid(target_flat)
        lo, hi = self.config.ode_param_bounds["mlp_out"]
        target = (s_mlp * (hi - lo) + lo).reshape(hr.shape)  # (B, T)

        # --- ODE 参数: k1_base, k1_delta, k2, k_ff ---
        raw = self.ode_param_decoder(z)              # (B, 4)
        s = torch.sigmoid(raw)
        b = self.config.ode_param_bounds
        k1_base  = s[:, 0] * (b["k1_base"][1]  - b["k1_base"][0])  + b["k1_base"][0]
        k1_delta = s[:, 1] * (b["k1_delta"][1] - b["k1_delta"][0]) + b["k1_delta"][0]
        k2       = s[:, 2] * (b["k2"][1]       - b["k2"][0])       + b["k2"][0]
        k_ff     = s[:, 3] * (b["k_ff"][1]     - b["k_ff"][0])     + b["k_ff"][0]

        met0 = batch["met_context"][:, -1]
        return _solve_2state_euler(
            met0, hr, target, k1_base, k1_delta, k2, k_ff,
            self.config.ode_step_size)

    def embedding_l2_loss(self):
        return (self.subject_embedding.weight ** 2).sum() * 0.5


def _solve_2state_euler(met0, hr, target, k1_base, k1_delta, k2, k_ff,
                        step_size=0.5):
    """
    欧拉法求解两状态 ODE + PD 前馈:

      dMET/dt = k₁(|dHR/dt|) · (D - MET) + k_ff · d(target)/dt
      dD/dt   = k₂ · (target(HR) - D)
      MET(0)=D(0)=met0

    met0:   (B,)
    hr:     (B, T)  标准化 HR
    target: (B, T)  MLP(HR) 稳态目标
    k1_base, k1_delta, k2, k_ff: (B,)
    """
    B, T = hr.shape
    device = hr.device
    n_sub = max(1, int(1.0 / step_size))
    dt_sub = 1.0 / ((T - 1) * n_sub)

    met = met0.clone()
    dmd = met0.clone()
    preds = [met.clone()]

    for t in range(T - 1):
        hr_now = hr[:, t]
        hr_next = hr[:, t + 1]
        tgt_now = target[:, t]
        tgt_next = target[:, t + 1]

        # 自适应 k1
        dhr = (hr_next - hr_now).abs()
        k1 = k1_base + k1_delta * dhr

        # 前馈: d(target)/dt 近似
        dtarget_dt = (tgt_next - tgt_now) / dt_sub  # rough per-substep

        for _ in range(n_sub):
            dmet = k1 * (dmd - met) + k_ff * dtarget_dt
            ddmd = k2 * (tgt_now - dmd)
            met = met + dt_sub * dmet
            dmd = dmd + dt_sub * ddmd
        preds.append(met.clone())

    return torch.stack(preds, dim=1)  # (B, T)
