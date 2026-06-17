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

# 复用 Apple 模块
from ode.modules_cnn import CausalCNN, CNNEncoder
from ode.modules_dense_nn import DenseNN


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
    ode_step_size: float = 0.5      # ODE solver 步长

    # ODE 参数约束 (output_bounds 风格: sigmoid → [low, high])
    ode_param_bounds: dict = field(default_factory=lambda: {
        "k": (0.0, 10.0), "alpha": (0.0, 0.15), "beta": (-10.0, 5.0)})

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
    v2: 神经 ODE — 编码器 + ODE solver。
    
    复用 v1 的四个编码器，用一阶低通 ODE 替代 MLP Decoder:
    
      dMET/dt = exp(k) * (α·HR(t) + β - MET(t))
      MET(0)  = met_context[-1]  (校准段最后一个 MET)
    
    k, α, β 由 z 通过小 MLP 预测 → 个体化。
    
    场景处理同 v1。
    """

    def __init__(self, config: HR2METModelConfig):
        super().__init__()
        d = config.embedding_dim
        torch.manual_seed(config.seed)

        # 复用 v1 编码器
        self.calib_encoder = CalibrationEncoder(config.calib_encoder_channels, d)
        self.hr_encoder = HRTargetEncoder(config.hr_encoder_channels, d)
        self.subject_embedding = nn.Embedding(config.n_subjects, d, max_norm=5.0)
        self.static_encoder = StaticEncoder(3, d)

        # ODE 参数解码器: z → (k, α, β)
        h = config.ode_hidden
        self.ode_param_decoder = nn.Sequential(
            nn.Linear(d, h), nn.Softplus(),
            nn.Linear(h, 3))  # 输出 (k_raw, α_raw, β_raw)

        self.config = config
        self._hooked_hr = None

    def _encode(self, batch):
        """编码器部分，与 v1 完全相同。"""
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
        """
        返回 ODE 求解的 MET 轨迹, shape (B, T) 其中 T=chunk_size.
        ODE 参数通过 output_bounds 风格约束到合理范围。
        """
        z = self._encode(batch)
        raw = self.ode_param_decoder(z)  # (B, 3)
        s = torch.sigmoid(raw)            # (B, 3) ∈ (0,1)

        b = self.config.ode_param_bounds
        k     = s[:, 0] * (b["k"][1]     - b["k"][0])     + b["k"][0]
        alpha = s[:, 1] * (b["alpha"][1] - b["alpha"][0]) + b["alpha"][0]
        beta  = s[:, 2] * (b["beta"][1]  - b["beta"][0])  + b["beta"][0]

        met0 = batch["met_context"][:, -1]
        hr = batch["heart_rate"]
        return _solve_ode_euler(met0, hr, k, alpha, beta, self.config.ode_step_size)

    def embedding_l2_loss(self):
        return (self.subject_embedding.weight ** 2).sum() * 0.5


def _solve_ode_euler(met0, hr, k, alpha, beta, step_size=0.5):
    """
    用欧拉法求解 dMET/dt = k * (α·HR(t) + β - MET)。
    不依赖 torchdiffeq，纯 PyTorch 欧拉法。
    
    met0: (B,)
    hr:   (B, T)
    k, alpha, beta: (B,)
    """
    B, T = hr.shape
    device = hr.device
    # 归一化时间网格，每步 dt = 1/(T-1)
    n_sub = max(1, int(1.0 / step_size))
    dt_sub = 1.0 / ((T - 1) * n_sub)

    met = met0  # (B,)
    preds = [met.clone()]

    for t in range(T - 1):
        hr_now = hr[:, t]           # (B,)
        target = alpha * hr_now + beta  # (B,)
        for _ in range(n_sub):
            dmet = k * (target - met)
            met = met + dt_sub * dmet
        preds.append(met.clone())

    return torch.stack(preds, dim=1)  # (B, T)
