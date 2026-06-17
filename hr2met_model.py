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
from dataclasses import dataclass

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
    embedding_dim: int = 32
    n_subjects: int = 855

    # encoder channels (CNN 通道，长度可变由 CNN 自动处理)
    calib_encoder_channels: tuple = (2, 64, 128, 256)   # HR+MET 双通道 → CausalCNN
    hr_encoder_channels: tuple = (1, 64, 128, 256)      # HR 单通道 → CausalCNN

    # decoder
    decoder_layers: tuple = (128, 64)  # z → MET

    # regularization
    embedding_l2: float = 0.01
    learning_rate: float = 1e-3

    # training
    seed: int = 42


# ============================================================
# CalibrationEncoder: HR+MET 双通道 → z_calib
# ============================================================
class CalibrationEncoder(nn.Module):
    """
    从校准段 (60s HR + 60s MET) 提取个人生理特征。
    
    Input:  (B, 2, 60)  ← HR 和 MET 作为两个 channel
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
    编码 target HR 窗口 (30s)。
    
    Input:  (B, 30)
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

        # Decoder: 输入四个 z 求和 → MET
        self.met_decoder = DenseNN(d, *config.decoder_layers, config.chunk_size)

        self.config = config
    
    def forward(self, batch):
        """
        batch keys:
          hr_context:  (B, 60)  校准段 HR
          met_context: (B, 60)  校准段 MET
          heart_rate:  (B, 30)  target HR
          static:      (B, 3)   Age, BMI, Sex
          subject_idx: (B,)     0~854 或 -1
          scene:       (B,)     0/1/2/3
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

        # 拼接
        z = h_hr + z_calib + z_subj + z_static

        # MET Decoder
        met_pred = self.met_decoder(z)

        return met_pred

    def embedding_l2_loss(self):
        """Subject Embedding 的 L2 正则。"""
        return (self.subject_embedding.weight ** 2).sum() * 0.5
