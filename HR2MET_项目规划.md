# HR2MET：从连续心率推断活动强度的神经 ODE 模型

> 核心理念：不靠 Speed/VO₂，仅凭 HR 波形 + 个体特征 → 神经 ODE → MET
> 模型：个性化神经 ODE（改编自 Nazaret et al., NPJ Digital Medicine, 2023）
> 创建日期：2026-06-09 | 修订：2026-06-17

---

## 0. 项目定位

### 0.1 一句话描述

**给定 30s 连续心率 $HR(t)$ + 个体画像（Age, BMI, Sex），用个性化神经 ODE 输出当前 MET。**

### 0.2 与现有工作关系

```
Apple_HR（Nazaret 2023）:  Activity → 神经 ODE → HR(t)    ✅ 正向，代码在 ode/
HR2MET（本项目）:          HR(t)    → 神经 ODE → MET(t)  🟡 逆向推断
```

HR2MET 是 Nazaret 模型的**逆问题**改编：原模型从活动强度预测心率，我们从心率反推活动强度。

---

## 1. 问题形式化

### 1.1 输入

| 输入项 | 类型 | 维度 | 说明 |
|--------|------|------|------|
| $HR_{t-w:t}$ | 时间序列 | $w \times 1$ | 预测窗口内心率值（w=30s, 1Hz） |
| 校准数据（可选） | 时间序列 | $C \times 2$ | 同一 workout 前 C 秒的 HR+MET 配对（C=60s） |
| 个体画像 | 静态向量 | 3 | Age（岁）、BMI（kg/m²）、Sex（0/1） |
| subject_idx（可选） | int | 1 | 库内用户编号，-1 表示库外新用户 |

### 1.2 四种推理场景

| 场景 | 校准数据 | subject_idx | 模型行为 |
|------|----------|-------------|----------|
| **A: 内部用户，有校准** | ✅ 60s HR+MET | 有效 | CalibrationEncoder + SubjectEmbedding |
| **B: 内部用户，无校准** | ❌ (全零) | 有效 | SubjectEmbedding + static |
| **C: 外部用户，有校准** | ✅ 60s HR+MET | -1 | CalibrationEncoder + static |
| **D: 外部用户，无校准** | ❌ (全零) | -1 | 仅 static（纯特征 fallback） |

### 1.2 输出

| 输出项 | 类型 | 范围 |
|--------|------|------|
| $\widehat{MET}(t)$ | 标量 | 1.0 ~ 23.0 |

### 1.3 金标准

Treadmill 数据：**Speed → MET 线性插值**（`Speed2MET()` 校准表）。

---

## 2. 数据

### 2.1 数据来源

| 数据源 | 用途 | 规模 | 关键信号 |
|--------|------|------|----------|
| Treadmill | 训练 + 验证 | 992 测试段，574K 点 | Speed → MET（金标准）, HR, VO₂ |
| PPG_FieldStudy | 自由生活测试 | 15 人，S1-S15 | PPG HR（700Hz）, 活动标签 → MET |
| PAMAP2 | 多活动类型测试 | 9+5 人 | IMU（100Hz）, HR（~9Hz）, 活动标签 → MET |

### 2.2 训练/验证/测试划分

按**受试者（ID）**划分，防止数据泄露：

```
992 人
├── 训练集: 70% (694 人)
├── 验证集: 15% (149 人)
└── 测试集: 15% (149 人) — Treadmill held-out
外部测试: PAMAP2 (14 人全部) + PPG_FieldStudy (15 人全部)
```

---

## 3. 探索性数据分析（Step 2 完成 ✅）

已完成分析见 `Step2_分析报告.md`，核心结论：

| 发现 | 依据 |
|------|------|
| ramp_up 阶段 HR-MET 相关性最强 | R²=0.52（线性）、0.61（二次） |
| BMI/Age/Sex 全部必须入模型 | ANCOVA p≈0 |
| HR 滞后 MET ~32s | CCF 峰值 |
| 二次多项式优于线性 | ΔR²=+0.082 |
| 高 MET 组 99% 女性（年轻+低 BMI） | 交叉分组分析 |

**决策**：模型必须接收 Age/BMI/Sex + HR 时间窗口 ≥32s，应能表达非线性。

**数据阶段选择**：训练仅使用 ramp_up 阶段。

| 阶段 | R² | 决策 | 原因 |
|------|-----|------|------|
| ramp_up | 0.61 | ✅ 训练 | HR 和 MET 同步上升，因果映射清晰，覆盖全 MET 范围 [7, 23] |
| warm_up | 0.13 | ❌ 排除 | MET 几乎不变，训练信号太弱 |
| drop_off | 0.19 | ❌ 排除 | HR→MET 有回滞（同一 HR 对应两个 MET），OD E 因果假设不成立 |

> `build_dataframe` 已预留 `phases` 参数，后续可扩展。Step 5 外部验证时用 PAMAP2/PPG 的全阶段数据测试泛化能力。 |

---

## 4. 核心模型：两阶段路线

### 4.0 v1 vs v2 对比

| | v1: Encoder-Decoder | v2: 神经 ODE |
|------|------|------|
| **策略** | 纯监督学习 | ODE solver + 物理先验 |
| **ODE 形式** | — | dMET/dt = k·(α·HR+β-MET) |
| **solver** | — | 欧拉法 (step=0.5, 纯 PyTorch) |
| **参数约束** | — | output_bounds: sigmoid→[low,high] |
| **Test RMSE** | **1.18 MET** ✅ | 3.56 MET ❌ |
| **参数量** | 1.77M | 1.66M |

**结论**：一阶线性 ODE 过于简单，V1 作为当前主力模型。
V2 改进方向：让 f(HR) 变成小 MLP 或引入第二状态变量。

### 4.1 v1 架构：Encoder-Decoder + Calibration

```
batch = {hr_context, met_context, heart_rate, activity, static, subject_idx, scene}
                              │
        ┌─────────────────────┼──────────────────────┐
        ▼                     ▼                      ▼
 CalibrationEncoder      HR Encoder           static MLP + SubjectEmbedding
 (CausalCNN, 60×2→d)    (CausalCNN, 30→d)    (MLP 3→d)   (Embedding idx→d)
        │                     │                      │
        ├─ scene B/D → 全零输入 → 输出≈0             │
        │                     │                      │
        └─────────────────────┼──────────────────────┘
                              ▼
                    z = z_calib + h_HR + z_static + z_subj
                              │
                              ▼
                    MET Decoder (DenseNN, d→30)
                              │
                              ▼
                         MET_pred (30,)
                         Loss = MSE(MET_pred, MET_true)
```

### 4.2 v2 架构：神经 ODE（规划中）

```
输入: HR_target(t-w:t) + calibration(60s HR+MET) + static(Age,BMI,Sex) + subject_idx
        │                         │                    │              │
        ▼                         ▼                    ▼              ▼
┌───────────────────┐  ┌─────────────────────┐  ┌──────────┐  ┌──────────────┐
│  HR Encoder (TCN) │  │ CalibrationEncoder  │  │   MLP    │  │ SubjectEmb   │
│  → h_HR (target)  │  │ (1D-CNN, HR+MET→z) │  │ static→z │  │ idx → z_subj │
└────────┬──────────┘  └──────────┬──────────┘  └────┬─────┘  └──────┬───────┘
         │                        │                  │               │
         │              ┌─────────┴──────────┐       │               │
         │              │ has_calibration?   │       │               │
         │              │ YES → z_calib      │       │               │
         │              │ NO  → zero_vec     │       │               │
         │              └─────────┬──────────┘       │               │
         │                        │                  │               │
         │              ┌─────────┴──────────┐       │               │
         │              │ subject_idx >=0 ?  │       │               │
         │              │ YES → z_subj       │       │               │
         │              │ NO  → zero_vec     │       │               │
         │              └─────────┬──────────┘       │               │
         │                        │                  │               │
         └────────────────────────┼──────────────────┘               │
                                  ▼                                  │
                    z = h_HR + z_calib + z_subj + MLP(static)        │
                                  │                                   │
                                  ▼                                   │
                    ┌─────────────────────────┐                       │
                    │  ODE Decoder (MLP)      │                       │
                    │  → HR_min,HR_max,A,B,α,β│                       │
                    └────────────┬────────────┘                       │
                                 │                                    │
                                 ▼                                    │
                    ODE solver → MET_pred(t)                          │
```

### 4.2 关键组件

| 组件 | 输入 | 输出 | 说明 |
|------|------|------|------|
| **CalibrationEncoder** | (60, 2) HR+MET | z_calib (d) | 1D-CNN，从校准段提取个人生理特征 |
| **SubjectEmbedding** | subject_idx | z_subj (d) | 查表 Embedding，端到端学习 |
| **HR Encoder** | (30,) HR | h_HR (d) | TCN/1D-CNN，编码目标窗口 HR |
| **ODE 参数解码器** | z (32d) | k,α,β (3 个) | MLP(32→16→3) → sigmoid → output_bounds |
| **static MLP** | (3,) | z_static (d) | Age/BMI/Sex → 特征向量 |

### 4.3 数据层设计

每个 workout 随机采样一段 60s 校准段。target chunk 可部分与校准段重叠：

```
calibration = [200s, 260s] (随机采样)

Chunk [190, 220]: 前10s 非校准 → 保留, 后20s 校准 → 补0
  → [HR(190:200), 0,0,...,0]

Chunk [255, 285]: 前5s 校准 → 补0, 后25s 非校准 → 保留
  → [0,0,...,0, HR(260:285)]

Chunk [210, 240]: 全部在校准内 → 全部补0

❌ 跨越检测: 若 chunk_size > 60s 且 chunk 两端非校准+中间校准 → 跳过该 chunk
```

**补零的含义**：示意模型"这段时间的 MET 未知"，模型需从 HR 窗口的非零部分推断。这比完全丢弃校准区的 chunk 保留了更多训练信号。

从同一个 workout 可生成 4 种训练样本：

```
场景 A: calib=real,  idx=valid  → 全量路径 (50%)
场景 B: calib=zeros, idx=valid  → 无校准路径 (20%)
场景 C: calib=real,  idx=-1     → 仅校准路径 (20%)
场景 D: calib=zeros, idx=-1     → 纯静态路径 (10%)
```
|------|------|------|
| Subject Embedding | Nazaret | 每人一个可学习向量 z（8-16 维） |
| HR Encoder | TCN/LSTM | 将 30s HR 波形编码为特征向量 |
| MET Decoder | MLP | 从 z + h_HR → MET(t) |

### 4.3 两种实现路径

#### 路径 A：ODE 逆向求解（更物理）

$$\frac{d\hat{MET}}{dt} = f_\theta(z, HR(t), \hat{MET}(t))$$

用 ODE solver 从 HR 轨迹求解 MET 轨迹。$f_\theta$ 是以个体表示 z 为条件的神经网络。

#### 路径 B：编码器-解码器（更直接，首选）

HR Encoder → 特征 → 与 z 拼接 → MLP Decoder → MET(t)。纯监督学习，更易训练和调试。

### 4.4 损失函数

$$\mathcal{L} = \frac{1}{N}\sum_{i,t} (MET_{pred}^{(i)}(t) - MET_{true}^{(i)}(t))^2 + \lambda_{emb} \|z_i\|_2^2 + \lambda_{dec} \|\theta_{dec}\|_2^2$$

---

## 5. 基准模型（文献调研）

基于 Babakhani et al. (BMVC 2025, arXiv:2511.09276) 的系统对比研究，以及 Song et al. (Scientific Reports, 2025) 的可解释深度学习工作：

| 模型 | 类型 | 参数量 | 预期 RMSE | 用途 |
|------|------|--------|-----------|------|
| 二次回归 | 统计 | 3 | ~2.0 MET | 下界（Step 2） |
| MLP | 深度学习 | ~5K | ~1.8 MET | 静态基线 |
| TCN | 时序 CNN | ~50K | ~1.5 MET | 时序基线 |
| LSTM+Attention | 时序 | ~30K | ~1.3 MET | 时序基线 |
| **Encoder-Decoder + Embedding** | 混合 | ~20K | ~1.0 MET | **本项目** |

> Babakhani et al. 发现 Transformer 在代谢率估计上最优（RMSE 0.87 W/kg），但使用 5 个传感器信号。Song et al. 用 ECG+ACC 达 RMSE 1-1.37 MET。我们仅用 HR，TCN/LSTM 作为更实际的时序基线。

### 5.1 消融实验设计

| 实验 | 模型 | 输入 | 目的 |
|------|------|------|------|
| A | 二次回归 | MET(t), Age, BMI, Sex | 统计下界 |
| B | MLP | HR(t), Age, BMI, Sex | 无时序信息的基线 |
| C | TCN | HR(t-30:t), Age, BMI, Sex | 时序建模的价值 |
| D | TCN + Embedding | HR(t-30:t) + z | 个体化的价值 |
| E | **Encoder-Decoder + z** | HR(t-30:t) + z | **完整模型** |

---

## 6. 评估体系

### 6.1 整体指标

| 指标 | 目标 |
|------|------|
| RMSE | < 1.5 MET |
| MAE | < 1.0 MET |
| R² | > 0.65 |

### 6.2 分阶段评估

| 阶段 | 目标 RMSE |
|------|-----------|
| warm_up | < 1.0 MET |
| ramp_up | < 1.5 MET |
| drop_off | < 2.0 MET |

### 6.3 外部验证

在 PAMAP2 和 PPG_FieldStudy 上零样本评估，观察泛化能力。

---

## 7. 实施步骤

| Step | 内容 | 状态 |
|------|------|------|
| Step 0 | 环境搭建 + 数据探索 | ✅ |
| Step 1 | 数据准备 + 标签构建 | ✅ |
| Step 2 | HR↔MET 相关性 & 分层分析 | ✅ |
| **Step 3** | **模型实现 + 训练流水线** | 🟡 |
| Step 4 | 消融实验 + 基准对比 | ⚪ |
| Step 5 | 外部验证（PAMAP2 + PPG） | ⚪ |
| Step 6 | 全面评估 + 报告 | ⚪ |

---

## 8. 关键决策记录

| 决策 | 选择 | 原因 |
|------|------|------|
| 模型路线 | V1 Encoder-Decoder 为主力 | V1 RMSE 1.18 vs V2 3.56 MET |
| 基准模型 | TCN + LSTM | Babakhani 2025 系统对比 |
| 窗口长度 | 180s | 配合 context=180s 覆盖 ramp_up |
| 必须特征 | Age, BMI, Sex | ANCOVA p≈0 |
| 训练数据 | 仅 Treadmill ramp_up | 唯一有金标准 MET 的源 |
| 外部测试 | PAMAP2 + PPG | 零样本泛化评估 |
| ODE 参数约束 | output_bounds (sigmoid) | 参照 ode/modules_dense_nn.py |

---

## 9. 参考文献

1. Nazaret et al. "Modeling Personalized Heart Rate Response to Exercise and Environmental Factors with Wearables Data." *NPJ Digital Medicine*, 2023.
2. Babakhani et al. "Deep Learning for Metabolic Rate Estimation from Biosignals: A Comparative Study." *BMVC Workshop*, 2025. arXiv:2511.09276.
3. Song et al. "Interpretable Deep Learning for Personalized Energy Expenditure Prediction Using ECG and Acceleration Signals." *Scientific Reports*, 2025.
4. Kim & Seong. "A Personalized Energy Expenditure Estimation Method Using Modified MET and Heart Rate-Based DQN." *Sensors*, 2025.
