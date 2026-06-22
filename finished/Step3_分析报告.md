# Step 3：数据流水线 + 模型实现 + 外部数据适配 报告

> 生成日期：2026-06-18  
> 数据来源：Treadmill 跑步机数据集（992 测试段） → 仅 ramp_up 阶段训练  
> 脚本：build_dataset.py → hr2met_model.py → train_model.py → prepare_external.py

---

## 1. 数据处理流水线（§3.1-3.2）

### 1.1 数据集构建

| 配置项 | 值 | 说明 |
|--------|-----|------|
| chunk_size | 180 s | target 窗口 = 校准段长度 |
| stride | 60 s | 窗口滑动步长 |
| context_size | 180 s | 校准段长度 |
| 训练阶段 | ramp_up only | Step 2 结论：R²=0.61，全 MET 范围覆盖 |

**四场景设计**（A/B/C/D 各 25% 均匀采样）：

| 场景 | 校准数据 | subject_idx | 编码路径 |
|------|----------|-------------|----------|
| A | ✅ 180s HR+MET | 有效 | CalibrationEncoder + SubjectEmbedding |
| B | ❌ 全零 | 有效 | SubjectEmbedding + static |
| C | ✅ 180s HR+MET | -1 | CalibrationEncoder + static |
| D | ❌ 全零 | -1 | 仅 static（纯特征 fallback） |

### 1.2 标准化统计量（训练集）

| 特征 | μ | σ | 范围 (~±3σ) |
|------|-----|-----|-------------|
| HR | 153.2 | 26.3 | [74, 232] bpm |
| MET | 10.9 | 2.9 | [2.2, 19.7] |
| Age | 28.9 | 10.2 | [0, 60] 岁 |
| BMI | 24.1 | 2.8 | [15.6, 32.6] |

### 1.3 数据划分

| 集合 | Workouts | 受试者 | Samples（4场景） |
|------|----------|--------|-----------------|
| Train | 620 | 540 (70%) | 22,296 |
| Val | 138 | 115 (15%) | 5,076 |
| Test | 135 | 117 (15%) | 4,748 |

按受试者（ID）划分，防止数据泄露。

---

## 2. 模型架构（§3.3-3.4）

### 2.1 编码器（V1/V2 共用）

```
CalibrationEncoder: CausalCNN(2→64→128→256) → embedding_dim=32
HRTargetEncoder:    CausalCNN(1→64→128→256) → embedding_dim=32
SubjectEmbedding:   nn.Embedding(855→32), max_norm=5.0
StaticEncoder:      DenseNN(3→16→32)
```

四个编码器输出求和：$z = z_{calib} + h_{HR} + z_{subj} + z_{static}$

### 2.2 V1：Encoder-Decoder（纯监督学习）

```
z (32d) → DenseNN(32→128→64→chunk_size) → MET_pred
```

| 超参 | 值 |
|------|-----|
| 参数量 | 1,769,716 |
| Decoder | 2 层 MLP (128, 64) |
| 正则化 | L2(embedding)=0.01, dropout=0 |
| 学习率 | 1e-3, ReduceLROnPlateau |

### 2.3 V2：神经 ODE 迭代

| 版本 | ODE 方程 | 参数量 | 关键特性 |
|------|---------|--------|----------|
| V2 | $\frac{d\text{MET}}{dt} = e^k \cdot (\alpha\cdot\text{HR}+\beta-\text{MET})$ | 1,656,451 | 一阶线性低通 |
| V2.2 | $\frac{d\text{MET}}{dt} = k_1\cdot(D-\text{MET}),\ \frac{dD}{dt} = k_2\cdot(\text{MLP(HR)}-D)$ | 1,656,476 | 两状态 + 非线性 MLP |
| **V2.2+FF** | 上式 $+ k_{ff}\cdot\frac{d}{dt}\text{MLP(HR)}$ | **1,656,493** | 两状态 + 前馈 PD 控制 |

ODE solver：欧拉法（step=0.5，纯 PyTorch，无 torchdiffeq 依赖）  
参数约束：`output_bounds` 风格（sigmoid → [low, high]），参照 `ode/modules_dense_nn.py`

V2.2+FF 的 ODE 完整形式：

$$\begin{aligned}
\frac{d\text{MET}}{dt} &= \big(k_1^{base} + k_1^{\Delta} \cdot |\tfrac{d\text{HR}}{dt}|\big) \cdot (D - \text{MET}) + k_{ff} \cdot \frac{d}{dt}\text{MLP(HR)} \\
\frac{dD}{dt} &= k_2 \cdot (\text{MLP(HR)} - D) \\[4pt]
\text{MLP(HR)} &= \sigma(W_2 \cdot \text{Softplus}(W_1 \cdot \text{HR} + b_1) + b_2)
\end{aligned}$$

参数来源：$(k_1^{base}, k_1^{\Delta}, k_2, k_{ff})$ ← ode_param_decoder(z)，MLP(HR) 为全局 MLP(1→8→1)

---

## 3. 训练结果对比

| 版本 | Train RMSE | Val Loss | **Test RMSE** | vs V1 | 备注 |
|------|-----------|----------|---------------|-------|------|
| **V1** (Enc-Dec) | 3.39 | 1.51 | **1.18 MET** | — | 基准，纯监督 |
| V2 (线性 ODE) | 3.36 | 1.50 | 3.56 | +202% | 一阶低通瓶颈 |
| V2.2 (两状态+MLP) | 3.44 | 1.47 | 3.52 | +198% | 无实质改善 |
| **V2.2+FF** (+前馈) | 2.40 | 0.72 | **2.43** | +106% | 前馈显著有效 |
| ~~V2.2+FF+big~~ | 2.39 | 0.70 | 2.44 | +107% | 加大 MLP/k_ff 无收益 |

### 3.1 关键发现

1. **ODE 固有滞后是 V2 的硬天花板**：一阶线性低通 $\text{MET}(t) = \int k e^{-k(t-s)} \text{target}(s) ds$，时间常数 $1/k$ 决定的最小滞后不可消除
2. **前馈项是 ODE 框架下最有效的改进**：$k_{ff} \cdot d\text{target}/dt$ 直接补偿趋势变化，RMSE 下降 32%（3.52→2.43）
3. **增大 MLP 容量（1→8→1 vs 1→16→16→1）无收益**：说明 HR→MET 的非线性简单，小 MLP 已足够
4. **V1 纯监督 Encoder-Decoder 仍是最优**（1.18 MET），无 ODE 平滑约束是优势

### 3.2 全轨迹 ramp_up 预测（V2.2+FF，测试集 132 workouts）

| 指标 | 值 |
|------|-----|
| mean RMSE | 1.45 MET |
| median RMSE | 1.38 MET |
| min RMSE | 0.33 MET |
| max RMSE | 4.04 MET |

（低于 chunk-based 的 2.43 是因为全轨迹评估用 stride=30 重叠平均，噪声更低）

---

## 4. 外部数据适配（§3.5）

### 4.1 数据源

| 数据集 | 受试者 | 总时长 | HR 范围 | MET 范围 | 个体特征 |
|--------|--------|--------|---------|----------|----------|
| PAMAP2 (Protocol) | 9 | 28,500 s (~8h) | 57–202 bpm | 1.0–10.0 | Age=30, BMI=25（占位） |
| PPG_FieldStudy | 15 | 125,000 s (~35h) | 42–187 bpm | 1.0–7.5 | Age, BMI, Sex 完整 |

### 4.2 MET 映射

**PAMAP2**（19 种活动, 2011 Compendium, 参考 PerformedActivitiesSummary.pdf）：

| 活动 | MET | 活动 | MET | 活动 | MET |
|------|-----|------|-----|------|-----|
| lying | 1.0 | sitting | 1.3 | standing | 1.8 |
| walking | 3.5 | running | 8.0 | cycling | 6.8 |
| nordic walking | 4.8 | asc stairs | 8.0 | desc stairs | 3.5 |
| vacuum cleaning | 3.3 | ironing | 1.8 | soccer | 7.0 |
| rope jumping | 10.0 | computer work | 1.5 | car driving | 2.0 |

**PPG**（9 种活动, 2024 Adult Compendium, 参考 data_loader.py）：

| 活动 | MET | 活动 | MET | 活动 | MET |
|------|-----|------|-----|------|-----|
| sitting | 1.0 | stairs | 7.5 | table soccer | 4.0 |
| cycling | 6.8 | driving | 2.0 | lunch break | 1.5 |
| walking | 3.8 | working | 1.3 | transient | 1.0 |

### 4.3 技术细节

- PAMAP2 HR：列 2 原始 ~9Hz 含 90% NaN → 线性插值到 1Hz
- PPG HR：label 每 8s 一个值（2s 滑动，ECG R-peak）→ 线性插值到 1Hz
- 输出格式：`external_dataset.pkl`（与 treadmill 格式一致的 list-of-dicts）

---

## 5. 外部验证初步结果（V2.2+FF）

| 数据集 | 受试者 | 时长 | RMSE | 说明 |
|--------|--------|------|------|------|
| PPG S6 | — | 87 min | **3.96 MET** | 自由生活，活动多样 |
| PAMAP2 101 | — | 63 min | **4.95 MET** | 多活动类型，HR 噪声大 |

外部 RMSE (~4–5 MET) 远高于 treadmill 测试集 (2.43 MET)，原因：
1. 数据分布偏移（自由生活 vs 跑步机）
2. 活动→MET 为 Compendium 查表近似，非金标准 Speed→MET
3. 外部预测无个体校准（static 用零向量，subject_idx=-1）
4. 心率源差异（PPG/ECG R-peak vs 胸带 HR）

---

## 6. 脚本组织

按字母序排列的模块化脚本：

| 脚本 | 用途 | 输出 |
|------|------|------|
| `build_dataset.py` | 原始数据 → pkl → samples | `data/processed/samples.pkl` |
| `hr2met_model.py` | V1/V2 模型定义 + ODE solver | — |
| `train_model.py` | 训练 V1 或 V2（MODEL_VERSION 切换） | `models/hr2met_v1_final.pt` |
| `prepare_external.py` | PAMAP2+PPG → 统一格式 | `data/external/external_dataset.pkl` |
| `visualize_predictions.py` | V2 treadmill 全轨迹预测图 | `figures/v2_full_trajectory_*.png` |
| `visualize_external.py` | 外部数据 HR+MET 活动预测图 | `figures/{S6,pamap2_101}_met_prediction.png` |

---

## 7. 总结与后续建议

### 7.1 当前最优

| 指标 | 模型 | 值 |
|------|------|-----|
| Treadmill chunk RMSE | **V1 Encoder-Decoder** | **1.18 MET** |
| Treadmill chunk RMSE | V2.2+FF ODE | 2.43 MET |
| Treadmill ramp_up RMSE | V2.2+FF | 1.45 MET |
| External RMSE | V2.2+FF | 4–5 MET |

### 7.2 决策建议

| # | 建议 | 原因 |
|---|------|------|
| 1 | V1 作为主力模型 | RMSE 1.18 远优于 ODE 系列 |
| 2 | V2.2+FF 保留为可解释基线 | ODE 参数有生理含义（k₁=适应速度, k_ff=前馈增益） |
| 3 | Step 4 消融实验用 V1 | 基线已稳定，可开始消融 embedding / calibration / encoder |
| 4 | 外部验证需谨慎解释 | Compendium MET 是近似值，RMSE 偏高不一定是模型问题 |
| 5 | 后续可探索 V1 增强 | 加深 decoder、残差连接、self-attention — 目标 <1.0 MET |

---

*本报告基于 build_dataset.py + hr2met_model.py + train_model.py + prepare_external.py 的实际运行结果。*
