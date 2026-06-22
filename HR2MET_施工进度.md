# 施工进度

> 项目：L_model 动力学反演自主神经指标 vs HRV 对比
> 闭环验证：L_model → MET（即 HR2MET）
> 最后更新：2026-06-22

---

## 总体进度

```
████████░░░░░░░░░░░░  40%  (核心工作 L_model 待启动)
```

| 阶段 | 状态 | 完成日期 |
|------|------|----------|
| Step 0：环境搭建 & 数据探索 | 🟢 已完成 | 2026-06-15 |
| Step 1：数据准备 + pkl 构建 | 🟢 已完成 | 2026-06-22 |
| Step 2：HR↔MET 相关性 & 分层分析 | 🟢 已完成 | 2026-06-16 |
| Step 3：HR2MET V1 baseline | 🟢 已完成 | 2026-06-17 |
| **Step 4：L_model PyTorch 实现** | ⚪ 未开始 | — |
| **Step 5：Phase 1 — HeartCycle 静息标定** | ⚪ 未开始 | — |
| **Step 6：Phase 2 — Treadmill 逆推 + Ns/Np vs HRV** | ⚪ 未开始 | — |
| Step 7：外部验证 + 医院 Holter 展望 | ⚪ 未开始 | — |
| Step 8：论文图表 + 报告 | ⚪ 未开始 | — |

---

## Step 0：环境搭建 & 数据探索 ✅

- [x] GitHub 仓库初始化
- [x] data_loader.py 四数据源加载 (Treadmill + PPG + PAMAP2 + HeartCycle)
- [x] HeartCycle 数据探索 + 信号可用性评估 (BP/SVR = -1)
- [x] visualize_heartcycle.py (--stats / --list / --file)

## Step 1：数据准备 + pkl 构建 ✅

- [x] treadmill_dataset.pkl (992 records, 三阶段)
- [x] heartcycle_dataset.pkl (212 records, MET=1.0, 逐拍 HR/CO/SV)
- [x] external_dataset.pkl (PAMAP2 + PPG)

## Step 2：HR↔MET 相关性 ✅

- [x] 三阶段分析 → ramp_up 用于训练 (R²=0.61)
- [x] ANCOVA → Age/BMI/Sex 必须入模
- [x] HR 滞后 MET ~32s
- [x] 报告: Step2_分析报告.md

## Step 3：HR2MET V1 baseline ✅

- [x] V1 Encoder-Decoder: Test RMSE 1.18 MET (1.77M params)
- [x] V2 ODE 迭代 (一阶/两状态/前馈) → V1 更优
- [x] 四种推理场景 (A/B/C/D)
- [x] 保留为纯数据 baseline

---

## Step 4：L_model PyTorch 实现 ⚪

> **目标**：将 `L_model_项目总结.md` 中的方程转为可微分 PyTorch 模型。
> **文件**：`models/l_model.py`

### 4.1 目录结构 ⚪

```
models/
├── __init__.py
├── l_model.py          # L_model 四模块 ODE 系统 (NEW)
└── hr2met.py           # HR2MET V1 (从 hr2met_model.py 迁移)
trainers/
├── __init__.py
├── base_trainer.py     # 共享基类
└── l_model_trainer.py  # L_model 训练器
visualize/
├── __init__.py
├── plot_training.py    # loss 曲线, 预测 vs 真实
└── plot_comparison.py  # Ns/Np vs HRV 对比 (核心图)
```

### 4.2 bp 模块（简化版）⚪

- [ ] 设 $u_{bp}=0$（无 BP 信号，去掉压力反射闭环）
- [ ] 或保留为占位模块，后续有 BP 数据时再激活

### 4.3 sv 模块 ⚪

- [ ] $R_f$ ODE：$dR_f/dt = (1-R_f)/\tau_{rec} - \xi \cdot S_{act} \cdot (HR/HR_0)^m \cdot R_f$
- [ ] $SV = SV_0 \cdot R_f \cdot (1 + k_{con,s} \cdot N_s)$
- [ ] $CO = HR \cdot SV / 1000$

### 4.4 met 模块 ⚪

- [ ] $c = CO/CO_0$, $E = E_{min} + (E_{max}-E_{min})\sigma(k_E(c-1))$
- [ ] $D = D_0 \cdot k_{activity}$, $\Delta E = E - D$
- [ ] 静息下 $\Delta E \approx 0$ → $E_{min}$ 和 $D_0$ 需协调

### 4.5 neuro 模块（核心）⚪

- [ ] $N_{s,tar} = N_{s,0} - k_{s,\Delta E} \cdot \Delta E$
- [ ] $N_{p,tar} = N_{p,0} + k_{p,\Delta E} \cdot \Delta E$
- [ ] $dN_s/dt = (N_{s,tar}-N_s)/\tau_s$, $dN_p/dt = (N_{p,tar}-N_p)/\tau_p$
- [ ] $HR = HR_0 \cdot (1 + k_{hr,s}N_s - k_{hr,p}N_p)$
- [ ] ODE solver: 欧拉法 (纯 PyTorch, 无外部依赖)

### 4.6 可学习参数汇总 ⚪

| 参数 | 归属 | 个数 | 个体化? |
|------|------|:---:|:-----:|
| $SV_0, HR_0, CO_0$ | sv baseline | 3 | ✅ 每受试者 |
| $\tau_{rec}, \xi, m$ | sv dynamics | 3 | 共享 |
| $E_{min}, D_0$ | met baseline | 2 | 共享 |
| $N_{s,0}, N_{p,0}$ | neuro baseline | 2 | ✅ 每受试者 |
| $\tau_s, \tau_p$ | neuro dynamics | 2 | 共享 |
| $k_{s,\Delta E}, k_{p,\Delta E}$ | neuro gain | 2 | 共享 |
| $k_{hr,s}, k_{hr,p}$ | neuro→HR | 2 | 共享 |
| **合计** | | **16** | 5 个体化 + 11 共享 |

---

## Step 5：Phase 1 — HeartCycle 静息标定 ⚪

### 5.1 数据 ⚪
- [ ] Beat-level DataLoader：逐拍 HR/CO/SV，按 subject 分组
- [ ] 17 人，留一法交叉验证或 80/20 划分

### 5.2 目标函数 ⚪
- [ ] $\mathcal{L} = \lambda_{CO}\text{MSE}(CO) + \lambda_{SV}\text{MSE}(SV) + \lambda_{HR}\text{MSE}(HR) + \lambda_{reg}\|\theta\|^2$
- [ ] 前向模式：activity≡0 → L_model 模拟 → 对比观测

### 5.3 验证 ⚪
- [ ] 逐拍 CO/SV/HR 预测精度
- [ ] 个体化参数分布 (Age/BMI/Sex 相关性)
- [ ] $N_s, N_p$ 静息态轨迹 (应接近基线 $N_{s,0}, N_{p,0}$)

### 5.4 输出 ⚪
- [ ] 17 人个体化参数表
- [ ] 标定好的 L_model checkpoint → Phase 2 使用

---

## Step 6：Phase 2 — Treadmill 逆推 + Ns/Np vs HRV ⚪

> **这是论文的核心实验。**

### 6.1 数据 ⚪
- [ ] Treadmill 测试段 (992 段，选择 ramp_up + drop_off 完整的)
- [ ] 1Hz HR + Speed→MET 金标准

### 6.2 L_model 逆向求解 ⚪
- [ ] 输入：HR(t) 观测 + L_model 参数 Θ（来自 Phase 1）
- [ ] 优化：$k_{activity}(t)$ 使得 $HR_{pred}(t) \approx HR_{obs}(t)$
- [ ] 输出：$N_s(t), N_p(t), MET(t)$ 连续轨迹
- [ ] 方法：梯度下降优化 activity 序列，或神经网络参数化 activity(t)

### 6.3 HRV 计算 ⚪
- [ ] 从 RR 间期计算逐拍 HRV（或从 ECG 提取）
- [ ] 滑动窗口 (30s, stride=5s): SDNN, RMSSD, LF/HF, HF power
- [ ] ⚠️ Treadmill 数据为 1Hz HR，无原始 ECG → 需从 HR 反推近似 RR（HR→RR=60/HR），或接受分辨率限制

### 6.4 Ns/Np vs HRV 对比分析 ⚪

- [ ] **ramp_up 阶段**：
  - $N_s$ 单调上升？$N_p$ 单调下降？
  - LF/HF 是否因呼吸抑制而无趋势？
  - 量化：$N_s$ 上升斜率 vs LF/HF 变化量的跨受试者相关性
- [ ] **drop_off 阶段**：
  - $N_p$ 恢复速度 vs HR recovery (1min HR drop) 相关性
  - RMSSD 在恢复期能否捕捉迷走再激活？与 $N_p$ 对比
- [ ] **跨受试者**：
  - $N_s/N_p$ baseline 与 Age/BMI/Sex 的关系
  - 个体化参数与 HRV baseline 的相关性

### 6.5 HR2MET 闭环验证 ⚪
- [ ] L_model 输出的 MET(t) vs Speed→MET 金标准
- [ ] 分阶段 RMSE（不作为主要评估，仅作为"模型正确性"的佐证）
- [ ] 对比 V1 baseline RMSE 1.18（预期 L_model MET 精度不如 V1，但方向正确即可）

---

## Step 7：外部验证 + 医院 Holter 展望 ⚪

- [ ] PAMAP2 + PPG 上 Ns/Np 逆推
- [ ] 分活动类型对比 Ns/Np vs HRV
- [ ] 医院 24h Holter 数据接入预研

## Step 8：论文图表 + 报告 ⚪

- [ ] **核心图 1**: 单受试者 ramp_up+drop_off 的 Ns/Np 轨迹 + HRV 轨迹对比
- [ ] **核心图 2**: Np recovery vs HR recovery 散点图 (跨受试者)
- [ ] **核心图 3**: Ns/Np vs LF/HF 在运动阶段的对比 (boxplot / Bland-Altman)
- [ ] 个体化参数 t-SNE
- [ ] 最终报告

---

## 关键决策

| 决策 | 选择 | 原因 |
|------|------|------|
| **核心模型** | L_model 四模块 ODE | 直接输出 Ns/Np + MET，统一框架 |
| **HR2MET 定位** | L_model 的闭环验证 | MET 精度不重要，方向正确即可 |
| **V1 角色** | 纯数据 baseline | 量化"不依赖动力学能达到什么精度" |
| **HeartCycle** | 静息标定集 | 唯一有 CO/SV 金标准的数据 |
| **Treadmill** | 运动验证集 | Ns/Np vs HRV 对比的主战场 |
| **bp 模块** | 简化 ($u_{bp}=0$) | 无 BP 信号，接受限制 |
| **论文核心** | Ns/Np vs HRV @ 运动恢复期 | 动力学指标在 HRV 失效场景下的优势 |
| **逆向求解** | 优化 activity(t) 匹配 HR(t) | 非端到端训练，而是模型标定后的逆向推断 |
