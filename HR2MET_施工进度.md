# 施工进度

> 项目：L_model 动力学反演自主神经指标 vs HRV 对比
> 闭环验证：L_model → MET（即 HR2MET）
> 最后更新：2026-06-23

---

## 总体进度

```
██████████████░░░░░░  70%  (Phase 2 训练调参中)
```

| 阶段 | 状态 | 完成日期 |
|------|------|----------|
| Step 0：环境搭建 & 数据探索 | 🟢 已完成 | 2026-06-15 |
| Step 1：数据准备 + pkl 构建 | 🟢 已完成 | 2026-06-22 |
| Step 2：HR↔MET 相关性 & 分层分析 | 🟢 已完成 | 2026-06-16 |
| Step 3：HR2MET V1 baseline | 🟢 已完成 | 2026-06-17 |
| Step 4：L_model PyTorch 实现 + 代码重构 | 🟢 已完成 | 2026-06-22 |
| Step 5：Phase 1 — HeartCycle 静息标定 | 🟢 已完成 | 2026-06-23 |
| Step 6：Phase 2 — Treadmill 活动标定 | 🟡 训练调参 | 2026-06-23 |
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

## Step 4：L_model PyTorch 实现 ✅

> **文件**: `models/l_model.py` (L_model), `models/hr2met.py` (HR2MET V1 迁移)
> **Trainer**: `trainers/base_trainer.py`, `trainers/l_model_trainer.py`
> **可视化**: `visualize/plot_l_model.py`

### 4.1 架构 ✅

```
PersonalEncoder (Age, BMI, Sex) → latent z → {HR₀, SV₀, SBP₀, DBP₀, Ns₀, Np₀, CO₀, MAP₀, PP₀, T₀}
  ↓
共享增益 (37 params, 群体级, 梯度学习)
  ↓
L_model ODE → 全部观测量 (每步输出)
```

### 4.2 观测量 ✅
- [x] HR, CO, SV, MET (核心)
- [x] SBP, DBP, MAP, PP, u_bp (血压 + 压力反射)
- [x] N_s, N_p (自主神经)
- [x] R_f, E, D, ΔE, phase (中间状态)

### 4.3 参数分类 ✅
- [x] **共享增益** (28个, 全部 nn.Parameter, log-space): sv(13) + met(4) + bp(3) + neuro(8)
- [x] **个体基线** (10个, 由 PersonalEncoder 生成): HR₀,SV₀,CO₀,SBP₀,DBP₀,MAP₀,PP₀,Ns₀,Np₀,T₀
- [x] **生理约束**: clamp 在合理范围 (HR 20-250, SV 10-300, BP 30-250)
- [x] 总参数量: 112 (encoder 84 + gains 28)

---

## Step 5：Phase 1 — HeartCycle 静息标定 ✅

> **入口**: `train_phase1.py`
> **数据**: `data/build_heartcycle.py` — 212 records, 逐拍 HR/CO/SV (唯一有 CO/SV 金标准)
> **目标**: activity=0, 全参数训练 CO/SV/HR + ΔE 软约束

### 5.1 模型修改

- [x] 28 个 gain 参数全部 `nn.Parameter`（原 neuro+bp 为 `register_buffer`）
- [x] ODE 循环移除 10 处 `.item()` 调用，gradient 贯通所有参数
- [x] `_g()` 简化：不再需要 `named_buffers()` 分支
- [x] `_interp` → `LModel._resample()` 内置为静态方法

### 5.2 Loss 设计

- [x] `MSE(CO) + MSE(SV) + MSE(HR) + λ_de·MSE(ΔE,0) + L2 reg`
- [x] `λ_de = 0.5` 软约束：引导选出静息平衡点 ΔE≈0 的参数配置
- [x] `LModelTrainerConfig` 加 `lambda_de` 字段

### 5.3 数据修复

- [x] `heartcycle_collate_fn` mask 修复：原 `torch.ones(B, max_len)` → 正确标记 padding

### 5.4 训练结果

| 指标 | Best (epoch 5, mask 修复后) | 目标 |
|------|---------------------------|------|
| CO RMSE | 1.08 L/min (17%) | < 0.5 |
| SV RMSE | 20.33 mL (23%) | < 5 |
| HR RMSE | 9.77 bpm (14%) | < 3 |
| 稳态漂移 | 1.1 bpm/30s | < 2 ✅ |

**已知问题**: 过拟合（epoch 5 后 val 恶化），154 条训练数据 + 112 参数。后续需调参。

### 5.5 输出

- [x] checkpoint: `checkpoints/l_model_phase1/best.pt`
- [x] 17 人个体化参数
- [x] 可视化: `figures/l_model_phase1_resting.png`, `_train_sample.png`, `_val_sample.png`

---

## Step 6：Phase 2 — Treadmill 活动标定 �

> **入口**: `train_phase2.py`
> **数据**: 992 records, 1Hz HR + Speed→MET, 通过 `make_treadmill_datasets()` 托管
> **目标**: activity=MET, 全参数低 lr 微调 met + neuro 运动响应

### 6.1 数据管道

- [x] `build_treadmill.py` 新增 `make_treadmill_datasets()`: pkl → DataFrame → split(7:1.5:1.5) → normalize → HR2METDataset → DataLoader
- [x] 完全复用 `build_dataframe` + `HR2METDataset` + `hr2met_collate_fn`

### 6.2 Trainer 简化

- [x] 删除 `_validate_treadmill` / `_compute_loss_treadmill`（重复 BaseTrainer.fit()）
- [x] `fit_treadmill` 只设 `_phase=2` + 低 lr → `self.fit(train_dl, val_dl)`
- [x] `compute_loss` 根据 `self._phase` 分发，Phase 2 loss 在物理单位计算
- [x] Trainer 从 270 行精简到 160 行

### 6.3 Bug 修复

- [x] **时间戳 bug**: `HR2METDataset.time` 是归一化的 (0~1)，导致 ODE 只跑 1s (2 步)
- [x] 修复: `t_end = chunk_size`, `t_obs = t_stamps * t_end` → ODE 正确运行 120 步 (60s @ dt=0.5)

### 6.4 当前状态

- [x] 管道打通，GPU 18s/epoch，loss 回传正常
- [ ] 全量训练: `python train_phase2.py --device cuda --epochs 30`
- [ ] 目标: HR RMSE < 10 bpm, MET RMSE < 2 MET

### 6.5 inverse_treadmill

- [x] 保留在 `LModelTrainer` 中 — Step 7 外部验证的核心推理工具
- [ ] 训练完成后验证 Ns/Np 与 HRV 对比

### 6.6 文件清理

- [x] `train_l_model.py` → `train_phase1.py` + `train_phase2.py`
- [x] `evaluate_treadmill.py` 删除（功能已迁移）

---

## Step 7：外部验证 + 医院 Holter 展望 ⚪

> **核心工具**: `inverse_treadmill`（仅需 HR 即可反推 Ns/Np）

- [ ] PAMAP2: 分活动类型 (walking/cycling/running) 对比 Ns/Np vs HRV
- [ ] PPG_FieldStudy: 自由生活场景下的 Ns/Np 推断
- [ ] 医院 24h Holter 数据接入预研

## Step 8：论文图表 + 报告 ⚪

- [ ] **核心图 1**: 单受试者 ramp_up+drop_off Ns/Np 轨迹 + HRV (SDNN/RMSSD/LFHF) 轨迹对比
- [ ] **核心图 2**: Np recovery vs HR recovery 散点图 (跨受试者)
- [ ] **核心图 3**: Ns/Np vs LF/HF 在运动阶段的 Bland-Altman / 相关性
- [ ] 个体化参数 t-SNE (HeartCycle 17 人)

---

## 关键决策

| 决策 | 选择 | 原因 |
|------|------|------|
| **核心模型** | L_model 四模块 ODE | 直接输出 Ns/Np + MET，统一框架 |
| **HR2MET 定位** | L_model 的闭环验证 | MET 精度不重要，方向正确即可 |
| **V1 角色** | 纯数据 baseline | 量化"不依赖动力学能达到什么精度" |
| **HeartCycle** | 静息标定集 | 唯一有 CO/SV 金标准的数据 |
| **Treadmill** | 运动标定 + 验证集 | 有 Speed→MET 金标准，可直接监督训练 |
| **bp 模块** | 简化 ($u_{bp}=0$) | 无 BP 信号，接受限制 |
| **论文核心** | Ns/Np vs HRV @ 运动恢复期 | 动力学指标在 HRV 失效场景下的优势 |
| **Phase 1 训练** | 全参数 + E=D 软约束 | ODE 闭环耦合，需所有参数可训练；MSE(ΔE,0) 引导选出静息平衡点 ΔE≈0 的参数配置 |
| **Phase 2 训练** | 端到端监督, 复用 HR2METDataset | Treadmill 有 MET 金标准，直接训练；低 lr 锚定 Phase 1 |
| **neuro/bp 参数** | register_buffer → nn.Parameter | 全 28 个 gain 可学习，log-space 保证正值 |
| **逆推求解** | 保留为推理工具 | Phase 2 训练后用于外部数据的 Ns/Np 推断 |
| **文件拆分** | train_l → phase1 + phase2 | 独立入口，各自清晰 |
