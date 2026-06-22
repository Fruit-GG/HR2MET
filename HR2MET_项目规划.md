# 项目规划：基于心血管动力学模型的自主神经评估

> 核心目标：用动力学方程（L_model）从 HR 反演 $N_s, N_p$，替代 HRV 做运动状态下的自主神经评估
> 闭环验证：L_model 的 met 模块输出 MET → 即 HR2MET（证明动力学系统正确）
> 创建日期：2026-06-09 | 修订：2026-06-22

---

## 0. 一句话说清这个项目在做什么

```
HR(t) ──→  L_model 逆向求解  ──→  Ns(t), Np(t)  ←── 核心产出（自主神经指标）
                │
                └──→ MET(t)  ←── 闭环验证（HR2MET，证明模型正确）
```

**传统 HRV 的问题**：运动时呼吸性窦性心律不齐被压制 → LF/HF 失效。  
**我们的方案**：动力学方程不依赖频域分解 → $N_s, N_p$ 在全状态（静息/运动/恢复）下都有效。

**论文核心对比**：`L_model 反演的 Ns/Np  vs  传统 HRV 指标` @ 运动恢复期。

---

## 1. L_model：核心动力学系统

### 1.1 四模块 ODE 系统

```
activity(t) ──→ met ──→ ΔE(t) ──→ neuro ──→ Ns(t), Np(t) ──→ HR(t)
                  ↑                    ↑
                CO(t)               u_bp(t) ←── bp ←── SBP/DBP/MAP
                  ↑
                SV(t) ←── sv ←── HR, BP, Ns
```

### 1.2 各模块方程（简化版，适配可用数据）

**bp 模块**（简化：HeartCycle 无 BP 信号）：
- 设 $u_{bp}=0$（假设压力反射在运动主导场景下贡献小）
- 或：文献固定 $MAP_0=93$ mmHg

**sv 模块**：
$$\frac{dR_f}{dt} = \frac{1-R_f}{\tau_{rec}} - \xi \cdot S_{act}(t) \cdot \left(\frac{HR}{HR_0}\right)^m R_f$$

$$SV = SV_0 \cdot R_f \cdot (1 + k_{con,s} \cdot N_s)$$

$$CO = \frac{HR \cdot SV}{1000}$$

**met 模块**：
$$c = CO/CO_0, \quad E = E_{min} + (E_{max}-E_{min}) \cdot \sigma(k_E(c-1))$$
$$D = D_0 \cdot k_{activity}, \quad \Delta E = E - D$$

**neuro 模块**（核心产出）：
$$N_{s,tar} = N_{s,0} - k_{s,\Delta E} \cdot \Delta E$$
$$N_{p,tar} = N_{p,0} + k_{p,\Delta E} \cdot \Delta E$$
$$\frac{dN_s}{dt} = \frac{N_{s,tar} - N_s}{\tau_s}, \quad \frac{dN_p}{dt} = \frac{N_{p,tar} - N_p}{\tau_p}$$
$$HR = HR_0 \cdot (1 + k_{hr,s}N_s - k_{hr,p}N_p)$$

### 1.3 两种运行模式

| 模式 | 输入 | 输出 | 用途 |
|------|------|------|------|
| **前向** | activity(t), 参数 Θ | HR(t), CO(t), SV(t), Ns(t), Np(t) | HeartCycle 标定 |
| **逆向** | HR(t), 参数 Θ（已标定） | Ns(t), Np(t), MET(t) | Treadmill 验证 + 医院 Holter |

逆向求解：给定 HR(t)，优化 activity(t) 使得模型输出的 HR 匹配观测 → 同时得到 Ns(t), Np(t)。

---

## 2. 数据与标定策略

### 2.1 数据全景

| 数据 | 规模 | 可用信号 | 角色 |
|------|------|----------|------|
| **HeartCycle** | 17人, 212段, ~1700拍 | HR, CO, SV（逐拍）+ ECG | **标定**：静息态 sv+met+neuro 参数 |
| **Treadmill** | 857人, 992段, 574K点 | HR, MET（1Hz）, Age/BMI/Sex | **验证**：运动恢复期 Ns/Np vs HRV 对比 |
| PPG_FieldStudy | 15人, ~35h | HR, 活动标签→MET | 外部验证 |
| PAMAP2 | 9人, ~8h | HR, 活动标签→MET | 外部验证 |
| 医院 Holter | 不公开 | 24h ECG → RR → HR | 最终应用：昼夜 Ns/Np 节律 |

### 2.2 两阶段标定-验证流程

```
Phase 1: HeartCycle 静息标定
  输入: HR(t), demographics
  目标: CO(t), SV(t)  ← 逐拍金标准
  学习: L_model 参数 Θ = {SV₀, HR₀, τrec, τs, τp, ks, kp, ...}
  产出: 17 人个体化参数 + 静息 Ns(t), Np(t)
        ↓
Phase 2: Treadmill 运动验证（核心实验）
  输入: HR(t)  ← treadmill 1Hz
  固定: L_model 参数 Θ（来自 Phase 1）
  逆向: 优化 activity(t) → 匹配 HR(t) → 输出 Ns(t), Np(t), MET(t)
  对比: Ns/Np vs HRV (SDNN, RMSSD, LF/HF) 在 ramp_up + drop_off 的表现
```

### 2.3 HeartCycle 能标定什么（⚠️ 约束）

| 模块 | 可标定 | 不可标定 | 策略 |
|------|:------:|:------:|------|
| bp | — | SBP/DBP/MAP 全 -1 | 设 $u_{bp}=0$，接受简化 |
| sv | SV, CO | Pre/Aft (BP依赖) | 去掉 BP 项，保留 $R_f$ + $N_s$ 项 |
| met | $E_{min}$, $D_0$（静息基线） | $E_{max}$, $k_E$（无负荷变化） | 固定 $E_{max}$=10, $k_E$=5，只标 $E_{min}$ |
| neuro | $\tau_s, \tau_p, k_{s,\Delta E}, k_{p,\Delta E}$ | $k_{s,bp}, k_{p,bp}$（无 BP） | 仅标 $\Delta E$ 驱动项 |

---

## 3. HR2MET：闭环验证（次要目标）

### 3.1 定位

HR2MET 不是独立模型——它是 **L_model 前向运行的 met 模块输出**。  
如果 L_model 的动力学是正确的，那么 met 模块输出的 MET 应该匹配 Treadmill 的 Speed→MET 金标准。

### 3.2 与 V1/V2 的关系

| 版本 | 本质 | 状态 |
|------|------|------|
| V1 (Encoder-Decoder) | 纯黑箱 HR→MET | RMSE 1.18 ✅ 保留作为 baseline |
| V2 (简单 ODE) | 一阶 ODE 解码器 | RMSE 3.56，过于简化 |
| **L_model** | 完整四模块 ODE | ← 这才是真正的"V3" |

V1 的价值：作为"不依赖动力学方程的纯数据方法能达到什么精度"的参照。

---

## 4. 核心实验设计：Ns/Np vs HRV @ 运动恢复期

### 4.1 实验假设

> **H1**: L_model 反演的 $N_s(t), N_p(t)$ 在运动 ramp_up 阶段单调变化（$N_s$↑, $N_p$↓），与生理预期一致。  
> **H2**: 在运动状态下，$N_s/N_p$ 比 HRV 指标（LF/HF, SDNN）更能反映自主神经状态（HRV 在运动时因呼吸抑制而失效）。  
> **H3**: drop_off 阶段 $N_p$ 的恢复速度与 HR recovery（运动后 1min HR 下降量）显著相关。

### 4.2 对比指标

| 指标 | 来源 | 静息可用 | 运动可用 | 恢复可用 |
|------|------|:---:|:---:|:---:|
| SDNN | HRV 时域 | ✅ | ❌ 运动噪声 | ⚠️ |
| RMSSD | HRV 时域（迷走） | ✅ | ❌ | ⚠️ |
| LF/HF | HRV 频域 | ✅ | ❌ 呼吸压制 LF | ❌ |
| **$N_s(t)$** | **L_model** | ✅ | ✅ | ✅ |
| **$N_p(t)$** | **L_model** | ✅ | ✅ | ✅ |
| $N_s/N_p$ ratio | L_model | ✅ | ✅ | ✅ |

### 4.3 分析方法

1. 对 Treadmill 每个测试段的三阶段（warm_up / ramp_up / drop_off），分别计算：
   - 传统 HRV：滑动窗口（30s, 步长 5s）→ SDNN, RMSSD, LF/HF
   - L_model：逆向求解 → $N_s(t), N_p(t)$ 连续轨迹
2. 量化对比：
   - ramp_up 阶段：$N_s$ 上升斜率 vs LF/HF 是否有单调趋势？
   - drop_off 阶段：$N_p$ 恢复时间常数 vs HR recovery 相关性
   - 跨受试者：$N_s/N_p$ 与 Age/BMI/Sex 的关系是否与已知生理一致？

---

## 5. 代码架构

```
HR2MET/
├── models/
│   ├── l_model.py              # L_model (bp+sv+met+neuro ODE 系统) ← 核心
│   └── hr2met.py               # HR2MET V1 (baseline, 已有)
├── trainers/
│   ├── base_trainer.py         # 共享基类
│   └── l_model_trainer.py      # L_model 训练（HeartCycle 标定 + Treadmill 逆推）
├── ode/                        # Apple 参考代码（不动）
├── train_l_model.py            # Phase 1: HeartCycle 标定
├── evaluate_treadmill.py       # Phase 2: Treadmill 逆推 + Ns/Np vs HRV 对比
├── train_hr2met.py             # V1 baseline 训练（保留）
├── build_dataset.py            # 数据集构建
└── visualize/
    ├── plot_l_model.py          # Ns/Np 轨迹, 模块内部状态
    └── plot_comparison.py       # Ns/Np vs HRV 对比图 ← 论文核心图
```

---

## 6. 实施步骤

| Step | 内容 | 状态 |
|------|------|------|
| Step 0 | 环境搭建 + 数据探索 | ✅ |
| Step 1 | 数据准备 + pkl 构建 | ✅ |
| Step 2 | HR↔MET 相关性分析 | ✅ |
| Step 3 | HR2MET V1 baseline | ✅ |
| **Step 4** | **L_model PyTorch 实现 (models/l_model.py)** | ⚪ |
| **Step 5** | **Phase 1: HeartCycle 静息标定** | ⚪ |
| **Step 6** | **Phase 2: Treadmill 逆推 + Ns/Np vs HRV 对比** | ⚪ |
| Step 7 | 外部验证 (PAMAP2 + PPG) | ⚪ |
| Step 8 | 论文图表 + 报告 | ⚪ |

---

## 7. 关键决策

| 决策 | 选择 | 原因 |
|------|------|------|
| 核心模型 | L_model 四模块 ODE | 可同时输出 Ns/Np 和 MET |
| HR2MET 定位 | L_model 的闭环验证，非独立产品 | MET 精度不重要，方向正确即可 |
| V1 角色 | 纯数据 baseline | 量化"黑箱能到什么精度"vs"机理模型" |
| HeartCycle 角色 | 静息标定集 | 唯一有 CO/SV 金标准的数据 |
| Treadmill 角色 | 运动验证集 | Ns/Np vs HRV 对比的主战场 |
| bp 模块 | 简化（$u_{bp}=0$） | 无 BP 信号，接受限制 |
| 论文核心图 | Ns/Np vs HRV 三阶段对比 | 证明动力学指标优于 HRV |

---

## 8. 参考文献

1. Nazaret et al. "Modeling Personalized Heart Rate Response..." *NPJ Digital Medicine*, 2023.
2. Illueca Fernandez et al. "HeartCycle: Synchronized ICG and ECG..." *PhysioNet*, 2025.
3. Babakhani et al. "Deep Learning for Metabolic Rate Estimation..." *BMVC Workshop*, 2025.
4. [HRV during exercise 相关文献待补充]
