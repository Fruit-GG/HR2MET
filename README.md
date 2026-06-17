# HR2MET：从连续心率推断活动强度的神经 ODE 模型

> **一句话**：给定 30s 连续心率 $HR(t)$ + 个体画像（Age, BMI, Sex），用**个性化神经 ODE** 输出当前 MET。
>
> 核心理念：不靠 Speed/VO₂，仅凭 HR 波形 + 个体特征 → MET。
>
> 项目状态：🚧 Step 3 进行中 | 创建日期：2026-06-09

---

## 项目定位

```
Apple_HR（Nazaret 2023）:  Activity → 神经 ODE → HR(t)   ✅ 正向，代码在 ode/
HR2MET（本项目）:         HR(t)  → 神经 ODE → MET(t)  🟡 逆向推断
```

---

## 核心设计：四种推理场景

模型通过 **CalibrationEncoder + SubjectEmbedding** 双路径支持所有用户类型：

| 场景 | 校准数据 | 用户类型 | 模型路径 |
|------|----------|----------|----------|
| **A** | ✅ 60s HR+MET | 库内用户 | CalibrationEncoder + SubjectEmbedding |
| **B** | ❌ 无 | 库内用户 | SubjectEmbedding + static |
| **C** | ✅ 60s HR+MET | 库外新用户 | CalibrationEncoder + static |
| **D** | ❌ 无 | 库外新用户 | 仅 static fallback |

校准数据：同一 workout 前 60s 的 HR+MET 配对，用于让模型快速"认识"新用户的生理特征。

---

## 模型选型

两阶段路线，确保数据流正确后再做复杂化：

| 版本 | 类型 | 状态 | 预期 R² |
|------|------|------|----------|
| **v1: Encoder-Decoder** | 纯监督学习 | 🟡 实现中 | 0.65~0.70 |
| **v2: 神经 ODE** | ODE solver + 物理先验 | ⚪ 规划中 | 0.68~0.75 |
| 二次回归 | 统计基线 | ✅ Step 2 | 0.61 |

> v1 复用 `ode/modules_cnn.py` 的 CausalCNN/CNNEncoder 和 `ode/modules_dense_nn.py` 的 DenseNN。

---

## 数据

| 数据源 | 用途 | 规模 |
|--------|------|------|
| **Treadmill** | 训练 + 验证（含 Speed → MET 金标准） | 992 测试段，574K 点 |
| **PPG_FieldStudy** | 自由生活测试（15 人，含活动标签） | S1-S15 |
| **PAMAP2** | 多活动类型测试（IMU + HR） | 9+5 人 |

---

## 快速开始

```bash
git clone https://github.com/Fruit-GG/HR2MET.git
cd HR2MET
pip install -r requirements.txt

# Step 2 探索性分析
python step2_hr_met_analysis.py

# Step 3 模型实现（即将开始）
# python step3_train_model.py
```

详细施工进度见 [`HR2MET_施工进度.md`](HR2MET_施工进度.md)，技术方案见 [`HR2MET_项目规划.md`](HR2MET_项目规划.md)。
