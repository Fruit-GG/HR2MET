# HR2MET：从连续心率推断活动强度的轻量模型

> **一句话描述**：给定 30-60 秒的连续心率 $HR(t)$ 和个体画像（年龄、BMI、性别），输出当前时刻的活动强度 $MET(t)$。
>
> 核心理念：不靠 Speed/VO₂，仅凭一段连续 HR 波形 + 个体特征，快速输出 MET 估计值。
>
> 项目状态：🚧 施工中 | 创建日期：2026-06-09

---

## 项目定位

```
Stage I-II:  HR ↔ Speed 基础相关性      ✅ 已完成
Stage III:   Speed → MET → HR 正向分层   ✅ 已完成（简单映射方法）
HR2MET:      HR(t) + 个体特征 → MET(t)   🟡 本项目（逆问题，轻量模型）
L_model:     Activity → 动力学 → HR       🟡 正向机理模型（更复杂）
```

HR2MET 位于"简单回归"和"全动力学模型"之间——**比查表聪明，比机理模型轻量**。

### 为什么叫 HR2MET

- **HR**：输入，连续心率波形
- **2**：映射 / 推断
- **MET**：输出，代谢当量（活动强度单位）
- 整体谐音 "Hard to Met" → 从心率艰难推断代谢，但本模型让它变简单

---

## 问题形式化

### 输入

| 输入项 | 类型 | 说明 |
|--------|------|------|
| $HR_{t-w:t}$ | 时间序列 | 当前时刻及前 $w$ 秒的心率值（建议 $w = 30$ 或 $60$ 秒） |
| 个体画像 | 静态标量 | Age（岁）、BMI（kg/m²）、Sex（0/1） |

### 输出

| 输出项 | 类型 | 范围 | 说明 |
|--------|------|------|------|
| $\widehat{MET}(t)$ | 标量 | 1.0 ~ 23.0 | 当前时刻的 MET 估计值 |
| $uncertainty(t)$ | 标量 | ≥0 | 估计的不确定性（可选但推荐） |

### 金标准标签

Treadmill 数据有 $VO_2$（mL/min），可换算精确 MET：

$$MET_{true} = \frac{VO_2}{3.5 \times Weight}$$

---

## 数据来源

本项目使用三个数据源：

| 数据源 | 路径 | 说明 |
|--------|------|------|
| **Treadmill** | `extra_data/Treadmill/` | 跑步机测试，含 VO₂ 金标准，992 名受试者 |
| **PPG_FieldStudy** | `extra_data/PPG_FieldStudy/` | 15 名受试者的现场 PPG 数据，含活动标签 |
| **PAMAP2** | `extra_data/PAMAP2_Dataset/` | 9 名受试者的 IMU + HR 数据，多活动类型 |

> ⚠️ 数据文件不上传 GitHub，请自行放置到 `extra_data/` 目录。

---

## 模型选型

| 模型 | 优点 | 推荐度 |
|------|------|--------|
| **Lasso 回归** | 自动特征选择、可解释、极轻量 | ⭐⭐⭐⭐⭐ |
| **随机森林 (RF)** | 捕捉非线性、提供 feature importance | ⭐⭐⭐⭐ |
| **轻量 MLP** | 非线性、表达力强 | ⭐⭐⭐ |
| **XGBoost** | 精度通常最高 | ⭐⭐⭐ |

### 推荐路径

```
Lasso → 随机森林 → 最优模型 → 轻量化 → < 100KB 模型文件
```

---

## 特征工程

从滑动窗口 $[t-w, t]$ 提取多维特征：

- **瞬时值**：`HR_now`
- **趋势**：`HR_delta_5s`, `HR_delta_15s`, `HR_delta_30s`
- **加速度**：`HR_accel`
- **窗口统计**：`HR_mean_30s`, `HR_std_15s`, `HR_min_30s`, `HR_max_30s`
- **相位特征**：`HR_is_rising`, `HR_is_falling`, `HR_is_steady`
- **个体基线**：`HR_baseline`
- **个体画像**：`Age`, `BMI`, `Sex`

---

## 评估体系

| 指标 | 目标 |
|------|------|
| RMSE | < 1.5 MET |
| MAE | < 1.0 MET |
| R² | > 0.65 |
| Pearson r | > 0.80 |

分阶段评估（Rest_Pre / Transition_Up / Exercise_Steady / Transition_Down / Rest_Post）

---

## 预期成果与局限

### 可以做到的
- ✅ 从 30s HR 窗口推断 MET，误差 ±1.5 MET 以内
- ✅ 区分静止/运动（准确率 > 95%）
- ✅ 区分轻度/中度/剧烈活动（准确率 > 75%）

### 做不到的
- ❌ 无法区分情绪性 HR 升高和运动性 HR 升高
- ❌ Transition 阶段误差较大
- ❌ 不能替代气体代谢分析精度

---

## 快速开始

```bash
git clone https://github.com/Fruit-GG/HR2MET.git
cd HR2MET
# 将数据放入 extra_data/ 目录
pip install -r requirements.txt
python data_exploration/explore_datasets.py
```

详细施工进度见 [`HR2MET_施工进度.md`](HR2MET_施工进度.md)。
