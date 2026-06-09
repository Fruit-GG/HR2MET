# HR2MET 施工进度

> 项目：从连续心率推断活动强度的轻量模型
> 仓库：https://github.com/Fruit-GG/HR2MET.git
> 最后更新：2026-06-09

---

## 总体进度

```
████░░░░░░░░░░░░░░░░  20%  整体进度
```

| 阶段 | 状态 | 完成日期 |
|------|------|----------|
| Step 0：环境搭建 & 数据统计 | 🟢 进行中 | — |
| Step 1：数据准备 + 标签构建 | ⚪ 未开始 | — |
| Step 2：特征工程 + 特征矩阵构建 | ⚪ 未开始 | — |
| Step 3：基线模型训练 + 消融实验 | ⚪ 未开始 | — |
| Step 4：非线性模型 + 对比 | ⚪ 未开始 | — |
| Step 5：全面评估 + 可视化 + 报告 | ⚪ 未开始 | — |

---

## Step 0：环境搭建 & 数据统计

**目标**：建立项目结构，统计三个数据源的形状和特征。

### 子任务

- [x] GitHub 仓库初始化 & .gitignore 配置
- [x] README.md 项目介绍
- [ ] 数据形状统计脚本 `data_exploration/explore_datasets.py`
- [ ] 数据可视化脚本 `data_exploration/visualize_datasets.py`
- [ ] `requirements.txt` 环境依赖

### 数据源一览

| 数据源 | 路径 | 规模 |
|--------|------|------|
| Treadmill | `extra_data/Treadmill/` | 992 受试者, ~575K 条记录 |
| PPG_FieldStudy | `extra_data/PPG_FieldStudy/` | 15 受试者 (S1-S15) |
| PAMAP2 | `extra_data/PAMAP2_Dataset/` | 9 受试者 (Protocol) + 5 受试者 (Optional) |

---

## Step 1：数据准备 + 标签构建

**目标**：加载 Treadmill 数据，计算 MET 标签，完成清洗和划分。

**文件**：`data_exploration/stage1_data_prep.py`

### 子任务

- [ ] 加载 Treadmill 数据
- [ ] 计算 `MET_true`（从 VO₂ + Weight）
- [ ] 数据清洗（HR/VO₂/MET 异常值处理）
- [ ] 按 ID 做训练/验证/测试划分（70/15/15）
- [ ] 保存划分结果（确保可复现）

### 数据清洗规则

| 规则 | 条件 | 处理方式 |
|------|------|----------|
| HR 异常 | HR < 30 或 HR > 220 | 标记为 NaN |
| VO₂ 异常 | VO₂ ≤ 0 或 VO₂ > 8000 | 标记为 NaN |
| MET 异常 | MET < 0.5 或 MET > 30 | 标记为 NaN |
| 个体缺失 | 无法匹配 subject-info | 删除该 ID_test |
| 记录过短 | ID_test 总时长 < 90s | 删除该 test |

---

## Step 2：特征工程 + 特征矩阵构建

**目标**：实现滑动窗口特征提取，构建完整特征矩阵。

**文件**：`data_exploration/stage2_features.py`

### 子任务

- [ ] 实现 `extract_hr_window_features()` 函数
- [ ] 对每个 ID_test，在每个时间点构建特征向量
- [ ] 处理窗口边界（前 30s 无法构建完整窗口）
- [ ] 输出特征矩阵统计摘要

### 特征列表

| 类别 | 特征 |
|------|------|
| 瞬时值 | `HR_now` |
| 趋势 | `HR_delta_5s`, `HR_delta_15s`, `HR_delta_30s` |
| 加速度 | `HR_accel` |
| 窗口统计 | `HR_mean_30s`, `HR_std_15s`, `HR_min_30s`, `HR_max_30s` |
| 相位 | `HR_is_rising`, `HR_is_falling`, `HR_is_steady` |
| 个体基线 | `HR_baseline`, `HR_above_baseline` |
| 个体画像 | `Age`, `BMI`, `Sex` |

---

## Step 3：基线模型训练 + 消融实验

**目标**：训练线性基线模型，进行消融实验证明各特征组的价值。

**文件**：`data_exploration/stage3_baseline_models.py`

### 子任务

- [ ] OLS-静态（仅 HR_now）
- [ ] OLS-窗口（全特征线性）
- [ ] Lasso（自动特征选择）
- [ ] 消融实验 A-F

### 消融实验设计

| 实验 | 特征 | 目的 |
|------|------|------|
| A | 仅 HR_now | 证明单一 HR 不够 |
| B | HR_now + 个体画像 | 个体化的价值 |
| C | HR_now + 时间特征 | 时间窗口的价值 |
| D | 全特征 | 完整模型 |
| E | D - HR_delta | 趋势特征的价值 |
| F | D - 个体画像 | 个体特征的价值 |

---

## Step 4：非线性模型 + 对比

**目标**：训练非线性模型，与基线对比，选择最终模型。

**文件**：`data_exploration/stage4_nonlinear_models.py`

### 子任务

- [ ] 随机森林
- [ ] （可选）轻量 MLP / XGBoost
- [ ] 模型对比表
- [ ] 模型轻量化（目标 < 100KB）

---

## Step 5：全面评估 + 可视化 + 报告

**目标**：分阶段/分层评估最终模型，输出完整报告。

**文件**：`data_exploration/stage5_evaluation.py`

### 子任务

- [ ] 分阶段误差评估（Rest_Pre / Transition / Exercise / Rest_Post）
- [ ] 分层误差评估（Age × Sex × BMI）
- [ ] 好案例 + 坏案例可视化
- [ ] 特征重要性分析
- [ ] Bland-Altman 图
- [ ] 撰写完整报告

---

## 关键决策点

| 决策 | 选项 | 建议 |
|------|------|------|
| 窗口长度 w | 15s / 30s / 60s | 先用 30s |
| 是否按 ID_test 分段建模 | 是 / 否 | 否（通用推断） |
| 是否区分热身阶段 | 是 / 否 | 训练时保留，评估时标注 |

---

## 预期成果

- 模型参数文件（`.pkl` 或 `.json`），< 100KB
- 特征提取函数 `extract_hr_window_features()`
- 推理函数 `hr2met_predict()`
- 误差说明文档

> 📋 详细技术方案见 [README.md](README.md)
