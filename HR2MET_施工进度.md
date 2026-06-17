# HR2MET 施工进度

> 项目：神经 ODE 模型从 HR 波形推断 MET
> 仓库：https://github.com/Fruit-GG/HR2MET.git
> 最后更新：2026-06-17

---

## 总体进度

```
█████████████░░░░░░░  65%  整体进度
```

| 阶段 | 状态 | 完成日期 |
|------|------|----------|
| Step 0：环境搭建 & 数据探索 | 🟢 已完成 | 2026-06-15 |
| Step 1：数据准备 + 标签构建 | 🟢 已完成 | 2026-06-15 |
| Step 2：HR↔MET 相关性 & 分层分析 | 🟢 已完成 | 2026-06-16 |
| Step 3：模型实现 + 训练流水线 | � 已完成 | 2026-06-17 |
| Step 4：消融实验 + 基准对比 | ⚪ 未开始 | — |
| Step 5：外部验证（PAMAP2 + PPG） | ⚪ 未开始 | — |
| Step 6：全面评估 + 可视化 + 报告 | ⚪ 未开始 | — |

---

## Step 0：环境搭建 & 数据探索 ✅

- [x] GitHub 仓库初始化 & .gitignore 配置
- [x] README.md 项目介绍
- [x] data_loader.py 模块化数据加载
- [x] explore_datasets.py / visualize_datasets.py
- [x] Treadmill 数据质量检查
- [x] PPG_FieldStudy 通道映射修正
- [x] PAMAP2 结构理解

## Step 1：数据准备 + 标签构建 ✅

- [x] Speed2MET() 线性插值
- [x] data_clean() 清洗
- [x] build_treadmill_dataset() + 三阶段分割
- [x] load_treadmill_dataset() from pkl

## Step 2：HR↔MET 相关性 & 分层分析 ✅

分析脚本: step2_hr_met_analysis.py | 报告: Step2_分析报告.md

- [x] 3.1 单测试段三阶段可视化
- [x] 3.2 分阶段全局相关性 (ramp_up R2=0.52)
- [x] 3.3 分层斜率 + ANCOVA (BMI/Age/Sex 全部 p0)
- [x] 3.4 阶段特异性个体差异 (基线HR/个人斜率/恢复速度)
- [x] 3.5 线性vs二次vs三次 + 95% CI/PI (二次最优 R2=0.606)
- [x] 3.6 高MET人群画像 + BMIxAge交叉分组

## Step 3：模型实现 + 训练流水线 🟡

### 3.1 基础数据处理 ✅
- [x] 从 treadmill_dataset.pkl 构建 DataFrame (参照 WorkoutDataset 模式)
- [x] 1Hz 插值 + 按 ID 70/15/15 划分 + z-score 标准化
- [x] HR2METDataset: chunk_size=30, stride=5 (参照 ode/data.py)
- [x] hr2met_collate_fn + make_dataloaders
- [x] 输出 78K train / 18K val / 17K test chunks

### 3.2 校准数据 + 四种场景构造 ✅
- [x] 每个 workout 随机采样校准段 + 重叠补零 + 跨越检测
- [x] 四种场景样本生成 (A/B/C/D) + 场景比例采样
- [x] subject_idx 映射 (0~854 有效, -1 外部)
- [x] collate_fn 支持 context + scene + subject_idx 字段
- [x] 输出 312K train / 72K val / 67K test samples

### 3.3 模型实现 (v1: Encoder-Decoder) ✅
- [x] CalibrationEncoder (CausalCNN, chunk_size×2→32)
- [x] HRTargetEncoder (CausalCNN, chunk_size→32)
- [x] SubjectEmbedding (nn.Embedding, 855→32)
- [x] StaticEncoder (DenseNN, 3→32)
- [x] MET Decoder (DenseNN, 32→128→64→chunk_size)
- [x] 训练循环 (MSE + Embedding L2 reg, early stopping patience=15)
- [x] **Test RMSE: 1.18 MET** (1.77M params)

### 3.4 模型实现 (v2: 神经 ODE) ✅
- [x] ODE: dMET/dt = k·(α·HR(t) + β - MET(t)), MET(0)=met_context[-1]
- [x] ODE 参数解码器: z → Linear→Softplus→Linear(3) → sigmoid→output_bounds
- [x] 欧拉法 solver (纯 PyTorch, 无 torchdiffeq 依赖), step_size=0.5
- [x] output_bounds: k∈[0,10], α∈[0,0.15], β∈[-10,5]
- [x] **Test RMSE: 3.56 MET** (1.66M params) — ODE 形式过简, V1 更优
- [x] v1 vs v2 性能对比 ✅ 已完成, V1 胜出

### 3.5 PAMAP2 + PPG 数据适配
- [ ] PAMAP2: .dat -> HR + 活动标签 -> MET
- [ ] PPG_FieldStudy: .h5 -> HR + 活动标签 -> MET
- [ ] 统一输入格式

### 3.6 训练配置
| 超参 | 默认值 |
|------|--------|
| chunk_size | 180s |
| context_size | 180s |
| batch_size | 128 |
| lr | 1e-3 |
| embedding_dim | 32 |
| calib_encoder_channels | 2,64,128,256 |
| hr_encoder_channels | 1,64,128,256 |
| decoder_layers | 128,64 |
| lambda_emb | 0.01 |
| gradient_clip | 5.0 |

## Step 4：消融实验 + 基准对比 ⚪

- [ ] 二次回归基线
- [ ] MLP 静态基线
- [ ] TCN 时序基线
- [ ] Encoder-Decoder + Embedding (完整)
- [ ] 消融: 去掉Embedding / 去掉Encoder / 仅MLP

## Step 5：外部验证 ⚪

- [ ] PAMAP2 zero-shot 评估
- [ ] PPG_FieldStudy zero-shot 评估
- [ ] 分活动类型误差

## Step 6：全面评估 + 报告 ⚪

- [ ] 分阶段误差表
- [ ] Bland-Altman 图
- [ ] Embedding t-SNE
- [ ] 好/坏案例轨迹图
- [ ] 最终报告

---

## 关键决策

| 决策 | 选择 | 原因 |
|------|------|------|
| 模型路线 | Encoder-Decoder + Embedding | 可解释 + 个体化 |
| 基准 | TCN + 二次回归 | Babakhani 2025 |
| 窗口 | 30s | CCF tau*=32s |
| 划分 | 按ID (非按行) | 防数据泄露 |
