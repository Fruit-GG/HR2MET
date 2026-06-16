"""
Step 2: HR ↔ MET 相关性 & 分层分析
===================================
函数式结构：每个分析独立为一个函数，main() 串联调用。

主流程输出:
  figures/step2_single_*.png           (3.1 单测试段可视化)
  figures/step2_hr_met_scatter.png     (3.2 分阶段相关性)
  figures/step2_stratified_slopes.png  (3.3 分层斜率)
  figures/step2_warmup_baseline.png    (3.4.1)
  figures/step2_rampup_slope.png       (3.4.2)
  figures/step2_recovery_rate.png      (3.4.3)
  figures/step2_regression_confidence.png (3.5 线性/二次/三次对比)
  figures/step2_quadratic_confidence.png  (3.5 二次拟合大图+CI标注)
  figures/step2_high_met_profile.png      (3.6 高 MET 人群画像)
  figures/step2_high_met_scatter_ci.png   (3.6 全量散点+分组OLS+CI)
  tables/step2_correlation.csv, step2_stratified_slopes.csv, step2_ancova.csv

参考（不参与 main）:
  figures/step2_time_lag.png  — 手动调用 analyze_time_lag(df_all)

用法: python step2_hr_met_analysis.py
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit

# ---- 路径与全局配置 ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "data_exploration"))
from data_loader import load_treadmill_dataset

PKL_PATH = os.path.join(BASE_DIR, "data_exploration", "clean_data", "treadmill_dataset.pkl")
FIG_DIR  = os.path.join(BASE_DIR, "data_exploration", "figures")
TBL_DIR  = os.path.join(BASE_DIR, "data_exploration", "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TBL_DIR, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 10,
                     "axes.titlesize": 12, "axes.labelsize": 10})

PHASE_COLORS = {"warm_up": "#2ca02c", "ramp_up": "#1f77b4", "drop_off": "#d62728"}
PHASE_ORDER  = ["warm_up", "ramp_up", "drop_off"]


# ============================================================
# 辅助：OLS 多变量回归 + t 检验
# ============================================================
def _ols_multi(X, y):
    """多变量 OLS: y ~ X[:,0] + X[:,1] + ... + intercept. 返回 beta, p 值, SE."""
    X = np.column_stack([X, np.ones(len(y))])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    k = X.shape[1]
    sigma2 = np.sum(resid**2) / max(1, len(y) - k)
    se = np.sqrt(sigma2 * np.diag(np.linalg.inv(X.T @ X)))
    t_vals = beta / (se + 1e-10)
    p_vals = 2 * (1 - stats.t.cdf(np.abs(t_vals), max(1, len(y) - k)))
    return beta, p_vals, se


def _ancova_f_test(df, grp_col):
    """F 检验: full(HR ~ MET + dummies + interactions) vs reduced(HR ~ MET)."""
    groups = sorted(df[grp_col].unique())
    if len(groups) < 2:
        return 1.0
    met, hr = df["MET"].values, df["HR"].values
    codes = pd.Categorical(df[grp_col], categories=groups).codes
    # Full: [1, MET, d2..dn, MET*d2..MET*dn]
    cols = [np.ones_like(met), met]
    for g in range(1, len(groups)):
        d = (codes == g).astype(float)
        cols += [d, met * d]
    Xf = np.column_stack(cols)
    Xr = np.column_stack([np.ones_like(met), met])
    try:
        bf, _, rf, _ = np.linalg.lstsq(Xf, hr, rcond=None)
        br, _, rr, _ = np.linalg.lstsq(Xr, hr, rcond=None)
        ssrf = np.sum((hr - Xf @ bf)**2)
        ssrr = np.sum((hr - Xr @ br)**2)
        df_diff = (len(hr) - rr) - (len(hr) - rf)
        df_full = max(1, len(hr) - rf)
        if df_diff > 0:
            f = ((ssrr - ssrf) / df_diff) / (ssrf / df_full)
            return 1.0 - stats.f.cdf(f, df_diff, df_full)
    except Exception:
        pass
    return 1.0


def _ols_confidence_band(x, y, x_grid=None, alpha=0.05):
    """
    OLS 回归的均值响应置信带 + 预测区间。
    
    返回:
      x_grid, y_hat, ci_lower, ci_upper, pi_lower, pi_upper
    
    公式:
      y_hat = β₀ + β₁·x
      SE_mean(x₀) = s · sqrt(1/n + (x₀-x̄)²/Σ(xᵢ-x̄)²)    ← 均值 CI
      SE_pred(x₀) = s · sqrt(1 + 1/n + (x₀-x̄)²/Σ(xᵢ-x̄)²) ← 个体预测 PI
      其中 s = sqrt(Σ(yᵢ-ŷᵢ)²/(n-2))
    """
    n = len(x)
    x_mean = np.mean(x)
    ssx = np.sum((x - x_mean) ** 2)
    lr = stats.linregress(x, y)
    # 残差标准误
    y_pred_all = lr.intercept + lr.slope * x
    s = np.sqrt(np.sum((y - y_pred_all) ** 2) / (n - 2))
    t_crit = stats.t.ppf(1 - alpha / 2, n - 2)

    if x_grid is None:
        x_grid = np.linspace(x.min(), x.max(), 200)
    y_hat = lr.intercept + lr.slope * x_grid

    se_mean = s * np.sqrt(1 / n + (x_grid - x_mean) ** 2 / ssx)
    se_pred = s * np.sqrt(1 + 1 / n + (x_grid - x_mean) ** 2 / ssx)

    return (x_grid, y_hat,
            y_hat - t_crit * se_mean, y_hat + t_crit * se_mean,
            y_hat - t_crit * se_pred, y_hat + t_crit * se_pred)


def _poly_confidence_band(x, y, degree=2, x_grid=None, alpha=0.05):
    """
    多项式回归的均值响应置信带。
    
    y = β₀ + β₁·x + β₂·x² + ... + β_d·x^d
    
    公式:
      X = [1, x, x², ..., x^d]  (n × p, p = d+1)
      β̂ = (XᵀX)⁻¹ Xᵀy
      ŷ₀ = x₀ᵀ β̂
      s² = Σ(yᵢ-ŷᵢ)²/(n-p)
      SE(ŷ₀) = s · sqrt(x₀ᵀ (XᵀX)⁻¹ x₀)
      95% CI: ŷ₀ ± t_{α/2, n-p} · SE(ŷ₀)
    
    返回: x_grid, y_hat, ci_lower, ci_upper, R², beta
    """
    n = len(x)
    # 构建设计矩阵
    X = np.column_stack([x ** d for d in range(degree + 1)])  # n × p
    p = degree + 1
    # 正规方程求解
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    y_pred = X @ beta
    resid = y - y_pred
    s2 = np.sum(resid ** 2) / (n - p)
    s = np.sqrt(s2)
    t_crit = stats.t.ppf(1 - alpha / 2, n - p)
    
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - np.sum(resid ** 2) / ss_tot
    
    if x_grid is None:
        x_grid = np.linspace(x.min(), x.max(), 200)
    
    # 对每个网格点计算
    y_hat = np.zeros_like(x_grid)
    se = np.zeros_like(x_grid)
    for i, x0 in enumerate(x_grid):
        x0_vec = np.array([x0 ** d for d in range(degree + 1)])
        y_hat[i] = x0_vec @ beta
        se[i] = s * np.sqrt(x0_vec @ XtX_inv @ x0_vec)
    
    ci_lo = y_hat - t_crit * se
    ci_hi = y_hat + t_crit * se
    
    return x_grid, y_hat, ci_lo, ci_hi, r2, beta


# ============================================================
# 0. 加载数据
# ============================================================
def load_data():
    print("=" * 60)
    print("  Step 2: HR ↔ MET 相关性 & 分层分析")
    print("=" * 60)
    print("\n加载数据集...")
    dataset = load_treadmill_dataset(PKL_PATH)
    records = []
    for rec in dataset:
        sid = rec["subject_info"]
        for ph in PHASE_ORDER:
            p = rec["measures"][ph]
            if len(p["timestamps"]) == 0:
                continue
            df_seg = pd.DataFrame({
                "ID": rec["id"], "ID_test": rec["id_test"],
                "Age": sid["Age"], "BMI": sid["BMI"], "Sex": sid["Sex"],
                "phase": ph, "time_sec": p["timestamps"],
                "HR": p["HR"], "MET": p["MET"],
            }).dropna(subset=["HR"])
            records.append(df_seg)
    df_all = pd.concat(records, ignore_index=True)
    print(f"  总有效数据点: {len(df_all):,}  |  受试者: {df_all['ID'].nunique()}")
    for ph in PHASE_ORDER:
        n = (df_all["phase"] == ph).sum()
        print(f"    {ph}: {n:,} 点 ({100*n/len(df_all):.1f}%)")
    # 分层标签
    df_all["BMI_grp"] = df_all["BMI"].apply(
        lambda b: "Low (<22)" if b < 22 else ("Mid (22-26)" if b <= 26 else "High (>26)"))
    df_all["Age_grp"] = df_all["Age"].apply(
        lambda a: "Young (<25)" if a < 25 else ("Mid (25-40)" if a <= 40 else "Senior (>40)"))
    df_all["Sex_grp"] = df_all["Sex"].apply(lambda s: "Female" if s == 0 else "Male")
    return df_all


# ============================================================
# 3.1 单测试段三阶段可视化
# ============================================================
def visualize_single_test(df_all, id_test):
    """
    绘制单个 ID_test 的三阶段 HR+MET 时间序列。
    每阶段保留相邻阶段 ~10s 数据作为上下文，边界用阴影标注。
    
    Parameters
    ----------
    df_all : pd.DataFrame
    id_test : str  要绘制的测试段 ID，如 '2_1'
    
    输出: figures/step2_single_{id_test}.png
    """
    df_t = df_all[df_all["ID_test"] == id_test]
    if len(df_t) == 0:
        print(f"  ⚠ ID_test '{id_test}' 不存在")
        return
    
    # 按时间排序
    df_t = df_t.sort_values("time_sec").reset_index(drop=True)
    
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)
    
    for pi, ph in enumerate(PHASE_ORDER):
        ax = axes[pi]
        color = PHASE_COLORS[ph]
        
        # 该阶段的主体数据
        mask_ph = df_t["phase"] == ph
        if not mask_ph.any():
            ax.text(0.5, 0.5, f"{ph}: no data", transform=ax.transAxes, ha="center")
            continue
        
        # 取该阶段 ±10s 的上下文
        t_ph = df_t.loc[mask_ph, "time_sec"]
        t_start, t_end = t_ph.min(), t_ph.max()
        ctx_mask = (df_t["time_sec"] >= t_start - 10) & (df_t["time_sec"] <= t_end + 10)
        df_ctx = df_t[ctx_mask]
        
        # 区分主体数据 vs 上下文
        in_phase = df_ctx["phase"] == ph
        
        # HR (左轴): 主体=实色, 上下文=淡色
        ax.plot(df_ctx["time_sec"], df_ctx["HR"], color="gray", alpha=0.3, linewidth=0.8)
        ax.plot(df_ctx.loc[in_phase, "time_sec"], df_ctx.loc[in_phase, "HR"],
                color="#d62728", linewidth=1.5, label="HR (bpm)")
        ax.set_ylabel("HR (bpm)", color="#d62728", fontsize=11)
        ax.tick_params(axis="y", labelcolor="#d62728")
        
        # MET (右轴): 主体=实色, 上下文=淡色
        ax2 = ax.twinx()
        ax2.plot(df_ctx["time_sec"], df_ctx["MET"], color="gray", alpha=0.2, linewidth=0.8)
        ax2.plot(df_ctx.loc[in_phase, "time_sec"], df_ctx.loc[in_phase, "MET"],
                 color="#1f77b4", linewidth=1.5, label="MET")
        ax2.set_ylabel("MET", color="#1f77b4", fontsize=11)
        ax2.tick_params(axis="y", labelcolor="#1f77b4")
        
        # 该阶段背景色 + 边界线
        ax.axvspan(t_start, t_end, alpha=0.12, color=color)
        ax.axvline(t_start, color=color, linestyle="--", linewidth=1.5, alpha=0.8)
        ax.axvline(t_end, color=color, linestyle="--", linewidth=1.5, alpha=0.8)
        
        # 阶段名标注
        ax.text(t_start + (t_end-t_start)/2, ax.get_ylim()[1]*0.95,
                ph, ha="center", va="top", fontsize=12, fontweight="bold",
                color=color, bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
        
        # 上下文区域淡色标注
        ctx_left = (df_ctx["time_sec"].min(), t_start)
        ctx_right = (t_end, df_ctx["time_sec"].max())
        if ctx_left[1] > ctx_left[0]:
            ax.axvspan(*ctx_left, alpha=0.04, color="gray")
        if ctx_right[1] > ctx_right[0]:
            ax.axvspan(*ctx_right, alpha=0.04, color="gray")
        
        ax.grid(True, alpha=0.2)
    
    axes[0].set_title(f"ID_test = {id_test}  |  ID = {df_t['ID'].iloc[0]}  "
                      f"(Age={df_t['Age'].iloc[0]:.0f}, BMI={df_t['BMI'].iloc[0]:.1f}, Sex={df_t['Sex'].iloc[0]})",
                      fontsize=13, fontweight="bold")
    axes[-1].set_xlabel("Time (seconds)", fontsize=11)
    plt.tight_layout()
    fname = f"step2_single_{id_test.replace('/', '_')}.png"
    fig.savefig(os.path.join(FIG_DIR, fname), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"    → figures/{fname}")

# ============================================================
# 3.2 分阶段全局相关性
# ============================================================
def analyze_phase_correlation(df_all):
    print("\n── 3.2 分阶段全局相关性 ──")
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    for pi, ph in enumerate(PHASE_ORDER):
        df_ph = df_all[df_all["phase"] == ph]
        hr, met = df_ph["HR"].values, df_ph["MET"].values
        r_p, p_p = stats.pearsonr(hr, met)
        rho_s, p_s = stats.spearmanr(hr, met)
        lr = stats.linregress(met, hr)
        print(f"  {ph:10s}  n={len(df_ph):>8,}  "
              f"r={r_p:.4f}  ρ={rho_s:.4f}  "
              f"HR={lr.intercept:.1f}+{lr.slope:.2f}·MET  R²={lr.rvalue**2:.3f}")
        rows.append({"阶段": ph, "样本量": len(df_ph),
            "Pearson r": f"{r_p:.4f}", "Pearson p": f"{p_p:.2e}",
            "Spearman ρ": f"{rho_s:.4f}", "Spearman p": f"{p_s:.2e}",
            "OLS β₀": f"{lr.intercept:.2f}", "OLS β₁": f"{lr.slope:.2f}",
            "R²": f"{lr.rvalue**2:.4f}"})

        # 图: 抽样 5K 散点
        df_s = df_ph.sample(min(5000, len(df_ph)), random_state=42)
        ax = axes[0, pi]; color = PHASE_COLORS[ph]
        ax.scatter(df_s["MET"], df_s["HR"], s=3, alpha=0.2, color=color, edgecolor="none")
        xl = np.linspace(met.min(), met.max(), 150)
        ax.plot(xl, lr.intercept + lr.slope * xl, "k-", lw=2,
                label=f"HR={lr.intercept:.0f}+{lr.slope:.1f}·MET\nr={r_p:.3f}, R²={lr.rvalue**2:.3f}")
        ax.set(xlabel="MET", ylabel="HR (bpm)", title=f"{ph} (n={len(df_ph):,})")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.2)

        res = df_s["HR"] - (lr.intercept + lr.slope * df_s["MET"])
        ax2 = axes[1, pi]
        ax2.hist(res, bins=50, color=color, edgecolor="white", alpha=0.7, density=True)
        xn = np.linspace(res.min(), res.max(), 100)
        ax2.plot(xn, stats.norm.pdf(xn, res.mean(), res.std()), "k--", lw=1.5)
        ax2.set(xlabel="Residual (bpm)", title=f"{ph} σ={res.std():.1f}")

    plt.suptitle("HR vs MET — Per-Phase Correlation", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "step2_hr_met_scatter.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(TBL_DIR, "step2_correlation.csv"), index=False)
    print(f"  → figures/step2_hr_met_scatter.png, tables/step2_correlation.csv")


# ============================================================
# 3.3 分层斜率分析
# ============================================================
def analyze_stratified_slopes(df_all):
    print("\n── 3.3 分层 HR-MET 斜率分析 (ramp_up 阶段) ──")
    strat_rows = []
    ancova_rows = []
    for grp_name, grp_col in [("BMI", "BMI_grp"), ("Age", "Age_grp"), ("Sex", "Sex_grp")]:
        for g in sorted(df_all[grp_col].unique()):
            sub = df_all[df_all[grp_col] == g]
            if len(sub) < 100: continue
            lr = stats.linregress(sub["MET"].values, sub["HR"].values)
            strat_rows.append({"分层变量": grp_name, "层": g, "样本量": len(sub),
                "OLS β₀": f"{lr.intercept:.2f}", "OLS β₁": f"{lr.slope:.2f}",
                "R²": f"{lr.rvalue**2:.4f}", "斜率 SE": f"{lr.stderr:.2f}"})
            print(f"  {grp_name} | {g:20s}  n={len(sub):>8,}  β₁={lr.slope:.2f}  R²={lr.rvalue**2:.3f}")
        p = _ancova_f_test(df_all[[grp_col, "HR", "MET"]].dropna(), grp_col)
        ancova_rows.append({"分层变量": grp_name, "交互项": f"MET × {grp_name}",
            "p 值": f"{p:.2e}", "是否显著 (p<0.01)": "✅ 必须入模型" if p < 0.01 else ("⚠ 可选" if p < 0.05 else "❌ 可舍弃")})
        print(f"  → {grp_name} ANCOVA p = {p:.2e}")

    pd.DataFrame(strat_rows).to_csv(os.path.join(TBL_DIR, "step2_stratified_slopes.csv"), index=False)
    pd.DataFrame(ancova_rows).to_csv(os.path.join(TBL_DIR, "step2_ancova.csv"), index=False)

    # 图
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    configs = [
        ("BMI", "BMI_grp", axes[0], ["Low (<22)", "Mid (22-26)", "High (>26)"]),
        ("Age", "Age_grp", axes[1], ["Young (<25)", "Mid (25-40)", "Senior (>40)"]),
        ("Sex", "Sex_grp", axes[2], ["Female", "Male"]),
    ]
    for grp_name, grp_col, ax, order in configs:
        for i, g in enumerate(order):
            sub = df_all[df_all[grp_col] == g]
            if len(sub) == 0: continue
            ss = sub.sample(min(3000, len(sub)), random_state=42)
            ax.scatter(ss["MET"], ss["HR"], s=2, alpha=0.2, c=["#d62728","#2ca02c","#1f77b4"][i], edgecolor="none", label=g)
            lr = stats.linregress(sub["MET"].values, sub["HR"].values)
            xl = np.linspace(sub["MET"].min(), sub["MET"].max(), 100)
            ax.plot(xl, lr.intercept + lr.slope * xl, c=["#d62728","#2ca02c","#1f77b4"][i], lw=2.5,
                    label=f"{g}\nβ₁={lr.slope:.1f}, R²={lr.rvalue**2:.2f}")
        ax.set(xlabel="MET", ylabel="HR (bpm)")
        p_str = next((f"\nANCOVA p={r['p 值']}" for r in ancova_rows if r["分层变量"]==grp_name), "")
        ax.set_title(f"{grp_name} Stratified Slopes{p_str}"); ax.legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "step2_stratified_slopes.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  → figures/step2_stratified_slopes.png")
    return ancova_rows


# ============================================================
# 时间滞后分析（参考用，不参与 main 主流程；手动调用 analyze_time_lag(df_all)）
# ============================================================
def analyze_time_lag(df_all, tau_max=60):
    print("\n── 3.3 HR-MET 时间滞后分析 ──")
    ccf_all = []
    for id_test, grp in df_all.groupby("ID_test"):
        hr, met = grp["HR"].values, grp["MET"].values
        if len(hr) < tau_max * 2 + 10: continue
        hr_z, met_z = (hr-np.mean(hr))/(np.std(hr)+1e-10), (met-np.mean(met))/(np.std(met)+1e-10)
        curve = [np.corrcoef(hr_z[t:], met_z[:-t])[0,1] if t>0 else np.corrcoef(hr_z, met_z)[0,1]
                 for t in range(tau_max+1)]
        if not np.all(np.isnan(curve)): ccf_all.append(curve)

    taus = np.arange(tau_max+1)
    ccf_m = np.nanmean(ccf_all, axis=0); ccf_s = np.nanstd(ccf_all, axis=0)
    tau_opt = taus[np.argmax(ccf_m)]
    print(f"  有效测试段: {len(ccf_all)}  |  τ* = {tau_opt}s (CCF={ccf_m[tau_opt]:.4f})")

    fig, ax = plt.subplots(figsize=(10,5))
    ax.plot(taus, ccf_m, "b-", lw=2, label="Mean CCF")
    ax.fill_between(taus, ccf_m-ccf_s, ccf_m+ccf_s, alpha=0.2, color="blue")
    ax.axvline(tau_opt, color="red", ls="--", label=f"τ*={tau_opt}s")
    ax.axhline(0, color="gray", ls=":", alpha=0.5)
    ax.set(xlabel="Lag τ (s)", ylabel="Pearson r",
           title=f"Cross-Correlation HR(t) vs MET(t-τ)  (n={len(ccf_all)} tests)")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "step2_time_lag.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  → figures/step2_time_lag.png")
    return tau_opt


# ============================================================
# 3.4.1 warm_up 基线 HR
# 心率的中位数 和 男女性别 / 年龄 / BMI 的关系
# ============================================================
def analyze_warmup_baseline(df_all):
    print("\n  ◆ 3.4.1 warm_up 基线 HR 水平")
    wb = df_all[df_all["phase"]=="warm_up"].groupby("ID_test").agg(
        HR_baseline=("HR","median"), Sex=("Sex","first"),
        Age=("Age","first"), BMI=("BMI","first")).reset_index()

    hr_f = wb[wb["Sex"]==0]["HR_baseline"]; hr_m = wb[wb["Sex"]==1]["HR_baseline"]
    t_s, p_s = stats.ttest_ind(hr_f, hr_m)
    r_bmi, p_bmi = stats.pearsonr(wb["BMI"], wb["HR_baseline"])
    r_age, p_age = stats.pearsonr(wb["Age"], wb["HR_baseline"])
    beta, pvals, _ = _ols_multi(wb[["Age","BMI","Sex"]].values, wb["HR_baseline"].values)
    print(f"    Sex: F={hr_f.mean():.1f}±{hr_f.std():.1f} vs M={hr_m.mean():.1f}±{hr_m.std():.1f}, t={t_s:.2f}, p={p_s:.2e}")
    print(f"    BMI: r={r_bmi:.4f}, p={p_bmi:.2e}  |  Age: r={r_age:.4f}, p={p_age:.2e}")
    print(f"    多变量: Age·{beta[0]:.1f}(p={pvals[0]:.2e}) + BMI·{beta[1]:.1f}(p={pvals[1]:.2e}) + Sex·{beta[2]:.1f}(p={pvals[2]:.2e})")

    fig, axes = plt.subplots(1,3,figsize=(15,4))
    for ax, (col, label, rv, pv) in zip(axes, [
        ("Sex","Sex",None,None), ("BMI","BMI",r_bmi,p_bmi), ("Age","Age",r_age,p_age)]):
        if col=="Sex":
            bp = ax.boxplot([hr_f.values, hr_m.values], tick_labels=["Female","Male"], patch_artist=True)
            for patch, c in zip(bp["boxes"], ["#ff9999","#9999ff"]): patch.set_facecolor(c); patch.set_alpha(0.6)
            ax.set(ylabel="HR_baseline (bpm)", title=f"Sex: t={t_s:.2f}, p={p_s:.2e}")
        else:
            ax.scatter(wb[col], wb["HR_baseline"], s=8, alpha=0.4, color="steelblue")
            lr = stats.linregress(wb[col], wb["HR_baseline"])
            xl = np.linspace(wb[col].min(), wb[col].max(), 100)
            ax.plot(xl, lr.intercept+lr.slope*xl, "r-", lw=2)
            ax.set(xlabel=label, ylabel="HR_baseline (bpm)", title=f"{label}: r={rv:.3f}, p={pv:.2e}")
    plt.suptitle("Warm-up Baseline HR vs Individual Traits", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "step2_warmup_baseline.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"    → figures/step2_warmup_baseline.png")


# ============================================================
# 3.4.2 ramp_up 个人斜率
# ============================================================
def analyze_rampup_slope(df_all):
    print("\n  ◆ 3.4.2 ramp_up 个人 HR-MET 斜率")
    rows = []
    for id_test, grp in df_all[df_all["phase"]=="ramp_up"].groupby("ID_test"):
        met, hr = grp["MET"].values, grp["HR"].values
        if len(hr) < 10 or np.std(met) < 0.1: continue
        lr = stats.linregress(met, hr)
        rows.append({"ID_test":id_test, "slope":lr.slope, "r2":lr.rvalue**2,
            "Sex":grp["Sex"].iloc[0], "Age":grp["Age"].iloc[0], "BMI":grp["BMI"].iloc[0]})
    ds = pd.DataFrame(rows)
    sf = ds[ds["Sex"]==0]["slope"]; sm = ds[ds["Sex"]==1]["slope"]
    ts, ps = stats.ttest_ind(sf, sm)
    rb, pb = stats.pearsonr(ds["BMI"], ds["slope"])
    ra, pa = stats.pearsonr(ds["Age"], ds["slope"])
    beta, pvals, _ = _ols_multi(ds[["Age","BMI","Sex"]].values, ds["slope"].values)
    print(f"    n={len(ds)} | Sex: F={sf.mean():.2f} vs M={sm.mean():.2f}, t={ts:.2f}, p={ps:.2e}")
    print(f"    BMI: r={rb:.4f}, p={pb:.2e}  |  Age: r={ra:.4f}, p={pa:.2e}")
    print(f"    多变量: Age·{beta[0]:.3f}(p={pvals[0]:.2e}) + BMI·{beta[1]:.3f}(p={pvals[1]:.2e}) + Sex·{beta[2]:.3f}(p={pvals[2]:.2e})")

    fig, axes = plt.subplots(1,3,figsize=(15,4))
    for ax, (col, label, rv, pv) in zip(axes, [
        ("Sex","Sex",None,None), ("BMI","BMI",rb,pb), ("Age","Age",ra,pa)]):
        if col=="Sex":
            bp = ax.boxplot([sf.values, sm.values], tick_labels=["Female","Male"], patch_artist=True)
            for patch, c in zip(bp["boxes"], ["#ff9999","#9999ff"]): patch.set_facecolor(c); patch.set_alpha(0.6)
            ax.set(ylabel="HR-MET slope β_i", title=f"Sex: t={ts:.2f}, p={ps:.2e}")
        else:
            ax.scatter(ds[col], ds["slope"], s=8, alpha=0.4, color="coral")
            lr = stats.linregress(ds[col], ds["slope"])
            xl = np.linspace(ds[col].min(), ds[col].max(), 100)
            ax.plot(xl, lr.intercept+lr.slope*xl, "r-", lw=2)
            ax.set(xlabel=label, ylabel="slope β_i", title=f"{label}: r={rv:.3f}, p={pv:.2e}")
    plt.suptitle("Ramp-up HR-MET Slope vs Individual Traits", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "step2_rampup_slope.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"    → figures/step2_rampup_slope.png")


# ============================================================
# 3.4.3 drop_off HR 恢复速度
# ============================================================
def analyze_recovery_rate(df_all):
    print("\n  ◆ 3.4.3 drop_off HR 恢复速度")
    def exp_decay(t, A, B, k): return A + B * np.exp(-k * t)

    rows = []
    for id_test, grp in df_all[df_all["phase"]=="drop_off"].groupby("ID_test"):
        t, hr = grp["time_sec"].values, grp["HR"].values
        if len(hr) < 15: continue
        tn = t - t[0]
        try:
            popt, _ = curve_fit(exp_decay, tn, hr, p0=[np.min(hr), np.max(hr)-np.min(hr), 0.02],
                                maxfev=2000, bounds=([0,0,0],[300,300,0.5]))
            k = popt[2]
            if 0 < k < 0.3:
                rows.append({"ID_test":id_test, "k":k, "Sex":grp["Sex"].iloc[0],
                    "Age":grp["Age"].iloc[0], "BMI":grp["BMI"].iloc[0]})
        except Exception: pass

    dk = pd.DataFrame(rows)
    kf = dk[dk["Sex"]==0]["k"]; km = dk[dk["Sex"]==1]["k"]
    tk, pk = stats.ttest_ind(kf, km)
    rkb, pkb = stats.pearsonr(dk["BMI"], dk["k"])
    rka, pka = stats.pearsonr(dk["Age"], dk["k"])
    beta, pvals, _ = _ols_multi(dk[["Age","BMI","Sex"]].values, dk["k"].values)
    print(f"    n={len(dk)} (指数拟合成功) | k 范围: [{dk['k'].min():.4f}, {dk['k'].max():.4f}]")
    print(f"    Sex: F k={kf.mean():.4f} vs M k={km.mean():.4f}, t={tk:.2f}, p={pk:.4f}")
    print(f"    BMI: r={rkb:.4f}, p={pkb:.2e}  |  Age: r={rka:.4f}, p={pka:.2e}")
    print(f"    多变量: Age·{beta[0]:.4f}(p={pvals[0]:.2e}) + BMI·{beta[1]:.4f}(p={pvals[1]:.2e}) + Sex·{beta[2]:.4f}(p={pvals[2]:.2e})")

    fig, axes = plt.subplots(1,3,figsize=(15,4))
    for ax, (col, label, rv, pv) in zip(axes, [
        ("Sex","Sex",None,None), ("BMI","BMI",rkb,pkb), ("Age","Age",rka,pka)]):
        if col=="Sex":
            bp = ax.boxplot([kf.values, km.values], tick_labels=["Female","Male"], patch_artist=True)
            for patch, c in zip(bp["boxes"], ["#ff9999","#9999ff"]): patch.set_facecolor(c); patch.set_alpha(0.6)
            ax.set(ylabel="Recovery rate k (1/s)", title=f"Sex: t={tk:.2f}, p={pk:.3f}")
        else:
            ax.scatter(dk[col], dk["k"], s=8, alpha=0.4, color="mediumseagreen")
            lr = stats.linregress(dk[col], dk["k"])
            xl = np.linspace(dk[col].min(), dk[col].max(), 100)
            ax.plot(xl, lr.intercept+lr.slope*xl, "r-", lw=2)
            ax.set(xlabel=label, ylabel="k (1/s)", title=f"{label}: r={rv:.3f}, p={pv:.2e}")
    plt.suptitle("Drop-off HR Recovery Rate vs Individual Traits", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "step2_recovery_rate.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"    → figures/step2_recovery_rate.png")


# ============================================================
# 3.5 ramp_up 回归 + 置信带：线性 vs 多项式对比
# ============================================================
def analyze_regression_confidence(df_all):
    """
    对 ramp_up 阶段做 HR ~ MET 回归，对比：
      - 线性:    HR = β₀ + β₁·MET
      - 二次:    HR = β₀ + β₁·MET + β₂·MET²
      - 三次:    HR = β₀ + β₁·MET + β₂·MET² + β₃·MET³
    每种都带 95% 均值响应置信带（Confidence Band）。
    
    多项式 CI 公式: SE(ŷ₀) = s · sqrt(x₀ᵀ (XᵀX)⁻¹ x₀)
    其中 X 是 Vandermonde 设计矩阵, s = sqrt(Σ(y-ŷ)²/(n-p))
    """
    print("\n── 3.5 ramp_up 线性 vs 多项式回归 + 95% 置信带 ──")
    df_ru = df_all[df_all["phase"] == "ramp_up"]
    met, hr = df_ru["MET"].values, df_ru["HR"].values
    n = len(met)
    
    # 抽样绘图点
    idx = np.random.default_rng(42).choice(n, min(5000, n), replace=False)
    met_s, hr_s = met[idx], hr[idx]
    
    # ----- 线性 OLS -----
    xg, yh1, ci1l, ci1h, pi_l, pi_h = _ols_confidence_band(met, hr)
    lr = stats.linregress(met, hr)
    s1 = np.sqrt(np.sum((hr - (lr.intercept + lr.slope * met)) ** 2) / (n - 2))
    r2_1 = lr.rvalue ** 2
    
    # ----- 二次多项式 -----
    xg2, yh2, ci2l, ci2h, r2_2, beta2 = _poly_confidence_band(met, hr, degree=2)
    
    # ----- 三次多项式 -----
    xg3, yh3, ci3l, ci3h, r2_3, beta3 = _poly_confidence_band(met, hr, degree=3)
    
    # 打印
    print(f"  n={n:,}")
    print(f"  线性   R²={r2_1:.4f}  |  HR = {lr.intercept:.1f} + {lr.slope:.2f}·MET  "
          f"|  残差 SE = {s1:.1f} bpm")
    print(f"  二次   R²={r2_2:.4f}  |  HR = {beta2[0]:.1f} + {beta2[1]:.1f}·MET "
          f"+ {beta2[2]:.3f}·MET²")
    print(f"  三次   R²={r2_3:.4f}  |  HR = {beta3[0]:.1f} + {beta3[1]:.1f}·MET "
          f"+ {beta3[2]:.3f}·MET² + {beta3[3]:.4f}·MET³")
    
    # ----- 图 -----
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    titles = [
        f"Linear  (R²={r2_1:.3f})",
        f"Quadratic  (R²={r2_2:.3f})",
        f"Cubic  (R²={r2_3:.3f})",
    ]
    colors = ["#d62728", "#2ca02c", "#9467bd"]
    all_data = [
        (xg, yh1, ci1l, ci1h, colors[0]),
        (xg2, yh2, ci2l, ci2h, colors[1]),
        (xg3, yh3, ci3l, ci3h, colors[2]),
    ]
    
    for ax, (xg_i, yh_i, ci_l, ci_h, c), title in zip(axes, all_data, titles):
        # 预测区间（仅线性图展示，避免拥挤）
        if c == colors[0]:
            ax.fill_between(xg_i, pi_l, pi_h, alpha=0.06, color="gray",
                            label="95% PI")
        # 置信带
        ax.fill_between(xg_i, ci_l, ci_h, alpha=0.30, color=c,
                        label="95% CI")
        # 拟合曲线
        ax.plot(xg_i, yh_i, color=c, lw=2.5)
        # 散点
        ax.scatter(met_s, hr_s, s=1.5, alpha=0.12, color="gray", edgecolor="none")
        
        ax.set(xlabel="MET", ylabel="HR (bpm)", title=title)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, alpha=0.2)
    
    plt.suptitle("ramp_up HR vs MET — Linear vs Polynomial Fits with 95% CI",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "step2_regression_confidence.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  → figures/step2_regression_confidence.png")
    
    # ----- 单独一张 Quadratic 大图（全量数据 + CI + PI，无标注）-----
    fig2, ax2 = plt.subplots(figsize=(14, 8))
    # 散点（全量，不透明，放在最底层）
    ax2.scatter(met, hr, s=0.3, color="gray", edgecolor="none", rasterized=True)
    # 预测区间
    ax2.fill_between(xg2, yh2 - 1.96 * np.std(hr - np.polyval(beta2[::-1], met)),
                     yh2 + 1.96 * np.std(hr - np.polyval(beta2[::-1], met)),
                     alpha=0.08, color="gray", label="95% Prediction Interval")
    # 均值置信带
    ax2.fill_between(xg2, ci2l, ci2h, alpha=0.35, color="#2ca02c",
                     label="95% Confidence Band")
    # 拟合曲线
    ax2.plot(xg2, yh2, "#2ca02c", lw=3,
             label=f"HR = {beta2[0]:.1f} + {beta2[1]:.1f}·MET + ({beta2[2]:.3f})·MET²")
    
    ax2.set(xlabel="MET", ylabel="HR (bpm)",
            title=f"ramp_up Quadratic Fit: HR ~ MET + MET²  (n={n:,}, R²={r2_2:.3f}, ΔR²=+{r2_2-r2_1:.3f})")
    ax2.legend(fontsize=10, loc="upper left")
    ax2.grid(True, alpha=0.2)
    plt.tight_layout()
    fig2.savefig(os.path.join(FIG_DIR, "step2_quadratic_confidence.png"),
                 bbox_inches="tight", dpi=150)
    plt.close(fig2)
    print(f"  → figures/step2_quadratic_confidence.png")
    
    # ----- 对比总结 -----
    delta_r2_linear_to_quad = r2_2 - r2_1
    delta_r2_quad_to_cubic = r2_3 - r2_2
    print(f"  ΔR²(二次-线性) = {delta_r2_linear_to_quad:.4f}  |  "
          f"ΔR²(三次-二次) = {delta_r2_quad_to_cubic:.4f}")
    if delta_r2_linear_to_quad < 0.01:
        print(f"  → 二次项提升极小，HR-MET 关系在 ramp_up 阶段高度近似线性")
    else:
        print(f"  → 二次项有实质提升，HR-MET 存在可检测的非线性成分")


# ============================================================
# 3.6 高 MET 人群画像：谁达到了高运动强度？
# ============================================================
def analyze_high_met_profile(df_all):
    """
    研究达到高 MET 值的个体在 Age/BMI/Sex 上有何特点。
    
    方法:
      1. 对每人取 ramp_up 阶段的 95% 分位 MET 作为"个人峰值 MET"（P95_MET）
      2. 分析 P95_MET 与 Sex/BMI/Age 的关系（t-test + Pearson r + OLS）
      3. 将人群按 P95_MET 分高/低两组（top 25% vs bottom 25%），对比画像
    """
    print("\n── 3.6 高 MET 人群画像 ──")
    df_ru = df_all[df_all["phase"] == "ramp_up"]
    
    # 每人峰值 MET (P95)
    p95 = df_ru.groupby("ID_test").agg(
        P95_MET=("MET", lambda x: np.percentile(x, 95)),
        Sex=("Sex", "first"), Age=("Age", "first"), BMI=("BMI", "first"),
        ID=("ID", "first")
    ).reset_index()
    n_person = len(p95)
    
    # ----- 单变量 -----
    # Sex
    met_f = p95[p95["Sex"] == 0]["P95_MET"]; met_m = p95[p95["Sex"] == 1]["P95_MET"]
    t_s, p_s = stats.ttest_ind(met_f, met_m)
    # BMI
    r_bmi, p_bmi = stats.pearsonr(p95["BMI"], p95["P95_MET"])
    # Age
    r_age, p_age = stats.pearsonr(p95["Age"], p95["P95_MET"])
    # 多变量 OLS
    beta, pvals, _ = _ols_multi(p95[["Age", "BMI", "Sex"]].values, p95["P95_MET"].values)
    
    print(f"  n={n_person} 人  |  P95_MET 范围: [{p95['P95_MET'].min():.1f}, {p95['P95_MET'].max():.1f}]")
    print(f"  Sex: F={met_f.mean():.1f}±{met_f.std():.1f} vs M={met_m.mean():.1f}±{met_m.std():.1f}, "
          f"t={t_s:.2f}, p={p_s:.2e}")
    print(f"  BMI: r={r_bmi:.4f}, p={p_bmi:.2e}  |  Age: r={r_age:.4f}, p={p_age:.2e}")
    print(f"  多变量: Age·{beta[0]:.3f}(p={pvals[0]:.2e}) + BMI·{beta[1]:.3f}(p={pvals[1]:.2e}) "
          f"+ Sex·{beta[2]:.3f}(p={pvals[2]:.2e})")
    
    # ----- 高 vs 低 MET 组对比 -----
    cutoff_high = np.percentile(p95["P95_MET"], 75)
    cutoff_low  = np.percentile(p95["P95_MET"], 25)
    high_g = p95[p95["P95_MET"] >= cutoff_high]
    low_g  = p95[p95["P95_MET"] <= cutoff_low]
    print(f"\n  高 MET 组 (P95_MET ≥ {cutoff_high:.1f}, n={len(high_g)}) vs "
          f"低 MET 组 (P95_MET ≤ {cutoff_low:.1f}, n={len(low_g)})")
    
    for label, grp in [("高 MET (>Q3)", high_g), ("低 MET (<Q1)", low_g)]:
        f_pct = 100 * (grp["Sex"] == 0).sum() / len(grp)
        print(f"    {label}:  Age={grp['Age'].mean():.1f}±{grp['Age'].std():.1f}  |  "
              f"BMI={grp['BMI'].mean():.1f}±{grp['BMI'].std():.1f}  |  "
              f"Female={f_pct:.0f}%")
    # 对比显著性
    t_age, p_age2 = stats.ttest_ind(high_g["Age"], low_g["Age"])
    t_bmi, p_bmi2 = stats.ttest_ind(high_g["BMI"], low_g["BMI"])
    # Sex 用卡方
    from scipy.stats import chi2_contingency
    ct = pd.crosstab(
        pd.cut(p95["P95_MET"], bins=[-np.inf, cutoff_low, cutoff_high, np.inf],
               labels=["低 MET", "中 MET", "高 MET"]),
        p95["Sex"].map({0: "F", 1: "M"}))
    chi2, p_sex2, _, _ = chi2_contingency(ct.values)
    print(f"    高 vs 低: Age t={t_age:.2f}, p={p_age2:.2e}  |  "
          f"BMI t={t_bmi:.2f}, p={p_bmi2:.2e}  |  Sex χ²={chi2:.1f}, p={p_sex2:.2e}")
    
    # ----- 图 -----
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # 上排: P95_MET vs 三个特征
    for ax, (col, label, rv, pv) in zip(axes[0], [
        ("Sex", "Sex", None, None),
        ("BMI", "BMI", r_bmi, p_bmi),
        ("Age", "Age", r_age, p_age)]):
        if col == "Sex":
            bp = ax.boxplot([met_f.values, met_m.values], tick_labels=["Female", "Male"],
                            patch_artist=True)
            for patch, c in zip(bp["boxes"], ["#ff9999", "#9999ff"]):
                patch.set_facecolor(c); patch.set_alpha(0.6)
            ax.set(ylabel="P95 MET", title=f"Sex: t={t_s:.2f}, p={p_s:.2e}")
        else:
            ax.scatter(p95[col], p95["P95_MET"], s=6, alpha=0.5, color="steelblue")
            lr = stats.linregress(p95[col], p95["P95_MET"])
            xl = np.linspace(p95[col].min(), p95[col].max(), 100)
            ax.plot(xl, lr.intercept + lr.slope * xl, "r-", lw=2)
            ax.set(xlabel=label, ylabel="P95 MET",
                   title=f"{label}: r={rv:.3f}, p={pv:.2e}")
    
    # 下排左: 高/低 MET 组的 Age 分布对比
    ax = axes[1, 0]
    ax.hist(high_g["Age"], bins=20, alpha=0.6, color="#d62728", label=f"High MET (n={len(high_g)})")
    ax.hist(low_g["Age"], bins=20, alpha=0.6, color="#1f77b4", label=f"Low MET (n={len(low_g)})")
    ax.set(xlabel="Age", ylabel="Count", title=f"Age: High vs Low MET  (t={t_age:.2f}, p={p_age2:.2e})")
    ax.legend(fontsize=7)
    
    # 下排中: 高/低 MET 组的 BMI 分布对比
    ax = axes[1, 1]
    ax.hist(high_g["BMI"], bins=20, alpha=0.6, color="#d62728", label=f"High MET (n={len(high_g)})")
    ax.hist(low_g["BMI"], bins=20, alpha=0.6, color="#1f77b4", label=f"Low MET (n={len(low_g)})")
    ax.set(xlabel="BMI", ylabel="Count", title=f"BMI: High vs Low MET  (t={t_bmi:.2f}, p={p_bmi2:.2e})")
    ax.legend(fontsize=7)
    
    # 下排右: 高/低 MET 组的 Sex 比例
    ax = axes[1, 2]
    cat_data = {"High MET": [100*(high_g["Sex"]==0).mean(), 100*(high_g["Sex"]==1).mean()],
                "Low MET": [100*(low_g["Sex"]==0).mean(), 100*(low_g["Sex"]==1).mean()]}
    x_pos = np.arange(2)
    w = 0.35
    ax.bar(x_pos - w/2, cat_data["High MET"], w, color="#d62728", alpha=0.7, label="High MET")
    ax.bar(x_pos + w/2, cat_data["Low MET"], w, color="#1f77b4", alpha=0.7, label="Low MET")
    ax.set_xticks(x_pos); ax.set_xticklabels(["Female", "Male"])
    ax.set(ylabel="%", title=f"Sex ratio: $\\chi^2$={chi2:.1f}, p={p_sex2:.2e}")
    ax.legend(fontsize=7)
    
    plt.suptitle("High-MET Achiever Profile: Who Reaches High Exercise Intensity?",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "step2_high_met_profile.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  → figures/step2_high_met_profile.png")
    
    # ----- 附加大图：全量二次回归 + BMI×Age 三组交叉着色 -----
    met_all = df_ru["MET"].values
    hr_all  = df_ru["HR"].values
    person_info = df_ru.groupby("ID_test")[["BMI", "Age"]].first()
    
    # 三个交叉子群体
    id_ly = person_info[(person_info["BMI"] < 22) & (person_info["Age"] < 25)].index
    id_lo = person_info[(person_info["BMI"] < 22) & (person_info["Age"] >= 25)].index
    id_yh = person_info[(person_info["BMI"] >= 22) & (person_info["Age"] < 25)].index
    
    def get_sub(df, ids):
        m = df["ID_test"].isin(ids)
        return df.loc[m, "MET"].values, df.loc[m, "HR"].values
    
    met_ly, hr_ly = get_sub(df_ru, id_ly); n_ly = len(id_ly)
    met_lo, hr_lo = get_sub(df_ru, id_lo); n_lo = len(id_lo)
    met_yh, hr_yh = get_sub(df_ru, id_yh); n_yh = len(id_yh)
    
    # 所有子群体的 ID 并集
    id_all_sub = id_ly.union(id_lo).union(id_yh)
    
    fig3, ax = plt.subplots(figsize=(16, 9))
    
    # 全量二次 OLS + CI
    xg, yh, ci_l, ci_h, r2_all_q, beta_all_q = _poly_confidence_band(met_all, hr_all, degree=2)
    ax.fill_between(xg, ci_l, ci_h, alpha=0.25, color="gray", label="95% CI")
    ax.plot(xg, yh, "black", lw=3, label=f"All: HR={beta_all_q[0]:.0f}+{beta_all_q[1]:.1f}MET+({beta_all_q[2]:.3f})MET² (R²={r2_all_q:.3f})")
    
    # 非子群体：黑点（大小与人数成反比: s = 50/n）
    n_black = len(person_info) - n_ly - n_lo - n_yh
    mask_black = ~df_ru["ID_test"].isin(id_all_sub)
    ax.scatter(df_ru.loc[mask_black, "MET"], df_ru.loc[mask_black, "HR"],
               s=50 / n_black, color="black", edgecolor="none", rasterized=True)
    
    # 三个子群体（人数越少点越大: s = 50/n）
    subgroups = [
        (met_ly, hr_ly, n_ly, "#d62728", "BMI<22 & Age<25"),
        (met_lo, hr_lo, n_lo, "#1f77b4", "BMI<22 & Age>=25"),
        (met_yh, hr_yh, n_yh, "#2ca02c", "BMI>=22 & Age<25"),
    ]
    for met_g, hr_g, n_g, c, label in subgroups:
        if n_g == 0:
            continue
        ax.scatter(met_g, hr_g, s=50 / n_g, color=c, edgecolor="none",
                   rasterized=True, label=f"{label} (n={n_g})")
    
    ax.set(xlabel="MET", ylabel="HR (bpm)",
           title=f"HR-MET Quadratic Fit + BMI x Age Subgroups  (n={len(met_all):,} ramp_up points)")
    ax.legend(fontsize=9, loc="upper left", ncol=2)
    ax.grid(True, alpha=0.2)
    
    print(f"\n  Quadratic (All): HR = {beta_all_q[0]:.1f} + {beta_all_q[1]:.2f}·MET + ({beta_all_q[2]:.3f})·MET²  "
          f"R²={r2_all_q:.4f}")
    print(f"  BMI<22 & Age<25 :  {n_ly} persons  ({len(met_ly):,} points)  — red")
    print(f"  BMI<22 & Age>=25:  {n_lo} persons  ({len(met_lo):,} points)  — blue")
    print(f"  BMI>=22 & Age<25:  {n_yh} persons  ({len(met_yh):,} points)  — green")
    
    plt.tight_layout()
    fig3.savefig(os.path.join(FIG_DIR, "step2_high_met_scatter_ci.png"),
                 bbox_inches="tight", dpi=150)
    plt.close(fig3)
    print(f"  → figures/step2_high_met_scatter_ci.png")


# ============================================================
# main
# ============================================================
def main():
    df_all = load_data()
    # 3.1 单测试段可视化（修改这里切换 ID_test）
    visualize_single_test(df_all, "2_1")
    # 3.2 分阶段全局相关性
    analyze_phase_correlation(df_all)
    # 3.3 分层斜率分析（仅 ramp_up）
    ancova_rows = analyze_stratified_slopes(df_all[df_all["phase"] == "ramp_up"])
    # 3.4 阶段特异性个体差异
    analyze_warmup_baseline(df_all)
    analyze_rampup_slope(df_all)
    analyze_recovery_rate(df_all)
    # 3.5 ramp_up OLS 回归 + 置信带 / 预测区间
    analyze_regression_confidence(df_all)
    # 3.6 高 MET 人群画像
    analyze_high_met_profile(df_all)

    # 全局汇总
    lr = stats.linregress(df_all["MET"].values, df_all["HR"].values)
    print("\n" + "=" * 60)
    print("  Step 2 完成 — 决策建议")
    print("=" * 60)
    print(f"  全局: r={lr.rvalue:.3f}, R²={lr.rvalue**2:.3f}, HR={lr.intercept:.0f}+{lr.slope:.1f}·MET")
    print(f"  时间滞后 τ*=32s（参考 analyze_time_lag()）→ 窗口 w≥32s")
    for ar in ancova_rows:
        print(f"  {ar['分层变量']}: p={ar['p 值']} → {ar['是否显著 (p<0.01)']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
