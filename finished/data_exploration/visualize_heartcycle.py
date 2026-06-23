"""
HeartCycle 可视化：HR + CO + SV 逐拍趋势 + ECG 波形
=====================================================
静息态 ICG 数据，Load=0，MET≈1.0。展示逐拍 HR/CO/SV 三项关键指标。

用法:
  python visualize_heartcycle.py                      # 默认 CHC07，全部文件拼接
  python visualize_heartcycle.py CHC12                # 指定受试者，全部文件拼接
  python visualize_heartcycle.py --stats              # 全局统计报告
  python visualize_heartcycle.py CHC07 --list         # 列出 CHC07 的所有文件
  python visualize_heartcycle.py CHC07 --file CH07_59146237_s0000029.h5  # 查看单条文件

HeartCycle 数据结构:
  CHCXX  = subject_id (17 人)
  CHXX_<session>_s<NNNNNNN>.h5 = 单次短记录 (≈9 心拍, ≈8s ECG, 212 条)
  可用信号: HR, CO, SV, ECG raw (BP/SVR 全部 = -1 不可用)
"""

import os, sys
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finished.data_exploration.data_loader import (
    load_heartcycle_subject, load_heartcycle_file,
    list_heartcycle_subjects, list_heartcycle_files,
    summarize_heartcycle,
)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def plot_hr_co_sv(data, save_path=None, title_extra=""):
    """三面板：HR, CO, SV 逐拍趋势（适合拼接后的多文件数据）。"""
    hr = data["hr"]
    co = data.get("co", np.array([]))
    sv = data.get("sv", np.array([]))
    # HR 有 N-1 个值（RR间隔），CO/SV 有 N 个值（逐拍测量）
    # 对齐：取较短长度
    n = min(len(hr), len(co), len(sv))
    if n == 0:
        print("  ⚠️ 无有效数据可绘图")
        return
    hr, co, sv = hr[:n], co[:n], sv[:n]
    beats = np.arange(n)
    d = data.get("demographics", {})

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)

    axes[0].plot(beats, hr, "r-", linewidth=0.8, alpha=0.9)
    axes[0].axhline(np.median(hr), color="gray", linestyle=":", alpha=0.5,
                    label=f"median={np.median(hr):.0f}")
    axes[0].set_ylabel("HR (bpm)", fontsize=11, color="#d62728")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.2)

    axes[1].plot(beats, co, "b-", linewidth=0.8, alpha=0.9)
    axes[1].axhline(np.median(co), color="gray", linestyle=":", alpha=0.5,
                    label=f"median={np.median(co):.1f}")
    axes[1].set_ylabel("CO (L/min)", fontsize=11, color="#1f77b4")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.2)

    axes[2].plot(beats, sv, "g-", linewidth=0.8, alpha=0.9)
    axes[2].axhline(np.median(sv), color="gray", linestyle=":", alpha=0.5,
                    label=f"median={np.median(sv):.0f}")
    axes[2].set_ylabel("SV (mL)", fontsize=11, color="#2ca02c")
    axes[2].set_xlabel("Beat index", fontsize=11)
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.2)

    age_str = f"Age={d['Age']:.0f}, " if d else ""
    bmi_str = f"BMI={d['BMI']:.1f}, " if d else ""
    sex_str = f"Sex={'F' if d.get('Sex')==0 else 'M'}, " if d else ""
    n_beats_val = data.get("n_beats", n)
    axes[0].set_title(
        f"HeartCycle {data.get('subject_id', '')} — Resting Hemodynamics  "
        f"({age_str}{bmi_str}{sex_str}"
        f"{n_beats_val} beats){title_extra}",
        fontsize=13, fontweight="bold")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  → {save_path}")


def plot_ecg_snippet(ecg, label, save_path=None, fs=200.0):
    """ECG 波形片段。"""
    if ecg is None or len(ecg) == 0:
        return
    t = np.arange(len(ecg)) / fs
    dur = len(ecg) / fs
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.plot(t, ecg, "k-", linewidth=0.6)
    ax.set_xlabel("Time (s)", fontsize=11)
    ax.set_ylabel("ECG (mV)", fontsize=11)
    ax.set_title(f"HeartCycle {label} — ECG Waveform ({dur:.1f}s @ {fs:.0f}Hz)",
                 fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  → {save_path}")


def plot_single_file(filepath, save_dir=OUT_DIR):
    """展示单条 .h5 文件的完整信息。"""
    r = load_heartcycle_file(filepath)
    fn = r.get("filename", os.path.basename(filepath))
    base = fn.replace(".h5", "")
    
    print(f"\n{'='*60}")
    print(f"  文件: {fn}")
    print(f"{'='*60}")
    
    dur = r.get("duration_s", 0)
    n_beats = r.get("n_beats", 0)
    print(f"  ECG 时长: {dur:.1f} s (@ {r.get('ecg_fs', 200):.0f} Hz)")
    print(f"  HR 采样: {n_beats} 拍")
    if n_beats > 0:
        hr = r["hr"]
        print(f"  HR:  [{hr.min():.0f}, {hr.max():.0f}] bpm, median={np.median(hr):.0f}")
    if "co" in r:
        print(f"  CO:  [{r['co'].min():.1f}, {r['co'].max():.1f}] L/min, "
              f"median={np.median(r['co']):.1f}")
    if "sv" in r:
        print(f"  SV:  [{r['sv'].min():.0f}, {r['sv'].max():.0f}] mL, "
              f"median={np.median(r['sv']):.0f}")
    print(f"  Load: {np.median(r.get('load', [0])):.0f} W (静息)")
    print(f"  BP:   不可用 (SBP/DBP/MAP 全部 = -1)")
    
    # 生成伪 subject 数据格式以复用画图函数
    fake_data = {
        "subject_id": fn,
        "hr": r.get("hr", np.array([])),
        "co": r.get("co", np.array([])),
        "sv": r.get("sv", np.array([])),
        "n_beats": n_beats,
    }
    plot_hr_co_sv(fake_data,
                  save_path=os.path.join(save_dir, f"heartcycle_{base}_hemo.png"),
                  title_extra=f"  ({dur:.1f}s)")
    if r.get("ecg") is not None:
        plot_ecg_snippet(r["ecg"], fn,
                         save_path=os.path.join(save_dir, f"heartcycle_{base}_ecg.png"),
                         fs=r.get("ecg_fs", 200.0))
    print("完成！")


def plot_subject_overview(data, save_dir=OUT_DIR):
    """展示受试者全部文件拼接后的概览。"""
    sid = data["subject_id"]
    print(f"\nHeartCycle 受试者: {sid}")
    print(f"可用: {list_heartcycle_subjects()}")
    print(f"共 {data['n_files']} 个文件, {data['n_beats']} 拍")
    
    # 打印文件列表
    if "file_list" in data:
        print(f"\n  文件明细:")
        for fd in data["file_list"]:
            if "error" in fd:
                print(f"    {fd['filename']}: ERROR - {fd['error']}")
            else:
                print(f"    {fd['filename']}: "
                      f"{fd.get('n_beats', 0):>3d} beats, "
                      f"{fd.get('duration_s', 0):>5.1f}s, "
                      f"HR≈{fd.get('hr_median', np.nan):>4.0f} bpm, "
                      f"CO≈{fd.get('co_median', np.nan):>5.1f} L/min, "
                      f"SV≈{fd.get('sv_median', np.nan):>5.0f} mL")
    
    print(f"\n{data['summary']}")
    
    plot_hr_co_sv(data, save_path=os.path.join(save_dir, f"heartcycle_{sid}_hemo.png"))
    if data.get("ecg") is not None:
        plot_ecg_snippet(data["ecg"], sid,
                         save_path=os.path.join(save_dir, f"heartcycle_{sid}_ecg.png"))
    print("完成！")


def main():
    parser = argparse.ArgumentParser(
        description="HeartCycle 数据可视化",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python visualize_heartcycle.py                        # CHC07 全部文件拼接
  python visualize_heartcycle.py CHC12                  # CHC12 全部文件拼接
  python visualize_heartcycle.py --stats                # 全局统计
  python visualize_heartcycle.py CHC07 --list           # 列出文件
  python visualize_heartcycle.py CHC07 --file CH07_59146237_s0000029.h5
        """)
    parser.add_argument("subject_id", nargs="?", default="CHC07",
                        help="受试者 ID (如 CHC07)")
    parser.add_argument("--stats", action="store_true",
                        help="打印全局统计报告")
    parser.add_argument("--list", action="store_true",
                        help="列出该受试者的所有文件")
    parser.add_argument("--file", type=str, default=None,
                        help="指定单个 .h5 文件名 (需同时指定 subject_id)")
    args = parser.parse_args()
    
    if args.stats:
        summarize_heartcycle()
        return
    
    if args.list:
        files = list_heartcycle_files(args.subject_id)
        print(f"\n{args.subject_id} 的文件 ({len(files)} 条):")
        for fm in files:
            try:
                r = load_heartcycle_file(fm["filepath"])
                dur = r.get("duration_s", 0)
                n = r.get("n_beats", 0)
                hr_m = np.median(r["hr"]) if n > 0 else 0
                print(f"  {fm['filename']:40s}  {n:>3d} beats  "
                      f"{dur:>5.1f}s  HR≈{hr_m:>4.0f} bpm")
            except Exception as e:
                print(f"  {fm['filename']:40s}  ERROR: {e}")
        return
    
    if args.file:
        # 查找文件路径
        files = list_heartcycle_files(args.subject_id)
        found = None
        for fm in files:
            if fm["filename"] == args.file:
                found = fm["filepath"]
                break
        if found is None:
            # 也尝试直接用文件名搜索
            found = args.file
        plot_single_file(found, OUT_DIR)
        return
    
    # 默认: 拼接全部文件展示
    data = load_heartcycle_subject(args.subject_id)
    plot_subject_overview(data, OUT_DIR)


if __name__ == "__main__":
    main()
