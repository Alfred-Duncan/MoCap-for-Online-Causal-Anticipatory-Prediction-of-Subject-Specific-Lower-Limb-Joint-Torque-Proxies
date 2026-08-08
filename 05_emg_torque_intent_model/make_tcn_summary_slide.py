from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent


def find_results_root() -> Path:
    candidates = [
        ROOT,
        ROOT.parent / "电信号",
        ROOT.parent.parent / "电信号",
        ROOT.parent.parent.parent / "电信号",
    ]
    for candidate in candidates:
        if (candidate / "emg_tcn_coarse_phase_torque_80ep").exists():
            return candidate
    return ROOT


RESULTS_ROOT = find_results_root()
RUN_DIR = RESULTS_ROOT / "emg_tcn_coarse_phase_torque_80ep"
OUT_ARCH = RUN_DIR / "tcn_coarse_phase_network_architecture.png"
OUT_PPT = RUN_DIR / "tcn_coarse_phase_summary_slide.pptx"
OUT_PPT_WITH_GLOBAL = RUN_DIR / "tcn_coarse_phase_summary_slide_with_global_accuracy.pptx"
OUT_TXT = RUN_DIR / "tcn_coarse_phase_summary_slide_content.txt"
RESULT_FIG = RUN_DIR / "torque_timeline_next_overlay_true_vs_pred.png"

MODEL_DIRS = {
    "TCN coarse phase": "emg_tcn_coarse_phase_torque_80ep",
    "TCN + Transformer": "emg_tcn_transformer_coarse_phase_torque_80ep",
    "DiT coarse phase": "emg_dit_coarse_phase_torque_80ep",
    "TCN + diffusion": "emg_tcn_diffusion_coarse_phase_torque_80ep",
    "PatchTST": "emg_patchtst_coarse_phase_torque_80ep",
    "Mamba-like": "emg_mambalike_coarse_phase_torque_80ep",
}


def load_test_metrics(model_dir: str) -> dict[str, float] | None:
    path = RESULTS_ROOT / model_dir / "metrics.json"
    if not path.exists():
        return None
    metrics = json.loads(path.read_text(encoding="utf-8"))["test"]
    return {
        "coarse_acc": float(metrics["coarse_accuracy"]),
        "next_acc": float(metrics["next_coarse_accuracy"]),
        "current_mae": float(metrics["predphase_mean_current_torque_mae"]),
        "next_mae": float(metrics["predphase_mean_next_torque_mae"]),
    }


def load_global_data_accuracy(model_dir: str) -> float | None:
    """Full-timeline next-window torque hit rate, matching the overlay-figure metric."""
    model_path = RESULTS_ROOT / model_dir
    frames = []
    for split in ("train", "val", "test"):
        pred_path = model_path / f"{split}_predictions.csv"
        if pred_path.exists():
            frames.append(pd.read_csv(pred_path))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    joints = ["hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch"]
    errs = [
        (df[f"predphase_next_{joint}_pred"] - df[f"next_{joint}_true"]).abs().to_numpy()
        for joint in joints
    ]
    return float((np.concatenate(errs) <= 0.05).mean())


def draw_box(ax, xy, w, h, text, face="#eef4ff", edge="#2f5597", fs=10):
    box = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.4,
        facecolor=face,
        edgecolor=edge,
    )
    ax.add_patch(box)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color="#111111")


def arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.2,
            color="#404040",
        )
    )


def make_architecture_png() -> None:
    fig, ax = plt.subplots(figsize=(12.5, 6.5))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    ax.set_title("TCN Coarse-Phase Torque Prediction Network", fontsize=16, fontweight="bold", pad=12)

    draw_box(ax, (0.35, 4.9), 2.2, 0.9, "Input window\n38 channels x 500 ms", "#e8f5e9", "#2e7d32")
    draw_box(ax, (3.0, 4.9), 2.4, 0.9, "Causal TCN encoder\n5 dilated residual blocks", "#eef4ff", "#2f5597")
    draw_box(ax, (5.9, 4.9), 1.7, 0.9, "Shared hidden\n128-d", "#f3e5f5", "#6a1b9a")
    arrow(ax, (2.55, 5.35), (3.0, 5.35))
    arrow(ax, (5.4, 5.35), (5.9, 5.35))

    draw_box(ax, (8.1, 5.45), 2.0, 0.75, "Coarse phase\nclassifier", "#fff8e1", "#f57f17")
    draw_box(ax, (8.1, 4.55), 2.0, 0.75, "Next coarse phase\nclassifier", "#fff8e1", "#f57f17")
    arrow(ax, (7.6, 5.35), (8.1, 5.82))
    arrow(ax, (7.6, 5.35), (8.1, 4.92))

    draw_box(ax, (8.05, 3.25), 2.15, 0.75, "Coarse phase\nembedding 8 -> 16", "#fce4ec", "#ad1457")
    arrow(ax, (9.1, 4.55), (9.1, 4.0))

    draw_box(ax, (5.65, 2.7), 2.0, 0.8, "Concat\nhidden + phase emb", "#eeeeee", "#555555")
    arrow(ax, (6.75, 4.9), (6.75, 3.5))
    arrow(ax, (8.05, 3.62), (7.65, 3.15))

    draw_box(ax, (2.7, 1.4), 2.45, 0.9, "4 independent heads\ncurrent torque", "#e3f2fd", "#1565c0")
    draw_box(ax, (6.0, 1.4), 2.45, 0.9, "4 independent heads\nnext torque", "#e3f2fd", "#1565c0")
    draw_box(ax, (9.25, 1.4), 2.6, 0.9, "Outputs\nhip/knee/ankle torque", "#e8f5e9", "#2e7d32")
    arrow(ax, (6.65, 2.7), (4.0, 2.3))
    arrow(ax, (6.65, 2.7), (7.2, 2.3))
    arrow(ax, (5.15, 1.85), (6.0, 1.85))
    arrow(ax, (8.45, 1.85), (9.25, 1.85))

    ax.text(
        0.45,
        0.45,
        "Training losses: coarse phase CE + next coarse phase CE + weighted SmoothL1 torque loss\n"
        "Torque loss uses joint weights: hip_yaw 1.0, hip_pitch 1.2, knee_pitch 1.2, ankle_pitch 1.6; peak regions are weighted higher.",
        fontsize=9,
        ha="left",
        va="bottom",
        color="#333333",
    )
    fig.tight_layout()
    fig.savefig(OUT_ARCH, dpi=180)
    plt.close(fig)


def set_text_style(frame, size=12, bold=False, color=(0, 0, 0)):
    for para in frame.paragraphs:
        for run in para.runs:
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = RGBColor(*color)


def add_textbox(slide, x, y, w, h, text, size=12, bold=False, color=(0, 0, 0)):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = RGBColor(*color)
    return box


def make_ppt() -> None:
    metrics = {name: load_test_metrics(model_dir) for name, model_dir in MODEL_DIRS.items()}
    global_acc = {name: load_global_data_accuracy(model_dir) for name, model_dir in MODEL_DIRS.items()}
    best = metrics["TCN coarse phase"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor(250, 250, 250)

    add_textbox(slide, 0.35, 0.18, 12.6, 0.45, "基于 EMG 与运动阶段条件的 TCN 关节力矩预测算法", 20, True, (20, 20, 20))
    add_textbox(slide, 0.38, 0.66, 12.4, 0.25, "当前最优模型：TCN + 粗阶段 embedding；目标：预测当前/下一窗口的四个单位质量关节力矩 Nm/kg。", 10, False, (80, 80, 80))

    slide.shapes.add_picture(str(OUT_ARCH), Inches(0.35), Inches(1.0), width=Inches(5.65))
    if RESULT_FIG.exists():
        slide.shapes.add_picture(str(RESULT_FIG), Inches(0.35), Inches(5.18), width=Inches(5.65))

    why_text = (
        "用了什么\n"
        "- 4 通道 EMG：raw、整流、包络、RMS、斜率、左右差分/比例等特征。\n"
        "- 条件信息：stance、足跟/前脚接触、步态相位 sin/cos。\n"
        "- TCN 先判断粗运动阶段，再用阶段 embedding 辅助四个力矩回归头。\n\n"
        "为什么选择力矩\n"
        "- 外骨骼最终需要的是关节助力，而不只是脚部速度或位移。\n"
        "- 运动学速度/加速度容易受标记点噪声影响，且离控制量更远。\n"
        "- 力矩把运动学和动力学信息压缩成更接近执行器需求的高维标签。\n"
    )
    add_textbox(slide, 6.25, 1.0, 3.25, 2.55, why_text, 9.4, False, (25, 25, 25))

    result_text = (
        "最终结果说明\n"
        f"- 下一窗口粗阶段准确率：{best['next_acc']*100:.2f}%\n"
        f"- 下一窗口力矩 MAE：{best['next_mae']:.4f} Nm/kg\n"
        "- 重合图显示四个关节力矩走势基本能跟随真实曲线。\n"
        "- 误差主要集中在速度切换、特殊动作和阶段边界。"
    )
    add_textbox(slide, 9.72, 1.0, 3.2, 1.45, result_text, 9.4, False, (25, 25, 25))

    rows = [
        ("模型", "阶段准确率", "全局数据准确率", "下一力矩MAE"),
        (
            "TCN + 粗阶段",
            f"{metrics['TCN coarse phase']['coarse_acc']*100:.1f}%",
            f"{global_acc['TCN coarse phase']*100:.1f}%",
            f"{metrics['TCN coarse phase']['next_mae']:.4f}",
        ),
        (
            "TCN + Transformer",
            f"{metrics['TCN + Transformer']['coarse_acc']*100:.1f}%",
            f"{global_acc['TCN + Transformer']*100:.1f}%",
            f"{metrics['TCN + Transformer']['next_mae']:.4f}",
        ),
        (
            "DiT + 粗阶段",
            f"{metrics['DiT coarse phase']['coarse_acc']*100:.1f}%",
            f"{global_acc['DiT coarse phase']*100:.1f}%",
            f"{metrics['DiT coarse phase']['next_mae']:.4f}",
        ),
        (
            "TCN + diffusion",
            f"{metrics['TCN + diffusion']['coarse_acc']*100:.1f}%",
            f"{global_acc['TCN + diffusion']*100:.1f}%",
            f"{metrics['TCN + diffusion']['next_mae']:.4f}",
        ),
        (
            "PatchTST",
            f"{metrics['PatchTST']['coarse_acc']*100:.1f}%",
            f"{global_acc['PatchTST']*100:.1f}%",
            f"{metrics['PatchTST']['next_mae']:.4f}",
        ),
        (
            "Mamba-like",
            f"{metrics['Mamba-like']['coarse_acc']*100:.1f}%",
            f"{global_acc['Mamba-like']*100:.1f}%",
            f"{metrics['Mamba-like']['next_mae']:.4f}",
        ),
    ]
    table = slide.shapes.add_table(len(rows), 4, Inches(6.25), Inches(3.65), Inches(6.65), Inches(2.38)).table
    table.columns[0].width = Inches(2.25)
    table.columns[1].width = Inches(1.35)
    table.columns[2].width = Inches(1.75)
    table.columns[3].width = Inches(1.3)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.text = val
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.CENTER if c else PP_ALIGN.LEFT
            para.font.size = Pt(8.6)
            para.font.bold = r == 0 or (r == 1 and c == 0)
            if r == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(47, 85, 151)
                para.font.color.rgb = RGBColor(255, 255, 255)
            elif r == 1:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(226, 240, 217)

    footer = (
        "A/B 结论：全局数据准确率为完整时间轴上四关节下一窗口力矩误差 <=0.05 Nm/kg 的比例；"
        "综合测试 MAE 与稳定性，仍选择 TCN + 粗阶段。"
    )
    add_textbox(slide, 6.25, 6.25, 6.65, 0.55, footer, 9.2, False, (60, 60, 60))

    try:
        prs.save(OUT_PPT)
        saved_ppt = OUT_PPT
    except PermissionError:
        saved_ppt = OUT_PPT_WITH_GLOBAL
        prs.save(saved_ppt)

    content = f"""基于 EMG 与运动阶段条件的 TCN 关节力矩预测算法

用了什么：
- 4 通道 EMG 特征：raw、整流、包络、RMS、斜率、左右差分/比例。
- 条件信息：stance_R、rear_contact_R、fore_contact_R、stance_phase_R 及相位 sin/cos。
- 因果 TCN 编码器先预测粗运动阶段，再用粗阶段 embedding 条件化四个独立力矩头。

为什么选择力矩：
- 外骨骼助力最终需要关节层面的执行器目标，而不是单纯速度/加速度。
- 标记点速度和加速度噪声更明显，并且到助力控制之间还要再经过动力学换算。
- 力矩标签把运动学和动力学信息综合成更接近控制目标的高维数据。

A/B 结果：
- TCN + 粗阶段：阶段准确率 {metrics['TCN coarse phase']['coarse_acc']*100:.1f}%，全局数据准确率 {global_acc['TCN coarse phase']*100:.1f}%，下一力矩 MAE {metrics['TCN coarse phase']['next_mae']:.4f}。
- TCN + Transformer：阶段准确率 {metrics['TCN + Transformer']['coarse_acc']*100:.1f}%，全局数据准确率 {global_acc['TCN + Transformer']*100:.1f}%，下一力矩 MAE {metrics['TCN + Transformer']['next_mae']:.4f}。
- DiT + 粗阶段：阶段准确率 {metrics['DiT coarse phase']['coarse_acc']*100:.1f}%，全局数据准确率 {global_acc['DiT coarse phase']*100:.1f}%，下一力矩 MAE {metrics['DiT coarse phase']['next_mae']:.4f}。
- TCN + diffusion：阶段准确率 {metrics['TCN + diffusion']['coarse_acc']*100:.1f}%，全局数据准确率 {global_acc['TCN + diffusion']*100:.1f}%，下一力矩 MAE {metrics['TCN + diffusion']['next_mae']:.4f}。
- PatchTST：阶段准确率 {metrics['PatchTST']['coarse_acc']*100:.1f}%，全局数据准确率 {global_acc['PatchTST']*100:.1f}%，下一力矩 MAE {metrics['PatchTST']['next_mae']:.4f}。
- Mamba-like：阶段准确率 {metrics['Mamba-like']['coarse_acc']*100:.1f}%，全局数据准确率 {global_acc['Mamba-like']*100:.1f}%，下一力矩 MAE {metrics['Mamba-like']['next_mae']:.4f}。

最终图描述：
- 重合图展示完整 EMG 对齐时间轴上的真实下一窗口力矩与预测力矩。
- 测试集下一粗阶段准确率：{best['next_acc']*100:.2f}%。
- 测试集下一力矩 MAE：{best['next_mae']:.4f} Nm/kg。
"""
    OUT_TXT.write_text(content, encoding="utf-8")
    return saved_ppt


def main() -> None:
    make_architecture_png()
    saved_ppt = make_ppt()
    print(f"Saved architecture PNG: {OUT_ARCH}")
    print(f"Saved one-slide PPTX: {saved_ppt}")
    print(f"Saved slide text: {OUT_TXT}")


if __name__ == "__main__":
    main()
