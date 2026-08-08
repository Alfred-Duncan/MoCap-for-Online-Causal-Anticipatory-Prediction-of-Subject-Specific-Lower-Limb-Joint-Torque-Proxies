from __future__ import annotations

from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt


BASE_DIR = Path(
    "E:/Alfred/Desktop/"
    "\u65b0\u5b66\u671f\u52a8\u529b\u5b66\u4efb\u52a1/"
    "\u8dd1\u6b65\u673a\u6d4b\u8bd5"
)
ALIGN_DIR = (
    BASE_DIR
    / "sam2_workflow"
    / "tracking_results_sam2_markers_merged"
    / "paired_subset_20260504_135636"
    / "approx_3d_right_leg"
    / "emg_alignment_outputs"
)
OUTPUT_PPT = BASE_DIR / "EMG与运动学时间轴对齐方法说明.pptx"


def add_title(slide, title: str, subtitle: str | None = None) -> None:
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.3), Inches(12.1), Inches(0.8))
    p = box.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    if subtitle:
        sbox = slide.shapes.add_textbox(Inches(0.6), Inches(0.95), Inches(12.0), Inches(0.4))
        p = sbox.text_frame.paragraphs[0]
        p.text = subtitle
        p.font.size = Pt(12)
        p.font.color.rgb = RGBColor(90, 90, 90)


def add_bullets(slide, items: list[str], *, left=0.75, top=1.5, width=11.7, height=5.5, font_size=18) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = item
        p.font.size = Pt(font_size)
        p.space_after = Pt(7)


def add_image(slide, path: Path, *, left, top, width) -> None:
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))


def add_key_box(slide, text: str, *, left, top, width, height, rgb=(233, 241, 251), font_size=16) -> None:
    shape = slide.shapes.add_shape(1, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(*rgb)
    shape.line.color.rgb = RGBColor(180, 188, 196)
    tf = shape.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)


def build_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    scores = pd.read_csv(ALIGN_DIR / "alignment_scores_top20.csv")
    top = scores.iloc[0]

    slide = prs.slides.add_slide(blank)
    add_title(slide, "EMG 与运动学时间轴对齐方法", "只保留方法、算法与当前结果")
    add_bullets(
        slide,
        [
            "目标：将 18881 帧、60 fps 的右腿运动学窗口，对齐到整段 EMG 记录中。",
            "前提：EMG 先做坏点清洗与插值，再按 1000 Hz 假设重采样到 60 Hz，与运动学放在同一时间刻度比较。",
            "基本思想：不比较原始物理量，而比较“运动状态变化”的时序特征与节律。",
            f"当前最优候选：EMG 起点对应运动学 {top['start_sec']:.3f} s，约第 {int(round(top['start_frame_60fps']))} 帧，约第 {int(round(top['start_sample_1000hz']))} 个 1000 Hz 采样点。",
        ],
        top=1.55,
        height=3.2,
    )
    add_key_box(
        slide,
        "本次 PPT 只说明：\n1. EMG 清洗用了什么规则\n2. 运动学与 EMG 特征如何构造\n3. 候选时间偏移如何打分\n4. 为什么当前最优偏移是约 8.2 s",
        left=0.85,
        top=4.9,
        width=4.4,
        height=1.55,
        rgb=(242, 247, 233),
    )
    add_image(slide, ALIGN_DIR / "alignment_shifted_overlay.png", left=5.55, top=3.6, width=7.0)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "步骤 1：EMG 清洗")
    add_bullets(
        slide,
        [
            "1. 数据类型识别：优先按 float64 读取 PCM；若不成立再退回 float32 或 int16。",
            "2. 近 0 掉线过滤：默认将 |signal| <= 1e-3 的点视为传感器掉线。",
            "3. 尖刺过滤：用前后邻点均值预测中间点，若中间点明显偏离预测值且超过局部变化幅度，则判为尖刺。",
            "4. 异常高突段过滤：同时要求“高于全局中位数 + 高于局部滑动平均基线”。",
            "5. 异常高平台过滤：用滚动中位数作基线，若一小段持续明显偏高，则整段视为假高平台。",
            "6. 残余突点过滤：在前几轮过滤后，再用滚动中位数 + 局部 MAD 做最后一轮筛查。",
            "7. 坏点扩张：坏点左右再扩若干点，避免边缘残留影响插值和平滑。",
            "8. 插值：仅对短缺口做线性插值；长缺口保留为空，避免跨缺口造假峰。",
        ],
        top=1.45,
        height=5.6,
        font_size=17,
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "步骤 2：特征构造")
    add_bullets(
        slide,
        [
            "运动学特征来源：D_z、C_z、膝角、踝角、末端速度、相邻段速度。",
            "运动学节律分量：对 D_z、C_z、膝角、踝角计算 short-window mean - long-window mean，强调步态周期起伏。",
            "运动学能量分量：滚动标准差 + 平滑速度能量，用于区分站立、不规则活动与稳定步行。",
            "运动学合成特征：多项 z-score 加权叠加后再平滑，形成统一对齐曲线。",
            "EMG 特征来源：右腓肠肌、右腓骨长肌两路 cleaned 信号。",
            "EMG 子特征：包络 envelope、局部波动 modulation、斜率能量 slope energy、节律能量 rhythmic energy。",
            "EMG 合成特征：envelope + modulation + 0.5 × slope energy + 0.75 × rhythmic energy。",
            "最后把 EMG 合成特征和子特征从 1000 Hz 重采样到 60 Hz。",
        ],
        top=1.45,
        height=5.7,
        font_size=17,
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "步骤 3：候选偏移搜索与评分")
    add_bullets(
        slide,
        [
            "定义候选偏移：假设“EMG 起点对应运动学时间轴上的某一秒”，默认搜索范围 0–12 s。",
            "对每个候选偏移，将整段 EMG 特征整体右移到运动学时间轴上，再与 18881 帧运动学窗口比较。",
            "全局评分项：corr（整体相关）、diff_corr（一阶变化相关）、energy_corr（局部能量相关）。",
            "一致性评分项：consensus_corr，用多个运动学子特征和多个 EMG 子特征共同投票。",
            "分段评分项：staged_score，用起始过渡窗口、若干稳定步态窗口、末尾结束模式窗口分别打分，再按权重合成。",
            "最终总分：score = 0.10*corr + 0.15*diff_corr + 0.15*energy_corr + 0.25*consensus_corr + 0.35*staged_score。",
            "这样既利用了全局相似度，也利用了局部阶段结构和实验先验。",
        ],
        top=1.5,
        height=5.4,
        font_size=17,
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "步骤 4：为什么当前偏移约为 8.2 s")
    add_bullets(
        slide,
        [
            "实验先验：摄像头先开启，EMG 后开启；因此运动学时间轴前段应包含额外等待时间。",
            "如果某个偏移过小，会隐含“EMG 开始后还要等较久才运动”，这与你描述的实验流程不一致。",
            "当前最优解约 8.2 s 的含义是：运动学已录制约 8.2 s 后，EMG 才开始记录。",
            "这样一来，EMG 起始后很快进入运动，更符合“传感器打开后不久就开始走”的真实流程。",
            f"最优候选数值：score={top['score']:.4f}，corr={top['corr']:.4f}，diff={top['diff_corr']:.4f}，energy={top['energy_corr']:.4f}，consensus={top['consensus_corr']:.4f}，staged={top['staged_score']:.4f}。",
        ],
        top=1.45,
        height=2.8,
        font_size=17,
    )
    add_image(slide, ALIGN_DIR / "alignment_shifted_overlay.png", left=0.85, top=4.1, width=5.9)
    add_image(slide, ALIGN_DIR / "alignment_summary.png", left=7.0, top=4.1, width=5.35)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "结果使用方式")
    add_bullets(
        slide,
        [
            "当前解释：EMG 起点 ≈ 运动学 8.217 s 位置。",
            "换成帧：运动学第 493 帧左右 ≈ EMG 第 0 点。",
            "换成 1000 Hz 点位：约 sample 8217 为“EMG 起点在运动学时间轴上的映射位置”。",
            "后续若接受该偏移，就可以据此截取与 18881 帧运动学重叠的 EMG 区间，继续做步态周期、相位关系、统计分析等。",
        ],
        top=1.65,
        height=3.0,
        font_size=18,
    )
    add_key_box(
        slide,
        "输出文件\nalignment_summary.png：评分与最佳窗口叠加图\nalignment_shifted_overlay.png：EMG 平移到运动学时间轴后的全局对比图\nalignment_scores_top20.csv：前 20 个候选偏移的详细评分",
        left=0.95,
        top=4.85,
        width=4.8,
        height=1.45,
        rgb=(230, 245, 255),
    )

    return prs


def main() -> None:
    prs = build_presentation()
    try:
        prs.save(str(OUTPUT_PPT))
        print(f"Saved PPT: {OUTPUT_PPT}")
    except PermissionError:
        fallback = OUTPUT_PPT.with_name(OUTPUT_PPT.stem + "_方法版" + OUTPUT_PPT.suffix)
        prs.save(str(fallback))
        print(f"Target file is in use. Saved PPT instead: {fallback}")


if __name__ == "__main__":
    main()
