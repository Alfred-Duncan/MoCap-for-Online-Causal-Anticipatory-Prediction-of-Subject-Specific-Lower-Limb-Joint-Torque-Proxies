# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Cm, Pt


BASE = Path(__file__).resolve().parent
DATA_DIR = (
    BASE.parent
    / "sam2_workflow"
    / "tracking_results_sam2_markers_merged"
    / "paired_subset_20260504_135636"
    / "approx_3d_right_leg"
)
TORQUE_CSV = DATA_DIR / "approx_3d_right_leg_true3d_lagrange_jtf_torque.csv"
PPTX_OUT = BASE / "真实3D右腿关节力矩计算方法说明.pptx"
ASSET_DIR = BASE / "true3d_torque_method_ppt_assets"


FONT = "Microsoft YaHei"
NAVY = RGBColor(24, 45, 69)
TEAL = RGBColor(13, 112, 118)
ORANGE = RGBColor(216, 121, 45)
GRAY = RGBColor(90, 98, 110)
LIGHT = RGBColor(244, 247, 250)
RED = RGBColor(176, 54, 54)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def add_textbox(slide, text, x, y, w, h, size=20, color=RGBColor(20, 28, 38), bold=False, align=None):
    box = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    tf = box.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.text = text
    if align:
        p.alignment = align
    r = p.runs[0]
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.font.bold = bold
    return box


def add_title(slide, title, subtitle=None):
    add_textbox(slide, title, 1.1, 0.6, 30.0, 1.0, size=30, color=NAVY, bold=True)
    if subtitle:
        add_textbox(slide, subtitle, 1.15, 1.65, 29.0, 0.65, size=13, color=GRAY)
    line = slide.shapes.add_shape(1, Cm(1.15), Cm(2.35), Cm(5.2), Cm(0.06))
    line.fill.solid()
    line.fill.fore_color.rgb = TEAL
    line.line.color.rgb = TEAL


def add_bullets(slide, items, x, y, w, h, size=17, color=RGBColor(30, 38, 48)):
    box = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.name = FONT
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.space_after = Pt(6)
    return box


def add_card(slide, title, body, x, y, w, h, accent=TEAL):
    shape = slide.shapes.add_shape(1, Cm(x), Cm(y), Cm(w), Cm(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = RGBColor(215, 223, 232)
    add_textbox(slide, title, x + 0.35, y + 0.25, w - 0.7, 0.5, size=15, color=accent, bold=True)
    add_textbox(slide, body, x + 0.35, y + 0.9, w - 0.7, h - 1.0, size=12.5, color=RGBColor(35, 45, 56))


def add_formula(slide, formula, note, x, y, w, h):
    shape = slide.shapes.add_shape(1, Cm(x), Cm(y), Cm(w), Cm(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(250, 252, 254)
    shape.line.color.rgb = RGBColor(203, 213, 225)
    add_textbox(slide, formula, x + 0.35, y + 0.25, w - 0.7, 0.75, size=20, color=NAVY, bold=True)
    add_textbox(slide, note, x + 0.35, y + 1.15, w - 0.7, h - 1.3, size=12.5, color=GRAY)


def save_pipeline(path: Path):
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.axis("off")
    steps = [
        "双机位3D点位",
        "坐标统一\\n脚部拓展",
        "支撑期/COP",
        "Newton估计GRF",
        "3D IK/FK闭环",
        "Lagrange + J^T F",
        "physio力矩",
    ]
    xs = np.linspace(0.06, 0.94, len(steps))
    for i, (x, s) in enumerate(zip(xs, steps)):
        color = "#0d7076" if i in [0, 4, 5, 6] else "#d8792d"
        ax.text(x, 0.55, s, ha="center", va="center", fontsize=13, color="white",
                bbox=dict(boxstyle="round,pad=0.45", fc=color, ec=color))
        if i < len(steps) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.055, 0.55), xytext=(x + 0.055, 0.55),
                        arrowprops=dict(arrowstyle="->", lw=2.0, color="#415466"))
    ax.text(0.5, 0.12, "目标：让数据、运动学、外力和动力学使用同一套三维坐标与连杆语义", ha="center", fontsize=12, color="#4b5563")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_3d_frame(df: pd.DataFrame, path: Path):
    idx = int(np.nanargmax(df["stance_R"].values))
    sample = df.iloc[idx]
    pts = {
        "Hip": ["hip_R_x_m", "hip_R_y_m", "hip_R_z_m"],
        "Knee": ["knee_R_x_m", "knee_R_y_m", "knee_R_z_m"],
        "Ankle/C": ["hindfoot_R_x_m", "hindfoot_R_y_m", "hindfoot_R_z_m"],
        "Fore/D": ["forefoot_R_x_m", "forefoot_R_y_m", "forefoot_R_z_m"],
        "Heel": ["heel_R_x_m", "heel_R_y_m", "heel_R_z_m"],
        "Toe": ["toe_tip_R_x_m", "toe_tip_R_y_m", "toe_tip_R_z_m"],
        "COP": ["COP_R_x_m", "COP_R_y_m", "COP_R_z_m"],
    }
    fig = plt.figure(figsize=(7, 5.2))
    ax = fig.add_subplot(111, projection="3d")
    arr = {}
    for name, cols in pts.items():
        arr[name] = np.array([sample[c] for c in cols], dtype=float)
    chain = np.vstack([arr["Hip"], arr["Knee"], arr["Ankle/C"], arr["Toe"]])
    ax.plot(chain[:, 0], chain[:, 1], chain[:, 2], "-o", color="#0d7076", lw=2.5, ms=5)
    foot = np.vstack([arr["Heel"], arr["Ankle/C"], arr["Fore/D"], arr["Toe"]])
    ax.plot(foot[:, 0], foot[:, 1], foot[:, 2], "-o", color="#d8792d", lw=2.5, ms=5)
    ax.scatter(arr["COP"][0], arr["COP"][1], arr["COP"][2], s=70, c="#b03636", label="COP")
    for name, p in arr.items():
        if name != "COP":
            ax.text(p[0], p[1], p[2], name, fontsize=8)
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_zlabel("z / m")
    ax.set_title("真实3D点位与脚部拓展示意")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_fk_errors(df: pd.DataFrame, path: Path):
    cols = [
        "fk_abs_error_knee_R_cm",
        "fk_abs_error_hindfoot_R_cm",
        "fk_abs_error_forefoot_R_cm",
        "fk_abs_error_toe_tip_R_cm",
    ]
    labels = ["Knee", "C/Ankle", "D/Fore", "Toe"]
    means = [df[c].mean() for c in cols]
    p95 = [df[c].quantile(0.95) for c in cols]
    x = np.arange(len(cols))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x - 0.18, means, width=0.36, label="Mean", color="#0d7076")
    ax.bar(x + 0.18, p95, width=0.36, label="P95", color="#d8792d")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("FK error / cm")
    ax.set_title("3D IK/FK闭环误差")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_grf(df: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    t = df["timestamp"].values
    step = max(len(df) // 2500, 1)
    ax.plot(t[::step], df["GRF_R_z_N"].values[::step], label="full-body proxy GRFz", color="#0d7076", lw=1)
    ax.plot(t[::step], df["GRF_leg_only_R_z_N"].values[::step], label="leg-only GRFz", color="#d8792d", lw=1)
    ax.set_xlabel("Time / s")
    ax.set_ylabel("Force / N")
    ax.set_title("Newton法估计的竖直外力")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_torque_summary(df: pd.DataFrame, path: Path):
    cols = [
        "tau_physio_hip_pitch_R_Nm",
        "tau_physio_knee_pitch_R_Nm",
        "tau_physio_ankle_pitch_R_Nm",
        "tau_physio_hip_yaw_R_Nm",
    ]
    labels = ["Hip pitch", "Knee", "Ankle", "Hip yaw"]
    mins = [df[c].min() for c in cols]
    maxs = [df[c].max() for c in cols]
    p1 = [df[c].quantile(0.01) for c in cols]
    p99 = [df[c].quantile(0.99) for c in cols]
    x = np.arange(len(cols))
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.vlines(x - 0.07, p1, p99, color="#0d7076", lw=8, alpha=0.75, label="P1-P99")
    ax.vlines(x + 0.07, mins, maxs, color="#d8792d", lw=4, alpha=0.8, label="Min-Max")
    ax.axhline(0, color="#4b5563", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Torque / N*m")
    ax.set_title("physio 3D关节力矩范围")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def add_image(slide, path, x, y, w, h=None):
    if h is None:
        slide.shapes.add_picture(str(path), Cm(x), Cm(y), width=Cm(w))
    else:
        slide.shapes.add_picture(str(path), Cm(x), Cm(y), width=Cm(w), height=Cm(h))


def create_ppt(df: pd.DataFrame, assets: dict[str, Path]):
    prs = Presentation()
    prs.slide_width = Cm(33.867)
    prs.slide_height = Cm(19.05)
    blank = prs.slide_layouts[6]

    # 1
    slide = prs.slides.add_slide(blank)
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = RGBColor(248, 250, 252)
    add_textbox(slide, "真实3D右腿关节力矩计算方法说明", 1.6, 4.2, 27.5, 1.3, size=34, color=NAVY, bold=True)
    add_textbox(slide, "从双机位3D关键点到三维连杆动力学与关节力矩估计", 1.65, 5.65, 25, 0.8, size=18, color=TEAL)
    add_textbox(slide, "方法重点：3D点位处理 · DH/IK闭环 · Newton外力 · Lagrange动力学 · J^T F · 生理载荷假设", 1.65, 7.0, 29, 0.8, size=14, color=GRAY)
    add_image(slide, assets["pipeline"], 1.6, 9.1, 30.4)

    # 2
    slide = prs.slides.add_slide(blank)
    add_title(slide, "研究目标与数据条件", "目标是在缺少力台和全身3D姿态的条件下，构建可解释的右腿三维关节力矩估计流程。")
    add_bullets(slide, [
        "输入数据：双机位融合后的右腿真实3D关键点，包含髋、膝、C点、D点。",
        "C点近似作为踝/后足侧标记，D点近似作为前足/趾跖连接区域标记。",
        "输出目标：hip yaw、hip pitch、knee pitch、ankle pitch 的关节力矩及归一化结果。",
        "核心限制：没有真实躯干、骨盆、对侧腿姿态，也没有力台实测GRF。",
    ], 1.3, 3.0, 15.2, 10.5)
    add_card(slide, "建模策略", "保留真实3D运动学；用脚部几何和支撑逻辑估计COP；用Newton法估计外力；用3D Lagrange与J^T F计算广义力；对未观测上身载荷引入显式physio分配假设。", 17.5, 3.1, 13.4, 5.2)
    add_card(slide, "严谨性边界", "当前方法是工程近似3D逆动力学，不是完整full-body逆动力学。完整严谨版本需要躯干/骨盆/双腿3D姿态和实测GRF。", 17.5, 9.0, 13.4, 4.9, accent=ORANGE)

    # 3
    slide = prs.slides.add_slide(blank)
    add_title(slide, "整体算法流程", "所有步骤使用同一套三维坐标系，避免数据语义、运动学和动力学之间脱节。")
    add_image(slide, assets["pipeline"], 1.0, 3.2, 31.0)
    add_bullets(slide, [
        "预处理层：坐标统一、平滑、脚部拓展、支撑期和COP计算。",
        "运动学层：真实3D点位反解连杆方向，并用FK误差验证闭环。",
        "动力学层：Lagrange内部力矩 + J^T F外力广义力 + 生理载荷分配。",
    ], 2.2, 10.3, 29.0, 4.5, size=18)

    # 4
    slide = prs.slides.add_slide(blank)
    add_title(slide, "三维坐标与关键点语义", "坐标方向在输入阶段一次性统一，后续所有算法不再重复翻转。")
    add_image(slide, assets["frame3d"], 1.2, 3.0, 13.2)
    add_bullets(slide, [
        "x：行走前后方向；y：人体左右/深度方向；z：竖直方向。",
        "新数据为右腿真实3D，相对旧左腿数据做水平镜像语义修正。",
        "脚跟和脚趾尖不是直接观测点，而是根据C-D方向与鞋长在3D空间扩展得到。",
        "所有距离统一为米，时间由 common_frame_idx / 60 fps 得到。",
    ], 16.2, 3.4, 15.5, 8.0)
    add_formula(slide, "p_m = p_mm / 1000", "所有3D点位从毫米转换为米；后续速度、加速度、力矩均基于SI单位。", 16.3, 12.0, 14.0, 2.8)

    # 5
    slide = prs.slides.add_slide(blank)
    add_title(slide, "脚部拓展与刚体足模型", "C-D标记点不足以代表完整足长，因此在真实3D方向上扩展脚跟与脚尖。")
    add_formula(slide, "u = (D - C) / ||D - C||", "沿C到D的瞬时足部方向建立单位向量，不沿固定坐标轴硬扩展。", 1.3, 3.1, 13.8, 2.6)
    add_formula(slide, "heel = C - h u,   toe = D + f u", "h和f由鞋长缺口按比例分配，使完整足部长度接近230 mm。", 1.3, 6.2, 13.8, 2.8)
    add_formula(slide, "h:f = 0.12:0.25", "扩展比例继承旧版足部几何逻辑，但在3D空间中执行。", 1.3, 9.5, 13.8, 2.5)
    add_card(slide, "为什么这样做", "踝、前足、脚尖、脚跟共同定义足部刚体和COP可移动范围；toe只作为几何端点，不单独作为主动力学连杆。", 17.0, 3.3, 13.5, 6.3, accent=TEAL)

    # 6
    slide = prs.slides.add_slide(blank)
    add_title(slide, "支撑期识别与COP轨迹", "用足部高度阈值识别接触状态，再按支撑相位推进COP。")
    add_bullets(slide, [
        "前脚接触：D_z < 4 cm。",
        "后脚接触：C_z < 8 cm。",
        "支撑期：前脚或后脚任一接触；短间隙会被填补，过短接触段会被滤除。",
        "COP在 heel -> midfoot -> forefoot 之间随相位移动，保持在鞋底几何范围内。",
    ], 1.3, 3.1, 14.5, 7.0)
    add_formula(slide, "COP(s): heel → mid → fore", "s为支撑期归一化相位；COP只沿足底几何范围变化，不把足尖外扩段当作任意受力点。", 17.0, 3.3, 13.0, 3.6)
    add_image(slide, assets["grf"], 16.6, 8.0, 14.0)

    # 7
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Newton法估计外力", "没有力台时，用刚体质心加速度和重力项估计地面反作用力。")
    add_formula(slide, "F_GRF ≈ Σ m_i (a_i - g)", "对大腿、小腿、足部与代理上身质量求残差外力。g = [0, 0, -9.81] m/s²。", 1.2, 3.1, 14.5, 3.2)
    add_formula(slide, "a_i = d²r_com,i / dt²", "质心由连杆端点和人体测量学比例确定，速度与加速度由60 fps时间序列差分获得。", 1.2, 6.9, 14.5, 3.2)
    add_bullets(slide, [
        "leg-only GRF：仅右腿三段刚体自洽外力。",
        "full-body proxy GRF：额外加入未观测上身/骨盆代理质量。",
        "physio解不直接使用100% full-body proxy载荷，而是引入显式载荷分配假设。",
    ], 17.0, 3.2, 14.4, 6.4)
    add_image(slide, assets["grf"], 17.0, 10.1, 13.5)

    # 8
    slide = prs.slides.add_slide(blank)
    add_title(slide, "质量几何参数", "动力学计算需要质量、质心比例和转动惯量。")
    add_card(slide, "质量比例", "大腿 10% BW\n小腿 4.65% BW\n足部 1.45% BW\n趾/前足代理 0.3% BW\n总质量默认 60 kg", 1.3, 3.2, 9.4, 7.0)
    add_card(slide, "质心比例", "大腿 COM = 0.433 L\n小腿 COM = 0.433 L\n足部 COM 按 heel-toe 几何中心估计", 12.0, 3.2, 9.4, 7.0, accent=ORANGE)
    add_card(slide, "转动惯量", "I_i = m_i (k_i L_i)^2\nk_thigh = 0.323\nk_shank = 0.302\nk_foot = 0.475", 22.7, 3.2, 9.0, 7.0)
    add_bullets(slide, [
        "参数来自常见人体测量学近似，保证不同连杆的质量几何量随每帧长度变化。",
        "当前没有个体化身体段扫描数据，因此惯性张量仍属于近似。",
    ], 2.0, 12.0, 28.0, 3.0, size=16)

    # 9
    slide = prs.slides.add_slide(blank)
    add_title(slide, "3D IK/FK闭环", "先证明运动学模型能复原真实点位，再进入动力学。")
    add_bullets(slide, [
        "最初4DOF单矢状面模型无法解释真实3D侧向运动，FK误差过大。",
        "最终采用每段连杆真实3D方向：大腿、小腿、足部各自使用 yaw + pitch 表示姿态。",
        "通过FK重新生成 knee、C、D、toe，并与原始点位比较误差。",
    ], 1.2, 3.1, 14.4, 6.4)
    add_formula(slide, "d(ψ,θ) = [cosψ cosθ, sinψ cosθ, sinθ]^T", "每段连杆的3D方向由yaw和pitch决定；FK逐段累加得到关键点位置。", 1.2, 10.4, 14.4, 3.1)
    add_image(slide, assets["fkerr"], 17.0, 3.2, 13.5)

    # 10
    slide = prs.slides.add_slide(blank)
    add_title(slide, "DH / 连杆姿态模型", "这里的DH思想用于统一表达刚体段位姿和关节广义坐标。")
    add_bullets(slide, [
        "髋到膝：大腿刚体段。",
        "膝到C点：小腿刚体段。",
        "C点到toe_tip：足部刚体段。",
        "每段姿态在3D空间中由方向向量表示，避免把真实侧向运动强行压回2D。",
    ], 1.3, 3.0, 13.8, 8.0)
    add_formula(slide, "p_knee = p_hip + L_1 d_1", "第一段FK。", 17.0, 3.0, 13.0, 2.4)
    add_formula(slide, "p_ankle = p_knee + L_2 d_2", "第二段FK。", 17.0, 6.0, 13.0, 2.4)
    add_formula(slide, "p_toe = p_ankle + L_3 d_3", "第三段FK。", 17.0, 9.0, 13.0, 2.4)
    add_card(slide, "闭环检验", "FK误差均值约0.46 cm，P95约1.96 cm，说明当前3D运动学可进入动力学计算。", 17.0, 12.3, 13.0, 3.0, accent=TEAL)

    # 11
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Lagrange动力学", "内部力矩由动能、势能和广义坐标二阶导数得到。")
    add_formula(slide, "L(q, q̇) = T(q, q̇) - V(q)", "系统拉格朗日量由连杆平动动能、转动动能和重力势能构成。", 1.2, 3.1, 13.8, 3.0)
    add_formula(slide, "τ_int = d/dt(∂T/∂q̇) - ∂T/∂q + ∂V/∂q", "内部项包括惯性、科氏/离心和重力项。", 1.2, 6.8, 13.8, 3.2)
    add_bullets(slide, [
        "q由3D IK得到，q̇和q̈由平滑后的时间序列差分得到。",
        "每一帧使用当帧连杆长度和对应惯性参数。",
        "输出先得到绝对段姿态广义力矩，再通过虚功关系转换为相对关节力矩。",
    ], 17.0, 3.2, 14.2, 7.0)

    # 12
    slide = prs.slides.add_slide(blank)
    add_title(slide, "外力广义力：J^T F", "COP处的地面反作用力通过雅可比矩阵进入广义坐标。")
    add_formula(slide, "Q_ext = J_COP(q)^T F_GRF", "J_COP为COP点相对于广义坐标q的线速度雅可比。", 1.2, 3.1, 14.3, 3.2)
    add_formula(slide, "τ = τ_int - Q_ext", "最终关节力矩由内部动力学项减去外力广义力项。", 1.2, 6.9, 14.3, 3.0)
    add_bullets(slide, [
        "COP位置用足部局部距离 s_COP 表达，保证外力点跟随足部刚体运动。",
        "F_GRF保留三维分量 Fx、Fy、Fz，而不是只投影到x-z平面。",
        "yaw相关力矩保留为输出列，但当前重点仍是矢状面主力矩。",
    ], 17.0, 3.4, 14.0, 6.2)

    # 13
    slide = prs.slides.add_slide(blank)
    add_title(slide, "未观测上身载荷的physio假设", "这是当前方法最关键的近似，也是避免单腿模型承受全身代理力矩的原因。")
    add_bullets(slide, [
        "full-body proxy GRF包含上身/骨盆代理质量，但模型中没有真实躯干和骨盆自由度。",
        "如果将100% full-body proxy通过J^T F施加到右腿，髋膝会被错误放大。",
        "因此以leg-only自洽载荷为基础，只允许一部分未观测载荷作为关节产生力矩的有效载荷。",
    ], 1.2, 3.0, 15.0, 7.0)
    add_formula(slide, "τ_physio = -(τ_leg + α(τ_full - τ_leg))", "负号用于统一到旧版验证过的右腿镜像后屈伸力矩方向。", 17.0, 3.2, 13.5, 3.1)
    add_card(slide, "当前α设置", "hip pitch = 0.05\nknee pitch = 0.00\nankle pitch = 0.45\nyaw相关 = 0.00", 17.0, 7.2, 13.5, 4.8, accent=ORANGE)
    add_card(slide, "解释", "这不是隐藏缩放，而是显式生理假设：缺失的全身质量不应全部通过单腿三段模型的力臂产生关节力矩。", 17.0, 12.6, 13.5, 3.0, accent=TEAL)

    # 14
    slide = prs.slides.add_slide(blank)
    add_title(slide, "结果输出与范围验证", "主结果列为 tau_physio_*，诊断列保留原始leg-only和full-proxy结果。")
    add_image(slide, assets["torque_summary"], 1.2, 3.0, 14.0)
    add_bullets(slide, [
        f"Hip pitch: {df['tau_physio_hip_pitch_R_Nm'].min():.1f} ~ {df['tau_physio_hip_pitch_R_Nm'].max():.1f} N·m",
        f"Knee pitch: {df['tau_physio_knee_pitch_R_Nm'].min():.1f} ~ {df['tau_physio_knee_pitch_R_Nm'].max():.1f} N·m",
        f"Ankle pitch: {df['tau_physio_ankle_pitch_R_Nm'].min():.1f} ~ {df['tau_physio_ankle_pitch_R_Nm'].max():.1f} N·m",
        "归一化结果同时输出为 N·m/kg，用于跨受试者或跨条件比较。",
    ], 17.0, 3.5, 14.0, 7.2)
    add_card(slide, "结果解释", "当前范围接近步态学常见量级，说明physio载荷假设使单腿3D模型与缺失全身数据之间形成了工程闭环。", 17.0, 11.7, 13.2, 3.8)

    # 15
    slide = prs.slides.add_slide(blank)
    add_title(slide, "方法优点与局限", "结论应稳妥表述为：基于真实3D关键点的工程近似三维逆动力学估计。")
    add_card(slide, "优点", "1. 使用真实3D点位而非2D投影。\n2. FK误差可量化验证。\n3. COP和GRF保留三维向量。\n4. Lagrange与J^T F形式完整。\n5. 载荷假设显式可解释。", 1.4, 3.2, 13.8, 8.0, accent=TEAL)
    add_card(slide, "局限", "1. 无真实力台GRF。\n2. 无骨盆/躯干/对侧腿3D姿态。\n3. 上身载荷分配依赖physio假设。\n4. 惯性参数来自人体测量学近似。\n5. 不是严格full-body 3D逆动力学。", 17.0, 3.2, 13.8, 8.0, accent=ORANGE)
    add_bullets(slide, [
        "后续如果加入骨盆、躯干、双腿和力台数据，physio载荷分配可以被完整多刚体动力学替代。",
    ], 2.0, 13.0, 28.0, 2.0, size=18)

    # 16
    slide = prs.slides.add_slide(blank)
    add_title(slide, "脚本与文件结构", "当前方法被拆分为三个脚本，便于单独验证每个环节。")
    add_card(slide, "right_leg_true3d_preprocess.py", "输入真实3D CSV；输出平滑点位、脚部拓展、支撑期、COP、GRF。", 1.4, 3.2, 9.5, 4.8)
    add_card(slide, "right_leg_true3d_dh_ik.py", "从3D点位反解连杆姿态；FK复原点位；输出误差、q、q̇、q̈。", 12.1, 3.2, 9.5, 4.8, accent=ORANGE)
    add_card(slide, "right_leg_true3d_lagrange_jtf_torque.py", "建立3D Lagrange模型；计算J^T F；输出physio力矩、诊断列和图。", 22.8, 3.2, 9.5, 4.8)
    add_bullets(slide, [
        "主结果CSV：approx_3d_right_leg_true3d_lagrange_jtf_torque.csv",
        "主结果图：approx_3d_right_leg_true3d_lagrange_jtf_torque.png",
        "归一化图：approx_3d_right_leg_true3d_lagrange_jtf_torque_nm_per_kg.png",
    ], 2.0, 10.2, 28.5, 4.0, size=17)

    prs.save(PPTX_OUT)


def main():
    ASSET_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(TORQUE_CSV)
    assets = {
        "pipeline": ASSET_DIR / "pipeline.png",
        "frame3d": ASSET_DIR / "frame3d.png",
        "fkerr": ASSET_DIR / "fk_errors.png",
        "grf": ASSET_DIR / "grf.png",
        "torque_summary": ASSET_DIR / "torque_summary.png",
    }
    save_pipeline(assets["pipeline"])
    save_3d_frame(df, assets["frame3d"])
    save_fk_errors(df, assets["fkerr"])
    save_grf(df, assets["grf"])
    save_torque_summary(df, assets["torque_summary"])
    create_ppt(df, assets)
    print(f"Saved PPTX: {PPTX_OUT}")


if __name__ == "__main__":
    main()
