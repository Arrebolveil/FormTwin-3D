#!/usr/bin/env python3
"""Generate a full-page 600-DPI Multi-Module System Architecture Diagram
(Figure 1) for FormTwin-3D.

Designed at exact full-page aspect ratio (6.8 x 9.0 in @ 600 DPI = 4080 x 5400 px)
matching the official exam-paper usable image box (13.6 cm x 17.99 cm, 0.787x scale)
so every stage container, module card, badge, diamond decision gate, Role D closed-loop
feedback rail, and legend prints crisp and readable with zero clipping or overlap.

Outputs:
  - analysis/figures/fig1_architecture.png (600 DPI, 4080x5400 px)
  - analysis/figures/fig1_architecture.svg (editable vector companion)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT_PNG = ROOT_DIR / "analysis" / "figures" / "fig1_architecture.png"


def draw_stage_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    header_text: str,
    header_color: str,
    tint_color: str,
    border_color: str,
    header_h: float = 0.32,
) -> None:
    """Draw a rich colored stage container with a solid rounded header bar."""
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.08",
        facecolor=tint_color,
        edgecolor=border_color,
        linewidth=1.55,
        zorder=1,
    )
    ax.add_patch(outer)

    header = FancyBboxPatch(
        (x + 0.015, y + h - header_h - 0.015),
        w - 0.03,
        header_h,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor=header_color,
        edgecolor="none",
        zorder=2,
    )
    ax.add_patch(header)

    ax.text(
        x + 0.11,
        y + h - header_h / 2.0 - 0.015,
        header_text,
        fontsize=8.95,
        fontweight="bold",
        color="#FFFFFF",
        ha="left",
        va="center",
        zorder=3,
    )


def draw_badge(
    ax: plt.Axes,
    right_x: float,
    cy: float,
    text: str,
    bg_color: str,
    fg_color: str = "#FFFFFF",
    edge_color: str | None = None,
    fontsize: float = 7.4,
    pad_x: float = 0.055,
    h: float = 0.165,
) -> float:
    """Draw a right-aligned compact high-contrast pill badge and return its width."""
    char_w = 0.054 if fontsize <= 7.5 else 0.058
    w = max(0.36, len(text) * char_w + 2.0 * pad_x)
    x = right_x - w
    pill = FancyBboxPatch(
        (x, cy - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.045",
        facecolor=bg_color,
        edgecolor=edge_color if edge_color else bg_color,
        linewidth=0.85,
        zorder=6,
    )
    ax.add_patch(pill)
    ax.text(
        x + w / 2.0,
        cy,
        text,
        fontsize=fontsize,
        fontweight="bold",
        color=fg_color,
        ha="center",
        va="center",
        zorder=7,
    )
    return w


def draw_module(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body_lines: list[str],
    badge: tuple[str, str, str] | None = None,
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#94A3B8",
    title_color: str = "#0F172A",
    body_color: str = "#1E293B",
    linestyle: str = "-",
    linewidth: float = 1.15,
    title_size: float = 9.1,
    body_size: float = 8.0,
) -> None:
    """Draw a module sub-card with bold title, optional right badge, and 1-2 crisp body lines."""
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.055",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=4,
    )
    ax.add_patch(box)

    if len(body_lines) == 1:
        title_y = y + h * 0.69
        body_ys = [y + h * 0.27]
    else:
        title_y = y + h * 0.77
        body_ys = [y + h * 0.44, y + h * 0.18]

    ax.text(
        x + 0.085,
        title_y,
        title,
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        ha="left",
        va="center",
        zorder=5,
    )

    if badge is not None:
        b_text, b_bg, b_fg = badge
        draw_badge(ax, x + w - 0.065, title_y, b_text, b_bg, b_fg)

    for line, by in zip(body_lines, body_ys):
        ax.text(
            x + 0.085,
            by,
            line,
            fontsize=body_size,
            color=body_color,
            ha="left",
            va="center",
            zorder=5,
        )


def draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.45,
    linestyle: str = "-",
    mutation_scale: float = 11.0,
    zorder: int = 8,
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=0.52,head_width=0.32",
        color=color,
        linewidth=lw,
        linestyle=linestyle,
        mutation_scale=mutation_scale,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_pill_label(
    ax: plt.Axes,
    cx: float,
    cy: float,
    text: str,
    edgecolor: str,
    textcolor: str,
    facecolor: str = "#FFFFFF",
    fontsize: float = 7.6,
    rotation: float = 0.0,
    zorder: int = 10,
) -> None:
    ax.text(
        cx,
        cy,
        text,
        fontsize=fontsize,
        fontweight="bold",
        color=textcolor,
        ha="center",
        va="center",
        rotation=rotation,
        bbox={
            "boxstyle": "round,pad=0.22,rounding_size=0.18",
            "facecolor": facecolor,
            "edgecolor": edgecolor,
            "linewidth": 1.05,
        },
        zorder=zorder,
    )


def build_architecture_figure(out_png: Path, write_svg: bool = True) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "Helvetica"],
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
        }
    )

    # Exact full-page dimensions: 6.8 x 9.0 in @ 600 DPI = 4080 x 5400 px
    fig = plt.figure(figsize=(6.8, 9.0), dpi=600, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 6.8)
    ax.set_ylim(0.0, 9.0)
    ax.axis("off")

    # =========================================================================
    # TOP TITLE HEADER (y = 8.53 .. 8.95)
    # =========================================================================
    ax.text(
        0.10,
        8.83,
        "FormTwin-3D: Agentic Multi-Modal 3D Prototyping Pipeline",
        fontsize=12.1,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="center",
    )
    ax.text(
        0.10,
        8.61,
        "Open-Weight Pipeline · Multi-LLM Control · Dual-LoRA + IS-Net Matting · Closed-Loop 3D Audit",
        fontsize=8.0,
        color="#475569",
        ha="left",
        va="center",
    )
    draw_badge(
        ax,
        right_x=6.72,
        cy=8.82,
        text="Ablation: P0 → P3 & P3+",
        bg_color="#1E293B",
        fg_color="#FFFFFF",
        fontsize=7.7,
        pad_x=0.075,
        h=0.225,
    )

    # Column geometry (leaves 0.34 in left rail gutter & 0.38 in center gutter)
    LX, LW = 0.40, 2.98
    RX, RW = 3.76, 2.96
    L_IN_X, L_IN_W = LX + 0.09, LW - 0.18
    R_IN_X, R_IN_W = RX + 0.09, RW - 0.18
    L_CX = LX + LW / 2.0
    R_CX = RX + RW / 2.0

    # =========================================================================
    # STAGE 1 (TOP-LEFT): Prompt Refinement & Safety Gate (y = 5.14 .. 8.46)
    # =========================================================================
    draw_stage_card(
        ax,
        LX,
        5.14,
        LW,
        3.32,
        "STAGE 1 · Prompt Refinement & Safety Gate",
        header_color="#173F5F",
        tint_color="#F3F7FB",
        border_color="#173F5F",
    )

    s1_boxes = [
        # (y, h, title, body_lines, badge, fc, ec, tc, ls)
        (
            7.58,
            0.49,
            "Short User Prompt (3–12 words)",
            ['"wooden speaker" / "arthritis-friendly jar opener"'],
            None,
            "#FFFFFF",
            "#94A3B8",
            "#0F172A",
            "-",
        ),
        (
            6.98,
            0.49,
            "Physical-Safety Guardrail",
            ["Regex + LLM dual veto · 5/5 TPR · 0/13 FPR (<9 ms)"],
            ("SAFETY", "#B91C1C", "#FFFFFF"),
            "#FEF2F2",
            "#DC2626",
            "#7F1D1D",
            "-",
        ),
        (
            6.38,
            0.49,
            "Role A: Structural Engineer",
            ["Solid manifold massing, W:D:H ratio, flat stable base"],
            ("P1+", "#1D4ED8", "#FFFFFF"),
            "#FFFFFF",
            "#64748B",
            "#0F172A",
            "-",
        ),
        (
            5.79,
            0.48,
            "Role B: CMF & Safety Director",
            ["Strips shadows/clutter · matte PBR + ft3d_studio"],
            ("P1+", "#1D4ED8", "#FFFFFF"),
            "#FFFFFF",
            "#64748B",
            "#0F172A",
            "-",
        ),
        (
            5.21,
            0.47,
            "Prompt2Mesh-Qwen-LoRA",
            ["Qwen2.5-7B NF4 QLoRA (r=16, α=32) · 100% JSON"],
            ("LoRA-1", "#0F766E", "#FFFFFF"),
            "#ECFDF5",
            "#0F766E",
            "#064E3B",
            "-",
        ),
    ]
    for idx_b, (by, bh, title, lines, badge, fc, ec, tc, ls) in enumerate(s1_boxes):
        draw_module(
            ax,
            L_IN_X,
            by,
            L_IN_W,
            bh,
            title,
            lines,
            badge=badge,
            facecolor=fc,
            edgecolor=ec,
            title_color=tc,
            linestyle=ls,
            linewidth=1.3 if badge and badge[0] in ("SAFETY", "LoRA-1") else 1.05,
            title_size=8.85 if len(title) > 28 else 9.1,
            body_size=7.95,
        )
        if idx_b < len(s1_boxes) - 1:
            next_top = s1_boxes[idx_b + 1][0] + s1_boxes[idx_b + 1][1]
            draw_arrow(ax, (L_CX, by), (L_CX, next_top), color="#334155", lw=1.3, mutation_scale=9.5)

    # =========================================================================
    # STAGE 2 (TOP-RIGHT): Dual-LoRA 2D-to-3D (NVIDIA L4 / T4) (y = 5.14 .. 8.46)
    # =========================================================================
    draw_stage_card(
        ax,
        RX,
        5.14,
        RW,
        3.32,
        "STAGE 2 · Dual-LoRA 2D→3D (NVIDIA L4 / T4)",
        header_color="#0F6A5E",
        tint_color="#F2FAF8",
        border_color="#0F6A5E",
    )

    s2_boxes = [
        (
            7.58,
            0.49,
            "Nano Banana Visual Teacher",
            ["24 synthetic 1024px studio exemplars · RGB 254.6"],
            ("TEACHER", "#B45309", "#FFFFFF"),
            "#FFFBEB",
            "#D97706",
            "#78350F",
            "--",
        ),
        (
            6.56,
            0.66,
            "IndDesign-3DReady-SDXL-LoRA",
            [
                "SDXL-1.0 UNet r=16 (240 steps) · +46.1 RGB",
                "Foreground matte: RGB>226 (P0–P3) · IS-Net (P3+)",
            ],
            ("LoRA-2", "#0F766E", "#FFFFFF"),
            "#ECFDF5",
            "#0F766E",
            "#064E3B",
            "-",
        ),
        (
            5.89,
            0.52,
            "Hunyuan3D-2.1 Shape DiT",
            ["Flow-matching 3D DiT · Octree 384/512 → shape.glb"],
            ("SHAPE", "#0369A1", "#FFFFFF"),
            "#FFFFFF",
            "#64748B",
            "#0F172A",
            "-",
        ),
        (
            5.22,
            0.52,
            "Hunyuan3D-2.1 PBR Paint",
            ["6-view albedo/metallic/rough · 40k mesh_raw.glb"],
            ("PBR TEX", "#0369A1", "#FFFFFF"),
            "#FFFFFF",
            "#64748B",
            "#0F172A",
            "-",
        ),
    ]
    for idx_b, (by, bh, title, lines, badge, fc, ec, tc, ls) in enumerate(s2_boxes):
        draw_module(
            ax,
            R_IN_X,
            by,
            R_IN_W,
            bh,
            title,
            lines,
            badge=badge,
            facecolor=fc,
            edgecolor=ec,
            title_color=tc,
            linestyle=ls,
            linewidth=1.35 if badge and badge[0] in ("TEACHER", "LoRA-2") else 1.05,
            title_size=8.85 if len(title) > 25 else 9.1,
            body_size=7.95,
        )
        if idx_b == 0:
            # Teacher -> SDXL LoRA with [LoRA Distill] pill
            next_top = s2_boxes[1][0] + s2_boxes[1][1]
            draw_arrow(
                ax,
                (R_CX, by),
                (R_CX, next_top),
                color="#B45309",
                lw=1.4,
                linestyle="--",
                mutation_scale=10.5,
            )
            draw_pill_label(
                ax,
                R_CX + 0.62,
                (by + next_top) / 2.0,
                "LoRA Distill",
                edgecolor="#D97706",
                textcolor="#92400E",
                facecolor="#FFFBEB",
                fontsize=7.3,
            )
        elif idx_b < len(s2_boxes) - 1:
            next_top = s2_boxes[idx_b + 1][0] + s2_boxes[idx_b + 1][1]
            draw_arrow(ax, (R_CX, by), (R_CX, next_top), color="#0F6A5E", lw=1.35, mutation_scale=10.0)

    # =========================================================================
    # STAGE 3 (BOTTOM-RIGHT): Closed-Loop 3D Audit & Repair (y = 1.56 .. 4.86)
    # =========================================================================
    draw_stage_card(
        ax,
        RX,
        1.56,
        RW,
        3.30,
        "STAGE 3 · Closed-Loop 3D Audit & Repair",
        header_color="#B44B1A",
        tint_color="#FDF7F3",
        border_color="#B44B1A",
    )

    draw_module(
        ax,
        R_IN_X,
        3.88,
        R_IN_W,
        0.59,
        "Geometry Audit & UV-Safe Repair",
        [
            "trimesh watertight, NM edges, Euler χ, CoM base",
            "UV-safe short-edge fix → watertight .glb & .stl",
        ],
        badge=("GEOM", "#B44B1A", "#FFFFFF"),
        facecolor="#FFFFFF",
        edgecolor="#C2410C",
        title_color="#0F172A",
        linewidth=1.15,
        title_size=8.8,
        body_size=7.8,
    )
    draw_arrow(ax, (R_CX, 3.88), (R_CX, 3.76), color="#B44B1A", lw=1.35, mutation_scale=9.5)

    draw_module(
        ax,
        R_IN_X,
        3.30,
        R_IN_W,
        0.46,
        "Headless 6-View & Turntable",
        ["Ortho Front/Back/L/R/Top/Bottom + wireframe + GIF"],
        badge=("RENDER", "#475569", "#FFFFFF"),
        facecolor="#FFFFFF",
        edgecolor="#94A3B8",
        title_color="#0F172A",
        linewidth=1.05,
        title_size=8.9,
        body_size=7.85,
    )
    draw_arrow(ax, (R_CX, 3.30), (R_CX, 3.18), color="#B44B1A", lw=1.35, mutation_scale=9.5)

    draw_module(
        ax,
        R_IN_X,
        2.59,
        R_IN_W,
        0.59,
        "Role C: 6-View VLM & CLIP",
        [
            "Qwen2.5-VL-7B (1–5): back_collapse, shadow, holes",
            "CLIP-ViT-L/14: multiview & front–back cosine",
        ],
        badge=("VLM+CLIP", "#9A3412", "#FFFFFF"),
        facecolor="#FFFFFF",
        edgecolor="#C2410C",
        title_color="#0F172A",
        linewidth=1.15,
        title_size=8.9,
        body_size=7.85,
    )
    draw_arrow(ax, (R_CX, 2.59), (R_CX, 2.47), color="#B44B1A", lw=1.35, mutation_scale=9.5)

    # Crisp Orange Diamond: Audit Pass Gate (P3)
    d_cx, d_cy = R_CX, 2.05
    d_hw, d_hh = 1.28, 0.42
    diamond = Polygon(
        [
            (d_cx, d_cy + d_hh),
            (d_cx + d_hw, d_cy),
            (d_cx, d_cy - d_hh),
            (d_cx - d_hw, d_cy),
        ],
        closed=True,
        facecolor="#FFF7ED",
        edgecolor="#C2410C",
        linewidth=1.65,
        zorder=5,
    )
    ax.add_patch(diamond)
    ax.text(
        d_cx,
        d_cy + 0.135,
        "Audit Pass Gate (P3/P3+)",
        fontsize=8.6,
        fontweight="bold",
        color="#9A3412",
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        d_cx,
        d_cy - 0.035,
        "VLM ≥ 3.8 & Back ≥ 3.5",
        fontsize=7.95,
        fontweight="bold",
        color="#1E293B",
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        d_cx,
        d_cy - 0.19,
        "Watertight · Stable",
        fontsize=7.75,
        color="#475569",
        ha="center",
        va="center",
        zorder=6,
    )

    # =========================================================================
    # STAGE 4 (BOTTOM-LEFT): Live Demo & Verified Archive (y = 1.56 .. 4.86)
    # =========================================================================
    draw_stage_card(
        ax,
        LX,
        1.56,
        LW,
        3.30,
        "STAGE 4 · Live Demo & Verified Archive",
        header_color="#263749",
        tint_color="#F5F7FA",
        border_color="#263749",
    )

    # Bottom entry card (aligned horizontally with Diamond cy = 2.05!)
    draw_module(
        ax,
        L_IN_X,
        1.73,
        L_IN_W,
        0.64,
        "Verified Deliverables",
        [
            "UV-restored .glb · printable .stl · 6-view JSON",
            "JSON Schema contracts · 120 mm FDM digital audit",
        ],
        badge=("EXPORT", "#15803D", "#FFFFFF"),
        facecolor="#ECFDF5",
        edgecolor="#15803D",
        title_color="#14532D",
        linewidth=1.45,
        title_size=9.2,
        body_size=7.9,
    )
    draw_arrow(ax, (L_CX, 2.37), (L_CX, 2.52), color="#15803D", lw=1.4, mutation_scale=10.0)

    draw_module(
        ax,
        L_IN_X,
        2.52,
        L_IN_W,
        0.64,
        "61-Record Benchmark (48 + 13)",
        [
            "48 core (P0–P3, 5 RT, 3 OOD) + 13 P3+/OOD+",
            "56 generated meshes evaluated in blind style judge",
        ],
        badge=("BENCH", "#334155", "#FFFFFF"),
        facecolor="#FFFFFF",
        edgecolor="#64748B",
        title_color="#0F172A",
        linewidth=1.1,
        title_size=8.8,
        body_size=7.75,
    )
    draw_arrow(ax, (L_CX, 3.16), (L_CX, 3.31), color="#263749", lw=1.35, mutation_scale=9.5)

    draw_module(
        ax,
        L_IN_X,
        3.31,
        L_IN_W,
        0.51,
        "WebGL Gallery & 1080p Film",
        ["docs/ <model-viewer> (CDN) · silent 24fps reel"],
        badge=("GALLERY", "#334155", "#FFFFFF"),
        facecolor="#FFFFFF",
        edgecolor="#64748B",
        title_color="#0F172A",
        linewidth=1.05,
        title_size=8.8,
        body_size=7.85,
    )
    draw_arrow(ax, (L_CX, 3.82), (L_CX, 3.96), color="#263749", lw=1.35, mutation_scale=9.5)

    draw_module(
        ax,
        L_IN_X,
        3.96,
        L_IN_W,
        0.51,
        "Gradio 5+ Live Studio",
        ["Interactive Model3D orbit · P0–P3+ · live safety"],
        badge=("LIVE UI", "#1E40AF", "#FFFFFF"),
        facecolor="#FFFFFF",
        edgecolor="#64748B",
        title_color="#0F172A",
        linewidth=1.05,
        title_size=9.0,
        body_size=7.9,
    )

    # =========================================================================
    # ROLE D CLOSED-LOOP SELF-CORRECTION REWRITER BUS (y = 0.42 .. 1.16)
    # =========================================================================
    rd_x, rd_y, rd_w, rd_h = 0.40, 0.42, 6.32, 0.74
    rd_box = FancyBboxPatch(
        (rd_x, rd_y),
        rd_w,
        rd_h,
        boxstyle="round,pad=0.0,rounding_size=0.07",
        facecolor="#FFF7ED",
        edgecolor="#C2410C",
        linewidth=1.6,
        linestyle="--",
        zorder=4,
    )
    ax.add_patch(rd_box)
    ax.text(
        rd_x + 0.12,
        rd_y + rd_h - 0.17,
        "Role D: Closed-Loop Self-Correction Rewriter (P3 / P3+ Conditional Retry)",
        fontsize=9.3,
        fontweight="bold",
        color="#9A3412",
        ha="left",
        va="center",
        zorder=5,
    )
    draw_badge(
        ax,
        right_x=rd_x + rd_w - 0.10,
        cy=rd_y + rd_h - 0.17,
        text="ITER ≤ 2",
        bg_color="#C2410C",
        fg_color="#FFFFFF",
        fontsize=7.8,
        pad_x=0.06,
        h=0.185,
    )
    ax.text(
        rd_x + 0.12,
        rd_y + 0.34,
        "Maps VLM & mesh defects (back_collapse, non-manifold slits, shadows) → targeted prompt & negative rewrites",
        fontsize=7.95,
        color="#1E293B",
        ha="left",
        va="center",
        zorder=5,
    )
    ax.text(
        rd_x + 0.12,
        rd_y + 0.14,
        "Elevates Octree 384 → 512, steps RNG seed, and routes Iter-2 spec.json back to Stage 1 (max 2 iterations)",
        fontsize=7.95,
        color="#334155",
        ha="left",
        va="center",
        zorder=5,
    )

    # =========================================================================
    # INTER-STAGE CONNECTORS (ZERO CROSSINGS, CLEAN GUTTERS)
    # =========================================================================
    # 1. Stage 1 (Qwen-LoRA) -> Stage 2 (SDXL-LoRA) via center gutter x = 3.57
    gx = 3.57
    y_qwen = 5.21 + 0.47 / 2.0  # 5.445
    y_sdxl = 6.56 + 0.66 / 2.0  # 6.890
    ax.plot(
        [L_IN_X + L_IN_W, gx, gx],
        [y_qwen, y_qwen, y_sdxl],
        color="#173F5F",
        linewidth=1.85,
        solid_joinstyle="round",
        zorder=8,
    )
    draw_arrow(ax, (gx, y_sdxl), (R_IN_X, y_sdxl), color="#173F5F", lw=1.85, mutation_scale=12.0)
    draw_pill_label(
        ax,
        gx,
        (y_qwen + y_sdxl) / 2.0,
        "spec.json",
        edgecolor="#173F5F",
        textcolor="#173F5F",
        facecolor="#FFFFFF",
        fontsize=7.7,
        rotation=90,
    )

    # 2. Stage 2 (PBR Paint) -> Stage 3 (Geometry Audit) via vertical gap y = 4.86..5.14
    draw_arrow(ax, (R_CX, 5.14), (R_CX, 4.86), color="#0F6A5E", lw=2.0, mutation_scale=12.5)
    draw_pill_label(
        ax,
        R_CX + 0.72,
        5.00,
        "mesh_raw.glb",
        edgecolor="#0F6A5E",
        textcolor="#065F46",
        facecolor="#ECFDF5",
        fontsize=7.8,
    )

    # 3. Stage 3 (Audit Pass Gate Diamond left vertex) -> Stage 4 (Verified Deliverables)
    draw_arrow(
        ax,
        (d_cx - d_hw, d_cy),
        (L_IN_X + L_IN_W, d_cy),
        color="#15803D",
        lw=2.15,
        mutation_scale=13.0,
        zorder=9,
    )
    draw_pill_label(
        ax,
        gx,
        d_cy + 0.21,
        "PASS",
        edgecolor="#15803D",
        textcolor="#14532D",
        facecolor="#ECFDF5",
        fontsize=7.5,
    )
    ax.text(
        gx,
        d_cy - 0.16,
        ".glb/.stl",
        fontsize=6.9,
        fontweight="bold",
        color="#15803D",
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.10", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.92},
        zorder=10,
    )

    # 4. Stage 3 (Diamond bottom vertex) -> Role D (dashed orange FAIL branch)
    draw_arrow(
        ax,
        (d_cx, d_cy - d_hh),
        (d_cx, rd_y + rd_h),
        color="#C2410C",
        lw=1.85,
        linestyle="--",
        mutation_scale=12.5,
        zorder=9,
    )
    draw_pill_label(
        ax,
        d_cx + 0.74,
        (d_cy - d_hh + rd_y + rd_h) / 2.0 - 0.02,
        "FAIL (iter < 2)",
        edgecolor="#C2410C",
        textcolor="#9A3412",
        facecolor="#FFF7ED",
        fontsize=7.8,
    )

    # 5. Role D (left side) -> Outer-left rail x = 0.18 -> Stage 1 (Qwen-LoRA)
    rail_x = 0.18
    y_rd_mid = rd_y + rd_h / 2.0  # 0.79
    y_reentry = y_qwen  # 5.445 (enters Qwen-LoRA directly)
    ax.plot(
        [rd_x, rail_x, rail_x],
        [y_rd_mid, y_rd_mid, y_reentry],
        color="#C2410C",
        linewidth=1.9,
        linestyle="--",
        solid_joinstyle="round",
        zorder=8,
    )
    draw_arrow(
        ax,
        (rail_x, y_reentry),
        (L_IN_X, y_reentry),
        color="#C2410C",
        lw=1.9,
        linestyle="--",
        mutation_scale=12.5,
        zorder=9,
    )
    draw_pill_label(
        ax,
        rail_x,
        3.22,
        "Iter-2 spec.json (P3 / P3+ Loop)",
        edgecolor="#C2410C",
        textcolor="#9A3412",
        facecolor="#FFF7ED",
        fontsize=7.7,
        rotation=90,
    )

    # =========================================================================
    # BOTTOM LEGEND STRIP (y = 0.06 .. 0.34)
    # =========================================================================
    leg_box = FancyBboxPatch(
        (0.10, 0.06),
        6.62,
        0.28,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=1.0,
        zorder=2,
    )
    ax.add_patch(leg_box)

    legend_items = [
        ("Safety Guardrail", "#FEF2F2", "#DC2626", "-"),
        ("GPU Fine-Tuned LoRA", "#ECFDF5", "#0F766E", "-"),
        ("24 Synthetic Imgs", "#FFFBEB", "#D97706", "--"),
        ("Closed-Loop Retry (P3)", "#FFF7ED", "#C2410C", "--"),
        ("Verified Export", "#ECFDF5", "#15803D", "-"),
    ]
    xs = [0.20, 1.32, 2.74, 4.24, 5.72]
    for (lbl, fc, ec, ls), lx in zip(legend_items, xs):
        sw = FancyBboxPatch(
            (lx, 0.145),
            0.15,
            0.11,
            boxstyle="round,pad=0.0,rounding_size=0.025",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.25,
            linestyle=ls,
            zorder=3,
        )
        ax.add_patch(sw)
        ax.text(
            lx + 0.19,
            0.20,
            lbl,
            fontsize=7.25,
            fontweight="bold",
            color="#334155",
            ha="left",
            va="center",
            zorder=3,
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=600, facecolor="#FFFFFF")
    if write_svg:
        fig.savefig(out_png.with_suffix(".svg"), facecolor="#FFFFFF")
    plt.close(fig)
    print(f"[fig1] Saved full-page 600-DPI diagram: {out_png} ({out_png.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate full-page 600-DPI FormTwin-3D Architecture Diagram.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PNG)
    parser.add_argument("--no-svg", action="store_true")
    args = parser.parse_args()
    build_architecture_figure(args.out, write_svg=not args.no_svg)


if __name__ == "__main__":
    main()
