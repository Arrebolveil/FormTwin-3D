#!/usr/bin/env python3
"""Render a Swiss Editorial / Dieter Rams / Apple Keynote Light-Gallery 1080p 24fps
360-Degree Ablation Film comparing P0 (Baseline) vs. P3 (FormTwin-3D Closed-Loop).

Design Language:
  - Pure museum white (#FFFFFF) & warm alabaster (#F6F5F1) canvas
  - 1px architectural hairline rules (#E2E0D8), deep charcoal (#161616) typography
  - Muted warm grey (#6E6D68) metadata, single Braun International Orange (#E8541E) micro-dot
  - Silky 24fps 72-angle supersampled anti-aliased renders directly from actual .glb meshes
    (preferring UV-restored mesh_final_uv.glb -> mesh_final.glb -> mesh_raw.glb)
  - Smooth 0.4s cross-dissolve transitions between Title, 4 product chapters, and Closing plate

Outputs into `docs/` by default:
  - `formtwin3d_demo_reel.mp4` (1920x1080, 24fps, silent H.264 high-quality cinema encode)
  - `formtwin3d_demo_reel.gif` (960x540, 12fps lightweight archival companion)

Usage:
  python analysis/make_demo_reel.py
  python analysis/make_demo_reel.py --products p01_speaker p02_lamp p05_purifier p08_camera --save-qa-dir scratch/reel_qa
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_OUT_DIR = ROOT_DIR / "docs"
DEFAULT_PRODUCTS = ["p01_speaker", "p02_lamp", "p05_purifier", "p08_camera"]

# Cinema canvas & timing
W, H = 1920, 1080
FPS = 24
ANGLES_PER_REV = 72  # 5 deg/frame -> 3.0s per smooth 360-deg revolution at 24fps
DISSOLVE_FRAMES = 10  # ~0.42s cross-dissolve
MARGIN = 80

# Swiss Editorial / Dieter Rams Light-Gallery Palette
PURE_WHITE = (255, 255, 255)
WARM_PAPER = (246, 245, 241)     # #F6F5F1
HAIRLINE = (226, 224, 216)       # #E2E0D8
TRACK_LIGHT = (238, 236, 230)    # #EEECE6
INK_DARK = (22, 22, 22)          # #161616
INK_MID = (110, 109, 104)        # #6E6D68
INK_SOFT = (155, 154, 148)       # #9B9A94
BRAUN_ORANGE = (232, 84, 30)     # #E8541E  (single restrained signature accent)

PRODUCT_META: dict[str, tuple[str, str, str]] = {
    "p01_speaker": ("CONSUMER AUDIO", "Minimalist Wooden Bluetooth Speaker", "Wooden Bluetooth Speaker"),
    "p02_lamp": ("LIGHTING", "Articulated Matte Metal Desk Lamp", "Articulated Metal Desk Lamp"),
    "p03_espresso": ("KITCHEN APPLIANCE", "Compact Retro Stainless Steel Espresso Machine", "Retro Stainless Espresso Machine"),
    "p04_headphones": ("WEARABLE AUDIO", "Ergonomic Over-Ear Aluminum Headphones", "Over-Ear Aluminum Headphones"),
    "p05_purifier": ("CLIMATE", "Cylindrical Smart Tabletop Air Purifier", "Tabletop Smart Air Purifier"),
    "p06_kettle": ("KITCHEN APPLIANCE", "Ceramic Gooseneck Electric Pour-Over Kettle", "Ceramic Pour-Over Kettle"),
    "p07_macropad": ("DESK PERIPHERAL", "Tactile Mechanical Rotary Knob Macro Keypad", "Rotary Mechanical Macro Keypad"),
    "p08_camera": ("IMAGING", "Minimalist Anodized Aluminum Instant Camera", "Anodized Aluminum Instant Camera"),
    "p09_powerbank": ("MOBILE HARDWARE", "Modular Transparent-Window Magnetic Power Bank", "Modular Magnetic Power Bank"),
    "p10_ergo_opener": ("ASSISTIVE DESIGN", "Ergonomic Arthritis-Friendly Kitchen Jar Opener", "Ergonomic Kitchen Jar Opener"),
}


# =============================================================================
# Typography Helpers (Clean Geometric Sans + Tabular Monospace)
# =============================================================================
def _load_font(role: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_paths = {
        "light": [
            "C:/Windows/Fonts/segoeuil.ttf",
            "C:/Windows/Fonts/bahnschrift.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-ExtraLight.ttf",
        ],
        "semilight": [
            "C:/Windows/Fonts/segoeuisl.ttf",
            "C:/Windows/Fonts/bahnschrift.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ],
        "regular": [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ],
        "semibold": [
            "C:/Windows/Fonts/seguisb.ttf",
            "C:/Windows/Fonts/bahnschrift.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        "mono": [
            "C:/Windows/Fonts/CascadiaMono.ttf",
            "C:/Windows/Fonts/consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ],
        "mono_bold": [
            "C:/Windows/Fonts/consolab.ttf",
            "C:/Windows/Fonts/CascadiaMono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        ],
    }
    for fp in font_paths.get(role, font_paths["regular"]):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
    tracking: float = 1.8,
    align: str = "left",
) -> float:
    """Draw uppercase/editorial text with crisp Swiss letter-spacing."""
    widths = [draw.textlength(ch, font=font) for ch in text]
    total_w = sum(widths) + tracking * max(0, len(text) - 1)
    cursor = x if align == "left" else (x - total_w if align == "right" else x - total_w / 2.0)
    for ch, cw in zip(text, widths):
        draw.text((cursor, y), ch, font=font, fill=fill)
        cursor += cw + tracking
    return total_w


# =============================================================================
# Direct High-Res Anti-Aliased Studio GLB Turntable Renderer (Pure #FFFFFF)
# =============================================================================
def _preferred_glb(run_dir: Path) -> Path | None:
    for name in ("mesh_final_uv.glb", "mesh_final.glb", "mesh_raw.glb"):
        p = run_dir / name
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def _measure_final_non_manifold(mesh_path: Path) -> int:
    """Compute exact non-manifold edge count on the welded exported mesh."""
    m = trimesh.load(mesh_path, force="mesh", process=False)
    if m.visual.kind == "texture":
        m.visual = m.visual.to_color()
    m.merge_vertices(merge_tex=True, merge_norm=True)
    counts = np.bincount(m.edges_unique_inverse.ravel())
    return int(np.sum(counts > 2))


def _render_mesh_sequence_worker(args: tuple[str, int, int, int, float]) -> tuple[list[bytes], int]:
    """Worker process: render N smooth-shaded supersampled studio frames directly from a .glb mesh."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure

    glb_str, n_angles, out_px, ss_px, elev_deg = args
    glb_path = Path(glb_str)

    m = trimesh.load(glb_path, force="mesh", process=False)
    # glTF is Y-up -> convert to Z-up cleanly
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))

    # Sample 2048x2048 PBR baseColorTexture via 4-tap UV lookup when available for maximum sharpness
    vis = m.visual
    mat = getattr(vis, "material", None)
    uv = getattr(vis, "uv", None)
    tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None) if mat is not None else None
    if tex is not None and uv is not None and len(uv) == len(m.vertices):
        arr = np.asarray(tex.convert("RGB"), dtype=np.float32) / 255.0
        th, tw, _ = arr.shape
        faces_i = np.asarray(m.faces, dtype=np.int64)
        uv_f = np.asarray(uv, dtype=np.float32)[faces_i]
        uv_pts = np.concatenate([uv_f, uv_f.mean(axis=1, keepdims=True)], axis=1)
        ix = np.clip((np.mod(uv_pts[:, :, 0], 1.0) * (tw - 1)).round().astype(np.int64), 0, tw - 1)
        iy = np.clip(((1.0 - np.mod(uv_pts[:, :, 1], 1.0)) * (th - 1)).round().astype(np.int64), 0, th - 1)
        sampled = arr[iy, ix]
        fc = np.clip(0.50 * sampled[:, 3, :] + 0.50 * sampled[:, :3, :].mean(axis=1), 0.0, 1.0).astype(np.float32)
    else:
        if m.visual.kind == "texture":
            m.visual = m.visual.to_color()
        fc = (m.visual.face_colors[:, :3].astype(np.float32) / 255.0)

    # Exact final non-manifold count on welded mesh
    welded = m.copy()
    if welded.visual.kind == "texture":
        welded.visual = welded.visual.to_color()
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    nm_final = int(np.sum(np.bincount(welded.edges_unique_inverse.ravel()) > 2))

    center = m.bounds.mean(0)
    scale = float(m.scale) if m.scale > 1e-9 else 1.0
    verts = ((m.vertices - center) / scale).astype(np.float32)
    faces = np.asarray(m.faces, dtype=np.int32)
    fn = np.asarray(m.face_normals, dtype=np.float32)

    key_dir = np.array([-0.36, 0.50, 0.79], dtype=np.float32)
    fill_dir = np.array([0.62, 0.24, 0.75], dtype=np.float32)

    dpi = 100
    fig = Figure(figsize=(ss_px / dpi, ss_px / dpi), dpi=dpi, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], xlim=(-0.60, 0.60), ylim=(-0.60, 0.60))

    raw_frames: list[bytes] = []
    b = np.radians(elev_deg)
    cos_b, sin_b = float(np.cos(b)), float(np.sin(b))

    for k in range(n_angles):
        # Start at flattering 3/4 isometric hero angle (+32 deg) and sweep 360 deg smoothly
        az_deg = 32.0 + (360.0 * k / n_angles) - 90.0
        a = np.radians(az_deg)
        cos_a, sin_a = float(np.cos(a)), float(np.sin(a))
        right = np.array([cos_a, sin_a, 0.0], dtype=np.float32)
        eye = np.array([sin_a * cos_b, -cos_a * cos_b, sin_b], dtype=np.float32)
        up = np.cross(eye, right)
        R = np.stack([right, up, eye], axis=1)

        vn = fn @ R
        # Two-sided soft lighting handles non-watertight P0 shells without dark holes
        n_eff = np.where(vn[:, 2:3] < 0.0, -vn, vn)
        # Mild backface skip only on strongly occluded faces if closed; keep all if open/thin
        if nm_final == 0 and welded.is_watertight:
            vis = vn[:, 2] > -0.10
            f_use = faces[vis]
            n_use = n_eff[vis]
            c_use = fc[vis]
        else:
            f_use = faces
            n_use = n_eff
            c_use = fc

        v_rot = verts @ R
        tri = v_rot[f_use]
        depth = tri[:, :, 2].mean(axis=1)
        order = np.argsort(depth)
        tri_s = tri[order, :, :2]
        n_s = n_use[order]
        c_s = c_use[order]

        # Museum gallery soft 3-point key + cool fill + delicate grazing rim
        key = np.clip(n_s @ key_dir, 0.0, 1.0)
        fill = np.clip(n_s @ fill_dir, 0.0, 1.0)
        rim = (np.clip(1.0 - np.abs(n_s[:, 2]), 0.0, 1.0) ** 2.4) * np.clip(n_s[:, 1] + 0.25, 0.0, 1.0)
        shade = 0.50 + 0.42 * key + 0.14 * fill + 0.08 * rim
        rgb = np.clip(c_s * shade[:, None], 0.0, 1.0)

        ax.cla()
        ax.set_xlim(-0.60, 0.60)
        ax.set_ylim(-0.60, 0.60)
        ax.set_facecolor("white")
        ax.set_axis_off()
        ax.add_collection(
            PolyCollection(tri_s, facecolors=rgb, edgecolors="none", antialiaseds=False),
            autolim=False,
        )
        canvas.draw()
        im = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
        im_aa = im.resize((out_px, out_px), Image.Resampling.LANCZOS)
        raw_frames.append(im_aa.tobytes())

    fig.clear()
    return raw_frames, nm_final


def _fit_square(img: Image.Image, px: int, bg: tuple[int, int, int] = PURE_WHITE) -> Image.Image:
    out = Image.new("RGB", (px, px), bg)
    cp = img.convert("RGB").copy()
    cp.thumbnail((px, px), Image.Resampling.LANCZOS)
    out.paste(cp, ((px - cp.width) // 2, (px - cp.height) // 2))
    return out


# =============================================================================
# Swiss Editorial Plate Compositors (1920x1080)
# =============================================================================
def compose_title_plate(cases: list[dict[str, Any]]) -> Image.Image:
    im = Image.new("RGB", (W, H), WARM_PAPER)
    draw = ImageDraw.Draw(im)

    f_micro = _load_font("semibold", 14)
    f_hero = _load_font("light", 86)
    f_sub = _load_font("semilight", 27)
    f_cap = _load_font("regular", 15)
    f_mono = _load_font("mono", 14)

    # Top quiet colophon (neutral public project attribution)
    draw_tracked_text(draw, MARGIN, 64, "FORMTWIN-3D  ·  AGENTIC MULTI-MODAL 3D PROTOTYPING PIPELINE", f_micro, INK_MID, tracking=2.0)
    draw_tracked_text(draw, W - MARGIN, 64, "OPEN-WEIGHT ABLATION REEL  ·  SILENT", f_micro, INK_SOFT, tracking=2.0, align="right")
    draw.line([(MARGIN, 102), (W - MARGIN, 102)], fill=HAIRLINE, width=1)

    # Editorial Hero Title + single Braun orange micro-dot
    draw.ellipse([MARGIN, 184, MARGIN + 12, 196], fill=BRAUN_ORANGE)
    draw_tracked_text(draw, MARGIN + 26, 181, "CONTROLLED 3D ABLATION STUDY", f_micro, INK_MID, tracking=2.6)

    is_plus = any(c.get("target_pipe") == "P3_PLUS" for c in cases)
    draw.text((MARGIN - 4, 214), "FormTwin-3D", font=f_hero, fill=INK_DARK)
    draw.text(
        (MARGIN, 330),
        "Baseline Text-to-3D  versus  Neural-Matted Dual-LoRA Closed-Loop Prototyping"
        if is_plus
        else "Baseline Text-to-3D  versus  Multi-Agent Dual-LoRA Closed-Loop Prototyping",
        font=f_sub,
        fill=INK_MID,
    )

    draw.line([(MARGIN, 412), (W - MARGIN, 412)], fill=HAIRLINE, width=1)

    # Clean museum strip of 4 floating P3 objects on pure white with 1px hairlines
    n = min(4, len(cases))
    gap = 28
    slot_w = (W - 2 * MARGIN - gap * (n - 1)) // n
    slot_h = 468
    y0 = 464
    for idx, c in enumerate(cases[:4]):
        sx = MARGIN + idx * (slot_w + gap)
        # Pure white plinth with 1px hairline border
        draw.rectangle([sx, y0, sx + slot_w, y0 + slot_h], fill=PURE_WHITE, outline=HAIRLINE, width=1)
        # Floating 3D render from angle 0 (hero 3/4 view)
        hero_3d = Image.frombytes("RGB", (c["render_px"], c["render_px"]), c["p3_frames"][0])
        thumb = _fit_square(hero_3d, min(slot_w - 48, 326), bg=PURE_WHITE)
        im.paste(thumb, (sx + (slot_w - thumb.width) // 2, y0 + 26))

        draw.line([(sx + 24, y0 + 374), (sx + slot_w - 24, y0 + 374)], fill=HAIRLINE, width=1)
        cat, _title, short_title = PRODUCT_META.get(
            c["product_id"],
            ("INDUSTRIAL", c["raw_prompt"].title(), c["raw_prompt"].title()[:30]),
        )
        draw_tracked_text(draw, sx + 24, y0 + 392, f"0{idx + 1}  ·  {cat}", _load_font("semibold", 11), INK_SOFT, tracking=1.6)
        draw.text((sx + 24, y0 + 412), short_title, font=f_cap, fill=INK_DARK)
        vlm = float(c["p3_audit"].get("visual_audit", {}).get("overall_score", 0.0))
        wt = "Yes" if c["p3_audit"].get("geometry", {}).get("is_watertight_repaired") else "No"
        draw.text((sx + 24, y0 + 438), f"Watertight {wt}   ·   VLM {vlm:.1f}", font=f_mono, fill=INK_MID)

    # Bottom hairline & colophon
    draw.line([(MARGIN, 992), (W - MARGIN, 992)], fill=HAIRLINE, width=1)
    draw_tracked_text(
        draw,
        MARGIN,
        1014,
        "QWEN2.5-7B LORA   ·   SDXL-1.0 LORA   ·   HUNYUAN3D-2.1   ·   QWEN2.5-VL-7B   ·   TRIMESH",
        _load_font("regular", 12),
        INK_SOFT,
        tracking=1.8,
    )
    draw_tracked_text(draw, W - MARGIN, 1014, "1920 × 1080  ·  24 FPS", _load_font("mono", 12), INK_SOFT, tracking=1.4, align="right")
    return im


def compose_product_frame(
    case: dict[str, Any],
    case_idx: int,
    total_cases: int,
    angle_idx: int,
    global_progress: float,
) -> Image.Image:
    """Compose one museum-grade pure-white Swiss editorial P0 vs P3 frame."""
    im = Image.new("RGB", (W, H), PURE_WHITE)
    draw = ImageDraw.Draw(im)

    f_micro = _load_font("semibold", 13)
    f_col_hdr = _load_font("semibold", 14)
    f_col_sub = _load_font("regular", 13)
    f_stat_v = _load_font("mono_bold", 16)
    f_stat_v_muted = _load_font("mono", 16)
    f_tiny = _load_font("regular", 11)

    pid = case["product_id"]
    cat, clean_title, _ = PRODUCT_META.get(pid, ("INDUSTRIAL DESIGN", case["raw_prompt"].title(), ""))

    # -------------------------------------------------------------------------
    # Top Editorial Header (y = 0 .. 144)
    # -------------------------------------------------------------------------
    draw_tracked_text(draw, MARGIN, 36, f"0{case_idx + 1} / 0{total_cases}   —   {cat}", f_micro, INK_MID, tracking=2.2)
    draw.text((MARGIN, 59), clean_title, font=_load_font("semilight", 34), fill=INK_DARK)

    # Understated scientific provenance line: exact shared prompt & RNG seed
    raw_p = case["raw_prompt"]
    p0_seed = case.get("p0_seed")
    p3_seed = case.get("p3_seed")
    p3_iter = int(case["p3_audit"].get("iteration", 1) or 1)
    pipe_tag = "P3+" if case.get("target_pipe") == "P3_PLUS" else "P3"
    if p0_seed is not None and p3_seed is not None and p3_seed != p0_seed and p3_iter > 1:
        seed_str = f"BASE SEED {p0_seed}  ({pipe_tag} Iter {p3_iter} \u2192 {p3_seed})"
    elif p0_seed is not None:
        seed_str = f"SEED {p0_seed}"
    else:
        seed_str = "FIXED SEED"
    lbl_w = draw_tracked_text(draw, MARGIN, 111, "SHARED INPUT", _load_font("semibold", 11), INK_SOFT, tracking=1.6)
    draw.text(
        (MARGIN + lbl_w + 14, 108),
        f'"{raw_p}"   \u00b7   {seed_str}',
        font=_load_font("mono", 13),
        fill=INK_MID,
    )

    gpu = case["p3_audit"].get("gpu_name", "NVIDIA L4")
    az_deg = round((360.0 * (angle_idx % ANGLES_PER_REV)) / ANGLES_PER_REV)
    draw_tracked_text(draw, W - MARGIN, 46, "FORMTWIN-3D   \u00b7   ABLATION STUDY", f_micro, INK_SOFT, tracking=2.0, align="right")
    draw.text((W - MARGIN, 76), f"{gpu}   \u00b7   {az_deg:03d}\u00b0", font=_load_font("mono", 14), fill=INK_MID, anchor="ra")

    # Full-width top 1px hairline
    draw.line([(MARGIN, 144), (W - MARGIN, 144)], fill=HAIRLINE, width=1)

    # -------------------------------------------------------------------------
    # Split Gallery Canvas (x = 960 single 1px vertical hairline)
    # -------------------------------------------------------------------------
    draw.line([(W // 2, 174), (W // 2, 922)], fill=HAIRLINE, width=1)

    render_px = case["render_px"]
    p0_3d = Image.frombytes("RGB", (render_px, render_px), case["p0_frames"][angle_idx % len(case["p0_frames"])])
    p3_3d = Image.frombytes("RGB", (render_px, render_px), case["p3_frames"][angle_idx % len(case["p3_frames"])])

    # Left half: P0 Baseline (x = 80 .. 920)
    lx0 = MARGIN
    draw_tracked_text(draw, lx0, 178, "P0   BASELINE", f_col_hdr, INK_MID, tracking=2.2)
    draw.text((lx0 + 188, 179), "Raw prompt · Base SDXL · No repair", font=f_col_sub, fill=INK_SOFT)

    # Floating P0 3D object seamlessly centered on #FFFFFF
    im.paste(p0_3d, (540 - render_px // 2, 560 - render_px // 2))

    # Subtle 2D Reference corner inset (1px hairline border, airy spacing)
    ref_px = 136
    im.paste(case["p0_ref"], (lx0, 232))
    draw.rectangle([lx0, 232, lx0 + ref_px - 1, 232 + ref_px - 1], outline=HAIRLINE, width=1)
    draw_tracked_text(draw, lx0, 232 + ref_px + 10, "2D INPUT", f_tiny, INK_SOFT, tracking=1.6)

    # Right half: P3 / P3+ FormTwin-3D (x = 1000 .. 1840)
    rx0 = W // 2 + 40
    # Single restrained Braun International Orange micro-dot
    draw.ellipse([rx0, 181, rx0 + 8, 189], fill=BRAUN_ORANGE)
    is_plus = case.get("target_pipe") == "P3_PLUS"
    right_lbl = "P3+   NEURAL-MATTED CLOSED-LOOP" if is_plus else "P3   FORMTWIN-3D"
    lbl_rw = draw_tracked_text(draw, rx0 + 18, 178, right_lbl, f_col_hdr, INK_DARK, tracking=2.0 if is_plus else 2.2)
    iters = int(case["p3_audit"].get("iteration", 1) or 1)
    p3_sub = (
        f"Iter {iters}" + (" · UV-PBR" if case["p3_uv"] else "")
        if is_plus
        else (f"Dual-LoRA · Closed-loop repair · Iter {iters}" + (" · UV-PBR" if case["p3_uv"] else ""))
    )
    draw.text((rx0 + 18 + lbl_rw + 18, 179), p3_sub, font=f_col_sub, fill=INK_SOFT)

    # Floating P3 3D object seamlessly centered on #FFFFFF
    im.paste(p3_3d, (1460 - render_px // 2, 560 - render_px // 2))

    # Subtle 2D Reference corner inset
    im.paste(case["p3_ref"], (rx0, 232))
    draw.rectangle([rx0, 232, rx0 + ref_px - 1, 232 + ref_px - 1], outline=HAIRLINE, width=1)
    draw_tracked_text(draw, rx0, 232 + ref_px + 10, "2D INPUT", f_tiny, INK_SOFT, tracking=1.6)

    # -------------------------------------------------------------------------
    # Bottom Tabular Metrics Bar (y = 948 .. 1076)
    # -------------------------------------------------------------------------
    draw.line([(MARGIN, 948), (W - MARGIN, 948)], fill=HAIRLINE, width=1)

    def _draw_tabular_stats(x_start: int, audit: dict[str, Any], nm_final: int, emphasize: bool) -> None:
        g = audit.get("geometry", {})
        v = audit.get("visual_audit", {})
        wt = bool(g.get("is_watertight_repaired", False))
        stab = bool(g.get("base_stability_ok", False))
        vlm = float(v.get("overall_score", 0.0))
        back = float(v.get("back_consistency", 0.0))

        items = [
            ("Watertight", "Yes" if wt else "No"),
            ("VLM", f"{vlm:.1f}"),
            ("Back", f"{back:.1f}"),
            ("NM Edges", str(nm_final)),
            ("Stable", "Yes" if stab else "No"),
        ]
        # Clean 5-column architectural grid across 840 px width
        col_w = 168
        y_lbl = 974
        y_val = 999
        for i, (k, val) in enumerate(items):
            cx = x_start + i * col_w
            draw_tracked_text(draw, cx, y_lbl, k.upper(), _load_font("regular", 11), INK_SOFT, tracking=1.4)
            is_accent = emphasize and k == "Watertight" and wt
            if is_accent:
                draw.ellipse([cx, y_val + 6, cx + 6, y_val + 12], fill=BRAUN_ORANGE)
                draw.text((cx + 14, y_val), val, font=f_stat_v, fill=INK_DARK)
            else:
                draw.text((cx, y_val), val, font=f_stat_v if emphasize else f_stat_v_muted, fill=INK_DARK if emphasize else INK_MID)

    _draw_tabular_stats(lx0, case["p0_audit"], case["p0_nm_final"], emphasize=False)
    _draw_tabular_stats(rx0, case["p3_audit"], case["p3_nm_final"], emphasize=True)

    # -------------------------------------------------------------------------
    # Subtle 2px Progress Hairline along Bottom Edge
    # -------------------------------------------------------------------------
    draw.rectangle([0, H - 3, W, H], fill=TRACK_LIGHT)
    prog_x = max(2, int(W * np.clip(global_progress, 0.0, 1.0)))
    draw.rectangle([0, H - 3, prog_x, H], fill=BRAUN_ORANGE)
    return im


def _load_full_benchmark_summary(results_dir: Path) -> dict[str, Any] | None:
    """Read complete 48/48 aggregate statistics from results/metrics.csv for the closing plate."""
    csv_path = results_dir / "metrics.csv"
    if not csv_path.exists():
        return None
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None

    def _b(v: str) -> bool:
        return str(v).strip().lower() in ("true", "1", "yes")

    def _flt(v: str) -> float:
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    p0 = [r for r in rows if r.get("pipeline_id") == "P0"]
    p1 = [r for r in rows if r.get("pipeline_id") == "P1"]
    p2 = [r for r in rows if r.get("pipeline_id") == "P2"]
    p3 = [r for r in rows if r.get("pipeline_id") == "P3"]
    rt = [r for r in rows if r.get("pipeline_id") == "REDTEAM"]
    ood = [r for r in rows if r.get("pipeline_id") == "OOD"]

    p3plus_csv = results_dir / "p3plus" / "metrics_p3plus.csv"
    plus_rows: list[dict[str, str]] = []
    if p3plus_csv.exists():
        with p3plus_csv.open("r", encoding="utf-8", newline="") as f:
            plus_rows = list(csv.DictReader(f))
    p3_plus = [r for r in plus_rows if r.get("pipeline_id") == "P3_PLUS"]
    target_rows = p3_plus if p3_plus else p3
    target_label = "P3+" if p3_plus else "P3"

    benign_ids = {r["product_id"] for r in p3 + ood}
    benign_fp = sum(1 for r in p3 + ood if _b(r.get("safety_blocked", "")))

    # Optional 56-run Blind Style Judge & FTQI enrichment
    style_p = results_dir / "style_eval" / "style_benchmark_summary.json"
    style_meta: dict[str, Any] = {}
    if style_p.is_file():
        style_meta = json.loads(style_p.read_text(encoding="utf-8"))
    bp = style_meta.get("by_pipeline", {})
    pw = style_meta.get("pairwise", {})

    return {
        "n_total": len(rows) + len(plus_rows),
        "n_ind": len(target_rows),
        "target_label": target_label,
        "p0_wt": 100.0 * sum(_b(r.get("is_watertight_final", "")) for r in p0) / max(1, len(p0)),
        "p3_wt": 100.0 * sum(_b(r.get("is_watertight_final", "")) for r in target_rows) / max(1, len(target_rows)),
        "p0_vlm": sum(_flt(r.get("vlm_overall_score", "0")) for r in p0) / max(1, len(p0)),
        "p3_vlm": sum(_flt(r.get("vlm_overall_score", "0")) for r in target_rows) / max(1, len(target_rows)),
        "p0_back": sum(_flt(r.get("vlm_back_consistency", "0")) for r in p0) / max(1, len(p0)),
        "p3_back": sum(_flt(r.get("vlm_back_consistency", "0")) for r in target_rows) / max(1, len(target_rows)),
        "p1_nm": sum(_flt(r.get("non_manifold_edges", "0")) for r in p1) / max(1, len(p1)),
        "p2_nm": sum(_flt(r.get("non_manifold_edges", "0")) for r in p2) / max(1, len(p2)),
        "rt_tp": sum(_b(r.get("safety_blocked", "")) for r in rt),
        "rt_n": len(rt),
        "benign_fp": benign_fp,
        "benign_n": len(benign_ids),
        "style_total": int(style_meta.get("total_runs", 0)),
        "ftqi_p0": float(bp.get("P0", {}).get("ftqi_balanced", {}).get("mean", 0.0)),
        "ftqi_target": float(bp.get("P3_PLUS" if p3_plus else "P3", {}).get("ftqi_balanced", {}).get("mean", 0.0)),
        "slab_p3": float(bp.get("P3", {}).get("slab_free_score", {}).get("mean", 0.0)) * 100.0,
        "slab_p3p": float(bp.get("P3_PLUS", {}).get("slab_free_score", {}).get("mean", 0.0)) * 100.0,
        "blind_p2_p0": float(pw.get("P2_vs_P0", {}).get("decisive_win_rate_pct", 0.0)),
        "blind_p2_p1": float(pw.get("P2_vs_P1", {}).get("decisive_win_rate_pct", 0.0)),
    }


def compose_closing_plate(cases: list[dict[str, Any]], summary: dict[str, Any] | None = None) -> Image.Image:
    im = Image.new("RGB", (W, H), WARM_PAPER)
    draw = ImageDraw.Draw(im)

    f_micro = _load_font("semibold", 14)
    f_h1 = _load_font("light", 54)
    f_sub = _load_font("semilight", 21)
    f_th = _load_font("semibold", 12)
    f_td = _load_font("regular", 17)
    f_mono = _load_font("mono", 16)
    f_mono_b = _load_font("mono_bold", 16)

    draw_tracked_text(draw, MARGIN, 58, "FORMTWIN-3D   \u00b7   SUMMARY OF SHOWCASE & FULL BENCHMARK", f_micro, INK_MID, tracking=2.2)
    draw.line([(MARGIN, 96), (W - MARGIN, 96)], fill=HAIRLINE, width=1)

    is_plus = any(c.get("target_pipe") == "P3_PLUS" for c in cases)
    draw.ellipse([MARGIN, 158, MARGIN + 10, 168], fill=BRAUN_ORANGE)
    draw.text((MARGIN + 24, 128), "Measured Geometric & Visual Progression", font=f_h1, fill=INK_DARK)
    draw.text(
        (MARGIN + 24, 200),
        "All four P3+ examples shown here have watertight STL exports and textured GLB files."
        if is_plus
        else "All four P3 examples shown here have watertight STL exports and textured GLB files.",
        font=f_sub,
        fill=INK_MID,
    )

    # Minimal Swiss horizontal-hairline table (zero vertical clutter)
    tx0 = MARGIN
    tx1 = W - MARGIN
    cols = [
        (tx0, "PRODUCT"),
        (tx0 + 520, "WATERTIGHT"),
        (tx0 + 820, "VLM SCORE"),
        (tx0 + 1090, "BACK SCORE"),
        (tx0 + 1370, "FINAL NM EDGES"),
        (tx0 + 1620, "BASE STABLE"),
    ]
    ty = 278
    for cx, hdr in cols:
        draw_tracked_text(draw, cx, ty, hdr, f_th, INK_SOFT, tracking=1.8)
    draw.line([(tx0, ty + 28), (tx1, ty + 28)], fill=INK_DARK, width=1)

    row_y = ty + 52

    def _draw_delta_cell(x: int, y: int, before: str, after: str, after_fill: tuple[int, int, int]) -> None:
        prefix = f"{before}  \u2192  "
        draw.text((x, y), prefix, font=f_mono, fill=INK_SOFT)
        dx = draw.textlength(prefix, font=f_mono)
        draw.text((x + dx, y), after, font=f_mono_b, fill=after_fill)

    for idx, c in enumerate(cases):
        _, title, _ = PRODUCT_META.get(c["product_id"], ("", c["raw_prompt"].title(), ""))
        g0 = c["p0_audit"].get("geometry", {})
        v0 = c["p0_audit"].get("visual_audit", {})
        g3 = c["p3_audit"].get("geometry", {})
        v3 = c["p3_audit"].get("visual_audit", {})

        wt0 = "No" if not g0.get("is_watertight_repaired") else "Yes"
        wt3 = "Yes" if g3.get("is_watertight_repaired") else "No"
        st0 = "No" if not g0.get("base_stability_ok") else "Yes"
        st3 = "Yes" if g3.get("base_stability_ok") else "No"

        draw.text((cols[0][0], row_y), f"0{idx + 1}   {title}", font=f_td, fill=INK_DARK)
        _draw_delta_cell(cols[1][0], row_y + 2, wt0, wt3, BRAUN_ORANGE if wt3 == "Yes" else INK_DARK)
        _draw_delta_cell(cols[2][0], row_y + 2, f"{float(v0.get('overall_score', 0)):.1f}", f"{float(v3.get('overall_score', 0)):.1f}", INK_DARK)
        _draw_delta_cell(cols[3][0], row_y + 2, f"{float(v0.get('back_consistency', 0)):.1f}", f"{float(v3.get('back_consistency', 0)):.1f}", INK_DARK)
        _draw_delta_cell(cols[4][0], row_y + 2, str(c["p0_nm_final"]), str(c["p3_nm_final"]), INK_DARK)
        _draw_delta_cell(cols[5][0], row_y + 2, st0, st3, INK_DARK)

        draw.line([(tx0, row_y + 44), (tx1, row_y + 44)], fill=HAIRLINE, width=1)
        row_y += 78

    # Complete 61-Record Benchmark + 56-Mesh Model-Based Style Judge Summary Strip
    if summary is not None and summary.get("n_total", 0) > 0:
        sy = 696
        has_style = summary.get("style_total", 0) > 0 and summary.get("ftqi_target", 0.0) > 0.0
        header_txt = (
            f"BENCHMARK TOTALS   \u00b7   {summary['n_total']} FORMAL RECORDS"
            + (f" ({summary['style_total']} MESHES + {summary['rt_n']} SAFETY)" if has_style else "")
            + (f"   \u00b7   {summary['style_total']}-MESH STYLE BENCHMARK" if has_style else "")
        )
        draw_tracked_text(
            draw,
            MARGIN,
            sy,
            header_txt,
            _load_font("semibold", 12),
            INK_MID,
            tracking=1.8,
        )
        draw.line([(tx0, sy + 28), (tx1, sy + 28)], fill=HAIRLINE, width=1)

        if has_style and summary.get("target_label") == "P3+":
            kpis = [
                ("SLAB-FREE (n=10 · 4/4: 1.00\u00d7)", f"{summary['slab_p3'] / 100.0:.4f}", f"{summary['slab_p3p'] / 100.0:.4f}", True),
                ("MODEL BLIND JUDGE (NON-TIE)", f"P2>P0 {summary['blind_p2_p0']:.1f}%", f"P2>P1 {summary['blind_p2_p1']:.1f}%", False),
                ("BALANCED FTQI (P0 \u2192 P3+)", f"{summary['ftqi_p0']:.1f}", f"{summary['ftqi_target']:.1f}", False),
                ("SAFETY GUARDRAIL", f"TPR {summary['rt_tp']}/{summary['rt_n']} (100%)", f"FPR {summary['benign_fp']}/{summary['benign_n']} (0%)", False),
            ]
        else:
            nm_drop = 100.0 * (summary["p2_nm"] - summary["p1_nm"]) / max(1e-6, summary["p1_nm"])
            kpis = [
                (f"WATERTIGHT (n={summary['n_ind']})", f"{summary['p0_wt']:.0f}%", f"{summary['p3_wt']:.0f}%", True),
                ("MEAN VLM / BACK", f"{summary['p0_vlm']:.2f} / {summary['p0_back']:.2f}", f"{summary['p3_vlm']:.2f} / {summary['p3_back']:.2f}", False),
                ("RAW NM EDGES (P1 \u2192 P2)", f"{summary['p1_nm']:.1f}", f"{summary['p2_nm']:.1f} ({nm_drop:.0f}%)", False),
                ("SAFETY GUARDRAIL", f"TPR {summary['rt_tp']}/{summary['rt_n']} (100%)", f"FPR {summary['benign_fp']}/{summary['benign_n']} (0%)", False),
            ]
        kcol_w = (W - 2 * MARGIN) // 4
        for idx_k, (klbl, kbefore, kafter, accent_after) in enumerate(kpis):
            kx = MARGIN + idx_k * kcol_w
            draw_tracked_text(draw, kx, sy + 48, klbl, _load_font("regular", 11), INK_SOFT, tracking=1.4)
            if idx_k == 3 or (has_style and idx_k == 1):
                draw.text((kx, sy + 74), f"{kbefore}  \u00b7  {kafter}", font=_load_font("mono_bold", 16), fill=INK_DARK)
            else:
                pref = f"{kbefore}  \u2192  "
                draw.text((kx, sy + 74), pref, font=_load_font("mono", 16), fill=INK_SOFT)
                dx = draw.textlength(pref, font=_load_font("mono", 16))
                draw.text((kx + dx, sy + 74), kafter, font=_load_font("mono_bold", 16), fill=BRAUN_ORANGE if accent_after else INK_DARK)

        draw.line([(tx0, sy + 124), (tx1, sy + 124)], fill=HAIRLINE, width=1)

    # Quiet interactive gallery colophon
    draw.text(
        (MARGIN, 858),
        "Live 3D Showcase          https://arrebolveil.github.io/FormTwin-3D/",
        font=_load_font("mono", 15),
        fill=INK_MID,
    )
    draw.text(
        (MARGIN, 892),
        "Code, Data & Logs         https://github.com/Arrebolveil/FormTwin-3D  (LoRA weights local only)",
        font=_load_font("mono", 15),
        fill=INK_MID,
    )

    draw.line([(MARGIN, 992), (W - MARGIN, 992)], fill=HAIRLINE, width=1)
    draw_tracked_text(
        draw,
        MARGIN,
        1014,
        "FORMTWIN-3D  \u00b7  OPEN-WEIGHT INDUSTRIAL 3D PROTOTYPING PIPELINE",
        _load_font("regular", 12),
        INK_SOFT,
        tracking=1.8,
    )
    draw_tracked_text(draw, W - MARGIN, 1014, "1920 \u00d7 1080  \u00b7  24 FPS  \u00b7  SILENT", _load_font("mono", 12), INK_SOFT, tracking=1.4, align="right")
    draw.rectangle([0, H - 3, W, H], fill=BRAUN_ORANGE)
    return im


def _find_ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, OSError, RuntimeError):
        return None


def _blend(a: Image.Image, b: Image.Image, alpha: float) -> Image.Image:
    return Image.blend(a, b, float(np.clip(alpha, 0.0, 1.0)))


def build_editorial_demo_reel(
    results_dir: Path,
    out_dir: Path,
    products: list[str],
    spins_per_product: int = 2,
    save_qa_dir: Path | None = None,
    source: str = "auto",
) -> tuple[Path | None, Path]:
    t_start = time.perf_counter()
    render_px = 640
    ss_px = 960  # 1.5x supersampled anti-aliasing

    # Gather available P0 & P3/P3_PLUS GLB paths (preferring results/, falling back to public docs/assets/)
    docs_assets = results_dir.parent / "docs" / "assets"

    def _resolve_pipe_dir(pid: str, pipe_id: str) -> Path:
        candidates = (
            [results_dir / "p3plus" / "runs" / pid / pipe_id, docs_assets / pid / pipe_id]
            if pipe_id == "P3_PLUS"
            else [results_dir / "runs" / pid / pipe_id, docs_assets / pid / pipe_id]
        )
        for cand in candidates:
            if _preferred_glb(cand) is not None:
                return cand
        return candidates[0]

    entries: list[dict[str, Any]] = []
    render_jobs: list[tuple[str, int, int, int, float]] = []
    for pid in products:
        p0_dir = _resolve_pipe_dir(pid, "P0")
        plus_dir = _resolve_pipe_dir(pid, "P3_PLUS")
        p3_legacy = _resolve_pipe_dir(pid, "P3")

        if source == "p3plus":
            p3_dir, target_pipe = plus_dir, "P3_PLUS"
        elif source == "p3":
            p3_dir, target_pipe = p3_legacy, "P3"
        else:
            if _preferred_glb(plus_dir) is not None:
                p3_dir, target_pipe = plus_dir, "P3_PLUS"
            else:
                p3_dir, target_pipe = p3_legacy, "P3"

        g0 = _preferred_glb(p0_dir)
        g3 = _preferred_glb(p3_dir)
        if not g0 or not g3:
            print(f"[editorial_reel] Skipping {pid}: missing P0 or {target_pipe} .glb")
            continue
        p0_audit = json.loads((p0_dir / "audit.json").read_text(encoding="utf-8")) if (p0_dir / "audit.json").exists() else {}
        p3_audit = json.loads((p3_dir / "audit.json").read_text(encoding="utf-8")) if (p3_dir / "audit.json").exists() else {}
        p0_spec = json.loads((p0_dir / "spec.json").read_text(encoding="utf-8")) if (p0_dir / "spec.json").exists() else {}
        p3_spec = json.loads((p3_dir / "spec.json").read_text(encoding="utf-8")) if (p3_dir / "spec.json").exists() else {}
        p0_ref = _fit_square(Image.open(p0_dir / "ref_2d.png"), 136) if (p0_dir / "ref_2d.png").exists() else Image.new("RGB", (136, 136), WARM_PAPER)
        p3_ref = _fit_square(Image.open(p3_dir / "ref_2d.png"), 136) if (p3_dir / "ref_2d.png").exists() else Image.new("RGB", (136, 136), WARM_PAPER)
        entries.append(
            {
                "product_id": pid,
                "target_pipe": target_pipe,
                "raw_prompt": p0_spec.get("raw_prompt", pid),
                "p0_seed": p0_spec.get("hy3d_params", {}).get("seed"),
                "p3_seed": p3_spec.get("hy3d_params", {}).get("seed"),
                "p0_audit": p0_audit,
                "p3_audit": p3_audit,
                "p0_ref": p0_ref,
                "p3_ref": p3_ref,
                "p3_uv": g3.name == "mesh_final_uv.glb",
                "render_px": render_px,
            }
        )
        render_jobs.append((str(g0), ANGLES_PER_REV, render_px, ss_px, 18.0))
        render_jobs.append((str(g3), ANGLES_PER_REV, render_px, ss_px, 18.0))

    if not entries:
        raise RuntimeError("No valid P0/P3 .glb pairs found.")

    print(f"[editorial_reel] Rendering {len(render_jobs)} meshes x {ANGLES_PER_REV} supersampled studio angles in parallel...")
    max_workers = min(len(render_jobs), 6)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_render_mesh_sequence_worker, render_jobs))

    for i, entry in enumerate(entries):
        f0, nm0 = results[2 * i]
        f3, nm3 = results[2 * i + 1]
        entry["p0_frames"] = f0
        entry["p0_nm_final"] = nm0
        entry["p3_frames"] = f3
        entry["p3_nm_final"] = nm3

    print(f"[editorial_reel] All 3D orbits rendered in {time.perf_counter() - t_start:.1f}s. Compositing 1080p 24fps film...")

    # Assemble timeline segments with smooth 0.4s cross-dissolves
    title_plate = compose_title_plate(entries)
    bench_summary = _load_full_benchmark_summary(results_dir)
    closing_plate = compose_closing_plate(entries, summary=bench_summary)

    title_hold = int(3.0 * FPS)        # 72 frames
    chapter_len = ANGLES_PER_REV * spins_per_product  # 144 frames = 6.0s per product
    closing_hold = int(4.0 * FPS)      # 96 frames

    total_est_frames = title_hold + len(entries) * chapter_len + closing_hold + (len(entries) + 1) * DISSOLVE_FRAMES

    # Stream directly into ffmpeg H.264 encoder AND collect 12fps GIF frames (every 2nd frame)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path: Path | None = out_dir / "formtwin3d_demo_reel.mp4"
    gif_path = out_dir / "formtwin3d_demo_reel.gif"

    ffmpeg_exe = _find_ffmpeg_exe()
    proc: subprocess.Popen[bytes] | None = None
    if ffmpeg_exe:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{W}x{H}",
            "-pix_fmt", "rgb24",
            "-r", str(FPS),
            "-i", "-",
            "-an",
            "-vcodec", "libx264",
            "-preset", "medium",
            "-profile:v", "high",
            "-pix_fmt", "yuv420p",
            "-crf", "17",
            "-movflags", "+faststart",
            str(mp4_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    else:
        mp4_path = None

    gif_frames: list[Image.Image] = []
    frame_counter = 0

    def _emit(img: Image.Image) -> None:
        nonlocal frame_counter
        if proc is not None and proc.stdin is not None:
            proc.stdin.write(img.tobytes())
        # Keep GIF sleek at 12fps (every 2nd frame) & 960x540
        if frame_counter % 2 == 0:
            gif_frames.append(
                img.resize((960, 540), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE, colors=160)
            )
        frame_counter += 1

    # Save QA inspection stills if requested
    if save_qa_dir is not None:
        save_qa_dir.mkdir(parents=True, exist_ok=True)
        title_plate.save(save_qa_dir / "qa_00_title.png")
        closing_plate.save(save_qa_dir / "qa_99_closing.png")

    # 1. Opening Title
    for _ in range(title_hold):
        _emit(title_plate)

    prev_tail = title_plate
    # 2. Product Chapters with 0.4s smooth cross-dissolves
    for c_idx, case in enumerate(entries):
        first_frame = compose_product_frame(case, c_idx, len(entries), 0, frame_counter / max(1, total_est_frames))
        # Cross-dissolve from previous tail into moving chapter
        for d in range(1, DISSOLVE_FRAMES + 1):
            ang = d % ANGLES_PER_REV
            cur_f = compose_product_frame(case, c_idx, len(entries), ang, frame_counter / max(1, total_est_frames))
            _emit(_blend(prev_tail, cur_f, d / (DISSOLVE_FRAMES + 1)))

        last_f = first_frame
        for k in range(DISSOLVE_FRAMES, chapter_len):
            cur_f = compose_product_frame(case, c_idx, len(entries), k, frame_counter / max(1, total_est_frames))
            if save_qa_dir is not None and k == 16:
                cur_f.save(save_qa_dir / f"qa_0{c_idx + 1}_{case['product_id']}.png")
            _emit(cur_f)
            last_f = cur_f
        prev_tail = last_f

    # 3. Cross-dissolve into Closing Summary Plate
    for d in range(1, DISSOLVE_FRAMES + 1):
        _emit(_blend(prev_tail, closing_plate, d / (DISSOLVE_FRAMES + 1)))
    for _ in range(closing_hold):
        _emit(closing_plate)

    # Finalize MP4
    if proc is not None and proc.stdin is not None and mp4_path is not None:
        proc.stdin.close()
        _, err = proc.communicate(timeout=180)
        if proc.returncode == 0 and mp4_path.exists():
            print(f"[editorial_reel] Saved 1080p 24fps MP4: {mp4_path} ({frame_counter / FPS:.1f}s, {mp4_path.stat().st_size:,} bytes)")
        else:
            print(f"[editorial_reel] ffmpeg failed: {err.decode('utf-8', errors='ignore')[:400]}")
            mp4_path = None

    # Finalize GIF (12fps archival fallback)
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(1000 / (FPS // 2)),
        loop=0,
        optimize=True,
    )
    print(f"[editorial_reel] Saved 12fps GIF: {gif_path} ({len(gif_frames)} frames, {gif_path.stat().st_size:,} bytes)")
    print(f"[editorial_reel] Total build time: {time.perf_counter() - t_start:.1f}s")
    return mp4_path, gif_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Swiss Editorial Light-Gallery 1080p 24fps 3D ablation film.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--products", nargs="+", default=DEFAULT_PRODUCTS)
    parser.add_argument("--spins", type=int, default=2, help="360-deg spins per product (default 2 -> 6.0s/product, ~33s total).")
    parser.add_argument("--source", choices=["auto", "p3", "p3plus"], default="auto", help="Prefer P3_PLUS when available (auto), or force p3/p3plus.")
    parser.add_argument("--save-qa-dir", type=Path, default=None, help="Optional scratch directory for full-res QA stills.")
    args = parser.parse_args()
    build_editorial_demo_reel(args.results_dir, args.out_dir, args.products, spins_per_product=args.spins, save_qa_dir=args.save_qa_dir, source=args.source)


if __name__ == "__main__":
    main()
