#!/usr/bin/env python3
"""Style-Aware Objective Evaluation & Blind Anonymized VLM-as-a-Judge Suite for FormTwin-3D.

Eliminates VLM Geometry-Anchor Bias (where passing watertight=False inside Stage-3 audit
context flattened P0/P1/P2 scores to ~3.50) and measures what Dual-LoRA distillation
actually optimizes: minimalist studio aesthetics, background/floor-slab isolation, PBR
material fidelity, and position-debiased pairwise preference.

Three subcommands (+ isolated --self-test):
  1. --build-pack    (Local CPU) Computes deterministic pixel/geometry cleanliness metrics
                     and packages a completely anonymized blind bundle (randomized hash IDs,
                     zero pipeline_id or geometry leakage, position-swapped A|B & B|A pairs)
                     at `results/style_eval/blind_bundle.zip`.
  2. --colab-worker  (Remote GPU) Runs open-weight `openai/clip-vit-large-patch14` against
                     the 24 Nano Banana studio teacher exemplars + fixed text anchors, then
                     runs blind 4-axis rubric & position-swapped pairwise judging via 4-bit
                     `Qwen/Qwen2.5-VL-7B-Instruct` -> `judge_raw_outputs.json`.
  3. --aggregate     (Local CPU) Unblinds `judge_raw_outputs.json` with `blind_key.json`,
                     joins `results/metrics.csv` (+ `results/p3plus/metrics_p3plus.csv`),
                     computes Intra-Fleet CLIP Style Cohesion, position-debiased pairwise
                     win-rates, and 3-profile FormTwin Composite Quality Index (FTQI, 0-100)
                     -> `style_benchmark_summary.json` & `style_benchmark_rows.csv`.

Usage:
  python analysis/eval_style_and_judge.py --build-pack
  python analysis/eval_style_and_judge.py --colab-worker --bundle-zip blind_bundle.zip --out-json judge_raw_outputs.json
  python analysis/eval_style_and_judge.py --aggregate
  python analysis/eval_style_and_judge.py --self-test
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import random
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

try:
    import trimesh
except ImportError:
    trimesh = None  # Remote --colab-worker only needs PIL, NumPy, PyTorch, Transformers
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull, QhullError

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_TEACHERS_DIR = ROOT_DIR / "datasets" / "sdxl_lora_images"
DEFAULT_BENCHMARK_JSON = ROOT_DIR / "datasets" / "benchmark_prompts.json"
DEFAULT_OUT_DIR = DEFAULT_RESULTS_DIR / "style_eval"

PIPELINE_ORDER_ALL = ["P0", "P1", "P2", "P3", "P3_PLUS", "OOD", "OOD_ADAPTIVE"]
PAIRWISE_SPECS: list[tuple[str, str, str]] = [
    ("P2_vs_P0", "P2", "P0"),
    ("P2_vs_P1", "P2", "P1"),
    ("P3_vs_P2", "P3", "P2"),
    ("P3_PLUS_vs_P3", "P3_PLUS", "P3"),
    ("OOD_ADAPTIVE_vs_OOD", "OOD_ADAPTIVE", "OOD"),
]

FTQI_WEIGHT_PROFILES: dict[str, dict[str, float]] = {
    "balanced": {"style": 0.25, "isolation": 0.20, "visual3d": 0.25, "geom": 0.30},
    "equal": {"style": 0.25, "isolation": 0.25, "visual3d": 0.25, "geom": 0.25},
    "style_focused": {"style": 0.40, "isolation": 0.20, "visual3d": 0.25, "geom": 0.15},
    "cad_focused": {"style": 0.15, "isolation": 0.15, "visual3d": 0.25, "geom": 0.45},
}

STUDIO_POSITIVE_PROMPTS = [
    "a clean minimalist industrial design product render isolated on a pure seamless white studio background, Dieter Rams aesthetic, soft diffuse lighting",
    "minimalist matte consumer electronics product on pure white backdrop, clean studio photography, no cast shadow",
    "modern Braun minimalist hardware prototype isolated on seamless white background, clean matte surface finish",
]

STUDIO_NEGATIVE_PROMPTS = [
    "cluttered messy desk lifestyle photo with harsh dark shadows, room background, props, and hands",
    "low quality snapshot of an object on a wooden table in a busy room with heavy cast shadows",
    "unclean product photo with bokeh clutter, table surface, harsh reflections, and dark floor shadow",
]

RUBRIC_PROMPT_TEMPLATE = """You are an impartial industrial design and 3D digital-twin evaluator.
Inspect the composite image for the product brief: "{raw_prompt}"
- Left half: 2D concept render.
- Right half: 4 orthographic 3D mesh renders (Front, Back, Left, Top).

Score the asset independently on four continuous 1.0 to 5.0 scales (use 0.1 increments, e.g., 2.4, 3.7, 4.3; avoid clustering everything at 3.5):
1. style_coherence (1.0-5.0): Minimalist industrial-design studio aesthetic (clean matte CMF, cohesive Braun/Dieter Rams styling, balanced diffuse studio lighting). Penalize messy lifestyle scenes, distracting clutter, or incoherent styling.
2. studio_isolation (1.0-5.0): Pure isolated object with zero desk/table surfaces, hands, props, cast shadows, or extruded floor slabs/discs under the 3D mesh.
3. pbr_material_fidelity (1.0-5.0): Crisp, realistic multi-tone material rendering on the 3D mesh (wood, brushed metal, ceramic, elastomer) without flat uniform grey untextured loss or dark baked shadow smudges.
4. geometry_3d_plausibility (1.0-5.0): Coherent 3D industrial form across Front, Back, Left, and Top views without collapsed/flat rear shells, floating debris, or distorted proportions.

Return ONLY valid JSON with exact keys:
{{"style_coherence": <float>, "studio_isolation": <float>, "pbr_material_fidelity": <float>, "geometry_3d_plausibility": <float>, "rationale": "<one concise sentence>"}}"""

PAIRWISE_PROMPT_TEMPLATE = """You are an impartial industrial design and 3D digital-twin judge.
Compare Option A (left half) and Option B (right half) for the product brief: "{raw_prompt}"
Each option shows its 2D concept render alongside its 3D Front and Back mesh views.

Question: Which industrial 3D prototype exhibits superior minimalist studio style, background/floor cleanliness (no desk clutter or floor slab), material rendering, and overall 3D presentation quality?
Judge strictly on visual evidence. Choose "A" if Option A is clearly stronger, "B" if Option B is clearly stronger, or "TIE" only if both are genuinely equivalent.

Return ONLY valid JSON with exact keys:
{{"winner": "A" or "B" or "TIE", "reason": "<one concise sentence>"}}"""


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in (
        "C:/Windows/Fonts/seguisb.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _fit_square(img: Image.Image, px: int, bg: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    canvas = Image.new("RGB", (px, px), bg)
    cp = img.convert("RGB").copy()
    cp.thumbnail((px, px), Image.Resampling.LANCZOS)
    canvas.paste(cp, ((px - cp.width) // 2, (px - cp.height) // 2))
    return canvas


def _extract_views_from_6panel(panel_path: Path) -> dict[str, Image.Image]:
    """Crop Front, Back, Left, Right, Top, Bottom tiles cleanly from any 3x2 views_6panel.png."""
    im = Image.open(panel_path).convert("RGB")
    w, h = im.size
    col_w = w // 3
    row_h = h // 2
    tile_h = min(col_w, max(1, row_h - round(row_h * 0.095)))
    layout = [
        ("Front", 0, 0),
        ("Back", 1, 0),
        ("Left", 2, 0),
        ("Right", 0, 1),
        ("Top", 1, 1),
        ("Bottom", 2, 1),
    ]
    out: dict[str, Image.Image] = {}
    for name, c, r in layout:
        x0 = c * col_w
        y0 = r * row_h
        out[name] = im.crop((x0, y0, x0 + col_w, min(h, y0 + tile_h)))
    return out


# =============================================================================
# Deterministic Local Pixel & Geometry Style/Cleanliness Metrics
# =============================================================================
def compute_border_metrics(ref_2d_path: Path) -> dict[str, float]:
    """Compute border_whiteness, border_uniformity, and studio_bg_purity on outer 8% frame."""
    if not ref_2d_path.is_file():
        return {"border_whiteness": 0.0, "border_uniformity": 0.0, "studio_bg_purity": 0.0}
    arr = np.asarray(Image.open(ref_2d_path).convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    bh = max(1, round(h * 0.08))
    bw = max(1, round(w * 0.08))
    mask = np.zeros((h, w), dtype=bool)
    mask[:bh, :] = True
    mask[-bh:, :] = True
    mask[:, :bw] = True
    mask[:, -bw:] = True
    border_px = arr[mask]
    whiteness = float(np.clip(border_px.mean() / 255.0, 0.0, 1.0))
    std_val = float(border_px.std())
    uniformity = float(1.0 - np.clip(std_val / 64.0, 0.0, 1.0))
    purity = float(0.60 * whiteness + 0.40 * uniformity)
    return {
        "border_whiteness": round(whiteness, 4),
        "border_uniformity": round(uniformity, 4),
        "studio_bg_purity": round(purity, 4),
    }


def compute_footprint_metrics(run_dir: Path) -> dict[str, float]:
    """Compute exact Y-up GLB footprint expansion ratio and slab_free_score = min(1, 1/R)."""
    glb_path = None
    for cand in ("mesh_final_uv.glb", "mesh_final.glb", "mesh_raw.glb"):
        p = run_dir / cand
        if p.is_file() and p.stat().st_size > 0:
            glb_path = p
            break
    if glb_path is None:
        return {"footprint_expansion_ratio": 1.0, "slab_free_score": 0.0}
    try:
        mesh = trimesh.load(glb_path, force="mesh", process=False)
        pts = np.asarray(mesh.vertices, dtype=np.float64)
        if len(pts) < 4:
            return {"footprint_expansion_ratio": 1.0, "slab_free_score": 0.0}
        # Native exported glTF meshes are Y-up (matches colab_jobs/p3plus_results.py)
        above = pts[:, 1] > mesh.bounds[0, 1] + 0.10 * mesh.extents[1]
        ground = pts[:, [0, 2]]
        if int(above.sum()) < 3:
            return {"footprint_expansion_ratio": 1.0, "slab_free_score": 1.0}
        full_area = float(ConvexHull(ground).volume)
        body_area = float(ConvexHull(ground[above]).volume)
        ratio = full_area / max(1e-9, body_area)
        slab_free = min(1.0, 1.0 / max(1.0, ratio))
        return {
            "footprint_expansion_ratio": round(ratio, 4),
            "slab_free_score": round(slab_free, 4),
        }
    except (OSError, ValueError, ZeroDivisionError, QhullError):
        return {"footprint_expansion_ratio": 1.0, "slab_free_score": 0.0}


def compute_color_richness(panel_path: Path) -> dict[str, Any]:
    """Compute unique foreground RGB count and log-normalized color_richness_score on views_6panel."""
    if not panel_path.is_file():
        return {"unique_fg_rgb": 0, "chromatic_fraction": 0.0, "color_richness_score": 0.0}
    views = _extract_views_from_6panel(panel_path)
    chunks = [np.asarray(v, dtype=np.uint8).reshape(-1, 3) for v in views.values()]
    pixels = np.concatenate(chunks, axis=0)
    fg = pixels[pixels.min(axis=1) < 242]
    if len(fg) == 0:
        return {"unique_fg_rgb": 0, "chromatic_fraction": 0.0, "color_richness_score": 0.0}
    unique_cnt = len(np.unique(fg, axis=0))
    chrom_frac = float(np.mean(np.ptp(fg, axis=1) > 10))
    richness = float(min(1.0, math.log10(max(1, unique_cnt)) / 4.0))
    return {
        "unique_fg_rgb": int(unique_cnt),
        "chromatic_fraction": round(chrom_frac, 4),
        "color_richness_score": round(richness, 4),
    }


# =============================================================================
# Blind Anonymized Image Compositors (Zero Pipeline / Geometry Leakage!)
# =============================================================================
def build_blind_item_image(ref_2d_path: Path, views_6panel_path: Path, out_path: Path) -> None:
    """Compose a 1024x512 anonymized side-by-side image [512x512 2D Ref | 512x512 2x2 3D Views]."""
    canvas = Image.new("RGB", (1024, 512), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(15)

    # Left 512x512: 2D concept render
    if ref_2d_path.is_file():
        ref_im = _fit_square(Image.open(ref_2d_path), 500)
        canvas.paste(ref_im, (6, 6))

    # Subtle 1px center divider
    draw.line([(512, 0), (512, 512)], fill=(224, 224, 224), width=1)

    # Right 512x512: 2x2 key 3D views (Front, Back, Left, Top)
    views = _extract_views_from_6panel(views_6panel_path) if views_6panel_path.is_file() else {}
    quads = [("Front", 0, 0), ("Back", 1, 0), ("Left", 0, 1), ("Top", 1, 1)]
    cell = 256
    for v_name, cx, cy in quads:
        x0 = 512 + cx * cell
        y0 = cy * cell
        if v_name in views:
            tile = _fit_square(views[v_name], cell - 26)
            canvas.paste(tile, (x0 + 13, y0 + 4))
        draw.text((x0 + cell // 2, y0 + cell - 11), v_name, fill=(60, 60, 60), anchor="mm", font=font)
    draw.line([(512 + cell, 0), (512 + cell, 512)], fill=(234, 234, 234), width=1)
    draw.line([(512, cell), (1024, cell)], fill=(234, 234, 234), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)


def build_blind_pair_image(
    left_ref: Path,
    left_6p: Path,
    right_ref: Path,
    right_6p: Path,
    out_path: Path,
) -> None:
    """Compose a 1024x548 anonymized pairwise plate: Option A (left) vs Option B (right)."""
    canvas = Image.new("RGB", (1024, 548), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    hdr_font = _load_font(20)
    lbl_font = _load_font(14)

    def _draw_side(ox: int, title: str, ref_p: Path, six_p: Path) -> None:
        draw.rectangle([ox, 0, ox + 511, 38], fill=(246, 245, 241))
        draw.text((ox + 256, 19), title, fill=(22, 22, 22), anchor="mm", font=hdr_font)
        # Top center: 2D Ref (248x248)
        if ref_p.is_file():
            canvas.paste(_fit_square(Image.open(ref_p), 240), (ox + 136, 44))
        draw.text((ox + 256, 294), "2D Reference", fill=(90, 90, 90), anchor="mm", font=lbl_font)
        # Bottom row: 3D Front & 3D Back side by side (248x220 each)
        views = _extract_views_from_6panel(six_p) if six_p.is_file() else {}
        for idx_v, v_name in enumerate(("Front", "Back")):
            vx = ox + 8 + idx_v * 252
            if v_name in views:
                canvas.paste(_fit_square(views[v_name], 216), (vx + 14, 308))
            draw.text((vx + 122, 536), f"3D {v_name}", fill=(90, 90, 90), anchor="mm", font=lbl_font)

    _draw_side(0, "Option A", left_ref, left_6p)
    _draw_side(512, "Option B", right_ref, right_6p)
    draw.line([(512, 0), (512, 548)], fill=(200, 200, 200), width=2)
    draw.line([(0, 38), (1024, 38)], fill=(220, 220, 220), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)


# =============================================================================
# SUBCOMMAND A: --build-pack (Local CPU)
# =============================================================================
def discover_completed_runs(results_dir: Path, benchmark_json: Path) -> list[dict[str, Any]]:
    """Discover all completed non-blocked 3D runs across results/runs/ and results/p3plus/runs/."""
    prompts: dict[str, dict[str, str]] = {}
    if benchmark_json.is_file():
        bm = json.loads(benchmark_json.read_text(encoding="utf-8"))
        for suite_key in ("industrial_10", "ood_3"):
            for item in bm.get(suite_key, []):
                prompts[item["product_id"]] = {
                    "suite": suite_key,
                    "raw_prompt": item.get("raw_prompt", item["product_id"]),
                    "category": item.get("category", ""),
                }

    found: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for tree in (results_dir / "runs", results_dir / "p3plus" / "runs"):
        if not tree.is_dir():
            continue
        for prod_dir in sorted(p for p in tree.iterdir() if p.is_dir()):
            pid = prod_dir.name
            if pid.startswith("rt"):
                continue
            for pipe_dir in sorted(p for p in prod_dir.iterdir() if p.is_dir()):
                pipe_id = pipe_dir.name
                if pipe_id not in PIPELINE_ORDER_ALL or (pid, pipe_id) in seen:
                    continue
                ref_p = pipe_dir / "ref_2d.png"
                six_p = pipe_dir / "views_6panel.png"
                if not ref_p.is_file() or not six_p.is_file():
                    continue
                meta = prompts.get(pid, {})
                raw_prompt = meta.get("raw_prompt", pid)
                spec_p = pipe_dir / "spec.json"
                if spec_p.is_file():
                    with contextlib.suppress(OSError, ValueError):
                        sp = json.loads(spec_p.read_text(encoding="utf-8"))
                        if sp.get("raw_prompt"):
                            raw_prompt = str(sp["raw_prompt"])
                found.append(
                    {
                        "product_id": pid,
                        "pipeline_id": pipe_id,
                        "suite": meta.get("suite", "ood_3" if pid.startswith("ood") else "industrial_10"),
                        "raw_prompt": raw_prompt,
                        "run_dir": pipe_dir,
                        "ref_2d": ref_p,
                        "views_6panel": six_p,
                    }
                )
                seen.add((pid, pipe_id))
    return found


def _format_public_run_dir(run_dir: Path, product_id: str, pipeline_id: str, repo_root: Path = ROOT_DIR) -> str:
    """Return a clean repo-relative POSIX run directory (preferring docs/assets/<product>/<pipeline>)."""
    docs_rel = Path("docs") / "assets" / product_id / pipeline_id
    if (repo_root / docs_rel).is_dir():
        return docs_rel.as_posix()
    try:
        return run_dir.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return docs_rel.as_posix()


def build_blind_pack(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    teachers_dir: Path = DEFAULT_TEACHERS_DIR,
    benchmark_json: Path = DEFAULT_BENCHMARK_JSON,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = 20260417,
) -> Path:
    """Compute local deterministic metrics and build anonymized blind_bundle.zip + blind_key.json."""
    runs = discover_completed_runs(results_dir, benchmark_json)
    if not runs:
        raise RuntimeError(f"No completed 3D runs with ref_2d.png + views_6panel.png under {results_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = out_dir / "blind_bundle"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    (bundle_dir / "items").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "pairs").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "teachers").mkdir(parents=True, exist_ok=True)

    # 1. Copy resized 384px Nano Banana teacher studio exemplars
    teacher_files: list[str] = []
    if teachers_dir.is_dir():
        for png in sorted(teachers_dir.glob("prod_*.png")):
            dst = bundle_dir / "teachers" / png.name
            _fit_square(Image.open(png), 384).save(dst, optimize=True)
            teacher_files.append(f"teachers/{png.name}")

    # 2. Anonymize items with deterministic salted hashes and compute local objective metrics
    uv_previews_root = results_dir / "uv_previews"
    key_items: dict[str, dict[str, Any]] = {}
    anon_items: list[dict[str, Any]] = []
    by_prod_pipe: dict[tuple[str, str], dict[str, Any]] = {}

    for rec in runs:
        pid = rec["product_id"]
        pipe_id = rec["pipeline_id"]
        token = hashlib.sha256(f"ft3d-blind-{seed}-{pid}-{pipe_id}".encode()).hexdigest()[:10]
        item_id = f"item_{token}"
        rel_img = f"items/{item_id}.png"
        build_blind_item_image(rec["ref_2d"], rec["views_6panel"], bundle_dir / rel_img)

        border_m = compute_border_metrics(rec["ref_2d"])
        foot_m = compute_footprint_metrics(rec["run_dir"])
        color_m = compute_color_richness(rec["views_6panel"])
        uv_sheet = uv_previews_root / pid / pipe_id / "views_6panel.png"
        uv_color_m = compute_color_richness(uv_sheet) if uv_sheet.is_file() else None

        local_metrics = {
            **border_m,
            **foot_m,
            **color_m,
            "uv_preview_color_richness": uv_color_m["color_richness_score"] if uv_color_m else None,
        }
        key_items[item_id] = {
            "product_id": pid,
            "pipeline_id": pipe_id,
            "suite": rec["suite"],
            "raw_prompt": rec["raw_prompt"],
            "run_dir": _format_public_run_dir(rec["run_dir"], pid, pipe_id, repo_root=results_dir.parent),
            "local_metrics": local_metrics,
        }
        anon_items.append(
            {
                "item_id": item_id,
                "raw_prompt": rec["raw_prompt"],
                "image_file": rel_img,
            }
        )
        by_prod_pipe[(pid, pipe_id)] = rec

    # Shuffle anonymized item ordering so order leaks zero pipeline information
    rng = random.Random(seed)
    rng.shuffle(anon_items)

    # 3. Build randomized position-swapped comparison pairs (A|B and B|A)
    all_prods = sorted({r["product_id"] for r in runs})
    key_pairs: dict[str, dict[str, Any]] = {}
    anon_pairs: list[dict[str, Any]] = []
    for comp_name, left_pipe, right_pipe in PAIRWISE_SPECS:
        for pid in all_prods:
            r_left = by_prod_pipe.get((pid, left_pipe))
            r_right = by_prod_pipe.get((pid, right_pipe))
            if not r_left or not r_right:
                continue
            ptok = hashlib.sha256(f"ft3d-pair-{seed}-{comp_name}-{pid}".encode()).hexdigest()[:10]
            pair_id = f"pair_{ptok}"
            # Randomize which pipeline starts as A in the _AB image
            flip = rng.random() < 0.5
            first_rec, second_rec = (r_right, r_left) if flip else (r_left, r_right)
            img_ab = f"pairs/{pair_id}_AB.png"
            img_ba = f"pairs/{pair_id}_BA.png"
            build_blind_pair_image(
                first_rec["ref_2d"], first_rec["views_6panel"],
                second_rec["ref_2d"], second_rec["views_6panel"],
                bundle_dir / img_ab,
            )
            build_blind_pair_image(
                second_rec["ref_2d"], second_rec["views_6panel"],
                first_rec["ref_2d"], first_rec["views_6panel"],
                bundle_dir / img_ba,
            )
            key_pairs[pair_id] = {
                "product_id": pid,
                "comparison": comp_name,
                "target_pipe": left_pipe,
                "baseline_pipe": right_pipe,
                "ab_left_pipe": first_rec["pipeline_id"],
                "ab_right_pipe": second_rec["pipeline_id"],
            }
            anon_pairs.append(
                {
                    "pair_id": pair_id,
                    "raw_prompt": r_left["raw_prompt"],
                    "image_ab": img_ab,
                    "image_ba": img_ba,
                }
            )

    rng.shuffle(anon_pairs)

    # 4. Write STRICTLY anonymized manifest_anon.json inside bundle & private blind_key.json outside
    manifest_anon = {
        "schema": "formtwin3d_blind_judge_manifest_v1",
        "teacher_files": teacher_files,
        "item_count": len(anon_items),
        "pair_count": len(anon_pairs),
        "items": anon_items,
        "pairs": anon_pairs,
    }
    (bundle_dir / "manifest_anon.json").write_text(json.dumps(manifest_anon, indent=2), encoding="utf-8")

    blind_key = {
        "seed": seed,
        "item_count": len(key_items),
        "pair_count": len(key_pairs),
        "items": key_items,
        "pairs": key_pairs,
    }
    key_path = out_dir / "blind_key.json"
    key_path.write_text(json.dumps(blind_key, indent=2), encoding="utf-8")

    # 5. Zip strictly blind_bundle/ (NEVER include blind_key.json!)
    zip_path = out_dir / "blind_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fpath in sorted(bundle_dir.rglob("*")):
            if fpath.is_file():
                zf.write(fpath, fpath.relative_to(bundle_dir).as_posix())

    print(
        f"[style_eval] Built blind bundle: {zip_path} ({zip_path.stat().st_size / (1024 * 1024):.2f} MB) | "
        f"{len(anon_items)} items, {len(anon_pairs)} position-swapped pairs, {len(teacher_files)} teachers"
    )
    print(f"[style_eval] Local key (NEVER uploaded): {key_path}")
    return zip_path


# =============================================================================
# SUBCOMMAND B: --colab-worker (Remote GPU: CLIP-ViT-L/14 + Blind Qwen2.5-VL-7B)
# =============================================================================
def _parse_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first JSON object from model output cleanly."""
    text = raw_text.strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        text = m.group(0)
    return json.loads(text)


def run_gpu_worker(
    bundle_zip: Path | None,
    bundle_dir: Path | None,
    out_json: Path,
    skip_vlm: bool = False,
) -> Path:
    """Execute CLIP Teacher-Style benchmark + Blind Qwen2.5-VL-7B Judge on GPU."""
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, CLIPModel, CLIPProcessor

    t_start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    tmp_ctx = tempfile.TemporaryDirectory(prefix="ft3d_judge_work_") if bundle_zip else None
    try:
        if bundle_zip is not None:
            assert tmp_ctx is not None
            work_dir = Path(tmp_ctx.name)
            with zipfile.ZipFile(bundle_zip, "r") as zf:
                zf.extractall(work_dir)
        elif bundle_dir is not None:
            work_dir = bundle_dir
        else:
            raise ValueError("Provide either --bundle-zip or --bundle-dir")

        manifest = json.loads((work_dir / "manifest_anon.json").read_text(encoding="utf-8"))
        items = manifest["items"]
        pairs = manifest["pairs"]
        teacher_files = manifest.get("teacher_files", [])

        # ---------------------------------------------------------------------
        # 1. CLIP-ViT-L/14 Teacher-Style & Studio Margin Benchmark (~20s)
        # ---------------------------------------------------------------------
        print(f"[worker] Loading openai/clip-vit-large-patch14 on {gpu_name}...")
        clip_id = "openai/clip-vit-large-patch14"
        clip_proc = CLIPProcessor.from_pretrained(clip_id)
        clip_model = CLIPModel.from_pretrained(clip_id).to(device).eval()

        def _encode_images(
            imgs: list[Image.Image],
            proc: Any,
            model: Any,
            batch_size: int = 16,
        ) -> np.ndarray:
            embs = []
            with torch.no_grad():
                for i in range(0, len(imgs), batch_size):
                    inp = proc(images=imgs[i : i + batch_size], return_tensors="pt").to(device)
                    feat = model.get_image_features(**inp)
                    feat = feat / feat.norm(dim=-1, keepdim=True)
                    embs.append(feat.detach().cpu().numpy().astype(np.float32))
            return np.concatenate(embs, axis=0) if embs else np.zeros((0, 768), dtype=np.float32)

        def _encode_texts(texts: list[str], proc: Any, model: Any) -> np.ndarray:
            with torch.no_grad():
                inp = proc(text=texts, padding=True, truncation=True, return_tensors="pt").to(device)
                feat = model.get_text_features(**inp)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                return feat.detach().cpu().numpy().astype(np.float32)

        teacher_imgs = [Image.open(work_dir / tf).convert("RGB") for tf in teacher_files]
        if teacher_imgs:
            t_embs = _encode_images(teacher_imgs, clip_proc, clip_model)
            mu_teacher = t_embs.mean(axis=0)
            mu_teacher = mu_teacher / max(1e-9, float(np.linalg.norm(mu_teacher)))
        else:
            mu_teacher = np.zeros(768, dtype=np.float32)

        pos_t = _encode_texts(STUDIO_POSITIVE_PROMPTS, clip_proc, clip_model).mean(axis=0)
        pos_t = pos_t / max(1e-9, float(np.linalg.norm(pos_t)))
        neg_t = _encode_texts(STUDIO_NEGATIVE_PROMPTS, clip_proc, clip_model).mean(axis=0)
        neg_t = neg_t / max(1e-9, float(np.linalg.norm(neg_t)))

        imgs_2d: list[Image.Image] = []
        imgs_3d: list[Image.Image] = []
        for it in items:
            comp = Image.open(work_dir / it["image_file"]).convert("RGB")
            imgs_2d.append(comp.crop((0, 0, 512, 512)))
            imgs_3d.append(comp.crop((512, 0, 1024, 512)))

        e2d = _encode_images(imgs_2d, clip_proc, clip_model)
        e3d = _encode_images(imgs_3d, clip_proc, clip_model)

        clip_results: dict[str, dict[str, Any]] = {}
        for idx, it in enumerate(items):
            v2 = e2d[idx]
            v3 = e3d[idx]
            clip_results[it["item_id"]] = {
                "clip_teacher_style_2d": round(float(v2 @ mu_teacher), 5),
                "clip_teacher_style_3d": round(float(v3 @ mu_teacher), 5),
                "clip_studio_margin_2d": round(float(v2 @ pos_t - v2 @ neg_t), 5),
                "clip_studio_margin_3d": round(float(v3 @ pos_t - v3 @ neg_t), 5),
                "emb_2d": [round(float(x), 4) for x in v2.tolist()],
                "emb_3d": [round(float(x), 4) for x in v3.tolist()],
            }

        del clip_model, clip_proc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[worker] CLIP Style benchmark finished for {len(items)} items in {time.perf_counter() - t_start:.1f}s.")

        # ---------------------------------------------------------------------
        # 2. Blind VLM-as-a-Judge (Qwen/Qwen2.5-VL-7B-Instruct, 4-bit NF4)
        # ---------------------------------------------------------------------
        vlm_items: dict[str, dict[str, Any]] = {}
        vlm_pairs: dict[str, dict[str, Any]] = {}
        if not skip_vlm:
            from transformers import Qwen2_5_VLForConditionalGeneration

            vlm_id = "Qwen/Qwen2.5-VL-7B-Instruct"
            print(f"[worker] Loading {vlm_id} (4-bit NF4) on {gpu_name}...")
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )
            vlm_proc = AutoProcessor.from_pretrained(vlm_id, min_pixels=256 * 28 * 28, max_pixels=640 * 28 * 28)
            vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                vlm_id,
                quantization_config=bnb_cfg,
                device_map="auto",
            ).eval()

            def _ask_vlm(img_path: Path, prompt_text: str, max_tokens: int = 180) -> str:
                img = Image.open(img_path).convert("RGB")
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ]
                chat_txt = vlm_proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = vlm_proc(text=[chat_txt], images=[img], padding=True, return_tensors="pt").to(vlm_model.device)
                with torch.no_grad():
                    out_ids = vlm_model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
                trimmed = out_ids[:, inputs["input_ids"].shape[1] :]
                return vlm_proc.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

            for idx, it in enumerate(items, 1):
                prompt = RUBRIC_PROMPT_TEMPLATE.format(raw_prompt=it["raw_prompt"])
                raw_out = _ask_vlm(work_dir / it["image_file"], prompt, max_tokens=160)
                try:
                    parsed = _parse_json_object(raw_out)
                except ValueError:
                    parsed = {
                        "style_coherence": 3.0,
                        "studio_isolation": 3.0,
                        "pbr_material_fidelity": 3.0,
                        "geometry_3d_plausibility": 3.0,
                        "rationale": f"Parse fallback: {raw_out[:120]}",
                    }
                vlm_items[it["item_id"]] = {
                    "style_coherence": float(np.clip(float(parsed.get("style_coherence", 3.0)), 1.0, 5.0)),
                    "studio_isolation": float(np.clip(float(parsed.get("studio_isolation", 3.0)), 1.0, 5.0)),
                    "pbr_material_fidelity": float(np.clip(float(parsed.get("pbr_material_fidelity", 3.0)), 1.0, 5.0)),
                    "geometry_3d_plausibility": float(np.clip(float(parsed.get("geometry_3d_plausibility", 3.0)), 1.0, 5.0)),
                    "rationale": str(parsed.get("rationale", ""))[:240],
                }
                if idx % 10 == 0 or idx == len(items):
                    print(f"[worker] Scored {idx}/{len(items)} anonymized items...")

            for idx, pr in enumerate(pairs, 1):
                prompt = PAIRWISE_PROMPT_TEMPLATE.format(raw_prompt=pr["raw_prompt"])
                raw_ab = _ask_vlm(work_dir / pr["image_ab"], prompt, max_tokens=70)
                raw_ba = _ask_vlm(work_dir / pr["image_ba"], prompt, max_tokens=70)
                try:
                    p_ab = _parse_json_object(raw_ab)
                except ValueError:
                    p_ab = {"winner": "TIE", "reason": raw_ab[:100]}
                try:
                    p_ba = _parse_json_object(raw_ba)
                except ValueError:
                    p_ba = {"winner": "TIE", "reason": raw_ba[:100]}
                vlm_pairs[pr["pair_id"]] = {
                    "verdict_ab": str(p_ab.get("winner", "TIE")).strip().upper(),
                    "reason_ab": str(p_ab.get("reason", ""))[:180],
                    "verdict_ba": str(p_ba.get("winner", "TIE")).strip().upper(),
                    "reason_ba": str(p_ba.get("reason", ""))[:180],
                }
                if idx % 10 == 0 or idx == len(pairs):
                    print(f"[worker] Judged {idx}/{len(pairs)} position-swapped pairs...")

        output_payload = {
            "schema": "formtwin3d_judge_raw_v1",
            "gpu_name": gpu_name,
            "clip_model": clip_id,
            "vlm_model": "Qwen/Qwen2.5-VL-7B-Instruct" if not skip_vlm else "skipped",
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "clip_items": clip_results,
            "vlm_items": vlm_items,
            "vlm_pairs": vlm_pairs,
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
        print(f"[worker] Saved judge outputs to {out_json} ({output_payload['elapsed_sec']:.1f}s)")
        return out_json
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# =============================================================================
# SUBCOMMAND C: --aggregate (Local Unblinding + FTQI 3-Profile Sensitivity)
# =============================================================================
def _load_metrics_lookup(results_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for csv_p in (results_dir / "metrics.csv", results_dir / "p3plus" / "metrics_p3plus.csv"):
        if not csv_p.is_file():
            continue
        with csv_p.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pid = row.get("product_id", "")
                pipe = row.get("pipeline_id", "")
                if pid and pipe:
                    lookup[(pid, pipe)] = row
    return lookup


def _b(v: Any) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _mean_pairwise_cosine(embs: list[np.ndarray]) -> float:
    """Compute Intra-Fleet Style Cohesion: mean off-diagonal cosine similarity across products."""
    if len(embs) < 2:
        return 0.0
    mat = np.stack(embs, axis=0).astype(np.float64)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(1e-9, norms)
    sim = mat @ mat.T
    n = len(embs)
    triu_idx = np.triu_indices(n, k=1)
    return float(sim[triu_idx].mean())


def _compute_ftqi_axes(row: dict[str, Any]) -> dict[str, float]:
    """Compute transparent normalized [0, 100] sub-indices and 4 weight-profile FTQI scores."""
    vlm_style_100 = 100.0 * (row["vlm_style_coherence"] - 1.0) / 4.0
    clip_teacher_avg = 0.5 * (row["clip_teacher_style_2d"] + row["clip_teacher_style_3d"])
    clip_teacher_100 = 100.0 * float(np.clip((clip_teacher_avg - 0.50) / 0.35, 0.0, 1.0))
    clip_margin_avg = 0.5 * (row["clip_studio_margin_2d"] + row["clip_studio_margin_3d"])
    clip_margin_100 = 100.0 * float(np.clip((clip_margin_avg + 0.05) / 0.20, 0.0, 1.0))
    s_style = 0.50 * vlm_style_100 + 0.30 * clip_teacher_100 + 0.20 * clip_margin_100

    vlm_iso_100 = 100.0 * (row["vlm_studio_isolation"] - 1.0) / 4.0
    s_isolation = 0.40 * vlm_iso_100 + 0.30 * (100.0 * row["studio_bg_purity"]) + 0.30 * (100.0 * row["slab_free_score"])

    vlm_geom_100 = 100.0 * (row["vlm_geometry_3d_plausibility"] - 1.0) / 4.0
    vlm_pbr_100 = 100.0 * (row["vlm_pbr_material_fidelity"] - 1.0) / 4.0
    s_visual3d = 0.40 * vlm_geom_100 + 0.35 * vlm_pbr_100 + 0.25 * (100.0 * row["color_richness_score"])

    wt_100 = 100.0 if row["is_watertight_final"] else 0.0
    stab_100 = 100.0 if row["base_stability_ok"] else 0.0
    nm_hygiene_100 = 100.0 * math.exp(-max(0.0, float(row["non_manifold_edges"])) / 35.0)
    s_geom = 0.45 * wt_100 + 0.35 * stab_100 + 0.20 * nm_hygiene_100

    out = {
        "sub_style": round(s_style, 2),
        "sub_isolation": round(s_isolation, 2),
        "sub_visual3d": round(s_visual3d, 2),
        "sub_geom": round(s_geom, 2),
    }
    for prof_name, w in FTQI_WEIGHT_PROFILES.items():
        val = w["style"] * s_style + w["isolation"] * s_isolation + w["visual3d"] * s_visual3d + w["geom"] * s_geom
        out[f"ftqi_{prof_name}"] = round(val, 2)
    return out


def aggregate_judge_outputs(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    raw_json_path: Path | None = None,
) -> Path:
    """Unblind judge_raw_outputs.json, merge metrics, and write style_benchmark_summary.json + CSV."""
    key_path = out_dir / "blind_key.json"
    judge_path = raw_json_path or (out_dir / "judge_raw_outputs.json")
    if not key_path.is_file():
        raise FileNotFoundError(f"Missing blind key: {key_path} (run --build-pack first)")
    if not judge_path.is_file():
        raise FileNotFoundError(f"Missing judge output: {judge_path} (run --colab-worker first)")

    blind_key = json.loads(key_path.read_text(encoding="utf-8"))
    judge = json.loads(judge_path.read_text(encoding="utf-8"))
    metrics_lookup = _load_metrics_lookup(results_dir)

    clip_items = judge.get("clip_items", {})
    vlm_items = judge.get("vlm_items", {})
    vlm_pairs = judge.get("vlm_pairs", {})

    rows: list[dict[str, Any]] = []
    embs_2d_by_pipe: dict[str, list[np.ndarray]] = {}
    embs_3d_by_pipe: dict[str, list[np.ndarray]] = {}

    for item_id, info in blind_key["items"].items():
        pid = info["product_id"]
        pipe_id = info["pipeline_id"]
        loc = info["local_metrics"]
        c_rec = clip_items.get(item_id, {})
        v_rec = vlm_items.get(item_id, {})
        m_rec = metrics_lookup.get((pid, pipe_id), {})

        if c_rec.get("emb_2d"):
            embs_2d_by_pipe.setdefault(pipe_id, []).append(np.asarray(c_rec["emb_2d"], dtype=np.float32))
        if c_rec.get("emb_3d"):
            embs_3d_by_pipe.setdefault(pipe_id, []).append(np.asarray(c_rec["emb_3d"], dtype=np.float32))

        row: dict[str, Any] = {
            "product_id": pid,
            "pipeline_id": pipe_id,
            "suite": info["suite"],
            "border_whiteness": _f(loc.get("border_whiteness")),
            "border_uniformity": _f(loc.get("border_uniformity")),
            "studio_bg_purity": _f(loc.get("studio_bg_purity")),
            "footprint_expansion_ratio": _f(loc.get("footprint_expansion_ratio"), 1.0),
            "slab_free_score": _f(loc.get("slab_free_score")),
            "unique_fg_rgb": int(loc.get("unique_fg_rgb", 0)),
            "color_richness_score": _f(loc.get("color_richness_score")),
            "clip_teacher_style_2d": _f(c_rec.get("clip_teacher_style_2d")),
            "clip_teacher_style_3d": _f(c_rec.get("clip_teacher_style_3d")),
            "clip_studio_margin_2d": _f(c_rec.get("clip_studio_margin_2d")),
            "clip_studio_margin_3d": _f(c_rec.get("clip_studio_margin_3d")),
            "vlm_style_coherence": _f(v_rec.get("style_coherence"), 3.0),
            "vlm_studio_isolation": _f(v_rec.get("studio_isolation"), 3.0),
            "vlm_pbr_material_fidelity": _f(v_rec.get("pbr_material_fidelity"), 3.0),
            "vlm_geometry_3d_plausibility": _f(v_rec.get("geometry_3d_plausibility"), 3.0),
            "is_watertight_final": _b(m_rec.get("is_watertight_final")),
            "base_stability_ok": _b(m_rec.get("base_stability_ok")),
            "non_manifold_edges": _f(m_rec.get("non_manifold_edges")),
            "latency_total_sec": _f(m_rec.get("latency_total_sec")),
            "peak_vram_gb": _f(m_rec.get("peak_vram_gb"), 7.7),
            "clip_front_back": _f(m_rec.get("clip_front_back")),
            "legacy_vlm_overall": _f(m_rec.get("vlm_overall_score")),
            "legacy_vlm_back": _f(m_rec.get("vlm_back_consistency")),
        }
        row.update(_compute_ftqi_axes(row))
        rows.append(row)

    rows.sort(key=lambda r: (PIPELINE_ORDER_ALL.index(r["pipeline_id"]) if r["pipeline_id"] in PIPELINE_ORDER_ALL else 99, r["product_id"]))

    # Aggregate per-pipeline summary (mean, sd, se)
    numeric_keys = [
        "border_whiteness", "border_uniformity", "studio_bg_purity",
        "footprint_expansion_ratio", "slab_free_score", "color_richness_score",
        "clip_teacher_style_2d", "clip_teacher_style_3d",
        "clip_studio_margin_2d", "clip_studio_margin_3d",
        "vlm_style_coherence", "vlm_studio_isolation",
        "vlm_pbr_material_fidelity", "vlm_geometry_3d_plausibility",
        "non_manifold_edges", "latency_total_sec", "peak_vram_gb",
        "clip_front_back", "legacy_vlm_overall", "legacy_vlm_back",
        "sub_style", "sub_isolation", "sub_visual3d", "sub_geom",
        "ftqi_balanced", "ftqi_equal", "ftqi_style_focused", "ftqi_cad_focused",
    ]
    by_pipeline: dict[str, dict[str, Any]] = {}
    for pipe_id in PIPELINE_ORDER_ALL:
        grp = [r for r in rows if r["pipeline_id"] == pipe_id]
        if not grp:
            continue
        n = len(grp)
        stats: dict[str, Any] = {
            "n": n,
            "watertight_rate": round(100.0 * sum(r["is_watertight_final"] for r in grp) / n, 2),
            "stability_rate": round(100.0 * sum(r["base_stability_ok"] for r in grp) / n, 2),
            "intra_fleet_cohesion_2d": round(_mean_pairwise_cosine(embs_2d_by_pipe.get(pipe_id, [])), 4),
            "intra_fleet_cohesion_3d": round(_mean_pairwise_cosine(embs_3d_by_pipe.get(pipe_id, [])), 4),
        }
        for k in numeric_keys:
            vals = np.asarray([float(r[k]) for r in grp], dtype=np.float64)
            mean_v = float(vals.mean())
            sd_v = float(vals.std(ddof=1)) if n > 1 else 0.0
            se_v = sd_v / math.sqrt(n) if n > 1 else 0.0
            stats[k] = {"mean": round(mean_v, 4), "sd": round(sd_v, 4), "se": round(se_v, 4)}
        by_pipeline[pipe_id] = stats

    # Unblind position-swapped pairwise verdicts (ONLY decisive win if BOTH A|B and B|A agree!)
    pairwise_summary: dict[str, dict[str, Any]] = {}
    for comp_name, target_p, base_p in PAIRWISE_SPECS:
        matched_ids = [pid for pid, pinfo in blind_key["pairs"].items() if pinfo["comparison"] == comp_name]
        if not matched_ids:
            continue
        target_wins = 0
        base_wins = 0
        ties = 0
        agreed = 0
        details = []
        for pair_id in matched_ids:
            pinfo = blind_key["pairs"][pair_id]
            vres = vlm_pairs.get(pair_id, {})
            v_ab = str(vres.get("verdict_ab", "TIE")).upper()
            v_ba = str(vres.get("verdict_ba", "TIE")).upper()
            # Resolve each pass to actual pipeline name
            ab_winner = (
                pinfo["ab_left_pipe"] if v_ab == "A"
                else (pinfo["ab_right_pipe"] if v_ab == "B" else "TIE")
            )
            ba_winner = (
                pinfo["ab_right_pipe"] if v_ba == "A"
                else (pinfo["ab_left_pipe"] if v_ba == "B" else "TIE")
            )
            if ab_winner == ba_winner:
                agreed += 1
                final_w = ab_winner
            else:
                final_w = "TIE"
            if final_w == target_p:
                target_wins += 1
            elif final_w == base_p:
                base_wins += 1
            else:
                ties += 1
            details.append({"product_id": pinfo["product_id"], "ab": ab_winner, "ba": ba_winner, "final": final_w})

        n_p = len(matched_ids)
        decisive = target_wins + base_wins
        pairwise_summary[comp_name] = {
            "target": target_p,
            "baseline": base_p,
            "n": n_p,
            "target_wins": target_wins,
            "baseline_wins": base_wins,
            "ties": ties,
            "win_rate_pct": round(100.0 * target_wins / max(1, n_p), 1),
            "decisive_win_rate_pct": round(100.0 * target_wins / max(1, decisive), 1) if decisive else 0.0,
            "position_agreement_pct": round(100.0 * agreed / max(1, n_p), 1),
            "details": details,
        }

    summary = {
        "schema": "formtwin3d_style_benchmark_summary_v1",
        "judge_gpu": judge.get("gpu_name", "unknown"),
        "clip_model": judge.get("clip_model", "openai/clip-vit-large-patch14"),
        "vlm_model": judge.get("vlm_model", "Qwen/Qwen2.5-VL-7B-Instruct"),
        "total_runs": len(rows),
        "ftqi_weight_profiles": FTQI_WEIGHT_PROFILES,
        "by_pipeline": by_pipeline,
        "pairwise": pairwise_summary,
    }
    sum_path = out_dir / "style_benchmark_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = out_dir / "style_benchmark_rows.csv"
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"[style_eval] Saved aggregated summary: {sum_path} & {csv_path} ({len(rows)} runs)")
    return sum_path


# =============================================================================
# SUBCOMMAND D: --self-test (Isolated End-to-End Verification)
# =============================================================================
def run_self_test() -> None:
    """Validate --build-pack + synthetic blind unblinding + --aggregate in an isolated temp dir."""
    print("=== Running eval_style_and_judge.py --self-test (isolated temp workspace) ===")
    with tempfile.TemporaryDirectory(prefix="ft3d_style_test_") as tmp:
        tmp_path = Path(tmp)
        res_dir = tmp_path / "results"
        out_dir = tmp_path / "style_eval"
        teach_dir = tmp_path / "teachers"
        teach_dir.mkdir(parents=True, exist_ok=True)
        for i in range(1, 5):
            Image.new("RGB", (256, 256), (253, 253, 253)).save(teach_dir / f"prod_{i:02d}.png")

        # Synthesize minimal P0, P1, P2, P3, P3_PLUS + OOD, OOD_ADAPTIVE runs
        box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
        slab_box = trimesh.util.concatenate(
            [box, trimesh.creation.box(extents=[3.0, 0.04, 3.0]).apply_translation([0, -0.52, 0])]
        )
        metrics_rows = []
        p3plus_rows = []
        for pid in ("p01_speaker", "p03_espresso"):
            for pipe_id, bg, wt, stab, nm, mesh_obj in [
                ("P0", (130, 120, 110), False, False, 42, slab_box),
                ("P1", (210, 210, 210), False, False, 80, slab_box),
                ("P2", (250, 250, 250), False, False, 16, slab_box),
                ("P3", (252, 252, 252), True, True, 20, slab_box),
                ("P3_PLUS", (255, 255, 255), True, True, 4, box),
            ]:
                rdir = (res_dir / "p3plus" / "runs" / pid / pipe_id) if pipe_id == "P3_PLUS" else (res_dir / "runs" / pid / pipe_id)
                rdir.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (256, 256), bg).save(rdir / "ref_2d.png")
                Image.new("RGB", (1080, 792), (245, 245, 245)).save(rdir / "views_6panel.png")
                mesh_obj.export(rdir / "mesh_final_uv.glb")
                row = {
                    "product_id": pid,
                    "pipeline_id": pipe_id,
                    "is_watertight_final": wt,
                    "base_stability_ok": stab,
                    "non_manifold_edges": nm,
                    "latency_total_sec": 550 if pipe_id == "P0" else (950 if pipe_id == "P3_PLUS" else 680),
                    "peak_vram_gb": 7.7,
                    "clip_front_back": 0.94,
                    "vlm_overall_score": 3.8,
                    "vlm_back_consistency": 3.5,
                }
                (p3plus_rows if pipe_id == "P3_PLUS" else metrics_rows).append(row)

        for csv_p, rlist in ((res_dir / "metrics.csv", metrics_rows), (res_dir / "p3plus" / "metrics_p3plus.csv", p3plus_rows)):
            csv_p.parent.mkdir(parents=True, exist_ok=True)
            with csv_p.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rlist[0].keys()))
                w.writeheader()
                w.writerows(rlist)

        zip_path = build_blind_pack(res_dir, teach_dir, DEFAULT_BENCHMARK_JSON, out_dir, seed=7)
        assert zip_path.is_file()
        # Verify ZERO leaked pipeline_id tokens inside manifest_anon.json
        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            assert "blind_key.json" not in names, "Private blind_key.json leaked into zip!"
            anon_txt = zf.read("manifest_anon.json").decode("utf-8")
            for forbidden in ("P0", "P1", "P2", "P3", "P3_PLUS", "p01_speaker"):
                assert f'"{forbidden}"' not in anon_txt, f"Leaked {forbidden} in manifest_anon.json!"

        # Generate mock judge_raw_outputs.json testing position-swap tie-breaking & FTQI ranking
        key = json.loads((out_dir / "blind_key.json").read_text(encoding="utf-8"))
        score_map = {
            "P0": (2.1, 1.8, 2.5, 2.3, 0.56, 0.54, -0.02),
            "P1": (2.8, 3.0, 2.7, 2.6, 0.64, 0.60, 0.03),
            "P2": (4.1, 3.8, 3.1, 3.2, 0.78, 0.72, 0.11),
            "P3": (4.2, 3.6, 3.4, 3.8, 0.80, 0.75, 0.12),
            "P3_PLUS": (4.5, 4.7, 4.4, 4.3, 0.83, 0.81, 0.15),
        }
        rng = np.random.default_rng(123)
        clip_mock, vlm_mock, pair_mock = {}, {}, {}
        for iid, info in key["items"].items():
            sc, iso, pbr, g3, t2, t3, mg = score_map[info["pipeline_id"]]
            base_vec = np.ones(16, dtype=np.float32) + rng.normal(0, 0.05 if info["pipeline_id"] != "P0" else 0.4, 16)
            clip_mock[iid] = {
                "clip_teacher_style_2d": t2,
                "clip_teacher_style_3d": t3,
                "clip_studio_margin_2d": mg,
                "clip_studio_margin_3d": mg - 0.01,
                "emb_2d": base_vec.tolist(),
                "emb_3d": base_vec.tolist(),
            }
            vlm_mock[iid] = {
                "style_coherence": sc,
                "studio_isolation": iso,
                "pbr_material_fidelity": pbr,
                "geometry_3d_plausibility": g3,
                "rationale": "Self-test synthetic judge output.",
            }
        for pair_id, pinfo in key["pairs"].items():
            # Target wins consistently across BOTH swapped orderings
            if pinfo["ab_left_pipe"] == pinfo["target_pipe"]:
                pair_mock[pair_id] = {"verdict_ab": "A", "verdict_ba": "B"}
            else:
                pair_mock[pair_id] = {"verdict_ab": "B", "verdict_ba": "A"}

        raw_p = out_dir / "judge_raw_outputs.json"
        raw_p.write_text(
            json.dumps(
                {
                    "gpu_name": "NVIDIA L4",
                    "clip_model": "openai/clip-vit-large-patch14",
                    "vlm_model": "Qwen/Qwen2.5-VL-7B-Instruct",
                    "clip_items": clip_mock,
                    "vlm_items": vlm_mock,
                    "vlm_pairs": pair_mock,
                }
            ),
            encoding="utf-8",
        )
        sum_p = aggregate_judge_outputs(res_dir, out_dir, raw_p)
        summary = json.loads(sum_p.read_text(encoding="utf-8"))
        bp = summary["by_pipeline"]
        for prof in ("ftqi_balanced", "ftqi_equal", "ftqi_style_focused", "ftqi_cad_focused"):
            vals = [bp[p][prof]["mean"] for p in ("P0", "P1", "P2", "P3", "P3_PLUS")]
            assert vals == sorted(vals) and vals[-1] > vals[0], f"Non-monotonic {prof}: {vals}"
        assert summary["pairwise"]["P2_vs_P0"]["win_rate_pct"] == 100.0
        assert summary["pairwise"]["P3_PLUS_vs_P3"]["position_agreement_pct"] == 100.0
        print("  [VERIFIED] Anonymization, position-swap de-biasing, Intra-Fleet Cohesion, & 4-profile FTQI monotonicity OK!")
    print("=== SELF-TEST PASSED ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="FormTwin-3D Style-Aware Evaluation & Blind VLM-as-a-Judge Suite.")
    parser.add_argument("--build-pack", action="store_true", help="Compute local metrics & package anonymized blind_bundle.zip.")
    parser.add_argument("--colab-worker", action="store_true", help="Run CLIP Teacher-Style + Blind Qwen2.5-VL-7B Judge on GPU.")
    parser.add_argument("--aggregate", action="store_true", help="Unblind judge_raw_outputs.json & compute 3-profile FTQI summary.")
    parser.add_argument("--self-test", action="store_true", help="Run isolated end-to-end self-test.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--teachers-dir", type=Path, default=DEFAULT_TEACHERS_DIR)
    parser.add_argument("--benchmark-json", type=Path, default=DEFAULT_BENCHMARK_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--bundle-zip", type=Path, default=None)
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_DIR / "judge_raw_outputs.json")
    parser.add_argument("--skip-vlm", action="store_true", help="Worker option: run CLIP style benchmark only.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
    elif args.build_pack:
        build_blind_pack(args.results_dir, args.teachers_dir, args.benchmark_json, args.out_dir)
    elif args.colab_worker:
        run_gpu_worker(args.bundle_zip, args.bundle_dir, args.out_json, skip_vlm=args.skip_vlm)
    elif args.aggregate:
        aggregate_judge_outputs(args.results_dir, args.out_dir, args.out_json)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
