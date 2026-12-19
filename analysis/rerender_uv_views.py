#!/usr/bin/env python3
"""Zero-GPU PBR Texture Re-Renderer for FormTwin-3D (.glb -> Studio 6-View & Hero PNGs).

Loads UV-textured glTF meshes (preferring `mesh_final_uv.glb` -> `mesh_raw.glb` ->
`mesh_final.glb`), samples actual 2048x2048 PBR `baseColorTexture` via face-centroid
and vertex UV lookup (falling back cleanly to `visual.to_color()`), and renders crisp
supersampled studio-lit orthographic 6-view contact sheets + front/back 3/4 hero
renders into `results/uv_previews/<product_id>/<pipeline_id>/`.

NEVER modifies or overwrites any file inside `results/runs/`.

Usage:
  python analysis/rerender_uv_views.py --products p03_espresso p05_purifier p08_camera --pipelines P3
  python analysis/rerender_uv_views.py --pipelines P3
  python analysis/rerender_uv_views.py --all
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = ROOT_DIR / "results" / "runs"
DEFAULT_OUT_DIR = ROOT_DIR / "results" / "uv_previews"

SIX_VIEWS = [
    ("Front", 0.0, 0.0),
    ("Back", 180.0, 0.0),
    ("Left", -90.0, 0.0),
    ("Right", 90.0, 0.0),
    ("Top", 0.0, 90.0),
    ("Bottom", 0.0, -90.0),
]


def _load_label_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in (
        "C:/Windows/Fonts/seguisb.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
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


def preferred_textured_glb(run_dir: Path) -> Path | None:
    """Prefer UV-restored GLB first, then textured mesh_raw.glb, then mesh_final.glb."""
    for name in ("mesh_final_uv.glb", "mesh_raw.glb", "mesh_final.glb"):
        p = run_dir / name
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def sample_pbr_face_colors(mesh: trimesh.Trimesh) -> np.ndarray:
    """Return float32 RGB face colors in [0, 1], sampling 2048x2048 baseColorTexture accurately."""
    vis = mesh.visual
    mat = getattr(vis, "material", None)
    uv = getattr(vis, "uv", None)
    tex = None
    if mat is not None:
        tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)

    if tex is not None and uv is not None and len(uv) == len(mesh.vertices):
        tex_img = tex.convert("RGB")
        arr = np.asarray(tex_img, dtype=np.float32) / 255.0
        h, w, _ = arr.shape
        faces = np.asarray(mesh.faces, dtype=np.int64)
        uv_f = np.asarray(uv, dtype=np.float32)[faces]  # (F, 3, 2)
        # Sample centroid + 3 vertices (4-tap box filter per triangle avoids seam flicker)
        uv_c = uv_f.mean(axis=1, keepdims=True)  # (F, 1, 2)
        uv_pts = np.concatenate([uv_f, uv_c], axis=1)  # (F, 4, 2)
        u = np.mod(uv_pts[:, :, 0], 1.0)
        v = 1.0 - np.mod(uv_pts[:, :, 1], 1.0)
        ix = np.clip((u * (w - 1)).round().astype(np.int64), 0, w - 1)
        iy = np.clip((v * (h - 1)).round().astype(np.int64), 0, h - 1)
        sampled = arr[iy, ix]  # (F, 4, 3)
        # Weight centroid higher for clean crisp details
        rgb = 0.50 * sampled[:, 3, :] + 0.50 * sampled[:, :3, :].mean(axis=1)
        factor = getattr(mat, "baseColorFactor", None)
        if factor is not None and len(factor) >= 3:
            fac = np.asarray(factor[:3], dtype=np.float32)
            if fac.max() > 1.0:
                fac = fac / 255.0
            rgb = rgb * fac[None, :]
        return np.clip(rgb, 0.0, 1.0).astype(np.float32)

    if getattr(vis, "kind", None) == "texture":
        vis = vis.to_color()
    fc = getattr(vis, "face_colors", None)
    if fc is not None and len(fc) == len(mesh.faces):
        return np.clip(np.asarray(fc[:, :3], dtype=np.float32) / 255.0, 0.0, 1.0)
    return np.full((len(mesh.faces), 3), 0.72, dtype=np.float32)


def _render_single_view(
    verts: np.ndarray,
    faces: np.ndarray,
    fn: np.ndarray,
    fc: np.ndarray,
    is_closed: bool,
    az_deg: float,
    el_deg: float,
    out_px: int,
    ss_scale: float = 1.6,
    azimuth_offset: float = 0.0,
    lim: float = 0.57,
) -> Image.Image:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure

    ss_px = round(out_px * ss_scale)
    a = np.radians(az_deg + azimuth_offset)
    b = np.radians(el_deg)
    cos_a, sin_a = float(np.cos(a)), float(np.sin(a))
    cos_b, sin_b = float(np.cos(b)), float(np.sin(b))

    right = np.array([cos_a, sin_a, 0.0], dtype=np.float32)
    eye = np.array([sin_a * cos_b, -cos_a * cos_b, sin_b], dtype=np.float32)
    up = np.cross(eye, right)
    rot = np.stack([right, up, eye], axis=1)

    vn = fn @ rot
    n_eff = np.where(vn[:, 2:3] < 0.0, -vn, vn)
    if is_closed:
        vis = vn[:, 2] > -0.10
        f_use = faces[vis]
        n_use = n_eff[vis]
        c_use = fc[vis]
    else:
        f_use = faces
        n_use = n_eff
        c_use = fc

    v_rot = verts @ rot
    tri = v_rot[f_use]
    order = np.argsort(tri[:, :, 2].mean(axis=1))
    tri_s = tri[order, :, :2]
    n_s = n_use[order]
    c_s = c_use[order]

    # Balanced bright studio lighting that preserves rich albedo vibrancy
    key_dir = np.array([-0.36, 0.50, 0.79], dtype=np.float32)
    fill_dir = np.array([0.62, 0.24, 0.75], dtype=np.float32)
    key = np.clip(n_s @ key_dir, 0.0, 1.0)
    fill = np.clip(n_s @ fill_dir, 0.0, 1.0)
    rim = (np.clip(1.0 - np.abs(n_s[:, 2]), 0.0, 1.0) ** 2.3) * np.clip(n_s[:, 1] + 0.25, 0.0, 1.0)
    shade = 0.56 + 0.38 * key + 0.14 * fill + 0.07 * rim
    rgb = np.clip(c_s * shade[:, None], 0.0, 1.0)

    dpi = 100
    fig = Figure(figsize=(ss_px / dpi, ss_px / dpi), dpi=dpi, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], xlim=(-lim, lim), ylim=(-lim, lim))
    ax.set_facecolor("white")
    ax.set_axis_off()
    ax.add_collection(
        PolyCollection(tri_s, facecolors=rgb, edgecolors="none", antialiaseds=False),
        autolim=False,
    )
    canvas.draw()
    im = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
    fig.clear()
    return im.resize((out_px, out_px), Image.Resampling.LANCZOS)


def render_run_uv_previews(
    glb_path: Path,
    out_dir: Path,
    tile_px: int = 420,
    hero_px: int = 640,
) -> dict[str, Any]:
    """Render PBR 6-view sheet + front/back 3/4 hero images for one GLB asset."""
    t0 = time.perf_counter()
    m = trimesh.load(glb_path, force="mesh", process=False)
    if not len(m.faces):
        raise ValueError(f"Empty mesh: {glb_path}")
    # glTF is Y-up -> convert to Z-up cleanly
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))

    fc = sample_pbr_face_colors(m)
    welded = m.copy()
    if getattr(welded.visual, "kind", None) == "texture":
        welded.visual = welded.visual.to_color()
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    is_closed = bool(welded.is_watertight)

    center = m.bounds.mean(0)
    scale = float(m.scale) if m.scale > 1e-9 else 1.0
    verts = ((m.vertices - center) / scale).astype(np.float32)
    faces = np.asarray(m.faces, dtype=np.int32)
    fn = np.asarray(m.face_normals, dtype=np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean 3x2 Studio Orthographic 6-View Contact Sheet
    lbl_h = 38
    sheet = Image.new("RGB", (3 * tile_px, 2 * (tile_px + lbl_h)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = _load_label_font(20)
    for idx, (label, az, el) in enumerate(SIX_VIEWS):
        tile = _render_single_view(verts, faces, fn, fc, is_closed, az, el, out_px=tile_px)
        tx = (idx % 3) * tile_px
        ty = (idx // 3) * (tile_px + lbl_h)
        sheet.paste(tile, (tx, ty))
        draw.text((tx + tile_px // 2, ty + tile_px + 18), label, font=font, anchor="mm", fill=(22, 22, 22))
    # Subtle 1px Swiss hairline grid dividers
    draw.line([(tile_px, 16), (tile_px, sheet.height - 16)], fill=(232, 230, 224), width=1)
    draw.line([(2 * tile_px, 16), (2 * tile_px, sheet.height - 16)], fill=(232, 230, 224), width=1)
    draw.line([(16, tile_px + lbl_h), (sheet.width - 16, tile_px + lbl_h)], fill=(232, 230, 224), width=1)

    sheet_path = out_dir / "views_6panel.png"
    sheet.save(sheet_path)

    # 2. High-res 3/4 Front & Back Hero Studio Renders
    hero_front = _render_single_view(verts, faces, fn, fc, is_closed, az_deg=32.0, el_deg=18.0, out_px=hero_px, lim=0.58)
    hero_back = _render_single_view(verts, faces, fn, fc, is_closed, az_deg=212.0, el_deg=18.0, out_px=hero_px, lim=0.58)
    front_path = out_dir / "hero_front.png"
    back_path = out_dir / "hero_back.png"
    hero_front.save(front_path)
    hero_back.save(back_path)

    return {
        "glb": str(glb_path),
        "views_6panel": str(sheet_path),
        "hero_front": str(front_path),
        "hero_back": str(back_path),
        "faces": len(faces),
        "mean_rgb": [round(float(x), 3) for x in fc.mean(axis=0)],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _worker(job: tuple[str, str, int, int]) -> dict[str, Any]:
    glb_str, out_str, tile_px, hero_px = job
    return render_run_uv_previews(Path(glb_str), Path(out_str), tile_px=tile_px, hero_px=hero_px)


def discover_jobs(
    source_dir: Path,
    out_root: Path,
    products: list[str] | None,
    pipelines: list[str] | None,
) -> list[tuple[str, str, int, int]]:
    jobs: list[tuple[str, str, int, int]] = []
    if not source_dir.exists():
        return jobs
    for prod_dir in sorted(p for p in source_dir.iterdir() if p.is_dir()):
        pid = prod_dir.name
        if products and pid not in products:
            continue
        for pipe_dir in sorted(p for p in prod_dir.iterdir() if p.is_dir()):
            pipe_id = pipe_dir.name
            if pipelines and pipe_id not in pipelines:
                continue
            glb = preferred_textured_glb(pipe_dir)
            if glb is None:
                continue
            jobs.append((str(glb), str(out_root / pid / pipe_id), 420, 640))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-GPU PBR UV texture re-renderer into results/uv_previews/.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--products", nargs="+", default=None, help="Filter specific product IDs (e.g. p03_espresso).")
    parser.add_argument("--pipelines", nargs="+", default=["P3"], help="Filter specific pipeline IDs (default: P3).")
    parser.add_argument("--all", action="store_true", help="Render every available product and pipeline.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    pipelines = None if args.all else args.pipelines
    jobs = discover_jobs(args.source_dir, args.out_dir, args.products, pipelines)
    if not jobs:
        print(f"[uv_rerender] No textured GLBs found under {args.source_dir}")
        return

    t0 = time.perf_counter()
    print(f"[uv_rerender] Rendering {len(jobs)} PBR UV preview sets into {args.out_dir} ...")
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            results = list(pool.map(_worker, jobs))
    else:
        results = [_worker(j) for j in jobs]

    for r in results:
        print(f"  [OK] {Path(r['views_6panel']).parent.relative_to(args.out_dir)}  faces={r['faces']:,}  rgb={r['mean_rgb']}  ({r['elapsed_s']:.1f}s)")
    print(f"[uv_rerender] Completed {len(results)} assets in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
