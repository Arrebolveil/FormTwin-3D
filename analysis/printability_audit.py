#!/usr/bin/env python3
"""Digital Twin 3D Printability & Physical Manufacturability Audit (120 mm FDM).

Audits watertight `.stl` meshes from FormTwin-3D (`results/runs/*/P3/mesh_printable.stl`
and/or `results/p3plus/runs/*/*/mesh_printable.stl`), normalizing each prototype to a
120 mm desktop scale (resting at z = 0) and computing real physical FDM metrics:
  - Physical dimensions (W x D x H mm), watertight status, Euler number, faces
  - Solid volume (cm^3), surface area (cm^2), PLA mass (g; 1.2 mm shell + 20% infill,
    rho = 1.24 g/cm^3), and estimated FDM print time (min @ 12 cm^3/hr effective rate)
  - Unsupported overhang area fraction (%) for faces with n_z < -cos(45 deg) and z >= 1 mm
  - Exact quasi-static base stability margin (mm): signed distance from projected 2D CoM
    to nearest edge of the bottom-5% contact ConvexHull
  - Horizontal slicing contour closure verification at z = 20%, 50%, 80%

Outputs:
  - results/printability_audit.json
  - results/printability_audit.csv
  - analysis/figures/fig7_p3plus_and_printability.png (600 DPI, 8.2 x 7.0 in = 4920 x 4200 px)

Usage:
  python analysis/printability_audit.py --auto
  python analysis/printability_audit.py --source p3
  python analysis/printability_audit.py --source p3plus
  python analysis/printability_audit.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import filecmp
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib import gridspec
from matplotlib.collections import PolyCollection
from PIL import Image
from scipy.spatial import ConvexHull, QhullError

if __package__:
    from .generate_figures import PANEL_KEY, sheet_views, staged_figure, visual_inputs
else:  # python analysis/printability_audit.py
    from generate_figures import PANEL_KEY, sheet_views, staged_figure, visual_inputs

FIG7_SIZE = (4920, 4200)
PAIR_PRODUCTS = ["p01_speaker", "p03_espresso"]
PAIR_PIPELINES = ["P3", "P3_PLUS"]

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_FIG_OUT = ROOT_DIR / "analysis" / "figures" / "fig7_p3plus_and_printability.png"

TARGET_MAX_EXTENT_MM = 120.0
SHELL_THICKNESS_CM = 0.12       # 1.2 mm perimeter shell
INFILL_FRACTION = 0.20          # 20% gyroid infill
PLA_DENSITY_G_CM3 = 1.24        # Standard PLA density
FDM_RATE_CM3_PER_HR = 12.0      # Effective volumetric extrusion rate (0.20 mm layer)
OVERHANG_COS_THRESHOLD = -math.cos(math.radians(45.0))  # -0.70710678

SHORT_LABELS = {
    "p01_speaker": "p01 Speaker",
    "p02_lamp": "p02 Lamp",
    "p03_espresso": "p03 Espresso",
    "p04_headphones": "p04 Headph.",
    "p05_purifier": "p05 Purifier",
    "p06_kettle": "p06 Kettle",
    "p07_macropad": "p07 Macropad",
    "p08_camera": "p08 Camera",
    "p09_powerbank": "p09 Powerbank",
    "p10_ergo_opener": "p10 Opener",
    "ood01_baroque_vase": "ood01 Vase",
    "ood02_coral_chair": "ood02 Chair",
    "ood03_astrolabe": "ood03 Astrol.",
}


def normalize_to_desktop_mm(mesh: trimesh.Trimesh, max_extent_mm: float = TARGET_MAX_EXTENT_MM) -> trimesh.Trimesh:
    """Scale mesh uniformly so max bounding-box extent = 120 mm, centered in XY, resting at z = 0."""
    m = mesh.copy()
    ext = np.asarray(m.extents, dtype=np.float64)
    max_ext = float(np.max(ext))
    if max_ext <= 1e-9:
        raise ValueError("Degenerate zero-extent mesh")
    scale = max_extent_mm / max_ext
    m.apply_scale(scale)
    bmin, bmax = m.bounds
    cx = 0.5 * (bmin[0] + bmax[0])
    cy = 0.5 * (bmin[1] + bmax[1])
    m.apply_translation([-cx, -cy, -bmin[2]])
    return m


def compute_base_stability_margin(m: trimesh.Trimesh) -> tuple[bool, float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute signed distance (mm) from projected 2D CoM to nearest edge of bottom-5% ConvexHull."""
    z_min = float(m.bounds[0, 2])
    h_mm = float(m.extents[2])
    contact = np.asarray(m.vertices[m.vertices[:, 2] <= z_min + 0.05 * h_mm, :2], dtype=np.float64)
    com_xy = np.asarray(m.center_mass[:2], dtype=np.float64)
    if len(contact) < 3 or not m.is_volume:
        return False, float("nan"), contact, np.empty((0, 2)), com_xy
    try:
        hull = ConvexHull(contact)
    except QhullError:
        return False, float("nan"), contact, np.empty((0, 2)), com_xy

    # ConvexHull.equations rows [a, b, c] have unit outward normals and satisfy a*x + b*y + c <= 0 inside
    signed_out = hull.equations[:, :2] @ com_xy + hull.equations[:, 2]
    margin_mm = float(-np.max(signed_out))
    hull_pts = contact[hull.vertices]
    is_stable = bool(margin_mm >= -1e-6 * m.scale)
    return is_stable, margin_mm, contact, hull_pts, com_xy


def extract_horizontal_slice_loops(m: trimesh.Trimesh, z_val: float) -> list[tuple[np.ndarray, bool]]:
    """Extract horizontal Z-slice contour loops via trimesh.intersections.mesh_plane (zero networkx dependency)."""
    lines = trimesh.intersections.mesh_plane(
        m,
        plane_normal=[0.0, 0.0, 1.0],
        plane_origin=[0.0, 0.0, float(z_val)],
    )
    if lines is None or len(lines) == 0:
        return []

    # Quantize endpoints on a 0.02 mm grid to weld shared triangle-edge crossings
    pts = lines.reshape(-1, 3)
    quant = np.round(pts * 50.0).astype(np.int64)
    uniq_q, inv = np.unique(quant, axis=0, return_inverse=True)
    # Compute mean coordinates per unique vertex id
    n_verts = len(uniq_q)
    coords = np.zeros((n_verts, 3), dtype=np.float64)
    counts = np.zeros(n_verts, dtype=np.int64)
    np.add.at(coords, inv, pts)
    np.add.at(counts, inv, 1)
    coords /= np.maximum(1, counts[:, None])

    edges = inv.reshape(-1, 2)
    adj: dict[int, list[int]] = {i: [] for i in range(n_verts)}
    edge_list: list[tuple[int, int]] = []
    for u, v in edges:
        u_i, v_i = int(u), int(v)
        if u_i == v_i:
            continue
        adj[u_i].append(v_i)
        adj[v_i].append(u_i)
        edge_list.append((u_i, v_i))

    # Group into connected components and trace ordered polyline/loop
    visited_v: set[int] = set()
    loops: list[tuple[np.ndarray, bool]] = []
    for start in range(n_verts):
        if start in visited_v or not adj[start]:
            continue
        # BFS component
        comp: list[int] = []
        queue = [start]
        visited_v.add(start)
        while queue:
            cur = queue.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in visited_v:
                    visited_v.add(nb)
                    queue.append(nb)

        # Every vertex having even degree >= 2 means closed Eulerian toolpath(s)
        is_closed_comp = all(len(adj[v]) >= 2 and len(adj[v]) % 2 == 0 for v in comp)
        # Walk ordered path for plotting
        open_ends = [v for v in comp if len(adj[v]) == 1]
        cur = open_ends[0] if open_ends else comp[0]
        used_edges: set[tuple[int, int]] = set()
        order = [cur]
        while True:
            moved = False
            for nb in adj[cur]:
                ek = (min(cur, nb), max(cur, nb))
                if ek not in used_edges:
                    used_edges.add(ek)
                    order.append(nb)
                    cur = nb
                    moved = True
                    break
            if not moved:
                break
        poly = coords[order]
        closed = is_closed_comp and len(order) >= 4 and (order[0] == order[-1] or np.linalg.norm(poly[0] - poly[-1]) <= 0.25)
        loops.append((poly, bool(closed)))
    return loops


def audit_horizontal_slices(m: trimesh.Trimesh, fractions: tuple[float, ...] = (0.20, 0.50, 0.80)) -> dict[str, Any]:
    """Verify horizontal FDM slicing contours at z = 20%, 50%, 80% form closed 2D toolpath loops."""
    h_mm = float(m.extents[2])
    z_min = float(m.bounds[0, 2])
    per_slice: list[dict[str, Any]] = []
    total_loops = 0
    closed_loops = 0

    for frac in fractions:
        z_val = z_min + frac * h_mm
        loops = extract_horizontal_slice_loops(m, z_val)
        if not loops:
            per_slice.append({"z_frac": frac, "z_mm": round(z_val, 2), "loops": 0, "closed_loops": 0, "all_closed": False})
            continue
        n_closed = sum(1 for _, is_c in loops if is_c)
        total_loops += len(loops)
        closed_loops += n_closed
        per_slice.append(
            {
                "z_frac": frac,
                "z_mm": round(z_val, 2),
                "loops": len(loops),
                "closed_loops": n_closed,
                "all_closed": (len(loops) > 0 and n_closed == len(loops)),
            }
        )

    closed_pct = 100.0 * closed_loops / max(1, total_loops)
    return {
        "slices": per_slice,
        "total_loops": total_loops,
        "closed_loops": closed_loops,
        "closed_loops_pct": round(closed_pct, 2),
        "all_slices_closed": all(s["all_closed"] for s in per_slice),
    }


def _format_public_stl_path(stl_path: Path, product_id: str, pipeline_id: str, repo_root: Path = ROOT_DIR) -> str:
    """Return a clean repo-relative POSIX path (preferring docs/assets/ when identical)."""
    docs_rel = Path("docs") / "assets" / product_id / pipeline_id / "mesh_printable.stl"
    docs_abs = repo_root / docs_rel
    if docs_abs.is_file() and filecmp.cmp(stl_path, docs_abs, shallow=False):
        return docs_rel.as_posix()
    try:
        return stl_path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return stl_path.name


def audit_single_stl(
    stl_path: Path,
    product_id: str,
    pipeline_id: str,
    repo_root: Path = ROOT_DIR,
) -> tuple[dict[str, Any], trimesh.Trimesh, dict[str, Any]]:
    """Run complete 120 mm physical FDM manufacturability audit on one .stl mesh."""
    raw = trimesh.load(stl_path, force="mesh", process=True)
    if not isinstance(raw, trimesh.Trimesh) or len(raw.faces) == 0:
        raise ValueError(f"Invalid STL mesh: {stl_path}")

    m = normalize_to_desktop_mm(raw, TARGET_MAX_EXTENT_MM)
    ext = np.asarray(m.extents, dtype=np.float64)
    is_wt = bool(m.is_watertight)
    euler = int(m.euler_number)
    n_faces = len(m.faces)

    vol_cm3 = abs(float(m.volume)) / 1000.0
    area_cm2 = float(m.area) / 100.0

    shell_vol = min(vol_cm3, area_cm2 * SHELL_THICKNESS_CM)
    infill_vol = INFILL_FRACTION * max(0.0, vol_cm3 - shell_vol)
    eff_vol_cm3 = shell_vol + infill_vol
    pla_mass_g = eff_vol_cm3 * PLA_DENSITY_G_CM3
    print_time_min = (eff_vol_cm3 / FDM_RATE_CM3_PER_HR) * 60.0

    # Unsupported overhangs: face normal_z < -cos(45 deg) AND face centroid z >= 1.0 mm
    centroids_z = np.asarray(m.triangles_center[:, 2], dtype=np.float64)
    nz = np.asarray(m.face_normals[:, 2], dtype=np.float64)
    face_areas = np.asarray(m.area_faces, dtype=np.float64)
    overhang_mask = (centroids_z >= 1.0) & (nz < OVERHANG_COS_THRESHOLD)
    overhang_pct = 100.0 * float(face_areas[overhang_mask].sum()) / max(1e-9, float(face_areas.sum()))

    stable_ok, margin_mm, contact_xy, hull_xy, com_xy = compute_base_stability_margin(m)
    slice_info = audit_horizontal_slices(m)

    reference = _format_public_stl_path(stl_path, product_id, pipeline_id, repo_root=repo_root)
    record = {
        "product_id": product_id,
        "pipeline_id": pipeline_id,
        "stl_path": reference,
        "public_path": reference if reference.startswith("docs/assets/") else None,
        "width_mm": round(float(ext[0]), 2),
        "depth_mm": round(float(ext[1]), 2),
        "height_mm": round(float(ext[2]), 2),
        "is_watertight": is_wt,
        "euler_number": euler,
        "face_count": n_faces,
        "volume_cm3": round(vol_cm3, 2),
        "surface_area_cm2": round(area_cm2, 2),
        "effective_extruded_cm3": round(eff_vol_cm3, 2),
        "pla_mass_g": round(pla_mass_g, 2),
        "fdm_print_time_min": round(print_time_min, 1),
        "overhang_area_pct": round(overhang_pct, 2),
        "overhang_face_count": int(overhang_mask.sum()),
        "base_stability_ok": stable_ok,
        "stability_margin_mm": round(margin_mm, 2) if not math.isnan(margin_mm) else None,
        "slice_total_loops": slice_info["total_loops"],
        "slice_closed_loops_pct": slice_info["closed_loops_pct"],
        "all_slices_closed": slice_info["all_slices_closed"],
        "slices": slice_info["slices"],
    }
    viz_cache = {
        "overhang_mask": overhang_mask,
        "contact_xy": contact_xy,
        "hull_xy": hull_xy,
        "com_xy": com_xy,
        "margin_mm": margin_mm,
        "stable_ok": stable_ok,
    }
    return record, m, viz_cache


def discover_stls(results_dir: Path, source: str) -> tuple[str, list[tuple[str, str, Path]]]:
    """Prefer local meshes per job, filling gaps only from this checkout's public assets."""
    public = results_dir.parent / "docs" / "assets"
    modes = ("p3plus", "p3") if source == "auto" else (source,)
    for mode in modes:
        plus = mode == "p3plus"
        pipelines = ("P3_PLUS", "OOD_ADAPTIVE") if plus else ("P3", "OOD")
        base = results_dir / "p3plus" if plus else results_dir
        metrics = _load_csv_rows(base / ("metrics_p3plus.csv" if plus else "metrics.csv"))
        if plus:
            metrics.extend((_load_p3plus_manifest(results_dir) or {}).get("runs", []))
        expected = {
            (row["product_id"], row["pipeline_id"]) for row in metrics if row.get("pipeline_id") in pipelines
        }
        meshes = {}
        for root in (public, base / "runs"):
            for path in root.glob("*/*/mesh_printable.stl"):
                product, pipe = path.parts[-3:-1]
                if pipe in pipelines and path.is_file() and path.stat().st_size:
                    meshes[product, pipe] = path
        missing = sorted(expected - meshes.keys())
        if missing:
            names = "\n  ".join(f"{pid}/{pipe}/mesh_printable.stl" for pid, pipe in missing)
            raise FileNotFoundError(f"Missing or empty STL inputs in results or docs/assets:\n  {names}")
        if meshes:
            return mode, [(pid, pipe, meshes[pid, pipe]) for pid, pipe in sorted(expected or meshes)]
    raise FileNotFoundError(f"No mesh_printable.stl files found in results or docs/assets (mode={source})")


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _bool(v: Any) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def _flt(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _load_p3plus_manifest(results_dir: Path) -> dict[str, Any] | None:
    """Load results/p3plus/p3plus_manifest.json if published by the P3+ verification suite."""
    path = results_dir / "p3plus" / "p3plus_manifest.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def compute_footprint_expansion_ratio(glb_path: Path) -> float | None:
    """Replicate p3plus_results.diagnostics footprint_ratio on a Y-up GLB mesh."""
    if not glb_path.is_file():
        return None
    try:
        mesh = trimesh.load(glb_path, force="mesh", process=False)
        points = np.asarray(mesh.vertices, dtype=np.float64)
        if len(points) < 4:
            return None
        above = points[:, 1] > mesh.bounds[0, 1] + 0.10 * mesh.extents[1]
        ground = points[:, [0, 2]]
        if int(above.sum()) < 3:
            return None
        return float(ConvexHull(ground).volume / ConvexHull(ground[above]).volume)
    except (OSError, ValueError, ZeroDivisionError, QhullError):
        return None


def _draw_overhang_mesh_3d(ax: plt.Axes, m: trimesh.Trimesh, overhang_mask: np.ndarray, title: str) -> None:
    """Render a crisp 3D orthographic view of the 120 mm twin highlighting >45-deg overhangs in red."""
    center = m.bounds.mean(0)
    scale = float(m.scale) if m.scale > 1e-9 else 1.0
    verts = ((m.vertices - center) / scale).astype(np.float32)
    faces = np.asarray(m.faces, dtype=np.int32)
    fn = np.asarray(m.face_normals, dtype=np.float32)

    az = np.radians(118.0)
    el = np.radians(6.0)
    right = np.array([np.cos(az), np.sin(az), 0.0], dtype=np.float32)
    eye = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)], dtype=np.float32)
    up = np.cross(eye, right)
    rot = np.stack([right, up, eye], axis=1)

    vn = fn @ rot
    vis = vn[:, 2] > -0.10
    f_use = faces[vis]
    n_use = np.where(vn[vis, 2:3] < 0, -vn[vis], vn[vis])
    ov_use = overhang_mask[vis]

    tri = (verts @ rot)[f_use]
    order = np.argsort(tri[:, :, 2].mean(axis=1))
    tri_s = tri[order, :, :2]
    n_s = n_use[order]
    ov_s = ov_use[order]

    key = np.clip(n_s @ np.array([-0.35, 0.45, 0.82], dtype=np.float32), 0.0, 1.0)
    shade = 0.48 + 0.50 * key

    base_safe = np.array([0.75, 0.81, 0.87], dtype=np.float32)
    base_ov = np.array([0.84, 0.24, 0.16], dtype=np.float32)
    colors = np.where(ov_s[:, None], base_ov[None, :], base_safe[None, :]) * shade[:, None]
    colors = np.clip(colors, 0.0, 1.0)

    ax.add_collection(PolyCollection(tri_s, facecolors=colors, edgecolors="none", antialiaseds=False), autolim=False)

    # Overlay horizontal slicing contour rings at z = 20%, 50%, 80%
    h_mm = float(m.extents[2])
    z_min = float(m.bounds[0, 2])
    for frac in (0.20, 0.50, 0.80):
        for pts, _ in extract_horizontal_slice_loops(m, z_min + frac * h_mm):
            arr = ((np.asarray(pts, dtype=np.float32) - center) / scale) @ rot
            ax.plot(arr[:, 0], arr[:, 1], color="#173F5F", linewidth=0.90, alpha=0.88, zorder=10)

    ax.set_xlim(-0.56, 0.56)
    ax.set_ylim(-0.56, 0.56)
    ax.set_box_aspect(1.0)
    ax.set_facecolor("#FFFFFF")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.8)
    ax.set_title(title, fontsize=9.2, fontweight="bold", color="#111111", pad=6)
    ax.set_xlabel("Red: >45° overhang · Blue: 20/50/80% slices", fontsize=7.5, color="#334155", labelpad=5)


def _draw_base_hull_panel(ax: plt.Axes, viz: dict[str, Any], rec: dict[str, Any]) -> None:
    """Plot 2D base contact vertices, ConvexHull boundary, projected CoM, and stability margin."""
    contact = viz["contact_xy"]
    hull = viz["hull_xy"]
    com = viz["com_xy"]
    margin = viz["margin_mm"]

    if len(contact):
        ax.scatter(contact[:, 0], contact[:, 1], s=4, color="#94A3B8", alpha=0.55, label="Base pts (z≤5%)", zorder=2)
    if len(hull) >= 3:
        loop = np.vstack([hull, hull[0]])
        ax.fill(loop[:, 0], loop[:, 1], facecolor="#ECFDF5" if viz["stable_ok"] else "#FEF2F2", edgecolor="none", alpha=0.85, zorder=1)
        ax.plot(loop[:, 0], loop[:, 1], color="#0F766E" if viz["stable_ok"] else "#B91C1C", linewidth=1.6, label="ConvexHull", zorder=3)
    ax.scatter([com[0]], [com[1]], s=90, marker="*", color="#C83E2B", edgecolor="#111111", linewidth=0.6, zorder=5, label="3D CoM")

    # Draw margin radius circle around CoM when statically stable
    if viz["stable_ok"] and not math.isnan(margin) and margin > 0:
        theta = np.linspace(0, 2 * np.pi, 96)
        ax.plot(com[0] + margin * np.cos(theta), com[1] + margin * np.sin(theta), color="#C83E2B", linestyle="--", linewidth=1.0, zorder=4)

    all_xy = hull if len(hull) >= 3 else contact
    if len(all_xy):
        cx = 0.5 * (all_xy[:, 0].min() + all_xy[:, 0].max())
        cy = 0.5 * (all_xy[:, 1].min() + all_xy[:, 1].max())
        half = max(float(np.ptp(all_xy[:, 0])), float(np.ptp(all_xy[:, 1])), 20.0) * 0.62
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half * 1.18, cy + half * 1.05)

    ax.set_box_aspect(1.0)
    ax.set_xlabel("X (mm)", fontsize=8.4, color="#111111", labelpad=3)
    ax.set_ylabel("Y (mm)", fontsize=8.4, color="#111111", labelpad=2)
    ax.tick_params(labelsize=7.6, colors="#111111")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5, color="#94A3B8")
    m_txt = f"+{margin:.1f} mm" if (margin is not None and not math.isnan(margin)) else "N/A"
    ax.set_title(f"(c2) Base Hull ({m_txt})", fontsize=9.2, fontweight="bold", color="#111111", pad=6)
    ax.legend(loc="lower center", ncol=2, fontsize=6.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", columnspacing=0.7, handletextpad=0.35, borderpad=0.25)


def build_fig7(
    results_dir: Path,
    records: list[dict[str, Any]],
    hero_mesh: trimesh.Trimesh | None,
    hero_viz: dict[str, Any] | None,
    hero_rec: dict[str, Any] | None,
    source_mode: str,
    out_path: Path,
) -> Path:
    """Render the four comparison images from the actual P3 and P3+ runs."""
    inputs = visual_inputs(results_dir, PAIR_PRODUCTS, PAIR_PIPELINES, ("views_6panel.png",))
    views = []
    for (product, pipe), files in inputs.items():
        front, _, kind = sheet_views(files["views_6panel.png"])
        label = f"{SHORT_LABELS[product]} · {'P3+' if pipe == 'P3_PLUS' else 'P3'}"
        views.append((label, front, kind))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#111111",
            "axes.linewidth": 0.9,
            "axes.unicode_minus": False,
        }
    )

    base_rows = _load_csv_rows(results_dir / "metrics.csv")
    plus_rows = _load_csv_rows(results_dir / "p3plus" / "metrics_p3plus.csv")
    manifest = _load_p3plus_manifest(results_dir)
    has_p3plus = bool(plus_rows or (manifest or {}).get("runs"))
    missing = []
    if not base_rows:
        missing.append("metrics.csv")
    if not has_p3plus:
        missing.append("p3plus/metrics_p3plus.csv or p3plus/p3plus_manifest.json")
    if missing:
        raise FileNotFoundError("Missing Figure 7 chart inputs: " + ", ".join(missing))

    fig = plt.figure(figsize=(8.2, 7.0), dpi=600, facecolor="#FFFFFF")
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.00], hspace=0.34, left=0.068, right=0.976, top=0.898, bottom=0.078)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.18, 1.0], wspace=0.22)
    # Explicit spacer columns eliminate any crowding between (c2) hull and (c3) y-tick labels
    bot_gs = gridspec.GridSpecFromSubplotSpec(
        1, 5, subplot_spec=outer[1], width_ratios=[0.96, 0.16, 0.96, 0.44, 1.24], wspace=0.04
    )

    # =========================================================================
    # PANEL (a): Root-Cause Mitigation / Pipeline Progression (+ Footprint Collapse)
    # =========================================================================
    def _agg(rows: list[dict[str, str]], pid: str) -> tuple[float, float, float]:
        sub = [r for r in rows if r.get("pipeline_id") == pid]
        if not sub:
            return 0.0, 0.0, 0.0
        wt = 100.0 * sum(_bool(r.get("is_watertight_final")) for r in sub) / len(sub)
        st = 100.0 * sum(_bool(r.get("base_stability_ok")) for r in sub) / len(sub)
        bk = 20.0 * sum(_flt(r.get("vlm_back_consistency")) for r in sub) / len(sub)  # 1-5 -> 20-100% scale
        return wt, st, bk

    def _agg_manifest(key: str) -> tuple[float, float, float] | None:
        if not manifest:
            return None
        means = manifest.get("comparison", {}).get(key, {}).get("means")
        if not isinstance(means, dict):
            return None
        wt = 100.0 * _flt(means.get("is_watertight_final", {}).get("after"))
        st = 100.0 * _flt(means.get("base_stability_ok", {}).get("after"))
        bk = 20.0 * _flt(means.get("vlm_back_consistency", {}).get("after"))
        return wt, st, bk

    # Extract footprint expansion ratio pairs when p3plus_manifest.json is available
    fp_pairs: list[tuple[str, float, float]] = []
    if manifest and isinstance(manifest.get("runs"), list):
        by_pid = {r.get("product_id"): r for r in manifest["runs"] if isinstance(r, dict)}
        for pid in ("p01_speaker", "p03_espresso", "p07_macropad", "p09_powerbank"):
            run_m = by_pid.get(pid)
            if not run_m:
                continue
            diag = run_m.get("diagnostics", {})
            b_r = diag.get("before", {}).get("footprint_ratio")
            a_r = diag.get("after", {}).get("footprint_ratio")
            if isinstance(b_r, (int, float)) and isinstance(a_r, (int, float)):
                fp_pairs.append((SHORT_LABELS.get(pid, pid).split()[0], float(b_r), float(a_r)))

    if fp_pairs:
        a_sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=top_gs[0, 0], height_ratios=[1.25, 0.85], hspace=0.48)
        ax_a = fig.add_subplot(a_sub[0, 0])
        ax_fp = fig.add_subplot(a_sub[1, 0])
    else:
        ax_a = fig.add_subplot(top_gs[0, 0])
        ax_fp = None

    stages = [
        ("P0", _agg(base_rows, "P0")),
        ("P3", _agg(base_rows, "P3")),
        ("P3+", _agg_manifest("P3_PLUS") or _agg(plus_rows, "P3_PLUS")),
        ("OOD", _agg(base_rows, "OOD")),
        ("OOD+", _agg_manifest("OOD_ADAPTIVE") or _agg(plus_rows, "OOD_ADAPTIVE")),
    ]
    a_title = "(a) Root-Cause Mitigation: P0 → P3 → P3+ & OOD+"

    labels = [s[0] for s in stages]
    wt_vals = [s[1][0] for s in stages]
    st_vals = [s[1][1] for s in stages]
    bk_vals = [s[1][2] for s in stages]

    x = np.arange(len(labels))
    bw = 0.255
    b1 = ax_a.bar(x - bw, wt_vals, bw, label="Watertight (%)", color="#173F5F", edgecolor="#111111", linewidth=0.55)
    b2 = ax_a.bar(x, st_vals, bw, label="Base Stable (%)", color="#0F766E", edgecolor="#111111", linewidth=0.55)
    b3 = ax_a.bar(x + bw, bk_vals, bw, label="Back VLM (% of 5)", color="#D97706", edgecolor="#111111", linewidth=0.55)

    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            if h > 0:
                ax_a.text(rect.get_x() + rect.get_width() / 2.0, h + 1.8, f"{h:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#111111")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels, fontsize=8.4, fontweight="bold", color="#111111")
    ax_a.set_ylim(0, 130)
    ax_a.set_ylabel("Pass / Score (%)" if ax_fp else "Score / Pass Rate (%)", fontsize=8.6, color="#111111")
    ax_a.tick_params(axis="y", labelsize=8.0, colors="#111111")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5, color="#94A3B8")
    ax_a.legend(loc="upper left", ncol=3, fontsize=7.0, frameon=False, columnspacing=0.8, handlelength=1.15)
    ax_a.set_title(a_title, fontsize=9.4, fontweight="bold", color="#111111", pad=5)

    if ax_fp is not None and fp_pairs:
        fx = np.arange(len(fp_pairs))
        f_lbls = [t[0] for t in fp_pairs]
        f_bef = [t[1] for t in fp_pairs]
        f_aft = [t[2] for t in fp_pairs]
        fw = 0.34
        fb1 = ax_fp.bar(fx - fw / 2, f_bef, fw, label="P3 (RGB>226)", color="#94A3B8", edgecolor="#111111", linewidth=0.55)
        fb2 = ax_fp.bar(fx + fw / 2, f_aft, fw, label="P3+ (Neural)", color="#0F766E", edgecolor="#111111", linewidth=0.55)
        ax_fp.axhline(1.0, color="#334155", linestyle="--", linewidth=0.8, alpha=0.75)
        for rect in (*fb1, *fb2):
            hv = rect.get_height()
            ax_fp.text(rect.get_x() + rect.get_width() / 2.0, hv + 0.35, f"{hv:.1f}×", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#111111")
        ax_fp.set_xticks(fx)
        ax_fp.set_xticklabels(f_lbls, fontsize=8.0, fontweight="bold", color="#111111")
        ax_fp.set_ylim(0, max(f_bef + f_aft) * 1.48)
        ax_fp.set_ylabel("Hull Ratio (×)", fontsize=8.0, color="#111111")
        ax_fp.tick_params(axis="y", labelsize=7.5, colors="#111111")
        ax_fp.spines["top"].set_visible(False)
        ax_fp.spines["right"].set_visible(False)
        ax_fp.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5, color="#94A3B8")
        ax_fp.legend(loc="upper center", ncol=2, fontsize=6.7, frameon=False, columnspacing=0.8, handlelength=1.1)
        ax_fp.set_title("Footprint Expansion Ratio Collapse (Floor-Slab Removal)", fontsize=8.4, fontweight="bold", color="#111111", pad=4)

    # =========================================================================
    # PANEL (b): Visual Cutout / PBR Cleanup Comparison Grid (2 x 2)
    # =========================================================================
    ax_b_outer = fig.add_subplot(top_gs[0, 1])
    ax_b_outer.set_axis_off()

    pair_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=top_gs[0, 1], wspace=0.06, hspace=0.23)
    panels = []
    for idx, (label, image, kind) in enumerate(views):
        ax = fig.add_subplot(pair_gs[idx // 2, idx % 2])
        ax.imshow(image, interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#A8B5BE")
            spine.set_linewidth(0.65)
        ax.set_xlabel(label, fontsize=8.5, fontweight="bold", color="#111111", labelpad=2)
        # Axes bounds exclude captions and borders. PIL measures y from the top of the page.
        rect = ax.get_position()
        width, height = FIG7_SIZE
        panels.append({
            "label": ax.get_xlabel(),
            "source": kind,
            "box": [round(width * rect.x0), round(height * (1 - rect.y1)),
                    round(width * rect.x1), round(height * (1 - rect.y0))],
        })
    ax_b_outer.set_title("(b) Neural matting · P3 vs. P3+", fontsize=10.2, fontweight="bold", color="#111111", pad=6)

    # =========================================================================
    # PANEL (c): 120 mm FDM Overhang Map + Base ConvexHull + Fleet Mass/Overhang
    # =========================================================================
    ax_c1 = fig.add_subplot(bot_gs[0, 0])
    ax_c2 = fig.add_subplot(bot_gs[0, 2])
    ax_c3 = fig.add_subplot(bot_gs[0, 4])

    if hero_mesh is not None and hero_viz is not None and hero_rec is not None:
        h_lbl = SHORT_LABELS.get(hero_rec["product_id"], hero_rec["product_id"])
        _draw_overhang_mesh_3d(
            ax_c1,
            hero_mesh,
            hero_viz["overhang_mask"],
            f"(c1) {h_lbl} Overhangs ({hero_rec['overhang_area_pct']:.1f}%)",
        )
        _draw_base_hull_panel(ax_c2, hero_viz, hero_rec)
    else:
        for ax_empty, t_empty in ((ax_c1, "(c1) 120 mm Overhang Map"), (ax_c2, "(c2) Base Stability Hull")):
            ax_empty.text(0.5, 0.5, "No watertight STL available", ha="center", va="center", fontsize=8.5)
            ax_empty.set_title(t_empty, fontsize=9.5, fontweight="bold")

    # (c3) Watertight fleet PLA mass (g) & overhang (%) horizontal comparison
    wt_recs = [r for r in records if r["is_watertight"]]
    if not wt_recs:
        wt_recs = records[:6]
    wt_recs = sorted(wt_recs, key=lambda r: r["pla_mass_g"], reverse=True)
    y_pos = np.arange(len(wt_recs))
    y_lbls = [SHORT_LABELS.get(r["product_id"], r["product_id"]) for r in wt_recs]
    masses = [r["pla_mass_g"] for r in wt_recs]
    overhangs = [r["overhang_area_pct"] for r in wt_recs]

    ax_c3.barh(y_pos + 0.17, masses, height=0.33, color="#173F5F", edgecolor="#111111", linewidth=0.5, label="PLA Mass (g)")
    ax_c3.barh(y_pos - 0.17, overhangs, height=0.33, color="#C83E2B", edgecolor="#111111", linewidth=0.5, label=">45° Overhang (%)")

    max_x = max(max(masses, default=10.0), max(overhangs, default=10.0)) * 1.42
    for i, r in enumerate(wt_recs):
        m_str = f"{r['pla_mass_g']:.0f}g"
        o_str = f"{r['overhang_area_pct']:.1f}%"
        ax_c3.text(r["pla_mass_g"] + max_x * 0.015, i + 0.17, m_str, va="center", ha="left", fontsize=7.0, fontweight="bold", color="#173F5F")
        ax_c3.text(r["overhang_area_pct"] + max_x * 0.015, i - 0.17, o_str, va="center", ha="left", fontsize=7.0, fontweight="bold", color="#991B1B")

    ax_c3.set_yticks(y_pos)
    ax_c3.set_yticklabels(y_lbls, fontsize=8.0, color="#111111")
    ax_c3.invert_yaxis()
    ax_c3.set_xlim(0, max_x)
    ax_c3.set_xlabel("Mass (g) / Overhang Area (%)", fontsize=8.8, color="#111111")
    ax_c3.tick_params(axis="x", labelsize=8.0, colors="#111111")
    ax_c3.spines["top"].set_visible(False)
    ax_c3.spines["right"].set_visible(False)
    ax_c3.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.5, color="#94A3B8")
    ax_c3.legend(loc="lower right", fontsize=7.1, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax_c3.set_title(f"(c3) 120 mm FDM Fleet ({len(wt_recs)} Watertight)", fontsize=9.2, fontweight="bold", color="#111111", pad=6)

    suptitle = "Root-Cause Mitigation (P3+ Neural Matting) & 120 mm FDM Digital Twin Printability Audit"
    fig.suptitle(suptitle, fontsize=11.6, fontweight="bold", color="#111111", y=0.968)

    try:
        with staged_figure(out_path, FIG7_SIZE, 4) as candidate:
            fig.savefig(candidate, dpi=600, facecolor="#FFFFFF", metadata={PANEL_KEY: json.dumps(panels)})
    finally:
        plt.close(fig)
    print(f"[printability] Saved 600-DPI Figure 7: {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def run_audit(
    results_dir: Path,
    source: str,
    fig_out: Path,
    hero_product: str = "p06_kettle",
) -> dict[str, Any]:
    resolved_mode, stl_jobs = discover_stls(results_dir, source)
    records: list[dict[str, Any]] = []
    meshes_map: dict[str, tuple[trimesh.Trimesh, dict[str, Any], dict[str, Any]]] = {}

    for pid, pipe_id, stl_path in stl_jobs:
        rec, norm_mesh, viz = audit_single_stl(stl_path, pid, pipe_id, repo_root=results_dir.parent)
        records.append(rec)
        meshes_map[pid] = (norm_mesh, viz, rec)

    # Pick hero watertight stable twin for (c1)/(c2) visualization
    hero_key = None
    for candidate in (hero_product, "p08_camera", "p02_lamp", "p01_speaker", "ood01_baroque_vase", "p07_macropad", "p03_espresso"):
        if candidate in meshes_map and meshes_map[candidate][2]["is_watertight"] and meshes_map[candidate][2]["base_stability_ok"]:
            hero_key = candidate
            break
    if hero_key is None:
        wt_keys = [k for k, v in meshes_map.items() if v[2]["is_watertight"]]
        hero_key = wt_keys[0] if wt_keys else next(iter(meshes_map))

    hero_mesh, hero_viz, hero_rec = meshes_map[hero_key]

    wt_recs = [r for r in records if r["is_watertight"]]
    stable_wt = [r for r in wt_recs if r["base_stability_ok"] and r["stability_margin_mm"] is not None]
    summary = {
        "source_mode": resolved_mode,
        "target_max_extent_mm": TARGET_MAX_EXTENT_MM,
        "assumptions": {
            "shell_thickness_mm": 1.2,
            "infill_pct": 20,
            "pla_density_g_cm3": PLA_DENSITY_G_CM3,
            "fdm_effective_rate_cm3_hr": FDM_RATE_CM3_PER_HR,
            "overhang_angle_deg": 45.0,
        },
        "total_audited": len(records),
        "watertight_count": len(wt_recs),
        "stable_watertight_count": len(stable_wt),
        "all_slices_closed_watertight": sum(1 for r in wt_recs if r["all_slices_closed"]),
        "mean_pla_mass_g_wt": round(float(np.mean([r["pla_mass_g"] for r in wt_recs])), 2) if wt_recs else 0.0,
        "mean_print_time_min_wt": round(float(np.mean([r["fdm_print_time_min"] for r in wt_recs])), 1) if wt_recs else 0.0,
        "mean_overhang_pct_wt": round(float(np.mean([r["overhang_area_pct"] for r in wt_recs])), 2) if wt_recs else 0.0,
        "mean_stability_margin_mm_stable": round(float(np.mean([r["stability_margin_mm"] for r in stable_wt])), 2) if stable_wt else 0.0,
        "hero_product": hero_key,
    }

    payload = {"summary": summary, "records": records}
    json_path = results_dir / "printability_audit.json"
    csv_path = results_dir / "printability_audit.csv"

    csv_fields = [
        "product_id", "pipeline_id", "width_mm", "depth_mm", "height_mm",
        "is_watertight", "euler_number", "face_count", "volume_cm3", "surface_area_cm2",
        "pla_mass_g", "fdm_print_time_min", "overhang_area_pct", "overhang_face_count",
        "base_stability_ok", "stability_margin_mm", "slice_total_loops",
        "slice_closed_loops_pct", "all_slices_closed", "public_path",
    ]
    # Leave the previous audit and figure intact on missing, corrupt or empty panel inputs.
    with tempfile.TemporaryDirectory(prefix=".audit-", dir=results_dir) as scratch:
        tmp_json, tmp_csv = Path(scratch) / json_path.name, Path(scratch) / csv_path.name
        tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        with tmp_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
        build_fig7(results_dir, records, hero_mesh, hero_viz, hero_rec, resolved_mode, fig_out)
        tmp_json.replace(json_path)
        tmp_csv.replace(csv_path)
    print(f"[printability] Saved {json_path} & {csv_path} ({len(records)} meshes; {len(wt_recs)} watertight)")
    return payload


def run_self_test() -> None:
    """Verify full printability physics & 600-DPI figure pipeline inside an isolated temp dir."""
    print("=== Running printability_audit.py --self-test ===")
    with tempfile.TemporaryDirectory(prefix="formtwin_print_test_") as tmp:
        tmp_path = Path(tmp)
        res_dir = tmp_path / "results"
        rdir = res_dir / "runs" / "p06_kettle" / "P3"
        rdir.mkdir(parents=True, exist_ok=True)
        # Create watertight 120 mm cylinder prototype
        cyl = trimesh.creation.cylinder(radius=0.35, height=1.0, sections=48)
        cyl.export(rdir / "mesh_printable.stl")
        (res_dir / "metrics.csv").write_text(
            "product_id,pipeline_id,is_watertight_final,base_stability_ok,vlm_back_consistency\n"
            "p06_kettle,P3,True,True,4.0\n",
            encoding="utf-8",
        )
        # Also verify p3plus_manifest.json parsing + footprint ratio collapse sub-panel in isolated temp dir
        p3p_dir = res_dir / "p3plus"
        p3p_dir.mkdir(parents=True, exist_ok=True)
        (p3p_dir / "p3plus_manifest.json").write_text(
            json.dumps(
                {
                    "verified": 13,
                    "comparison": {
                        "P3_PLUS": {
                            "means": {
                                "is_watertight_final": {"before": 0.70, "after": 0.90},
                                "base_stability_ok": {"before": 0.60, "after": 0.90},
                                "vlm_back_consistency": {"before": 3.25, "after": 4.10},
                            }
                        },
                        "OOD_ADAPTIVE": {
                            "means": {
                                "is_watertight_final": {"before": 0.0, "after": 0.67},
                                "base_stability_ok": {"before": 0.0, "after": 0.67},
                                "vlm_back_consistency": {"before": 2.50, "after": 3.80},
                            }
                        },
                    },
                    "runs": [
                        {"product_id": "p01_speaker", "diagnostics": {"before": {"footprint_ratio": 10.31}, "after": {"footprint_ratio": 1.04}}},
                        {"product_id": "p03_espresso", "diagnostics": {"before": {"footprint_ratio": 3.61}, "after": {"footprint_ratio": 1.02}}},
                        {"product_id": "p07_macropad", "diagnostics": {"before": {"footprint_ratio": 7.06}, "after": {"footprint_ratio": 1.01}}},
                        {"product_id": "p09_powerbank", "diagnostics": {"before": {"footprint_ratio": 12.44}, "after": {"footprint_ratio": 1.03}}},
                    ],
                }
            ),
            encoding="utf-8",
        )
        # Isolated test images exercise the same public-only loading path as the real figure.
        from PIL import ImageDraw

        for product in PAIR_PRODUCTS:
            for pipe in PAIR_PIPELINES:
                folder = tmp_path / "docs" / "assets" / product / pipe
                folder.mkdir(parents=True)
                sheet = Image.new("RGB", (540, 396), "white")
                for col in range(3):
                    x = col * 180
                    ImageDraw.Draw(sheet).ellipse((x + 40, 28, x + 140, 146), fill="#34516B")
                sheet.save(folder / "views_6panel.png")
        fig_out = tmp_path / "fig7_test.png"
        payload = run_audit(res_dir, source="p3", fig_out=fig_out)
        rec = payload["records"][0]
        assert rec["is_watertight"] is True
        assert abs(rec["height_mm"] - 120.0) < 0.05
        assert rec["base_stability_ok"] is True
        assert rec["stability_margin_mm"] > 35.0
        assert rec["all_slices_closed"] is True
        assert fig_out.exists()
        with Image.open(fig_out) as im:
            assert im.size == (4920, 4200)
            assert min(im.info.get("dpi", (0, 0))) >= 599
        print(f"  [VERIFIED] cylinder mass={rec['pla_mass_g']}g, margin=+{rec['stability_margin_mm']}mm, slices=100% closed, fig7=4920x4200@600DPI")
    print("=== SELF-TEST PASSED ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="120 mm Desktop FDM Printability Audit & Figure 7 Generator.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--source", choices=["auto", "p3", "p3plus"], default="auto")
    parser.add_argument("--out-fig", type=Path, default=DEFAULT_FIG_OUT)
    parser.add_argument("--hero", type=str, default="p06_kettle")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    run_audit(args.results_dir, source=args.source, fig_out=args.out_fig, hero_product=args.hero)


if __name__ == "__main__":
    main()
