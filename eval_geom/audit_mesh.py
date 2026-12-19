"""Z-up geometry. Raw topology welds UV seams. Stability uses repaired geometry."""

import json
import logging
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull, QhullError, cKDTree

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.llm_providers import validate

logger = logging.getLogger(__name__)


def stable(m):
    contact = m.vertices[m.vertices[:, 2] <= m.bounds[0, 2] + 0.05 * m.extents[2], :2]
    if len(contact) < 3 or not m.is_volume:
        return False
    try:
        planes = ConvexHull(contact).equations
    except QhullError:
        return False
    return bool(
        np.all(planes[:, :2] @ m.center_mass[:2] + planes[:, 2] <= 1e-8 * m.scale)
    )


def _weld(original):
    mesh = original.copy()
    if mesh.visual.kind == "texture":
        mesh.visual = mesh.visual.to_color()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    return mesh


def _repair_short_edges(original, mesh, counts):
    """Collapse tiny over-shared edges while keeping separate UV seam vertices."""
    edges = mesh.edges_unique[counts > 2]
    if not len(edges) or (counts == 1).any() or mesh.body_count != 1:
        return None
    # The same positions can occur more than once in a textured GLB. Move
    # every copy together and retain the original corner UVs and PBR maps.
    positions = mesh.vertices.copy()
    for group in trimesh.graph.connected_components(
        edges, nodes=np.unique(edges), engine="scipy"
    ):
        if np.linalg.norm(np.ptp(positions[group], axis=0)) > 0.01 * mesh.scale:
            return None
        positions[group] = positions[group].mean(axis=0)
    candidate = original.copy()
    candidate.vertices[original.faces.ravel()] = positions[mesh.faces.ravel()]
    candidate.update_faces(candidate.nondegenerate_faces())
    if not len(candidate.faces):
        return None
    candidate.remove_unreferenced_vertices()
    welded = _weld(candidate)
    # A sliver can remain attached at just one vertex. Require one sheet
    # connected across edges and limit how much geometry can be discarded.
    components = trimesh.graph.connected_components(
        welded.face_adjacency, nodes=np.arange(len(welded.faces)), engine="scipy"
    )
    main = max(components, key=len)
    if len(main) < 0.995 * len(original.faces):
        return None
    if len(components) > 1:
        candidate.update_faces(main)
        candidate.remove_unreferenced_vertices()
        welded = _weld(candidate)
    if (
        not welded.is_volume
        or welded.euler_number % 2
        or not np.isclose(welded.volume, mesh.volume, rtol=0.001, atol=0)
    ):
        return None
    return welded, candidate


def _face_colors(mesh):
    """Sample PBR base color at UVs, then average the three corners per face."""
    visual = mesh.visual
    if visual.kind == "texture":
        visual = visual.to_color()
        # Some trimesh releases return a detached ColorVisuals instance.
        visual.mesh = mesh
    return np.asarray(visual.face_colors, dtype=np.uint8)


def _transfer_colors(centers, colors, target):
    nearest = cKDTree(centers).query(target.triangles_center)[1]
    target.visual.face_colors = colors[nearest]


def repair(m):
    if m.visual.kind == "texture":
        m = _weld(m)
    m.update_faces(m.nondegenerate_faces() & m.unique_faces())
    m.remove_unreferenced_vertices()
    groups = trimesh.graph.connected_components(
        m.face_adjacency, nodes=np.arange(len(m.faces)), engine="scipy"
    )
    largest = max(map(len, groups))
    m.update_faces(np.concatenate([g for g in groups if len(g) >= 0.01 * largest]))
    m.remove_unreferenced_vertices()
    # A single triangular opening can be closed without optional networkx.
    boundary = m.edges[trimesh.grouping.group_rows(m.edges_sorted, require_count=1)]
    if len(boundary):
        centers = m.triangles_center.copy()
        colors = _face_colors(m).copy()
    if len(boundary) == 3 and len(np.unique(boundary)) == 3 and len(m.faces) >= 3:
        a, b = boundary[0]
        c = next(v for v in boundary.ravel() if v != a and v != b)
        m.faces = np.vstack((m.faces, [b, a, c]))
    elif len(boundary):
        m.fill_holes()
    if len(boundary) and len(centers) != len(m.faces):
        _transfer_colors(centers, colors, m)
    m.fix_normals(multibody=True)
    if not m.is_watertight:
        try:
            import pymeshlab as ml

            centers = m.triangles_center.copy()
            colors = _face_colors(m).copy()
            ms = ml.MeshSet()
            ms.add_mesh(ml.Mesh(vertex_matrix=m.vertices, face_matrix=m.faces))
            ms.meshing_close_holes(maxholesize=100)
            obj = ms.current_mesh()
            candidate = trimesh.Trimesh(obj.vertex_matrix(), obj.face_matrix())
            if len(candidate.faces) and candidate.is_watertight:
                candidate.fix_normals(multibody=True)
                _transfer_colors(centers, colors, candidate)
                return candidate
        except Exception:
            logger.warning("Optional MeshLab repair unavailable", exc_info=True)
    return m


def render(m, out, *, azimuth_offset=0):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure

    size = 360
    vertices = (m.vertices - m.bounds.mean(0)) / m.scale
    colors = _face_colors(m)[:, :3] / 255.0
    renderer = None
    try:
        if sys.platform.startswith("linux"):
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import pyrender as pr

        renderer = pr.OffscreenRenderer(size, size)
        scene = pr.Scene(ambient_light=[0.55] * 3)
        scene.add(pr.Mesh.from_trimesh(m, smooth=False))
    except Exception:
        logger.debug("Offscreen renderer unavailable, using Matplotlib", exc_info=True)
        if renderer is not None:
            renderer.delete()
        renderer = None

    def frame(az, el, wire=False):
        nonlocal renderer
        a, b = np.radians([az + azimuth_offset, el])
        right = np.array([np.cos(a), np.sin(a), 0])
        eye = np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])
        R = np.stack([right, np.cross(eye, right), eye], axis=1)
        if renderer and not wire:
            try:
                pose = np.eye(4)
                pose[:3, :3] = R
                pose[:3, 3] = m.bounds.mean(0) + eye * m.scale * 2
                camera = scene.add(
                    pr.OrthographicCamera(
                        xmag=0.54 * m.scale,
                        ymag=0.54 * m.scale,
                        znear=0.01 * m.scale,
                        zfar=4 * m.scale,
                    ),
                    pose=pose,
                )
                light = scene.add(
                    pr.DirectionalLight(color=np.ones(3), intensity=2), pose=pose
                )
                rgb = renderer.render(scene)[0]
                scene.remove_node(camera)
                scene.remove_node(light)
                return Image.fromarray(rgb)
            except Exception:
                logger.warning(
                    "Offscreen render failed, using Matplotlib", exc_info=True
                )
                renderer.delete()
                renderer = None
        tri = (vertices @ R)[m.faces]
        idx = tri[:, :, 2].mean(1).argsort()
        shade = 0.46 + 0.54 * np.clip((m.face_normals @ R) @ [-0.4, 0.5, 0.76], 0, 1)
        fig = Figure(figsize=(3.6, 3.6), dpi=100)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_axes([0, 0, 1, 1], xlim=(-0.54, 0.54), ylim=(-0.54, 0.54))
        ax.set_axis_off()
        ax.add_collection(
            PolyCollection(
                tri[idx, :, :2],
                facecolors="white" if wire else (colors * shade[:, None])[idx],
                edgecolors="#23374a" if wire else "none",
                linewidths=0.35,
                antialiaseds=wire,
            ),
            autolim=False,
        )
        canvas.draw()
        image = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
        fig.clear()
        return image

    sheet = Image.new("RGB", (3 * size, 2 * (size + 36)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, a, b) in enumerate(
        [
            ("Front", 0, 0),
            ("Back", 180, 0),
            ("Left", -90, 0),
            ("Right", 90, 0),
            ("Top", 0, 90),
            ("Bottom", 0, -90),
        ]
    ):
        x, y = i % 3 * size, i // 3 * (size + 36)
        sheet.paste(frame(a, b), (x, y))
        draw.text(
            (x + 180, y + 375),
            label,
            font=ImageFont.load_default(size=18),
            anchor="mm",
            fill="#23374a",
        )
    sheet.save(out / "views_6panel.png")
    frame(35, 25, True).save(out / "wireframe.png")
    frames = [frame(a, 18) for a in range(0, 360, 15)]
    frames[0].save(
        out / "turntable.gif",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    if renderer:
        renderer.delete()


def audit_mesh(
    path,
    out,
    product_id="speaker",
    pipeline_id="SMOKE",
    iteration=1,
    metrics=None,
    y_up=False,
    apply_repair=True,
):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    m = trimesh.load(path, force="mesh", process=False)
    if not len(m.faces):
        raise ValueError("Empty mesh")
    if y_up:
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    original = m
    m = _weld(original)
    counts = np.bincount(m.edges_unique_inverse.ravel())
    g = {
        "vertex_count": len(m.vertices),
        "face_count": len(m.faces),
        "is_watertight_raw": bool(m.is_watertight),
        "non_manifold_edges": int(sum(counts > 2)),
        "boundary_edges": int(sum(counts == 1)),
        "connected_components": int(m.body_count),
        "euler_number": int(m.euler_number),
        "volume": float(abs(m.volume)),
        "bbox_extents": m.extents.tolist(),
    }
    textured_fix = _repair_short_edges(original, m, counts) if apply_repair else None
    if textured_fix is not None:
        m, final = textured_fix
    elif apply_repair:
        m = repair(m)
        unchanged = (
            g["is_watertight_raw"]
            and len(original.faces) == len(m.faces)
            and original.is_winding_consistent
            and original.volume > 0
        )
        final = original if unchanged else m.copy()
    else:
        final = original
    g.update(is_watertight_repaired=bool(m.is_watertight), base_stability_ok=stable(m))
    # Keep a Z-up mesh for rendering and STL. The GLB must retain its input
    # coordinate frame even when the repaired mesh is also the render mesh.
    exported = final.copy()
    if y_up:
        exported.apply_transform(
            trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
        )
    final_path = out / "mesh_final.glb"
    exported.export(final_path)
    m.export(out / "mesh_printable.stl")
    uv_path = out / "mesh_final_uv.glb"
    visual_source = "original" if not apply_repair else "repaired_colors"
    if apply_repair and original.visual.kind == "texture":
        if final.visual.kind == "texture":
            shutil.copyfile(final_path, uv_path)
            visual_source = (
                "short_edge_uv" if textured_fix is not None else "original_uv"
            )
        else:
            from eval_geom.restore_uv import _remap, restore_uv

            try:
                if Path(path).resolve() == (out / "mesh_raw.glb").resolve():
                    restore_uv(out)
                else:
                    # A caller may have supplied a differently named raw GLB.
                    mapped = _remap(
                        trimesh.load(path, force="mesh", process=False), exported
                    )
                    mapped.export(uv_path)
            except ValueError as exc:
                # Newly closed holes have no original UV triangle. The repair
                # retains the transferred colors, never substitute the raw mesh.
                logger.info("Exact UV restoration unavailable: %s", exc)
            else:
                final = trimesh.load(uv_path, force="mesh", process=False)
                if y_up:
                    final.apply_transform(
                        trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
                    )
                visual_source = "restored_uv"
    # Hunyuan's front faces -X after conversion to Z-up. Rotate the camera
    # for all views without changing exported geometry or the stability test.
    render(final, out, azimuth_offset=-90 if y_up else 0)
    visual = {
        "auditor_model": "not_run",
        "overall_score": 1,
        "front_fidelity": 1,
        "back_consistency": 1,
        "material_cleanliness": 1,
        "structural_plausibility": 1,
        "defects_detected": [],
        "critique_summary": "Geometry only. Ignore visual and CLIP placeholders.",
    }
    report = dict(
        product_id=product_id,
        pipeline_id=pipeline_id,
        iteration=iteration,
        geometry=g,
        visual_audit=visual,
        clip_metrics={
            "ref_to_prompt": 0,
            "multiview_mean": 0,
            "front_back_consistency": 0,
        },
        clip_evaluated=False,
        repair_enabled=apply_repair,
        render_source=visual_source,
        render_visual_kind=final.visual.kind,
        passed=False,
        recommended_actions=["Run visual and CLIP audit"],
        **(metrics or {}),
    )
    validate(report, "mesh_audit")
    (out / "audit.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("out")
    p.add_argument("--y-up", action="store_true")
    audit_mesh(**vars(p.parse_args()))
