"""Export a PBR copy of a repair whose triangles all exist in the raw GLB."""

import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial


def _mesh(source):
    scene = trimesh.load(source, file_type="glb", force="scene", process=False)
    parts = scene.dump()
    if len(parts) != 1 or not isinstance(parts[0], trimesh.Trimesh):
        raise ValueError("Expected a single mesh")
    mesh = parts[0]
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("Missing triangles or invalid positions")
    return mesh


def _texture(mesh):
    visual = mesh.visual
    if (
        visual.kind != "texture"
        or not isinstance(visual.material, PBRMaterial)
        or visual.material.baseColorTexture is None
        or visual.uv is None
        or visual.uv.shape != (len(mesh.vertices), 2)
        or not np.isfinite(visual.uv).all()
    ):
        raise ValueError("Expected PBR material, base texture and valid UVs")
    return visual


def _remap(raw, final):
    visual = _texture(raw)
    # Assign equal coordinates a common integer ID, without snapping or a
    # distance tolerance. Preserve separate raw vertex indices at UV seams.
    _, ids = np.unique(
        np.vstack((raw.vertices, final.vertices)), axis=0, return_inverse=True
    )
    src, dst = np.split(ids.ravel(), [len(raw.vertices)])
    positions = src[raw.faces]
    canonical = np.take_along_axis(raw.faces, positions.argsort(axis=1), axis=1)
    lookup = defaultdict(list)
    for key, corners in zip(np.sort(positions).tolist(), canonical, strict=True):
        lookup[tuple(key)].append(corners)

    # Map each sorted triple back into the final face's own corner order.
    targets = dst[final.faces]
    matched = np.empty_like(final.faces)
    for i, key in enumerate(np.sort(targets).tolist()):
        options = lookup.get(tuple(key))
        if not options or len(set(key)) != 3:
            raise ValueError(f"Final triangle {i} has no exact unique-corner match")
        corners = options.pop()
        if any(
            not np.array_equal(visual.uv[corners], visual.uv[other])
            for other in options
        ):
            raise ValueError(f"Ambiguous UVs on coincident triangle {i}")
        matched[i] = corners
    mapped = np.take_along_axis(
        matched, targets.argsort(axis=1).argsort(axis=1), axis=1
    )
    used, faces = np.unique(mapped, return_inverse=True)
    return trimesh.Trimesh(
        vertices=raw.vertices[used],
        faces=faces.reshape((-1, 3)),
        visual=trimesh.visual.TextureVisuals(
            uv=visual.uv[used], material=visual.material.copy()
        ),
        process=False,
    )


def _topology(mesh):
    welded = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    return (
        len(welded.vertices),
        welded.euler_number,
        welded.body_count,
        welded.is_watertight,
        welded.is_winding_consistent,
    )


def _verify(final, mapped, reloaded):
    if not np.array_equal(final.triangles, reloaded.triangles):
        raise ValueError("Export changed triangle positions, order or winding")
    if _topology(final) != _topology(reloaded):
        raise ValueError("Export changed welded topology")
    visual = _texture(reloaded)
    if not np.array_equal(mapped.visual.uv[mapped.faces], visual.uv[reloaded.faces]):
        raise ValueError("Export changed corner UVs")
    for name in (
        "baseColorTexture",
        "metallicRoughnessTexture",
        "normalTexture",
        "emissiveTexture",
        "occlusionTexture",
    ):
        source = getattr(mapped.visual.material, name)
        if source is not None and not np.array_equal(
            source, getattr(visual.material, name)
        ):
            raise ValueError(f"Export changed {name}")


def restore_uv(folder: Path) -> Path:
    """Verify the full GLB round trip in memory before writing a new file."""
    folder = Path(folder)
    target = folder / "mesh_final_uv.glb"
    raw = _mesh(folder / "mesh_raw.glb")
    final = _mesh(folder / "mesh_final.glb")
    mapped = _remap(raw, final)
    if target.exists():
        _verify(final, mapped, _mesh(target))
        return target
    data = mapped.export(file_type="glb")
    _verify(final, mapped, _mesh(BytesIO(data)))
    with target.open("xb") as stream:
        stream.write(data)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    failed = False
    for folder in parser.parse_args().folders:
        try:
            print("Verified", restore_uv(folder))
        except (OSError, ValueError) as error:
            print("Skipped", folder, error)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
