import sys

import numpy as np
import pytest
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial

from eval_geom.restore_uv import main, restore_uv


def _pair(folder, *, ambiguous=False):
    # Each raw face has its own UV island. Compacting by position alone
    # would destroy these seams. Change both face order and corner order.
    final = trimesh.creation.box(extents=(1.5, 2, 4))
    final.apply_translation([2, 1, 3])
    raw = final.copy()
    raw.faces = np.vstack((raw.faces[::-1, [1, 0, 2]], [0, 6, 3]))
    if ambiguous:
        raw.faces = np.vstack((raw.faces, raw.faces[0]))
    raw.unmerge_vertices()
    raw.visual = trimesh.visual.TextureVisuals(
        uv=np.arange(len(raw.vertices) * 2).reshape(-1, 2) / 128.0,
        material=PBRMaterial(
            baseColorTexture=Image.new("RGB", (8, 8), (33, 77, 123)),
            metallicRoughnessTexture=Image.new("RGB", (8, 8), (255, 46, 128)),
        ),
    )
    raw.export(folder / "mesh_raw.glb")
    final.export(folder / "mesh_final.glb")
    return raw, final


def test_exact_pbr_export_with_reversed_winding(tmp_path):
    raw, final = _pair(tmp_path)
    originals = {p: p.read_bytes() for p in tmp_path.iterdir()}
    target = restore_uv(tmp_path)
    assert target == tmp_path / "mesh_final_uv.glb"
    assert all(p.read_bytes() == data for p, data in originals.items())
    restored = trimesh.load(target, force="mesh", process=False)
    np.testing.assert_array_equal(restored.triangles, final.triangles)
    np.testing.assert_array_equal(
        restored.visual.uv[restored.faces],
        raw.visual.uv[raw.faces[:-1]][::-1, [1, 0, 2]],
    )
    assert restored.visual.material.baseColorTexture.getpixel((0, 0)) == (33, 77, 123)
    packed = restored.visual.material.metallicRoughnessTexture
    assert packed.getpixel((0, 0)) == (255, 46, 128)
    restored.merge_vertices(merge_tex=True, merge_norm=True)
    assert restored.is_watertight and restored.is_winding_consistent
    assert restored.volume == final.volume
    timestamp = target.stat().st_mtime_ns
    assert restore_uv(tmp_path) == target
    assert target.stat().st_mtime_ns == timestamp


@pytest.mark.parametrize(
    "defect", ["slight_motion", "new_face", "repeated", "ambiguous"]
)
def test_skip_if_matching_is_not_exact(defect, tmp_path):
    _, final = _pair(tmp_path, ambiguous=defect == "ambiguous")
    if defect == "slight_motion":
        final.vertices[0, 0] = np.nextafter(
            np.float32(final.vertices[0, 0]), np.float32(2)
        )
    if defect == "new_face":
        final.faces = np.vstack((final.faces, [1, 4, 7]))
    if defect == "repeated":
        final.faces = np.vstack((final.faces, final.faces[0]))
    final.export(tmp_path / "mesh_final.glb")
    with pytest.raises(ValueError, match="triangle"):
        restore_uv(tmp_path)
    assert not (tmp_path / "mesh_final_uv.glb").exists()


def test_invalid_previous_export_is_preserved_and_reported(
    tmp_path, monkeypatch, capsys
):
    _, final = _pair(tmp_path)
    target = tmp_path / "mesh_final_uv.glb"
    final.export(target)
    existing = target.read_bytes()
    monkeypatch.setattr(sys, "argv", ["restore_uv", str(tmp_path)])
    assert main() == 1
    assert "Skipped" in capsys.readouterr().out
    assert target.read_bytes() == existing
