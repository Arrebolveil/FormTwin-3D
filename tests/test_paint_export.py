import pytest
import trimesh
from PIL import Image

from colab_jobs.paint_export import ensure_painted_glb


def paint_obj(out):
    (out / "mesh_raw.obj").write_text(
        "mtllib mesh_raw.mtl\no product\n"
        "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
        "vt 0 0\nvt 1 0\nvt 0 1\nusemtl Material\nf 1/1 2/2 3/3\n"
    )
    (out / "mesh_raw.mtl").write_text(
        "newmtl Material\nKd 0.8 0.8 0.8\nmap_Kd mesh_raw.png\n"
        "map_Pm metal.png\nmap_Pr rough.png\nmap_Bump -bm 1.0 normal.png\n"
    )
    Image.new("RGB", (8, 8), (163, 81, 19)).save(out / "mesh_raw.png")
    Image.new("L", (8, 8), 37).save(out / "metal.png")
    Image.new("L", (8, 8), 146).save(out / "rough.png")
    Image.new("RGB", (8, 8), (127, 127, 255)).save(out / "normal.png")


@pytest.mark.parametrize("broken_glb", [False, True])
def test_painted_glb_roundtrip(tmp_path, broken_glb):
    paint_obj(tmp_path)
    target = tmp_path / "mesh_raw.glb"
    if broken_glb:
        trimesh.creation.box().export(target)
    assert ensure_painted_glb(tmp_path) == target
    standalone = tmp_path / "standalone"
    standalone.mkdir()
    glb = target.rename(standalone / target.name)
    assert ensure_painted_glb(standalone) == glb
    mesh = trimesh.load(glb, force="mesh", process=False)
    assert len(mesh.faces) == 1 and mesh.visual.uv.shape == (3, 2)
    mat = mesh.visual.material
    assert mat.baseColorTexture.getpixel((0, 0)) == (163, 81, 19)
    assert mat.metallicRoughnessTexture.getpixel((0, 0)) == (255, 146, 37)
    assert mat.normalTexture.getpixel((0, 0)) == (127, 127, 255)


def test_missing_paint_outputs_fail(tmp_path):
    with pytest.raises(FileNotFoundError):
        ensure_painted_glb(tmp_path)
    paint_obj(tmp_path)
    (tmp_path / "mesh_raw.png").unlink()
    with pytest.raises(ValueError, match="map_Kd"):
        ensure_painted_glb(tmp_path)
    assert not (tmp_path / "mesh_raw.glb").exists()


def test_downloaded_smoke_requires_texture(tmp_path):
    from colab_jobs.run_smoke_on_colab import verify_smoke
    from eval_geom.audit_mesh import audit_mesh

    image = Image.new("RGB", (8, 8), (80, 120, 160))
    image.save(tmp_path / "ref_2d.png")
    mesh = trimesh.creation.box()
    path = tmp_path / "mesh_raw.glb"
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=mesh.vertices[:, :2] + 0.5, image=image
    )
    mesh.export(path)
    audit_mesh(path, tmp_path, metrics={"painted": True, "gpu_name": "mock"})
    verify_smoke(tmp_path)
    trimesh.creation.box().export(path)
    with pytest.raises(ValueError, match="texture"):
        verify_smoke(tmp_path)
