"""Recover a textured GLB from Hunyuan3D's OBJ/MTL even without Blender."""

from pathlib import Path
from tempfile import TemporaryDirectory

import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial


def _paint_material(material, directory):
    # Missing MTLs can silently produce a synthetic flat image in trimesh.
    base = getattr(material, "image", None)
    if base is None or not base.format:
        raise ValueError("Painted OBJ has no readable map_Kd texture")

    def read_map(key, mode):
        fields = material.kwargs.get(key)
        if fields:
            # Hunyuan's map_Bump includes '-bm 1.0' before the filename.
            with Image.open(directory / fields[-1]) as image:
                return image.convert(mode)

    metallic = read_map("map_pm", "L")
    roughness = read_map("map_pr", "L")
    packed = None
    if metallic or roughness:
        size = (metallic or roughness).size
        white = Image.new("L", size, 255)
        # glTF packs roughness in G and metallic in B.
        packed = Image.merge("RGB", (white, roughness or white, metallic or white))
    return PBRMaterial(
        baseColorTexture=base,
        metallicRoughnessTexture=packed,
        metallicFactor=1.0 if metallic else 0.0,
        roughnessFactor=1.0,
        normalTexture=read_map("map_bump", "RGB"),
    )


def _verify_glb(path):
    scene = trimesh.load(path, force="scene", process=False)
    if not scene.geometry:
        raise ValueError("Painted GLB has no geometry")
    for mesh in scene.geometry.values():
        material = getattr(mesh.visual, "material", None)
        texture = getattr(material, "baseColorTexture", None)
        if not len(mesh.faces) or texture is None or mesh.visual.uv is None:
            raise ValueError("Painted GLB is missing faces, UVs or base texture")
        texture.load()


def ensure_painted_glb(output_dir: Path) -> Path:
    """Prefer valid pipeline output. Rebuild from OBJ if missing or incomplete."""
    target = output_dir / "mesh_raw.glb"
    obj = target.with_suffix(".obj")
    if target.is_file():
        try:
            _verify_glb(target)
            return target
        except Exception:
            if not obj.is_file():
                raise
    if not obj.is_file():
        raise FileNotFoundError(f"Paint produced neither {target} nor {obj}")

    scene = trimesh.load(obj, force="scene", process=False)
    for mesh in scene.geometry.values():
        if getattr(mesh.visual, "uv", None) is None:
            raise ValueError("Painted OBJ has no UVs")
        mesh.visual.material = _paint_material(mesh.visual.material, output_dir)
    with TemporaryDirectory(dir=output_dir) as tmp:
        staged = Path(tmp) / target.name
        scene.export(staged)
        _verify_glb(staged)
        staged.replace(target)
    return target
