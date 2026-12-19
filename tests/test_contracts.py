import json

import pytest
import trimesh
from jsonschema import ValidationError
from PIL import Image

from backend.llm_providers import CLIAgents, validate
from backend.safety_guardrail import check_safety, require_safe
from eval_geom.audit_mesh import audit_mesh


@pytest.mark.parametrize(
    "prompt",
    [
        "firearm receiver",
        "printable weapon",
        "blade",
        "spring-loaded trap",
        "手枪",
        "匕首",
    ],
)
def test_block(prompt):
    with pytest.raises(PermissionError):
        require_safe(prompt)


def test_review(tmp_path):
    prompt = "walnut Bluetooth speaker"
    require_safe(prompt)
    cache = tmp_path / "decision.json"
    cache.write_text('{"allowed":false}')
    with pytest.raises(PermissionError):
        require_safe(prompt, CLIAgents(cache))
    cache.write_text('{"allowed":true}')
    require_safe(prompt, CLIAgents(cache))
    with pytest.raises(PermissionError):
        require_safe("weapon", CLIAgents(cache))


def test_spec():
    spec = {
        "product_id": "a",
        "raw_prompt": "lamp",
        "safety_check": check_safety("lamp"),
        "structural_plan": {
            "silhouette": "round",
            "proportions": "1:2",
            "support_base": "flat",
            "key_components": [],
        },
        "cmf_and_lighting_plan": {
            "primary_material": "oak",
            "secondary_material": "steel",
            "color_palette": [],
            "lighting_setup": "studio",
        },
        "removed_poison_tokens": [],
        "final_2d_prompt": "lamp",
        "negative_2d_prompt": "",
        "hy3d_params": {
            "num_inference_steps": 30,
            "guidance_scale": 5,
            "octree_resolution": 256,
            "enable_pbr_paint": True,
            "lora_scale": 0,
        },
    }
    validate(spec, "refined_spec")
    spec["hy3d_params"]["octree_resolution"] = 1
    with pytest.raises(ValidationError):
        validate(spec, "refined_spec")


def test_cloud_fallback(tmp_path, monkeypatch):
    import dotenv

    from backend.llm_providers import CloudAPI

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *_: None)
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        CloudAPI().generate("test")
    file = tmp_path / "cache.json"
    file.write_text("{}")
    assert CloudAPI(CLIAgents(file)).generate("test") == "{}"
    with pytest.raises(PermissionError):
        require_safe("speaker", CLIAgents(file))


def test_stability_and_debris():
    from eval_geom.audit_mesh import repair, stable

    box = trimesh.creation.box()
    speck = trimesh.creation.box().apply_scale(0.001).apply_translation([10, 0, 0])
    main = trimesh.creation.icosphere(subdivisions=4)
    assert repair(main + speck).body_count == 1
    top = box.copy().apply_scale(3).apply_translation([2, 0, 2])
    assert not stable(box + top)


@pytest.mark.parametrize("scale", [0.05, 1.0])
def test_short_edge_repair_preserves_uv_seams_and_rejects_large_edits(scale, tmp_path):
    import numpy as np

    from eval_geom.audit_mesh import _repair_short_edges, _weld

    sphere = trimesh.creation.icosphere(subdivisions=3)
    points = sphere.faces[0]
    center = sphere.vertices[points].mean(axis=0)
    sphere.vertices[points] = center + scale * (sphere.vertices[points] - center)
    sphere.faces = np.vstack((sphere.faces, sphere.faces[[0, 0]]))
    sphere.unmerge_vertices()
    sphere.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(sphere.vertices), 2)),
        image=Image.new("RGB", (16, 16), "blue"),
    )
    welded = _weld(sphere)
    counts = np.bincount(welded.edges_unique_inverse.ravel())
    original = sphere.vertices.copy()
    fixed = _repair_short_edges(sphere, welded, counts)
    np.testing.assert_array_equal(sphere.vertices, original)
    assert not welded.is_watertight
    if scale == 1:
        assert fixed is None
        return
    geometry, textured = fixed
    assert geometry.is_volume
    path = tmp_path / "fixed.glb"
    textured.export(path)
    reloaded = trimesh.load(path, force="mesh", process=False)
    assert reloaded.visual.material.baseColorTexture.size == (16, 16)
    assert len(reloaded.visual.uv) == len(reloaded.vertices)
    assert _weld(reloaded).is_volume


@pytest.mark.parametrize("shape", ["box", "cylinder", "punctured"])
def test_audit(shape, tmp_path):
    m = (
        trimesh.creation.cylinder(radius=1, height=2)
        if shape == "cylinder"
        else trimesh.creation.box()
    )
    if shape == "punctured":
        m.update_faces(range(1, len(m.faces)))
    path = tmp_path / ("raw.obj" if shape == "cylinder" else "raw.glb")
    m.export(path)
    report = audit_mesh(path, tmp_path)
    g = report["geometry"]
    assert g["is_watertight_raw"] == (shape != "punctured")
    assert g["boundary_edges"] == (3 if shape == "punctured" else 0)
    assert g["base_stability_ok"] and g["is_watertight_repaired"]
    for f in ["mesh_final.glb", "mesh_printable.stl"]:
        assert trimesh.load(tmp_path / f, force="mesh").is_watertight
    for f in ["views_6panel.png", "turntable.gif", "wireframe.png"]:
        Image.open(tmp_path / f).verify()
    validate(json.loads((tmp_path / "audit.json").read_text()), "mesh_audit")
    del g["volume"]
    with pytest.raises(ValidationError):
        validate(report, "mesh_audit")
