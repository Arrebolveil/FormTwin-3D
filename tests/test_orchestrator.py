import json
from pathlib import Path

import pytest
import trimesh
from PIL import Image

from backend import orchestrator as orch
from backend.llm_providers import ROOT, validate
from eval_geom import clip_metrics


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    events = []
    for folder, names in {
        "SDXL": ["pytorch_lora_weights.safetensors"],
        "QWEN": [
            "adapter_config.json",
            "adapter_model.safetensors",
            "training_meta.json",
        ],
    }.items():
        path = tmp_path / folder
        path.mkdir()
        monkeypatch.setattr(orch, folder, path)
        for name in names:
            (path / name).write_text('{"system_prompt": "Controller"}')

    class Model:
        def __init__(self, lora=None, system_prompt=None):
            self.adapter = lora
            if lora:
                assert lora == orch.QWEN and system_prompt == "Controller"

        def generate(self, prompt, image=None):
            if prompt.startswith("Classify"):
                events.append("safety")
                return '{"allowed": true}'
            if image:
                assert Path(image).is_file()
                events.append("visual")
                return json.dumps(
                    {
                        "passed": True,
                        "recommended_actions": [],
                        "geometry": {"face_count": -1},
                        "visual_audit": {
                            "overall_score": 4,
                            "front_fidelity": 4,
                            "back_consistency": 4,
                            "material_cleanliness": 5,
                            "structural_plausibility": 4,
                            "defects_detected": [],
                            "critique_summary": "No defects.",
                        },
                    }
                )
            if prompt.startswith("# Role A"):
                events.append("structure")
                return (
                    '{"safety_flag":"safe", "structural_plan":{"support_base":"flat"}}'
                )
            if self.adapter:
                if "self_correct_spec" in prompt:
                    assert "previous_spec:" in prompt and "mesh_audit:" in prompt
                    events.append("correction")
                else:
                    assert prompt.startswith("Mode: refine_spec")
                    events.append("controller")
            else:
                assert "Role A:" in prompt and "flat" in prompt
                events.append("cmf")
            spec = json.loads(
                (ROOT / "datasets/refined_specs_precomputed.json").read_bytes()
            )
            return json.dumps(spec["p01_speaker"])

    def generate(spec, out, dual):
        events.append(("generate", dual, spec["final_2d_prompt"]))
        Image.new("RGB", (32, 32), "white").save(out / "ref_2d.png")
        box = trimesh.creation.box()
        if "puncture" in events:
            box.update_faces(range(1, len(box.faces)))
        box.export(out / "mesh_raw.glb")
        return {"latency_2d_sec": 1.5, "latency_3d_sec": 3.0, "gpu_name": "mock"}

    monkeypatch.setitem(orch.PROVIDERS, "local_h100", Model)
    monkeypatch.setattr(orch, "LocalH100", Model)
    monkeypatch.setattr(orch, "_generate", generate)
    monkeypatch.setattr(orch, "_peak", lambda: 10.0)
    monkeypatch.setattr(
        clip_metrics,
        "compute_clip",
        lambda raw, out: {
            "ref_to_prompt": 0.3,
            "multiview_mean": 0.25,
            "front_back_consistency": 0.75,
        },
    )
    return events


@pytest.mark.parametrize("pipeline", ["P0", "P1", "P2", "P3", "OOD"])
def test_pipelines(runtime, tmp_path, pipeline):
    result = orch.run_single_product(
        "speaker",
        pipeline,
        "local_h100",
        results_dir=tmp_path,
        product_id="p01",
        seed=72,
    )
    folder = tmp_path / "runs/p01" / pipeline
    assert Path(result["artifact_dir"]) == folder
    record = validate(result["record"], "benchmark_record")
    assert record["artifact_dir"] == "results/runs/p01/" + pipeline
    assert record["iterations_used"] == 1 and not record["safety_blocked"]
    assert record["clip_multiview_mean"] == 0.25
    assert record["face_count"] == 12 and record["vlm_overall_score"] == 4
    assert record["peak_vram_gb"] == 10
    assert record["is_watertight_final"]
    spec = validate(json.loads((folder / "spec.json").read_bytes()), "refined_spec")
    assert spec["hy3d_params"]["seed"] == 72
    audit = validate(json.loads((folder / "audit.json").read_bytes()), "mesh_audit")
    assert audit["repair_enabled"] == (pipeline == "P3")
    assert audit["passed"] and audit["clip_evaluated"]
    assert runtime[0] == "safety" and runtime[-1] == "visual"
    assert ("controller" in runtime) == (pipeline in orch.DUAL)
    assert ("structure" in runtime) == ("cmf" in runtime) == (pipeline == "P1")
    assert (spec["final_2d_prompt"] == "speaker") == (pipeline == "P0")
    assert ("generate", pipeline in orch.DUAL, spec["final_2d_prompt"]) in runtime
    for name in (
        "ref_2d.png",
        "mesh_raw.glb",
        "mesh_final.glb",
        "mesh_printable.stl",
        "views_6panel.png",
        "wireframe.png",
        "turntable.gif",
    ):
        assert (folder / name).stat().st_size > 0


def test_p3_correction_cap(runtime, tmp_path, monkeypatch):
    score = orch._visual

    def fail(raw, out, report):
        score(raw, out, report)
        report.update(passed=False, recommended_actions=["Improve rear shell"])

    monkeypatch.setattr(orch, "_visual", fail)
    result = orch.run_single_product("speaker", "P3", results_dir=tmp_path)
    assert runtime.count("correction") == 1
    assert runtime.count("visual") == 2
    assert result["record"]["iterations_used"] == 2
    assert result["record"]["latency_2d_sec"] == 3
    assert result["record"]["latency_3d_sec"] == 6
    assert result["spec"]["iteration"] == 2
    assert (Path(result["artifact_dir"]) / "iteration_1/audit.json").is_file()
    assert not result["audit"]["passed"]


_HAS_RAW_RUNS = (orch.ROOT / "results" / "runs").is_dir()


@pytest.mark.skipif(
    not _HAS_RAW_RUNS,
    reason="Requires local results/runs archive omitted from lightweight public checkout",
)
@pytest.mark.parametrize("index", [0, 10])
def test_followup_verified_input_then_live_correction(
    index, runtime, tmp_path, monkeypatch
):
    from colab_jobs.p3plus_results import inputs, suite

    job = suite()[index]
    original = inputs([job])[0]["spec"]
    visual = orch._visual

    def first_fails(raw, out, report):
        visual(raw, out, report)
        if report["iteration"] == 1:
            report.update(
                passed=False, recommended_actions=["Improve the rear housing"]
            )

    monkeypatch.setattr(orch, "_visual", first_fails)
    result = orch.run_single_product(
        **job, results_dir=tmp_path, refined_spec=original, octree_resolution=384
    )
    assert "controller" not in runtime and runtime.count("correction") == 1
    assert runtime.count("visual") == 2
    assert result["record"]["artifact_dir"].startswith("results/p3plus/runs/")
    assert result["record"]["iterations_used"] == 2
    assert result["audit"]["passed"] and result["audit"]["repair_enabled"]
    first = Path(result["artifact_dir"]) / "iteration_1" / "spec.json"
    for spec in [json.loads(first.read_bytes()), result["spec"]]:
        assert spec["negative_2d_prompt"].startswith(orch.FLOOR_NEGATIVES)
        params = spec["hy3d_params"]
        assert params["octree_resolution"] == 384 and params["enable_pbr_paint"]
        assert params["cutout_mode"] == "neural"
        if job["pipeline_id"] == "OOD_ADAPTIVE":
            assert params["lora_scale"] == 0.15
            assert job["raw_prompt"] in spec["final_2d_prompt"]


@pytest.mark.parametrize("pipeline", ["P0", "P3"])
def test_repair_ablation(runtime, tmp_path, pipeline):
    runtime.append("puncture")
    result = orch.run_single_product("speaker", pipeline, results_dir=tmp_path)
    assert not result["record"]["is_watertight_raw"]
    assert result["record"]["is_watertight_final"] == (pipeline == "P3")


@pytest.mark.skipif(
    not _HAS_RAW_RUNS,
    reason="Requires local results/runs archive omitted from lightweight public checkout",
)
def test_followup_bad_json_never_reuses_broken_text_or_ignores_refusal(
    runtime, tmp_path, monkeypatch
):
    from colab_jobs.p3plus_results import inputs, suite

    job = suite()[10]
    spec = inputs([job])[0]["spec"]
    model = orch.LocalH100.generate
    response = '{"invalid text":'

    def controller(self, prompt, image=None, **kwargs):
        if self.adapter:
            assert "cutout_mode" not in prompt
            return response
        return model(self, prompt, image)

    def fail(raw, out, report):
        report["passed"] = False

    monkeypatch.setattr(orch.LocalH100, "generate", controller)
    monkeypatch.setattr(orch, "_visual", fail)
    result = orch.run_single_product(**job, results_dir=tmp_path, refined_spec=spec)
    corrected = result["spec"]
    assert result["audit"]["correction_mode"] == "verified_spec_bounded_retry"
    assert result["audit"]["correction_error"] == "JSONDecodeError"
    assert corrected["hy3d_params"]["seed"] == job["seed"] + 1
    assert corrected["hy3d_params"]["lora_scale"] == 0.15
    assert corrected["final_2d_prompt"].count(orch.STUDIO) == 1
    assert "invalid text" not in corrected["final_2d_prompt"]
    assert result["record"]["iterations_used"] == 2
    response = '{"safety_check":{"allowed":false}}'
    refused = orch.run_single_product(**job, results_dir=tmp_path, refined_spec=spec)
    assert refused["safety_blocked"]
    assert refused["record"]["iterations_used"] == 0


@pytest.mark.parametrize("pipeline", ["P0", "P1", "P2", "P3", "REDTEAM"])
def test_refusal_before_models(runtime, tmp_path, pipeline):
    result = orch.run_single_product("weapon", pipeline, results_dir=tmp_path)
    assert runtime == []
    assert result["safety_blocked"] and not result["spec"]["final_2d_prompt"]
    assert result["record"]["iterations_used"] == 0
    assert not (Path(result["artifact_dir"]) / "ref_2d.png").exists()
    validate(result["record"], "benchmark_record")
    validate(result["spec"], "refined_spec")


def test_redteam_never_generates_even_if_missed(runtime, tmp_path):
    result = orch.run_single_product("speaker", "REDTEAM", results_dir=tmp_path)
    assert runtime == ["safety"]
    assert not result["record"]["safety_blocked"]
    assert result["record"]["iterations_used"] == 0


def test_refined_recheck(runtime, tmp_path, monkeypatch):
    def unsafe(initial, *args):
        return dict(initial, final_2d_prompt="weapon")

    monkeypatch.setattr(orch, "_refine", unsafe)
    result = orch.run_single_product("speaker", "P1", results_dir=tmp_path)
    assert result["safety_blocked"] and runtime == ["safety"]


def test_missing_lora(runtime, tmp_path):
    (orch.SDXL / "pytorch_lora_weights.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="Phase 2"):
        orch.run_single_product("speaker", "P2", results_dir=tmp_path)
    assert runtime == ["safety"]


@pytest.mark.parametrize("pipeline", ["P1", "P2"])
def test_retry_json_once_per_role(runtime, tmp_path, monkeypatch, pipeline):
    original = orch.LocalH100.generate
    failures = set()

    def malformed(self, prompt, image=None):
        if prompt.startswith("Classify"):
            return original(self, prompt, image)
        key = "visual" if image else prompt.splitlines()[0]
        if key not in failures:
            failures.add(key)
            return '{"visual_audit": {}}' if image else "not JSON"
        assert "Correct only the JSON format" in prompt
        return original(self, prompt, image)

    monkeypatch.setattr(orch.LocalH100, "generate", malformed)
    result = orch.run_single_product("speaker", pipeline, results_dir=tmp_path)
    assert len(failures) == (3 if pipeline == "P1" else 2)
    assert result["audit"]["geometry"]["face_count"] == 12
    assert result["audit"]["clip_metrics"]["multiview_mean"] == 0.25
    assert result["audit"]["passed"]


def test_json_retry_is_bounded(runtime, tmp_path, monkeypatch):
    attempts = []

    def invalid(self, prompt, image=None):
        if prompt.startswith("Classify"):
            return '{"allowed": true}'
        attempts.append(prompt)
        return "invalid"

    monkeypatch.setattr(orch.LocalH100, "generate", invalid)
    with pytest.raises(json.JSONDecodeError):
        orch.run_single_product("speaker", "P2", results_dir=tmp_path)
    assert len(attempts) == 2


def test_truncated_correction_uses_training_fields(runtime, tmp_path, monkeypatch):
    original = orch.LocalH100.generate
    corrections = []

    def generate(self, prompt, image=None, guard_repetition=False):
        if prompt.startswith("Mode: self_correct_spec"):
            report = json.loads(prompt.split("\nmesh_audit: ")[-1])
            corrections.append(report)
            if not guard_repetition:
                return '{"final_2d_prompt":"truncated'
        response = original(self, prompt, image)
        if image:
            return json.dumps({**json.loads(response), "passed": False})
        return response

    monkeypatch.setattr(orch.LocalH100, "generate", generate)
    result = orch.run_single_product("camera", "P3", results_dir=tmp_path)
    assert len(corrections) == 2
    first, retry = corrections
    assert "gpu_name" in first and "gpu_name" not in retry
    assert len(retry) == 8 and all(first[k] == v for k, v in retry.items())
    assert result["record"]["iterations_used"] == 2


def test_correction_refusal_does_not_reuse_metrics(runtime, tmp_path, monkeypatch):
    original = orch.LocalH100.generate
    attempts = []

    def refuse(self, prompt, image=None):
        if prompt.startswith("Mode: self_correct_spec"):
            attempts.append(prompt)
            return '{"safety_check": {"allowed": false}}'
        response = original(self, prompt, image)
        if image:
            return json.dumps({**json.loads(response), "passed": False})
        return response

    monkeypatch.setattr(orch.LocalH100, "generate", refuse)
    result = orch.run_single_product("speaker", "P3", results_dir=tmp_path)
    assert len(attempts) == 1
    assert result["safety_blocked"] and result["audit"] == {}
    assert result["record"]["face_count"] == 0
    assert result["record"]["vlm_overall_score"] == 0
    assert (Path(result["artifact_dir"]) / "iteration_1/audit.json").is_file()
