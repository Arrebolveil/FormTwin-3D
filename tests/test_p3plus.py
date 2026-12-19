"""Offline checks for follow-up matting, color recovery, isolation, resume and merge."""

import csv
import json
import subprocess
import sys
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
import verify_p3plus_exports as exports
from PIL import Image

from backend import orchestrator as orch
from backend.llm_providers import schema
from colab_jobs import p3plus_results as results
from colab_jobs import run_p3plus_suite as runner
from colab_jobs.project_color import _frame_foreground, neural_cutout
from eval_geom import audit_mesh as geom


def test_neural_component_trim_and_fallback(monkeypatch):
    alpha = np.zeros((200, 200), dtype=np.uint8)
    alpha[60:140, 30:100] = 255
    alpha[80:120, 108:160] = 255  # >=30%, within 5%
    alpha[0:40, 145:199] = 255  # Large but distant prop.
    alpha[80:84, 10:14] = 255
    alpha[140:154, 18:164] = 159
    alpha[83:99, 50:75] = 0  # Handle opening.
    calls = []

    def session(name, providers):
        calls.append(name)
        assert providers == ["CPUExecutionProvider"]
        if name == "isnet-general-use":
            raise OSError("Model unavailable")
        return name

    monkeypatch.setitem(
        sys.modules,
        "rembg",
        SimpleNamespace(
            new_session=session, remove=lambda image, **kw: Image.fromarray(alpha)
        ),
    )
    stats = {}
    cut = neural_cutout(Image.new("RGB", (200, 200), "white"), telemetry=stats)
    assert calls == ["isnet-general-use", "u2net"] and stats["cutout_model"] == "u2net"
    assert stats["components_kept"] == 2 and stats["components_dropped"] == 2
    assert cut.size == (1024, 1024) and cut.mode == "RGBA"
    mask = cut.getchannel("A")
    assert mask.getbbox()[::2] == (102, 922)
    assert cut.getpixel((140, 512)) == (255, 255, 255, 255)
    assert not mask.getpixel((295, 460))
    assert np.asarray(mask)[np.asarray(mask) > 0].min() >= 160
    with pytest.raises(ValueError, match="empty"):
        _frame_foreground(cut, Image.new("L", cut.size), {})


def test_meshlab_transfers_nearest_colors(monkeypatch):
    box = trimesh.creation.box()
    box.visual.face_colors = [200, 10, 40, 255]
    closed = box.copy()
    box.update_faces(range(3, len(box.faces)))
    monkeypatch.setattr(trimesh.Trimesh, "fill_holes", lambda self: False)
    obj = SimpleNamespace(
        vertex_matrix=lambda: closed.vertices, face_matrix=lambda: closed.faces[::-1]
    )
    tools = SimpleNamespace(
        add_mesh=lambda mesh: None,
        meshing_close_holes=lambda **kw: None,
        current_mesh=lambda: obj,
    )
    monkeypatch.setitem(
        sys.modules,
        "pymeshlab",
        SimpleNamespace(MeshSet=lambda: tools, Mesh=lambda **kw: kw),
    )
    repaired = geom.repair(box)
    assert repaired.is_watertight
    assert np.all(repaired.visual.face_colors == [200, 10, 40, 255])


def test_textured_render_and_uv_export(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrender", None)
    cube = trimesh.creation.box()
    cube.unmerge_vertices()
    cube.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(cube.vertices), 2)),
        image=Image.new("RGB", (8, 8), (20, 220, 40)),
    )
    assert np.all(geom._face_colors(cube)[:, :3] == [20, 220, 40])
    raw = tmp_path / "mesh_raw.glb"
    cube.export(raw)
    report = geom.audit_mesh(raw, tmp_path, pipeline_id="P3_PLUS", y_up=True)
    assert report["render_source"] == "original_uv"
    stats = results.diagnostics(tmp_path)
    assert stats["footprint_ratio"] == pytest.approx(1.0)
    assert stats["chromatic_fraction"] > 0.9
    assert (tmp_path / "mesh_final_uv.glb").read_bytes() == (
        tmp_path / "mesh_final.glb"
    ).read_bytes()
    for name in ("turntable.gif", "views_6panel.png"):
        with Image.open(tmp_path / name) as image:
            r, g, b = image.convert("RGB").getpixel((180, 180))
            assert g > 100 and g > 3 * max(r, b)


def test_diagnostics_use_y_up_hull_and_only_foreground_view_pixels(tmp_path):
    # The 4x3 floor occupies less than the bottom tenth of a 2x1 product.
    product = trimesh.creation.box(extents=(2, 8, 1))
    floor = trimesh.creation.box(extents=(4, 0.1, 3))
    floor.apply_translation([0, -4.05, 0])
    trimesh.util.concatenate([product, floor]).export(tmp_path / "mesh_final.glb")
    panels = np.full((792, 1080, 3), 255, dtype=np.uint8)
    panels[360:396] = [1, 2, 3]
    panels[756:] = [4, 5, 6]
    panels[0, 0] = [242, 242, 255]
    panels[0, 1] = [241, 241, 241]
    panels[396, 1079] = [140, 15, 20]
    Image.fromarray(panels).save(tmp_path / "views_6panel.png")
    metrics = results.diagnostics(tmp_path)
    assert metrics["footprint_ratio"] == pytest.approx(6.0)
    assert metrics["foreground_rgb_count"] == 2
    assert metrics["chromatic_fraction"] == 0.5


def test_reloaded_exports_distinguish_raw_and_final_and_detect_drift(tmp_path):
    box = trimesh.creation.box(extents=[2, 4, 3])
    raw = box.copy()
    raw.update_faces(np.arange(len(raw.faces) - 1))
    raw.export(tmp_path / "mesh_raw.glb")
    box.export(tmp_path / "mesh_final.glb")
    stl = tmp_path / "mesh_printable.stl"
    box.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    box.export(stl)
    audit = {
        "product_id": "box",
        "pipeline_id": "P3_PLUS",
        "iteration": 1,
        "geometry": {
            "face_count": 11,
            "non_manifold_edges": 0,
            "boundary_edges": 3,
            "is_watertight_raw": False,
            "is_watertight_repaired": True,
            "base_stability_ok": True,
        },
    }
    results.write(tmp_path / "audit.json", audit)
    checked = exports.inspect_export(tmp_path)
    assert not checked["raw"]["watertight"] and checked["final"]["watertight"]
    assert checked["final"]["face_count"] == 12
    audit["geometry"]["is_watertight_repaired"] = False
    results.write(tmp_path / "audit.json", audit)
    with pytest.raises(ValueError, match="Final topology"):
        exports.inspect_export(tmp_path)
    box.apply_translation([0, 0, 0.1])
    box.export(stl)
    with pytest.raises(ValueError, match="coordinates"):
        exports.inspect_export(tmp_path)


_HAS_RAW_RUNS = (results.ARCHIVE / "runs").is_dir()


@pytest.mark.skipif(
    not _HAS_RAW_RUNS,
    reason="Requires local results/runs archive omitted from lightweight public checkout",
)
def test_verified_13_specs_and_ood_hygiene():
    jobs = results.suite()
    assert [len(v) for v in runner.INDICES.values()] == [8, 5]
    assert sorted(sum(runner.INDICES.values(), ())) == list(range(13))
    for i, (job, item) in enumerate(zip(jobs, results.inputs(jobs), strict=True)):
        pipeline = job["pipeline_id"]
        original = item["spec"]
        before = deepcopy(original)
        spec = orch.followup_spec(original, pipeline, job["raw_prompt"])
        assert spec == orch.followup_spec(spec, pipeline, job["raw_prompt"])
        assert before == original
        assert spec["hy3d_params"]["cutout_mode"] == "neural"
        assert spec["negative_2d_prompt"].startswith(orch.FLOOR_NEGATIVES)
        assert spec["hy3d_params"]["octree_resolution"] == 512
        if i < 10:
            assert pipeline == "P3_PLUS" and spec["hy3d_params"]["lora_scale"] == 0.8
        else:
            assert (
                pipeline == "OOD_ADAPTIVE" and spec["hy3d_params"]["lora_scale"] == 0.15
            )
            assert job["raw_prompt"] in spec["final_2d_prompt"]
            assert orch.STUDIO in spec["final_2d_prompt"]
            assert not (
                orch._content_words(job["raw_prompt"])
                & orch._content_words(spec["negative_2d_prompt"])
            )
            assert "baroque carvings" not in spec["negative_2d_prompt"]
            assert "excessive ornamentation" not in spec["negative_2d_prompt"]


@pytest.mark.parametrize(
    ("name", "tier", "resolution"),
    [
        ("NVIDIA H100 80GB HBM3", "H100", 512),
        ("NVIDIA H100-SXM5-80GB", "H100", 512),
        ("NVIDIA A100-SXM4-40GB", "A100", 512),
        ("NVIDIA A100 80GB PCIe", "A100", 512),
        ("NVIDIA L4", "L4", 512),
        ("Tesla T4", "T4", 384),
        ("NVIDIA T4", "T4", 384),
    ],
)
def test_gpu_class_and_resolution(name, tier, resolution):
    assert results.gpu_class(name) == tier
    assert results.resolution_for(name) == results.resolution_for(tier) == resolution
    with pytest.raises(ValueError, match="Unsupported"):
        results.resolution_for("NVIDIA L40S")


@pytest.mark.parametrize(
    ("shard", "primary", "tried"),
    [
        ("l4", None, ["H100"]),
        ("l4", None, ["H100", "A100"]),
        ("l4", None, ["H100", "A100", "L4"]),
        ("t4", "H100", ["L4", "T4"]),
        ("t4", "A100", ["L4"]),
        ("t4", "L4", ["T4"]),
    ],
)
def test_allocation_priority_and_503_cleanup(monkeypatch, shard, primary, tried):
    actions = []

    def fake(*args, **kwargs):
        if args[0] == "stop":
            actions.append("stop")
            return subprocess.CompletedProcess(args, 0, "stopped")
        gpu = args[args.index("--gpu") + 1]
        assert ("--high-mem" in args) == (gpu == "T4")
        actions.append(gpu)
        if gpu != tried[-1]:
            return subprocess.CompletedProcess(args, 1, "HTTP 503")
        return subprocess.CompletedProcess(args, 0, "allocated")

    monkeypatch.setattr(runner, "_run", fake)
    with runner.allocated(shard, primary) as session:
        assert session.gpu == tried[-1]
    assert actions == [action for gpu in tried for action in (gpu, "stop")]


@pytest.mark.parametrize(
    ("reason", "tried", "error"),
    [
        (
            "requested GPU unavailable",
            ["H100", "A100", "L4"],
            runner.AllocationUnavailable,
        ),
        ("401 unauthenticated", ["H100"], RuntimeError),
    ],
)
def test_other_tier_errors_and_account_errors(monkeypatch, reason, tried, error):
    actions = []

    def fake(*args, **kwargs):
        actions.append("stop" if args[0] == "stop" else args[-1])
        return subprocess.CompletedProcess(args, int(args[0] == "new"), reason)

    monkeypatch.setattr(runner, "_run", fake)
    with pytest.raises(error), runner.allocated("l4"):
        pytest.fail("Unexpected assignment")
    assert actions == [action for gpu in tried for action in (gpu, "stop")]


def test_suite_reserve_does_not_change_original_contract(monkeypatch):
    from colab_jobs import run_phase3_benchmark as benchmark

    usage = subprocess.CompletedProcess(
        [], 0, "Current balance: 600.00 compute units\nUsage rate: 10.00/hr"
    )
    monkeypatch.setattr(benchmark, "_run", lambda *args, **kwargs: usage)
    assert runner.remaining_seconds() == 35100
    with pytest.raises(RuntimeError, match="budget"):
        benchmark.remaining_seconds()
    usage.stdout = "Current balance: 500.00 compute units\nUsage rate: 10.00/hr"
    with pytest.raises(RuntimeError, match="budget"):
        runner.remaining_seconds()


def test_receive_rejects_different_gpu_before_publishing(tmp_path, monkeypatch):
    job = results.suite()[0]
    monkeypatch.setattr(runner, "BASE", tmp_path)
    monkeypatch.setattr(runner, "verify", lambda *a, **kw: {})

    def fetch(remote, staged):
        staged.mkdir()
        results.write(
            staged / "audit.json",
            {"controller_input_sha256": "known", "gpu_name": "NVIDIA A100-SXM4-40GB"},
        )

    with pytest.raises(ValueError, match="GPU"):
        runner.receive(
            SimpleNamespace(gpu="L4", fetch_tree=fetch), job, "l4", {"sha256": "known"}
        )
    assert not list(tmp_path.rglob("audit.json"))
    assert not (tmp_path / "l4_shard" / results.relative_dir(job)).exists()


@pytest.mark.parametrize("shard", ("l4", "t4"))
def test_shard_teardown_on_interruption(shard, monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(runner.tempfile, "gettempdir", lambda: str(tmp_path))

    def fake(*args, **kwargs):
        commands.append(args)
        assert kwargs["config"].parent == tmp_path
        return subprocess.CompletedProcess(args, 0, "ok")

    monkeypatch.setattr(runner, "_run", fake)
    with pytest.raises(KeyboardInterrupt), runner.allocated(shard):
        raise KeyboardInterrupt
    assert [c[0] for c in commands] == ["new", "stop"]
    assert ("--high-mem" in commands[0]) == (shard == "t4")
    assert commands[0][2] == commands[1][2] == "hy3d_p3plus_" + shard


def test_503_peer_finishes_all_once(monkeypatch, tmp_path):
    jobs = results.suite()
    seen = set()
    import threading

    failed = threading.Event()

    @contextmanager
    def allocate(shard, primary=None):
        if shard == "t4":
            assert primary == "H100"
            failed.set()
            raise runner.AllocationUnavailable("503")
        yield SimpleNamespace(
            gpu="H100",
            upload=lambda archive: failed.wait(5),
            module=lambda *a, **kw: None,
        )

    def receive(session, job, shard, source):
        assert shard == "l4" and job["product_id"] not in seen
        seen.add(job["product_id"])

    monkeypatch.setattr(runner, "BASE", tmp_path)
    monkeypatch.setattr(runner, "idle", lambda: True)
    monkeypatch.setattr(runner, "remaining_seconds", lambda: 7200)
    monkeypatch.setattr(runner, "allocated", allocate)
    monkeypatch.setattr(runner, "source_bundle", lambda *args: None)
    monkeypatch.setattr(runner, "receive", receive)
    monkeypatch.setattr(
        runner, "locate", lambda job: True if job["product_id"] in seen else None
    )
    runner.execute("both", jobs, [None] * 13)
    assert len(seen) == 13


@pytest.mark.skipif(
    not _HAS_RAW_RUNS,
    reason="Requires local results/runs archive omitted from lightweight public checkout",
)
def test_merge_rejects_missing_duplicate_corrupt_and_is_repeatable(
    tmp_path, monkeypatch
):
    jobs = results.suite()
    rows = results.baseline()
    monkeypatch.setattr(results, "BASE", tmp_path)
    monkeypatch.setattr(results, "diagnostics", lambda path: {})
    monkeypatch.setattr(results, "snapshot", lambda: {"files": 914})
    sources = results.inputs(jobs)
    monkeypatch.setattr(results, "inputs", lambda jobs: sources)
    with pytest.raises(ValueError, match="Missing"):
        results.merge()
    for i, (job, source) in enumerate(zip(jobs, sources, strict=True)):
        folder = (
            tmp_path / ("l4_shard" if i < 8 else "t4_shard") / results.relative_dir(job)
        )
        folder.mkdir(parents=True)
        row = dict(
            rows[job["product_id"]],
            pipeline_id=job["pipeline_id"],
            artifact_dir="results/p3plus/" + results.relative_dir(job).as_posix(),
        )
        results.write(folder / "record.json", row)
        initial = folder / "iteration_1" if row["iterations_used"] == 2 else folder
        initial.mkdir(exist_ok=True)
        results.write(
            initial / "spec.json",
            orch.followup_spec(
                source["spec"],
                job["pipeline_id"],
                job["raw_prompt"],
                512 if i < 8 else 384,
            ),
        )
        results.write(
            folder / "audit.json",
            {
                "gpu_name": "NVIDIA L4" if i < 8 else "Tesla T4",
                "controller_input_sha256": source["sha256"],
                "controller_mode": "test",
                "foreground_fraction": 0.4,
                "components_dropped": 0,
                "render_source": "restored_uv",
                "cutout_model": "u2net",
                "passed": True,
            },
        )
        results.write(folder / "download_sha256.json", results.file_hashes(folder))
    (folder / "unverified.bin").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed"):
        results.verify(jobs[-1], folder)
    (folder / "unverified.bin").unlink()
    monkeypatch.setattr(
        results, "verify", lambda job, staged: results.read(staged / "record.json")
    )
    manifest = results.merge()
    assert manifest == results.merge()
    assert manifest["per_device"] == {"NVIDIA L4": 8, "Tesla T4": 5}
    with (tmp_path / "metrics_p3plus.csv").open(encoding="utf8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(schema("benchmark_record")["properties"])
        assert len(list(reader)) == 13
    data = [
        json.loads(s)
        for s in (tmp_path / "metrics_p3plus.jsonl").read_bytes().splitlines()
    ]
    assert len({r["product_id"] for r in data}) == 13
    duplicate = tmp_path / "l4_shard" / results.relative_dir(jobs[-1])
    duplicate.mkdir(parents=True)
    results.write(duplicate / "record.json", data[-1])
    with pytest.raises(ValueError, match="Duplicate"):
        results.locate(jobs[-1])


def test_failed_manifest_commit_rolls_back_only_new_files(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "BASE", tmp_path)
    stage = tmp_path / "stage"
    stage.mkdir()
    paths = [stage / name for name in ("runs", "metrics.jsonl", "manifest.json")]
    paths[0].mkdir()
    paths[1].write_bytes(b"existing")
    paths[2].write_bytes(b"publish last")
    existing = tmp_path / paths[1].name
    existing.write_bytes(b"existing")
    replace = results.Path.replace

    def interrupted(self, target):
        if self == paths[2]:
            assert (tmp_path / "runs").is_dir()
            raise OSError("interrupted")
        return replace(self, target)

    monkeypatch.setattr(results.Path, "replace", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        results.publish(stage, paths, {})
    assert existing.read_bytes() == b"existing"
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "manifest.json").exists()
    assert all(p.exists() for p in paths)
