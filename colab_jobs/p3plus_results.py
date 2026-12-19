"""Validate the follow-up against the frozen P3/OOD inputs and publish it separately."""

import csv
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import ConvexHull, QhullError

from backend.llm_providers import ROOT, schema, validate
from backend.orchestrator import BLOCKING, _record, _spec, followup_spec
from backend.safety_guardrail import require_safe
from colab_jobs.paint_export import _verify_glb
from colab_jobs.run_phase3_benchmark import RENDER_FILES, plan, relative_dir

ARCHIVE = ROOT / "results"
BASE = ARCHIVE / "p3plus"
SHARDS = ("l4", "t4")
DEVICE_RESOLUTION = {"H100": 512, "A100": 512, "L4": 512, "T4": 384}
PIPELINES = {"P3": "P3_PLUS", "OOD": "OOD_ADAPTIVE"}
MEASURES = (
    "is_watertight_final",
    "base_stability_ok",
    "non_manifold_edges",
    "clip_multiview_mean",
    "clip_front_back",
    "vlm_overall_score",
    "vlm_back_consistency",
    "has_back_collapse",
    "has_janus_defect",
    "has_baked_shadow",
    "latency_total_sec",
    "iterations_used",
)


def gpu_class(name):
    """Normalize torch's descriptive device names without changing the audit."""
    matches = re.findall(r"(?<![A-Z0-9])(H100|A100|L4|T4)(?![A-Z0-9])", name.upper())
    if len(matches) != 1:
        raise ValueError(f"Unsupported or ambiguous GPU: {name}")
    return matches[0]


def resolution_for(name):
    return DEVICE_RESOLUTION[gpu_class(name)]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    obj = json.loads(path.read_bytes())
    json.dumps(obj, allow_nan=False)
    return obj


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )


def snapshot():
    """Check every byte in the legacy archive at preflight and publication."""
    files = [
        *sorted((ARCHIVE / "runs").rglob("*")),
        ARCHIVE / "metrics.csv",
        ARCHIVE / "metrics.jsonl",
    ]
    checks = {p.relative_to(ROOT).as_posix(): sha(p) for p in files if p.is_file()}
    path = BASE / "original48_sha256.json"
    if path.is_file():
        if read(path) != checks:
            raise ValueError(
                "Original 48-run archive differs from its preflight snapshot"
            )
    else:
        BASE.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8") as f:
            json.dump(checks, f, indent=2, sort_keys=True)
    return {"files": len(checks), "sha256": sha(path)}


def suite():
    jobs = [
        dict(j, pipeline_id=PIPELINES[j["pipeline_id"]])
        for j in plan()
        if j["pipeline_id"] in PIPELINES
    ]
    expected = [f"p{i:02d}_" for i in range(1, 11)] + [
        f"ood{i:02d}_" for i in range(1, 4)
    ]
    for job, prefix in zip(jobs, expected, strict=True):
        if not job["product_id"].startswith(prefix):
            raise ValueError("Unexpected product order in benchmark")
    return jobs


def baseline():
    rows = [
        validate(json.loads(line), "benchmark_record")
        for line in (ARCHIVE / "metrics.jsonl").read_bytes().splitlines()
        if line.strip()
    ]
    if len(rows) != 48 or len({relative_dir(row) for row in rows}) != 48:
        raise ValueError("Expected 48 unique baseline records")
    return {row["product_id"]: row for row in rows if row["pipeline_id"] in PIPELINES}


def inputs(jobs):
    """Use the actual first-pass controller output, never the old final retry."""
    original = baseline()
    result = []
    for job in jobs:
        product = job["product_id"]
        old = original[product]
        folder = ARCHIVE / relative_dir(old)
        if (
            read(folder / "record.json") != old
            or PIPELINES[old["pipeline_id"]] != job["pipeline_id"]
            or old["safety_blocked"]
            or old["iterations_used"] not in (1, 2)
        ):
            raise ValueError(f"Inconsistent baseline for {product}")
        if old["iterations_used"] == 2:
            folder /= "iteration_1"
        path = folder / "spec.json"
        spec = _spec(read(path))
        if (
            spec["product_id"] != product
            or spec["raw_prompt"] != job["raw_prompt"]
            or spec.get("iteration") != 1
            or spec["hy3d_params"].get("seed") != job["seed"]
            or not spec["final_2d_prompt"].startswith("ft3d_studio")
        ):
            raise ValueError(f"Unverified baseline controller spec for {product}")
        require_safe(job["raw_prompt"])
        for resolution in (512, 384):
            clean = followup_spec(
                spec, job["pipeline_id"], job["raw_prompt"], resolution
            )
            require_safe(clean["final_2d_prompt"])
        result.append(
            {
                "spec": spec,
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": sha(path),
            }
        )
    return result


def _iteration(job, directory, iteration):
    for name in (*RENDER_FILES, "cut.png", "spec.json"):
        if not (directory / name).stat().st_size:
            raise ValueError(f"Empty {name} in {directory}")
    spec = _spec(read(directory / "spec.json"))
    audit = validate(read(directory / "audit.json"), "mesh_audit")
    if (
        spec["product_id"] != job["product_id"]
        or spec["raw_prompt"] != job["raw_prompt"]
        or any(audit[k] != job[k] for k in ("product_id", "pipeline_id"))
        or spec["iteration"] != iteration
        or audit["iteration"] != iteration
        or (iteration == 1 and spec["hy3d_params"]["seed"] != job["seed"])
    ):
        raise ValueError("Inconsistent follow-up identity or seed")
    if (
        not audit.get("repair_enabled")
        or not audit.get("painted")
        or audit.get("paint_mode") != "native_resize_no_dino"
        or not audit.get("clip_evaluated")
        or audit.get("cutout_mode") != "neural"
        or audit.get("cutout_model") not in ("isnet-general-use", "u2net")
        or audit["visual_audit"]["auditor_model"] != "Qwen/Qwen2.5-VL-7B-Instruct"
        or not any(audit["clip_metrics"].values())
        or audit["geometry"]["face_count"] <= 0
    ):
        raise ValueError(
            "Missing live neural cutout, native Paint, repair, CLIP or Qwen-VL"
        )
    visual = audit["visual_audit"]
    if audit["passed"] and (
        not audit["geometry"]["is_watertight_repaired"]
        or not audit["geometry"]["base_stability_ok"]
        or visual["overall_score"] < 3.8
        or visual["back_consistency"] < 3.5
        or BLOCKING.intersection(visual["defects_detected"])
    ):
        raise ValueError("Audit contradicts the closed-loop pass gate")
    resolution = resolution_for(audit["gpu_name"])
    if spec != followup_spec(spec, job["pipeline_id"], job["raw_prompt"], resolution):
        raise ValueError("Studio conditions or OOD adaptation missing")
    with Image.open(directory / "cut.png") as cut:
        if cut.size != (1024, 1024) or cut.mode != "RGBA":
            raise ValueError("Cutout is not RGBA 1024 square")
        alpha = np.asarray(cut.getchannel("A"))
        if (
            not np.isclose((alpha > 0).mean(), audit["foreground_fraction"])
            or not alpha.any()
        ):
            raise ValueError("Empty foreground or mask fraction mismatch")
        if ((alpha > 0) & (alpha < 160)).any():
            raise ValueError("Untrimmed shadow fringe")
    for file in ("ref_2d.png", "views_6panel.png", "wireframe.png", "turntable.gif"):
        with Image.open(directory / file) as image:
            if file == "views_6panel.png" and image.size != (1080, 792):
                raise ValueError("Missing six-view layout")
            if file == "turntable.gif" and image.n_frames < 2:
                raise ValueError("Static turntable")
            image.verify()
    _verify_glb(directory / "mesh_raw.glb")
    final = trimesh.load(directory / "mesh_final.glb", force="mesh", process=False)
    stl = trimesh.load(directory / "mesh_printable.stl", force="mesh", process=False)
    if not len(final.faces) or len(final.faces) != len(stl.faces):
        raise ValueError("Final GLB and STL face counts disagree")
    if audit.get("render_source") in ("restored_uv", "short_edge_uv", "original_uv"):
        uv_path = directory / "mesh_final_uv.glb"
        _verify_glb(uv_path)
        uv = trimesh.load(uv_path, force="mesh", process=False)
        if not np.array_equal(final.triangles, uv.triangles):
            raise ValueError("UV mesh does not match repaired triangle coordinates")
    elif audit.get("render_source") != "repaired_colors" or final.visual.kind not in (
        "vertex",
        "face",
    ):
        raise ValueError("Missing final UVs or transferred colors")
    return spec, audit


def verify(job, folder, *, check_hash=True):
    """Validate both iterations and derive the flat row again from the actual audits."""
    if check_hash and read(folder / "download_sha256.json") != file_hashes(folder):
        raise ValueError(f"Changed download in {folder}")
    row = validate(read(folder / "record.json"), "benchmark_record")
    if row["iterations_used"] not in (1, 2) or row["safety_blocked"]:
        raise ValueError("Expected one or two successful generation passes")
    spec, audit = _iteration(job, folder, row["iterations_used"])
    audits = [audit]
    if row["iterations_used"] == 2:
        _, first = _iteration(job, folder / "iteration_1", 1)
        if first["passed"] or first["gpu_name"] != audit["gpu_name"]:
            raise ValueError("Invalid second iteration")
        audits.insert(0, first)
    elif not audit["passed"] or (folder / "iteration_1").exists():
        raise ValueError("Missing mandatory correction or unexpected iteration archive")
    times = {k: sum(a[k] for a in audits) for k in ("latency_2d_sec", "latency_3d_sec")}
    if (
        row["latency_total_sec"] <= 0
        or audit["peak_vram_gb"] <= 0
        or min(times.values()) <= 0
    ):
        raise ValueError("Missing hardware timing")
    expected = _record(
        spec,
        job["pipeline_id"],
        job["category"],
        audit,
        row["latency_total_sec"],
        audit["peak_vram_gb"],
        times,
    )
    if expected != row:
        raise ValueError("Downloaded record does not match its audits")
    return row


def file_hashes(folder):
    return {
        p.relative_to(folder).as_posix(): sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "download_sha256.json"
    }


def locate(job):
    candidates = [BASE / f"{shard}_shard" / relative_dir(job) for shard in SHARDS]
    finished = [p for p in candidates if (p / "record.json").exists()]
    if len(finished) > 1:
        raise ValueError(f"Duplicate shard results for {job['product_id']}")
    return finished[0] if finished else None


def comparison(rows, old):
    result = {}
    for group, pipeline in PIPELINES.items():
        after = [r for r in rows if r["pipeline_id"] == pipeline]
        before = [old[r["product_id"]] for r in after]
        values = {}
        for field in MEASURES:
            a, b = (fmean(r[field] for r in batch) for batch in (before, after))
            values[field] = {"before": a, "after": b, "delta": b - a}
        result[pipeline] = {"baseline": group, "n": len(after), "means": values}
    return result


def diagnostics(folder):
    """Continuous visual checks only. A designed plinth can widen the footprint."""
    mesh = trimesh.load(folder / "mesh_final.glb", force="mesh", process=False)
    points = mesh.vertices
    above = points[:, 1] > mesh.bounds[0, 1] + 0.10 * mesh.extents[1]
    ground = points[:, [0, 2]]  # The native GLB uses Y-up.
    try:
        ratio = float(ConvexHull(ground).volume / ConvexHull(ground[above]).volume)
    except (QhullError, ValueError, ZeroDivisionError):
        ratio = None
    with Image.open(folder / "views_6panel.png") as sheet:
        # Discard the two rows of captions before counting colors. Restrict
        # sampling to foreground pixels and avoid counting white backgrounds.
        views = np.asarray(sheet.convert("RGB")).reshape(2, 396, 1080, 3)
        pixels = views[:, :360].reshape(-1, 3)
    colors = pixels[pixels.min(axis=1) < 242]
    if not len(colors):
        raise ValueError("Empty six-view render")
    return {
        "footprint_ratio": ratio,
        "foreground_rgb_count": len(np.unique(colors, axis=0)),
        "chromatic_fraction": float(np.mean(np.ptp(colors, axis=1) > 10)),
    }


def publish(stage, paths, checksums):
    """Preflight every conflict before publishing, roll back a failed commit."""
    pending = []
    for path in paths:
        dest = BASE / path.name
        if not dest.exists():
            pending.append((path, dest))
        elif path.is_dir():
            existing = {
                p.relative_to(BASE).as_posix(): sha(p)
                for p in dest.rglob("*")
                if p.is_file()
            }
            if existing != {
                k: v for k, v in checksums.items() if k.startswith("runs/")
            }:
                raise ValueError("Conflicting existing run tree")
        elif sha(path) != sha(dest):
            raise ValueError(f"Conflicting existing file {dest}")
    committed = []
    try:
        for path, dest in pending:
            path.replace(dest)
            committed.append(dest)
    except BaseException:
        for dest in reversed(committed):
            dest.replace(stage / dest.name)
        raise


def merge():
    """Build on one volume. Publish the manifest last as the commit marker."""
    frozen = snapshot()
    jobs = suite()
    sources = inputs(jobs)
    old = baseline()
    rows, devices, runs = [], Counter(), []
    with tempfile.TemporaryDirectory(dir=BASE, prefix="merge-") as tmp:
        stage = Path(tmp)
        for job, source in zip(jobs, sources, strict=True):
            folder = locate(job)
            if not folder:
                raise ValueError(f"Missing {relative_dir(job)}")
            staged = stage / relative_dir(job)
            shutil.copytree(folder, staged)
            row = verify(job, staged)
            audit = read(staged / "audit.json")
            if audit.get("controller_input_sha256") != source["sha256"]:
                raise ValueError("Controller input differs from baseline")
            initial_dir = (
                staged / "iteration_1" if row["iterations_used"] == 2 else staged
            )
            resolution = resolution_for(audit["gpu_name"])
            expected = followup_spec(
                source["spec"], job["pipeline_id"], job["raw_prompt"], resolution
            )
            if read(initial_dir / "spec.json") != expected:
                raise ValueError(
                    "Initial conditioned spec differs from the verified controller output"
                )
            rows.append(row)
            devices[audit["gpu_name"]] += 1
            product = job["product_id"]
            previous = ARCHIVE / relative_dir(old[product])
            runs.append(
                {
                    "product_id": product,
                    "pipeline_id": job["pipeline_id"],
                    "gpu_name": audit["gpu_name"],
                    "baseline_gpu_name": read(previous / "audit.json")["gpu_name"],
                    "baseline_spec": source["path"],
                    "controller_input_sha256": source["sha256"],
                    "controller_mode": audit["controller_mode"],
                    "octree_resolution": audit.get(
                        "actual_octree_resolution", resolution
                    ),
                    "foreground_fraction": audit["foreground_fraction"],
                    "components_dropped": audit["components_dropped"],
                    "cutout_model": audit["cutout_model"],
                    "render_source": audit["render_source"],
                    "passed": audit["passed"],
                    "diagnostics": {
                        "before": diagnostics(previous),
                        "after": diagnostics(staged),
                    },
                    "before": {k: old[product][k] for k in MEASURES},
                    "after": {k: row[k] for k in MEASURES},
                }
            )
        if len(rows) != 13 or len({r["product_id"] for r in rows}) != 13:
            raise ValueError("Expected 13 unique follow-up runs")
        csv_path = stage / "metrics_p3plus.csv"
        with (ARCHIVE / "metrics.csv").open(encoding="utf-8-sig", newline="") as f:
            fields = next(csv.reader(f))
        if fields != list(schema("benchmark_record")["properties"]):
            raise ValueError("Baseline CSV columns differ from schema")
        with csv_path.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        jsonl = stage / "metrics_p3plus.jsonl"
        jsonl.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                for row in rows
            ),
            encoding="utf8",
        )
        manifest = {
            "verified": len(rows),
            "per_device": dict(devices),
            "final_controller_modes": dict(Counter(r["controller_mode"] for r in runs)),
            "iterations": sum(r["iterations_used"] for r in rows),
            "passed_gate": sum(r["passed"] for r in runs),
            "protocol": {
                "initial": "Verified iteration-one P3/OOD output with the same product, input prompt and seed. Studio negatives are placed first to survive token limits.",
                "retry": "A failed gate triggers a second pass. Invalid Qwen correction JSON is discarded. The bounded alternative reuses the verified input, applies defect-specific conditions, advances the seed by one and adds five inference steps. Every prompt is safety checked.",
                "interpretation": "Descriptive paired comparison. Multiple interventions changed together. Octree resolution and device can differ from the baseline. Latency includes only the completed run and its own iterations.",
            },
            "mean_latency_sec_by_device": {
                device: fmean(
                    r["after"]["latency_total_sec"]
                    for r in runs
                    if r["gpu_name"] == device
                )
                for device in devices
            },
            "diagnostic_definitions": {
                "footprint_ratio": "Horizontal convex hull area of all Y-up GLB vertices divided by the hull area above the lowest 10% of height. Designed plinths can also increase this ratio.",
                "foreground_rgb_count": "Distinct RGB values across the six rendered views excluding caption bands and pixels whose minimum channel is at least 242.",
                "chromatic_fraction": "Fraction of those foreground pixels with RGB channel range above 10. Naturally neutral materials can have low values.",
            },
            "original_archive": frozen,
            "comparison": comparison(rows, old),
            "runs": runs,
            "sha256": {
                p.relative_to(stage).as_posix(): sha(p)
                for p in sorted(stage.rglob("*"))
                if p.is_file()
            },
        }
        marker = stage / "p3plus_manifest.json"
        write(marker, manifest)
        # A repeat merge is a verified no-op. Refuse to overwrite different
        # published results. Recover a partial commit after interruption.
        publish(stage, [stage / "runs", jsonl, csv_path, marker], manifest["sha256"])
    return manifest
