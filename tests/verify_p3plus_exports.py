"""Read-only cross-check of the published follow-up. Writes JSON to stdout.

Run python tests/verify_p3plus_exports.py after --merge. This needs the public
run tree and its baseline, and works even if the staging shards are absent.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colab_jobs import p3plus_results as results
from eval_geom.audit_mesh import stable


def _topology(mesh):
    # UV seams and STL triangle corners share positions but have distinct IDs.
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    counts = np.bincount(mesh.edges_unique_inverse.ravel())
    return {
        "face_count": len(mesh.faces),
        "non_manifold_edges": int((counts > 2).sum()),
        "boundary_edges": int((counts == 1).sum()),
        "watertight": bool(mesh.is_watertight),
    }


def inspect_export(folder):
    audit = results.read(folder / "audit.json")
    geometry = audit["geometry"]
    z_up = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    raw, final, stl = [
        trimesh.load(folder / name, force="mesh", process=False)
        for name in ("mesh_raw.glb", "mesh_final.glb", "mesh_printable.stl")
    ]
    raw.apply_transform(z_up)
    final.apply_transform(z_up)
    if final.triangles.shape != stl.triangles.shape or not np.allclose(
        final.triangles, stl.triangles, rtol=0, atol=1e-6
    ):
        raise ValueError(f"Final GLB and STL triangle coordinates differ in {folder}")
    error = float(np.max(np.abs(final.triangles - stl.triangles)))
    before = _topology(raw)
    after = _topology(final)
    if before != {
        "face_count": geometry["face_count"],
        "non_manifold_edges": geometry["non_manifold_edges"],
        "boundary_edges": geometry["boundary_edges"],
        "watertight": geometry["is_watertight_raw"],
    }:
        raise ValueError(f"Raw GLB disagrees with audit in {folder}")
    if (
        after != _topology(stl)
        or after["watertight"] != geometry["is_watertight_repaired"]
        or stable(stl) != geometry["base_stability_ok"]
    ):
        raise ValueError(f"Final topology or stability disagrees in {folder}")
    return {
        "product_id": audit["product_id"],
        "pipeline_id": audit["pipeline_id"],
        "iteration": audit["iteration"],
        "is_final": folder.name != "iteration_1",
        "raw": before,
        "final": after,
        "base_stability_ok": geometry["base_stability_ok"],
        "max_glb_stl_coordinate_error": error,
    }


def verify_publication():
    base = results.BASE
    marker = base / "p3plus_manifest.json"
    report = results.read(marker)
    csv_file = base / "metrics_p3plus.csv"
    jsonl = base / "metrics_p3plus.jsonl"
    paths = [csv_file, jsonl, *(base / "runs").rglob("*")]
    hashes = {
        p.relative_to(base).as_posix(): results.sha(p) for p in paths if p.is_file()
    }
    if hashes != report["sha256"]:
        raise ValueError("Published file list or checksum mismatch")
    if not (base / "original48_sha256.json").is_file() or (
        report["original_archive"] != results.snapshot()
    ):
        raise ValueError("Frozen baseline mismatch")
    rows = [json.loads(line) for line in jsonl.read_bytes().splitlines()]
    with (
        csv_file.open(encoding="utf-8-sig", newline="") as f,
        (results.ARCHIVE / "metrics.csv").open(encoding="utf-8-sig", newline="") as g,
    ):
        csv_rows = csv.DictReader(f)
        if csv_rows.fieldnames != next(csv.reader(g)) or list(csv_rows) != [
            {k: str(v) if v is not None else "" for k, v in row.items()} for row in rows
        ]:
            raise ValueError("CSV header or rows disagree with the baseline or JSONL")
    old = results.baseline()
    exports, devices = [], Counter()
    for job, row, run in zip(results.suite(), rows, report["runs"], strict=True):
        folder = base / results.relative_dir(job)
        key = job["product_id"]
        if row != results.verify(job, folder) or run["product_id"] != key:
            raise ValueError(f"Published record mismatch for {key}")
        for tag, path in (
            ("before", results.ARCHIVE / results.relative_dir(old[key])),
            ("after", folder),
        ):
            if results.diagnostics(path) != run["diagnostics"][tag]:
                raise ValueError(f"Diagnostic mismatch for {key} ({tag})")
        devices[results.read(folder / "audit.json")["gpu_name"]] += 1
        if row["iterations_used"] == 2:
            exports.append(inspect_export(folder / "iteration_1"))
        exports.append(inspect_export(folder))
    if (
        len(rows) != report["verified"]
        or len(exports) != report["iterations"]
        or devices != report["per_device"]
        or results.comparison(rows, old) != report["comparison"]
    ):
        raise ValueError("Manifest totals or comparison mismatch")
    return {
        "manifest_sha256": results.sha(marker),
        "files_verified": len(hashes),
        "runs_verified": len(rows),
        "iterations_verified": len(exports),
        "interpretation": (
            "The benchmark non_manifold_edges and face_count fields describe the raw mesh. "
            "Final counts below use the reloaded, position-welded GLB and STL. "
            "A verified export may still fail the watertightness or stability gate."
        ),
        "exports": exports,
    }


if __name__ == "__main__":
    print(json.dumps(verify_publication(), allow_nan=False, indent=2))
