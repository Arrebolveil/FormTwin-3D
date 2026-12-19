"""Run from the repo root via python -m colab_jobs.run_smoke_on_colab."""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colab_jobs.session import GPUS, ROOT, bundle, gpu_session


def verify_smoke(out):
    from PIL import Image

    from backend.llm_providers import validate
    from colab_jobs.paint_export import ensure_painted_glb

    audit = validate(json.loads((out / "audit.json").read_bytes()), "mesh_audit")
    if audit.get("painted"):
        ensure_painted_glb(out)
    elif audit.get("paint_mode") == "image_projected_vertex" and audit.get(
        "paint_fallback_reason"
    ):
        import trimesh

        mesh = trimesh.load(out / "mesh_raw.glb", force="mesh", process=False)
        if not len(mesh.faces) or mesh.visual.kind != "vertex":
            raise ValueError("Projected GLB missing vertex colors")
    else:
        raise RuntimeError(
            "Shape only: " + audit.get("paint_compile_failure", "missing paint")
        )
    for name in ("ref_2d.png", "views_6panel.png", "turntable.gif", "wireframe.png"):
        with Image.open(out / name) as image:
            image.verify()
    for name in ("mesh_final.glb", "mesh_printable.stl"):
        if not (out / name).stat().st_size:
            raise ValueError(f"Empty {name}")
    print(
        "Verified GLB",
        audit.get("paint_mode", "PBR"),
        audit["gpu_name"],
        audit["geometry"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", choices=GPUS, default="H100")
    parser.add_argument(
        "--high-mem", action="store_true", help="Request extra host RAM on T4"
    )
    args = parser.parse_args()
    out = ROOT / "results/smoke_test"
    if (out / "smoke_session.ipynb").exists() or (out / "mesh_raw.glb").exists():
        out = out / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        src = Path(tmp) / "source.zip"
        bundle(
            src,
            [
                "backend/*.py",
                "eval_geom/*.py",
                "schemas/*.schema.json",
                "colab_jobs/setup_and_smoke_hy3d.py",
                "colab_jobs/hy3d_worker.py",
                "colab_jobs/paint_export.py",
                "colab_jobs/project_color.py",
                "prompts/visual_auditor_6view.md",
            ],
        )
        with gpu_session(
            "hy3d_smoke", out / "smoke_session.ipynb", args.gpu, high_mem=args.high_mem
        ) as session:
            session.upload(src)
            session.module("setup_and_smoke_hy3d")
            try:
                # Separate processes release CUDA contexts and host allocations.
                session.module("hy3d_worker", "reference", timeout=2700)
                session.module("hy3d_worker", "shape", timeout=3600)
                try:
                    session.module("hy3d_worker", "paint", timeout=2700)
                except subprocess.CalledProcessError:
                    session.module("hy3d_worker", "recover", timeout=300)
                session.module("hy3d_worker", "audit", timeout=2700)
            except subprocess.CalledProcessError:
                session.fetch_tree("/content/output", out / "partial")
                raise
            for f in [
                "audit.json",
                "ref_2d.png",
                "shape.glb",
                "cut.png",
                "mesh_raw.glb",
                "mesh_final.glb",
                "mesh_printable.stl",
                "views_6panel.png",
                "wireframe.png",
                "turntable.gif",
            ]:
                session.transfer("download", "/content/output/" + f, out / f)
    verify_smoke(out)
    print("Smoke results", out)


if __name__ == "__main__":
    main()
