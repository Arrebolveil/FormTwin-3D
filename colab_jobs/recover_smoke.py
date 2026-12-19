"""Recover an active smoke VM after a disconnected CLI, then release it."""

import subprocess

from colab_jobs.run_smoke_on_colab import verify_smoke
from colab_jobs.session import ROOT, Session

OUT = ROOT / "results/smoke_test"


def main():
    session = Session("hy3d_smoke")
    try:
        session.execute(
            """
from pathlib import Path
import json
base = Path('/content/output')
assert (base / 'shape.glb').is_file()
p = Path('/content/hy/hy3dpaint/hunyuanpaintpbr/pipeline.py')
before = 'getattr(self.unet, f"learned_text_clip_{token}").unsqueeze'
after = 'getattr(self.unet, f"learned_text_clip_{token}").to(self._execution_device).unsqueeze'
code = p.read_text().replace(before, after)
assert after in code
p.write_text(code)
progress = base/'progress.json'
metrics = json.loads(progress.read_text())
for key in ('painted','paint_mode','paint_fallback_reason','paint_compile_failure'):
    metrics.pop(key, None)
progress.write_text(json.dumps(metrics))
for f in ('mesh_raw.glb','paint_error.txt','audit.json'):
    if (base/f).exists():
        (base/f).rename(base/('first_'+f))
print('Resuming from saved shape', metrics)
""",
            timeout=120,
        )
        try:
            session.module("hy3d_worker", "paint", timeout=2400)
        except subprocess.CalledProcessError:
            session.module("hy3d_worker", "recover", timeout=300)
        session.module("hy3d_worker", "audit", timeout=2400)
        for file in (
            "audit.json",
            "mesh_raw.glb",
            "mesh_final.glb",
            "mesh_printable.stl",
            "views_6panel.png",
            "wireframe.png",
            "turntable.gif",
            "progress.json",
        ):
            session.transfer("download", "/content/output/" + file, OUT / file)
    finally:
        try:
            session.call("log", "-o", OUT / "smoke_session.ipynb")
        finally:
            session.stop()
    verify_smoke(OUT)


if __name__ == "__main__":
    main()
