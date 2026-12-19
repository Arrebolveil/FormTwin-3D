"""Parallel tail shard worker running on a 2nd concurrent Colab GPU (T4 --high-mem).

Uses an isolated --config state file and writes strictly into results/parallel_tail/
so it has ZERO race conditions with t3's active L4 hy3d_bench session.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from jsonschema import ValidationError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab_jobs.run_phase3_benchmark import (
    adapter_files,
    check_record,
    plan,
    relative_dir,
)
from colab_jobs.session import bundle

TAIL_ROOT = ROOT / "results/parallel_tail"


class IsolatedColabSession:
    def __init__(self, name: str, config_path: Path):
        self.name = name
        self.config_path = str(config_path)

    def _run(self, *args, timeout=240, code=None, capture=False):
        return subprocess.run(
            ["colab", "--config", self.config_path, *args],
            cwd=ROOT,
            timeout=timeout,
            input=code,
            encoding="utf8",
            errors="replace",
            env={**os.environ, "PYTHONUTF8": "1", "COLAB_CLI_ASSIGN_RETRIES": "0"},
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.STDOUT,
            check=not capture,
        )

    def call(self, action, *args, **kwargs):
        return self._run(action, "-s", self.name, *map(str, args), **kwargs)

    def execute(self, code, timeout=1800):
        self.call(
            "exec",
            "--timeout",
            str(min(timeout, 1200)),
            code=code,
            timeout=timeout + 60,
        )

    def transfer(self, action, source, target, digest=None):
        for attempt in range(3):
            try:
                self.call(action, source, target, timeout=600)
                if digest and hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Checksum mismatch for {source}")
                return
            except (subprocess.SubprocessError, ValueError, OSError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)

    def upload(self, archive: Path):
        with tempfile.TemporaryDirectory(dir=archive.parent) as tmp, archive.open("rb") as src:
            chunk = Path(tmp) / "chunk.bin"
            index = 0
            while data := src.read(16 * 1024**2):
                chunk.write_bytes(data)
                self.transfer("upload", chunk, f"/content/input-{index:05d}.bin")
                index += 1
        self.execute(
            "import os, zipfile, shutil\nos.chdir('/content')\n"
            "with open('source.zip','wb') as dst:\n"
            f"    for i in range({index}):\n"
            "        with open(f'input-{i:05d}.bin','rb') as src: shutil.copyfileobj(src,dst)\n"
            "with zipfile.ZipFile('source.zip') as z: z.extractall()\n",
            180,
        )

    def fetch_tree(self, remote: str, destination: Path):
        self.execute(
            f"""
import hashlib, json, shutil
from pathlib import Path
source = Path({str(remote)!r})
assert source.is_dir(), f"Missing {{source}}"
archive = shutil.make_archive('/content/tail_res', 'zip', source)
checks = []
with open(archive, 'rb') as src:
    while data := src.read(16 * 1024**2):
        Path(f'/content/tail_res-{{len(checks)}}.bin').write_bytes(data)
        checks.append(hashlib.sha256(data).hexdigest())
Path('/content/tail_checks.json').write_text(json.dumps(checks))
""",
            300,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            part = Path(tmp) / "part.bin"
            self.transfer("download", "/content/tail_checks.json", part)
            checks = json.loads(part.read_bytes())
            archive = Path(tmp) / "result.zip"
            with archive.open("wb") as dst:
                for i, digest in enumerate(checks):
                    self.transfer("download", f"/content/tail_res-{i}.bin", part, digest)
                    dst.write(part.read_bytes())
            staged = Path(tmp) / "staged"
            with zipfile.ZipFile(archive) as z:
                z.extractall(staged)
            if destination.exists():
                destination.rename(destination.with_name(f"{destination.name}.bak-{time.time_ns()}"))
            staged.rename(destination)

    def module(self, name: str, *args, timeout=3000):
        cmd = ["-u", "-m", "colab_jobs." + name, *args]
        self.execute(
            "import os, sys, subprocess\n"
            "env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_XET='1', "
            "TORCH_CUDA_ARCH_LIST='7.5;8.0;8.9;9.0', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')\n"
            "env.pop('HF_TOKEN', None)\n"
            f"cmd = [sys.executable, *{cmd!r}]\n"
            "with subprocess.Popen(cmd, cwd='/content', env=env, stdout=subprocess.PIPE, "
            "stderr=subprocess.STDOUT, text=True, errors='replace') as proc:\n"
            "    for line in proc.stdout: print(line.rstrip(), flush=True)\n"
            "    if proc.wait(): raise subprocess.CalledProcessError(proc.returncode, cmd)\n",
            timeout,
        )

    def stop(self):
        for attempt in range(3):
            try:
                res = self.call("stop", timeout=90, capture=True)
                print(res.stdout, flush=True)
                res.check_returncode()
                return
            except (OSError, subprocess.SubprocessError):
                if attempt == 2:
                    raise
                time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices", required=True, help="Comma-separated job indices to execute")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--high-mem", action="store_true")
    parser.add_argument("--session", default="hy3d_tail_t4")
    args = parser.parse_args()

    jobs = plan()
    indices = [int(x.strip()) for x in args.indices.split(",") if x.strip()]
    files = adapter_files()

    TAIL_ROOT.mkdir(parents=True, exist_ok=True)
    log_jsonl = TAIL_ROOT / "metrics_tail.jsonl"
    cfg_path = Path(tempfile.gettempdir()) / f"colab_cfg_{args.session}.json"
    if cfg_path.exists():
        cfg_path.unlink()

    # Filter out any jobs already completed in EITHER main results/ or parallel_tail/
    todo = []
    for idx in indices:
        job = jobs[idx]
        rel = relative_dir(job)
        if (ROOT / "results" / rel / "record.json").is_file() or (TAIL_ROOT / rel / "record.json").is_file():
            print(f"[SKIP] {idx} {rel} already completed", flush=True)
            continue
        todo.append(idx)

    if not todo:
        print("All requested tail jobs already complete!", flush=True)
        return

    print(f"Launching parallel GPU shard '{args.session}' ({args.gpu}, high_mem={args.high_mem}) for {len(todo)} jobs: {todo}", flush=True)
    with tempfile.TemporaryDirectory(dir=TAIL_ROOT) as tmp:
        archive = Path(tmp) / "source.zip"
        bundle(
            archive,
            [
                "backend/*.py",
                "eval_geom/*.py",
                "schemas/*.schema.json",
                "colab_jobs/*.py",
                "prompts/*.md",
                "datasets/benchmark_prompts.json",
                *files,
            ],
        )
        sess = IsolatedColabSession(args.session, cfg_path)
        max_attempts = 5
        for attempt in range(max_attempts):
            remaining = [
                idx for idx in todo
                if not (ROOT / "results" / relative_dir(jobs[idx]) / "record.json").is_file()
                and not (TAIL_ROOT / relative_dir(jobs[idx]) / "record.json").is_file()
            ]
            if not remaining:
                print("All tail jobs completed!", flush=True)
                break
            if cfg_path.exists():
                cfg_path.unlink()
            print(f"=== Tail attempt {attempt+1}/{max_attempts}: {len(remaining)} jobs left: {remaining} ===", flush=True)
            new_args = ["--gpu", args.gpu] + (["--high-mem"] if args.high_mem else [])
            allocated = False
            try:
                res = sess.call("new", *new_args, timeout=300, capture=True)
                print(res.stdout, flush=True)
                res.check_returncode()
                allocated = True
                sess.upload(archive)
                sess.module("setup_and_smoke_hy3d", timeout=1800)
                for idx in remaining:
                    job = jobs[idx]
                    rel = relative_dir(job)
                    if (ROOT / "results" / rel / "record.json").is_file():
                        print(f"[MEET-IN-MIDDLE SKIP] {idx} {rel} completed by primary L4!", flush=True)
                        continue
                    print(f"[TAIL START] {idx} {rel}", flush=True)
                    sess.module("run_phase3_benchmark", "--worker", str(idx), timeout=3600)
                    dest = TAIL_ROOT / rel
                    sess.fetch_tree("/content/results/" + rel.as_posix(), dest)
                    rec = check_record(json.loads((dest / "record.json").read_bytes()), job)
                    with log_jsonl.open("a", encoding="utf8") as f:
                        f.write(json.dumps(rec, allow_nan=False, ensure_ascii=False) + "\n")
                    print(f"[TAIL DONE] {idx} {rel} -> watertight={rec['is_watertight_final']} vlm={rec['vlm_overall_score']}", flush=True)
            except (
                OSError,
                subprocess.SubprocessError,
                ValueError,
                ValidationError,
                zipfile.BadZipFile,
            ) as exc:
                if attempt + 1 == max_attempts:
                    raise
                print(f"[TAIL RECOVERABLE ERROR] {type(exc).__name__}: {exc}", flush=True)
            else:
                return
            finally:
                try:
                    if allocated:
                        notebook = TAIL_ROOT / f"{args.session}_a{attempt+1}.ipynb"
                        sess.call("log", "-o", str(notebook), timeout=60, capture=True)
                except (OSError, subprocess.SubprocessError) as exc:
                    print("Log export warning:", exc, flush=True)
                finally:
                    if allocated or cfg_path.exists():
                        sess.stop()
            time.sleep(10 if allocated else 30)


if __name__ == "__main__":
    main()
