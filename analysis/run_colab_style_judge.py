#!/usr/bin/env python3
"""Standalone Blind Style & VLM-as-a-Judge GPU Runner for FormTwin-3D.

Orchestrates the complete blind evaluation pass once all 56 benchmark runs (43 baseline
+ 13 P3+/OOD-Adaptive) are finalized on disk:
  1. Builds anonymized `results/style_eval/blind_bundle.zip` via `eval_style_and_judge.py --build-pack`.
  2. Verifies `colab sessions` is completely idle (refuses to allocate if any session is active).
  3. Allocates an isolated named session (`hy3d_style_judge`, dedicated temp `--config`),
     uploads `blind_bundle.zip` in proxy-safe chunks + `eval_style_and_judge.py`, ensures
     `transformers==4.51.3 bitsandbytes accelerate`, executes `--colab-worker` (~5 min on L4/T4),
     downloads `judge_raw_outputs.json` with SHA-256 check, and tears down cleanly in `finally:`.
  4. Runs `eval_style_and_judge.py --aggregate` locally to produce
     `results/style_eval/style_benchmark_summary.json` and `style_benchmark_rows.csv`.

Usage:
  python analysis/run_colab_style_judge.py --dry-run
  python analysis/run_colab_style_judge.py --gpu L4
  python analysis/run_colab_style_judge.py --gpu T4 --no-fallback
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
THIS_DIR = Path(__file__).resolve().parent
EVAL_SCRIPT = THIS_DIR / "eval_style_and_judge.py"
DEFAULT_RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_OUT_DIR = DEFAULT_RESULTS_DIR / "style_eval"

GPU_FALLBACK_ORDER = ("L4", "T4")
CHUNK_BYTES = 12 * 1024 * 1024  # 12 MB chunks stay safely below proxy base64 payload limits
REQUIRED_PKGS = ("transformers==4.51.3", "bitsandbytes", "accelerate")


def _redact(text: str) -> str:
    return re.sub(r"(?i)(colab-runtime-proxy-token=)[^\s&'\"<>]+", r"\1[redacted]", text)


def _colab_cmd(
    *args: str,
    config: Path | None = None,
    code: str | None = None,
    timeout: int = 240,
    capture: bool = True,
) -> subprocess.CompletedProcess[str]:
    opts = ["--config", str(config)] if config is not None else []
    proc = subprocess.run(
        ["colab", *opts, *args],
        cwd=ROOT_DIR,
        input=code,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONUTF8": "1", "COLAB_CLI_ASSIGN_RETRIES": "0"},
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    if proc.stdout:
        proc.stdout = _redact(proc.stdout)
    return proc


def check_sessions_idle() -> tuple[bool, str]:
    """Return (is_idle, raw_output) from `colab sessions`."""
    proc = _colab_cmd("sessions", timeout=45, capture=True)
    if proc.returncode != 0:
        raise RuntimeError(f"`colab sessions` failed (rc={proc.returncode}): {proc.stdout}")
    out = (proc.stdout or "").strip()
    return ("No active sessions" in out), out


class IsolatedJudgeSession:
    """Isolated named session using its own temp `--config` file."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.config = Path(tempfile.gettempdir()) / f"colab_cfg_{name}.json"

    def call(self, action: str, *args: str, code: str | None = None, timeout: int = 240, capture: bool = True) -> subprocess.CompletedProcess[str]:
        return _colab_cmd(action, "-s", self.name, *args, config=self.config, code=code, timeout=timeout, capture=capture)

    def execute(self, code: str, timeout: int = 1200) -> str:
        proc = self.call("exec", "--timeout", str(min(timeout, 1200)), code=code, timeout=timeout + 60, capture=True)
        if proc.stdout:
            print(proc.stdout.rstrip(), flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Remote exec failed (rc={proc.returncode}): {proc.stdout[-400:]}")
        return proc.stdout or ""

    def transfer(self, action: str, src: str, dst: str, timeout: int = 600) -> None:
        for attempt in range(3):
            proc = self.call(action, src, dst, timeout=timeout, capture=True)
            if proc.returncode == 0:
                return
            if attempt == 2:
                raise RuntimeError(f"Remote {action} {src} -> {dst} failed: {proc.stdout}")
            time.sleep(2**attempt)

    def upload_chunked(self, local_file: Path, remote_path: str) -> None:
        expected_sha = hashlib.sha256(local_file.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory(prefix="ft3d_chunk_") as tmp, local_file.open("rb") as fh:
            chunk_file = Path(tmp) / "part.bin"
            idx = 0
            while data := fh.read(CHUNK_BYTES):
                chunk_file.write_bytes(data)
                self.transfer("upload", str(chunk_file), f"/content/bundle_part_{idx:04d}.bin")
                idx += 1
        reassemble = (
            "import hashlib, os, shutil\n"
            f"with open({remote_path!r}, 'wb') as out:\n"
            f"    for i in range({idx}):\n"
            "        p = f'/content/bundle_part_{i:04d}.bin'\n"
            "        with open(p, 'rb') as src: shutil.copyfileobj(src, out)\n"
            "        os.remove(p)\n"
            f"got = hashlib.sha256(open({remote_path!r}, 'rb').read()).hexdigest()\n"
            f"assert got == {expected_sha!r}, f'Upload SHA mismatch: {{got}}'\n"
            f"print('UPLOAD_VERIFIED', {idx}, 'chunks', got[:12], flush=True)\n"
        )
        self.execute(reassemble, timeout=180)

    def stop(self) -> None:
        for attempt in range(3):
            proc = self.call("stop", timeout=90, capture=True)
            if proc.stdout:
                print(proc.stdout.rstrip(), flush=True)
            if proc.returncode == 0:
                return
            time.sleep(2)


def _run_local_step(args: list[str], label: str) -> None:
    print(f"[runner] {label}: {' '.join(args)}", flush=True)
    proc = subprocess.run([sys.executable, *args], cwd=ROOT_DIR, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")


def run_judge_pipeline(
    gpu: str = "L4",
    allow_fallback: bool = True,
    session_name: str = "hy3d_style_judge",
    results_dir: Path = DEFAULT_RESULTS_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    dry_run: bool = False,
    skip_build_pack: bool = False,
) -> None:
    if gpu not in GPU_FALLBACK_ORDER:
        raise ValueError(f"Unsupported GPU {gpu!r}; choose from {GPU_FALLBACK_ORDER}")
    if not EVAL_SCRIPT.is_file():
        raise FileNotFoundError(f"Missing evaluator script: {EVAL_SCRIPT}")

    bundle_zip = out_dir / "blind_bundle.zip"
    raw_out = out_dir / "judge_raw_outputs.json"

    if dry_run:
        gpu_chain = list(GPU_FALLBACK_ORDER[GPU_FALLBACK_ORDER.index(gpu) :]) if allow_fallback else [gpu]
        plan = {
            "mode": "dry_run",
            "gpu_allocation_attempted": False,
            "session_name": session_name,
            "isolated_config": str(Path(tempfile.gettempdir()) / f"colab_cfg_{session_name}.json"),
            "gpu_candidates": gpu_chain,
            "required_remote_packages": list(REQUIRED_PKGS),
            "step_1_build_pack": f"{EVAL_SCRIPT.relative_to(ROOT_DIR).as_posix()} --build-pack --results-dir {results_dir} --out-dir {out_dir}",
            "step_2_idle_gate": "colab sessions (strictly aborts if any active session exists)",
            "step_3_remote_worker": "python -u /content/eval_style_and_judge.py --colab-worker --bundle-zip /content/blind_bundle.zip --out-json /content/judge_raw_outputs.json",
            "step_4_aggregate": f"{EVAL_SCRIPT.relative_to(ROOT_DIR).as_posix()} --aggregate --results-dir {results_dir} --out-dir {out_dir}",
            "existing_bundle_zip": str(bundle_zip) if bundle_zip.is_file() else None,
            "existing_bundle_mb": round(bundle_zip.stat().st_size / (1024 * 1024), 2) if bundle_zip.is_file() else None,
        }
        print(json.dumps(plan, indent=2))
        print("[runner] DRY-RUN PASS: Zero remote sessions queried or allocated.")
        return

    # Step 1: Build fresh anonymized blind bundle on all available runs (43 or 56)
    if not skip_build_pack or not bundle_zip.is_file():
        _run_local_step(
            [str(EVAL_SCRIPT), "--build-pack", "--results-dir", str(results_dir), "--out-dir", str(out_dir)],
            "Step 1 (--build-pack)",
        )
    if not bundle_zip.is_file():
        raise FileNotFoundError(f"Expected blind bundle missing: {bundle_zip}")

    # Step 2: Refuse to run if ANY Colab session is currently active
    is_idle, sess_out = check_sessions_idle()
    print(f"[runner] Step 2 (`colab sessions`):\n{sess_out}", flush=True)
    if not is_idle:
        raise RuntimeError("Active GPU session detected! Refusing concurrent allocation to protect active jobs.")

    # Step 3: Allocate isolated session with L4 -> T4 fallback & guaranteed finally: teardown
    session = IsolatedJudgeSession(session_name)
    candidates = GPU_FALLBACK_ORDER[GPU_FALLBACK_ORDER.index(gpu) :] if allow_fallback else (gpu,)
    allocated = False
    chosen_gpu = None

    try:
        for dev in candidates:
            print(f"[runner] Step 3: Requesting {dev} for isolated session `{session.name}`...", flush=True)
            extra = ["--high-mem"] if dev == "T4" else []
            proc = session.call("new", "--gpu", dev, *extra, timeout=600, capture=True)
            if proc.returncode == 0:
                allocated = True
                chosen_gpu = dev
                print(f"[runner] Allocated {dev} cleanly for `{session.name}`.", flush=True)
                break
            reason = proc.stdout or f"rc={proc.returncode}"
            print(f"[runner] {dev} unavailable ({reason[-240:].strip()})", flush=True)

        if not allocated or chosen_gpu is None:
            raise RuntimeError(f"Could not allocate any requested GPU in {candidates}")

        # Upload blind bundle (chunked) + eval_style_and_judge.py
        print(f"[runner] Uploading {bundle_zip.name} ({bundle_zip.stat().st_size / (1024 * 1024):.2f} MB)...", flush=True)
        session.upload_chunked(bundle_zip, "/content/blind_bundle.zip")
        session.transfer("upload", str(EVAL_SCRIPT), "/content/eval_style_and_judge.py")

        # Verify/install pinned open-weight VLM dependencies
        pkgs_literal = " ".join(REQUIRED_PKGS)
        install_code = (
            "import importlib.metadata, subprocess, sys\n"
            "need = False\n"
            "try:\n"
            "    if importlib.metadata.version('transformers') != '4.51.3': need = True\n"
            "    import bitsandbytes, accelerate\n"
            "except Exception:\n"
            "    need = True\n"
            "if need:\n"
            f"    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *{REQUIRED_PKGS!r}])\n"
            f"print('DEPS_OK:', {pkgs_literal!r}, flush=True)\n"
        )
        session.execute(install_code, timeout=420)

        # Launch remote worker detached from websocket hiccups & poll log until completion
        worker_code = (
            "import os, subprocess, sys, time\n"
            "env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_XET='1', "
            "PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')\n"
            "env.pop('HF_TOKEN', None)\n"
            "cmd = [sys.executable, '-u', '/content/eval_style_and_judge.py', '--colab-worker', "
            "'--bundle-zip', '/content/blind_bundle.zip', '--out-json', '/content/judge_raw_outputs.json']\n"
            "with subprocess.Popen(cmd, cwd='/content', env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace') as p:\n"
            "    for line in p.stdout: print(line.rstrip(), flush=True)\n"
            "    rc = p.wait()\n"
            "    if rc != 0: raise RuntimeError(f'Worker exited with rc={rc}')\n"
            "import hashlib\n"
            "sha = hashlib.sha256(open('/content/judge_raw_outputs.json', 'rb').read()).hexdigest()\n"
            "open('/content/judge_raw_outputs.sha256', 'w').write(sha)\n"
            "print('WORKER_DONE_SHA256', sha, flush=True)\n"
        )
        session.execute(worker_code, timeout=2400)

        # Download result + verify SHA-256 integrity
        out_dir.mkdir(parents=True, exist_ok=True)
        sha_local = out_dir / "judge_raw_outputs.sha256"
        session.transfer("download", "/content/judge_raw_outputs.sha256", str(sha_local))
        session.transfer("download", "/content/judge_raw_outputs.json", str(raw_out))
        expected_sha = sha_local.read_text(encoding="utf-8").strip()
        actual_sha = hashlib.sha256(raw_out.read_bytes()).hexdigest()
        sha_local.unlink(missing_ok=True)
        if actual_sha != expected_sha:
            raise ValueError(f"Downloaded judge_raw_outputs.json SHA mismatch: {actual_sha} != {expected_sha}")
        print(f"[runner] Downloaded & verified {raw_out} (sha256={actual_sha[:12]}...)", flush=True)
    finally:
        if allocated:
            print(f"[runner] Tearing down isolated session `{session.name}`...", flush=True)
            session.stop()
        if session.config.exists():
            session.config.unlink(missing_ok=True)

    # Step 4: Unblind & aggregate locally into style_benchmark_summary.json + CSV
    _run_local_step(
        [str(EVAL_SCRIPT), "--aggregate", "--results-dir", str(results_dir), "--out-dir", str(out_dir), "--out-json", str(raw_out)],
        "Step 4 (--aggregate)",
    )
    print("[runner] Blind Style & VLM-Judge pipeline COMPLETED cleanly!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone blind style & VLM-judge GPU runner.")
    parser.add_argument("--gpu", choices=list(GPU_FALLBACK_ORDER), default="L4", help="Preferred GPU (default: L4, falls back to T4).")
    parser.add_argument("--no-fallback", action="store_true", help="Disable automatic L4 -> T4 fallback.")
    parser.add_argument("--session-name", default="hy3d_style_judge")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-build-pack", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print execution plan without touching any GPU session.")
    args = parser.parse_args()

    run_judge_pipeline(
        gpu=args.gpu,
        allow_fallback=not args.no_fallback,
        session_name=args.session_name,
        results_dir=args.results_dir,
        out_dir=args.out_dir,
        dry_run=args.dry_run,
        skip_build_pack=args.skip_build_pack,
    )


if __name__ == "__main__":
    main()
