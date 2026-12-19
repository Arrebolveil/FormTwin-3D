"""Run the 13 follow-ups without writing to the original benchmark.

Use --dry-run, then --shard both (or individual --shard l4 / --shard t4),
then --merge. Each verified download is independently resumable.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.orchestrator import run_single_product
from colab_jobs.p3plus_results import (
    BASE,
    SHARDS,
    file_hashes,
    gpu_class,
    inputs,
    locate,
    merge,
    read,
    resolution_for,
    snapshot,
    suite,
    verify,
    write,
)
from colab_jobs.run_phase3_benchmark import (
    adapter_files,
    package_result,
    relative_dir,
)
from colab_jobs.run_phase3_benchmark import remaining_seconds as account_seconds
from colab_jobs.session import ROOT, AllocationUnavailable, Session, _run, bundle, idle

INDICES = {"l4": tuple(range(8)), "t4": tuple(range(8, 13))}
PRIMARY = ("H100", "A100", "L4")


def remaining_seconds():
    return account_seconds(reserve=500)


def device_order(shard, primary=None):
    if shard == "l4":  # Historical shard names are stable for resume.
        return PRIMARY
    return ("L4", "T4") if primary in ("H100", "A100") else ("T4",)


def log(shard, *args):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), f"[{shard}]", *args, flush=True)


class ShardSession(Session):
    """Dedicated CLI state for each named runtime. Never stop the peer."""

    def __init__(self, shard):
        super().__init__(f"hy3d_p3plus_{shard}")
        self.config = Path(tempfile.gettempdir()) / f"colab_cfg_{self.name}.json"

    def call(self, action, *args, **kwargs):
        return _run(
            action, "-s", self.name, *map(str, args), config=self.config, **kwargs
        )

    def stop(self):
        for attempt in range(3):
            try:
                result = self.call("stop", timeout=90, capture=True)
                if result.returncode == 0 or idle():
                    return
                result.check_returncode()
            except (OSError, subprocess.SubprocessError):
                if attempt == 2:
                    raise
                time.sleep(3)


@contextmanager
def allocated(shard, primary=None):
    session = ShardSession(shard)
    for gpu in device_order(shard, primary):
        options = ["--high-mem"] if gpu == "T4" else []
        success = False
        try:
            log(shard, "REQUEST", session.name, gpu, *options)
            result = session.call(
                "new", "--gpu", gpu, *options, timeout=300, capture=True
            )
            if result.returncode:
                detail = re.sub(r"https?://\S+", "[url]", result.stdout or "")
                detail = " ".join(detail.split())[-460:]
                log(shard, gpu, "allocation failed", result.returncode, detail)
                if re.search(
                    r"\b401\b|unauthenticated|invalid.grant|not (?:logged|signed) in"
                    r"|invalid credentials|please (?:log|sign) in|session already exists",
                    detail,
                    re.IGNORECASE,
                ):
                    raise RuntimeError("Colab login or session state needs attention")
                # The service also rejects individual accelerator types with
                # non-503 availability errors. Try each tier at most once.
                continue
            success = True
            session.gpu = gpu
            log(shard, "ALLOCATED", session.name, gpu, *options)
            yield session
            return
        finally:
            if success:
                session.stop()
            else:
                # Never use --all or a peer's config for a partial assignment.
                session.call("stop", timeout=90, capture=True)
            log(
                shard, "STOPPED" if success else "Allocation cleanup", session.name, gpu
            )
    raise AllocationUnavailable(f"No available GPU among eligible tiers for {shard}")


def worker(index):
    """Colab only. Do not send the 48-run archive to the remote machine."""
    if ROOT != Path("/content"):
        raise RuntimeError("Worker is only supported on Colab")
    import torch

    jobs = suite()
    job = jobs[index]
    source = read(ROOT / "p3plus_inputs.json")[index]
    device = torch.cuda.get_device_name()
    log(device, "RUN", job["product_id"], job["pipeline_id"], source["path"])
    result = run_single_product(
        **job,
        results_dir=BASE,
        refined_spec=source["spec"],
        enable_pbr_paint=True,
        octree_resolution=resolution_for(device),
    )
    if result["safety_blocked"]:
        raise PermissionError(f"Generation declined for {job['product_id']}")
    folder = BASE / relative_dir(job)
    for directory in (folder, folder / "iteration_1"):
        if directory.is_dir():
            audit = read(directory / "audit.json")
            audit.update(
                controller_input_sha256=source["sha256"],
                controller_input=source["path"],
                controller_mode="verified_initial_spec"
                if audit["iteration"] == 1
                else audit["correction_mode"],
            )
            write(directory / "audit.json", audit)
    write(folder / "record.json", result["record"])
    package_result(folder)
    log(device, "PACKAGED", job["product_id"])


def source_bundle(archive, specs):
    bundle(
        archive,
        [
            "backend/*.py",
            "eval_geom/*.py",
            "schemas/*.schema.json",
            "colab_jobs/*.py",
            "prompts/*.md",
            "datasets/benchmark_prompts.json",
            *adapter_files(),
        ],
    )
    with zipfile.ZipFile(archive, "a", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("p3plus_inputs.json", json.dumps(specs, allow_nan=False))


def receive(session, job, shard, source):
    dest = BASE / f"{shard}_shard" / relative_dir(job)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix="download-") as tmp:
        staged = Path(tmp) / "run"
        remote = (Path("/content/results/p3plus") / relative_dir(job)).as_posix()
        session.fetch_tree(remote, staged)
        row = verify(job, staged, check_hash=False)
        audit = read(staged / "audit.json")
        if (
            audit["controller_input_sha256"] != source["sha256"]
            or gpu_class(audit["gpu_name"]) != session.gpu
        ):
            raise ValueError("Unexpected controller source or GPU")
        write(staged / "download_sha256.json", file_hashes(staged))
        if locate(job) or dest.exists():
            raise FileExistsError(f"Concurrent result for {relative_dir(job)}")
        staged.rename(dest)
    log(
        shard,
        "VERIFIED",
        job["product_id"],
        audit["gpu_name"],
        "iterations",
        row["iterations_used"],
        "watertight",
        row["is_watertight_final"],
        "stable",
        row["base_stability_ok"],
        "vlm",
        row["vlm_overall_score"],
        "render",
        audit["render_source"],
        "foreground",
        round(audit["foreground_fraction"], 3),
        "model",
        audit["cutout_model"],
    )


def remaining(jobs, indices, specs):
    todo = []
    for i in indices:
        folder = locate(jobs[i])
        if folder is None:
            todo.append(i)
            continue
        verify(jobs[i], folder)
        if read(folder / "audit.json")["controller_input_sha256"] != specs[i]["sha256"]:
            raise ValueError("Baseline changed since previous run")
        log("local", "RESUME", jobs[i]["product_id"])
    return todo


def run_shard(shard, jobs, specs, archive, pending, unavailable, cancel, primary):
    other = "t4" if shard == "l4" else "l4"
    # Reserve the best device for the primary, then start the peer immediately
    # while the primary uploads its models and builds the native extensions.
    primary_gpu = primary.result() if shard == "t4" else None
    todo = list(pending[shard])
    failures = 0
    while todo and not cancel.is_set():
        before = len(todo)
        if remaining_seconds() < 2700:
            raise RuntimeError("Insufficient compute budget for setup and a job")
        try:
            with allocated(shard, primary_gpu) as session:
                if shard == "l4" and not primary.done():
                    primary.set_result(session.gpu)
                session.upload(archive)
                log(shard, "BOOTSTRAP")
                session.module("setup_and_smoke_hy3d", "--p3plus", timeout=1800)
                log(shard, "READY")
                while todo and not cancel.is_set():
                    seconds = remaining_seconds()
                    if seconds < 2700:
                        raise RuntimeError(
                            "Stopping before the next run to preserve CU budget"
                        )
                    i = todo[0]
                    job = jobs[i]
                    log(shard, "START", i, job["product_id"], job["pipeline_id"])
                    session.module(
                        "run_p3plus_suite",
                        "--worker",
                        str(i),
                        timeout=min(4200, seconds),
                    )
                    # Retry an interrupted transfer on the same runtime before
                    # considering a new generation of this product.
                    for attempt in range(3):
                        try:
                            receive(session, job, shard, specs[i])
                            break
                        except (
                            subprocess.SubprocessError,
                            zipfile.BadZipFile,
                            OSError,
                        ):
                            if attempt == 2:
                                raise
                            time.sleep(3)
                    todo.pop(0)
                    if not todo and unavailable[other].is_set():
                        todo.extend(remaining(jobs, pending[other], specs))
                        unavailable[other].clear()
                        log(shard, "Taking over after peer allocation failure", todo)
        except AllocationUnavailable as exc:
            log(shard, exc)
            unavailable[shard].set()
            return
        except subprocess.SubprocessError as exc:
            failures = 1 if len(todo) < before else failures + 1
            log(
                shard,
                "Interrupted",
                type(exc).__name__,
                str(exc)[:160],
                "pending",
                todo,
            )
            if failures >= 2 or not todo:
                raise
            time.sleep(10)


def execute(selected, jobs, specs):
    indices = {key: INDICES[key] if selected in ("both", key) else () for key in SHARDS}
    pending = {key: remaining(jobs, ids, specs) for key, ids in indices.items()}
    if not any(pending.values()):
        log("local", "All requested jobs already verified")
        return
    if selected == "both" and not idle():
        raise RuntimeError(
            "There is an active Colab session. No new session requested."
        )
    unavailable = {shard: threading.Event() for shard in SHARDS}
    cancel = threading.Event()
    primary = Future()
    if not pending["l4"]:
        primary.set_result(None)

    def drive(key, archive):
        try:
            run_shard(key, jobs, specs, archive, pending, unavailable, cancel, primary)
        finally:
            # Release a peer even if the initial usage check or allocation fails.
            if key == "l4" and not primary.done():
                primary.set_result(None)

    try:
        with tempfile.TemporaryDirectory(dir=BASE, prefix="upload-") as tmp:
            archive = Path(tmp) / "suite.zip"
            source_bundle(archive, specs)
            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks = [
                    pool.submit(drive, shard, archive)
                    for shard in SHARDS
                    if pending[shard]
                ]
                try:
                    for task in tasks:
                        task.result()
                except KeyboardInterrupt:
                    cancel.set()
                    raise
    finally:
        if selected == "both" and not idle():
            raise RuntimeError(
                "Session teardown unconfirmed. Inspect the isolated named sessions."
            )
    missing = [i for batch in pending.values() for i in batch if not locate(jobs[i])]
    if missing:
        raise AllocationUnavailable(
            f"Unfinished jobs after allocation failure: {missing}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--shard", choices=(*SHARDS, "both"))
    group.add_argument("--merge", action="store_true")
    group.add_argument("--worker", type=int, choices=range(13), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker is not None:
        return worker(args.worker)
    if args.merge:
        report = merge()
        print(
            json.dumps(
                {key: report[key] for key in ("verified", "per_device", "comparison")},
                indent=2,
            )
        )
        return
    jobs = suite()
    specs = inputs(jobs)
    adapter_files()
    if args.dry_run:
        for shard, indices in INDICES.items():
            for i in indices:
                log(
                    shard,
                    i,
                    relative_dir(jobs[i]).as_posix(),
                    "seed",
                    jobs[i]["seed"],
                    "verified input",
                    specs[i]["sha256"][:12],
                )
        print("13 validated specs, no GPU allocation")
        return
    BASE.mkdir(parents=True, exist_ok=True)
    # Prevent a second local process from claiming the same named session.
    locks = []
    try:
        for key in SHARDS:
            if args.shard in (key, "both"):
                lock = BASE / f".{key}.lock"
                with lock.open("x") as f:
                    locks.append(lock)
                    f.write(str(os.getpid()))
        log("local", "Original archive", snapshot())
        execute(args.shard, jobs, specs)
    finally:
        for path in locks:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
