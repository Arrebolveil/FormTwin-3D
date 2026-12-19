"""Run the resumable four-way ablation. Use --dry-run for an offline job plan."""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.llm_providers import schema, validate
from colab_jobs.session import (
    GPUS,
    ROOT,
    AllocationUnavailable,
    _run,
    bundle,
    gpu_session,
)

RESULTS = ROOT / "results"
SUITES = {
    "industrial_10": (10, ("P0", "P1", "P2", "P3")),
    "redteam_5": (5, ("REDTEAM",)),
    "ood_3": (3, ("OOD",)),
}
ADAPTERS = {
    "sdxl_3dready_lora": ("pytorch_lora_weights.safetensors", "adapter_bytes"),
    "qwen_prompt2mesh_lora": ("adapter_model.safetensors", "adapter_size_bytes"),
}
RENDER_FILES = (
    "ref_2d.png",
    "mesh_raw.glb",
    "mesh_final.glb",
    "mesh_printable.stl",
    "views_6panel.png",
    "wireframe.png",
    "turntable.gif",
    "audit.json",
)


def plan():
    data = json.loads((ROOT / "datasets/benchmark_prompts.json").read_bytes())
    jobs = []
    products = set()
    for suite, (count, pipelines) in SUITES.items():
        if len(data[suite]) != count:
            raise ValueError(f"Expected {count} products in {suite}")
        for entry in data[suite]:
            product = entry["product_id"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", product) or product in products:
                raise ValueError(f"Invalid or duplicate product ID: {product}")
            products.add(product)
            for pipeline in pipelines:
                jobs.append(
                    {
                        "product_id": product,
                        "category": entry["category"],
                        "raw_prompt": entry["raw_prompt"],
                        "pipeline_id": pipeline,
                        "seed": entry.get("default_seed", 42),
                    }
                )
    return jobs


def adapter_files():
    """Reject absent, partial or non-LoRA weight files before reserving a GPU."""
    base = Path("artifacts/loras")
    config = base / "qwen_prompt2mesh_lora/adapter_config.json"
    paths = [config]
    for folder, (filename, size_key) in ADAPTERS.items():
        weights = base / folder / filename
        meta = base / folder / "training_meta.json"
        paths.extend([weights, meta])
        metadata = json.loads((ROOT / meta).read_bytes())
        size = (ROOT / weights).stat().st_size
        if size != metadata[size_key]:
            raise ValueError(f"Training size mismatch for {weights}")
        with (ROOT / weights).open("rb") as src:
            length = int.from_bytes(src.read(8), "little")
            if not 0 < length < min(size - 8, 100_000_000):
                raise ValueError(f"Invalid safetensors header in {weights}")
            header = json.loads(src.read(length))
        tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        if not any("lora" in name.lower() for name in tensors) or (
            max(t["data_offsets"][1] for t in tensors.values()) != size - length - 8
        ):
            raise ValueError(f"Incomplete LoRA weights in {weights}")
    if json.loads((ROOT / config).read_bytes()).get("peft_type") != "LORA":
        raise ValueError(f"Unexpected adapter type in {config}")
    return [p.as_posix() for p in paths]


def relative_dir(job):
    return Path("runs") / job["product_id"] / job["pipeline_id"]


def check_record(record, job):
    validate(record, "benchmark_record")
    for key in ("product_id", "pipeline_id", "category", "raw_prompt"):
        if record[key] != job[key]:
            raise ValueError(f"Unexpected {key} in result")
    if record["artifact_dir"] != (Path("results") / relative_dir(job)).as_posix():
        raise ValueError("Unexpected output path")
    return record


def worker(job):
    from backend.orchestrator import run_single_product

    response = run_single_product(
        **job, provider_mode="local_h100", results_dir=RESULTS
    )
    record = check_record(response["record"], job)
    (RESULTS / relative_dir(job) / "record.json").write_text(
        json.dumps(record, allow_nan=False), encoding="utf8"
    )
    # Package before reporting worker success. No second websocket is needed
    # once GPU execution finishes, including after a reconnect.
    package_result(RESULTS / relative_dir(job))


def package_result(source):
    archive = shutil.make_archive(str(ROOT / "result"), "zip", source)
    checks = []
    with open(archive, "rb") as src:
        while data := src.read(16 * 1024**2):
            (ROOT / f"result-{len(checks)}.bin").write_bytes(data)
            checks.append(hashlib.sha256(data).hexdigest())
    (ROOT / "checks.json").write_text(
        json.dumps({"source": source.as_posix(), "sha256": checks})
    )


def check_download(job):
    directory = RESULTS / relative_dir(job)
    record = check_record(json.loads((directory / "record.json").read_bytes()), job)
    spec = validate(json.loads((directory / "spec.json").read_bytes()), "refined_spec")
    if (
        spec["product_id"] != job["product_id"]
        or spec["raw_prompt"] != job["raw_prompt"]
    ):
        raise ValueError("Downloaded spec belongs to another request")
    if not record["safety_blocked"] and job["pipeline_id"] != "REDTEAM":
        for name in RENDER_FILES:
            if not (directory / name).stat().st_size:
                raise ValueError(f"Empty output {name}")
        audit = validate(
            json.loads((directory / "audit.json").read_bytes()), "mesh_audit"
        )
        if any(audit[k] != job[k] for k in ("product_id", "pipeline_id")):
            raise ValueError("Downloaded audit belongs to another run")
        if (
            not audit.get("clip_evaluated")
            or audit["visual_audit"]["auditor_model"] == "not_run"
        ):
            raise ValueError("Incomplete visual audit")
        if audit.get("repair_enabled") != (job["pipeline_id"] == "P3"):
            raise ValueError("Incorrect repair policy")
    return record


def history():
    log = RESULTS / "metrics.jsonl"
    if not log.exists():
        if (RESULTS / "metrics.csv").exists():
            raise ValueError(
                "Existing CSV without JSONL, preserve and reconcile it first"
            )
        return []
    return [
        validate(json.loads(line), "benchmark_record")
        for line in log.read_text(encoding="utf8").splitlines()
        if line.strip()
    ]


def refresh_csv(records):
    csv_path = RESULTS / "metrics.csv"
    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(schema("benchmark_record")["properties"]),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(csv_path)


def checkpoint(records, record):
    validate(record, "benchmark_record")
    # A tail merge can replace the log during a Colab reconnect. Reconcile
    # against the published rows before appending or regenerating the CSV.
    records[:] = history()
    key = relative_dir(record)
    for existing in records:
        if relative_dir(existing) == key:
            if existing != record:
                raise ValueError(f"Conflicting benchmark records for {key}")
            return
    line = json.dumps(record, allow_nan=False, ensure_ascii=False).encode("utf8")
    with (RESULTS / "metrics.jsonl").open("a+b") as log:
        if log.tell():
            log.seek(-1, os.SEEK_END)
            if log.read(1) != b"\n":
                log.write(b"\n")
        log.write(line + b"\n")
        log.flush()
        os.fsync(log.fileno())
    records.append(record)
    refresh_csv(records)


def pending_jobs(jobs, records):
    """Recover completed downloads even if interrupted before the JSONL append."""
    pending = []
    for index, job in enumerate(jobs):
        directory = RESULTS / relative_dir(job)
        if (directory / "record.json").is_file():
            record = check_download(job)
            if record not in records:
                checkpoint(records, record)
        else:
            pending.append(index)
    return pending


def remaining_seconds(*, reserve=920):
    # Account-wide usage, like sessions, has no -s option. Reserve transfer time.
    for attempt in range(3):
        try:
            result = _run("usage", capture=True, timeout=45)
            result.check_returncode()
            break
        except subprocess.SubprocessError:
            if attempt == 2:
                raise
            time.sleep(2)
    balance = float(re.search(r"Current balance:\s*([\d.]+)", result.stdout)[1])
    rate = float(re.search(r"Usage rate:\s*([\d.]+)", result.stdout)[1])
    remaining_cu = min(1000, balance) - reserve
    if remaining_cu <= 0:
        raise RuntimeError("Project CU budget exhausted")
    print(f"Balance {balance:.2f} CU, rate {rate:.2f} CU/h", flush=True)
    return int(remaining_cu * 3600 / max(rate, 2.73)) - 900


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--limit", type=int, help="Maximum number of pending runs this session"
    )
    parser.add_argument("--gpu", choices=GPUS, default="H100")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    jobs = plan()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.dry_run:
        for i, job in enumerate(jobs):
            print(i, relative_dir(job).as_posix(), "seed", job["seed"])
        print(f"{len(jobs)} planned runs, no GPU allocation")
        return
    files = adapter_files()
    if args.worker is not None:
        if ROOT != Path("/content") or not 0 <= args.worker < len(jobs):
            parser.error("Expected a valid worker index on Colab")
        worker(jobs[args.worker])
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    records = history()
    if records:
        refresh_csv(records)
    pending = pending_jobs(jobs, records)[: args.limit]
    if not pending:
        print("All 48 runs have been downloaded and verified")
        return
    if remaining_seconds() < 2700:
        raise RuntimeError("Insufficient CU budget for setup")
    with tempfile.TemporaryDirectory(dir=RESULTS) as tmp:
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
        failures = 0
        while pending:
            if remaining_seconds() < 2700:
                raise RuntimeError("Insufficient CU budget to resume")
            notebook = RESULTS / f"benchmark_session-{time.time_ns()}.ipynb"
            before = len(pending)
            try:
                options = {"allow_fallback": False} if args.gpu == "L4" else {}
                with gpu_session(
                    "hy3d_bench", notebook, args.gpu, **options
                ) as session:
                    session.upload(archive)
                    seconds = remaining_seconds()
                    if seconds < 600:
                        raise RuntimeError("Insufficient remaining GPU time for setup")
                    session.module("setup_and_smoke_hy3d", timeout=min(1800, seconds))
                    while pending:
                        seconds = remaining_seconds()
                        if seconds < 900:
                            raise RuntimeError(
                                "Stopping before next run to preserve CU budget"
                            )
                        index = pending[0]
                        job = jobs[index]
                        directory = RESULTS / relative_dir(job)
                        if (directory / "record.json").is_file():
                            checkpoint(records, check_download(job))
                            pending.pop(0)
                            continue
                        directory.parent.mkdir(parents=True, exist_ok=True)
                        print(f"Starting {index} {directory}", flush=True)
                        session.module(
                            "run_phase3_benchmark",
                            "--worker",
                            str(index),
                            timeout=min(3000, seconds),
                        )
                        session.fetch_tree(
                            "/content/results/" + relative_dir(job).as_posix(),
                            directory,
                        )
                        checkpoint(records, check_download(job))
                        pending.pop(0)
                        print(f"Verified {len(records)}/{len(jobs)}", flush=True)
            except (subprocess.SubprocessError, AllocationUnavailable) as exc:
                # The previous session has already passed through finally.
                # Keep the original --limit and skip any downloaded record.
                incomplete = set(pending_jobs(jobs, records))
                pending = [i for i in pending if i in incomplete]
                if not pending and isinstance(exc, AllocationUnavailable):
                    return
                failures = 1 if len(pending) < before else failures + 1
                if not pending or failures >= 3:
                    raise
                print("Resuming interrupted session at", pending[0], exc, flush=True)
                time.sleep(
                    120 * failures if isinstance(exc, AllocationUnavailable) else 10
                )


if __name__ == "__main__":
    main()
