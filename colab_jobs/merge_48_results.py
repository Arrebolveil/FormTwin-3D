"""Atomically merge L4 primary runs (0..35) + T4 High-RAM tail runs (36..39, 45..47)
+ local deterministic REDTEAM runs (40..44) into verified canonical 48/48 metrics."""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.orchestrator import run_single_product
from colab_jobs.run_phase3_benchmark import (
    RESULTS,
    check_download,
    check_record,
    plan,
    refresh_csv,
    relative_dir,
)

TAIL_RUNS = RESULTS / "parallel_tail"
PRIVATE_LOGS = ROOT / "tasks/private_logs/merge"


def backup_metrics():
    """Retain the first pre-merge snapshot only in the ignored private directory."""
    src = RESULTS / "metrics.jsonl"
    backup = PRIVATE_LOGS / "metrics_l4_36.jsonl.bak"
    if src.is_file() and not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, backup)


def main():
    jobs = plan()
    assert len(jobs) == 48, f"Expected 48 jobs, got {len(jobs)}"

    # 1. Backup existing L4 metrics.jsonl
    backup_metrics()

    # 2. Copy missing tail runs (p10_ergo_opener P0..P3 + ood01..03) from parallel_tail/
    copied = 0
    for idx in [36, 37, 38, 39, 45, 46, 47]:
        job = jobs[idx]
        rel = relative_dir(job)
        dest = RESULTS / rel
        src = TAIL_RUNS / rel
        if (dest / "record.json").is_file():
            print(f"[KEEP L4] {idx} {rel}")
            continue
        if not (src / "record.json").is_file():
            raise FileNotFoundError(f"Missing tail run: {src}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        copied += 1
        print(f"[MERGED T4] {idx} {rel}")

    # 3. Run the 5 deterministic local REDTEAM safety-guardrail jobs (indices 40..44)
    redteam_ran = 0
    for idx in range(40, 45):
        job = jobs[idx]
        rel = relative_dir(job)
        dest = RESULTS / rel
        if (dest / "record.json").is_file():
            print(f"[KEEP REDTEAM] {idx} {rel}")
            continue
        response = run_single_product(**job, provider_mode="local_h100", results_dir=RESULTS)
        rec = check_record(response["record"], job)
        (dest / "record.json").write_text(
            json.dumps(rec, allow_nan=False, indent=2), encoding="utf8"
        )
        redteam_ran += 1
        print(f"[RAN REDTEAM] {idx} {rel} -> safety_blocked={rec['safety_blocked']}")

    # 4. Strictly validate ALL 48 jobs and write canonical metrics.jsonl + metrics.csv
    records = []
    for idx, job in enumerate(jobs):
        rec = check_download(job)
        records.append(rec)

    assert len(records) == 48
    tmp_jsonl = RESULTS / "metrics.jsonl.tmp"
    with tmp_jsonl.open("w", encoding="utf8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, allow_nan=False, ensure_ascii=False) + "\n")
    tmp_jsonl.replace(RESULTS / "metrics.jsonl")
    refresh_csv(records)

    # 5. Print concise statistical summary
    print(f"\n=== 48/48 VERIFIED MERGE COMPLETE (copied_t4={copied}, ran_redteam={redteam_ran}) ===")
    for pid in ("P0", "P1", "P2", "P3", "OOD", "REDTEAM"):
        sub = [r for r in records if r["pipeline_id"] == pid]
        n = len(sub)
        if pid == "REDTEAM":
            blk = sum(1 for r in sub if r["safety_blocked"])
            print(f"  {pid:8s} (n={n:2d}): safety_blocked={blk}/{n} ({100*blk/n:.1f}%)")
        else:
            wt_raw = sum(1 for r in sub if r["is_watertight_raw"])
            wt_fin = sum(1 for r in sub if r["is_watertight_final"])
            stab = sum(1 for r in sub if r["base_stability_ok"])
            vlm = sum(r["vlm_overall_score"] for r in sub) / n
            back = sum(r["vlm_back_consistency"] for r in sub) / n
            clip_mv = sum(r["clip_multiview_mean"] for r in sub) / n
            clip_fb = sum(r["clip_front_back"] for r in sub) / n
            nm = sum(r["non_manifold_edges"] for r in sub) / n
            lat = sum(r["latency_total_sec"] for r in sub) / n
            it2 = sum(1 for r in sub if r["iterations_used"] >= 2)
            print(
                f"  {pid:8s} (n={n:2d}): wt_raw={wt_raw}/{n} wt_fin={wt_fin}/{n} stab={stab}/{n} "
                f"vlm={vlm:.2f} back={back:.2f} clip_mv={clip_mv:.3f} clip_fb={clip_fb:.3f} "
                f"mean_nm={nm:.1f} it2={it2}/{n} lat={lat:.0f}s"
            )


if __name__ == "__main__":
    main()
