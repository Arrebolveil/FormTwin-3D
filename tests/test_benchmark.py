import csv
import json
import subprocess
import sys
from contextlib import contextmanager

import pytest
from jsonschema import ValidationError

from colab_jobs import run_phase3_benchmark as bench


def row(job):
    defaults = {"string": "", "number": 0.0, "integer": 0, "boolean": False}
    record = {
        k: defaults[v["type"]]
        for k, v in bench.schema("benchmark_record")["properties"].items()
    }
    for key in ("product_id", "pipeline_id", "category", "raw_prompt"):
        record[key] = job[key]
    record["artifact_dir"] = "results/" + bench.relative_dir(job).as_posix()
    record["safety_blocked"] = job["pipeline_id"] == "REDTEAM"
    return record


def test_plan_offline(monkeypatch, capsys):
    jobs = bench.plan()
    assert len(set(map(bench.relative_dir, jobs))) == len(jobs) == 48
    assert [job["pipeline_id"] for job in jobs] == ["P0", "P1", "P2", "P3"] * 10 + [
        "REDTEAM"
    ] * 5 + ["OOD"] * 3
    for i in range(0, 40, 4):
        assert len({job["seed"] for job in jobs[i : i + 4]}) == 1
    monkeypatch.setattr(sys, "argv", ["runner", "--dry-run"])
    monkeypatch.setattr(bench, "gpu_session", lambda *a: pytest.fail("allocated"))
    monkeypatch.setattr(bench, "_run", lambda *a, **kw: pytest.fail("CLI used"))
    bench.main()
    assert "48 planned" in capsys.readouterr().out


def test_adapters_before_colab(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "plan", list)
    monkeypatch.setattr(sys, "argv", ["runner"])
    monkeypatch.setattr(bench, "_run", lambda *a, **kw: pytest.fail("CLI used"))
    monkeypatch.setattr(bench, "gpu_session", lambda *a: pytest.fail("allocated"))
    with pytest.raises(FileNotFoundError):
        bench.main()
    for name, (filename, size_key) in bench.ADAPTERS.items():
        directory = tmp_path / "artifacts/loras" / name
        directory.mkdir(parents=True)
        (directory / filename).write_bytes(b"invalid")
        (directory / "training_meta.json").write_text(json.dumps({size_key: 7}))
    with pytest.raises(ValueError, match="safetensors"):
        bench.main()


def test_recover_download(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "RESULTS", tmp_path)
    job = bench.plan()[40]
    record = row(job)
    directory = tmp_path / bench.relative_dir(job)
    directory.mkdir(parents=True)
    (directory / "record.json").write_text(json.dumps(record))
    specs = json.loads(
        (bench.ROOT / "datasets/refined_specs_precomputed.json").read_bytes()
    )
    (directory / "spec.json").write_text(json.dumps(specs[job["product_id"]]))
    assert bench.pending_jobs([job], []) == []
    assert bench.history() == [record]
    assert bench.pending_jobs([job], bench.history()) == []
    assert bench.history() == [record]
    with (tmp_path / "metrics.csv").open(encoding="utf8", newline="") as src:
        assert [r["product_id"] for r in csv.DictReader(src)] == [job["product_id"]]
    with pytest.raises(ValidationError):
        bench.checkpoint([record], {"product_id": "incomplete"})
    assert bench.history() == [record]
    with pytest.raises(ValueError, match="output path"):
        bench.check_record(dict(record, artifact_dir="other"), job)


def test_recovery_after_external_merge_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "RESULTS", tmp_path)
    jobs = bench.plan()[36:38]
    merged = [row(job) for job in jobs]
    stale = merged[:1]
    log = tmp_path / "metrics.jsonl"
    log.write_text("".join(json.dumps(item) + "\n" for item in merged))
    bench.refresh_csv(merged)
    csv_file = tmp_path / "metrics.csv"
    before = log.read_bytes(), csv_file.read_bytes()

    bench.checkpoint(stale, merged[1])
    assert stale == merged
    assert (log.read_bytes(), csv_file.read_bytes()) == before
    with pytest.raises(ValueError, match="Conflicting"):
        bench.checkpoint(stale, dict(merged[1], latency_total_sec=3.5))
    assert (log.read_bytes(), csv_file.read_bytes()) == before


def test_session_interruption_preserves_first_result(tmp_path, monkeypatch):
    jobs = bench.plan()[:2]
    events = []

    class FakeSession:
        def upload(self, path):
            events.append("upload")

        def module(self, name, *args, timeout):
            events.append(name)

        def fetch_tree(self, remote, directory):
            events.append(remote)
            if directory.name == "P1":
                raise TimeoutError("transfer interrupted")

    @contextmanager
    def allocate(name, notebook, gpu):
        assert (name, gpu) == ("hy3d_bench", "A100")
        try:
            yield FakeSession()
        finally:
            events.append("stop")

    monkeypatch.setattr(bench, "RESULTS", tmp_path)
    monkeypatch.setattr(bench, "plan", lambda: jobs)
    monkeypatch.setattr(bench, "gpu_session", allocate)
    monkeypatch.setattr(bench, "bundle", lambda *a: None)
    monkeypatch.setattr(bench, "adapter_files", list)
    monkeypatch.setattr(bench, "remaining_seconds", lambda: 3600)
    monkeypatch.setattr(bench, "check_download", row)
    monkeypatch.setattr(sys, "argv", ["runner", "--gpu", "A100"])
    with pytest.raises(TimeoutError):
        bench.main()
    assert events[:2] == ["upload", "setup_and_smoke_hy3d"]
    assert events[-1] == "stop"
    assert bench.history() == [row(jobs[0])]


def test_budget_exhaustion(monkeypatch):
    usage = subprocess.CompletedProcess(
        [], 0, "Current balance: 920.00 compute units\nUsage rate: 0.00/hr"
    )
    monkeypatch.setattr(bench, "_run", lambda *a, **kwargs: usage)
    with pytest.raises(RuntimeError, match="budget"):
        bench.remaining_seconds()


def test_l4_reconnect_after_pruning_and_temporary_503(tmp_path, monkeypatch):
    jobs = bench.plan()[40:43]
    runs, stops, sleeps = [], [], []
    specs = json.loads(
        (bench.ROOT / "datasets/refined_specs_precomputed.json").read_bytes()
    )

    class VM:
        def upload(self, archive):
            pass

        def module(self, name, *args, timeout):
            if name == "run_phase3_benchmark":
                runs.append(int(args[-1]))
                if runs == [0, 1]:
                    raise subprocess.CalledProcessError(1, "pruned")

        def fetch_tree(self, remote, directory):
            job = jobs[runs[-1]]
            directory.mkdir()
            (directory / "record.json").write_text(json.dumps(row(job)))
            (directory / "spec.json").write_text(json.dumps(specs[job["product_id"]]))

    @contextmanager
    def allocate(name, notebook, gpu, allow_fallback):
        assert gpu == "L4" and not allow_fallback
        try:
            if len(stops) == 1:
                raise bench.AllocationUnavailable("L4 allocation failed: 503")
            yield VM()
        finally:
            stops.append(name)

    monkeypatch.setattr(bench, "RESULTS", tmp_path)
    monkeypatch.setattr(bench, "plan", lambda: jobs)
    monkeypatch.setattr(bench, "gpu_session", allocate)
    monkeypatch.setattr(bench, "bundle", lambda *a: None)
    monkeypatch.setattr(bench, "adapter_files", list)
    monkeypatch.setattr(bench, "remaining_seconds", lambda: 3600)
    monkeypatch.setattr(bench.time, "sleep", sleeps.append)
    monkeypatch.setattr(sys, "argv", ["runner", "--gpu", "L4", "--limit", "2"])
    bench.main()
    assert runs == [0, 1, 1]
    assert stops == ["hy3d_bench"] * 3
    assert sleeps == [10, 240]
    assert bench.history() == [row(job) for job in jobs[:2]]


def test_download_prepacked_worker_archive(monkeypatch, tmp_path):
    from backend import orchestrator
    from colab_jobs.session import Session

    job = bench.plan()[40]
    directory = tmp_path / "vm/results" / bench.relative_dir(job)
    directory.mkdir(parents=True)
    monkeypatch.setattr(bench, "ROOT", tmp_path / "vm")
    monkeypatch.setattr(bench, "RESULTS", tmp_path / "vm/results")
    monkeypatch.setattr(
        orchestrator, "run_single_product", lambda **kw: {"record": row(job)}
    )
    bench.worker(job)
    session = Session("hy3d_bench")

    def copy(action, src, dst, **kw):
        dst.write_bytes((bench.ROOT / src.split("/")[-1]).read_bytes())

    monkeypatch.setattr(session, "call", copy)
    output = tmp_path / "download"
    session.fetch_tree(directory.as_posix(), output)
    assert json.loads((output / "record.json").read_bytes()) == row(job)
    with pytest.raises(ValueError, match="Stale"):
        session.fetch_tree("another/job", output)
