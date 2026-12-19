import subprocess
import sys

import pytest

from colab_jobs import session


def test_tail_stop_retries_failed_exit_and_surfaces_failure(tmp_path, monkeypatch):
    from colab_jobs.run_parallel_tail import IsolatedColabSession

    tail = IsolatedColabSession("tail", tmp_path / "isolated.json")
    actions = []

    def fail(action, **kwargs):
        actions.append(action)
        return subprocess.CompletedProcess([action], 1, "failed")

    monkeypatch.setattr(tail, "call", fail)
    monkeypatch.setattr(session.time, "sleep", lambda _: None)
    with pytest.raises(subprocess.CalledProcessError):
        tail.stop()
    assert actions == ["stop"] * 3


def test_tail_stops_after_partial_allocation(tmp_path, monkeypatch):
    from pathlib import Path

    from colab_jobs import run_parallel_tail as tail

    actions = []

    def interrupt(self, action, *args, **kwargs):
        actions.append(action)
        if action == "new":
            Path(self.config_path).touch()
            raise subprocess.TimeoutExpired("new", 300)
        return subprocess.CompletedProcess([action], 0, "stopped")

    monkeypatch.setattr(tail, "ROOT", tmp_path)
    monkeypatch.setattr(tail, "TAIL_ROOT", tmp_path / "parallel_tail")
    monkeypatch.setattr(tail.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(tail, "adapter_files", list)
    monkeypatch.setattr(tail, "bundle", lambda *args: None)
    monkeypatch.setattr(tail.IsolatedColabSession, "call", interrupt)
    monkeypatch.setattr(tail.time, "sleep", lambda _: None)
    monkeypatch.setattr(sys, "argv", ["tail", "--indices", "36", "--high-mem"])
    with pytest.raises(subprocess.TimeoutExpired):
        tail.main()
    assert actions == ["new", "stop"] * 5


@pytest.mark.parametrize("status", [0, 1, -9])
def test_training_worker_runs_once_and_reports_exit(monkeypatch, status):
    gpu = session.Session("test")
    launches = []
    polls = []

    def launch(code, timeout):
        compile(code, "remote", "exec")
        if "worker.wait(timeout=" in code:
            return
        assert "start_new_session=True" in code
        launches.append(code)

    def download(action, source, target):
        assert action == "download"
        polls.append(source)
        target.write_bytes(
            b"progress\n"
            if len(polls) == 1
            else f"progress\n\nFORMTWIN_EXIT {status}\n".encode()
        )

    monkeypatch.setattr(gpu, "execute", launch)
    monkeypatch.setattr(gpu, "transfer", download)
    monkeypatch.setattr(session.time, "sleep", lambda _: None)
    if status:
        with pytest.raises(subprocess.CalledProcessError) as exc:
            gpu.module("train_sdxl_lora")
        assert exc.value.returncode == status
    else:
        gpu.module("train_sdxl_lora")
    assert len(launches) == 1
    assert len(polls) == 2 and polls[0] == polls[1]


def test_transfer_errors_redact_proxy_credentials(monkeypatch, capsys):
    def fail(args, **kwargs):
        assert kwargs["stdout"] == subprocess.PIPE
        return subprocess.CompletedProcess(
            args, 1, "ProxyError /api?colab-runtime-proxy-token=secret.value&rest=ok"
        )

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError) as exc:
        session._run("download", "remote", "local")
    output = capsys.readouterr().out
    assert "ProxyError" in output and "secret.value" not in output
    assert "[redacted]&rest=ok" in exc.value.stdout


def test_training_checkpoint_survives_disconnected_notebook(monkeypatch):
    gpu = session.Session("test")
    events = []
    logs = iter(
        [
            b"FORMTWIN_CHECKPOINT 1\n",
            b"FORMTWIN_CHECKPOINT 1\nstep 60\n",
            b"FORMTWIN_CHECKPOINT 1\nstep 60\nFORMTWIN_CHECKPOINT 2\n\nFORMTWIN_EXIT 0\n",
        ]
    )

    def execute(code, timeout):
        compile(code, "training", "exec")
        if "start_new_session" in code:
            events.append("launch")
        elif events == ["launch"]:
            events.append("disconnect")
            raise subprocess.TimeoutExpired("exec", timeout)

    def download(action, source, target):
        target.write_bytes(next(logs))

    monkeypatch.setattr(gpu, "execute", execute)
    monkeypatch.setattr(gpu, "transfer", download)
    monkeypatch.setattr(session.time, "sleep", lambda _: None)
    gpu.module("train_qwen_lora", on_checkpoint=events.append)
    assert events == ["launch", "disconnect", 1, 2]


@pytest.fixture
def cli(monkeypatch):
    history = []

    def run(*args, **kwargs):
        history.append(args)
        return subprocess.CompletedProcess(
            args, 0, "No active sessions found on server."
        )

    monkeypatch.setattr(session, "_run", run)
    return history


@pytest.mark.parametrize("reason", ["HTTP 503", "quota exceeded", "RESOURCE_EXHAUSTED"])
def test_fallback_and_cleanup(cli, monkeypatch, reason):
    original = session._run

    def run(*args, **kw):
        result = original(*args, **kw)
        if args[-1] == "H100":
            return subprocess.CompletedProcess(args, 1, reason)
        return result

    monkeypatch.setattr(session, "_run", run)
    with pytest.raises(ValueError), session.gpu_session("test", "test.ipynb") as gpu:
        gpu.module("test")
        raise ValueError("training failed")
    assert [a[-1] for a in cli if a[0] == "new"] == ["H100", "A100"]
    assert [a[0] for a in cli if a[0] != "sessions"] == [
        "new",
        "stop",
        "new",
        "exec",
        "log",
        "stop",
    ]
    assert all(a[1:3] == ("-s", "test") for a in cli if a[0] != "sessions")


def test_busy(monkeypatch):
    def run(*args, **kw):
        assert args == ("sessions",)
        return subprocess.CompletedProcess(args, 0, "probe_gpu")

    monkeypatch.setattr(session, "_run", run)
    with (
        pytest.raises(RuntimeError, match="busy"),
        session.gpu_session("test", "test.ipynb"),
    ):
        pytest.fail()


def test_benchmark_resume_leaves_unrelated_browser_t4_untouched(monkeypatch):
    status = "[?] gpu-t4-hm-region-abc | Hardware: T4 | Shape: High-RAM | Variant: GPU"
    calls = []

    def run(*args, **kw):
        calls.append(args)
        return subprocess.CompletedProcess(
            args, 0, status if args[0] == "sessions" else "ok"
        )

    monkeypatch.setattr(session, "_run", run)
    assert not session.idle()
    with session.gpu_session("hy3d_bench", "bench.ipynb", "L4", allow_fallback=False):
        pass
    assert [entry for entry in calls if entry[0] == "stop"] == [
        ("stop", "-s", "hy3d_bench")
    ]
    status += "\n[probe_gpu] gpu-l4-region-abc | Hardware: L4 | Shape: Standard | Variant: GPU"
    assert not session.idle(allow_unrelated_t4=True)


def test_stop_even_on_log_error(cli, monkeypatch):
    original = session._run

    def run(*args, **kw):
        if args[0] == "log":
            raise subprocess.TimeoutExpired("log", 90)
        return original(*args, **kw)

    monkeypatch.setattr(session, "_run", run)
    with (
        pytest.raises(subprocess.TimeoutExpired),
        session.gpu_session("test", "test.ipynb", "A100"),
    ):
        pass
    assert ("stop", "-s", "test") in cli


def test_roundtrip_and_backup(tmp_path, monkeypatch):
    import zipfile
    from pathlib import Path

    remote = tmp_path / "vm"
    remote.mkdir()
    monkeypatch.chdir(remote)
    gpu = session.Session("test")

    def copy(action, first, second, **kwargs):
        if action == "upload":
            (remote / Path(second).name).write_bytes(first.read_bytes())
        else:
            assert action == "download"
            second.write_bytes((remote / Path(first).name).read_bytes())

    def execute(code, timeout):
        subprocess.run(
            [sys.executable, "-c", code.replace("/content", remote.as_posix())],
            timeout=timeout,
            check=True,
        )

    monkeypatch.setattr(gpu, "call", copy)
    monkeypatch.setattr(gpu, "execute", execute)
    source = tmp_path / "upload.zip"
    with zipfile.ZipFile(source, "w") as z:
        z.writestr("folder/adapter", b"model")
    gpu.upload(source)
    destination = tmp_path / "results"
    destination.mkdir()
    (destination / "old").write_text("previous")
    gpu.fetch_tree("/content/folder", destination)
    assert (destination / "adapter").read_bytes() == b"model"
    assert next(tmp_path.glob("results.backup-*/old")).read_text() == "previous"


def test_retry_bad_chunk(tmp_path, monkeypatch):
    import hashlib

    data = iter([b"partial", b"complete"])
    gpu = session.Session("test")
    monkeypatch.setattr(session.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        gpu, "call", lambda *args, **kw: args[2].write_bytes(next(data))
    )
    dest = tmp_path / "chunk.bin"
    gpu.transfer(
        "download", "/content/chunk.bin", dest, hashlib.sha256(b"complete").hexdigest()
    )
    assert dest.read_bytes() == b"complete"


@pytest.mark.parametrize("start", ["H100", "L4", "T4"])
def test_t4_or_fallback(cli, monkeypatch, start):
    original = session._run

    def run(*args, **kwargs):
        outcome = original(*args, **kwargs)
        if args[0] == "new" and args[-1] != "T4":
            return subprocess.CompletedProcess(args, 1, "HTTP 503")
        if args[0] == "exec":
            compile(kwargs["code"], "<colab>", "exec")
            assert "7.5;8.0;8.9;9.0" in kwargs["code"]
        return outcome

    monkeypatch.setattr(session, "_run", run)
    with session.gpu_session("test", "test.ipynb", start) as gpu:
        gpu.module("hy3d_worker")
    expected = session.GPUS[session.GPUS.index(start) :]
    assert tuple(a[-1] for a in cli if a[0] == "new") == expected
    assert sum(a[0] == "stop" for a in cli) == len(expected)


def test_qwen_t4_quantization():
    from types import SimpleNamespace

    from backend.llm_providers import qwen_options

    cuda = SimpleNamespace(
        get_device_properties=lambda _: SimpleNamespace(total_memory=15 * 2**30),
        get_device_capability=lambda _: (7, 5),
        is_bf16_supported=lambda: True,
    )
    torch = SimpleNamespace(cuda=cuda, float16="fp16", bfloat16="bf16")
    options = qwen_options(torch, dict)
    assert options["torch_dtype"] == "fp16"
    assert options["quantization_config"]["bnb_4bit_quant_type"] == "nf4"
    assert options["quantization_config"]["load_in_4bit"]
    cuda.get_device_properties = lambda _: SimpleNamespace(total_memory=80 * 2**30)
    cuda.get_device_capability = lambda _: (9, 0)
    assert qwen_options(torch, dict)["torch_dtype"] == "bf16"
    assert "quantization_config" not in qwen_options(torch, dict)


def test_t4_high_ram(cli):
    with session.gpu_session("test", "test.ipynb", "T4", high_mem=True):
        pass
    assert ("new", "-s", "test", "--gpu", "T4", "--high-mem") in cli
    assert ("stop", "-s", "test") in cli
