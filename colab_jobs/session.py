"""Shared local CLI transport. Allocate only after local preparation is complete."""

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPUS = ("H100", "A100", "L4", "T4")


class AllocationUnavailable(RuntimeError):
    """The service could not assign the requested hardware."""


def _run(*args, timeout=240, code=None, capture=False, config=None):
    transfer = args[0] in ("upload", "download")
    options = ["--config", str(config)] if config else []
    result = subprocess.run(
        ["colab", *options, *args],
        cwd=ROOT,
        timeout=timeout,
        input=code,
        encoding="utf8",
        errors="replace",
        env={**os.environ, "PYTHONUTF8": "1", "COLAB_CLI_ASSIGN_RETRIES": "0"},
        stdout=subprocess.PIPE if capture or transfer else None,
        stderr=subprocess.STDOUT,
        check=not (capture or transfer),
    )
    if result.stdout:
        # Colab can include its signed runtime URL in proxy errors.
        result.stdout = re.sub(
            r"(?i)(colab-runtime-proxy-token=)[^\s&'\"<>]+",
            r"\1[redacted]",
            result.stdout,
        )
    if transfer and not capture:
        if result.stdout and (
            result.returncode or not str(args[-1]).endswith("train.log")
        ):
            print(result.stdout.rstrip(), flush=True)
        result.check_returncode()
    return result


def idle(*, allow_unrelated_t4=False):
    for attempt in range(3):
        try:
            result = _run("sessions", capture=True, timeout=45)
            result.check_returncode()
            print(result.stdout, flush=True)
            if "No active sessions" in result.stdout:
                return True
            # The browser may have an independent T4. A benchmark L4 can
            # resume alongside it, but must never terminate that assignment.
            lines = [
                line.strip() for line in result.stdout.splitlines() if line.strip()
            ]
            return bool(
                allow_unrelated_t4
                and lines
                and all(
                    re.match(r"^\[\?\] gpu-t4-\S+ \| Hardware: T4 \|", line)
                    for line in lines
                )
            )
        except subprocess.SubprocessError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


class Session:
    def __init__(self, name):
        self.name = name

    def call(self, action, *args, **kwargs):
        return _run(action, "-s", self.name, *map(str, args), **kwargs)

    @property
    def is_benchmark(self):
        return self.name == "hy3d_bench" or self.name.startswith("hy3d_p3plus_")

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

    def upload(self, archive):
        # The CLI serializes entire files as base64. Avoid large proxy requests.
        with (
            tempfile.TemporaryDirectory(dir=archive.parent) as tmp,
            archive.open("rb") as src,
        ):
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
            120,
        )

    def fetch_tree(self, remote, destination):
        """Transfer one completed result tree with integrity checks."""
        if not self.is_benchmark:
            self.execute(
                f"""
import hashlib, json, shutil
from pathlib import Path
source = Path({str(remote)!r})
assert source.is_dir()
archive = shutil.make_archive('/content/result', 'zip', source)
checks = []
with open(archive, 'rb') as src:
    while data := src.read(16 * 1024**2):
        Path(f'/content/result-{{len(checks)}}.bin').write_bytes(data)
        checks.append(hashlib.sha256(data).hexdigest())
Path('/content/checks.json').write_text(json.dumps(checks))
""",
                300,
            )
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            part = Path(tmp) / "part.bin"
            self.transfer("download", "/content/checks.json", part)
            checks = json.loads(part.read_bytes())
            if self.is_benchmark:
                if checks["source"] != remote:
                    raise ValueError("Stale benchmark result archive")
                checks = checks["sha256"]
            archive = Path(tmp) / "result.zip"
            with archive.open("wb") as dst:
                for i, digest in enumerate(checks):
                    self.transfer("download", f"/content/result-{i}.bin", part, digest)
                    dst.write(part.read_bytes())
            staged = Path(tmp) / "staged"
            with zipfile.ZipFile(archive) as z:
                z.extractall(staged)
            if destination.exists():
                backup = destination.with_name(
                    destination.name + f".backup-{time.time_ns()}"
                )
                destination.rename(backup)
            staged.rename(destination)

    def module(self, name, *args, timeout=1800, on_checkpoint=None):
        cmd = ["-u", "-m", "colab_jobs." + name, *args]
        setup = (
            "import os, sys, subprocess\n"
            "env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_XET='1', "
            "TORCH_CUDA_ARCH_LIST='7.5;8.0;8.9;9.0', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')\n"
            "env.pop('HF_TOKEN', None)\n"
            f"cmd = [sys.executable, *{cmd!r}]\n"
        )
        if name in ("train_sdxl_lora", "train_qwen_lora") or self.is_benchmark:
            return self._monitored(setup, name, timeout, on_checkpoint)
        self.execute(
            setup
            + "with subprocess.Popen(cmd, cwd='/content', env=env, stdout=subprocess.PIPE, "
            "stderr=subprocess.STDOUT, text=True, errors='replace') as proc:\n"
            "    for line in proc.stdout: print(line.rstrip(), flush=True)\n"
            "    if proc.wait(): raise subprocess.CalledProcessError(proc.returncode, cmd)\n",
            timeout,
        )

    def _monitored(self, setup, name, timeout, on_checkpoint):
        # A dropped CLI websocket must not interrupt GPU work. Launch
        # once, then use independent file requests to observe the same worker.
        log = f"/content/{name}-{time.time_ns()}.log"
        wrapper = (
            "import subprocess, sys\n"
            "status = subprocess.call(sys.argv[1:])\n"
            "print('\\nFORMTWIN_EXIT', status, flush=True)\n"
        )
        launch = (
            setup
            + f"if not os.path.isfile({log!r}):\n"
            + f"    with open({log!r}, 'xb') as stream:\n"
            + f"        worker = subprocess.Popen([sys.executable, '-u', '-c', {wrapper!r}, *cmd], "
            "cwd='/content', env=env, stdin=subprocess.DEVNULL, stdout=stream, "
            "stderr=subprocess.STDOUT, start_new_session=True)\n"
            "print('Worker PID', worker.pid, flush=True)\n"
        )
        for attempt in range(3):
            try:
                self.execute(launch, timeout=45)
                break
            except subprocess.SubprocessError:
                if attempt == 2:
                    raise
                time.sleep(2)
        deadline = time.monotonic() + timeout
        offset = 0
        saved = set()
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "train.log"
            while time.monotonic() < deadline:
                # Keep the notebook attached to actual work. A file-only
                # poll can leave a busy worker on a runtime reported as idle.
                try:
                    self.execute(
                        "import subprocess\n"
                        f"with open({log!r}, 'rb') as log_file:\n"
                        f"    log_file.seek({offset})\n"
                        "    for _ in range(5):\n"
                        "        try:\n"
                        "            worker.wait(timeout=15)\n"
                        "        except subprocess.TimeoutExpired:\n"
                        "            pass\n"
                        "        progress = log_file.read().decode('utf8', 'replace')[-2000:]\n"
                        "        print(progress or f'Worker {worker.pid}, log bytes {log_file.tell()}', flush=True)\n"
                        "        if worker.poll() is not None or 'FORMTWIN_CHECKPOINT' in progress:\n"
                        "            break\n",
                        timeout=120,
                    )
                except subprocess.SubprocessError:
                    print(
                        "Notebook connection interrupted, checking worker log",
                        flush=True,
                    )
                    time.sleep(5)
                self.transfer("download", log, local)
                raw = local.read_bytes()
                print(raw[offset:].decode("utf8", "replace"), end="", flush=True)
                offset = len(raw)
                if on_checkpoint:
                    epochs = re.findall(
                        rb"^FORMTWIN_CHECKPOINT (\d+)$", raw, re.MULTILINE
                    )
                    if epochs and epochs[-1] not in saved:
                        try:
                            on_checkpoint(int(epochs[-1]))
                            saved.add(epochs[-1])
                        except (subprocess.SubprocessError, OSError, ValueError) as exc:
                            print("Checkpoint transfer will retry", exc, flush=True)
                done = re.search(rb"\nFORMTWIN_EXIT (-?\d+)\n\Z", raw)
                if done:
                    status = int(done[1])
                    if status:
                        raise subprocess.CalledProcessError(status, name)
                    return
        raise subprocess.TimeoutExpired(name, timeout)

    def stop(self):
        for attempt in range(3):
            try:
                result = self.call("stop", timeout=90, capture=True)
                print(result.stdout, flush=True)
                if idle(allow_unrelated_t4=self.name == "hy3d_bench"):
                    return
            except subprocess.SubprocessError:
                if attempt == 2:
                    raise
            time.sleep(2)
        raise RuntimeError(
            f"Could not verify teardown of {self.name}, check colab sessions"
        )


@contextmanager
def gpu_session(name, notebook, gpu="H100", *, high_mem=False, allow_fallback=True):
    if gpu not in GPUS:
        raise ValueError(gpu)
    session = Session(name)
    for index in range(GPUS.index(gpu), len(GPUS)):
        device = GPUS[index]
        if not idle(allow_unrelated_t4=name == "hy3d_bench" and device == "L4"):
            raise RuntimeError("Colab busy, refusing concurrent allocation")
        allocated = False
        try:
            print(f"Requesting {device} for {name}", flush=True)
            ram = ["--high-mem"] if high_mem and device == "T4" else []
            result = session.call(
                "new", "--gpu", device, *ram, timeout=600, capture=True
            )
            if result.returncode:
                reason = re.search(
                    r"503|429|quota|resource.exhausted|capacity|unavailable|usage limit|"
                    r"insufficient compute units|no .*available",
                    result.stdout,
                    re.IGNORECASE,
                )
                if allow_fallback and index + 1 < len(GPUS) and reason:
                    print(
                        f"{device} allocation failed ({reason[0]}), trying {GPUS[index + 1]}",
                        flush=True,
                    )
                    continue
                if reason and reason[0] == "503":
                    raise AllocationUnavailable(f"{device} allocation failed: 503")
                raise RuntimeError(
                    f"{device} allocation failed: "
                    + (reason[0] if reason else result.stdout[-300:])
                )
            allocated = True
            yield session
            return
        finally:
            try:
                if allocated:
                    session.call("log", "-o", notebook, timeout=90)
            finally:
                session.stop()


def bundle(path, patterns):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for pattern in patterns:
            matches = sorted(ROOT.glob(pattern))
            if not matches:
                raise FileNotFoundError(pattern)
            for item in matches:
                z.write(item, item.relative_to(ROOT))
