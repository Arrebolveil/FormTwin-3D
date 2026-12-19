import json
import sys
import zipfile
from contextlib import contextmanager

import pytest

from colab_jobs import run_phase2_on_colab as runner


def test_training_schedule(monkeypatch, tmp_path):
    events = []

    class FakeSession:
        def upload(self, src):
            with zipfile.ZipFile(src) as z:
                names = z.namelist()
                assert sum(n.endswith(".png") for n in names) == 24
                assert sum(n.endswith(".txt") for n in names) == 24
                assert "datasets/qwen_lora_val.jsonl" in names
                assert "datasets/qwen_lora_train.jsonl" in names
                assert "schemas/refined_spec.schema.json" in names

        def execute(self, code, timeout):
            compile(code, "setup", "exec")

        def module(self, name, timeout, on_checkpoint):
            events.append(name)

        def fetch_tree(self, remote, path):
            assert remote.endswith(path.name)
            events.append(path.name)
            path.mkdir()
            files = next(v[1:] for v in runner.JOBS.values() if v[0] == path.name)
            for name in (*files, "train_loss.json", "training_meta.json"):
                (path / name).write_bytes(b"[1]")

    @contextmanager
    def allocate(name, notebook, gpu):
        assert name == "formtwin_lora"
        assert gpu == "H100"
        assert notebook == tmp_path / "lora_training_session.ipynb"
        events.append("allocate")
        yield FakeSession()
        events.append("stop")

    monkeypatch.setattr(runner, "LORAS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["phase2"])
    monkeypatch.setattr(runner, "gpu_session", allocate)
    monkeypatch.setattr(
        runner.subprocess, "run", lambda args, **kw: events.append(args[-1])
    )
    runner.main()
    assert events == [
        "--dry-run",
        "--dry-run",
        "allocate",
        "train_sdxl_lora",
        "sdxl_3dready_lora",
        "train_qwen_lora",
        "qwen_prompt2mesh_lora",
        "stop",
    ]


def test_incomplete_download_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        runner.verify(tmp_path, ["adapter_model.safetensors"])


@pytest.mark.parametrize("complete", [False, True])
def test_publish_qwen_from_checkpoint_and_paired_results(
    monkeypatch, tmp_path, complete
):
    monkeypatch.setattr(runner, "LORAS", tmp_path)
    destination = tmp_path / "qwen_prompt2mesh_lora"
    destination.mkdir()
    (destination / "previous").write_bytes(b"prior")
    rows = [{"product_id": "held-out"}]

    class CheckpointSession:
        def module(self, name, timeout, on_checkpoint):
            on_checkpoint(2)

        def fetch_tree(self, remote, folder):
            assert folder.name.endswith(".epoch-2")
            folder.mkdir()
            (folder / "adapter_model.safetensors").write_bytes(b"data")
            (folder / "adapter_config.json").write_text('{"r":16}')
            (folder / "train_loss.json").write_text('[{"epoch":2}]')
            (folder / "training_meta.json").write_text(
                json.dumps(
                    {
                        "adapter_size_bytes": 4,
                        "train_steps": 1,
                        "epochs": 2,
                        "val_rows": 1,
                        "quantization": "nf4_double",
                    }
                )
            )

        def transfer(self, action, source, target):
            assert action == "download" and source.endswith("/val_comparison.json")
            target.write_text(
                json.dumps(
                    {
                        "base": {"per_row": rows},
                        "lora": {"per_row": rows if complete else []},
                        "quantization": "nf4_double",
                    }
                )
            )

    if not complete:
        with pytest.raises(ValueError, match="Incomplete Qwen"):
            runner.train_and_download(CheckpointSession(), "train_qwen_lora")
        assert (destination / "previous").read_bytes() == b"prior"
        return
    runner.train_and_download(CheckpointSession(), "train_qwen_lora")
    assert (destination / "adapter_model.safetensors").read_bytes() == b"data"
    assert (destination / "val_comparison.json").is_file()
    assert next(tmp_path.glob("*.backup-*/previous")).read_bytes() == b"prior"


def test_qwen_only_reuses_verified_sdxl_and_excludes_images(monkeypatch, tmp_path):
    folder, *files = runner.JOBS["train_sdxl_lora"]
    monkeypatch.setattr(runner, "LORAS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["phase2", "--gpu", "L4", "--qwen-only"])
    with pytest.raises(FileNotFoundError):
        runner.main()
    sdxl = tmp_path / folder
    sdxl.mkdir()
    for name in (*files, "training_meta.json", "train_loss.json"):
        (sdxl / name).write_bytes(b"[1]")
    jobs = []

    class Session:
        def upload(self, archive):
            with zipfile.ZipFile(archive) as z:
                assert "datasets/qwen_lora_val.jsonl" in z.namelist()
                assert not any("sdxl" in name for name in z.namelist())

        def execute(self, code, timeout):
            compile(code, "setup", "exec")

    @contextmanager
    def allocate(name, notebook, gpu):
        assert gpu == "L4"
        yield Session()

    monkeypatch.setattr(runner, "gpu_session", allocate)
    monkeypatch.setattr(runner, "train_and_download", lambda _, name: jobs.append(name))
    monkeypatch.setattr(
        runner.subprocess, "run", lambda args, **kw: jobs.append(args[2])
    )
    runner.main()
    assert jobs == ["colab_jobs.train_qwen_lora", "train_qwen_lora"]


def test_recover_failed_validation(tmp_path, monkeypatch):
    import subprocess

    class Session:
        def module(self, name, timeout, on_checkpoint):
            raise subprocess.CalledProcessError(1, name)

        def fetch_tree(self, remote, path):
            assert remote.endswith("/qwen_prompt2mesh_lora")
            path.mkdir()
            (path / "train_loss.json").write_text("[1]")

    monkeypatch.setattr(runner, "LORAS", tmp_path)
    with pytest.raises(subprocess.CalledProcessError):
        runner.train_and_download(Session(), "train_qwen_lora")
    assert next(
        tmp_path.glob("qwen_prompt2mesh_lora.partial-*/train_loss.json")
    ).exists()
    assert not (tmp_path / "qwen_prompt2mesh_lora").exists()
