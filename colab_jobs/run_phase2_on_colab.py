"""Validate locally, then train and retrieve both adapters in a single named VM."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colab_jobs.session import GPUS, ROOT, bundle, gpu_session

DEFAULT_LORAS = ROOT / "artifacts/loras"
LORAS = DEFAULT_LORAS
PRIVATE_LOGS = ROOT / "tasks/private_logs/phase2"
JOBS = {
    "train_sdxl_lora": (
        "sdxl_3dready_lora",
        "pytorch_lora_weights.safetensors",
        "before_after_sanity.png",
    ),
    "train_qwen_lora": (
        "qwen_prompt2mesh_lora",
        "adapter_model.safetensors",
        "adapter_config.json",
        "val_comparison.json",
    ),
}


def private_directory():
    """Keep operational files in ignored tasks/, or the caller's isolated workspace."""
    folder = PRIVATE_LOGS if LORAS.resolve() == DEFAULT_LORAS.resolve() else LORAS
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def publish_adapter(staged, destination):
    """Keep the previous adapter private and restore it if the swap fails."""
    backup = None
    if destination.exists():
        backup = private_directory() / f"{destination.name}.backup-{time.time_ns()}"
        destination.rename(backup)
    try:
        staged.rename(destination)
    except OSError:
        if backup is not None and not destination.exists():
            backup.rename(destination)
        raise


def verify(folder, files):
    for name in (*files, "training_meta.json", "train_loss.json"):
        file = folder / name
        if not file.stat().st_size:
            raise ValueError(f"Empty {file}")
        if name.endswith(".json"):
            content = json.loads(file.read_bytes())
            if not content:
                raise ValueError(f"Missing metrics in {file}")
        if name.endswith(".safetensors"):
            print(file, file.stat().st_size, "bytes", flush=True)


def finalize_qwen(checkpoint, comparison, destination):
    """Publish the downloaded final epoch with its paired evaluation."""
    _, *files = JOBS["train_qwen_lora"]
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "adapter"
        shutil.copytree(checkpoint, staged)
        shutil.copyfile(comparison, staged / "val_comparison.json")
        verify(staged, files)
        metadata = json.loads((staged / "training_meta.json").read_bytes())
        history = json.loads((staged / "train_loss.json").read_bytes())
        scores = json.loads((staged / "val_comparison.json").read_bytes())
        if (
            (staged / "adapter_model.safetensors").stat().st_size
            != metadata["adapter_size_bytes"]
            or len(history) != metadata["train_steps"]
            or history[-1]["epoch"] != metadata["epochs"]
            or scores["quantization"] != metadata["quantization"]
            or any(
                len(scores[mode]["per_row"]) != metadata["val_rows"]
                for mode in ("base", "lora")
            )
        ):
            raise ValueError("Incomplete Qwen checkpoint or validation")
        publish_adapter(staged, destination)


def train_and_download(session, name):
    folder, *files = JOBS[name]
    remote = "/content/artifacts/loras/" + folder
    last_epoch = None

    def checkpoint(epoch):
        nonlocal last_epoch
        destination = private_directory() / f"{folder}.epoch-{epoch}"
        session.fetch_tree(remote, destination)
        if (destination / "training_meta.json").is_file():
            last_epoch = destination
        print("Downloaded epoch", epoch, destination, flush=True)

    try:
        session.module(name, timeout=10800, on_checkpoint=checkpoint)
    except subprocess.SubprocessError:
        # Validation may fail after the model and loss curve have been saved.
        # Preserve those files without replacing any verified local adapters.
        partial = private_directory() / f"{folder}.partial-{time.time_ns()}"
        try:
            session.fetch_tree(remote, partial)
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            print("Partial recovery failed", error, flush=True)
        raise
    # Qwen only adds the validation JSON after the last checkpoint. Avoid a
    # second 160 MB transfer and an unnecessary websocket after validation.
    if name == "train_qwen_lora" and last_epoch:
        with tempfile.TemporaryDirectory(dir=LORAS) as tmp:
            comparison = Path(tmp) / "val_comparison.json"
            session.transfer("download", remote + "/val_comparison.json", comparison)
            finalize_qwen(last_epoch, comparison, LORAS / folder)
        return
    # fetch_tree creates sibling backups. Fetch to a fresh temporary target
    # so an existing public adapter is replaced only after verification.
    with tempfile.TemporaryDirectory(dir=LORAS) as tmp:
        staged = Path(tmp) / folder
        session.fetch_tree(remote, staged)
        verify(staged, files)
        publish_adapter(staged, LORAS / folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", choices=GPUS, default="H100")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--qwen-only", action="store_true", help="Reuse completed SDXL artifacts"
    )
    args = parser.parse_args()
    jobs = ["train_qwen_lora"] if args.qwen_only else list(JOBS)
    if args.qwen_only:
        folder, *files = JOBS["train_sdxl_lora"]
        verify(LORAS / folder, files)
    for name in jobs:
        subprocess.run(
            [sys.executable, "-m", "colab_jobs." + name, "--dry-run"],
            cwd=ROOT,
            check=True,
        )
    LORAS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LORAS) as temp:
        src = Path(temp) / "source.zip"
        bundle(
            src,
            [
                "colab_jobs/train_qwen_lora.py",
                "schemas/refined_spec.schema.json",
                "datasets/qwen_lora_train.jsonl",
                "datasets/qwen_lora_val.jsonl",
            ]
            + (
                []
                if args.qwen_only
                else [
                    "colab_jobs/train_sdxl_lora.py",
                    "datasets/sdxl_lora_images/prod_??.png",
                    "datasets/sdxl_lora_images/prod_??.txt",
                ]
            ),
        )
        if args.dry_run:
            print("Validated training archive", src.stat().st_size, "bytes")
            return
        notebook = private_directory() / "lora_training_session.ipynb"
        if notebook.exists():
            notebook.rename(
                notebook.with_name(f"{notebook.stem}-{time.time_ns()}.ipynb")
            )
        with gpu_session("formtwin_lora", notebook, args.gpu) as session:
            session.upload(src)
            session.execute(
                """
import subprocess, sys
subprocess.run(['nvidia-smi'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'diffusers==0.33.1', 'transformers==4.51.3', 'peft==0.15.2',
                'huggingface-hub<1', 'accelerate', 'safetensors', 'jsonschema',
                'bitsandbytes>=0.45.3'], check=True)
""",
                600,
            )
            for name in jobs:
                train_and_download(session, name)


if __name__ == "__main__":
    main()
