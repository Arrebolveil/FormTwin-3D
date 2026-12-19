import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image

from backend.llm_providers import ROOT
from colab_jobs.project_color import cutout, project_colors


@pytest.mark.parametrize("background", [170, 255])
def test_mask_studio_sweep(background):
    pixels = np.full((256, 256, 3), background, dtype=np.uint8)
    pixels[50:210, 40:220] = (112, 83, 70)
    mask = np.asarray(cutout(Image.fromarray(pixels)))[:, :, 3]
    assert mask[0, 0] == 0 and mask[128, 128] == 255
    assert 0.4 < (mask > 0).mean() < 0.52


@pytest.fixture
def worker(monkeypatch, tmp_path):
    cuda = SimpleNamespace(
        OutOfMemoryError=MemoryError,
        get_device_properties=lambda gpu: SimpleNamespace(total_memory=15 * 2**30),
        get_device_capability=lambda: (7, 5),
        is_bf16_supported=lambda: True,  # Including emulation on recent PyTorch.
        max_memory_allocated=lambda: 14 * 2**30,
        empty_cache=lambda: None,
    )
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=cuda, float16="fp16")
    )
    spec = importlib.util.spec_from_file_location(
        "worker", ROOT / "colab_jobs/hy3d_worker.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.HY = tmp_path
    return mod


def test_projected_fallback(worker, monkeypatch, tmp_path):
    assert worker._low_memory() and worker._dtype() == "fp16"
    pixels = np.zeros((80, 80, 4), dtype=np.uint8)
    pixels[20:60, 10:40] = [165, 94, 25, 255]
    pixels[20:60, 40:70] = [35, 38, 43, 255]
    Image.fromarray(pixels).save(tmp_path / "cut.png")

    def oom(out):
        raise MemoryError("CUDA out of memory")

    monkeypatch.setattr(worker, "_paint", oom)
    mesh = trimesh.creation.icosphere(subdivisions=2)
    metrics = worker._color_mesh(mesh, tmp_path, True)
    assert metrics["paint_fallback_reason"] == "MemoryError: CUDA out of memory"
    assert metrics["paint_peak_vram_gb"] == 14
    assert metrics["paint_mode"] == "image_projected_vertex"
    assert not metrics["painted"]
    colored = trimesh.load(tmp_path / "mesh_raw.glb", force="mesh")
    assert colored.is_watertight
    assert len(colored.faces) == len(mesh.faces)
    assert colored.visual.kind == "vertex"
    colors = colored.visual.vertex_colors
    assert colors[:, 0].max() == 165 and colors[:, 0].min() == 35
    assert (colors[:, 3] == 255).all()


def test_no_foreground(tmp_path):
    path = tmp_path / "cut.png"
    Image.new("RGBA", (8, 8)).save(path)
    with pytest.raises(ValueError, match="foreground"):
        project_colors(trimesh.creation.box(), path)


def test_shape_retry_after_oom_preserves_seed_and_request(
    worker, monkeypatch, tmp_path
):
    attempts = []

    def shape(out, seed, params):
        attempts.append((seed, params["octree_resolution"]))
        if len(attempts) == 1:
            raise MemoryError
        return object(), 5

    monkeypatch.setattr(worker, "_shape", shape)
    monkeypatch.setattr(worker, "_texture", lambda *args: ({}, 20))
    monkeypatch.setattr(worker, "now", iter([0, 13]).__next__)
    params = {"octree_resolution": 512}
    result = worker.generate_mesh("speaker", tmp_path, 123, params)
    assert attempts == [(123, 512), (123, 256)]
    assert result["actual_octree_resolution"] == 256
    assert params["octree_resolution"] == result["requested_octree_resolution"] == 512
    assert result["latency_3d_sec"] == 33


def test_sdxl_offload_before_inference(worker, monkeypatch, tmp_path):
    events = []

    class Pipe:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            assert kwargs["torch_dtype"] == "fp16"
            return cls()

        def enable_model_cpu_offload(self):
            events.append("offload")

        def enable_vae_slicing(self):
            events.append("slice")

        def __call__(self, *args, **kwargs):
            events.append("sample")
            return SimpleNamespace(images=[Image.new("RGB", (16, 16))])

    monkeypatch.setitem(
        sys.modules,
        "diffusers",
        SimpleNamespace(AutoencoderKL=Pipe, StableDiffusionXLPipeline=Pipe),
    )
    worker.torch.Generator = lambda device: SimpleNamespace(
        manual_seed=lambda seed: seed
    )
    monkeypatch.setattr(worker, "clear", lambda: events.append("release"))
    monkeypatch.setattr(worker, "now", iter([10, 14]).__next__)
    assert worker.reference("lamp", "", 42, tmp_path) == 4
    assert events == ["release", "offload", "slice", "sample", "release"]
    assert (tmp_path / "ref_2d.png").is_file()


def test_shape_is_loaded_on_cpu_then_offloaded_by_stage(worker, monkeypatch):
    stages = []
    dtypes = []
    shape = SimpleNamespace(conditioner="conditioner", model="dit", vae="vae")

    def load(name, device, dtype, variant):
        assert device == "cpu" and dtype == variant == "fp16"
        return shape

    def offload(module, device, prev_module_hook):
        assert device == "cuda"
        assert prev_module_hook == (stages[-1] if stages else None)
        stages.append(module)
        return module, module

    worker.torch.get_default_dtype = lambda: "fp32"
    worker.torch.set_default_dtype = dtypes.append
    worker.torch.device = str
    monkeypatch.setitem(
        sys.modules,
        "hy3dshape.pipelines",
        SimpleNamespace(
            Hunyuan3DDiTFlowMatchingPipeline=SimpleNamespace(from_pretrained=load)
        ),
    )
    monkeypatch.setitem(
        sys.modules, "accelerate", SimpleNamespace(cpu_offload_with_hook=offload)
    )
    assert worker._shape_pipe() is shape
    assert dtypes == ["fp16", "fp32"]
    assert stages == ["conditioner", "dit", "vae"]
