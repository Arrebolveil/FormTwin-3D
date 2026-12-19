"""Colab inference shared by the smoke job and the benchmark."""

import argparse
import gc
import json
import os
import sys
import time
from contextlib import chdir
from pathlib import Path

import torch
from PIL import Image

from backend.llm_providers import LocalH100, validate
from backend.orchestrator import _visual
from backend.safety_guardrail import require_safe
from colab_jobs.paint_export import ensure_painted_glb
from colab_jobs.project_color import cutout, neural_cutout, project_colors
from eval_geom.audit_mesh import audit_mesh

HY = Path("/content/hy")
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5;8.0;8.9;9.0"


def _low_memory():
    return torch.cuda.get_device_properties(0).total_memory < 24 * 2**30


def _dtype():
    native = (
        torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
    )
    return torch.bfloat16 if native else torch.float16


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def clear():
    gc.collect()
    torch.cuda.empty_cache()


def reference(prompt, negative, seed, out, adapter=None, scale=0.85):
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline

    require_safe(prompt)
    clear()
    vae = AutoencoderKL.from_pretrained(
        "madebyollin/sdxl-vae-fp16-fix", torch_dtype=_dtype(), token=False
    )
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        vae=vae,
        variant="fp16",
        torch_dtype=_dtype(),
        token=False,
    )
    try:
        if adapter:
            pipe.load_lora_weights(str(adapter), adapter_name="studio")
            pipe.set_adapters(["studio"], adapter_weights=[scale])
        if _low_memory():
            pipe.enable_model_cpu_offload()
            pipe.enable_vae_slicing()
        else:
            pipe.to("cuda")
        start = now()
        im = pipe(
            prompt,
            negative_prompt=negative,
            generator=torch.Generator("cuda").manual_seed(seed),
        ).images[0]
        elapsed = now() - start
        im.save(out / "ref_2d.png")
        return elapsed
    finally:
        del pipe, vae
        clear()


def _shape_pipe():
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    # Instantiate the FP16 checkpoint without a temporary FP32 host copy.
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            "tencent/Hunyuan3D-2.1",
            variant="fp16",
            dtype=torch.float16,
            device="cpu" if _low_memory() else "cuda",
        )
    finally:
        torch.set_default_dtype(previous)
    if _low_memory():
        from accelerate import cpu_offload_with_hook

        # The pinned Hunyuan pipeline has no DiffusionPipeline.components.
        # Chain the actual modules so only the active stage is on CUDA.
        shape.device = torch.device("cuda")
        hook = None
        for module in (shape.conditioner, shape.model, shape.vae):
            _, hook = cpu_offload_with_hook(module, shape.device, prev_module_hook=hook)
    return shape


def _paint(out):
    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

    cfg = Hunyuan3DPaintConfig(6, 512)
    cfg.multiview_cfg_path = "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
    cfg.custom_pipeline = "hy3dpaint/hunyuanpaintpbr"
    # setup_and_smoke_hy3d enables the multiview pipeline's CPU offload
    # before Hunyuan attempts to move all its weights onto a T4.
    paint = Hunyuan3DPaintPipeline(cfg)
    try:
        paint(
            mesh_path=str(out / "shape.obj"),
            image_path=str(out / "cut.png"),
            output_mesh_path=str(out / "mesh_raw.obj"),
            use_remesh=False,
            save_glb=False,
        )
        ensure_painted_glb(out)
    finally:
        del paint


def _color_mesh(mesh, out, enabled):
    metrics = {"painted": False}
    error_path = HY / "compile_error.txt"
    if not enabled:
        metrics["paint_fallback_reason"] = "PBR disabled by request"
    elif error_path.exists():
        metrics["paint_compile_failure"] = error_path.read_text()[-2000:]
        metrics["paint_fallback_reason"] = metrics["paint_compile_failure"]
    else:
        mesh.export(out / "shape.obj")
        try:
            _paint(out)
            metrics.update(painted=True, paint_mode="native_resize_no_dino")
        except torch.cuda.OutOfMemoryError as exc:
            metrics["paint_fallback_reason"] = f"{type(exc).__name__}: {exc}"
            metrics["paint_peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2**30
        finally:
            clear()
    if not metrics["painted"]:
        print(
            "Projecting reference colors:", metrics["paint_fallback_reason"], flush=True
        )
        project_colors(mesh, out / "cut.png").export(out / "mesh_raw.glb")
        metrics["paint_mode"] = "image_projected_vertex"
    return metrics


def _hy_paths():
    for path in (HY, HY / "hy3dshape", HY / "hy3dpaint"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _shape(out, seed, params):
    clear()
    if params.get("cutout_mode") == "neural":
        with Image.open(out / "cut.png") as source:
            im = source.convert("RGBA")
    else:
        im = cutout(Image.open(out / "ref_2d.png").convert("RGB"))
        im.save(out / "cut.png")
    _hy_paths()
    with chdir(HY):
        print("Loading Hunyuan shape", flush=True)
        shape = _shape_pipe()
        settings = {
            k: params[k]
            for k in ("num_inference_steps", "guidance_scale", "octree_resolution")
            if k in params
        }
        if _low_memory():
            settings["num_chunks"] = 2048
            settings.setdefault("octree_resolution", 256)
        start = now()
        print("Running shape", settings, flush=True)
        try:
            mesh = shape(
                image=im,
                generator=torch.Generator("cuda").manual_seed(seed),
                **settings,
            )[0]
            mesh.export(out / "shape.glb")
        finally:
            del shape
            clear()
        return mesh, now() - start


def _texture(mesh, out, params):
    _hy_paths()
    start = now()
    with chdir(HY):
        if len(mesh.faces) > 40000:
            mesh = mesh.simplify_quadric_decimation(face_count=40000)
        metrics = _color_mesh(mesh, out, params.get("enable_pbr_paint", True))
    return metrics, now() - start


def generate_mesh(prompt, out, seed, params=None):
    require_safe(prompt)
    params = params or {}
    out = out.resolve()
    fallback = {}
    cutout_stats = {}
    started = now()
    if params.get("cutout_mode") == "neural":
        with Image.open(out / "ref_2d.png") as source:
            image = neural_cutout(source, telemetry=cutout_stats)
        image.save(out / "cut.png")
        cutout_stats["cutout_sec"] = now() - started
        print("Neural foreground", cutout_stats, flush=True)
    try:
        mesh, shape_time = _shape(out, seed, params)
    except torch.cuda.OutOfMemoryError:
        if params.get("octree_resolution", 256) <= 256:
            raise
        fallback = {
            "requested_octree_resolution": params["octree_resolution"],
            "actual_octree_resolution": 256,
            "shape_retry_reason": "CUDA OOM",
        }
    if fallback:
        # Release the failed call's traceback and CUDA references before retry.
        clear()
        print("Retrying shape", fallback, flush=True)
        mesh, _ = _shape(out, seed, dict(params, octree_resolution=256))
        shape_time = now() - started
    metrics, paint_time = _texture(mesh, out, params)
    return dict(
        metrics, **fallback, **cutout_stats, latency_3d_sec=shape_time + paint_time
    )


def smoke(stage):
    prompt = (
        "minimalist matte aluminum and walnut wood Bluetooth speaker, "
        "studio white background, 3/4 isometric product photography"
    )
    out = Path("/content/output")
    out.mkdir(exist_ok=stage != "reference")
    progress = out / "progress.json"
    name = torch.cuda.get_device_name()
    if not any(device in name for device in ("H100", "A100", "L4", "T4")):
        raise RuntimeError(f"Unexpected GPU: {name}")
    print("GPU", name, flush=True)
    torch.cuda.reset_peak_memory_stats()
    if stage == "reference":
        require_safe(prompt, LocalH100())
        elapsed = reference(
            prompt, "text, logo, multiple objects, cropped, strong shadow", 42, out
        )
        metrics = {"gpu_name": name, "latency_2d_sec": elapsed, "peak_vram_gb": 0.0}
    else:
        require_safe(prompt)
        metrics = json.loads(progress.read_bytes())
        if stage == "shape":
            _, metrics["latency_3d_sec"] = _shape(out, 42, {})
        elif stage in ("paint", "recover"):
            import trimesh

            mesh = trimesh.load(out / "shape.glb", force="mesh")
            info, elapsed = _texture(mesh, out, {"enable_pbr_paint": stage == "paint"})
            if stage == "recover":
                reason = out / "paint_error.txt"
                info["paint_fallback_reason"] = (
                    reason.read_text()
                    if reason.exists()
                    else "Paint subprocess interrupted, see session log"
                )
            metrics.update(info)
            metrics["latency_3d_sec"] += elapsed
        elif stage == "audit":
            report = audit_mesh(out / "mesh_raw.glb", out, metrics=metrics, y_up=True)
            clear()
            _visual(prompt, out, report)
    metrics["peak_vram_gb"] = max(
        metrics["peak_vram_gb"], torch.cuda.max_memory_allocated() / 2**30
    )
    progress.write_text(json.dumps(metrics, allow_nan=False))
    if stage == "audit":
        report.update(metrics)
        validate(report, "mesh_audit")
        (out / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(stage, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["reference", "shape", "paint", "recover", "audit"]
    )
    stage = parser.parse_args().stage
    try:
        smoke(stage)
    except Exception as exc:
        if stage == "paint":
            Path("/content/output/paint_error.txt").write_text(
                f"{type(exc).__name__}: {exc}"
            )
        raise
