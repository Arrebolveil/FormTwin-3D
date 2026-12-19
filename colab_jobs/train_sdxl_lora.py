"""Fine-tune the FormTwin SDXL UNet. --dry-run checks all pairs without CUDA."""

import argparse
import gc
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/sdxl_lora_images"
OUTPUT = ROOT / "artifacts/loras/sdxl_3dready_lora"
MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
VAE = "madebyollin/sdxl-vae-fp16-fix"
TRIGGER = "ft3d_studio"
PRODUCTS = (
    "ribbed silver suitcase",
    "compact white sewing machine",
    "orange manual citrus press",
    "green camping lantern",
)
RESOLUTION = 1024
LR, OFFSET, SCALE = 1e-4, 0.05, 0.85
RANK, ALPHA = 16, 16
TARGETS = ["to_k", "to_q", "to_v", "to_out.0"]
SEED = 1701


@dataclass(frozen=True)
class Plan:
    resolution: int = 1024
    steps: int = 480
    batch: int = 2
    accum: int = 2
    low_memory: bool = False


def hardware_plan(cuda):
    """Select the training shape independently of native bfloat16 support."""
    low = cuda.get_device_properties(0).total_memory < 24 * 2**30
    plan = Plan(768, 240, 1, 4, True) if low else Plan()
    bf16 = cuda.get_device_capability()[0] >= 8 and cuda.is_bf16_supported()
    return plan, "bf16" if bf16 else "fp16"


def read_pairs(directory=DATA):
    """Validate the exact training set, including pixel dimensions and trigger."""
    pairs, hashes = [], set()
    for index in range(1, 25):
        path = directory / f"prod_{index:02}.png"
        caption = path.with_suffix(".txt").read_text(encoding="utf-8-sig").strip()
        if (
            not caption.startswith(TRIGGER + ",")
            or not caption[len(TRIGGER) + 1 :].strip()
        ):
            raise ValueError(f"Missing trigger or caption for {path.name}")
        with Image.open(path) as im:
            if (im.format, im.mode, im.size) != (
                "PNG",
                "RGB",
                (RESOLUTION, RESOLUTION),
            ):
                raise ValueError(f"Expected 1024x1024 RGB PNG: {path.name}")
            digest = hashlib.sha256(im.tobytes()).hexdigest()
        if digest in hashes:
            raise ValueError(f"Duplicate image: {path.name}")
        hashes.add(digest)
        pairs.append((path, caption))
    return pairs


def batches(count, plan=Plan()):
    """Shuffle without replacement, preserving the effective batch across devices."""
    rng = random.Random(SEED)
    ids = list(range(count))
    width = plan.batch * plan.accum
    if count % width:
        raise ValueError("Incomplete effective batch")
    for step in range(plan.steps):
        start = (step * width) % count
        if start == 0:
            rng.shuffle(ids)
        yield [ids[i : i + plan.batch] for i in range(start, start + width, plan.batch)]


def border_rgb(image):
    """Mean RGB over the outer 5% frame, counting each corner only once."""
    rgb = np.asarray(image.convert("RGB"))
    margin = max(1, round(min(image.size) * 0.05))
    mask = np.ones(rgb.shape[:2], dtype=bool)
    mask[margin:-margin, margin:-margin] = False
    return rgb[mask].mean(axis=0)


def sanity_grid(before, after, path):
    sheet = Image.new("RGB", (2 * 384, len(PRODUCTS) * 428), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    results = []
    for i, (base, tuned) in enumerate(zip(before, after, strict=True)):
        a, b = border_rgb(base), border_rgb(tuned)
        results.append(
            {
                "product": PRODUCTS[i],
                "seed": SEED + i,
                "before_rgb": a.tolist(),
                "after_rgb": b.tolist(),
                "delta_rgb": (b - a).tolist(),
                "mean_delta": float((b - a).mean()),
            }
        )
        y = i * 428
        draw.text(
            (12, y + 4),
            f"{PRODUCTS[i]}    Border RGB gain {(b - a).mean():+.2f}",
            font=font,
            fill="#172C44",
        )
        for x, img, title in [(0, base, "Base SDXL"), (384, tuned, "SDXL + LoRA 0.85")]:
            draw.text((x + 12, y + 24), title, font=font, fill="#41516A")
            sheet.paste(img.resize((384, 384), Image.Resampling.LANCZOS), (x, y + 44))
    sheet.save(path)
    return {
        "border_fraction": 0.05,
        "samples": results,
        "mean_before": float(np.mean([r["before_rgb"] for r in results])),
        "mean_after": float(np.mean([r["after_rgb"] for r in results])),
        "mean_delta": float(np.mean([r["mean_delta"] for r in results])),
    }


def generate_samples(pipe, resolution):
    import torch

    return [
        pipe(
            f"{TRIGGER}, industrial product design render of a {product}, centered full object, "
            "3/4 isometric view, white background, even diffuse lighting",
            width=resolution,
            height=resolution,
            num_inference_steps=25,
            generator=torch.Generator(device="cuda").manual_seed(SEED + i),
        ).images[0]
        for i, product in enumerate(PRODUCTS)
    ]


def clear():
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def cache_inputs(pipe, pairs, resolution):
    """Cache both CLIP encoders and VAE posterior parameters on the CPU."""
    import torch

    means, stds = [], []
    with torch.no_grad():
        pipe.text_encoder.to("cuda")
        pipe.text_encoder_2.to("cuda")
        embeddings, _, pooled, _ = pipe.encode_prompt(
            prompt=[caption for _, caption in pairs],
            device=torch.device("cuda"),
            do_classifier_free_guidance=False,
        )
        embeddings, pooled = embeddings.cpu(), pooled.cpu()
        pipe.text_encoder = pipe.text_encoder_2 = None
        clear()
        pipe.vae.to("cuda")
        for path, _ in pairs:
            with Image.open(path) as image:
                pixels = pipe.image_processor.preprocess(
                    image, height=resolution, width=resolution
                ).to("cuda", pipe.vae.dtype)
            dist = pipe.vae.encode(pixels).latent_dist
            means.append(dist.mean.float().cpu())
            stds.append(dist.std.float().cpu())
    return torch.cat(means), torch.cat(stds), embeddings, pooled


def fit(pairs, out, plan, dtype):
    import torch
    from diffusers import DDPMScheduler, StableDiffusionXLPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict

    pipe = load_pipeline(dtype)
    vae_scale = pipe.vae.config.scaling_factor
    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    if scheduler.config.prediction_type != "epsilon":
        raise ValueError("Expected SDXL epsilon prediction")
    means, stds, embeddings, pooled = cache_inputs(pipe, pairs, plan.resolution)
    unet = pipe.unet
    # Drop every frozen encoder and the VAE before loading the UNet onto CUDA.
    del pipe
    clear()
    unet.requires_grad_(False)
    unet.to("cuda")
    unet.add_adapter(
        LoraConfig(
            r=RANK,
            lora_alpha=ALPHA,
            target_modules=TARGETS,
            init_lora_weights="gaussian",
        )
    )
    unet.train()
    unet.enable_gradient_checkpointing()
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    if plan.low_memory:
        from bitsandbytes.optim import AdamW8bit

        optimizer = AdamW8bit(params, lr=LR)
    else:
        optimizer = torch.optim.AdamW(params, lr=LR)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=dtype == torch.float16, init_scale=1024
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=plan.steps)
    # Original resolution, top-left crop, and resized target resolution.
    time_ids = embeddings.new_tensor(
        [[RESOLUTION, RESOLUTION, 0, 0, plan.resolution, plan.resolution]],
        device="cuda",
    )
    history = []
    steps = iter(batches(len(pairs), plan))
    chunks = next(steps)
    torch.cuda.synchronize()
    started = time.perf_counter()
    while len(history) < plan.steps:
        step = len(history) + 1
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for ids in chunks:
            mean = means[ids].to("cuda")
            z = (mean + stds[ids].to("cuda") * torch.randn_like(mean)) * vae_scale
            noise = torch.randn_like(z) + OFFSET * torch.randn(
                plan.batch, z.shape[1], 1, 1, device="cuda"
            )
            t = torch.randint(
                0, scheduler.config.num_train_timesteps, (plan.batch,), device="cuda"
            )
            noisy = scheduler.add_noise(z, noise, t).to(dtype)
            cond = {
                "time_ids": time_ids.expand(plan.batch, -1),
                "text_embeds": pooled[ids].to("cuda"),
            }
            with torch.autocast("cuda", dtype=dtype):
                pred = unet(
                    noisy, t, embeddings[ids].to("cuda"), added_cond_kwargs=cond
                ).sample
                loss = torch.nn.functional.mse_loss(pred.float(), noise) / plan.accum
            scaler.scale(loss).backward()
            total += loss.detach().item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            params, 1.0, error_if_nonfinite=not scaler.is_enabled()
        )
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < old_scale:
            if scaler.get_scale() < 1e-4:
                raise FloatingPointError("Persistently non-finite SDXL gradients")
            continue  # Retry the same examples after an FP16 overflow.
        history.append({"step": step, "loss": total, "lr": schedule.get_last_lr()[0]})
        schedule.step()
        chunks = next(steps, None)
        if step == 1 or step % 10 == 0:
            print(history[-1], flush=True)
            (out / "train_loss.json").write_text(json.dumps(history, allow_nan=False))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    weights = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionXLPipeline.save_lora_weights(
        str(out), unet_lora_layers=weights, safe_serialization=True
    )
    return history[-1]["loss"], elapsed


def load_pipeline(dtype):
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline

    vae = AutoencoderKL.from_pretrained(VAE, torch_dtype=dtype, token=False)
    return StableDiffusionXLPipeline.from_pretrained(
        MODEL,
        vae=vae,
        variant="fp16",
        torch_dtype=dtype,
        token=False,
        add_watermarker=False,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )


def train(pairs, out=OUTPUT):
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("SDXL training requires CUDA")
    plan, precision = hardware_plan(torch.cuda)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    print(torch.cuda.get_device_name(), plan, precision, flush=True)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    loss, elapsed = fit(pairs, out, plan, dtype)
    clear()
    # Evaluate the actual exported artifact with the same seeds and prompts.
    pipe = load_pipeline(dtype)
    pipe.set_progress_bar_config(disable=True)
    if plan.low_memory:
        pipe.enable_model_cpu_offload()
        pipe.enable_vae_slicing()
    else:
        pipe.to("cuda")
    before = generate_samples(pipe, plan.resolution)
    pipe.load_lora_weights(str(out), adapter_name="studio")
    pipe.set_adapters(["studio"], adapter_weights=[SCALE])
    after = generate_samples(pipe, plan.resolution)
    stats = sanity_grid(before, after, out / "before_after_sanity.png")
    meta = {
        "name": "IndDesign-3DReady-SDXL-LoRA",
        "base_model": MODEL,
        "vae": VAE,
        "gpu_name": torch.cuda.get_device_name(),
        "precision": precision,
        "seed": SEED,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
        "resolution": plan.resolution,
        "sample_count": len(pairs),
        "trigger": TRIGGER,
        "rank": RANK,
        "lora_alpha": ALPHA,
        "target_modules": TARGETS,
        "learning_rate": LR,
        "batch_size": plan.batch,
        "grad_accum": plan.accum,
        "steps": plan.steps,
        "optimizer": "AdamW8bit" if plan.low_memory else "AdamW",
        "scheduler": "cosine",
        "noise_offset": OFFSET,
        "validation_scale": SCALE,
        "border_whiteness": stats,
        "final_loss": loss,
        "training_sec": elapsed,
        "total_sec": time.perf_counter() - start,
        "adapter_bytes": (out / "pytorch_lora_weights.safetensors").stat().st_size,
    }
    (out / "training_meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    print(json.dumps(meta), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    pairs = read_pairs()
    print(f"Validated {len(pairs)} SDXL image-caption pairs", flush=True)
    if not args.dry_run:
        train(pairs)


if __name__ == "__main__":
    main()
