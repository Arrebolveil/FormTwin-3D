"""Cosine similarities of the raw prompt, SDXL reference and six mesh views."""

from pathlib import Path

import numpy as np
from PIL import Image

MODEL = "openai/clip-vit-large-patch14"


def _views(sheet):
    """Crop audit_mesh.render's row-major square panels without caption strips."""
    side = sheet.width // 3
    pitch = side + 36
    if sheet.size != (3 * side, 2 * pitch):
        raise ValueError(f"Unexpected six-view sheet dimensions: {sheet.size}")
    return [
        sheet.crop((x, y, x + side, y + side))
        for y in (0, pitch)
        for x in (0, side, 2 * side)
    ]


def _encode(prompt, images):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained(MODEL, token=False)
    model = CLIPModel.from_pretrained(MODEL, token=False).eval().to(device)
    inputs = processor(
        text=[prompt],
        images=images,
        return_tensors="pt",
        truncation=True,
        max_length=model.config.text_config.max_position_embeddings,
    ).to(device)
    with torch.inference_mode():
        result = model(**inputs, return_dict=True)
        return (
            torch.cat((result.text_embeds, result.image_embeds)).float().cpu().numpy()
        )


def compute_clip(prompt: str, out: Path) -> dict:
    """Score one raw prompt across pipelines, with unscaled cosines in [-1, 1].

    ref_to_prompt compares the SDXL image to the prompt. multiview_mean is
    the equal-weight mean of six rendered-view/prompt similarities. The
    front_back_consistency score compares the first two views directly.
    """
    out = Path(out)
    with (
        Image.open(out / "ref_2d.png") as ref,
        Image.open(out / "views_6panel.png") as sheet,
    ):
        images = [ref.convert("RGB"), *_views(sheet.convert("RGB"))]
    features = np.asarray(_encode(prompt, images), dtype=np.float64)
    if features.ndim != 2 or features.shape[0] != 8:
        raise ValueError("Expected one text embedding and seven image embeddings")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid CLIP embedding")
    unit = features / norms
    scores = np.clip(unit @ unit.T, -1.0, 1.0)
    return {
        "ref_to_prompt": float(scores[0, 1]),
        "multiview_mean": float(scores[0, 2:].mean()),
        "front_back_consistency": float(scores[2, 3]),
    }
