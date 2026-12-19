"""Studio foreground extraction and fallback color projection for Y-up shapes."""

import logging

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    binary_propagation,
    distance_transform_edt,
    find_objects,
    gaussian_gradient_magnitude,
    label,
)

logger = logging.getLogger(__name__)


def _frame_foreground(im, alpha, telemetry):
    """Keep the product and substantial adjacent parts without filling its holes."""
    a = np.asarray(alpha, dtype=np.uint8)
    if a.shape != (im.height, im.width):
        raise ValueError("Matting model changed the image dimensions")
    solid = a >= 160
    closed = binary_closing(np.pad(solid, 2), iterations=2)[2:-2, 2:-2]
    labels, count = label(closed, structure=np.ones((3, 3), dtype=bool))
    if not count:
        raise ValueError("Neural matting returned an empty product")
    sizes = np.bincount(labels.ravel())[1:]
    boxes = find_objects(labels)
    largest = int(sizes.argmax())
    keep = [largest + 1]
    for idx, box in enumerate(boxes):
        if idx == largest or sizes[idx] < 0.30 * sizes[largest]:
            continue
        if all(
            max(left.start, right.start) - min(left.stop, right.stop) <= 0.05 * length
            for left, right, length in zip(boxes[largest], box, a.shape, strict=True)
        ):
            keep.append(idx + 1)
    active = solid & np.isin(labels, keep)
    # Only use closing to group components. Preserve holes, vents and gaps
    # and keep sub-threshold contact shadows transparent after resampling.
    foreground = im.convert("RGBA")
    foreground.putalpha(Image.fromarray(np.where(active, a, 0).astype("uint8")))
    foreground = foreground.crop(foreground.getchannel("A").getbbox())
    scale = 820 / max(foreground.size)
    size = tuple(max(1, round(n * scale)) for n in foreground.size)
    foreground = foreground.resize(size, Image.Resampling.LANCZOS)
    foreground.putalpha(foreground.getchannel("A").point(lambda v: 0 if v < 160 else v))
    framed = Image.new("RGBA", (1024, 1024))
    framed.paste(foreground, tuple((1024 - n) // 2 for n in size))
    fraction = float(np.mean(np.asarray(framed.getchannel("A")) > 0))
    if not fraction:
        raise ValueError("No foreground remains after framing")
    telemetry.update(
        foreground_fraction=fraction,
        source_foreground_fraction=float(active.mean()),
        components_dropped=count - len(keep),
        components_kept=len(keep),
        alpha_threshold=160,
    )
    return framed


def neural_cutout(im, model_name="isnet-general-use", *, telemetry=None):
    """Use CPU rembg. A failed neural model never falls back to RGB thresholding."""
    from rembg import new_session, remove

    telemetry = {} if telemetry is None else telemetry
    for name in dict.fromkeys((model_name, "u2net")):
        try:
            session = new_session(name, providers=["CPUExecutionProvider"])
            result = remove(im.convert("RGB"), session=session, only_mask=True)
            mask = (
                result.getchannel("A")
                if "A" in result.getbands()
                else result.convert("L")
            )
            framed = _frame_foreground(im, mask, telemetry)
            telemetry.update(cutout_mode="neural", cutout_model=name)
            return framed
        except Exception as exc:
            if name == "u2net":
                raise RuntimeError("No working neural foreground model") from exc
            telemetry["cutout_fallback_reason"] = type(exc).__name__
            logger.warning(
                "Matting with %s failed (%s), trying u2net", name, type(exc).__name__
            )


def cutout(im):
    """Remove edge-connected white, or find a closed silhouette on gray sweeps."""
    im = im.convert("RGB")
    white = np.asarray(im).min(2) > 226
    border = np.zeros_like(white)
    border[[0, -1]] = True
    border[:, [0, -1]] = True
    mask = ~binary_propagation(border & white, mask=white)
    if mask.mean() > 0.92:
        # A studio sweep may be darker than the nominal white threshold.
        # Preserve the dominant closed object while rejecting soft shadows.
        gray = np.asarray(im.convert("L"), dtype=np.float32)
        gradient = gaussian_gradient_magnitude(gray, sigma=1.5)
        radius = max(2, round(min(im.size) * 0.009))
        for threshold in (3.0, 1.8, 1.0):
            edges = binary_closing(gradient > threshold, iterations=radius)
            regions, count = label(binary_fill_holes(edges))
            if count:
                candidate = regions == (1 + np.argmax(np.bincount(regions.ravel())[1:]))
                if 0.05 <= candidate.mean() <= 0.88:
                    mask = candidate
                    break
    im.putalpha(Image.fromarray(mask.astype("uint8") * 255))
    return im


def project_colors(mesh, cut_path):
    """Use a three-quarter camera and blend unseen faces into the product palette."""
    with Image.open(cut_path) as source:
        rgba = source.convert("RGBA")
    mask = np.asarray(rgba.getchannel("A")) > 127
    if not mask.any():
        raise ValueError("Empty product foreground")
    rows, cols = np.nonzero(mask)
    rgb = np.asarray(rgba.convert("RGB"))
    # Extend foreground at the contour to avoid painting a white halo on edges.
    nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    filled = rgb[tuple(nearest)]
    soft = np.asarray(
        Image.fromarray(filled).filter(ImageFilter.GaussianBlur(rgba.width / 24))
    )

    azimuth, elevation = np.radians([30, 18])
    eye = np.array(
        [
            np.sin(azimuth) * np.cos(elevation),
            np.sin(elevation),
            np.cos(azimuth) * np.cos(elevation),
        ]
    )
    right = np.array([np.cos(azimuth), 0, -np.sin(azimuth)])
    xy = mesh.vertices @ np.stack([right, -np.cross(eye, right)], axis=1)
    bounds = np.stack([cols, rows], axis=1)
    uv = (xy - xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1e-9)
    x, y = np.rint(bounds.min(axis=0) + uv * np.ptp(bounds, axis=0)).astype(int).T
    # Avoid copying logos or front details onto the rear.
    weight = np.clip(mesh.vertex_normals @ eye * 2, 0, 1)[:, None]
    color = weight * filled[y, x] + (1 - weight) * soft[y, x]
    mesh.visual.vertex_colors = np.rint(color).astype(np.uint8)
    return mesh
