#!/usr/bin/env python3
"""Compose Figure 6 by decoding real frames directly from docs/formtwin3d_demo_reel.mp4.

Requires `imageio[ffmpeg]` (via `imageio` + `imageio_ffmpeg`) to decode genuine
1920x1080 H.264 frames directly from the published silent demo video:
  - Default video: `docs/formtwin3d_demo_reel.mp4`
  - Default timestamps: `00:12` (12.0 s, Articulated Desk Lamp: P0 vs. P3+)
                        `00:19` (19.0 s, Tabletop Air Purifier: P0 vs. P3+)

Optional `--frame-a` / `--frame-b` PNG overrides remain supported for custom stills,
but normal execution decodes directly from the MP4 with zero synthetic regeneration.

Output:
  - analysis/figures/fig_demo_frames_00m12s_00m19s.png (600-DPI PNG)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT_DIR / "docs" / "formtwin3d_demo_reel.mp4"
DEFAULT_OUT = ROOT_DIR / "analysis" / "figures" / "fig_demo_frames_00m12s_00m19s.png"


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _fmt_mmss(sec: float) -> str:
    total = round(sec)
    return f"{total // 60:02d}:{total % 60:02d}"


def decode_frame_at_sec(video_path: Path, timestamp_sec: float) -> tuple[Image.Image, dict[str, float]]:
    """Decode one real RGB frame from an MP4 file at `timestamp_sec` using imageio + ffmpeg."""
    import imageio.v2 as imageio  # requires imageio + imageio-ffmpeg

    if not video_path.is_file():
        raise FileNotFoundError(f"Missing demo video: {video_path}")
    reader = imageio.get_reader(str(video_path), format="ffmpeg")
    try:
        meta = reader.get_meta_data()
        fps = float(meta.get("fps") or 24.0)
        duration = float(meta.get("duration") or 0.0)
        idx = max(0, round(timestamp_sec * fps))
        frame = reader.get_data(idx)
        return Image.fromarray(frame).convert("RGB"), {"fps": fps, "duration": duration, "frame_idx": float(idx)}
    finally:
        reader.close()


def build_demo_frames_figure(
    video_path: Path = DEFAULT_VIDEO,
    sec_a: float = 12.0,
    sec_b: float = 19.0,
    out_path: Path = DEFAULT_OUT,
    frame_a: Path | None = None,
    frame_b: Path | None = None,
) -> Path:
    if frame_a is not None:
        if not frame_a.is_file():
            raise FileNotFoundError(f"Missing override frame A: {frame_a}")
        im_a = Image.open(frame_a).convert("RGB")
    else:
        im_a, meta_a = decode_frame_at_sec(video_path, sec_a)
        print(f"[demo_frames] Decoded {video_path.name} @ {sec_a:.1f}s (frame {int(meta_a['frame_idx'])}, fps={meta_a['fps']:.1f})")

    if frame_b is not None:
        if not frame_b.is_file():
            raise FileNotFoundError(f"Missing override frame B: {frame_b}")
        im_b = Image.open(frame_b).convert("RGB")
    else:
        im_b, meta_b = decode_frame_at_sec(video_path, sec_b)
        print(f"[demo_frames] Decoded {video_path.name} @ {sec_b:.1f}s (frame {int(meta_b['frame_idx'])}, fps={meta_b['fps']:.1f})")

    fw, fh = im_a.size
    if im_b.size != (fw, fh):
        im_b = im_b.resize((fw, fh), Image.Resampling.LANCZOS)

    pad_x = 56
    pad_top = 48
    pad_bot = 44
    label_h = 68
    gap_y = 48
    border_w = 3

    canvas_w = fw + 2 * pad_x
    canvas_h = pad_top + 2 * (label_h + fh) + gap_y + pad_bot
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)

    f_hdr = _load_font(38, bold=True)
    f_sub = _load_font(30, bold=False)

    panels = [
        (im_a, f"(a) {_fmt_mmss(sec_a)} — Articulated Desk Lamp", "Left: P0 Baseline (desk slab + cord)   |   Right: P3+ Neural-Matted Solid"),
        (im_b, f"(b) {_fmt_mmss(sec_b)} — Tabletop Air Purifier", "Left: P0 Baseline (tabletop + plant/cup clutter)   |   Right: P3+ Clean Cylinder"),
    ]

    cur_y = pad_top
    for img, main_lbl, side_lbl in panels:
        draw.text((pad_x, cur_y + 10), main_lbl, font=f_hdr, fill="#111827")
        side_w = draw.textlength(side_lbl, font=f_sub)
        draw.text((pad_x + fw - side_w, cur_y + 16), side_lbl, font=f_sub, fill="#4B5563")

        img_y = cur_y + label_h
        canvas.paste(img, (pad_x, img_y))
        draw.rectangle(
            [pad_x - border_w, img_y - border_w, pad_x + fw + border_w - 1, img_y + fh + border_w - 1],
            outline="#CBD5E1",
            width=border_w,
        )
        cur_y = img_y + fh + gap_y

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", dpi=(600, 600), optimize=True)
    print(f"[demo_frames] Saved 600-DPI MP4-decoded figure: {out_path} ({canvas_w}x{canvas_h} px, {out_path.stat().st_size:,} bytes)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Figure 6 by decoding real frames from docs/formtwin3d_demo_reel.mp4.")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--sec-a", type=float, default=12.0, help="Timestamp (seconds) for panel (a) desk lamp frame.")
    parser.add_argument("--sec-b", type=float, default=19.0, help="Timestamp (seconds) for panel (b) air purifier frame.")
    parser.add_argument("--frame-a", type=Path, default=None, help="Optional PNG override for panel (a).")
    parser.add_argument("--frame-b", type=Path, default=None, help="Optional PNG override for panel (b).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    build_demo_frames_figure(
        video_path=args.video,
        sec_a=args.sec_a,
        sec_b=args.sec_b,
        out_path=args.out,
        frame_a=args.frame_a,
        frame_b=args.frame_b,
    )


if __name__ == "__main__":
    main()
