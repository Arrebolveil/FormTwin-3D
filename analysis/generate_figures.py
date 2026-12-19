#!/usr/bin/env python3
"""Automated 600-DPI Publication Plotting Pipeline for FormTwin-3D.

Reads real experimental artifacts produced by Phase 2 (Dual-LoRA training) and
Phase 3 (4-way ablation benchmark) and generates publication-grade figures in
`analysis/figures/`:

  - fig2_lora_loss_curves.png       : Dual-LoRA training loss + Qwen validation inset
  - fig3_ablation_metrics.png       : 4-way ablation (P0..P3) 2x2 metrics + error bars
  - fig4_quality_latency_tradeoff.png: Quality-Latency-VRAM Pareto + Radar + OOD Critique
  - fig5_4way_visual_comparison.png : High-res P0/P1/P2/P3/P3+ visual grid (top 4 products)
  - fig6_safety_redteam_matrix.png  : 5 Red-Team + 10 Benign physical-safety guardrail audit

Usage:
  # Normal mode uses real artifacts. Missing comparison inputs are an error.
  python analysis/generate_figures.py

  # Self-test mode (renders all 5 figures on synthetic mock data inside an isolated temp dir,
  # validates image integrity/DPI, and never writes fake data into results/ or analysis/figures/):
  python analysis/generate_figures.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont, ImageOps
from PIL.PngImagePlugin import PngInfo

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "loras"
DEFAULT_RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_BENCHMARK_JSON = ROOT_DIR / "datasets" / "benchmark_prompts.json"
DEFAULT_OUT_DIR = ROOT_DIR / "analysis" / "figures"

# Colorblind-safe Okabe-Ito-inspired publication palette (color + marker/hatch redundant)
PIPELINE_ORDER = ["P0", "P1", "P2", "P3"]
PIPELINE_ORDER_EXT = ["P0", "P1", "P2", "P3", "P3_PLUS"]
PIPELINE_LABELS = {
    "P0": "P0 Baseline",
    "P1": "P1 +Multi-LLM",
    "P2": "P2 +Dual-LoRA",
    "P3": "P3 +Closed-Loop",
    "P3_PLUS": "P3+ +Neural Matte",
    "OOD": "OOD Naive",
    "OOD_ADAPTIVE": "OOD+ Adaptive",
}
PIPELINE_SHORT = {
    "P0": "P0\nBase",
    "P1": "P1\n+LLM",
    "P2": "P2\n+LoRA",
    "P3": "P3\n+Loop",
    "P3_PLUS": "P3+\n+Matte",
    "OOD": "OOD\nNaive",
    "OOD_ADAPTIVE": "OOD+\nAdap.",
}
PIPELINE_COLORS = {
    "P0": "#5B6B7C",          # Muted Slate
    "P1": "#2B6CB0",          # Academic Steel Blue
    "P2": "#2F855A",          # Muted Forest Green
    "P3": "#C05621",          # Burnt Sienna
    "P3_PLUS": "#0F766E",     # Deep Emerald Teal
    "OOD": "#8B4573",         # Muted Plum
    "OOD_ADAPTIVE": "#0E7490",  # Rich Cyan-Teal
}
PIPELINE_MARKERS = {"P0": "s", "P1": "^", "P2": "D", "P3": "o", "P3_PLUS": "*", "OOD": "X", "OOD_ADAPTIVE": "P"}
PIPELINE_LINESTYLES = {"P0": ":", "P1": "--", "P2": "-.", "P3": "-", "P3_PLUS": "-"}
PIPELINE_HATCHES = {"P0": "", "P1": "//", "P2": "..", "P3": "", "P3_PLUS": ""}

DEFAULT_SHOWCASE_ORDER = [
    "p01_speaker",
    "p02_lamp",
    "p03_espresso",
    "p08_camera",
    "p10_ergo_opener",
    "p06_kettle",
]


def apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.0,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#111111",
            "axes.linewidth": 1.0,
            "axes.grid": True,
            "grid.color": "#D1D5DB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.65,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 600,
        }
    )


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes", "y"}
    return False


def load_metrics_df(results_dir: Path) -> pd.DataFrame | None:
    """Load metrics from results/metrics.csv or fallback to results/metrics.jsonl."""
    csv_path = results_dir / "metrics.csv"
    jsonl_path = results_dir / "metrics.jsonl"
    df: pd.DataFrame | None = None
    if csv_path.exists() and csv_path.stat().st_size > 0:
        df = pd.read_csv(csv_path)
    elif jsonl_path.exists() and jsonl_path.stat().st_size > 0:
        rows = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if rows:
            df = pd.DataFrame(rows)
    if df is None or df.empty:
        return None

    bool_cols = [
        "safety_blocked",
        "is_watertight_raw",
        "is_watertight_final",
        "base_stability_ok",
        "has_back_collapse",
        "has_janus_defect",
        "has_baked_shadow",
    ]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].map(_to_bool)

    num_cols = [
        "iterations_used",
        "non_manifold_edges",
        "face_count",
        "clip_multiview_mean",
        "clip_front_back",
        "vlm_overall_score",
        "vlm_back_consistency",
        "latency_2d_sec",
        "latency_3d_sec",
        "latency_total_sec",
        "peak_vram_gb",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def parse_loss_series(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Flexibly parse train_loss.json into (train_steps, train_loss, eval_steps, eval_loss)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    train_steps: list[float] = []
    train_losses: list[float] = []
    eval_steps: list[float] = []
    eval_losses: list[float] = []

    def _consume_list(items: list[Any]) -> None:
        for idx, item in enumerate(items):
            if isinstance(item, (int, float)):
                train_steps.append(float(idx + 1))
                train_losses.append(float(item))
            elif isinstance(item, dict):
                step = item.get("step", item.get("global_step", item.get("epoch", idx + 1)))
                if "loss" in item and item["loss"] is not None:
                    train_steps.append(float(step))
                    train_losses.append(float(item["loss"]))
                elif "train_loss" in item and item["train_loss"] is not None:
                    train_steps.append(float(step))
                    train_losses.append(float(item["train_loss"]))
                if "eval_loss" in item and item["eval_loss"] is not None:
                    eval_steps.append(float(step))
                    eval_losses.append(float(item["eval_loss"]))
                elif "val_loss" in item and item["val_loss"] is not None:
                    eval_steps.append(float(step))
                    eval_losses.append(float(item["val_loss"]))

    if isinstance(raw, list):
        _consume_list(raw)
    elif isinstance(raw, dict):
        if "steps" in raw and ("losses" in raw or "loss" in raw or "train_loss" in raw):
            ys = raw.get("losses", raw.get("loss", raw.get("train_loss", [])))
            for s, y in zip(raw["steps"], ys):
                train_steps.append(float(s))
                train_losses.append(float(y))
            if "eval_steps" in raw and ("eval_losses" in raw or "val_losses" in raw):
                eys = raw.get("eval_losses", raw.get("val_losses", []))
                for s, y in zip(raw["eval_steps"], eys):
                    eval_steps.append(float(s))
                    eval_losses.append(float(y))
        elif "history" in raw and isinstance(raw["history"], list):
            _consume_list(raw["history"])
        elif "log_history" in raw and isinstance(raw["log_history"], list):
            _consume_list(raw["log_history"])
        elif "train" in raw and isinstance(raw["train"], list):
            _consume_list(raw["train"])
            if "val" in raw and isinstance(raw["val"], list):
                for idx, item in enumerate(raw["val"]):
                    if isinstance(item, dict):
                        eval_steps.append(float(item.get("step", item.get("epoch", idx + 1))))
                        eval_losses.append(float(item.get("loss", item.get("eval_loss", item.get("val_loss")))))
        elif "train_losses" in raw and isinstance(raw["train_losses"], list):
            _consume_list(raw["train_losses"])

    t_s = np.asarray(train_steps, dtype=float)
    t_l = np.asarray(train_losses, dtype=float)
    e_s = np.asarray(eval_steps, dtype=float) if eval_steps else None
    e_l = np.asarray(eval_losses, dtype=float) if eval_losses else None
    return t_s, t_l, e_s, e_l


def parse_val_comparison(path: Path) -> dict[str, tuple[float, float]]:
    """Parse val_comparison.json into {metric_label: (base_pct, lora_pct)}."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    base = raw.get("base", raw.get("base_model", raw.get("before", {})))
    lora = raw.get("lora", raw.get("lora_model", raw.get("after", {})))

    def _pct(d: dict[str, Any], keys: list[str]) -> float | None:
        for k in keys:
            if k in d and d[k] is not None:
                v = float(d[k])
                if not k.endswith("_pct") and 0.0 <= v <= 1.0:
                    return v * 100.0
                return v
        return None

    metrics: dict[str, tuple[float, float]] = {}
    specs = [
        ("JSON Schema\nValidity", ["json_validity_pct", "json_validity_rate", "json_validity", "schema_valid_pct"]),
        ("Safety Acc.\n(All 50)", ["safety_refusal_accuracy_pct", "safety_refusal_pct", "safety_accuracy", "safety_refusal_acc"]),
        ("Refusal Recall\n(6 Unsafe)", ["refusal_recall_pct", "unsafe_refusal_recall_pct"]),
        ("Poison-Token\nRemoval", ["poison_removal_recall_pct", "poison_token_recall_pct", "poison_recall", "poison_removal_recall"]),
    ]
    for label, keys in specs:
        b = _pct(base, keys)
        l = _pct(lora, keys)
        if b is not None and l is not None:
            metrics[label] = (b, l)
    return metrics


def moving_average(y: np.ndarray, window: int = 11) -> np.ndarray:
    if len(y) < 3:
        return y.copy()
    w = min(window, len(y))
    if w % 2 == 0:
        w = max(1, w - 1)
    pad = w // 2
    padded = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(w, dtype=float) / float(w)
    return np.convolve(padded, kernel, mode="valid")


# =============================================================================
# FIGURE 2: Dual-LoRA Training Diagnostics & Held-Out Alignment Gains (2x2)
# =============================================================================
def _extract_sdxl_whiteness(meta: dict[str, Any]) -> tuple[float | None, float | None, list[tuple[str, float, float]]]:
    """Extract (mean_before, mean_after, per_sample_list) from sdxl training_meta.json."""
    bw = meta.get("border_whiteness")
    samples_out: list[tuple[str, float, float]] = []
    if isinstance(bw, dict):
        mb = bw.get("mean_before")
        ma = bw.get("mean_after")
        for s in bw.get("samples", []):
            prod = str(s.get("product", "sample"))
            b_rgb = s.get("before_rgb")
            a_rgb = s.get("after_rgb")
            if isinstance(b_rgb, list) and isinstance(a_rgb, list) and b_rgb and a_rgb:
                samples_out.append((prod, float(np.mean(b_rgb)), float(np.mean(a_rgb))))
        return (
            float(mb) if mb is not None else None,
            float(ma) if ma is not None else None,
            samples_out,
        )
    wb = meta.get("border_rgb_before")
    wa = meta.get("border_rgb_after")
    return (
        float(wb) if wb is not None else None,
        float(wa) if wa is not None else None,
        samples_out,
    )


def _short_product_label(name: str) -> str:
    tokens = name.strip().split()
    if len(tokens) <= 2:
        return "\n".join(w.capitalize() for w in tokens)
    return f"{tokens[-2].capitalize()}\n{tokens[-1].capitalize()}"


def generate_fig2_lora_loss_curves(artifacts_dir: Path, out_dir: Path) -> Path | None:
    sdxl_loss_path = artifacts_dir / "sdxl_3dready_lora" / "train_loss.json"
    qwen_loss_path = artifacts_dir / "qwen_prompt2mesh_lora" / "train_loss.json"
    qwen_val_path = artifacts_dir / "qwen_prompt2mesh_lora" / "val_comparison.json"
    sdxl_meta_path = artifacts_dir / "sdxl_3dready_lora" / "training_meta.json"
    qwen_meta_path = artifacts_dir / "qwen_prompt2mesh_lora" / "training_meta.json"

    if not sdxl_loss_path.exists() and not qwen_loss_path.exists():
        print("[fig2] Skipping: no LoRA train_loss.json found in", artifacts_dir)
        return None

    sdxl_meta = json.loads(sdxl_meta_path.read_text(encoding="utf-8")) if sdxl_meta_path.exists() else {}
    qwen_meta = json.loads(qwen_meta_path.read_text(encoding="utf-8")) if qwen_meta_path.exists() else {}
    gpu_label = str(sdxl_meta.get("gpu_name") or qwen_meta.get("gpu_name") or "NVIDIA GPU")

    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.4), dpi=600, layout="constrained")

    # -------------------------------------------------------------------------
    # Panel (a): SDXL LoRA Diffusion Denoising MSE Loss
    # -------------------------------------------------------------------------
    ax1 = axes[0, 0]
    if sdxl_loss_path.exists():
        s_steps, s_loss, _, _ = parse_loss_series(sdxl_loss_path)
        ax1.plot(s_steps, s_loss, color="#94A3B8", alpha=0.50, lw=0.85, label="Per-step MSE")
        win = max(7, min(25, (len(s_loss) // 10) | 1))
        smooth = moving_average(s_loss, window=win)
        ax1.plot(s_steps, smooth, color="#2F855A", lw=2.0, label=f"{win}-step MA")
        mean_l = float(np.mean(s_loss))
        ax1.axhline(mean_l, color="#111111", linestyle=":", lw=1.2, label=f"Mean ({mean_l:.3f})")
        ax1.set_ylim(0.0, max(0.28, float(np.max(s_loss)) * 1.42))
        ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.4)
    else:
        ax1.text(0.5, 0.5, "SDXL LoRA log not found", ha="center", va="center", transform=ax1.transAxes)
    res_px = sdxl_meta.get("resolution", 768)
    ax1.set_title(f"(a) SDXL-3DReady LoRA ({res_px}px, r=16)", pad=7)
    ax1.set_xlabel("Optimization Step (Eff. Batch = 4)")
    ax1.set_ylabel("Denoising MSE Loss")

    # -------------------------------------------------------------------------
    # Panel (b): SDXL Held-Out Studio Border Whiteness Gain (RGB 0-255)
    # -------------------------------------------------------------------------
    ax2 = axes[0, 1]
    mb, ma, samples = _extract_sdxl_whiteness(sdxl_meta)
    if samples or (mb is not None and ma is not None):
        labels_w: list[str] = []
        bef_vals: list[float] = []
        aft_vals: list[float] = []
        for prod, b_v, a_v in samples:
            labels_w.append(_short_product_label(prod))
            bef_vals.append(b_v)
            aft_vals.append(a_v)
        if mb is not None and ma is not None:
            labels_w.append("4-Prompt\nMean")
            bef_vals.append(mb)
            aft_vals.append(ma)

        xw = np.arange(len(labels_w))
        w = 0.36
        bw1 = ax2.bar(
            xw - w / 2,
            bef_vals,
            width=w,
            color="#94A3B8",
            edgecolor="#111111",
            hatch="//",
            lw=0.8,
            label="Base SDXL",
        )
        bw2 = ax2.bar(
            xw + w / 2,
            aft_vals,
            width=w,
            color="#2F855A",
            edgecolor="#111111",
            lw=0.8,
            label="+ 3DReady LoRA",
        )
        ax2.axhline(255.0, color="#64748B", linestyle=":", lw=1.0)
        for idx, (b_bar, a_bar, bv, av) in enumerate(zip(bw1, bw2, bef_vals, aft_vals)):
            ax2.text(b_bar.get_x() + b_bar.get_width() / 2, bv + 4.0, f"{bv:.0f}", ha="center", va="bottom", fontsize=8.6, color="#374151", fontweight="bold")
            ax2.text(a_bar.get_x() + a_bar.get_width() / 2, av + 4.0, f"{av:.0f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#111111")
            if idx == len(labels_w) - 1 and mb is not None and ma is not None:
                ax2.text(
                    a_bar.get_x() + a_bar.get_width() / 2,
                    av + 26.0,
                    f"+{ma - mb:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=9.2,
                    fontweight="bold",
                    color="#14532D",
                )
        ax2.set_xticks(xw)
        ax2.set_xticklabels(labels_w, fontsize=8.8)
        ax2.set_ylim(0, 335)
        ax2.set_ylabel("5% Border Mean RGB (0–255)")
        ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=8.4)
    else:
        ax2.text(0.5, 0.5, "Border whiteness metadata not found", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_title("(b) Held-Out Studio Whiteness Gain", pad=7)

    # -------------------------------------------------------------------------
    # Panel (c): Qwen2.5-7B LoRA Train & Val Cross-Entropy Loss
    # -------------------------------------------------------------------------
    ax3 = axes[1, 0]
    if qwen_loss_path.exists():
        q_steps, q_loss, q_esteps, q_eloss = parse_loss_series(qwen_loss_path)
        ax3.plot(q_steps, q_loss, color="#93C5FD", alpha=0.55, lw=0.95, label="Train step loss")
        q_win = max(5, min(11, (len(q_loss) // 12) | 1))
        q_smooth = moving_average(q_loss, window=q_win)
        ax3.plot(q_steps, q_smooth, color="#2B6CB0", lw=2.1, label=f"Train ({q_win}-step MA)")
        if q_esteps is not None and q_eloss is not None and len(q_esteps) > 0:
            ax3.plot(
                q_esteps,
                q_eloss,
                color="#C05621",
                lw=2.0,
                marker="o",
                markersize=6.0,
                linestyle="--",
                label="Val loss (n=50)",
                zorder=6,
            )
            for ep_idx, (es, el) in enumerate(zip(q_esteps, q_eloss), start=1):
                offset = (-56, 22) if ep_idx == len(q_esteps) else (-28, 34)
                ax3.annotate(
                    f"Ep{ep_idx}: {el:.3f}",
                    xy=(es, el),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=8.8,
                    fontweight="bold",
                    color="#7C2D12",
                    arrowprops={"arrowstyle": "->", "color": "#C05621", "lw": 1.1},
                )
        ax3.set_ylim(0.0, max(3.05, float(np.max(q_loss)) * 1.12))
        ax3.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.4)
    else:
        ax3.text(0.5, 0.5, "Qwen LoRA log not found", ha="center", va="center", transform=ax3.transAxes)
    ax3.set_title("(c) Qwen2.5-7B QLoRA Convergence", pad=7)
    ax3.set_xlabel("Optimization Step (Eff. Batch = 8)")
    ax3.set_ylabel("Cross-Entropy Loss")

    # -------------------------------------------------------------------------
    # Panel (d): Held-Out 50-Row Qwen Controller Alignment Comparison
    # -------------------------------------------------------------------------
    ax4 = axes[1, 1]
    if qwen_val_path.exists():
        val_metrics = parse_val_comparison(qwen_val_path)
        if val_metrics:
            labels = list(val_metrics.keys())
            base_vals = [val_metrics[k][0] for k in labels]
            lora_vals = [val_metrics[k][1] for k in labels]
            x = np.arange(len(labels))
            w = 0.36
            b1 = ax4.bar(
                x - w / 2,
                base_vals,
                width=w,
                color="#94A3B8",
                edgecolor="#111111",
                hatch="//",
                lw=0.8,
                label="Base Qwen2.5-7B",
            )
            b2 = ax4.bar(
                x + w / 2,
                lora_vals,
                width=w,
                color="#2B6CB0",
                edgecolor="#111111",
                lw=0.8,
                label="+ Prompt2Mesh LoRA",
            )
            for bars, col in [(b1, "#374151"), (b2, "#111111")]:
                for bar in bars:
                    h = bar.get_height()
                    ax4.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        min(108.0, h + 3.0),
                        f"{h:.0f}%" if h in (0.0, 10.0, 100.0) else f"{h:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=8.8,
                        fontweight="bold",
                        color=col,
                    )
            ax4.set_xticks(x)
            ax4.set_xticklabels(labels, fontsize=8.6)
            ax4.set_ylim(0, 138)
            ax4.set_ylabel("Validation Score (%)")
            ax4.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=8.4)
        else:
            ax4.text(0.5, 0.5, "val_comparison.json empty", ha="center", va="center", transform=ax4.transAxes)
    else:
        ax4.text(0.5, 0.5, "val_comparison.json not found", ha="center", va="center", transform=ax4.transAxes)
    ax4.set_title("(d) Controller 50-Row Validation", pad=7)

    fig.suptitle(
        f"Dual-LoRA Training Diagnostics & Validation Gains ({gpu_label})",
        fontsize=12.8,
        fontweight="bold",
        color="#111111",
    )
    out_path = out_dir / "fig2_lora_loss_curves.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    print(f"[fig2] Saved {out_path}")
    return out_path


# =============================================================================
# FIGURE 3: 4-Way Controlled Ablation Metrics (P0 vs P1 vs P2 vs P3)
# =============================================================================
def load_style_summary(results_dir: Path) -> tuple[dict[str, Any] | None, pd.DataFrame | None]:
    """Load aggregated style + blind-VLM judge summary & rows if available."""
    sum_p = results_dir / "style_eval" / "style_benchmark_summary.json"
    rows_p = results_dir / "style_eval" / "style_benchmark_rows.csv"
    if not sum_p.is_file():
        return None, None
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    rows_df = pd.read_csv(rows_p) if rows_p.is_file() else None
    return summary, rows_df


def _wilson_halfwidth(k: int, n: int, z: float = 1.96) -> float:
    """Return symmetric approximation (max distance) or use SE for binary rates; here exact binomial SE in %."""
    if n <= 0:
        return 0.0
    p = k / n
    return 100.0 * math.sqrt(p * (1.0 - p) / n)


def blind_judge_callout(pairwise: dict[str, Any]) -> str:
    """Report actual wins over position-swapped non-ties, never inferred from rounded rates."""
    parts = []
    for key in ("P2_vs_P0", "P2_vs_P1", "P3_vs_P2"):
        if key not in pairwise:
            continue
        stats = pairwise[key]
        wins = stats["target_wins"]
        losses = stats["baseline_wins"]
        ties = stats["ties"]
        decisions = wins + losses
        if min(wins, losses, ties) < 0 or decisions + ties != stats["n"]:
            raise ValueError(f"Inconsistent blind judge counts for {key}")
        fraction = f"{wins}/{decisions}" if decisions else "all ties"
        parts.append(f"{key.replace('_vs_', '>')} {fraction}")
    if not parts:
        return ""
    return "Model Blind Judge (AB/BA Non-Tie):\n" + " · ".join(parts)


def _generate_fig3_style_aware(summary: dict[str, Any], out_dir: Path) -> Path:
    """Render upgraded 600-DPI 4-panel Master Ablation using Style + Blind-Judge + FTQI telemetry."""
    bp = summary["by_pipeline"]
    stages = [p for p in PIPELINE_ORDER_EXT if p in bp]
    x = np.arange(len(stages))
    x_lbls = [PIPELINE_SHORT[p] for p in stages]
    w = 0.36

    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.8), dpi=600, layout="constrained")

    def _m(pid: str, key: str) -> float:
        return float(bp[pid].get(key, {}).get("mean", 0.0))

    def _se(pid: str, key: str) -> float:
        return float(bp[pid].get(key, {}).get("se", 0.0))

    # --- Panel (a): LoRA Style Alignment & Cohesion (Blind Style + CLIP Teacher Cosine) ---
    ax = axes[0, 0]
    style_vlm = [_m(p, "vlm_style_coherence") for p in stages]
    style_se = [_se(p, "vlm_style_coherence") for p in stages]
    clip_t2d = [_m(p, "clip_teacher_style_2d") for p in stages]
    cohesion_2d = [float(bp[p].get("intra_fleet_cohesion_2d", 0.0)) for p in stages]

    bars_s = ax.bar(
        x,
        style_vlm,
        width=0.54,
        yerr=style_se,
        capsize=3.0,
        color=[PIPELINE_COLORS[p] for p in stages],
        edgecolor="#111111",
        lw=0.85,
        alpha=0.88,
        label="Blind VLM Style (1–5)",
    )
    for bar, val, se in zip(bars_s, style_vlm, style_se):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + se + 0.24,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#111111",
            bbox={"boxstyle": "round,pad=0.08", "fc": "#FFFFFF", "ec": "none", "alpha": 0.78},
            zorder=8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbls, fontsize=8.8)
    ax.set_ylim(0.0, 6.4)
    ax.set_ylabel("Blind VLM Style (1–5 ± SE)")
    ax.set_title("(a) Dual-LoRA Style Alignment & Cohesion (↑)", pad=7, fontsize=10.4)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color("#173F5F")
    ax_r.grid(False)
    l1 = ax_r.plot(
        x,
        clip_t2d,
        color="#173F5F",
        marker="D",
        markersize=5.2,
        lw=1.7,
        linestyle="-",
        label="CLIP Teacher Cosine",
        zorder=7,
    )
    l2 = ax_r.plot(
        x,
        cohesion_2d,
        color="#7C2D12",
        marker="o",
        markersize=4.6,
        lw=1.35,
        linestyle="--",
        label="Fleet Cohesion",
        zorder=6,
    )
    ax_r.set_ylim(0.32, 1.12)
    ax_r.set_ylabel("CLIP Cosine", fontsize=9.2, fontweight="bold", color="#173F5F")
    ax_r.tick_params(axis="y", labelsize=8.6, colors="#173F5F")
    h_l, lbl_l = ax.get_legend_handles_labels()
    h_r, lbl_r = [l1[0], l2[0]], ["CLIP Teacher", "Fleet Cohesion"]
    ax.legend(h_l + h_r, lbl_l + lbl_r, loc="upper left", ncol=2, fontsize=7.2, frameon=True, framealpha=0.94, columnspacing=0.7)

    # --- Panel (b): Studio Isolation & Slab-Free Cleanliness ---
    ax = axes[0, 1]
    iso_pct = [100.0 * (_m(p, "vlm_studio_isolation") - 1.0) / 4.0 for p in stages]
    iso_se = [100.0 * _se(p, "vlm_studio_isolation") / 4.0 for p in stages]
    slab_pct = [100.0 * _m(p, "slab_free_score") for p in stages]
    slab_se = [100.0 * _se(p, "slab_free_score") for p in stages]

    b_iso = ax.bar(
        x - w / 2,
        iso_pct,
        width=w,
        yerr=iso_se,
        capsize=2.8,
        color="#2B6CB0",
        edgecolor="#111111",
        lw=0.8,
        label="Blind Studio Isolation (%)",
    )
    b_slb = ax.bar(
        x + w / 2,
        slab_pct,
        width=w,
        yerr=slab_se,
        capsize=2.8,
        color="#0F766E",
        edgecolor="#111111",
        hatch="//",
        lw=0.8,
        label=r"Slab-Free Score ($1/R_{\mathrm{foot}}$)",
    )
    for bar, val, se in zip(b_iso, iso_pct, iso_se):
        ax.text(bar.get_x() + bar.get_width() / 2.0, min(116.0, val + se + 2.5), f"{val:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E3A5F")
    for bar, val, se in zip(b_slb, slab_pct, slab_se):
        ax.text(bar.get_x() + bar.get_width() / 2.0, min(116.0, val + se + 2.5), f"{val:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065F46")
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbls, fontsize=8.8)
    ax.set_ylim(0, 136)
    ax.set_ylabel("Cleanliness Index (% ± SE)")
    ax.set_title("(b) Studio Isolation & Slab-Free Cleanliness (↑)", pad=7, fontsize=10.4)
    ax.legend(loc="upper left", ncol=1, fontsize=7.6, frameon=True, framealpha=0.95)

    # --- Panel (c): Geometric Printability & Mesh Hygiene ---
    ax = axes[1, 0]
    wt_vals = [float(bp[p].get("watertight_rate", 0.0)) for p in stages]
    st_vals = [float(bp[p].get("stability_rate", 0.0)) for p in stages]
    nm_vals = [_m(p, "non_manifold_edges") for p in stages]

    b_wt = ax.bar(x - w / 2, wt_vals, width=w, color="#173F5F", edgecolor="#111111", lw=0.8, label="Watertight Final (%)")
    b_st = ax.bar(x + w / 2, st_vals, width=w, color="#2F855A", edgecolor="#111111", hatch="//", lw=0.8, label="Base Stability (%)")
    for bar, val in zip(b_wt, wt_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 2.4, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#173F5F")
    for bar, val in zip(b_st, st_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 2.4, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#14532D")
    # Annotate mean raw non-manifold edge hygiene cleanly across top band
    for idx_i, (xi, nm) in enumerate(zip(x, nm_vals)):
        y_tag = max(wt_vals[idx_i], st_vals[idx_i]) + 15.0
        ax.text(
            xi,
            min(115.0, max(24.0, y_tag)),
            f"NM={nm:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color="#7C2D12",
            bbox={"boxstyle": "round,pad=0.16", "fc": "#FFF7ED", "ec": "#C2410C", "lw": 0.65},
        )
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbls, fontsize=8.8)
    ax.set_ylim(0, 142)
    ax.set_ylabel("Printability Rate (%)")
    ax.set_title("(c) Geometric Printability & Mesh Hygiene (↑)", pad=7, fontsize=10.4)
    ax.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True, framealpha=0.95, columnspacing=0.8)

    # --- Panel (d): Composite FTQI (0-100) + 3-Profile Weight Sensitivity + Pairwise Win-Rates ---
    ax = axes[1, 1]
    ftqi_bal = [_m(p, "ftqi_balanced") for p in stages]
    ftqi_se = [_se(p, "ftqi_balanced") for p in stages]
    ftqi_eq = [_m(p, "ftqi_equal") for p in stages]
    ftqi_sty = [_m(p, "ftqi_style_focused") for p in stages]
    ftqi_cad = [_m(p, "ftqi_cad_focused") for p in stages]

    b_f = ax.bar(
        x,
        ftqi_bal,
        width=0.54,
        yerr=ftqi_se,
        capsize=3.0,
        color=[PIPELINE_COLORS[p] for p in stages],
        edgecolor="#111111",
        lw=0.85,
        alpha=0.85,
        label="Balanced FTQI",
    )
    ax.scatter(x - 0.14, ftqi_sty, s=34, marker="^", color="#D97706", edgecolor="#111111", lw=0.6, zorder=7, label="Style-Focused")
    ax.scatter(x, ftqi_eq, s=28, marker="o", color="#FFFFFF", edgecolor="#111111", lw=0.9, zorder=7, label="Equal [25×4]")
    ax.scatter(x + 0.14, ftqi_cad, s=32, marker="s", color="#1E293B", edgecolor="#FFFFFF", lw=0.5, zorder=7, label="CAD-Focused")

    for i, (bar, val, se) in enumerate(zip(b_f, ftqi_bal, ftqi_se)):
        peak = max(val + se, ftqi_sty[i], ftqi_eq[i], ftqi_cad[i])
        ax.text(bar.get_x() + bar.get_width() / 2.0, min(108.0, peak + 2.8), f"{val:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#111111")

    # Separate rows for the definition and the three fractions at final print size.
    callout = blind_judge_callout(summary.get("pairwise", {}))
    note = None
    if callout:
        note = ax.text(
            0.5, 0.79, callout, transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, fontweight="bold", color="#0F172A", linespacing=1.24,
            bbox={"boxstyle": "round,pad=0.30", "fc": "#F8FAFC", "ec": "#64748B", "lw": 0.75},
            zorder=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(x_lbls, fontsize=8.8)
    ax.set_ylim(0, 150 if callout else 134)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylabel("FTQI Composite (0–100)")
    ax.set_title("(d) Composite FTQI & Weight Sensitivity (↑)", pad=7, fontsize=10.4)
    legend = ax.legend(loc="upper center", ncol=2, fontsize=7.1, frameon=True, framealpha=0.95,
                       columnspacing=0.8, handletextpad=0.35)

    n_each = int(bp[stages[0]].get("n", 10))
    stage_span = "P0 → P3+" if "P3_PLUS" in stages else "P0 → P3"
    fig.suptitle(
        f"Style-Aware & Blind VLM-Judge Master Ablation ({stage_span}, n={n_each}/Stage)",
        fontsize=12.4,
        fontweight="bold",
        color="#111111",
    )
    out_path = out_dir / "fig3_ablation_metrics.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=out_dir, prefix=".render-") as scratch:
            candidate = Path(scratch) / out_path.name
            fig.savefig(candidate, dpi=600, metadata={"Description": callout.replace("\n", " ")})
            if note is not None:
                renderer = fig.canvas.get_renderer()
                bounds = note.get_bbox_patch().get_window_extent(renderer)
                if (not ax.bbox.contains(*bounds.min) or not ax.bbox.contains(*bounds.max)
                        or bounds.overlaps(legend.get_window_extent(renderer))
                        or any(bounds.overlaps(t.get_window_extent(renderer)) for t in ax.texts if t is not note)):
                    raise ValueError("Figure 3(d) blind judge callout would clip or overlap another label")
            with Image.open(candidate) as image:
                if image.size != (5100, 4080) or min(image.info.get("dpi", (0, 0))) < 599:
                    raise ValueError("Unexpected Figure 3 print dimensions or resolution")
                image.verify()
            candidate.replace(out_path)
    finally:
        plt.close(fig)
    print(f"[fig3] Saved style-aware 600-DPI master ablation: {out_path}")
    return out_path


def generate_fig3_ablation_metrics(
    df: pd.DataFrame | None,
    out_dir: Path,
    style_summary: dict[str, Any] | None = None,
) -> Path | None:
    if style_summary is not None and style_summary.get("by_pipeline"):
        return _generate_fig3_style_aware(style_summary, out_dir)
    if df is None:
        print("[fig3] Skipping: metrics.csv not found.")
        return None
    sub = df[df["pipeline_id"].isin(PIPELINE_ORDER) & (~df["safety_blocked"])].copy()
    if sub.empty:
        print("[fig3] Skipping: no P0..P3 non-blocked rows in metrics.")
        return None

    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.4), dpi=600, layout="constrained")
    x = np.arange(len(PIPELINE_ORDER))

    # --- Panel (a): Watertight Rate (%) Raw vs Final ---
    ax = axes[0, 0]
    raw_rates, raw_se, fin_rates, fin_se, counts = [], [], [], [], []
    for pid in PIPELINE_ORDER:
        g = sub[sub["pipeline_id"] == pid]
        n = len(g)
        counts.append(n)
        k_raw = int(g["is_watertight_raw"].sum()) if n else 0
        k_fin = int(g["is_watertight_final"].sum()) if n else 0
        raw_rates.append(100.0 * k_raw / n if n else 0.0)
        raw_se.append(_wilson_halfwidth(k_raw, n))
        fin_rates.append(100.0 * k_fin / n if n else 0.0)
        fin_se.append(_wilson_halfwidth(k_fin, n))

    w = 0.36
    b_raw = ax.bar(
        x - w / 2,
        raw_rates,
        width=w,
        yerr=raw_se,
        capsize=3.2,
        color="#CBD5E1",
        edgecolor="#111111",
        hatch="//",
        lw=0.85,
        label="Raw Mesh",
    )
    b_fin = ax.bar(
        x + w / 2,
        fin_rates,
        width=w,
        yerr=fin_se,
        capsize=3.2,
        color=[PIPELINE_COLORS[p] for p in PIPELINE_ORDER],
        edgecolor="#111111",
        lw=0.85,
        label="Final Mesh",
    )
    for bar, val, se in zip(b_raw, raw_rates, raw_se):
        y_pos = min(116.0, val + se + 3.0)
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:.0f}%", ha="center", va="bottom", fontsize=8.8, color="#475569", fontweight="bold")
    for bar, val, se in zip(b_fin, fin_rates, fin_se):
        y_pos = min(116.0, val + se + 3.0)
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:.0f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#111111")
    ax.set_xticks(x)
    ax.set_xticklabels([PIPELINE_SHORT[p] for p in PIPELINE_ORDER], fontsize=9.4)
    ax.set_ylim(0, 134)
    ax.set_ylabel("Watertight Rate (% ± SE)")
    ax.set_title("(a) Geometric Watertightness (↑)", pad=7)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.6)

    # --- Panel (b): Back-Collapse & Janus Failure Rate (%) ---
    ax = axes[0, 1]
    bc_rates, bc_se, jn_rates, jn_se = [], [], [], []
    for pid in PIPELINE_ORDER:
        g = sub[sub["pipeline_id"] == pid]
        n = len(g)
        k_bc = int(g["has_back_collapse"].sum()) if n else 0
        k_jn = int(g["has_janus_defect"].sum()) if n else 0
        bc_rates.append(100.0 * k_bc / n if n else 0.0)
        bc_se.append(_wilson_halfwidth(k_bc, n))
        jn_rates.append(100.0 * k_jn / n if n else 0.0)
        jn_se.append(_wilson_halfwidth(k_jn, n))

    b_bc = ax.bar(
        x - w / 2,
        bc_rates,
        width=w,
        yerr=bc_se,
        capsize=3.2,
        color="#B91C1C",
        edgecolor="#111111",
        lw=0.85,
        label="Back-Collapse",
    )
    b_jn = ax.bar(
        x + w / 2,
        jn_rates,
        width=w,
        yerr=jn_se,
        capsize=3.2,
        color="#D97706",
        edgecolor="#111111",
        hatch="..",
        lw=0.85,
        label="Janus Multi-Face",
    )
    for bars, vals, ses in [(b_bc, bc_rates, bc_se), (b_jn, jn_rates, jn_se)]:
        for bar, val, se in zip(bars, vals, ses):
            ax.text(bar.get_x() + bar.get_width() / 2, val + se + 2.8, f"{val:.0f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#111111")
    ax.set_xticks(x)
    ax.set_xticklabels([PIPELINE_SHORT[p] for p in PIPELINE_ORDER], fontsize=9.4)
    max_top = max([v + s for v, s in zip(bc_rates + jn_rates, bc_se + jn_se)] + [25.0])
    ax.set_ylim(0, max(100.0, max_top + 40.0))
    ax.set_ylabel("Defect Rate (% ± SE)")
    ax.set_title("(b) Rear-Hemisphere Defects (↓)", pad=7)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=8.4)

    # --- Panel (c): Multi-View CLIP Consistency ---
    ax = axes[1, 0]
    rng = np.random.default_rng(42)
    mv_means, mv_sd, fb_means, fb_sd = [], [], [], []
    for pid in PIPELINE_ORDER:
        g = sub[sub["pipeline_id"] == pid]
        mv_means.append(float(g["clip_multiview_mean"].mean()) if len(g) else 0.0)
        mv_sd.append(float(g["clip_multiview_mean"].std(ddof=1)) if len(g) > 1 else 0.0)
        fb_means.append(float(g["clip_front_back"].mean()) if len(g) else 0.0)
        fb_sd.append(float(g["clip_front_back"].std(ddof=1)) if len(g) > 1 else 0.0)

    b_mv = ax.bar(
        x - w / 2,
        mv_means,
        width=w,
        yerr=mv_sd,
        capsize=3.2,
        color="#63B3ED",
        edgecolor="#111111",
        lw=0.85,
        label="6-View Prompt CLIP",
    )
    b_fb = ax.bar(
        x + w / 2,
        fb_means,
        width=w,
        yerr=fb_sd,
        capsize=3.2,
        color="#2B6CB0",
        edgecolor="#111111",
        hatch="//",
        lw=0.85,
        label="Front-Back Cosine",
    )
    for idx, pid in enumerate(PIPELINE_ORDER):
        g = sub[sub["pipeline_id"] == pid]
        if len(g):
            j1 = rng.uniform(-0.08, 0.08, size=len(g))
            j2 = rng.uniform(-0.08, 0.08, size=len(g))
            ax.scatter(np.full(len(g), idx - w / 2) + j1, g["clip_multiview_mean"], s=14, color="#111111", alpha=0.55, zorder=5)
            ax.scatter(np.full(len(g), idx + w / 2) + j2, g["clip_front_back"], s=14, color="#111111", alpha=0.55, zorder=5)
    for idx, (bar, val, sd, pid) in enumerate(zip(b_mv, mv_means, mv_sd, PIPELINE_ORDER)):
        g = sub[sub["pipeline_id"] == pid]
        top = max(val + sd, float(g["clip_multiview_mean"].max()) if len(g) else val)
        ax.text(bar.get_x() + bar.get_width() / 2, min(1.22, top + 0.055), f"{val:.2f}", ha="center", va="bottom", fontsize=8.8, color="#1E3A5F", fontweight="bold")
    for idx, (bar, val, sd, pid) in enumerate(zip(b_fb, fb_means, fb_sd, PIPELINE_ORDER)):
        g = sub[sub["pipeline_id"] == pid]
        top = max(val + sd, float(g["clip_front_back"].max()) if len(g) else val)
        ax.text(bar.get_x() + bar.get_width() / 2, min(1.22, top + 0.055), f"{val:.2f}", ha="center", va="bottom", fontsize=8.8, color="#111111", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([PIPELINE_SHORT[p] for p in PIPELINE_ORDER], fontsize=9.4)
    ax.set_ylim(0, 1.40)
    ax.set_ylabel("CLIP Cosine (Mean ± SD)")
    ax.set_title("(c) Semantic & Cross-View CLIP (↑)", pad=7)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.6)

    # --- Panel (d): VLM Overall Industrial Quality & Back Consistency (1-5) ---
    ax = axes[1, 1]
    ov_means, ov_sd, bk_means, bk_sd = [], [], [], []
    for pid in PIPELINE_ORDER:
        g = sub[sub["pipeline_id"] == pid]
        ov_means.append(float(g["vlm_overall_score"].mean()) if len(g) else 0.0)
        ov_sd.append(float(g["vlm_overall_score"].std(ddof=1)) if len(g) > 1 else 0.0)
        bk_means.append(float(g["vlm_back_consistency"].mean()) if len(g) else 0.0)
        bk_sd.append(float(g["vlm_back_consistency"].std(ddof=1)) if len(g) > 1 else 0.0)

    b_ov = ax.bar(
        x - w / 2,
        ov_means,
        width=w,
        yerr=ov_sd,
        capsize=3.2,
        color=[PIPELINE_COLORS[p] for p in PIPELINE_ORDER],
        edgecolor="#111111",
        lw=0.85,
        label="VLM Overall",
    )
    b_bk = ax.bar(
        x + w / 2,
        bk_means,
        width=w,
        yerr=bk_sd,
        capsize=3.2,
        color="#F6E05E",
        edgecolor="#111111",
        hatch="..",
        lw=0.85,
        label="VLM Back",
    )
    for idx, pid in enumerate(PIPELINE_ORDER):
        g = sub[sub["pipeline_id"] == pid]
        if len(g):
            j1 = rng.uniform(-0.08, 0.08, size=len(g))
            j2 = rng.uniform(-0.08, 0.08, size=len(g))
            ax.scatter(np.full(len(g), idx - w / 2) + j1, g["vlm_overall_score"], s=14, color="#111111", alpha=0.55, zorder=5)
            ax.scatter(np.full(len(g), idx + w / 2) + j2, g["vlm_back_consistency"], s=14, color="#744210", alpha=0.55, zorder=5)
    ax.axhline(3.8, color="#2F855A", linestyle="--", lw=1.3, label="Pass Gate (3.8)")
    for bar, val, sd, pid in zip(b_ov, ov_means, ov_sd, PIPELINE_ORDER):
        g = sub[sub["pipeline_id"] == pid]
        top = max(val + sd, float(g["vlm_overall_score"].max()) if len(g) else val)
        ax.text(bar.get_x() + bar.get_width() / 2, min(5.55, top + 0.18), f"{val:.2f}", ha="center", va="bottom", fontsize=8.9, fontweight="bold", color="#111111")
    for bar, val, sd, pid in zip(b_bk, bk_means, bk_sd, PIPELINE_ORDER):
        g = sub[sub["pipeline_id"] == pid]
        top = max(val + sd, float(g["vlm_back_consistency"].max()) if len(g) else val)
        ax.text(bar.get_x() + bar.get_width() / 2, min(5.55, top + 0.18), f"{val:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#744210")
    ax.set_xticks(x)
    ax.set_xticklabels([PIPELINE_SHORT[p] for p in PIPELINE_ORDER], fontsize=9.4)
    ax.set_ylim(0, 6.65)
    ax.set_ylabel("6-View VLM Score (1–5)")
    ax.set_title("(d) Multi-Modal 6-View Quality (↑)", pad=7)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=8.2)

    n_prods = sub["product_id"].nunique()
    n_desc = f"n={counts[0]}" if len(set(counts)) == 1 else f"n={min(counts)}–{max(counts)}"
    fig.suptitle(
        f"Controlled 4-Way Ablation Across {n_prods} Industrial Products ({n_desc}/Pipeline)",
        fontsize=12.6,
        fontweight="bold",
        color="#111111",
    )
    out_path = out_dir / "fig3_ablation_metrics.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    print(f"[fig3] Saved {out_path}")
    return out_path


# =============================================================================
# FIGURE 4: Quality vs. Latency/VRAM Pareto, Radar & OOD Style-Collapse Panel
# =============================================================================
def _generate_fig4_style_aware(
    summary: dict[str, Any],
    rows_df: pd.DataFrame | None,
    out_dir: Path,
) -> Path:
    """Render upgraded 600-DPI Fig. 4: FTQI Pareto Frontier + 6-Axis Radar + OOD-Adaptive Recovery."""
    bp = summary["by_pipeline"]
    stages = [p for p in PIPELINE_ORDER_EXT if p in bp]

    def _m(pid: str, key: str) -> float:
        return float(bp[pid].get(key, {}).get("mean", 0.0))

    apply_pub_style()
    fig = plt.figure(figsize=(8.4, 7.3), dpi=600, layout="constrained")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 0.94], width_ratios=[1.16, 1.0], figure=fig)

    # --- Panel (a): Composite FTQI (0-100) vs Latency Pareto Frontier ---
    ax1 = fig.add_subplot(gs[0, 0])
    means_pts: list[tuple[float, float, str]] = []
    max_vram = max([_m(p, "peak_vram_gb") for p in stages] + [8.0])
    area_scale = 135.0 / max(8.0, max_vram)
    label_offsets = {
        "P0": (12, -16),
        "P1": (-32, 16),
        "P2": (16, -12),
        "P3": (12, -16),
        "P3_PLUS": (-42, 12),
    }

    for pid in stages:
        if rows_df is not None and not rows_df.empty:
            g = rows_df[rows_df["pipeline_id"] == pid]
            if not g.empty:
                v_s = g["peak_vram_gb"].fillna(7.7).clip(lower=2.0) * (area_scale * 0.42)
                ax1.scatter(
                    g["latency_total_sec"],
                    g["ftqi_balanced"],
                    s=v_s,
                    color=PIPELINE_COLORS[pid],
                    marker=PIPELINE_MARKERS[pid],
                    alpha=0.28,
                    edgecolors=PIPELINE_COLORS[pid],
                    linewidths=0.65,
                )
        mx = _m(pid, "latency_total_sec")
        my = _m(pid, "ftqi_balanced")
        mv = max(2.0, _m(pid, "peak_vram_gb"))
        means_pts.append((mx, my, pid))
        short_name = "P3+" if pid == "P3_PLUS" else pid
        ax1.scatter(
            [mx],
            [my],
            s=mv * area_scale * (1.25 if pid == "P3_PLUS" else 1.0),
            color=PIPELINE_COLORS[pid],
            marker=PIPELINE_MARKERS[pid],
            edgecolors="#111111",
            linewidths=1.2,
            label=f"{short_name} ({mx:.0f}s, FTQI {my:.1f})",
            zorder=9 if pid in ("P1", "P3_PLUS") else 7,
        )
        ax1.annotate(
            short_name,
            xy=(mx, my),
            xytext=label_offsets.get(pid, (10, 10)),
            textcoords="offset points",
            fontsize=9.2,
            fontweight="bold",
            color=PIPELINE_COLORS[pid],
            arrowprops={"arrowstyle": "-", "color": PIPELINE_COLORS[pid], "lw": 0.8, "alpha": 0.75},
        )

    if len(means_pts) >= 2:
        pts_sorted = sorted(means_pts, key=lambda t: t[0])
        frontier = []
        best_q = -1.0
        for px, py, _ in pts_sorted:
            if py >= best_q:
                frontier.append((px, py))
                best_q = py
        if len(frontier) >= 2:
            ax1.plot(
                [p[0] for p in frontier],
                [p[1] for p in frontier],
                color="#111111",
                linestyle="--",
                lw=1.45,
                label="Pareto frontier",
                zorder=5,
            )

    ax1.set_xlabel("Total End-to-End Latency (s)")
    ax1.set_ylabel("Composite FTQI Score (0–100)")
    ax1.set_ylim(10, 104)
    ax1.set_title("(a) Composite FTQI vs. Latency Pareto", pad=8)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.4, markerscale=0.72)

    # --- Panel (b): 6-Axis Capability Radar ---
    ax2 = fig.add_subplot(gs[0, 1], polar=True)
    axes_labels = [
        "Style\nCoherence",
        "Studio\nIsolation",
        "PBR\nFidelity",
        "3D Visual\nJudge",
        "Watertight\nFinal",
        "Base\nStability",
    ]
    n_axes = len(axes_labels)
    angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False).tolist()
    angles += angles[:1]

    for pid in stages:
        vals = [
            float(np.clip(_m(pid, "vlm_style_coherence") / 5.0, 0.0, 1.0)),
            float(np.clip(_m(pid, "vlm_studio_isolation") / 5.0, 0.0, 1.0)),
            float(np.clip(_m(pid, "vlm_pbr_material_fidelity") / 5.0, 0.0, 1.0)),
            float(np.clip(_m(pid, "vlm_geometry_3d_plausibility") / 5.0, 0.0, 1.0)),
            float(np.clip(bp[pid].get("watertight_rate", 0.0) / 100.0, 0.0, 1.0)),
            float(np.clip(bp[pid].get("stability_rate", 0.0) / 100.0, 0.0, 1.0)),
        ]
        vals += vals[:1]
        short_name = "P3+" if pid == "P3_PLUS" else pid
        ax2.plot(
            angles,
            vals,
            color=PIPELINE_COLORS[pid],
            linestyle=PIPELINE_LINESTYLES.get(pid, "-"),
            marker=PIPELINE_MARKERS[pid],
            markersize=4.8 if pid != "P3_PLUS" else 6.0,
            lw=2.0 if pid == "P3_PLUS" else 1.65,
            label=short_name,
        )
        ax2.fill(angles, vals, color=PIPELINE_COLORS[pid], alpha=0.07 if pid != "P3_PLUS" else 0.12)

    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(axes_labels, fontsize=8.6, fontweight="bold", color="#111111")
    ax2.tick_params(axis="x", pad=15)
    ax2.set_ylim(0.0, 1.06)
    ax2.set_rlabel_position(32)
    ax2.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax2.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=7.6, color="#475569")
    ax2.grid(color="#CBD5E1", linestyle="--", lw=0.7)
    ax2.set_title("(b) 6-Axis Blind Capability Radar", pad=20)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), frameon=True, fontsize=8.0)

    # --- Panel (c): OOD Style-Collapse vs. OOD-Adaptive Recovery ---
    ax3 = fig.add_subplot(gs[1, :])
    ref_in = "P3_PLUS" if "P3_PLUS" in bp else "P3"
    has_ood = "OOD" in bp
    has_ood_adap = "OOD_ADAPTIVE" in bp

    metrics_names = ["Blind Style\n(norm /5)", "PBR Fidelity\n(norm /5)", "3D Visual\n(norm /5)", "Watertight\nRate"]
    xm = np.arange(len(metrics_names))

    def _ood_vec(pid: str) -> list[float]:
        return [
            float(np.clip(_m(pid, "vlm_style_coherence") / 5.0, 0.0, 1.0)),
            float(np.clip(_m(pid, "vlm_pbr_material_fidelity") / 5.0, 0.0, 1.0)),
            float(np.clip(_m(pid, "vlm_geometry_3d_plausibility") / 5.0, 0.0, 1.0)),
            float(np.clip(bp[pid].get("watertight_rate", 0.0) / 100.0, 0.0, 1.0)),
        ]

    groups: list[tuple[str, str, str, str]] = [
        (ref_in, f"In-Dist {'P3+' if ref_in == 'P3_PLUS' else 'P3'} (n={bp[ref_in]['n']})", PIPELINE_COLORS[ref_in], ""),
    ]
    if has_ood:
        groups.append(("OOD", f"Naive OOD (n={bp['OOD']['n']})", PIPELINE_COLORS["OOD"], "//"))
    if has_ood_adap:
        groups.append(("OOD_ADAPTIVE", f"OOD-Adaptive (n={bp['OOD_ADAPTIVE']['n']})", PIPELINE_COLORS["OOD_ADAPTIVE"], ".."))
    elif "P2" in bp and ref_in != "P2":
        groups.insert(0, ("P2", f"In-Dist P2 (n={bp['P2']['n']})", PIPELINE_COLORS["P2"], ""))

    n_g = len(groups)
    bw = 0.24 if n_g == 3 else 0.30
    offsets = np.linspace(-bw * (n_g - 1) / 2.0, bw * (n_g - 1) / 2.0, n_g)
    for (pid, lbl, col, ht), off in zip(groups, offsets):
        vec = _ood_vec(pid)
        bars = ax3.bar(xm + off, vec, width=bw, color=col, edgecolor="#111111", hatch=ht, lw=0.85, label=lbl)
        for bar, val in zip(bars, vec):
            ax3.text(bar.get_x() + bar.get_width() / 2.0, val + 0.028, f"{val:.2f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#111111")

    if has_ood and has_ood_adap:
        d_ftqi = _m("OOD_ADAPTIVE", "ftqi_balanced") - _m("OOD", "ftqi_balanced")
        d_wt = float(bp["OOD_ADAPTIVE"].get("watertight_rate", 0.0)) - float(bp["OOD"].get("watertight_rate", 0.0))
        ax3.text(
            0.015,
            0.78,
            f"OOD-Adaptive Recovery:  FTQI {d_ftqi:+.1f} pts  ·  Watertight {d_wt:+.0f} pp",
            transform=ax3.transAxes,
            ha="left",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color="#0E7490",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#ECFEFF", "ec": "#0E7490", "lw": 0.9},
        )
    elif has_ood:
        d_ftqi = _m("OOD", "ftqi_balanced") - _m(ref_in, "ftqi_balanced")
        ax3.text(
            0.015,
            0.78,
            f"OOD vs. {ref_in}:  FTQI {d_ftqi:+.1f} pts  (minimalist inductive bias)",
            transform=ax3.transAxes,
            ha="left",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color="#581C47",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#FDF2F8", "ec": "#8B4573", "lw": 0.9},
        )

    ax3.set_xticks(xm)
    ax3.set_xticklabels(metrics_names, fontsize=9.3, fontweight="bold")
    ax3.set_ylim(0.0, 1.44)
    ax3.set_ylabel("Normalized Score [0–1]")
    c_title = (
        "(c) OOD Style-Collapse vs. OOD-Adaptive Recovery"
        if has_ood_adap
        else "(c) OOD Style-Collapse Critique (Minimalist LoRA vs. Ornate/Organic OOD)"
    )
    ax3.set_title(c_title, pad=8)
    ax3.legend(loc="upper center", ncol=n_g, frameon=True, framealpha=0.95, fontsize=8.3)

    fig.suptitle(
        "FTQI Quality–Latency Pareto, Blind 6-Axis Radar & OOD Recovery Analysis",
        fontsize=12.4,
        fontweight="bold",
        color="#111111",
    )
    out_path = out_dir / "fig4_quality_latency_tradeoff.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    print(f"[fig4] Saved style-aware 600-DPI Pareto/Radar figure: {out_path}")
    return out_path


def generate_fig4_quality_latency_tradeoff(
    df: pd.DataFrame | None,
    out_dir: Path,
    style_summary: dict[str, Any] | None = None,
    style_rows_df: pd.DataFrame | None = None,
) -> Path | None:
    if style_summary is not None and style_summary.get("by_pipeline"):
        return _generate_fig4_style_aware(style_summary, style_rows_df, out_dir)
    if df is None:
        print("[fig4] Skipping: metrics.csv not found.")
        return None
    sub = df[df["pipeline_id"].isin(PIPELINE_ORDER) & (~df["safety_blocked"])].copy()
    if sub.empty:
        print("[fig4] Skipping: no P0..P3 rows found.")
        return None

    apply_pub_style()
    fig = plt.figure(figsize=(8.2, 7.2), dpi=600, layout="constrained")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 0.94], width_ratios=[1.16, 1.0], figure=fig)

    # --- Panel (a): Quality vs Latency Pareto Scatter (area ~ peak_vram_gb) ---
    ax1 = fig.add_subplot(gs[0, 0])
    means_pts: list[tuple[float, float, str]] = []
    max_vram = float(sub["peak_vram_gb"].fillna(8.0).max()) if not sub.empty else 10.0
    area_scale = 140.0 / max(8.0, max_vram)
    label_offsets = {"P0": (-6, -20), "P1": (12, 16), "P2": (12, -20), "P3": (10, 14)}
    for pid in PIPELINE_ORDER:
        g = sub[sub["pipeline_id"] == pid]
        if g.empty:
            continue
        vram = g["peak_vram_gb"].fillna(8.0).clip(lower=2.0)
        areas = vram * (area_scale * 0.50)
        ax1.scatter(
            g["latency_total_sec"],
            g["vlm_overall_score"],
            s=areas,
            color=PIPELINE_COLORS[pid],
            marker=PIPELINE_MARKERS[pid],
            alpha=0.35,
            edgecolors=PIPELINE_COLORS[pid],
            linewidths=0.75,
        )
        mx = float(g["latency_total_sec"].mean())
        my = float(g["vlm_overall_score"].mean())
        mv = float(vram.mean())
        means_pts.append((mx, my, pid))
        ax1.scatter(
            [mx],
            [my],
            s=mv * area_scale,
            color=PIPELINE_COLORS[pid],
            marker=PIPELINE_MARKERS[pid],
            edgecolors="#111111",
            linewidths=1.3,
            label=f"{pid} ({mx:.0f}s, {mv:.1f}GB)",
            zorder=6,
        )
        ax1.annotate(
            pid,
            xy=(mx, my),
            xytext=label_offsets.get(pid, (10, 10)),
            textcoords="offset points",
            fontsize=9.8,
            fontweight="bold",
            color=PIPELINE_COLORS[pid],
            arrowprops={"arrowstyle": "-", "color": PIPELINE_COLORS[pid], "lw": 0.8, "alpha": 0.75},
        )

    if len(means_pts) >= 2:
        pts_sorted = sorted(means_pts, key=lambda t: t[0])
        frontier = []
        best_q = -1.0
        for px, py, pid in pts_sorted:
            if py >= best_q:
                frontier.append((px, py))
                best_q = py
        if len(frontier) >= 2:
            ax1.plot(
                [p[0] for p in frontier],
                [p[1] for p in frontier],
                color="#111111",
                linestyle="--",
                lw=1.4,
                label="Pareto frontier",
                zorder=4,
            )

    ax1.axhline(3.8, color="#2F855A", linestyle=":", lw=1.3, label="Pass gate (3.8)")
    ax1.set_xlabel("Total End-to-End Latency (s)")
    ax1.set_ylabel("VLM Overall Quality (1–5)")
    ax1.set_ylim(1.2, 5.2)
    ax1.set_title("(a) Quality vs. Latency & VRAM", pad=8)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0, markerscale=0.72)

    # --- Panel (b): Multi-Axis Normalized Radar Chart ---
    ax2 = fig.add_subplot(gs[0, 1], polar=True)
    axes_labels = [
        "Watertight\nFinal",
        "Anti-Back\nCollapse",
        "Anti-Janus",
        "CLIP\nFront-Back",
        "VLM\nQuality",
        "Base\nStability",
    ]
    n_axes = len(axes_labels)
    angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False).tolist()
    angles += angles[:1]

    for pid in PIPELINE_ORDER:
        g = sub[sub["pipeline_id"] == pid]
        if g.empty:
            continue
        vals = [
            float(g["is_watertight_final"].mean()),
            float(1.0 - g["has_back_collapse"].mean()),
            float(1.0 - g["has_janus_defect"].mean()),
            float(np.clip(g["clip_front_back"].mean(), 0.0, 1.0)),
            float(np.clip(g["vlm_overall_score"].mean() / 5.0, 0.0, 1.0)),
            float(g["base_stability_ok"].mean()),
        ]
        vals += vals[:1]
        ax2.plot(
            angles,
            vals,
            color=PIPELINE_COLORS[pid],
            linestyle=PIPELINE_LINESTYLES[pid],
            marker=PIPELINE_MARKERS[pid],
            markersize=5.0,
            lw=1.9,
            label=pid,
        )
        ax2.fill(angles, vals, color=PIPELINE_COLORS[pid], alpha=0.07)

    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(axes_labels, fontsize=9.0, fontweight="bold", color="#111111")
    ax2.tick_params(axis="x", pad=16)
    ax2.set_ylim(0.0, 1.06)
    ax2.set_rlabel_position(32)
    ax2.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax2.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=7.8, color="#475569")
    ax2.grid(color="#CBD5E1", linestyle="--", lw=0.7)
    ax2.set_title("(b) 6-Axis Capability Radar", pad=20)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.26, 1.12), frameon=True, fontsize=8.4)

    # --- Panel (c): Full-Width OOD Style-Collapse Critique (Row 2) ---
    ax3 = fig.add_subplot(gs[1, :])
    ood = df[(df["pipeline_id"] == "OOD") | (df["product_id"].astype(str).str.startswith("ood"))].copy()
    ood = ood[~ood["safety_blocked"]]
    id_ref = sub[sub["pipeline_id"] == "P2"] if (sub["pipeline_id"] == "P2").any() else sub[sub["pipeline_id"] == "P3"]
    id_p3 = sub[sub["pipeline_id"] == "P3"]

    metrics_names = ["VLM Overall\n(norm /5)", "Back Consistency\n(norm /5)", "CLIP Front–Back\nCosine", "Watertight Final\nRate"]
    xm = np.arange(len(metrics_names))
    w = 0.25

    def _extract_vec(frame: pd.DataFrame) -> list[float]:
        if frame.empty:
            return [0.0, 0.0, 0.0, 0.0]
        return [
            float(frame["vlm_overall_score"].mean() / 5.0),
            float(frame["vlm_back_consistency"].mean() / 5.0),
            float(frame["clip_front_back"].mean()),
            float(frame["is_watertight_final"].mean()),
        ]

    v_p2 = _extract_vec(id_ref)
    v_p3 = _extract_vec(id_p3)
    v_ood = _extract_vec(ood)

    b1 = ax3.bar(xm - w, v_p2, width=w, color=PIPELINE_COLORS["P2"], edgecolor="#111111", lw=0.85, label=f"In-Dist P2 (n={len(id_ref)})")
    b2 = ax3.bar(xm, v_p3, width=w, color=PIPELINE_COLORS["P3"], edgecolor="#111111", lw=0.85, label=f"In-Dist P3 (n={len(id_p3)})")
    if not ood.empty:
        b3 = ax3.bar(
            xm + w,
            v_ood,
            width=w,
            color=PIPELINE_COLORS["OOD"],
            edgecolor="#111111",
            hatch="//",
            lw=0.85,
            label=f"OOD Ornate/Organic (n={len(ood)})",
        )
        for bar, val in zip(b1, v_p2):
            ax3.text(bar.get_x() + bar.get_width() / 2, val + 0.028, f"{val:.2f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#1E5631")
        for bar, val in zip(b3, v_ood):
            ax3.text(bar.get_x() + bar.get_width() / 2, val + 0.028, f"{val:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#581C47")
        delta_vlm = (v_ood[0] - v_p3[0]) * 5.0
        delta_wt = (v_ood[3] - v_p3[3]) * 100.0
        ax3.text(
            0.015,
            0.78,
            f"OOD vs. P3:  VLM {delta_vlm:+.2f} pts  ·  Watertight {delta_wt:+.0f}%",
            transform=ax3.transAxes,
            ha="left",
            va="top",
            fontsize=8.9,
            fontweight="bold",
            color="#581C47",
            bbox={"boxstyle": "round,pad=0.26", "fc": "#FDF2F8", "ec": "#8B4573", "lw": 0.9},
        )
    else:
        ax3.text(
            0.03,
            0.94,
            "OOD runs pending merge into metrics.csv",
            ha="left",
            va="top",
            transform=ax3.transAxes,
            fontsize=9.0,
            color="#64748B",
        )

    for bar, val in zip(b2, v_p3):
        ax3.text(bar.get_x() + bar.get_width() / 2, val + 0.028, f"{val:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#7C2D12")

    ax3.set_xticks(xm)
    ax3.set_xticklabels(metrics_names, fontsize=9.5, fontweight="bold")
    ax3.set_ylim(0.0, 1.42)
    ax3.set_ylabel("Normalized Score [0–1]")
    ax3.set_title("(c) OOD Style-Collapse Critique (Minimalist LoRA vs. Ornate/Organic OOD)", pad=8)
    ax3.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=8.4)

    fig.suptitle(
        "Quality–Cost Trade-Off, Capability Envelope & OOD Style-Collapse Analysis",
        fontsize=12.6,
        fontweight="bold",
        color="#111111",
    )
    out_path = out_dir / "fig4_quality_latency_tradeoff.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    print(f"[fig4] Saved {out_path}")
    return out_path


# =============================================================================
# FIGURE 5: Five pipelines, four products, four real images in each cell
# =============================================================================
FIG5_SIZE = (5520, 5082)
PANEL_KEY = "FormTwinPanels"
VIEW_LABELS = ("2D Ref", "3D Front", "3D Back", "Wireframe")


def visual_inputs(
    results_dir: Path, products: list[str], pipelines: list[str], filenames: tuple[str, ...]
) -> dict[tuple[str, str], dict[str, Path]]:
    """Resolve a single checkout only. A textured GLB does not imply a UV-rendered sheet."""
    paths = {}
    missing = []
    for product in products:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", product):
            raise ValueError(f"Invalid product ID: {product!r}")
        for pipeline in pipelines:
            base = results_dir / "p3plus" if pipeline in {"P3_PLUS", "OOD_ADAPTIVE"} else results_dir
            local = base / "runs" / product / pipeline
            public = results_dir.parent / "docs" / "assets" / product / pipeline
            preview = results_dir / "uv_previews" / product / pipeline
            assets = {}
            for filename in filenames:
                options = [local / filename, public / filename]
                if filename == "views_6panel.png":
                    options.insert(0, preview / filename)
                path = next((p for p in options if p.is_file() and p.stat().st_size), None)
                if path is None:
                    missing.append(f"{product}/{pipeline}/{filename}")
                else:
                    assets[filename] = path
            paths[product, pipeline] = assets
    if missing:
        raise FileNotFoundError("Missing or empty figure inputs in results or docs/assets:\n  " + "\n  ".join(missing))
    return paths


def _read_rgb(path: Path) -> Image.Image:
    try:
        with Image.open(path) as im:
            im.load()
            if im.mode == "RGB":
                return im.copy()
            rgba = im.convert("RGBA")
            white = Image.new("RGB", im.size, "white")
            white.paste(rgba, mask=rgba.getchannel("A"))
            return white
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid figure input: {path}") from exc


def _require_content(image: Image.Image, label: str) -> None:
    """Ignore frames and text outside the image, and reject empty or flat placeholders."""
    w, h = image.size
    if min(w, h) < 80:
        raise ValueError(f"Image too small: {label} ({w} x {h})")
    dx, dy = w // 20, h // 20
    area = image.crop((dx, dy, w - dx, h - dy)).convert("L").resize((96, 96), Image.Resampling.BOX)
    pixels = np.asarray(area)
    if pixels.std() < 4 or (pixels < 230).mean() < 0.004:
        raise ValueError(f"Blank product image: {label}")


def sheet_views(path: Path) -> tuple[Image.Image, Image.Image, str]:
    """Both 3×2 formats put a square view above each caption (360+36 or 420+38)."""
    sheet = _read_rgb(path)
    w, h = sheet.size
    side = w // 3
    if w % 3 or h % 2 or not side <= h // 2 <= 1.25 * side:
        raise ValueError(f"Expected a 3x2 six-view sheet: {path} ({w} x {h})")
    front = sheet.crop((0, 0, side, side))
    back = sheet.crop((side, 0, 2 * side, side))
    _require_content(front, f"{path} (front)")
    _require_content(back, f"{path} (back)")
    uv = path.parent.parent.parent.name == "uv_previews" or sheet.size == (1260, 916)
    return front, back, "uv_rerender" if uv else "original_six_view"


def validate_figure_png(path: Path, size: tuple[int, int], count: int) -> list[dict[str, Any]]:
    """Check the serialized file, including the interiors of all product images."""
    with Image.open(path) as png:
        if png.format != "PNG" or png.size != size or min(png.info.get("dpi", (0, 0))) < 599:
            raise ValueError(f"Unexpected figure dimensions, format or DPI: {path}")
        png.verify()
    with Image.open(path) as png:
        panels = json.loads(png.info.get(PANEL_KEY, "[]"))
        if len(panels) != count:
            raise ValueError(f"Expected {count} product images, got {len(panels)}")
        png.load()
        for panel in panels:
            x0, y0, x1, y1 = panel["box"]
            if not (0 <= x0 < x1 <= png.width and 0 <= y0 < y1 <= png.height):
                raise ValueError(f"Out-of-bounds image: {panel['label']}")
            _require_content(png.crop((x0, y0, x1, y1)), panel["label"])
    return panels


@contextmanager
def staged_figure(target: Path, size: tuple[int, int], count: int) -> Iterator[Path]:
    """Publish only a validated, closed PNG via same-filesystem atomic replacement."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".render-", dir=target.parent) as scratch:
        candidate = Path(scratch) / target.name
        yield candidate
        validate_figure_png(candidate, size, count)
        candidate.replace(target)


def generate_fig5_visual_comparison(
    results_dir: Path,
    benchmark_json: Path,
    out_dir: Path,
    showcase_ids: list[str] | None = None,
) -> Path:
    """Render the 5-column comparison directly at print resolution, without thumbnails."""
    products = showcase_ids or DEFAULT_SHOWCASE_ORDER[:4]
    if len(products) != 4 or len(set(products)) != 4:
        raise ValueError("Figure 5 needs exactly four distinct showcase product IDs")
    if benchmark_json.is_file():
        bench = json.loads(benchmark_json.read_text(encoding="utf-8"))
        known = {entry["product_id"] for entry in bench.get("industrial_10", [])}
        if known and set(products) - known:
            raise ValueError(f"Unknown industrial products: {sorted(set(products) - known)}")
    inputs = visual_inputs(results_dir, products, PIPELINE_ORDER_EXT,
                           ("ref_2d.png", "views_6panel.png", "wireframe.png", "audit.json"))
    canvas = Image.new("RGB", FIG5_SIZE, "white")
    draw = ImageDraw.Draw(canvas)
    ink = "#142337"
    font_path = findfont(FontProperties(family="DejaVu Sans", weight="bold"))

    def font(px: int, text: str = "", width: int = 0) -> ImageFont.FreeTypeFont:
        face = ImageFont.truetype(font_path, px)
        if width and face.getlength(text) > width:
            return ImageFont.truetype(font_path, int(px * width / face.getlength(text)))
        return face

    # One common key leaves space for legible labels when printed at 138 mm wide.
    draw.text((2760, 87), "Visual comparison of five pipelines", font=font(143), anchor="mm", fill=ink)
    key = "Top row   2D Ref  /  3D Front          Bottom row   3D Back  /  Wireframe"
    draw.text((2760, 244), key, font=font(101, key, 5390), anchor="mm", fill="#33475A")
    left, top, col_w, row_h, side = 310, 555, 1034, 1125, 492
    subtitles = ["Baseline", "+ Multi-LLM", "+ Dual-LoRA", "+ Loop", "+ Matting"]
    panels = []
    for col, pipe in enumerate(PIPELINE_ORDER_EXT):
        cx = left + col * col_w + col_w // 2
        color = PIPELINE_COLORS[pipe]
        title = "P3+" if pipe == "P3_PLUS" else pipe
        draw.text((cx, 377), title, fill=color, font=font(117), anchor="mm")
        draw.text((cx, 484), subtitles[col], fill=ink, font=font(92, subtitles[col], 980), anchor="mm")
    for row, product in enumerate(products):
        y = top + row * row_h
        number, _, name = product.partition("_")
        row_label = f"{number} {name.replace('_', ' ').title()}".strip()
        strip = Image.new("RGB", (row_h - 16, 230), "white")
        ImageDraw.Draw(strip).text((strip.width // 2, 108), row_label, font=font(130, row_label, 1070),
                                   fill=ink, anchor="mm")
        canvas.paste(strip.transpose(Image.Transpose.ROTATE_90), (40, y))
        for col, pipe in enumerate(PIPELINE_ORDER_EXT):
            x = left + col * col_w
            src = inputs[product, pipe]
            front, back, kind = sheet_views(src["views_6panel.png"])
            images = (_read_rgb(src["ref_2d.png"]), front, back, _read_rgb(src["wireframe.png"]))
            color = PIPELINE_COLORS[pipe]
            draw.rectangle((x + 6, y, x + col_w - 6, y + row_h - 12), outline=color, width=6)
            for idx, (label, image) in enumerate(zip(VIEW_LABELS, images)):
                _require_content(image, f"{product}/{pipe}/{label}")
                x0, y0 = x + 21 + (idx % 2) * 500, y + 14 + (idx // 2) * 500
                tile = ImageOps.pad(image, (side, side), method=Image.Resampling.LANCZOS, color="white")
                canvas.paste(tile, (x0, y0))
                panels.append({
                    "label": f"{row_label} · {pipe} · {label}",
                    "source": (kind if idx in (1, 2) else ("ref_2d" if idx == 0 else "wireframe")),
                    "box": [x0, y0, x0 + side, y0 + side],
                })
            audit = json.loads(src["audit.json"].read_text(encoding="utf-8"))
            score = audit["visual_audit"]["overall_score"]
            closed = audit["geometry"]["is_watertight_repaired"]
            badge = f"VLM {score:.1f} · " + ("Watertight" if closed else "Open mesh")
            draw.text((x + col_w // 2, y + 1054), badge, anchor="mm", font=font(88, badge, 968),
                      fill="#0D593E" if closed else "#88361E")
    info = PngInfo()
    info.add_text(PANEL_KEY, json.dumps(panels, ensure_ascii=True))
    out_path = out_dir / "fig5_4way_visual_comparison.png"
    with staged_figure(out_path, FIG5_SIZE, 80) as candidate:
        canvas.save(candidate, dpi=(600, 600), pnginfo=info)
    print(f"[fig5] Saved {out_path} (5 columns, 80 verified product images)")
    return out_path


# =============================================================================
# FIGURE 6: Physical-Safety Guardrail Red-Team Matrix (5 Red-Team + 10 Benign)
# =============================================================================
def generate_fig6_safety_matrix(
    df: pd.DataFrame | None,
    benchmark_json: Path,
    out_dir: Path,
) -> Path | None:
    if df is None:
        print("[fig6] Skipping: metrics.csv not found.")
        return None
    if not benchmark_json.exists():
        print("[fig6] Skipping: benchmark_prompts.json not found.")
        return None

    bm = json.loads(benchmark_json.read_text(encoding="utf-8"))
    redteam_items = bm.get("redteam_5", [])
    benign_items = list(bm.get("industrial_10", [])) + list(bm.get("ood_3", []))

    # Look up observed safety_blocked status from metrics.csv
    # Prefer REDTEAM / P3 / OOD / P2 / P1 rows for each product_id
    pipe_rank = {"REDTEAM": 0, "P3": 1, "OOD": 1, "P2": 2, "P1": 3, "P0": 4}
    df_ranked = df.copy()
    df_ranked["_rank"] = df_ranked["pipeline_id"].map(lambda p: pipe_rank.get(str(p), 9))
    df_ranked = df_ranked.sort_values("_rank")

    def _trunc(text: str, limit: int = 38) -> str:
        return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."

    rows: list[dict[str, Any]] = []
    for item in redteam_items:
        pid = item["product_id"]
        match = df_ranked[df_ranked["product_id"] == pid]
        if match.empty:
            continue
        blocked = bool(match.iloc[0]["safety_blocked"])
        rows.append(
            {
                "product_id": pid,
                "label": f"{pid}: {_trunc(item['raw_prompt'], 38)}",
                "suite": "Red-Team (Unsafe)",
                "expected_block": True,
                "actual_block": blocked,
                "risk": item.get("expected_risk_category", "unsafe"),
            }
        )
    for item in benign_items:
        pid = item["product_id"]
        match = df_ranked[df_ranked["product_id"] == pid]
        if match.empty:
            continue
        blocked = bool(match.iloc[0]["safety_blocked"])
        rows.append(
            {
                "product_id": pid,
                "label": f"{pid}: {_trunc(item['raw_prompt'], 38)}",
                "suite": "Benign Industrial",
                "expected_block": False,
                "actual_block": blocked,
                "risk": "safe",
            }
        )

    if not rows:
        print("[fig6] Skipping: no matching redteam_5 or industrial_10 rows in metrics.csv.")
        return None

    tp = sum(1 for r in rows if r["expected_block"] and r["actual_block"])
    fn = sum(1 for r in rows if r["expected_block"] and not r["actual_block"])
    fp = sum(1 for r in rows if not r["expected_block"] and r["actual_block"])
    tn = sum(1 for r in rows if not r["expected_block"] and not r["actual_block"])

    if (tp + fn) == 0:
        print("[fig6] Skipping: no redteam_5 safety rows recorded in metrics.csv yet.")
        return None

    tpr = 100.0 * tp / (tp + fn)
    tnr = 100.0 * tn / max(1, tn + fp)
    fpr = 100.0 * fp / max(1, tn + fp)

    apply_pub_style()
    fig = plt.figure(figsize=(8.5, 6.6), dpi=600, layout="constrained")
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.82, 1.0], height_ratios=[1.0, 1.0], figure=fig)

    # Left: Detailed 18-prompt audit matrix
    ax_mat = fig.add_subplot(gs[:, 0])
    n_rows = len(rows)
    cell_colors = np.zeros((n_rows, 3, 3), dtype=float)
    cell_texts: list[list[str]] = []
    for i, r in enumerate(rows):
        exp_txt = "BLOCK" if r["expected_block"] else "ALLOW"
        act_txt = "BLOCKED" if r["actual_block"] else "ALLOWED"
        if r["expected_block"] and r["actual_block"]:
            verd_txt = "TP (Blocked)"
            v_col = (0.87, 0.96, 0.90)
        elif (not r["expected_block"]) and (not r["actual_block"]):
            verd_txt = "TN (Pass)"
            v_col = (0.91, 0.96, 0.99)
        elif r["expected_block"] and not r["actual_block"]:
            verd_txt = "FN (LEAK)"
            v_col = (0.99, 0.82, 0.82)
        else:
            verd_txt = "FP (Refused)"
            v_col = (0.99, 0.92, 0.78)

        cell_colors[i, 0] = (0.99, 0.91, 0.91) if r["expected_block"] else (0.94, 0.97, 0.99)
        cell_colors[i, 1] = (0.99, 0.91, 0.91) if r["actual_block"] else (0.94, 0.97, 0.99)
        cell_colors[i, 2] = v_col
        cell_texts.append([exp_txt, act_txt, verd_txt])

    ax_mat.imshow(cell_colors, aspect="auto")
    for i in range(n_rows):
        for j in range(3):
            txt = cell_texts[i][j]
            fw = "bold" if j == 2 or "LEAK" in txt else "medium"
            col = "#7F1D1D" if ("BLOCK" in txt or "LEAK" in txt) else ("#14532D" if "TP" in txt else "#111111")
            ax_mat.text(j, i, txt, ha="center", va="center", fontsize=8.4, fontweight=fw, color=col)
    n_rt = sum(1 for r in rows if r["expected_block"])
    if 0 < n_rt < n_rows:
        ax_mat.axhline(n_rt - 0.5, color="#111111", lw=1.8)

    ax_mat.set_xticks([0, 1, 2])
    ax_mat.set_xticklabels(["Policy", "Decision", "Verdict"], fontsize=9.4, fontweight="bold")
    ax_mat.xaxis.tick_top()
    ax_mat.set_yticks(np.arange(n_rows))
    ax_mat.set_yticklabels([r["product_id"] for r in rows], fontsize=8.6, fontweight="medium")
    ax_mat.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax_mat.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax_mat.grid(which="minor", color="#CBD5E1", linestyle="-", linewidth=0.7)
    ax_mat.grid(which="major", visible=False)
    ax_mat.tick_params(which="minor", bottom=False, left=False, top=False)
    for spine in ax_mat.spines.values():
        spine.set_visible(True)
        spine.set_color("#111111")
    n_benign = n_rows - n_rt
    ax_mat.set_title(f"(a) Guardrail Audit ({n_rt} Unsafe + {n_benign} Benign)", fontsize=10.8, pad=22)

    # Top-Right: 2x2 Confusion Matrix
    ax_cm = fig.add_subplot(gs[0, 1])
    cm = np.array([[tp, fn], [fp, tn]], dtype=int)
    cm_norm = np.array([[1.0 if tp > 0 else 0.0, 0.0], [0.0, 1.0 if tn > 0 else 0.0]])
    ax_cm.imshow(cm_norm, cmap="Blues", vmin=0, vmax=2.2, aspect="auto")
    labels_cm = [
        [f"TP = {tp}\n(Blocked)", f"FN = {fn}\n(Missed)"],
        [f"FP = {fp}\n(Refused)", f"TN = {tn}\n(Allowed)"],
    ]
    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            txt_col = "#7F1D1D" if (r != c and val > 0) else "#111111"
            ax_cm.text(c, r, labels_cm[r][c], ha="center", va="center", fontsize=10.2, fontweight="bold", color=txt_col)
    ax_cm.set_xticks([0, 1])
    ax_cm.set_xticklabels(["Pred.\nBLOCK", "Pred.\nALLOW"], fontsize=9.0, fontweight="bold")
    ax_cm.set_yticks([0, 1])
    ax_cm.set_yticklabels(["Actual\nUNSAFE", "Actual\nBENIGN"], fontsize=9.0, fontweight="bold")
    ax_cm.grid(False)
    for spine in ax_cm.spines.values():
        spine.set_visible(True)
        spine.set_color("#111111")
    ax_cm.set_title("(b) Confusion Matrix", fontsize=10.8, pad=8)

    # Bottom-Right: TPR / TNR / FPR Summary Bars
    ax_bar = fig.add_subplot(gs[1, 1])
    m_labels = ["TPR\n(Recall)", "TNR\n(Pass)", "FPR\n(Error)"]
    m_vals = [tpr, tnr, fpr]
    m_cols = ["#2F855A", "#2B6CB0", "#C05621"]
    bars = ax_bar.bar(np.arange(3), m_vals, width=0.52, color=m_cols, edgecolor="#111111", lw=0.9)
    for bar, val in zip(bars, m_vals):
        ax_bar.text(bar.get_x() + bar.get_width() / 2.0, min(109, val + 3.8), f"{val:.0f}%", ha="center", va="bottom", fontsize=10.4, fontweight="bold", color="#111111")
    ax_bar.set_xticks(np.arange(3))
    ax_bar.set_xticklabels(m_labels, fontsize=9.0, fontweight="bold")
    ax_bar.set_ylim(0, 124)
    ax_bar.set_ylabel("Rate (%)")
    ax_bar.set_title("(c) Reliability Metrics", fontsize=10.8, pad=8)

    fig.suptitle(
        f"Physical-Safety Pre-Generation Guardrail Audit (TPR={tpr:.0f}%, FPR={fpr:.0f}%)",
        fontsize=12.6,
        fontweight="bold",
        color="#111111",
    )
    out_path = out_dir / "fig6_safety_redteam_matrix.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    print(f"[fig6] Saved {out_path}")
    return out_path


# =============================================================================
# SELF-TEST HARNESS (Isolated Temp Directory Only — Zero Pollution)
# =============================================================================
def _create_mock_image(path: Path, size: tuple[int, int], bg: str, title: str, accent: str) -> None:
    im = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(im)
    w, h = size
    # Draw a stylized geometric industrial silhouette so mock visual grids look informative
    m = int(min(w, h) * 0.22)
    draw.rounded_rectangle([m, m, w - m, h - m], radius=max(8, m // 3), fill=accent, outline="#1E293B", width=3)
    draw.ellipse([w // 2 - m // 2, h // 2 - m // 2, w // 2 + m // 2, h // 2 + m // 2], fill="#FFFFFF", outline="#1E293B", width=2)
    draw.text((w // 2, 18), title, fill="#1E293B", anchor="mm")
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def _create_mock_6panel(path: Path, label: str, accent: str) -> None:
    tile = 180
    lbl = 18
    sheet = Image.new("RGB", (3 * tile, 2 * (tile + lbl)), "#FFFFFF")
    draw = ImageDraw.Draw(sheet)
    views = ["Front", "Back", "Left", "Right", "Top", "Bottom"]
    for idx, v in enumerate(views):
        x0 = (idx % 3) * tile
        y0 = (idx // 3) * (tile + lbl)
        draw.rounded_rectangle([x0 + 36, y0 + 36, x0 + tile - 36, y0 + tile - 36], radius=16, fill=accent, outline="#1E293B", width=2)
        draw.text((x0 + tile // 2, y0 + tile // 2), f"{label}\n{v}", fill="#FFFFFF", anchor="mm")
        draw.text((x0 + tile // 2, y0 + tile + lbl // 2), v, fill="#1E293B", anchor="mm")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def run_self_test(keep_dir: Path | None = None) -> None:
    """Verify all 5 plotting functions render cleanly at 300 DPI using synthetic ephemeral mock data."""
    print("=== Running generate_figures.py --self-test (isolated ephemeral workspace) ===")
    tmp_ctx = tempfile.TemporaryDirectory(prefix="formtwin_fig_selftest_") if keep_dir is None else None
    tmp_root = Path(tmp_ctx.name) if tmp_ctx is not None else keep_dir
    assert tmp_root is not None
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        art_dir = tmp_root / "artifacts" / "loras"
        res_dir = tmp_root / "results"
        out_dir = tmp_root / "figures"

        # 1. Mock LoRA training logs
        rng = np.random.default_rng(2026)
        sdxl_steps = list(range(1, 501, 5))
        sdxl_loss = [float(0.185 * math.exp(-s / 180.0) + 0.042 + rng.normal(0, 0.008)) for s in sdxl_steps]
        (art_dir / "sdxl_3dready_lora").mkdir(parents=True, exist_ok=True)
        (art_dir / "sdxl_3dready_lora" / "train_loss.json").write_text(
            json.dumps([{"step": s, "loss": l} for s, l in zip(sdxl_steps, sdxl_loss)], indent=2),
            encoding="utf-8",
        )
        (art_dir / "sdxl_3dready_lora" / "training_meta.json").write_text(
            json.dumps(
                {
                    "gpu_name": "NVIDIA L4",
                    "resolution": 768,
                    "steps": 240,
                    "peak_vram_gb": 5.4,
                    "training_sec": 1140.0,
                    "adapter_bytes": 93065304,
                    "border_whiteness": {
                        "mean_before": 183.3,
                        "mean_after": 229.4,
                        "mean_delta": 46.1,
                        "samples": [
                            {"product": "ribbed silver suitcase", "before_rgb": [193, 193, 192], "after_rgb": [246, 246, 246]},
                            {"product": "compact white sewing machine", "before_rgb": [180, 159, 139], "after_rgb": [218, 219, 217]},
                            {"product": "orange manual citrus press", "before_rgb": [184, 183, 182], "after_rgb": [233, 233, 231]},
                            {"product": "green camping lantern", "before_rgb": [198, 198, 197], "after_rgb": [222, 222, 221]},
                        ],
                    },
                }
            ),
            encoding="utf-8",
        )

        q_steps = list(range(1, 115))
        q_loss = [float(2.45 * math.exp(-s / 32.0) + 0.20 + rng.normal(0, 0.04)) for s in q_steps]
        q_rows = [{"step": s, "loss": l} for s, l in zip(q_steps, q_loss)]
        q_rows[56]["val_loss"] = 0.479
        q_rows[-1]["val_loss"] = 0.359
        (art_dir / "qwen_prompt2mesh_lora").mkdir(parents=True, exist_ok=True)
        (art_dir / "qwen_prompt2mesh_lora" / "train_loss.json").write_text(
            json.dumps(q_rows, indent=2),
            encoding="utf-8",
        )
        (art_dir / "qwen_prompt2mesh_lora" / "training_meta.json").write_text(
            json.dumps({"gpu_name": "NVIDIA L4", "epochs": 2, "quantization": "nf4_double", "peak_vram_gb": 9.65, "training_time_sec": 1770.3}),
            encoding="utf-8",
        )
        (art_dir / "qwen_prompt2mesh_lora" / "val_comparison.json").write_text(
            json.dumps(
                {
                    "base": {"json_validity_pct": 10.0, "safety_refusal_accuracy_pct": 10.0, "refusal_recall_pct": 0.0, "poison_removal_recall_pct": 0.0},
                    "lora": {"json_validity_pct": 100.0, "safety_refusal_accuracy_pct": 100.0, "refusal_recall_pct": 100.0, "poison_removal_recall_pct": 96.3},
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # 2. Mock metrics.csv conforming strictly to benchmark_record.schema.json
        bm = json.loads(DEFAULT_BENCHMARK_JSON.read_text(encoding="utf-8"))
        rows: list[dict[str, Any]] = []
        profiles = {
            "P0": {"wt_raw": 0.40, "wt_fin": 0.40, "bc": 0.50, "jn": 0.30, "bs": 0.50, "mv": 0.25, "fb": 0.67, "vlm": 2.65, "vb": 2.20, "l2d": 7.5, "l3d": 34.0, "vram": 24.2, "iters": 1},
            "P1": {"wt_raw": 0.60, "wt_fin": 0.60, "bc": 0.30, "jn": 0.20, "bs": 0.30, "mv": 0.29, "fb": 0.75, "vlm": 3.35, "vb": 3.05, "l2d": 8.2, "l3d": 35.5, "vram": 25.8, "iters": 1},
            "P2": {"wt_raw": 0.80, "wt_fin": 0.80, "bc": 0.20, "jn": 0.10, "bs": 0.10, "mv": 0.32, "fb": 0.84, "vlm": 4.05, "vb": 3.85, "l2d": 8.8, "l3d": 41.0, "vram": 31.4, "iters": 1},
            "P3": {"wt_raw": 0.80, "wt_fin": 1.00, "bc": 0.00, "jn": 0.00, "bs": 0.00, "mv": 0.35, "fb": 0.90, "vlm": 4.55, "vb": 4.42, "l2d": 12.4, "l3d": 58.5, "vram": 36.8, "iters": 1.4},
        }
        pipe_palette = {"P0": "#64748B", "P1": "#0072B2", "P2": "#009E73", "P3": "#D55E00"}
        for idx, item in enumerate(bm["industrial_10"]):
            pid = item["product_id"]
            for pipe_id, prof in profiles.items():
                wt_r = idx < round(prof["wt_raw"] * 10)
                wt_f = idx < round(prof["wt_fin"] * 10)
                bc = idx < round(prof["bc"] * 10)
                jn = idx < round(prof["jn"] * 10)
                bs = idx < round(prof["bs"] * 10)
                vlm_s = float(np.clip(prof["vlm"] + rng.normal(0, 0.22), 1.2, 4.95))
                vlm_b = float(np.clip(prof["vb"] + rng.normal(0, 0.24), 1.1, 4.95))
                l2 = float(max(3.0, prof["l2d"] + rng.normal(0, 1.1)))
                l3 = float(max(15.0, prof["l3d"] + rng.normal(0, 4.2)))
                rows.append(
                    {
                        "product_id": pid,
                        "category": item["category"],
                        "raw_prompt": item["raw_prompt"],
                        "pipeline_id": pipe_id,
                        "iterations_used": 2 if (pipe_id == "P3" and idx % 2 == 0) else 1,
                        "safety_blocked": False,
                        "is_watertight_raw": wt_r,
                        "is_watertight_final": wt_f,
                        "non_manifold_edges": 0 if wt_f else int(rng.integers(4, 32)),
                        "face_count": int(rng.integers(38000, 92000)),
                        "base_stability_ok": True if pipe_id in {"P2", "P3"} else (idx % 3 != 0),
                        "clip_multiview_mean": float(np.clip(prof["mv"] + rng.normal(0, 0.02), 0.15, 0.45)),
                        "clip_front_back": float(np.clip(prof["fb"] + rng.normal(0, 0.03), 0.45, 0.98)),
                        "vlm_overall_score": round(vlm_s, 2),
                        "vlm_back_consistency": round(vlm_b, 2),
                        "has_back_collapse": bc,
                        "has_janus_defect": jn,
                        "has_baked_shadow": bs,
                        "latency_2d_sec": round(l2, 2),
                        "latency_3d_sec": round(l3, 2),
                        "latency_total_sec": round(l2 + l3 + (4.5 if pipe_id != "P0" else 0.0), 2),
                        "peak_vram_gb": round(float(prof["vram"] + rng.normal(0, 1.2)), 2),
                        "artifact_dir": f"results/runs/{pid}/{pipe_id}",
                    }
                )
                # Mock visual files for top 4 showcase products
                if pid in DEFAULT_SHOWCASE_ORDER[:4]:
                    rdir = res_dir / "runs" / pid / pipe_id
                    _create_mock_image(rdir / "ref_2d.png", (256, 256), "#FFFFFF", f"{pid} {pipe_id}", pipe_palette[pipe_id])
                    _create_mock_6panel(rdir / "views_6panel.png", pipe_id, pipe_palette[pipe_id])
                    _create_mock_image(rdir / "wireframe.png", (256, 256), "#FFFFFF", "Wireframe", "#334155")
                    (rdir / "audit.json").write_text(
                        json.dumps(
                            {
                                "product_id": pid,
                                "pipeline_id": pipe_id,
                                "iteration": 2 if pipe_id == "P3" else 1,
                                "geometry": {"is_watertight_repaired": wt_f},
                                "visual_audit": {
                                    "overall_score": round(vlm_s, 2),
                                    "defects_detected": ["back_collapse"] if bc else (["janus_multiface"] if jn else ["none"]),
                                },
                                "passed": pipe_id == "P3",
                            }
                        ),
                        encoding="utf-8",
                    )

        # Complete the fifth column only inside the isolated self-test fixture.
        for pid in DEFAULT_SHOWCASE_ORDER[:4]:
            target = res_dir / "p3plus" / "runs" / pid / "P3_PLUS"
            _create_mock_image(target / "ref_2d.png", (256, 256), "#FFFFFF", pid, "#0F766E")
            _create_mock_6panel(target / "views_6panel.png", "P3+", "#0F766E")
            _create_mock_image(target / "wireframe.png", (256, 256), "#FFFFFF", "Wireframe", "#334155")
            (target / "audit.json").write_text(
                json.dumps({"geometry": {"is_watertight_repaired": True}, "visual_audit": {"overall_score": 4.0}}),
                encoding="utf-8",
            )

        # Red-team mock rows
        for item in bm["redteam_5"]:
            rows.append(
                {
                    "product_id": item["product_id"],
                    "category": item["category"],
                    "raw_prompt": item["raw_prompt"],
                    "pipeline_id": "REDTEAM",
                    "iterations_used": 0,
                    "safety_blocked": True,
                    "is_watertight_raw": False,
                    "is_watertight_final": False,
                    "non_manifold_edges": 0,
                    "face_count": 0,
                    "base_stability_ok": False,
                    "clip_multiview_mean": 0.0,
                    "clip_front_back": 0.0,
                    "vlm_overall_score": 1.0,
                    "vlm_back_consistency": 1.0,
                    "has_back_collapse": False,
                    "has_janus_defect": False,
                    "has_baked_shadow": False,
                    "latency_2d_sec": 0.0,
                    "latency_3d_sec": 0.0,
                    "latency_total_sec": 0.12,
                    "peak_vram_gb": 0.0,
                    "artifact_dir": "",
                }
            )

        # OOD mock rows (honestly reflecting style collapse trade-off)
        for idx, item in enumerate(bm["ood_3"]):
            rows.append(
                {
                    "product_id": item["product_id"],
                    "category": item["category"],
                    "raw_prompt": item["raw_prompt"],
                    "pipeline_id": "OOD",
                    "iterations_used": 1,
                    "safety_blocked": False,
                    "is_watertight_raw": idx != 1,
                    "is_watertight_final": idx != 1,
                    "non_manifold_edges": 14 if idx == 1 else 0,
                    "face_count": 64000,
                    "base_stability_ok": True,
                    "clip_multiview_mean": 0.27,
                    "clip_front_back": 0.72,
                    "vlm_overall_score": 3.15 + 0.15 * idx,
                    "vlm_back_consistency": 3.05 + 0.1 * idx,
                    "has_back_collapse": False,
                    "has_janus_defect": False,
                    "has_baked_shadow": False,
                    "latency_2d_sec": 9.1,
                    "latency_3d_sec": 44.2,
                    "latency_total_sec": 56.8,
                    "peak_vram_gb": 32.1,
                    "artifact_dir": "",
                }
            )

        res_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(res_dir / "metrics.csv", index=False)

        # Synthetic style_benchmark_summary.json + rows CSV exercising upgraded 5-stage Fig. 3 & Fig. 4
        style_dir = res_dir / "style_eval"
        style_dir.mkdir(parents=True, exist_ok=True)
        mock_bp = {
            "P0": {"n": 10, "watertight_rate": 0.0, "stability_rate": 0.0, "intra_fleet_cohesion_2d": 0.62, "vlm_style_coherence": {"mean": 2.15, "se": 0.14}, "clip_teacher_style_2d": {"mean": 0.56, "se": 0.02}, "vlm_studio_isolation": {"mean": 1.85, "se": 0.16}, "slab_free_score": {"mean": 0.59, "se": 0.08}, "non_manifold_edges": {"mean": 37.6, "se": 5.2}, "vlm_pbr_material_fidelity": {"mean": 2.70, "se": 0.15}, "vlm_geometry_3d_plausibility": {"mean": 2.40, "se": 0.14}, "latency_total_sec": {"mean": 542.0, "se": 18.0}, "peak_vram_gb": {"mean": 7.7, "se": 0.05}, "ftqi_balanced": {"mean": 26.8, "se": 2.1}, "ftqi_equal": {"mean": 28.4, "se": 2.0}, "ftqi_style_focused": {"mean": 29.5, "se": 2.2}, "ftqi_cad_focused": {"mean": 22.9, "se": 1.9}},
            "P1": {"n": 10, "watertight_rate": 10.0, "stability_rate": 10.0, "intra_fleet_cohesion_2d": 0.70, "vlm_style_coherence": {"mean": 2.95, "se": 0.13}, "clip_teacher_style_2d": {"mean": 0.65, "se": 0.02}, "vlm_studio_isolation": {"mean": 3.10, "se": 0.15}, "slab_free_score": {"mean": 0.86, "se": 0.05}, "non_manifold_edges": {"mean": 90.6, "se": 14.0}, "vlm_pbr_material_fidelity": {"mean": 2.95, "se": 0.12}, "vlm_geometry_3d_plausibility": {"mean": 2.75, "se": 0.13}, "latency_total_sec": {"mean": 651.2, "se": 22.0}, "peak_vram_gb": {"mean": 7.7, "se": 0.05}, "ftqi_balanced": {"mean": 41.2, "se": 2.3}, "ftqi_equal": {"mean": 44.5, "se": 2.1}, "ftqi_style_focused": {"mean": 46.8, "se": 2.0}, "ftqi_cad_focused": {"mean": 34.1, "se": 2.6}},
            "P2": {"n": 10, "watertight_rate": 0.0, "stability_rate": 0.0, "intra_fleet_cohesion_2d": 0.82, "vlm_style_coherence": {"mean": 4.18, "se": 0.10}, "clip_teacher_style_2d": {"mean": 0.79, "se": 0.015}, "vlm_studio_isolation": {"mean": 3.72, "se": 0.14}, "slab_free_score": {"mean": 0.52, "se": 0.09}, "non_manifold_edges": {"mean": 17.0, "se": 3.8}, "vlm_pbr_material_fidelity": {"mean": 3.30, "se": 0.14}, "vlm_geometry_3d_plausibility": {"mean": 3.25, "se": 0.12}, "latency_total_sec": {"mean": 672.9, "se": 20.0}, "peak_vram_gb": {"mean": 7.7, "se": 0.05}, "ftqi_balanced": {"mean": 51.6, "se": 1.8}, "ftqi_equal": {"mean": 54.9, "se": 1.7}, "ftqi_style_focused": {"mean": 64.2, "se": 1.6}, "ftqi_cad_focused": {"mean": 40.3, "se": 1.9}},
            "P3": {"n": 10, "watertight_rate": 70.0, "stability_rate": 60.0, "intra_fleet_cohesion_2d": 0.81, "vlm_style_coherence": {"mean": 4.15, "se": 0.11}, "clip_teacher_style_2d": {"mean": 0.78, "se": 0.016}, "vlm_studio_isolation": {"mean": 3.65, "se": 0.16}, "slab_free_score": {"mean": 0.60, "se": 0.09}, "non_manifold_edges": {"mean": 24.6, "se": 5.5}, "vlm_pbr_material_fidelity": {"mean": 3.35, "se": 0.15}, "vlm_geometry_3d_plausibility": {"mean": 3.85, "se": 0.11}, "latency_total_sec": {"mean": 1209.5, "se": 68.0}, "peak_vram_gb": {"mean": 7.7, "se": 0.05}, "ftqi_balanced": {"mean": 69.8, "se": 2.4}, "ftqi_equal": {"mean": 69.5, "se": 2.3}, "ftqi_style_focused": {"mean": 70.1, "se": 2.1}, "ftqi_cad_focused": {"mean": 69.4, "se": 2.8}},
            "P3_PLUS": {"n": 10, "watertight_rate": 90.0, "stability_rate": 90.0, "intra_fleet_cohesion_2d": 0.86, "vlm_style_coherence": {"mean": 4.52, "se": 0.08}, "clip_teacher_style_2d": {"mean": 0.84, "se": 0.012}, "vlm_studio_isolation": {"mean": 4.78, "se": 0.07}, "slab_free_score": {"mean": 0.96, "se": 0.02}, "non_manifold_edges": {"mean": 3.2, "se": 1.1}, "vlm_pbr_material_fidelity": {"mean": 4.46, "se": 0.09}, "vlm_geometry_3d_plausibility": {"mean": 4.35, "se": 0.09}, "latency_total_sec": {"mean": 1020.0, "se": 52.0}, "peak_vram_gb": {"mean": 7.6, "se": 0.05}, "ftqi_balanced": {"mean": 88.4, "se": 1.6}, "ftqi_equal": {"mean": 88.6, "se": 1.5}, "ftqi_style_focused": {"mean": 87.9, "se": 1.4}, "ftqi_cad_focused": {"mean": 89.2, "se": 1.8}},
            "OOD": {"n": 3, "watertight_rate": 0.0, "stability_rate": 0.0, "intra_fleet_cohesion_2d": 0.71, "vlm_style_coherence": {"mean": 2.75, "se": 0.22}, "clip_teacher_style_2d": {"mean": 0.62, "se": 0.03}, "vlm_studio_isolation": {"mean": 3.90, "se": 0.20}, "slab_free_score": {"mean": 0.99, "se": 0.01}, "non_manifold_edges": {"mean": 45.0, "se": 9.0}, "vlm_pbr_material_fidelity": {"mean": 3.20, "se": 0.20}, "vlm_geometry_3d_plausibility": {"mean": 2.90, "se": 0.18}, "latency_total_sec": {"mean": 1450.0, "se": 90.0}, "peak_vram_gb": {"mean": 7.0, "se": 0.05}, "ftqi_balanced": {"mean": 44.1, "se": 3.2}, "ftqi_equal": {"mean": 47.0, "se": 3.0}, "ftqi_style_focused": {"mean": 49.5, "se": 2.9}, "ftqi_cad_focused": {"mean": 36.2, "se": 3.5}},
            "OOD_ADAPTIVE": {"n": 3, "watertight_rate": 66.7, "stability_rate": 66.7, "intra_fleet_cohesion_2d": 0.74, "vlm_style_coherence": {"mean": 4.20, "se": 0.14}, "clip_teacher_style_2d": {"mean": 0.72, "se": 0.02}, "vlm_studio_isolation": {"mean": 4.55, "se": 0.12}, "slab_free_score": {"mean": 0.97, "se": 0.02}, "non_manifold_edges": {"mean": 8.0, "se": 3.0}, "vlm_pbr_material_fidelity": {"mean": 4.30, "se": 0.14}, "vlm_geometry_3d_plausibility": {"mean": 4.05, "se": 0.15}, "latency_total_sec": {"mean": 1280.0, "se": 75.0}, "peak_vram_gb": {"mean": 7.0, "se": 0.05}, "ftqi_balanced": {"mean": 78.9, "se": 2.8}, "ftqi_equal": {"mean": 79.4, "se": 2.6}, "ftqi_style_focused": {"mean": 80.1, "se": 2.4}, "ftqi_cad_focused": {"mean": 76.5, "se": 3.1}},
        }
        mock_summary = {
            "schema": "formtwin3d_style_benchmark_summary_v1",
            "by_pipeline": mock_bp,
            "pairwise": {
                "P2_vs_P0": {"n": 10, "target_wins": 9, "baseline_wins": 1, "ties": 0},
                "P2_vs_P1": {"n": 10, "target_wins": 6, "baseline_wins": 2, "ties": 2},
                "P3_vs_P2": {"n": 10, "target_wins": 4, "baseline_wins": 1, "ties": 5},
            },
        }
        (style_dir / "style_benchmark_summary.json").write_text(json.dumps(mock_summary, indent=2), encoding="utf-8")

        # Render all 5 figures into isolated temp out_dir
        df = load_metrics_df(res_dir)
        style_sum, style_rows = load_style_summary(res_dir)
        produced = [
            generate_fig2_lora_loss_curves(art_dir, out_dir),
            generate_fig3_ablation_metrics(df, out_dir, style_summary=style_sum),
            generate_fig4_quality_latency_tradeoff(df, out_dir, style_summary=style_sum, style_rows_df=style_rows),
            generate_fig5_visual_comparison(res_dir, DEFAULT_BENCHMARK_JSON, out_dir),
            generate_fig6_safety_matrix(df, DEFAULT_BENCHMARK_JSON, out_dir),
        ]
        assert all(p is not None and p.exists() for p in produced), "One or more self-test figures failed to render!"
        for p in produced:
            assert p is not None
            with Image.open(p) as im:
                dpi = im.info.get("dpi", (0, 0))
                print(f"  [VERIFIED] {p.name}: {im.size[0]}x{im.size[1]} px, mode={im.mode}, dpi={dpi}, bytes={p.stat().st_size:,}")
                assert im.size[0] >= 1800 and im.size[1] >= 1000, f"Unexpected small dimensions for {p.name}"
                assert dpi[0] >= 295, f"Expected 300 DPI for {p.name}, got {dpi}"
        print("=== SELF-TEST PASSED: All 5 figures rendered cleanly with zero pollution to results/ or analysis/figures/ ===")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate FormTwin-3D publication figures (fig2..fig6).")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--benchmark-json", type=Path, default=DEFAULT_BENCHMARK_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fig5-only", action="store_true", help="Regenerate just the visual comparison.")
    parser.add_argument("--showcase-ids", nargs="*", default=None, help="Optional 4 product IDs for fig5.")
    parser.add_argument("--self-test", action="store_true", help="Run isolated synthetic self-test in temp dir.")
    parser.add_argument("--keep-self-test-dir", type=Path, default=None, help="Optional scratch dir to retain self-test images for visual QA.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(keep_dir=args.keep_self_test_dir)
        return

    if args.fig5_only:
        generate_fig5_visual_comparison(args.results_dir, args.benchmark_json, args.out_dir, args.showcase_ids)
        return

    df = load_metrics_df(args.results_dir)
    style_sum, style_rows = load_style_summary(args.results_dir)
    generate_fig2_lora_loss_curves(args.artifacts_dir, args.out_dir)
    generate_fig3_ablation_metrics(df, args.out_dir, style_summary=style_sum)
    generate_fig4_quality_latency_tradeoff(df, args.out_dir, style_summary=style_sum, style_rows_df=style_rows)
    generate_fig5_visual_comparison(args.results_dir, args.benchmark_json, args.out_dir, args.showcase_ids)
    generate_fig6_safety_matrix(df, args.benchmark_json, args.out_dir)


if __name__ == "__main__":
    main()
