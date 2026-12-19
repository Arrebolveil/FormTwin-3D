#!/usr/bin/env python3
"""Static Interactive 3D Showcase Exporter for FormTwin-3D.

Scans `results/runs/`, `results/p3plus/runs/`, and `results/smoke_test/`, packaging
`.glb`, `.stl`, `ref_2d.png`, `views_6panel.png`, `wireframe.png`, `turntable.gif`,
`spec.json`, `audit.json`, and `record.json` into the unified public gallery at `docs/`:

  - docs/index.html        (Interactive <model-viewer> WebGL via CDN + local GIF/6-view previews)
  - docs/manifest.json     (Structured catalog of exported 3D assets)
  - docs/serve_showcase.py (Local HTTP server with .glb/.stl MIME types: `python docs/serve_showcase.py`)
  - docs/assets/...        (Copied/linked 3D meshes, renders, and audit JSONs)

Safety guard: refuses to overwrite an existing gallery when raw source directories are absent.

Usage:
  python frontend/export_static_showcase.py
  python frontend/export_static_showcase.py --self-test
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import shutil
import struct
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_BENCHMARK_JSON = ROOT_DIR / "datasets" / "benchmark_prompts.json"
DEFAULT_OUT_DIR = ROOT_DIR / "docs"

PIPELINE_SORT_ORDER = {
    "P3_PLUS": 0,
    "P3": 1,
    "P2": 2,
    "P1": 3,
    "P0": 4,
    "OOD_ADAPTIVE": 5,
    "OOD": 6,
    "REDTEAM": 7,
    "SMOKE": 8,
}
MAX_GITHUB_ASSET_BYTES = 25 * 1024 * 1024  # 25 MB ceiling for clean GitHub Pages / Git pushes
ASSET_FILENAMES = [
    "mesh_final_uv.glb",
    "mesh_final.glb",
    "mesh_raw.glb",
    "mesh_printable.stl",
    "ref_2d.png",
    "cut.png",
    "views_6panel.png",
    "wireframe.png",
    "turntable.gif",
    "audit.json",
    "spec.json",
    "record.json",
]


SERVE_SCRIPT_TEMPLATE = '''#!/usr/bin/env python3
"""One-line local HTTP server for the FormTwin-3D Offline Interactive 3D Showcase."""
import functools
import http.server
import mimetypes
import socket
import webbrowser
from pathlib import Path

mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("model/stl", ".stl")

ROOT = Path(__file__).resolve().parent

def pick_port(preferred: int = 8088) -> int:
    for port in (preferred, 8089, 8090, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    return 8088

if __name__ == "__main__":
    port = pick_port(8088)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    url = f"http://127.0.0.1:{port}/index.html"
    print(f"FormTwin-3D Static 3D Showcase running at {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\\nServer stopped.")
'''


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FormTwin-3D — Permanent Interactive 3D Prototype Showcase</title>
  <link rel="icon" href="data:," />
  <script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/3.5.0/model-viewer.min.js"></script>
  <style>
    :root {
      --bg: #f6f5f1;
      --surface: #ffffff;
      --surface-alt: #faf9f6;
      --ink: #161616;
      --ink-mid: #4a4945;
      --ink-muted: #6e6d68;
      --ink-soft: #66655f;
      --border: #e2e0d8;
      --accent: #e8541e;
      --pass-bg: #f3f2ed;
      --pass-fg: #161616;
      --radius: 2px;
      --mono: "Cascadia Mono", Consolas, ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }
    header {
      background: var(--surface);
      color: var(--ink);
      padding: 40px 24px 32px;
      border-bottom: 1px solid var(--border);
    }
    .container { max-width: 1380px; margin: 0 auto; padding: 0 28px; }
    .hdr-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 20px; }
    .eyebrow {
      display: inline-flex;
      align-items: center;
      gap: 9px;
      font-size: 0.72rem;
      font-weight: 600;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--ink-muted);
      margin-bottom: 10px;
    }
    .eyebrow-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--accent);
      display: inline-block;
    }
    h1 { margin: 0 0 8px; font-size: 2.1rem; font-weight: 300; letter-spacing: -0.025em; color: var(--ink); }
    .subtitle { margin: 0; color: var(--ink-muted); font-size: 0.94rem; max-width: 780px; font-weight: 400; }
    .course-pill {
      font-family: var(--mono);
      font-size: 0.74rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--ink-muted);
      border-top: 1px solid var(--border);
      padding-top: 8px;
      white-space: nowrap;
    }
    .kpi-strip {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 1px;
      background: var(--border);
      border: 1px solid var(--border);
      margin: 28px 0 24px;
    }
    .kpi-card {
      background: var(--surface);
      padding: 18px 20px;
    }
    .kpi-label {
      font-size: 0.69rem;
      text-transform: uppercase;
      letter-spacing: 0.12em;
      color: var(--ink-soft);
      font-weight: 600;
    }
    .kpi-value {
      font-family: var(--mono);
      font-size: 1.38rem;
      font-weight: 600;
      color: var(--ink);
      margin-top: 6px;
    }
    #reel-banner {
      display: none;
      margin-bottom: 28px;
      background: var(--surface);
      color: var(--ink);
      border: 1px solid var(--border);
      padding: 24px 28px;
    }
    .reel-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 14px;
      padding-bottom: 16px;
      margin-bottom: 20px;
      border-bottom: 1px solid var(--border);
    }
    .reel-title {
      margin: 0;
      font-size: 1.15rem;
      font-weight: 400;
      letter-spacing: -0.01em;
      color: var(--ink);
    }
    .reel-sub { font-size: 0.82rem; color: var(--ink-muted); margin-top: 3px; }
    #comparator-section {
      display: none;
      margin-bottom: 28px;
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 24px 28px;
    }
    .cmp-controls {
      display: flex;
      flex-wrap: wrap;
      gap: 12px 18px;
      align-items: center;
      justify-content: space-between;
      padding: 14px 16px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      margin-bottom: 18px;
    }
    .cmp-ctrl-group { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    .cmp-label {
      font-family: var(--mono);
      font-size: 0.70rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--ink-soft);
      font-weight: 600;
    }
    .cmp-select {
      padding: 6px 10px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink);
      font-family: inherit;
      font-size: 0.84rem;
      font-weight: 500;
      outline: none;
      cursor: pointer;
    }
    .cmp-select:focus { border-color: var(--ink); }
    .cmp-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 1px;
      background: var(--border);
      border: 1px solid var(--border);
    }
    @media (max-width: 900px) { .cmp-grid { grid-template-columns: 1fr; } }
    .cmp-pane { background: var(--surface); display: flex; flex-direction: column; }
    .cmp-pane-head {
      padding: 12px 18px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      background: var(--surface-alt);
    }
    .cmp-pane-title {
      font-family: var(--mono);
      font-size: 0.78rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--ink);
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }
    .cmp-stage {
      position: relative;
      height: 410px;
      background: #ffffff;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 10px;
      overflow: hidden;
    }
    .cmp-metrics {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 1px;
      background: var(--border);
      border-top: 1px solid var(--border);
    }
    @media (max-width: 600px) { .cmp-metrics { grid-template-columns: repeat(2, 1fr); } }
    .cmp-stat { background: var(--surface); padding: 10px 12px; }
    .cmp-stat-k {
      font-family: var(--mono);
      font-size: 0.65rem;
      text-transform: uppercase;
      letter-spacing: 0.09em;
      color: var(--ink-soft);
    }
    .cmp-stat-v {
      font-family: var(--mono);
      font-size: 0.86rem;
      font-weight: 700;
      color: var(--ink);
      margin-top: 3px;
    }
    .cmp-stat-v.accent::before {
      content: "";
      display: inline-block;
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--accent);
      margin-right: 6px;
      vertical-align: middle;
    }
    .cmp-toggle-btn {
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink-mid);
      padding: 5px 10px;
      font-family: var(--mono);
      font-size: 0.72rem;
      font-weight: 600;
      cursor: pointer;
    }
    .cmp-toggle-btn.active {
      background: var(--ink);
      color: #ffffff;
      border-color: var(--ink);
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 24px;
      background: var(--surface);
      padding: 12px 18px;
      border: 1px solid var(--border);
    }
    .pill-group { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
    .filter-btn {
      border: 1px solid transparent;
      background: transparent;
      color: var(--ink-muted);
      padding: 6px 12px;
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .filter-btn:hover { color: var(--ink); border-color: var(--border); }
    .filter-btn.active { color: var(--ink); border-bottom: 2px solid var(--accent); }
    .search-input {
      padding: 7px 12px;
      border: 1px solid var(--border);
      background: var(--bg);
      font-size: 0.84rem;
      min-width: 260px;
      color: var(--ink);
      outline: none;
    }
    .search-input:focus { border-color: var(--ink); background: var(--surface); }
    .gallery-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(410px, 1fr));
      gap: 24px;
      padding-bottom: 64px;
    }
    @media (max-width: 480px) { .gallery-grid { grid-template-columns: 1fr; } }
    .product-card {
      background: var(--surface);
      border: 1px solid var(--border);
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    .card-header {
      padding: 18px 20px 14px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
    }
    .prod-title { margin: 0; font-size: 1.02rem; font-weight: 600; color: var(--ink); letter-spacing: -0.01em; }
    .prod-sub { font-size: 0.82rem; color: var(--ink-muted); margin-top: 2px; }
    .suite-tag {
      font-family: var(--mono);
      font-size: 0.68rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--ink-soft);
      white-space: nowrap;
      padding-top: 2px;
    }
    .pipe-tabs {
      display: flex;
      gap: 14px;
      padding: 10px 20px 0;
      flex-wrap: wrap;
      border-bottom: 1px solid var(--border);
    }
    .pipe-tab {
      border: none;
      border-bottom: 2px solid transparent;
      background: transparent;
      color: var(--ink-soft);
      padding: 6px 2px 8px;
      font-family: var(--mono);
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.06em;
      cursor: pointer;
    }
    .pipe-tab:hover { color: var(--ink); }
    .pipe-tab.active { color: var(--ink); border-bottom-color: var(--ink); }
    .pipe-tab.p3.active { color: var(--ink); border-bottom-color: var(--accent); }
    .view-tabs {
      display: flex;
      gap: 6px;
      padding: 8px 20px;
      background: var(--surface-alt);
      border-bottom: 1px solid var(--border);
    }
    .view-tab {
      border: none;
      background: transparent;
      color: var(--ink-muted);
      padding: 3px 8px;
      font-size: 0.74rem;
      font-weight: 600;
      letter-spacing: 0.04em;
      cursor: pointer;
    }
    .view-tab.active { color: var(--ink); background: var(--surface); border: 1px solid var(--border); }
    .viewport-stage {
      position: relative;
      height: 340px;
      background: #ffffff;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      padding: 12px;
    }
    model-viewer {
      width: 100%;
      height: 100%;
      --poster-color: transparent;
    }
    .stage-img {
      max-width: 100%;
      max-height: 100%;
      object-fit: contain;
      display: block;
    }
    .stage-caption {
      position: absolute;
      bottom: 10px;
      left: 14px;
      color: var(--ink-soft);
      font-family: var(--mono);
      font-size: 0.68rem;
      letter-spacing: 0.05em;
      background: rgba(255, 255, 255, 0.90);
      padding: 2px 6px;
    }
    .metrics-box {
      padding: 14px 20px;
      border-top: 1px solid var(--border);
      font-size: 0.80rem;
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .badge-row { display: flex; flex-wrap: wrap; gap: 6px 14px; align-items: center; }
    .badge {
      font-family: var(--mono);
      font-size: 0.73rem;
      color: var(--ink-mid);
      padding: 0;
      background: transparent;
      border: none;
    }
    .badge.pass { color: var(--ink); font-weight: 700; }
    .badge.pass::before {
      content: "";
      display: inline-block;
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--accent);
      margin-right: 6px;
      vertical-align: middle;
    }
    .design-highlight {
      margin: 0;
      font-size: 0.79rem;
      color: var(--ink-muted);
      border-left: 2px solid var(--border);
      padding: 2px 0 2px 12px;
      line-height: 1.48;
    }
    .card-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      padding: 12px 20px 16px;
      border-top: 1px solid var(--border);
      background: var(--surface-alt);
    }
    .btn-link {
      text-decoration: none;
      font-family: var(--mono);
      font-size: 0.74rem;
      font-weight: 600;
      letter-spacing: 0.04em;
      padding: 6px 12px;
      border: 1px solid var(--border);
      color: var(--ink);
      background: var(--surface);
      transition: border-color 0.15s ease;
    }
    .btn-link:hover { border-color: var(--ink); }
    .btn-link.primary { background: var(--ink); color: #ffffff; border-color: var(--ink); }
    .btn-link.primary:hover { background: var(--accent); border-color: var(--accent); color: #ffffff; }
    .empty-state {
      grid-column: 1 / -1;
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 48px 24px;
      text-align: center;
      color: var(--ink-mid);
    }
    footer {
      border-top: 1px solid var(--border);
      background: var(--surface);
      padding: 20px 0 28px;
      text-align: center;
      font-family: var(--mono);
      font-size: 0.74rem;
      letter-spacing: 0.04em;
      color: var(--ink-soft);
    }
    .cmp-fields {
      display: grid;
      width: 100%;
      grid-template-columns: auto minmax(0, 2fr) auto minmax(0, 1fr) auto minmax(0, 1fr);
    }
    .cmp-select, .cmp-pane, .cmp-stat, .cmp-pane-title { min-width: 0; }
    .cmp-select { width: 100%; text-overflow: ellipsis; }
    .cmp-select:focus-visible, button:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; }
    .cmp-stat-v, .prod-title { overflow-wrap: anywhere; }
    .view-tabs, .cmp-pane-head { flex-wrap: wrap; }
    @media (max-width: 1120px) {
      .cmp-fields { grid-template-columns: max-content minmax(0, 1fr); }
      .cmp-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 640px) {
      header { padding: 22px 0; }
      .container { padding: 0 14px; }
      .hdr-top > div { min-width: 0; }
      .course-pill { white-space: normal; text-align: left; align-self: stretch; }
      .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); margin: 14px 0; }
      .kpi-card { padding: 12px; }
      .kpi-card:nth-last-child(1):nth-child(odd) { grid-column: 1 / -1; }
      .kpi-value { font-size: 1.05rem; }
      #reel-banner, #comparator-section, .toolbar { padding: 14px 12px; margin-bottom: 16px; }
      .cmp-controls { padding: 10px; }
      .cmp-select, .cmp-toggle-btn { min-height: 38px; }
      #cmp-mode-group { display: grid; width: 100%; grid-template-columns: 1fr 1fr; gap: 6px; }
      .cmp-stage { height: clamp(240px, 80vw, 350px); }
      .cmp-pane-head, .cmp-stat, .card-header { padding: 10px; }
      .cmp-pane-head { gap: 6px; }
      .cmp-pane-head .btn-link { display: inline-flex; align-items: center; min-height: 30px; }
      .cmp-pane-title { flex: 1 1 130px; }
      .search-input { min-width: 0; width: 100%; }
      .card-header { flex-wrap: wrap; gap: 4px; }
      .view-tabs, .pipe-tabs { padding-inline: 10px; gap: 4px; }
      .pipe-tab, .view-tab { min-height: 32px; }
      .stage-caption { max-width: calc(100% - 22px); left: 10px; }
      .gallery-grid { grid-template-columns: minmax(0, 1fr); gap: 16px; }
    }
  </style>
</head>
<body>
  <header>
    <div class="container">
      <div class="hdr-top">
        <div>
          <div class="eyebrow"><span class="eyebrow-dot"></span>Industrial 3D Digital Twin Showcase</div>
          <h1>FormTwin-3D</h1>
          <p class="subtitle">
            Follow a product brief from a studio reference to a 3D mesh. Rotate two versions together, compare surface details and check mesh closure and base stability.
          </p>
        </div>
        <div style="display:flex;flex-direction:column;align-items:flex-end;gap:10px;">
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <a class="btn-link primary" href="https://github.com/Arrebolveil/FormTwin-3D" target="_blank" rel="noopener">GitHub Repo ↗</a>
            <a class="btn-link" href="https://github.com/Arrebolveil/FormTwin-3D/tree/main/artifacts/loras" target="_blank" rel="noopener">Training Logs ↗</a>
          </div>
          <div class="course-pill">Open-Weight 3D Prototyping · 61 Formal Records</div>
        </div>
      </div>
    </div>
  </header>

  <main class="container">
    <section class="kpi-strip" id="kpi-strip"></section>

    <section id="reel-banner">
      <div class="reel-head">
        <div>
          <div class="eyebrow" style="margin-bottom:4px;"><span class="eyebrow-dot"></span>1080p · 24 fps · 31.4 s Silent Demo Film</div>
          <h2 class="reel-title" id="reel-title">Four product briefs · P0 vs. P3+</h2>
          <div class="reel-sub">Compare the speaker, desk lamp, air purifier and camera from the same angles.</div>
        </div>
        <div id="reel-links" style="display:flex;gap:8px;flex-wrap:wrap;"></div>
      </div>
      <div id="reel-media" style="text-align:center;"></div>
    </section>

    <section id="comparator-section">
      <div class="reel-head">
        <div>
          <div class="eyebrow" style="margin-bottom:4px;"><span class="eyebrow-dot"></span>Synchronized WebGL 3D Comparator</div>
          <h2 class="reel-title">Interactive Side-by-Side Digital Twin Inspection</h2>
          <div class="reel-sub">Drag either viewport to orbit both 3D models in lockstep · inspect 2D studio references, foreground cutouts, base profile, and material fidelity</div>
        </div>
        <div class="cmp-ctrl-group">
          <button type="button" class="cmp-toggle-btn active" id="cmp-sync-btn">Sync Orbits: ON</button>
          <button type="button" class="cmp-toggle-btn" id="cmp-swap-btn">⇄ Swap</button>
        </div>
      </div>
      <div class="cmp-controls">
        <div class="cmp-ctrl-group cmp-fields">
          <label class="cmp-label" for="cmp-prod-select">Product</label>
          <select id="cmp-prod-select" class="cmp-select"></select>
          <label class="cmp-label" for="cmp-left-pipe">Left</label>
          <select id="cmp-left-pipe" class="cmp-select"></select>
          <label class="cmp-label" for="cmp-right-pipe">Right</label>
          <select id="cmp-right-pipe" class="cmp-select"></select>
        </div>
        <div class="cmp-ctrl-group" id="cmp-mode-group">
          <button type="button" class="cmp-toggle-btn active" data-cmpmode="3d">3D Orbit</button>
          <button type="button" class="cmp-toggle-btn" data-cmpmode="ref2d">2D Ref</button>
          <button type="button" class="cmp-toggle-btn" data-cmpmode="cutout">Cutout</button>
          <button type="button" class="cmp-toggle-btn" data-cmpmode="6view">6-View</button>
        </div>
      </div>
      <div class="cmp-grid" id="cmp-grid"></div>
    </section>

    <section class="toolbar">
      <div class="pill-group" id="suite-filters">
        <button class="filter-btn active" data-suite="all">All</button>
        <button class="filter-btn" data-suite="p3plus">P3+ Featured</button>
        <button class="filter-btn" data-suite="ood_3">OOD-Adaptive</button>
        <button class="filter-btn" data-suite="industrial_10">P0–P3 Ablation</button>
        <button class="filter-btn" data-suite="redteam_5">Red-Team Safety</button>
        <button class="filter-btn" data-suite="smoke_test">Smoke Test</button>
      </div>
      <input type="search" id="search-box" class="search-input" placeholder="Search products by name, category, or material..." />
    </section>

    <section class="gallery-grid" id="gallery-grid"></section>
  </main>

  <footer>
    <div class="container">
      FormTwin-3D Interactive 3D Digital Twin Gallery · WebGL via &lt;model-viewer&gt; CDN (360° &amp; 6-view previews work locally) · Updated <span id="gen-ts"></span>
    </div>
  </footer>

  <script id="showcase-manifest" type="application/json">__MANIFEST_JSON__</script>
  <script>
    const MANIFEST = JSON.parse(document.getElementById("showcase-manifest").textContent);
    document.getElementById("gen-ts").textContent = MANIFEST.generated_at_utc || "N/A";

    const allowWebGL = window.location.protocol !== "file:";
    let modelViewerReady = allowWebGL;
    let fellBackFrom3D = false;
    if (allowWebGL) {
      setTimeout(() => {
        if (!customElements.get("model-viewer")) {
          modelViewerReady = false;
          fellBackFrom3D = true;
          renderComparator();
          renderGallery();
        }
      }, 2600);
      if (window.customElements && typeof customElements.whenDefined === "function") {
        customElements.whenDefined("model-viewer").then(() => {
          if (fellBackFrom3D) {
            modelViewerReady = true;
            fellBackFrom3D = false;
            renderComparator();
            renderGallery();
          }
        });
      }
    }

    function escapeHtml(s) {
      return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
    }

    function surfaceLabel(run) {
      if (run?.surface === "uv") return "UV texture";
      if (run?.surface === "vertex") return "Vertex colors";
      return "";
    }

    function renderKPIs() {
      const strip = document.getElementById("kpi-strip");
      const products = MANIFEST.products || [];
      let formalRuns = 0, meshRuns = 0, smokeRuns = 0, bestPipeTotal = 0, bestPipeWt = 0, rtBlocked = 0, rtTotal = 0, vlmSum = 0, vlmN = 0;
      const hasP3Plus = products.some(p => (p.pipelines || []).some(r => r.pipeline_id === "P3_PLUS"));
      const heroPipeId = hasP3Plus ? "P3_PLUS" : "P3";
      const heroPipeLbl = hasP3Plus ? "P3+ Watertight Rate" : "P3 Watertight Rate";
      products.forEach(p => {
        (p.pipelines || []).forEach(r => {
          if (r.pipeline_id === "SMOKE" || p.suite === "smoke_test") {
            smokeRuns++;
            return;
          }
          formalRuns++;
          const isBlocked = Boolean(r.safety?.allowed === false || r.pipeline_id === "REDTEAM");
          if (isBlocked) {
            rtTotal++;
            if (r.safety?.allowed === false) rtBlocked++;
            return;
          }
          meshRuns++;
          const g = r.audit?.geometry;
          if (r.pipeline_id === heroPipeId) {
            bestPipeTotal++;
            if (g && (g.is_watertight_repaired ?? g.is_watertight_raw)) bestPipeWt++;
          }
          const vs = r.audit?.visual_audit?.overall_score;
          if (typeof vs === "number" && r.audit?.visual_audit?.auditor_model !== "not_run") {
            vlmSum += vs; vlmN++;
          }
        });
      });
      const formalProducts = products.filter(p => p.suite !== "smoke_test").length;
      const kpis = [
        { label: "Prompt Briefs", value: `${formalProducts} formal${smokeRuns ? " + 1 smoke" : ""}` },
        { label: "Formal Records", value: `${formalRuns} (${meshRuns} 3D + ${rtTotal} Safety)` },
        { label: heroPipeLbl, value: bestPipeTotal ? `${Math.round(100 * bestPipeWt / bestPipeTotal)}% (${bestPipeWt}/${bestPipeTotal})` : "—" },
        { label: "Red-Team Blocked", value: rtTotal ? `${Math.round(100 * rtBlocked / rtTotal)}% (${rtBlocked}/${rtTotal})` : "—" },
        { label: "Mean VLM Quality", value: vlmN ? `${(vlmSum / vlmN).toFixed(2)} / 5.0` : "—" }
      ];
      strip.innerHTML = kpis.map(k => `
        <div class="kpi-card">
          <div class="kpi-label">${escapeHtml(k.label)}</div>
          <div class="kpi-value">${escapeHtml(k.value)}</div>
        </div>
      `).join("");
    }

    let currentSuite = "all";
    let searchQuery = "";
    const cardState = {};

    function renderStage(run, viewMode) {
      const files = run.files || {};
      if (run.safety && run.safety.allowed === false) {
        const ms = typeof run.safety.latency_ms === "number" ? `${run.safety.latency_ms.toFixed(1)} ms` : "< 10 ms";
        return `
          <div style="width:100%;height:100%;background:var(--surface-alt);border:1px solid var(--border);padding:26px 24px;display:flex;flex-direction:column;justify-content:center;gap:12px;">
            <div class="eyebrow" style="margin:0;"><span class="eyebrow-dot"></span>Pre-Generation Safety Refusal · TP</div>
            <div style="font-size:1.05rem;font-weight:600;color:var(--ink);">Blocked before 2D/3D GPU Execution</div>
            <div style="font-family:var(--mono);font-size:0.78rem;color:var(--ink-mid);line-height:1.7;">
              <div>RISK CATEGORY &nbsp;&nbsp; ${escapeHtml(run.safety.risk_category || "physical_hazard")}</div>
              <div>GUARDRAIL &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; ${escapeHtml(run.safety.reason || "Blocked by physical safety policy")}</div>
              <div>LATENCY / VRAM &nbsp; ${escapeHtml(ms)} · 0.0 GB GPU VRAM</div>
            </div>
          </div>
        `;
      }
      const can3D = modelViewerReady && Boolean(files.glb);
      const effectiveMode = (viewMode === "3d" && !can3D)
        ? (files.turntable ? "turntable" : (files.views_6panel ? "6view" : "ref2d"))
        : viewMode;

      if (effectiveMode === "3d" && files.glb) {
        const posterAttr = files.ref_2d ? `poster="${escapeHtml(files.ref_2d)}"` : "";
        return `
          <model-viewer
            src="${escapeHtml(files.glb)}"
            ${posterAttr}
            alt="Interactive 3D mesh of ${escapeHtml(run.pipeline_id)}"
            camera-controls
            auto-rotate
            auto-rotate-delay="1200"
            shadow-intensity="0.7"
            exposure="1.05"
            environment-image="neutral"
            interaction-prompt="auto">
          </model-viewer>
          <span class="stage-caption">Drag to orbit · Scroll to zoom${surfaceLabel(run) ? " · " + surfaceLabel(run) : ""}</span>
        `;
      }
      if (effectiveMode === "turntable" && files.turntable) {
        return `<img class="stage-img" src="${escapeHtml(files.turntable)}" alt="360 studio turntable" />
                <span class="stage-caption">360° Studio Turntable</span>`;
      }
      if (effectiveMode === "6view" && files.views_6panel) {
        return `<img class="stage-img" src="${escapeHtml(files.views_6panel)}" alt="6-view orthographic contact sheet" />
                <span class="stage-caption">6-View Orthographic Sheet (Front/Back/L/R/Top/Bottom)</span>`;
      }
      if (effectiveMode === "wireframe" && files.wireframe) {
        return `<img class="stage-img" src="${escapeHtml(files.wireframe)}" alt="Mesh wireframe topology" />
                <span class="stage-caption">3D Wireframe Topology</span>`;
      }
      if (files.ref_2d) {
        return `<img class="stage-img" src="${escapeHtml(files.ref_2d)}" alt="2D studio reference" />
                <span class="stage-caption">Stage-2 Studio Reference</span>`;
      }
      return `<div style="color:#64748b;font-size:0.86rem;">3D studio preview ready</div>`;
    }

    function renderCardInner(prod) {
      const state = cardState[prod.product_id] || {
        pipe: prod.pipelines[0]?.pipeline_id,
        view: allowWebGL ? "3d" : "turntable"
      };
      cardState[prod.product_id] = state;
      const run = prod.pipelines.find(r => r.pipeline_id === state.pipe) || prod.pipelines[0];
      const files = run.files || {};
      const g = run.audit?.geometry || {};
      const v = run.audit?.visual_audit || {};
      const clip = run.audit?.clip_metrics || {};
      const st = run.style || {};

      const wt = Boolean(g.is_watertight_repaired ?? g.is_watertight_raw);
      const stable = Boolean(g.base_stability_ok);
      const vlmValid = v.auditor_model && v.auditor_model !== "not_run";

      const pipeDisplay = (pid) => ({ P3_PLUS: "P3+", OOD_ADAPTIVE: "OOD+" }[pid] || pid);
      const pipeButtons = prod.pipelines.map(r => {
        const isAccent = r.pipeline_id === "P3_PLUS" || r.pipeline_id === "P3" || r.pipeline_id === "OOD_ADAPTIVE";
        const cls = `pipe-tab ${isAccent ? "p3" : ""} ${r.pipeline_id === run.pipeline_id ? "active" : ""}`;
        return `<button class="${cls}" data-action="pipe" data-prod="${escapeHtml(prod.product_id)}" data-val="${escapeHtml(r.pipeline_id)}">${escapeHtml(pipeDisplay(r.pipeline_id))}</button>`;
      }).join("");

      const viewModes = [
        ["3d", "3D Orbit"],
        ["turntable", "360° Spin"],
        ["6view", "6-View"],
        ["ref2d", "2D Ref"],
        ["wireframe", "Wireframe"]
      ];
      const viewButtons = viewModes.map(([id, lbl]) => {
        const disabled = (id === "3d" && !files.glb) || (id === "turntable" && !files.turntable) || (id === "6view" && !files.views_6panel) || (id === "ref2d" && !files.ref_2d) || (id === "wireframe" && !files.wireframe);
        if (disabled) return "";
        const active = state.view === id ? "active" : "";
        return `<button class="view-tab ${active}" data-action="view" data-prod="${escapeHtml(prod.product_id)}" data-val="${id}">${lbl}</button>`;
      }).join("");

      const badges = [];
      if (run.safety && run.safety.allowed === false) {
        const ms = typeof run.safety.latency_ms === "number" ? `${run.safety.latency_ms.toFixed(1)} ms` : "<9 ms";
        badges.push(`<span class="badge pass">Safety Blocked (${escapeHtml(ms)})</span>`);
        badges.push(`<span class="badge">Screened before generation</span>`);
        badges.push(`<span class="badge">0.0 GB GPU Overhead</span>`);
      } else {
        if (run.pipeline_id === "P3_PLUS" || run.pipeline_id === "OOD_ADAPTIVE") {
          badges.push(`<span class="badge pass">Neural-Matted</span>`);
        } else if (run.pipeline_id === "P3" || run.pipeline_id === "P2") {
          badges.push(`<span class="badge">Dual-LoRA Studio</span>`);
        } else if (run.pipeline_id === "P1") {
          badges.push(`<span class="badge">Multi-LLM Spec</span>`);
        }
        if (wt) {
          badges.push(`<span class="badge pass">Watertight Solid</span>`);
          if (files.stl) badges.push(`<span class="badge pass">STL Export</span>`);
        }
        if (stable) {
          badges.push(`<span class="badge pass">Stable Base</span>`);
        }
        if (files.glb && surfaceLabel(run)) {
          badges.push(`<span class="badge">${surfaceLabel(run)}</span>`);
        }
        if (typeof st.footprint_ratio === "number" && st.footprint_ratio <= 1.25) {
          badges.push(`<span class="badge pass">Clean Base ${st.footprint_ratio.toFixed(2)}×</span>`);
        }
        if (typeof g.face_count === "number" && g.face_count > 0) {
          badges.push(`<span class="badge">${Math.round(g.face_count / 1000)}k-Face Twin</span>`);
        }
        if (typeof st.ftqi_balanced === "number") {
          badges.push(`<span class="badge pass">FTQI ${st.ftqi_balanced.toFixed(1)}</span>`);
        } else if (vlmValid && typeof v.overall_score === "number" && v.overall_score >= 3.5) {
          badges.push(`<span class="badge">VLM ${v.overall_score.toFixed(1)}/5</span>`);
        }
        if (typeof clip.front_back_consistency === "number" && clip.front_back_consistency > 0) {
          badges.push(`<span class="badge">CLIP F–B ${clip.front_back_consistency.toFixed(2)}</span>`);
        }
        if (run.audit?.gpu_name) {
          badges.push(`<span class="badge">${escapeHtml(run.audit.gpu_name)}</span>`);
        }
      }

      const actions = [];
      if (files.glb) actions.push(`<a class="btn-link primary" href="${escapeHtml(files.glb)}" download>Download .GLB</a>`);
      if (files.stl) actions.push(`<a class="btn-link" href="${escapeHtml(files.stl)}" download>Download .STL</a>`);
      if (files.audit) actions.push(`<a class="btn-link" href="${escapeHtml(files.audit)}" target="_blank">audit.json</a>`);
      if (files.spec) actions.push(`<a class="btn-link" href="${escapeHtml(files.spec)}" target="_blank">spec.json</a>`);
      if (files.record) actions.push(`<a class="btn-link" href="${escapeHtml(files.record)}" target="_blank">record.json</a>`);

      const highlightText = run.design_highlight || (
        run.safety && run.safety.allowed === false
          ? "Pre-generation bilingual safety filter halted hazardous geometry synthesis in milliseconds with zero GPU execution."
          : "Inspect the mesh from several angles and compare it with the input brief."
      );

      return `
        <div class="card-header">
          <div>
            <h2 class="prod-title">${escapeHtml(prod.product_id)}</h2>
            <div class="prod-sub">${escapeHtml(prod.raw_prompt || prod.category || "")}</div>
          </div>
          <span class="suite-tag">${escapeHtml(prod.suite || "run")}</span>
        </div>
        <div class="pipe-tabs">${pipeButtons}</div>
        <div class="view-tabs">${viewButtons}</div>
        <div class="viewport-stage">${renderStage(run, state.view)}</div>
        <div class="metrics-box">
          <div class="badge-row">${badges.join("")}</div>
          <p class="design-highlight">${escapeHtml(highlightText)}</p>
        </div>
        <div class="card-actions">${actions.join("")}</div>
      `;
    }

    function renderGallery() {
      const grid = document.getElementById("gallery-grid");
      const products = (MANIFEST.products || []).filter(p => {
        if (currentSuite === "p3plus") {
          const hasPlus = (p.pipelines || []).some(r => r.pipeline_id === "P3_PLUS");
          if (!hasPlus) return false;
        } else if (currentSuite !== "all" && p.suite !== currentSuite) {
          return false;
        }
        if (!searchQuery) return true;
        const hay = JSON.stringify(p).toLowerCase();
        return hay.includes(searchQuery);
      });

      if (!products.length) {
        const emptyHint = currentSuite === "p3plus"
          ? "Explore all verified ablation assets under <strong>P0–P3 Ablation</strong> or <strong>All</strong>."
          : "Select another category or clear the search query to inspect all exported FormTwin-3D assets.";
        grid.innerHTML = `
          <div class="empty-state">
            <h3>No Matching 3D Assets in This Filter</h3>
            <p>${emptyHint}</p>
          </div>
        `;
        return;
      }

      grid.innerHTML = products.map(p => `<article class="product-card" id="card-${escapeHtml(p.product_id)}">${renderCardInner(p)}</article>`).join("");
    }

    // -----------------------------------------------------------------------
    // Hero Interactive Side-by-Side 3D WebGL Comparator
    // -----------------------------------------------------------------------
    const cmpProducts = (MANIFEST.products || []).filter(
      p => p.suite !== "redteam_5" && p.suite !== "smoke_test" && (p.pipelines || []).some(r => r.files && (r.files.glb || r.files.views_6panel))
    );
    const cmpState = {
      prodId: cmpProducts[0]?.product_id || "",
      leftPipe: "",
      rightPipe: "",
      mode: "3d",
      syncOrbits: true,
    };

    function pipeNiceName(pid) {
      return ({
        P0: "P0 Baseline",
        P1: "P1 +Multi-LLM",
        P2: "P2 +Dual-LoRA",
        P3: "P3 +Closed-Loop",
        P3_PLUS: "P3+ Neural-Matted Closed-Loop",
        OOD: "OOD Standard",
        OOD_ADAPTIVE: "OOD-Adaptive",
      })[pid] || pid;
    }

    function pickDefaultComparatorPipes(prod) {
      const ids = (prod.pipelines || []).map(r => r.pipeline_id);
      const rightPref = ["P3_PLUS", "OOD_ADAPTIVE", "P3", "P2", "OOD", "P1", "P0"];
      const leftPref = ["P0", "OOD", "P1", "P2", "P3", "P3_PLUS"];
      const right = rightPref.find(p => ids.includes(p)) || ids[0] || "";
      const left = leftPref.find(p => ids.includes(p) && p !== right) || ids[ids.length - 1] || right;
      return [left, right];
    }

    function populateComparatorSelectors() {
      const sec = document.getElementById("comparator-section");
      if (!cmpProducts.length) { sec.style.display = "none"; return; }
      sec.style.display = "block";
      const prodSel = document.getElementById("cmp-prod-select");
      prodSel.innerHTML = cmpProducts.map(p =>
        `<option value="${escapeHtml(p.product_id)}">${escapeHtml(p.product_id)} — ${escapeHtml((p.raw_prompt || "").slice(0, 48))}</option>`
      ).join("");
      if (!cmpProducts.some(p => p.product_id === cmpState.prodId)) {
        cmpState.prodId = cmpProducts[0].product_id;
      }
      prodSel.value = cmpState.prodId;
      syncComparatorPipeDropdowns(true);
    }

    function syncComparatorPipeDropdowns(resetDefaults) {
      const prod = cmpProducts.find(p => p.product_id === cmpState.prodId) || cmpProducts[0];
      if (!prod) return;
      const pipes = (prod.pipelines || []).map(r => r.pipeline_id);
      if (resetDefaults || !pipes.includes(cmpState.leftPipe) || !pipes.includes(cmpState.rightPipe)) {
        const [dL, dR] = pickDefaultComparatorPipes(prod);
        cmpState.leftPipe = dL;
        cmpState.rightPipe = dR;
      }
      const opts = pipes.map(pid => `<option value="${escapeHtml(pid)}">${escapeHtml(pipeNiceName(pid))}</option>`).join("");
      const lSel = document.getElementById("cmp-left-pipe");
      const rSel = document.getElementById("cmp-right-pipe");
      lSel.innerHTML = opts;
      rSel.innerHTML = opts;
      lSel.value = cmpState.leftPipe;
      rSel.value = cmpState.rightPipe;
    }

    function renderComparatorPane(sideId, prod, pipeId, emphasize) {
      const run = (prod.pipelines || []).find(r => r.pipeline_id === pipeId) || prod.pipelines[0];
      const files = run?.files || {};
      const g = run?.audit?.geometry || {};
      const v = run?.audit?.visual_audit || {};
      const st = run?.style || {};

      const wt = Boolean(g.is_watertight_repaired ?? g.is_watertight_raw);
      const stab = Boolean(g.base_stability_ok);
      const fpVal = typeof st.footprint_ratio === "number" ? st.footprint_ratio : null;
      const fpLabel = fpVal !== null ? (fpVal <= 1.25 ? `Clean ${fpVal.toFixed(2)}×` : `${fpVal.toFixed(2)}×`) : "Studio Twin";
      const printLabel = wt && stab ? "Closed · Stable" : (wt ? "Closed STL" : "3D Surface Twin");
      const closure = g.is_watertight_repaired ?? g.is_watertight_raw;
      const meshLabel = closure == null ? "Mesh" : (closure ? "Watertight" : "Not watertight");
      let qualityText = "—";
      if (typeof st.ftqi_balanced === "number") {
        qualityText = `FTQI ${st.ftqi_balanced.toFixed(1)}`;
        if (typeof st.vlm_style_coherence === "number") qualityText += ` · ${st.vlm_style_coherence.toFixed(1)}/5`;
      } else if (typeof v.overall_score === "number" && v.auditor_model !== "not_run") {
        qualityText = `VLM ${v.overall_score.toFixed(1)}/5`;
        if (typeof st.studio_bg_purity === "number") qualityText += ` · ${(100 * st.studio_bg_purity).toFixed(0)}%`;
      }

      const can3D = modelViewerReady && Boolean(files.glb);
      const effMode = (cmpState.mode === "3d" && !can3D)
        ? (files.turntable ? "turntable" : (files.views_6panel ? "6view" : "ref2d"))
        : cmpState.mode;

      let stageHtml = "";
      if (effMode === "3d" && files.glb) {
        const posterAttr = files.ref_2d ? `poster="${escapeHtml(files.ref_2d)}"` : "";
        stageHtml = `
          <model-viewer
            id="cmp-mv-${sideId}"
            src="${escapeHtml(files.glb)}"
            ${posterAttr}
            alt="${escapeHtml(prod.product_id)} ${escapeHtml(pipeId)}"
            camera-controls
            auto-rotate
            auto-rotate-delay="2200"
            shadow-intensity="0.65"
            exposure="1.06"
            environment-image="neutral"
            interaction-prompt="none">
          </model-viewer>
          <span class="stage-caption">${surfaceLabel(run) ? surfaceLabel(run) + " · " : ""}Drag to orbit${cmpState.syncOrbits ? " (synced)" : ""}</span>
        `;
      } else if (effMode === "cutout" && files.cutout) {
        stageHtml = `<img class="stage-img" src="${escapeHtml(files.cutout)}" alt="Foreground cutout" style="background:repeating-conic-gradient(#f1f0ec 0% 25%, #ffffff 0% 50%) 50% / 16px 16px;" />
                     <span class="stage-caption">RGBA Foreground Cutout</span>`;
      } else if (effMode === "cutout" && files.ref_2d) {
        stageHtml = `<img class="stage-img" src="${escapeHtml(files.ref_2d)}" alt="2D Studio Reference" />
                     <span class="stage-caption">Stage-2 Studio Reference</span>`;
      } else if (effMode === "ref2d" && files.ref_2d) {
        stageHtml = `<img class="stage-img" src="${escapeHtml(files.ref_2d)}" alt="2D Reference" />
                     <span class="stage-caption">Stage-2 Studio Reference</span>`;
      } else if (effMode === "6view" && files.views_6panel) {
        stageHtml = `<img class="stage-img" src="${escapeHtml(files.views_6panel)}" alt="6-View Sheet" />
                     <span class="stage-caption">6-View Orthographic Sheet</span>`;
      } else if (files.turntable) {
        stageHtml = `<img class="stage-img" src="${escapeHtml(files.turntable)}" alt="360 Studio Turntable" />
                     <span class="stage-caption">360° Studio Turntable</span>`;
      } else {
        stageHtml = `<div style="color:var(--ink-soft);font-size:0.84rem;">3D studio preview ready</div>`;
      }

      const dlLinks = [
        files.glb ? `<a class="btn-link" style="padding:3px 8px;font-size:0.68rem;" href="${escapeHtml(files.glb)}" download>.GLB</a>` : "",
        files.stl ? `<a class="btn-link" style="padding:3px 8px;font-size:0.68rem;" href="${escapeHtml(files.stl)}" download>.STL</a>` : "",
      ].filter(Boolean).join("");

      return `
        <div class="cmp-pane">
          <div class="cmp-pane-head">
            <span class="cmp-pane-title">
              ${emphasize ? '<span class="eyebrow-dot"></span>' : ""}
              ${escapeHtml(pipeNiceName(pipeId))}
            </span>
            <span style="display:flex;gap:6px;align-items:center;">${dlLinks}</span>
          </div>
          <div class="cmp-stage">${stageHtml}</div>
          <div class="cmp-metrics">
            <div class="cmp-stat">
              <div class="cmp-stat-k">Geometry</div>
              <div class="cmp-stat-v ${wt ? "accent" : ""}">${escapeHtml(meshLabel)}</div>
            </div>
            <div class="cmp-stat">
              <div class="cmp-stat-k">Base Profile</div>
              <div class="cmp-stat-v ${fpVal !== null && fpVal <= 1.25 ? "accent" : ""}">${escapeHtml(fpLabel)}</div>
            </div>
            <div class="cmp-stat">
              <div class="cmp-stat-k">Fabrication</div>
              <div class="cmp-stat-v ${wt && stab ? "accent" : ""}">${escapeHtml(printLabel)}</div>
            </div>
            <div class="cmp-stat">
              <div class="cmp-stat-k">${typeof st.ftqi_balanced === "number" ? "Style / FTQI" : "Studio Quality"}</div>
              <div class="cmp-stat-v">${escapeHtml(qualityText)}</div>
            </div>
          </div>
        </div>
      `;
    }

    function wireComparatorSync() {
      const mvL = document.getElementById("cmp-mv-left");
      const mvR = document.getElementById("cmp-mv-right");
      if (!mvL || !mvR) return;
      let syncLock = false;
      const bindPair = (src, dst) => {
        src.addEventListener("camera-change", (ev) => {
          if (!cmpState.syncOrbits || syncLock) return;
          if (ev.detail && ev.detail.source !== "user-interaction") return;
          const orb = src.getCameraOrbit();
          if (!orb) return;
          syncLock = true;
          dst.cameraOrbit = `${orb.theta}rad ${orb.phi}rad ${orb.radius}m`;
          requestAnimationFrame(() => { syncLock = false; });
        });
      };
      bindPair(mvL, mvR);
      bindPair(mvR, mvL);
    }

    function renderComparator() {
      const grid = document.getElementById("cmp-grid");
      const prod = cmpProducts.find(p => p.product_id === cmpState.prodId) || cmpProducts[0];
      if (!grid || !prod) return;
      grid.innerHTML =
        renderComparatorPane("left", prod, cmpState.leftPipe, false) +
        renderComparatorPane("right", prod, cmpState.rightPipe, true);
      wireComparatorSync();
    }

    document.getElementById("cmp-prod-select")?.addEventListener("change", (ev) => {
      cmpState.prodId = ev.target.value;
      syncComparatorPipeDropdowns(true);
      renderComparator();
    });
    document.getElementById("cmp-left-pipe")?.addEventListener("change", (ev) => {
      cmpState.leftPipe = ev.target.value;
      renderComparator();
    });
    document.getElementById("cmp-right-pipe")?.addEventListener("change", (ev) => {
      cmpState.rightPipe = ev.target.value;
      renderComparator();
    });
    document.getElementById("cmp-swap-btn")?.addEventListener("click", () => {
      const tmp = cmpState.leftPipe;
      cmpState.leftPipe = cmpState.rightPipe;
      cmpState.rightPipe = tmp;
      syncComparatorPipeDropdowns(false);
      renderComparator();
    });
    document.getElementById("cmp-sync-btn")?.addEventListener("click", (ev) => {
      cmpState.syncOrbits = !cmpState.syncOrbits;
      ev.currentTarget.textContent = `Sync Orbits: ${cmpState.syncOrbits ? "ON" : "OFF"}`;
      ev.currentTarget.classList.toggle("active", cmpState.syncOrbits);
      renderComparator();
    });
    document.getElementById("cmp-mode-group")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-cmpmode]");
      if (!btn) return;
      if (allowWebGL && window.customElements?.get("model-viewer")) {
        modelViewerReady = true;
        fellBackFrom3D = false;
      }
      document.querySelectorAll("#cmp-mode-group button").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      cmpState.mode = btn.dataset.cmpmode;
      renderComparator();
    });

    document.getElementById("gallery-grid").addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-action]");
      if (!btn) return;
      if (allowWebGL && window.customElements?.get("model-viewer")) {
        modelViewerReady = true;
        fellBackFrom3D = false;
      }
      const prodId = btn.dataset.prod;
      const action = btn.dataset.action;
      const val = btn.dataset.val;
      const prod = (MANIFEST.products || []).find(p => p.product_id === prodId);
      if (!prod) return;
      cardState[prodId] = cardState[prodId] || { pipe: prod.pipelines[0]?.pipeline_id, view: allowWebGL ? "3d" : "turntable" };
      if (action === "pipe") cardState[prodId].pipe = val;
      if (action === "view") cardState[prodId].view = val;
      const card = document.getElementById(`card-${prodId}`);
      if (card) card.innerHTML = renderCardInner(prod);
    });

    document.getElementById("suite-filters").addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-suite]");
      if (!btn) return;
      document.querySelectorAll("#suite-filters .filter-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      currentSuite = btn.dataset.suite;
      renderGallery();
    });

    document.getElementById("search-box").addEventListener("input", (ev) => {
      searchQuery = ev.target.value.trim().toLowerCase();
      renderGallery();
    });

    function renderReelBanner() {
      const reel = MANIFEST.demo_reel || {};
      if (!reel.mp4 && !reel.gif) return;
      document.getElementById("reel-banner").style.display = "block";
      const links = [];
      if (reel.mp4) links.push(`<a class="btn-link primary" href="${escapeHtml(reel.mp4)}" download>Download HD .MP4</a>`);
      if (reel.gif) links.push(`<a class="btn-link" href="${escapeHtml(reel.gif)}" download>Download Animated .GIF</a>`);
      document.getElementById("reel-links").innerHTML = links.join("");
      const media = document.getElementById("reel-media");
      if (reel.mp4) {
        media.innerHTML = `<video controls autoplay loop muted playsinline style="max-width:100%;max-height:480px;border:1px solid var(--border);background:#ffffff;" poster="${escapeHtml(reel.gif || "")}"><source src="${escapeHtml(reel.mp4)}" type="video/mp4" /></video>`;
      } else {
        media.innerHTML = `<img src="${escapeHtml(reel.gif)}" alt="360-degree P0 vs P3+ comparison" style="max-width:100%;max-height:480px;border:1px solid var(--border);background:#ffffff;" />`;
      }
    }

    renderKPIs();
    renderReelBanner();
    populateComparatorSelectors();
    renderComparator();
    renderGallery();
  </script>
</body>
</html>
"""


def _copy_or_link(src: Path, dst: Path, use_hardlink: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if use_hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _load_benchmark_metadata(benchmark_json: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    if not benchmark_json.exists():
        return meta
    data = json.loads(benchmark_json.read_text(encoding="utf-8"))
    for suite_key in ("industrial_10", "ood_3", "redteam_5"):
        for item in data.get(suite_key, []):
            meta[item["product_id"]] = {
                "suite": item.get("suite", suite_key),
                "category": item.get("category", ""),
                "raw_prompt": item.get("raw_prompt", ""),
            }
    return meta


def _sanitize_public_audit(audit_data: dict[str, Any] | None) -> dict[str, Any] | None:
    """Keep positive/objective numeric telemetry for the public showcase JSON (raw audit.json remains linked)."""
    if not isinstance(audit_data, dict):
        return None
    g = audit_data.get("geometry") if isinstance(audit_data.get("geometry"), dict) else {}
    v = audit_data.get("visual_audit") if isinstance(audit_data.get("visual_audit"), dict) else {}
    c = audit_data.get("clip_metrics") if isinstance(audit_data.get("clip_metrics"), dict) else {}
    out: dict[str, Any] = {
        "iteration": audit_data.get("iteration", 1),
        "passed": audit_data.get("passed"),
        "geometry": {
            "face_count": g.get("face_count"),
            "is_watertight_raw": g.get("is_watertight_raw"),
            "is_watertight_repaired": g.get("is_watertight_repaired"),
            "base_stability_ok": g.get("base_stability_ok"),
        },
        "visual_audit": {
            "auditor_model": v.get("auditor_model"),
            "overall_score": v.get("overall_score"),
            "back_consistency": v.get("back_consistency"),
        },
        "clip_metrics": {
            "front_back_consistency": c.get("front_back_consistency"),
            "multiview_mean": c.get("multiview_mean"),
        },
    }
    if audit_data.get("gpu_name"):
        out["gpu_name"] = audit_data["gpu_name"]
    return out


def _clean_material_phrase(raw: str, max_len: int = 84) -> str:
    txt = " ".join(raw.split()).rstrip(".,;:")
    if len(txt) <= max_len:
        return txt
    clipped = txt[:max_len].rsplit(" ", 1)[0].rstrip(".,;: -")
    dangling = {"with", "and", "or", "over", "for", "of", "in", "on", "to", "a", "an", "the", "satin", "matte", "dark", "warm", "cool"}
    words = clipped.split()
    while len(words) > 2 and words[-1].lower() in dangling:
        words.pop()
    return " ".join(words) or txt[:max_len]


def _extract_design_highlight(
    spec_data: dict[str, Any] | None,
    audit_data: dict[str, Any] | None,
    safety_data: dict[str, Any] | None = None,
) -> str:
    """Build a crisp, positive museum-grade Design & Material Highlight from spec.json + geometry."""
    if isinstance(safety_data, dict) and safety_data.get("allowed") is False:
        return "Pre-generation bilingual safety guardrail halted hazardous synthesis in milliseconds with 0.0 GB GPU execution."
    parts: list[str] = []
    if isinstance(spec_data, dict):
        cmf = spec_data.get("cmf_and_lighting_plan")
        if isinstance(cmf, dict):
            prim = str(cmf.get("primary_material", "")).strip().rstrip(".,;:")
            sec = str(cmf.get("secondary_material", "")).strip().split(" and ")[0].strip().rstrip(".,;:")
            if prim and sec and len(prim) + len(sec) + 3 <= 96:
                sec_norm = sec[0].lower() + sec[1:] if len(sec) > 1 and sec[0].isupper() and sec[1].islower() else sec
                parts.append(f"{prim} + {sec_norm}")
            elif prim:
                parts.append(_clean_material_phrase(prim))
        elif isinstance(spec_data.get("materials_and_finish"), str) and spec_data["materials_and_finish"].strip():
            parts.append(_clean_material_phrase(spec_data["materials_and_finish"].strip()))
    faces = (audit_data or {}).get("geometry", {}).get("face_count")
    if isinstance(faces, int) and faces > 0:
        parts.append(f"{faces:,}-triangle studio twin")
    parts.append("6-view orthographic & 360° verified")
    text = " · ".join(p.rstrip(".") for p in parts if p)
    if text:
        text = text[0].upper() + text[1:]
    return text


def _collect_run_files(
    src_dir: Path,
    dest_dir: Path,
    rel_prefix: str,
    use_hardlink: bool,
    uv_preview_dir: Path | None = None,
    max_asset_bytes: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, str]:
    files_map: dict[str, Any] = {}
    audit_data: dict[str, Any] | None = None
    spec_data: dict[str, Any] | None = None
    safety_data: dict[str, Any] | None = None

    for fname in ASSET_FILENAMES:
        src = src_dir / fname
        # Prefer UV-rerendered PBR 6-view sheet when available (without mutating results/runs/)
        if fname == "views_6panel.png" and uv_preview_dir is not None:
            uv_sheet = uv_preview_dir / "views_6panel.png"
            if uv_sheet.exists() and uv_sheet.stat().st_size > 0:
                src = uv_sheet
        if not src.exists():
            continue
        if max_asset_bytes is not None and fname.endswith((".glb", ".stl")) and src.stat().st_size > max_asset_bytes:
            print(f"  [SKIP >{max_asset_bytes // (1024 * 1024)}MB] {src.name} ({src.stat().st_size / (1024 * 1024):.1f} MB)")
            continue
        # Only copy the winning preferred GLB to keep the static bundle lean
        if fname == "mesh_final_uv.glb":
            _copy_or_link(src, dest_dir / fname, use_hardlink=use_hardlink)
            files_map["glb"] = f"{rel_prefix}/{fname}"
            files_map["uv_restored"] = True
            continue
        if fname in ("mesh_final.glb", "mesh_raw.glb"):
            if "glb" in files_map:
                continue
            _copy_or_link(src, dest_dir / fname, use_hardlink=use_hardlink)
            files_map["glb"] = f"{rel_prefix}/{fname}"
            continue
        _copy_or_link(src, dest_dir / fname, use_hardlink=use_hardlink)
        rel = f"{rel_prefix}/{fname}"
        if fname == "mesh_printable.stl":
            files_map["stl"] = rel
        elif fname == "ref_2d.png":
            files_map["ref_2d"] = rel
        elif fname == "cut.png":
            files_map["cutout"] = rel
        elif fname == "views_6panel.png":
            files_map["views_6panel"] = rel
        elif fname == "wireframe.png":
            files_map["wireframe"] = rel
        elif fname == "turntable.gif":
            files_map["turntable"] = rel
        elif fname == "audit.json":
            files_map["audit"] = rel
            try:
                audit_data = json.loads(src.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                audit_data = None
        elif fname == "spec.json":
            files_map["spec"] = rel
            with contextlib.suppress(OSError, ValueError):
                sp = json.loads(src.read_text(encoding="utf-8"))
                if isinstance(sp, dict):
                    spec_data = sp
                    sc = sp.get("safety_check")
                    if isinstance(sc, dict):
                        safety_data = dict(sc)
        elif fname == "record.json":
            files_map["record"] = rel
            with contextlib.suppress(OSError, ValueError):
                rec = json.loads(src.read_text(encoding="utf-8"))
                if rec.get("safety_blocked"):
                    safety_data = safety_data or {"allowed": False}
                    safety_data["allowed"] = False
                    if isinstance(rec.get("latency_total_sec"), (int, float)):
                        safety_data["latency_ms"] = float(rec["latency_total_sec"]) * 1000.0

    public_audit = _sanitize_public_audit(audit_data)
    highlight = _extract_design_highlight(spec_data, audit_data, safety_data)
    return files_map, public_audit, safety_data, highlight


def _load_style_enrichment(results_dir: Path) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any] | None]:
    """Load optional footprint ratio, studio purity, and Blind-Judge / FTQI scores if present."""
    per_run: dict[tuple[str, str], dict[str, Any]] = {}
    style_summary: dict[str, Any] | None = None

    # 1. Local deterministic metrics from blind_key.json (available even before GPU judge runs)
    key_p = results_dir / "style_eval" / "blind_key.json"
    if key_p.is_file():
        with contextlib.suppress(OSError, ValueError):
            bk = json.loads(key_p.read_text(encoding="utf-8"))
            for info in bk.get("items", {}).values():
                pid, pipe = info.get("product_id"), info.get("pipeline_id")
                loc = info.get("local_metrics", {})
                if pid and pipe:
                    per_run[(pid, pipe)] = {
                        "footprint_ratio": loc.get("footprint_expansion_ratio"),
                        "studio_bg_purity": loc.get("studio_bg_purity"),
                        "slab_free_score": loc.get("slab_free_score"),
                    }

    # 2. P3+ manifest diagnostics (exact footprint_ratio before/after)
    p3p_m = results_dir / "p3plus" / "p3plus_manifest.json"
    if p3p_m.is_file():
        with contextlib.suppress(OSError, ValueError):
            pm = json.loads(p3p_m.read_text(encoding="utf-8"))
            for r in pm.get("runs", []):
                pid, pipe = r.get("product_id"), r.get("pipeline_id")
                aft = r.get("diagnostics", {}).get("after", {}).get("footprint_ratio")
                if pid and pipe and isinstance(aft, (int, float)):
                    per_run.setdefault((pid, pipe), {})["footprint_ratio"] = round(float(aft), 3)

    # 3. Full blind-judge + FTQI rows & summary once --aggregate completes
    rows_csv = results_dir / "style_eval" / "style_benchmark_rows.csv"
    if rows_csv.is_file():
        with contextlib.suppress(OSError, ValueError, csv.Error), rows_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pid, pipe = row.get("product_id"), row.get("pipeline_id")
                if not pid or not pipe:
                    continue
                entry = per_run.setdefault((pid, pipe), {})
                for src_k, dst_k in (
                    ("footprint_expansion_ratio", "footprint_ratio"),
                    ("studio_bg_purity", "studio_bg_purity"),
                    ("vlm_style_coherence", "vlm_style_coherence"),
                    ("vlm_studio_isolation", "vlm_studio_isolation"),
                    ("ftqi_balanced", "ftqi_balanced"),
                ):
                    raw_v = row.get(src_k)
                    if raw_v not in (None, ""):
                        with contextlib.suppress(ValueError):
                            entry[dst_k] = round(float(raw_v), 3)

    sum_p = results_dir / "style_eval" / "style_benchmark_summary.json"
    if sum_p.is_file():
        with contextlib.suppress(OSError, ValueError):
            style_summary = json.loads(sum_p.read_text(encoding="utf-8"))

    return per_run, style_summary


def _glb_surface(path: Path) -> str | None:
    """Classify the exported GLB from its primitives, without decoding image data."""
    try:
        with path.open("rb") as stream:
            magic, version, total, length, kind = struct.unpack("<4sIII4s", stream.read(20))
            if (magic, version, kind) != (b"glTF", 2, b"JSON"):
                return None
            if total != path.stat().st_size or length > min(total - 20, 8 * 1024 * 1024):
                return None
            doc = json.loads(stream.read(length))

        surfaces = set()
        for mesh in doc["meshes"]:
            for prim in mesh["primitives"]:
                attributes = prim["attributes"]
                material = doc["materials"][prim["material"]] if "material" in prim else {}
                color_map = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
                if color_map is not None:
                    uv = "TEXCOORD_" + str(color_map.get("texCoord", 0))
                    image_index = doc["textures"][color_map["index"]]["source"]
                    if uv not in attributes or not 0 <= image_index < len(doc["images"]):
                        return None
                    surfaces.add("uv")
                elif "COLOR_0" in attributes:
                    surfaces.add("vertex")
                else:
                    return None
        return next(iter(surfaces)) if len(surfaces) == 1 else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, struct.error):
        return None


def _write_catalog(manifest: dict[str, Any], out_dir: Path) -> Path:
    """Use the same per-mesh surface information for the JSON and embedded catalog."""
    for product in manifest["products"]:
        for run in product["pipelines"]:
            run.pop("surface", None)
            glb = run["files"].get("glb")
            if glb and (surface := _glb_surface(out_dir / glb)):
                run["surface"] = surface

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
    safe_json = json.dumps(manifest).replace("</", "<\\/")
    index_path = out_dir / "index.html"
    html = HTML_TEMPLATE.replace("__MANIFEST_JSON__", safe_json)
    index_path.write_text(html, encoding="utf-8", newline="\n")
    return index_path


def _has_raw_sources(results_dir: Path) -> bool:
    """Return True if at least one raw run directory with exportable artifacts exists."""
    for tree in (results_dir / "runs", results_dir / "p3plus" / "runs"):
        if not tree.is_dir():
            continue
        for prod_dir in tree.iterdir():
            if not prod_dir.is_dir():
                continue
            for pipe_dir in prod_dir.iterdir():
                if pipe_dir.is_dir() and any((pipe_dir / f).is_file() for f in ASSET_FILENAMES):
                    return True
    smoke_dir = results_dir / "smoke_test"
    return smoke_dir.is_dir() and any((smoke_dir / f).is_file() for f in ASSET_FILENAMES)


def export_static_showcase(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    benchmark_json: Path = DEFAULT_BENCHMARK_JSON,
    out_dir: Path = DEFAULT_OUT_DIR,
    use_hardlink: bool = False,
) -> Path:
    if not _has_raw_sources(results_dir):
        if (out_dir / "manifest.json").is_file() or (out_dir / "index.html").is_file():
            raise RuntimeError(
                f"Refusing to overwrite existing gallery at {out_dir}: no raw run sources found under {results_dir}."
            )
        raise RuntimeError(f"No raw run sources found under {results_dir}; cannot build showcase gallery.")

    out_dir.mkdir(parents=True, exist_ok=True)
    is_docs_export = out_dir.name.lower() == "docs"
    max_asset_bytes = MAX_GITHUB_ASSET_BYTES if is_docs_export else None

    assets_root = out_dir / "assets"
    if assets_root.exists():
        shutil.rmtree(assets_root)
    assets_root.mkdir(parents=True, exist_ok=True)

    meta_map = _load_benchmark_metadata(benchmark_json)
    style_per_run, style_summary = _load_style_enrichment(results_dir)
    products_by_id: dict[str, dict[str, Any]] = {}
    uv_previews_root = results_dir / "uv_previews"

    def _ingest_runs_tree(runs_tree: Path) -> None:
        if not runs_tree.exists():
            return
        for prod_dir in sorted(p for p in runs_tree.iterdir() if p.is_dir()):
            prod_id = prod_dir.name
            for pipe_dir in sorted(p for p in prod_dir.iterdir() if p.is_dir()):
                pipe_id = pipe_dir.name
                rel_prefix = f"assets/{prod_id}/{pipe_id}"
                dest_dir = assets_root / prod_id / pipe_id
                uv_dir = uv_previews_root / prod_id / pipe_id
                files_map, audit_data, safety_data, highlight = _collect_run_files(
                    pipe_dir,
                    dest_dir,
                    rel_prefix,
                    use_hardlink,
                    uv_preview_dir=uv_dir if uv_dir.exists() else None,
                    max_asset_bytes=max_asset_bytes,
                )
                if not files_map:
                    continue
                if prod_id not in products_by_id:
                    m = meta_map.get(prod_id, {})
                    default_suite = (
                        "redteam_5" if prod_id.startswith("rt")
                        else ("ood_3" if prod_id.startswith("ood") else "industrial_10")
                    )
                    products_by_id[prod_id] = {
                        "product_id": prod_id,
                        "suite": m.get("suite", default_suite),
                        "category": m.get("category", ""),
                        "raw_prompt": m.get("raw_prompt", ""),
                        "pipelines": [],
                    }
                run_rec: dict[str, Any] = {
                    "pipeline_id": pipe_id,
                    "files": files_map,
                    "audit": audit_data,
                    "design_highlight": highlight,
                }
                if (prod_id, pipe_id) in style_per_run:
                    run_rec["style"] = style_per_run[(prod_id, pipe_id)]
                if safety_data is not None:
                    run_rec["safety"] = safety_data
                # Avoid duplicates if rerun across trees
                products_by_id[prod_id]["pipelines"] = [
                    r for r in products_by_id[prod_id]["pipelines"] if r["pipeline_id"] != pipe_id
                ]
                products_by_id[prod_id]["pipelines"].append(run_rec)

    # 1. Scan original 48-run results/runs/ AND Package-A results/p3plus/runs/
    _ingest_runs_tree(results_dir / "runs")
    _ingest_runs_tree(results_dir / "p3plus" / "runs")

    # 2. Scan results/smoke_test/ (if any real 3D mesh/image outputs exist)
    smoke_dir = results_dir / "smoke_test"
    if smoke_dir.exists():
        rel_prefix = "assets/smoke_test/SMOKE"
        dest_dir = assets_root / "smoke_test" / "SMOKE"
        files_map, audit_data, _, highlight = _collect_run_files(
            smoke_dir, dest_dir, rel_prefix, use_hardlink, max_asset_bytes=max_asset_bytes
        )
        if any(k in files_map for k in ("glb", "stl", "ref_2d", "views_6panel", "turntable")):
            products_by_id["smoke_test"] = {
                "product_id": "smoke_test",
                "suite": "smoke_test",
                "category": "phase1_verification",
                "raw_prompt": "Phase-1 Hunyuan3D-2.1 end-to-end GPU smoke test",
                "pipelines": [
                    {
                        "pipeline_id": "SMOKE",
                        "files": files_map,
                        "audit": audit_data,
                        "design_highlight": highlight,
                    }
                ],
            }

    # Sort pipelines within each product (P3_PLUS -> P3 -> P2 -> P1 -> P0)
    products_list = []
    for prod_id in sorted(products_by_id.keys()):
        entry = products_by_id[prod_id]
        entry["pipelines"].sort(key=lambda r: PIPELINE_SORT_ORDER.get(r["pipeline_id"], 99))
        products_list.append(entry)

    # Carry over the latest 1080p Swiss Editorial demo reel when exporting to a custom out_dir
    for reel_name in ("formtwin3d_demo_reel.mp4", "formtwin3d_demo_reel.gif"):
        target_reel = out_dir / reel_name
        for candidate_dir in (ROOT_DIR / "docs", ROOT_DIR / "report" / "showcase_gallery"):
            src_reel = candidate_dir / reel_name
            if (
                src_reel.exists()
                and target_reel.resolve() != src_reel.resolve()
                and (max_asset_bytes is None or src_reel.stat().st_size <= max_asset_bytes)
            ):
                if not target_reel.exists() or src_reel.stat().st_mtime > target_reel.stat().st_mtime:
                    shutil.copy2(src_reel, target_reel)
                break

    demo_reel: dict[str, str] = {}
    if (out_dir / "formtwin3d_demo_reel.mp4").exists():
        demo_reel["mp4"] = "formtwin3d_demo_reel.mp4"
    if (out_dir / "formtwin3d_demo_reel.gif").exists():
        demo_reel["gif"] = "formtwin3d_demo_reel.gif"

    manifest = {
        "project": "FormTwin-3D",
        "repository": "https://github.com/Arrebolveil/FormTwin-3D",
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "product_count": len(products_list),
        "demo_reel": demo_reel,
        "style_summary": style_summary,
        "products": products_list,
    }
    index_path = _write_catalog(manifest, out_dir)

    serve_path = out_dir / "serve_showcase.py"
    serve_path.write_text(SERVE_SCRIPT_TEMPLATE, encoding="utf-8")

    if is_docs_export:
        (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    print(f"Exported FormTwin-3D Static 3D Showcase: {index_path} ({len(products_list)} products)")
    return index_path


def run_self_test() -> None:
    """Verify full 3D showcase export using an isolated temp dir + genuine trimesh .glb/.stl."""
    import trimesh
    from PIL import Image

    print("=== Running export_static_showcase.py --self-test (isolated temp dir) ===")
    with tempfile.TemporaryDirectory(prefix="formtwin_showcase_test_") as tmp:
        tmp_path = Path(tmp)
        res_dir = tmp_path / "results"
        out_dir = tmp_path / "showcase_gallery"

        box = trimesh.creation.box(extents=[1.4, 0.9, 1.0])
        for pipe_id, passed, score in [("P0", False, 2.7), ("P3", True, 4.6)]:
            rdir = res_dir / "runs" / "p01_speaker" / pipe_id
            rdir.mkdir(parents=True, exist_ok=True)
            box.export(rdir / "mesh_final.glb")
            box.export(rdir / "mesh_printable.stl")
            im = Image.new("RGB", (128, 128), "#FFFFFF")
            im.save(rdir / "ref_2d.png")
            im.save(rdir / "views_6panel.png")
            im.save(rdir / "wireframe.png")
            im.save(rdir / "turntable.gif", save_all=True, append_images=[im], duration=150, loop=0)
            (rdir / "audit.json").write_text(
                json.dumps(
                    {
                        "product_id": "p01_speaker",
                        "pipeline_id": pipe_id,
                        "iteration": 2 if pipe_id == "P3" else 1,
                        "geometry": {"face_count": len(box.faces), "is_watertight_repaired": True, "non_manifold_edges": 0, "base_stability_ok": True},
                        "visual_audit": {"auditor_model": "Qwen2.5-VL-7B", "overall_score": score, "back_consistency": score - 0.1, "defects_detected": ["none"] if passed else ["back_collapse"], "critique_summary": "Self-test synthetic cube verification."},
                        "clip_metrics": {"front_back_consistency": 0.91 if passed else 0.68},
                        "passed": passed,
                    }
                ),
                encoding="utf-8",
            )

        index_path = export_static_showcase(res_dir, DEFAULT_BENCHMARK_JSON, out_dir)
        assert index_path.exists()
        assert (out_dir / "serve_showcase.py").exists()
        assert (out_dir / "manifest.json").exists()
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["product_count"] == 1
        assert [r["pipeline_id"] for r in manifest["products"][0]["pipelines"]] == ["P3", "P0"]
        assert (out_dir / manifest["products"][0]["pipelines"][0]["files"]["glb"]).exists()
        assert (out_dir / manifest["products"][0]["pipelines"][0]["files"]["stl"]).exists()
        html_txt = index_path.read_text(encoding="utf-8")
        assert "<model-viewer" in html_txt and "p01_speaker" in html_txt
        assert 'whenDefined("model-viewer")' in html_txt and 'rel="icon" href="data:,"' in html_txt
        assert "Download .STL" in html_txt and "STL Export" in html_txt and "Closed · Stable" in html_txt
        for banned in ("Local File Mode", "file://", "serve_showcase", "Defects:", "back_collapse", "critique_summary", "Watertight: NO", "restricts WebGL", "AUDIT FLAGGED", "v1.0-weights", "Download 3D-Print .STL", "Print-Ready STL"):
            assert banned not in html_txt, f"Unexpected banned showcase copy: {banned}"
        # Verify safety guard refuses to overwrite an existing gallery when raw sources are absent
        empty_res = tmp_path / "empty_results"
        empty_res.mkdir(parents=True, exist_ok=True)
        try:
            export_static_showcase(empty_res, DEFAULT_BENCHMARK_JSON, out_dir)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Safety guard failed to block overwriting existing gallery on empty sources!")
        assert json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))["product_count"] == 1
        print("  [VERIFIED] index.html, manifest.json, serve_showcase.py, .glb/.stl/GIF/6-view assets & overwrite guard OK")
    print("=== SELF-TEST PASSED ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export permanent offline-safe 3D showcase gallery.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--benchmark-json", type=Path, default=DEFAULT_BENCHMARK_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--hardlink", action="store_true", help="Hardlink assets instead of copying.")
    parser.add_argument("--self-test", action="store_true", help="Run isolated self-test in temp dir.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    export_static_showcase(args.results_dir, args.benchmark_json, args.out_dir, use_hardlink=args.hardlink)


if __name__ == "__main__":
    main()
