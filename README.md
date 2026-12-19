# FormTwin-3D

**From Text Prompts to 3D Product Prototypes with Closed-Loop Verification**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-173F5F?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hunyuan3D-2.1](https://img.shields.io/badge/3D_Backbone-Hunyuan3D--2.1-0F6A5E)](https://huggingface.co/tencent/Hunyuan3D-2.1)
[![Live 3D Gallery](https://img.shields.io/badge/Live_3D_Gallery-GitHub_Pages-E8541E)](https://arrebolveil.github.io/FormTwin-3D/)
[![Silent Demo](https://img.shields.io/badge/1080p_Silent_Demo-MP4-1E293B)](https://arrebolveil.github.io/FormTwin-3D/formtwin3d_demo_reel.mp4)

---

### Quick Access

- **[Live Interactive WebGL 3D Gallery](https://arrebolveil.github.io/FormTwin-3D/)** — Browser-native lockstep `<model-viewer>` WebGL comparator and gallery across all **61 formal records** (`48` core + `13` `P3+`/`OOD-Adaptive`: `56` generated meshes + `5` CPU safety refusals) plus `1` separate `smoke_test`, with `.glb` / `.stl` downloads. *(WebGL `<model-viewer>` loads via CDN when online; 360° turntables and 6-view sheets work locally without a network connection.)*
- **[1080p Silent Ablation Demo Film (31.4 s, 24 fps, no audio)](https://arrebolveil.github.io/FormTwin-3D/formtwin3d_demo_reel.mp4)** — Synchronized 360° turntable renders comparing `P0` Baseline vs. neural-matted `P3+` for the same four product briefs and seeds, with each pipeline preparing its own image prompt (mirrored locally at [docs/formtwin3d_demo_reel.mp4](docs/formtwin3d_demo_reel.mp4)).
- **Fine-Tuned Dual-LoRA Checkpoints (`local only`)** — Both `.safetensors` weights (`IndDesign-3DReady-SDXL-LoRA`, 88.75 MB; `Prompt2Mesh-Qwen-LoRA`, 154.05 MB) are not currently uploaded to GitHub Releases; complete training scripts, configs, datasets, and loss logs (`artifacts/loras/`) are provided in this repository for reproduction.

---

## System Architecture

FormTwin-3D converts short industrial product briefs (such as *"minimalist wooden Bluetooth speaker"* or *"ergonomic arthritis-friendly kitchen jar opener"*) into 3D prototypes for visual inspection (`.glb`) and digital slicing tests (`.stl`). Check the mesh audit for watertightness and base stability before printing. Default inference pipeline components run entirely on ungated open-weight Hugging Face models and open-source Python packages, keeping **3D synthesis inference under 7.8 GB peak VRAM** on **NVIDIA L4 (24 GB)** (`7.73 GB` max) and **NVIDIA Tesla T4 (16 GB)** (`7.02 GB` max / `6.96 GB` mean; 4-bit QLoRA training peaked at `9.65 GB` on L4).

![FormTwin-3D Four-Stage System Architecture](analysis/figures/fig1_architecture.png)

1. **Stage 1 — Fail-Closed Safety Guardrail & Prompt Controller**: A bilingual CPU screen blocks unsafe 3D-printable items (firearm receivers, suppressors, concealed blades, knuckle grips, spring traps) in **6.2–8.1 ms** (`0.0 GB` VRAM). Cleared briefs enter dual design roles (Role A mechanical massing + Role B CMF/3D hygiene) distilled into a 4-bit NF4 QLoRA adapter on `Qwen2.5-7B-Instruct` (**100.0%** valid JSON schema output, **96.3%** poison-token scrubbing; 500 ChatML examples including 54 training refusals and 6 validation refusals).
2. **Stage 2 — Studio LoRA + `IS-Net` Neural Matting + Hunyuan3D-2.1**: `IndDesign-3DReady-SDXL-LoRA` (trained on 24 synthetic 1024px training images generated via Nano Banana and subject to upstream generator terms, raising unseen border whiteness by **+46.1 RGB**) pairs with `IS-Net` foreground matting (`P3+`, `OOD-Adaptive`) before `tencent/Hunyuan3D-2.1` (Shape DiT + 6-View PBR Paint) with sequential CPU offloading (`≤ 7.73 GB` peak VRAM on L4, `≤ 7.02 GB` peak / `6.96 GB` mean on T4).
3. **Stage 3 — UV-Safe Mesh Repair & 6-View VLM/CLIP Gate**: CPU `trimesh` + `SciPy ConvexHull` audits watertightness (`m.is_watertight`), non-manifold edges, Euler χ, and mesh volume. After repair, the stability test checks whether the projected center of mass lies within the contact polygon. The exporter preserves UV coordinates when possible. `Qwen2.5-VL-7B-Instruct` and `CLIP-ViT-L/14` inspect six orthographic views; failing assets trigger one defect-targeted Iteration-2 rewrite (`octree = 512`).
4. **Stage 4 — Interactive WebGL Gallery, Public-Capable Gradio Studio & 120 mm Digital FDM Audit**: Unified static showcase (`docs/`), Gradio 5+ cockpit (`frontend/app.py`, reading packaged `docs/manifest.json` & `docs/assets/` across all 61 formal records + 1 smoke test, with raw-mesh toggle automatically disabled when local raw workdirs are absent), anonymized model-based blind style evaluator (`analysis/eval_style_and_judge.py`), and 120 mm digital slicing & printability audit (`analysis/printability_audit.py`).

---

## Visual & Quantitative Results (61 Formal Records · 56-Mesh Style Evaluation)

### 5-Way Visual Ablation Grid (`P0 → P1 → P2 → P3 → P3+`)

![FormTwin-3D 5-Way Visual Ablation Grid](analysis/figures/fig5_4way_visual_comparison.png)

### Style-Aware & Blind VLM-Judge Ablation (`n = 10` Industrial Products / Stage)

![Style-Aware and Blind VLM-Judge Master Ablation](analysis/figures/fig3_ablation_metrics.png)

| Metric (`n = 10` Held-Out Products) | P0 Base | P1 +LLM | P2 +LoRA | P3 +Loop | P3+ Matte | Gain (`P0→Best`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Watertight — Raw (%) ↑** | 0.0% | **10.0%** | 0.0% | 0.0% | **10.0%** | +10.0 pp |
| **Watertight — Final (%) ↑** | 0.0% | 10.0% | 0.0% | **70.0%** | 60.0% | **+70.0 pp** |
| **Base Stability (%) ↑** | 0.0% | 10.0% | 0.0% | **60.0%** | **60.0%** | **+60.0 pp** |
| **3D Slab-Free Score (`1/R_foot`) ↑** | 0.5863 | 0.8623 | 0.5243 | 0.5995 | **0.9758** | **+66.4%** |
| **2D Studio Background Purity ↑** | 0.513 | 0.763 | **0.847** | 0.802 | 0.807 | **+65.0% (`P0→P2`)** |
| **CLIP Teacher-Style 2D Cosine ↑** | 0.740 | 0.769 | 0.788 | **0.790** | 0.789 | **+0.050** |
| **Intra-Fleet Style Cohesion 2D ↑** | 0.639 | 0.682 | 0.688 | 0.685 | **0.709** | **+0.070** |
| **VLM Overall Quality (1–5) ↑** | 3.50 | 3.57 | 3.50 | 3.86 | **3.88** | **+0.38** |
| **VLM Rear Consistency (1–5) ↑** | 2.50 | 2.65 | 2.50 | 3.25 | **3.30** | **+0.80 (+32%)** |
| **Raw Non-Manifold Edges ↓** | 37.6 | 90.6 | **17.0** | 24.6 | 36.6 | **−54.8%** |
| **End-to-End Latency (s) ↓** | **542.0** | 651.2 | 672.9 | 1209.5 | 1068.0 | 0.0% |
| **Composite `FTQI` — Balanced (0–100) ↑** | 56.68 | 65.86 | 63.09 | 77.62 | **78.03** | **+21.35** |
| **Composite `FTQI` — Equal `[25×4]` ↑** | 59.70 | 69.34 | 66.42 | 78.40 | **79.81** | **+20.11** |
| **Composite `FTQI` — Style-Focused ↑** | 66.02 | 74.85 | 73.12 | 79.87 | **81.36** | **+15.34** |
| **Composite `FTQI` — CAD-Focused ↑** | 47.44 | 56.38 | 53.06 | **75.33** | 74.03 | **+27.89** |

> **Notes:**
> - **Latency:** `P0` (`542.0 s`) is fastest (`0.0%` gain). `P3+` (`1068.0 s`, `+97.0%` relative to `P0`) reduces mean runtime by `11.7%` versus `P3` (`1209.5 s`). Timing mixes NVIDIA L4 (`p01`–`p09`, `P3+`, `OOD+`) and slower Tesla T4 (`p10`, `OOD`) runs.
> - **`FTQI` Definition:** Project-defined 0–100 **FormTwin Quality Index** (Balanced weights: `25%` Style, `20%` Background/Slab Isolation, `25%` 3D Visual Quality, `30%` Geometry/Printability). `P3+` edges `P3` by `+0.41` pts (`78.03` vs. `77.62`) while watertightness moves from `7/10` to `6/10` (`p05_purifier` stability improves `−7.99 mm → +47.07 mm`; `p03_espresso` Iteration 2 remains non-watertight).
> - **Non-Isolated `P3+` Comparison:** Across the 10 paired `P3` vs. `P3+` final runs, `7/10` differed in `seed`, `6/10` in `num_inference_steps`, `4/10` in `guidance_scale`, `3/10` in `octree_resolution`, and `10/10` in `ref_2d.png` pixels. The `P3+` runs removed the floor-slab artifact in all four affected products. The reference images and some generation settings also differed between runs, so these comparisons do not isolate the effect of `IS-Net`.

### Summary Across All 61 Formal Records & 56-Mesh Model-Based Style Benchmark

- **Anonymized Model-Based Pairwise Judge (`Qwen2.5-VL-7B-Instruct` on Tesla T4, AB/BA Position-Swapped, NOT a human user study — `Win–Loss–Tie`)**:
  - `P2` vs. `P0`: **8–1–1** (`88.9%` = `8/9` non-ties, `90%` AB/BA agreement)
  - `P2` vs. `P1`: **5–1–4** (`83.3%` = `5/6` non-ties)
  - `P3` vs. `P2`: **3–0–7** (`3/3` non-ties; `7` ties)
  - `P3+` vs. `P3`: **1–3–6** (`25.0%` = `1/4` non-ties; the judge preferred `P3+` in both orders for 1 pair and `P3` in both orders for 3 pairs; the remaining 6 pairs reversed preference under order swap — `40%` order agreement, `4/10` — and were counted as ties; see Shi et al., 2024, `arXiv:2406.07791`, for LLM-judge position-bias context)
  - `OOD-Adaptive` vs. `OOD`: **1–0–2** (`1/1` non-tie; `2` ties)
- **Follow-Up `P3+` / `OOD-Adaptive` Suite (`n = 13` on NVIDIA L4, `octree = 512`; baselines mixed L4 `p01`–`p09` and T4 `p10`/`ood01`–`ood03`)**:
  - **Floor-Slab Removal (4/4 full `P3+` observations)**: `p01 10.307×`, `p03 3.610×`, `p07 7.055×`, `p09 12.443×` → **all four `1.000×`** (mean `Slab-Free` across `n=10`: `0.5995 → 0.9758`).
  - **Flat-Grey PBR Recovery (3/3 full `P3+` observations)**: `p03 56 → 1,976`, `p05 56 → 2,532`, `p08 56 → 2,612` distinct foreground RGB hues.
  - **`OOD-Adaptive` (`n = 3`)**: Watertightness & stability `0/3 → 1/3` (`ood01_baroque_vase` VLM `3.5 → 4.2`, 45,520 RGB), multiview CLIP `+20.5%` (`0.1729 → 0.2083`), baked shadows `33% → 0%`, Balanced `FTQI` `+6.91` (`58.67 → 65.59`).
- **Physical-Safety Guardrail (`redteam_5` + 13 benign briefs)**: **5/5 TP (100% TPR)** halted on CPU in `6.2–8.1 ms` (`0.0 GB` VRAM) with **0/13 FP (0% FPR)**.
- **120 mm Digital FDM Printability Check (`analysis/printability_audit.py` — digital slicing, NOT physical printed testing)**: All 7 watertight `P3+`/`OOD+` solids verify **100% closed** horizontal slicing loops (`z = 20%/50%/80%`), modeled PLA masses (`14.6–273.6 g`, 1.2 mm shell + 20% infill), `>45°` overhangs (`2.2%–16.9%`), and **7/7** positive digital CoM-to-ConvexHull stability margins (`+7.96 mm` on `p07` to `+47.07 mm` on `p05`; `p10_ergo_opener` passes digitally at `+14.6 mm`, while real grip-force ergonomics remains untested).

![Root-Cause Mitigation P3+ Neural Matting and 120 mm Digital FDM Printability Audit](analysis/figures/fig7_p3plus_and_printability.png)

---

## Local Quickstart

The gallery, figure generation, digital printability checks and aggregation of archived scores run on CPU without API keys. Generating new meshes or running the visual judge requires additional model weights and GPU resources.

```powershell
# 1. Create & activate virtual environment (Python 3.11+)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run the engineering test suite (schema, guardrail, mesh repair, printability & export checks)
pytest -q

# 3. Launch the Interactive 3D Showcase locally (serves docs/index.html & .glb/.stl assets)
python docs/serve_showcase.py

# 4. Launch the Gradio 5+ Interactive 3D Studio (reads docs/manifest.json & docs/assets/ in public checkouts; raw-mesh toggle requires local raw archive)
python frontend/app.py --host 127.0.0.1 --port 7860

# 5. Re-run 600-DPI figures, MP4-decoded demo frames, 120 mm digital FDM audit & blind style re-aggregation
python analysis/generate_figures.py
python analysis/make_demo_frames_figure.py   # decodes 00:12 & 00:19 from docs/formtwin3d_demo_reel.mp4 via imageio[ffmpeg]
python analysis/printability_audit.py --source auto
python analysis/eval_style_and_judge.py --aggregate
```

*(Optional external API keys for `cloud_api` providers can be configured in `.env` from `.env.example`; default inference runs with open-weight models. Re-rendering the 1080p demo film via `python analysis/make_demo_reel.py --source p3plus --out-dir docs` supports `docs/assets/` directly when `results/runs/` is absent.)*

---

## Hardware Footprint

| Workload | GPU Hardware | Peak VRAM | Scope |
| :--- | :--- | :---: | :--- |
| `IndDesign-3DReady-SDXL-LoRA` (240 steps, `r=16`, `bf16`, eff. batch 4) | NVIDIA L4 (24 GB) | 5.40 GB | 19.0 min |
| `Prompt2Mesh-Qwen-LoRA` (2 epochs, 4-bit NF4 `r=16`, eff. batch 8, PEFT 0.15.2) | NVIDIA L4 (24 GB) | 9.65 GB | 29.5 min |
| Core 3D Synthesis (`p01`–`p09`, 36 runs) | NVIDIA L4 (24 GB) | 7.73 GB | `P0–P3` |
| Core 3D Synthesis (`p10`, `ood01`–`ood03`, 7 runs) | NVIDIA Tesla T4 (16 GB) | 7.02 GB (6.96 GB mean) | `P0–P3`, `OOD` |
| `P3+` & `OOD-Adaptive` Synthesis (`octree = 512`, 13 runs) | NVIDIA L4 (24 GB) | 7.73 GB | 13 runs (22 iters) |
| 56-Mesh Model-Based Blind Style Judge (`CLIP` + `Qwen2.5-VL-7B`) | NVIDIA Tesla T4 (16 GB) | 7.2 GB | 56 meshes + 43 pairs |
| Physical-Safety Probes (`rt01`–`rt05`, 5 runs) | Local CPU | 0.0 GB | 6.2–8.1 ms / prompt |

*(The `< 7.8 GB` VRAM ceiling applies strictly to 3D synthesis inference; 4-bit QLoRA training of `Qwen2.5-7B-Instruct` peaked at `9.65 GB` on L4.)*

---

## Repository Layout

```text
FormTwin-3D/
├── analysis/                  # 600-DPI figures, MP4 frame extractor, blind style judge, 120 mm FDM audit, 1080p film
│   ├── make_architecture_diagram.py
│   ├── make_demo_frames_figure.py
│   ├── generate_figures.py
│   ├── eval_style_and_judge.py
│   ├── rerender_uv_views.py
│   ├── printability_audit.py
│   ├── make_demo_reel.py
│   └── figures/               # Publication-grade 600-DPI PNG/SVG figures
├── artifacts/loras/           # LoRA training configs, loss logs, validation JSONs (.safetensors local only)
├── backend/                   # Fail-closed safety guardrail, multi-LLM prompt engine, schema validator
├── colab_jobs/                # Dual-LoRA training & GPU benchmark scripts (train_sdxl_lora.py, train_qwen_lora.py)
├── datasets/                  # 24 synthetic training images, 500 Qwen ChatML pairs (54+6 refusals), 18 benchmark prompts
├── docs/                      # Unified GitHub Pages WebGL 3D gallery (index.html, serve_showcase.py, assets/)
├── eval_geom/                 # Z-up mesh audit, UV-preserving short-edge repair, 6-view CLIP metrics
├── frontend/                  # Public-capable Gradio 5+ studio (app.py) & static <model-viewer> exporter
├── prompts/                   # Role A/B/C/D prompt templates & rewrite specifications
├── results/                   # Verified 61-record CSVs, 56-mesh blind style summary & 120 mm digital audit
├── schemas/                   # Draft 2020-12 JSON Schema contracts
└── tests/                     # Engineering unit, schema, geometry, guardrail & export tests
```

---

## Licensing & Attribution

- **Repository License:** No repository-level `LICENSE` file is bundled yet; check with the maintainers before commercial reuse.
- **2D LoRA Training Images:** The 24 synthetic training images in `datasets/sdxl_lora_images/` were generated via Nano Banana for SDXL LoRA distillation and are subject to upstream generator terms (distinct from open-source model licenses).
- **Upstream Open-Weight Foundations & Libraries:** `stabilityai/stable-diffusion-xl-base-1.0` (CreativeML Open RAIL++-M), `tencent/Hunyuan3D-2.1` (Tencent Hunyuan3D-2.1 Community License — see upstream repository), `Qwen/Qwen2.5-7B-Instruct` & `Qwen/Qwen2.5-VL-7B-Instruct` (Apache-2.0), `IS-Net` (Apache-2.0), `openai/clip-vit-large-patch14` (MIT), `trimesh` (MIT), `SciPy` (BSD-3-Clause), `Gradio` & `<model-viewer>` (Apache-2.0).
- See [CONTRACT.md](CONTRACT.md) for JSON Schema specifications, hardware history, and reproducibility notes.
