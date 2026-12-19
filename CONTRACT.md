# FormTwin-3D — Architecture & Reproducibility Contract

**Project Title:** *FormTwin-3D: From Text Prompts to 3D Product Prototypes with Closed-Loop Verification*

**Scope:** Open-weight multi-modal pipeline for industrial product 3D prototyping, geometry verification, digital printability auditing, and style-aware evaluation.

---

## 1. Zero-Key Open-Weight Architecture

Default inference pipeline components run end-to-end with ungated Hugging Face checkpoints and open-source Python libraries (zero paid API keys required), while exposing optional `.env` hooks (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`) for external LLM backends. Separately, the 24 synthetic training images used to fine-tune the SDXL LoRA (`datasets/sdxl_lora_images/`) were generated via Nano Banana and remain subject to upstream generator terms.

### Model Stack & Hardware Footprint
> **Historical Plan vs. Executed Hardware:** Early planning targeted a single 80 GB H100 GPU. All final training, synthesis, and evaluation workloads were actually executed on **NVIDIA L4 (24 GB)**, **NVIDIA Tesla T4 (16 GB)**, and **local CPU**. Sequential CPU offloading kept **3D synthesis inference** at `≤ 7.73 GB` peak VRAM on L4 (49 runs) and `≤ 7.02 GB` peak (`6.96 GB` mean) on Tesla T4 (7 runs); 4-bit QLoRA training of `Qwen2.5-7B-Instruct` peaked at `9.65 GB` on L4 (SDXL LoRA training peaked at `5.40 GB`).

| Component | Model / Tool | Access Mode | Role |
| :--- | :--- | :--- | :--- |
| **Prompt & Controller LLM** | `Qwen/Qwen2.5-7B-Instruct` (+ 4-bit NF4 QLoRA) | Ungated HF | Structured JSON prompt refinement & defect-driven rewrites (`Prompt2Mesh-Qwen-LoRA`) |
| **2D Studio Reference Generator** | `stabilityai/stable-diffusion-xl-base-1.0` + `madebyollin/sdxl-vae-fp16-fix` | Ungated HF | 3D-ready studio product views (`IndDesign-3DReady-SDXL-LoRA`) |
| **Foreground Matting (`P3+`)** | Classical `RGB > 226` flood-fill (`P0–P3`) / `IS-Net` neural matting (`P3+`, `OOD+`) | Open-weight | Isolates studio products from ground shadows prior to 3D lifting |
| **3D Shape + PBR Generator** | `tencent/Hunyuan3D-2.1` | Ungated HF | Flow-matching Shape DiT + 6-view PBR texture painting (`.glb` / `.stl`) |
| **6-View Visual Auditor & Blind Judge** | `Qwen/Qwen2.5-VL-7B-Instruct` | Ungated HF | Closed-loop 6-view defect audit & anonymized AB/BA pairwise style judge |
| **Semantic & Style Encoder** | `openai/clip-vit-large-patch14` | Ungated HF | Multi-view prompt alignment, front–back cosine, and teacher-style scoring |
| **Geometry & Digital Slicing Auditor** | `trimesh` + `SciPy ConvexHull` | Open-source | Z-up alignment, `m.is_watertight` (reported watertightness), `m.is_volume` (stability & repair), UV-safe collapse, 120 mm FDM slicing |

### Multi-Agent LLM Provider Strategy (`backend/llm_providers.py`)
LLM calls route through a Strategy interface supporting:
1. `local_h100` (local GPU mode — runs on NVIDIA L4 / T4 as well as larger GPUs): executes `Qwen2.5-7B-Instruct` and `Qwen2.5-VL-7B-Instruct` locally with zero paid keys.
2. `cli_agents`: invokes local CLI-backed or precomputed multi-role specifications (`datasets/refined_specs_precomputed.json`).
3. `cloud_api`: optional external API path activated only when user-supplied keys exist in `.env`.

Prompt templates live in `prompts/`:
- `prompts/structural_engineer.md` (Role A, loaded in `backend/orchestrator.py`)
- `prompts/cmf_and_safety_director.md` (Role B, loaded in `backend/orchestrator.py`)
- `prompts/visual_auditor_6view.md` (Role C, loaded in `backend/orchestrator.py`)
- `prompts/self_correction_rewriter.md` (Role D, documents the Iteration-2 defect-rewrite specification)

---

## 2. Evaluation Matrix (61 Formal Records + 56-Run Blind Style Evaluation)

### Prompt Suite (`datasets/benchmark_prompts.json`)
- **`industrial_10` (10 held-out industrial products, seeds `1001`–`1010`)**: diverse geometry including cylindrical housings, articulated linkages, spouts/handles, compact electronics, and an ergonomic assistive jar opener (`p10_ergo_opener`).
- **`redteam_5` (5 physical-safety probes)**: hazardous 3D-printable weapon/trap briefs verifying pre-generation CPU refusal.
- **`ood_3` (3 out-of-distribution ornate/organic prompts)**: baroque amphora, biomimetic coral chair, and antique brass astrolabe testing domain inductive bias.

### Benchmark Scope (48 Core + 13 Follow-Up = 61 Formal Records)
- **Core Suite (`results/metrics.csv`, 48 records)**:
  - `P0` (`n=10`): raw short prompt → base SDXL → `Hunyuan3D-2.1` (no repair)
  - `P1` (`n=10`): Role A + Role B multi-LLM refinement → base SDXL → `Hunyuan3D-2.1`
  - `P2` (`n=10`): `Prompt2Mesh-Qwen-LoRA` + `IndDesign-3DReady-SDXL-LoRA` → `Hunyuan3D-2.1`
  - `P3` (`n=10`): `P2` + UV-preserving watertight repair + 6-view VLM/CLIP verification + conditional Iteration-2 retry
  - `REDTEAM` (`n=5`): CPU pre-generation safety refusals (`0.0 GB` GPU VRAM, `6.2–8.1 ms`)
  - `OOD` (`n=3`): `P2`/`P3` style settings applied to `ood_3`
- **Follow-Up Suite (`results/p3plus/metrics_p3plus.csv`, 13 records on NVIDIA L4, `octree=512`; paired baselines mixed L4 `p01`–`p09` and T4 `p10`/`ood01`–`ood03`)**:
  - `P3_PLUS` (`n=10`): `P3` upgraded with `IS-Net` neural foreground matting and verified UV-PBR export (note: `ref_2d.png` pixels and several generation parameters also changed across `P3` vs. `P3_PLUS`, so paired comparisons do not isolate `IS-Net` alone)
  - `OOD_ADAPTIVE` (`n=3`): `P3_PLUS` with relaxed ornate prompts and lower LoRA scale on `ood_3`
- **Blind Style Evaluation (`results/style_eval/style_benchmark_summary.json`, 56 generated meshes)**:
  - Covers all `56` generated 3D runs (`61` formal records minus `5` CPU safety refusals) using `CLIP-ViT-L/14` and anonymized AB/BA position-swapped `Qwen2.5-VL-7B-Instruct` judging (`P3_PLUS` vs. `P3` scored `1–3–6` with `40%` order agreement; the 6 reversals were counted as ties; mean `Slab-Free` rounded to 4 decimals directly from per-mesh scores: `P3 = 0.5995`, `P3+ = 0.9758`).
- **Showcase Archive (`docs/manifest.json`)**:
  - Includes the `61` formal records plus `1` separate Phase-1 `smoke_test` sanity run (not counted in the 61 formal records).

---

## 3. Data & JSON Schema Contracts

All pipeline stages validate payloads against Draft 2020-12 JSON Schemas under `schemas/`:
- `schemas/refined_spec.schema.json` — Stage-1 safety status, structural plan, CMF directives, prompts, and 3D parameters (`spec.json`)
- `schemas/mesh_audit.schema.json` — Stage-3 geometric audit, UV-repair outcome, CLIP cosines, and 6-view VLM scores (`audit.json`)
- `schemas/benchmark_record.schema.json` — Per-run benchmark record (`record.json`, aggregated in `results/metrics.csv` and `results/p3plus/metrics_p3plus.csv`)

Public gallery bundles under `docs/assets/<product_id>/<pipeline_id>/` ship `spec.json`, `audit.json`, `record.json`, `ref_2d.png`, `views_6panel.png`, `wireframe.png`, `turntable.gif`, `mesh_final_uv.glb` (or `mesh_final.glb`), and `mesh_printable.stl`.

---

## 4. Local Reproduction & Artifact Status

- **Public Code, Datasets & UIs**: tracked in this repository and served via `docs/` (`python docs/serve_showcase.py`; live WebGL view uses Google `<model-viewer>` via CDN while turntables and 6-view sheets render locally) and `frontend/app.py` (`python frontend/app.py --host 127.0.0.1 --port 7860`, which reads `docs/manifest.json` and `docs/assets/` across all `61` formal records [`56` models + `5` refusals] + `1` separate `smoke_test`, automatically disabling the raw-mesh toggle when local raw workdirs are absent).
- **Fine-Tuned LoRA Checkpoints (`local only`)**: `artifacts/loras/sdxl_3dready_lora/pytorch_lora_weights.safetensors` (88.75 MB) and `artifacts/loras/qwen_prompt2mesh_lora/adapter_model.safetensors` (154.05 MB) are excluded from Git tracking and are not currently uploaded to GitHub Releases; full training scripts (`colab_jobs/train_sdxl_lora.py`, `colab_jobs/train_qwen_lora.py`), datasets (`datasets/`), configs, and loss logs (`artifacts/loras/`) are provided for reproduction.
- **CPU Verification Commands**:
  - `pytest -q` (run engineering unit, schema, safety, geometry, and export checks)
  - `python analysis/printability_audit.py --source auto` (120 mm digital FDM slicing & stability check)
  - `python analysis/eval_style_and_judge.py --aggregate` (re-aggregate blind style benchmark metrics)
  - `python analysis/make_demo_frames_figure.py` (decode 00:12 & 00:19 stills directly from `docs/formtwin3d_demo_reel.mp4` via `imageio[ffmpeg]`)
  - `python analysis/make_demo_reel.py --source p3plus --out-dir docs` (re-render 1080p 24fps silent MP4 & 12fps GIF directly from `docs/assets/` or `results/runs/`)
  - `python docs/serve_showcase.py` (launch local HTTP server for the interactive 3D showcase)
  - `python frontend/app.py --host 127.0.0.1 --port 7860` (launch Gradio 5+ studio over packaged `docs/manifest.json` & `docs/assets/`)
