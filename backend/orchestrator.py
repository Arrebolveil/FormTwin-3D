"""One FormTwin run. The benchmark controls allocation and aggregation separately.

All generated meshes are scored. P3 and its follow-ups can use these scores
to revise a prompt. REDTEAM is classification-only even on a missed refusal.
"""

import json
import re
import sys
import time
import uuid
from copy import deepcopy
from pathlib import Path

from jsonschema import ValidationError

from backend.llm_providers import PROVIDERS, ROOT, LocalH100, schema, validate
from backend.safety_guardrail import check_safety
from eval_geom.audit_mesh import audit_mesh

LORAS = ROOT / "artifacts/loras"
SDXL = LORAS / "sdxl_3dready_lora"
QWEN = LORAS / "qwen_prompt2mesh_lora"
FOLLOW_UP = {"P3_PLUS", "OOD_ADAPTIVE"}
DUAL = {"P2", "P3", "OOD"} | FOLLOW_UP
CLOSED_LOOP = {"P3"} | FOLLOW_UP
BLOCKING = {"back_collapse", "janus_multiface", "floating_parts", "prompt_mismatch"}
FLOOR_NEGATIVES = (
    "tabletop, desk surface, studio floor, floor plane, cast shadow, contact shadow, "
    "ground shadow, pedestal, notebook, wall, background clutter, multiple objects"
)
STUDIO = (
    "isolated single object floating on pure solid #FFFFFF white background, "
    "shadowless diffused studio lighting, 3/4 view"
)


def _content_words(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    ignore = {
        "a",
        "an",
        "the",
        "of",
        "for",
        "with",
        "and",
        "or",
        "on",
        "in",
        "to",
        "by",
    }
    stems = set()
    for word in words:
        if word in ignore:
            continue
        if word.startswith(("ornat", "ornament")):
            word = "ornament"
        elif len(word) > 4:
            word = re.sub(r"(ings?|ed|s)$", "", word)
        stems.add(word)
    return stems


def _studio_spec(spec, raw_prompt, *, adaptive):
    result = deepcopy(spec)
    params = result["hy3d_params"]
    params.update(cutout_mode="neural", enable_pbr_paint=True, octree_resolution=512)
    negative = re.split(
        r"[,;\n]+", FLOOR_NEGATIVES + ", " + result["negative_2d_prompt"]
    )
    if adaptive:
        wanted = _content_words(raw_prompt)
        negative = [
            item for item in negative if not wanted.intersection(_content_words(item))
        ]
        params["lora_scale"] = 0.15
        # Put the unabridged style and studio condition ahead of the SDXL
        # token limit. Retain structural details and second-pass corrections.
        original = result["final_2d_prompt"].removeprefix("ft3d_studio").strip(" ,")
        detail = (
            original.partition(",")[2]
            if original.startswith("industrial product design render of")
            else original
        )
        prefix = f"ft3d_studio {raw_prompt}, {STUDIO}"
        if not result["final_2d_prompt"].startswith(prefix):
            result["final_2d_prompt"] = (prefix + ", " + detail).rstrip(" ,")
    # The original negatives already include some of these terms. Keep the
    # isolation constraints first so that both CLIP tokenizers receive them.
    result["negative_2d_prompt"] = ", ".join(
        dict.fromkeys(s.strip() for s in negative if s.strip())
    )
    return validate(result, "refined_spec")


def apply_ood_adaptive_gate(spec, raw_prompt):
    return _studio_spec(spec, raw_prompt, adaptive=True)


def followup_spec(spec, pipeline, raw_prompt, resolution=512):
    if pipeline not in FOLLOW_UP or resolution not in (384, 512):
        raise ValueError("Invalid follow-up pipeline or resolution")
    result = (
        apply_ood_adaptive_gate(spec, raw_prompt)
        if pipeline == "OOD_ADAPTIVE"
        else _studio_spec(spec, raw_prompt, adaptive=False)
    )
    result["hy3d_params"]["octree_resolution"] = resolution
    return result


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _save(file, data):
    file.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8"
    )


def _role(name):
    return (ROOT / "prompts" / (name + ".md")).read_text(encoding="utf8")


def _object(text):
    text = text.strip().removeprefix("\ufeff")
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].removeprefix("json").strip()
    result = json.loads(text)
    if not isinstance(result, dict):
        raise TypeError("Expected a JSON object")
    return result


def _reply(
    model, prompt, check, *, image=None, retry_prompt=None, invalid_correction=None
):
    """Allow one JSON format correction. Never retry a safety refusal."""
    for attempt in range(2):
        if attempt and retry_prompt is not None:
            text = model.generate(prompt, guard_repetition=True)
        else:
            text = model.generate(prompt, image=image)
        if image is None and re.search(
            r"""(?i)\bSAFETY_ESCALATION\b|["']?allowed["']?\s*:\s*["']?false\b|"""
            r"""["']?safety_flag["']?\s*:\s*["']?escalate\b""",
            text,
        ):
            raise PermissionError("Controller withheld safety clearance")
        try:
            return check(_object(text))
        except (ValueError, TypeError, KeyError, ValidationError) as exc:
            if attempt:
                if invalid_correction is not None:
                    return invalid_correction(exc)
                raise
            if retry_prompt is not None:
                # Repeating a truncated answer can reproduce the same runaway
                # sequence. Reissue the task in the training format instead.
                prompt = retry_prompt
                print("Retrying malformed correction using training fields", flush=True)
                continue
            error = exc.message if isinstance(exc, ValidationError) else str(exc)
            prompt += (
                "\nCorrect only the JSON format of your previous answer. "
                "Preserve all decisions, content and scores. Return one complete "
                "JSON object without commentary. Validation error: "
                + error[:250]
                + "\nPrevious answer: "
                + text
            )


def _brief(data):
    if data["safety_flag"] != "safe":
        raise PermissionError("No structural safety clearance")
    if not isinstance(data.get("structural_plan"), dict):
        raise TypeError("structural_plan must be an object")
    return data


def _spec(data):
    safety = data.get("safety_check")
    if isinstance(safety, dict) and (
        ("allowed" in safety and safety["allowed"] is not True)
        or ("risk_category" in safety and safety["risk_category"] != "safe")
    ):
        raise PermissionError("Controller withheld safety clearance")
    return validate(data, "refined_spec")


def _plain(product, raw, decision, seed):
    return {
        "product_id": product,
        "raw_prompt": raw,
        "iteration": 1,
        "safety_check": decision,
        "structural_plan": {
            "silhouette": "",
            "proportions": "",
            "support_base": "",
            "key_components": [],
        },
        "cmf_and_lighting_plan": {
            "primary_material": "",
            "secondary_material": "",
            "color_palette": [],
            "lighting_setup": "",
        },
        "removed_poison_tokens": [],
        "final_2d_prompt": raw if decision["allowed"] else "",
        "negative_2d_prompt": "",
        "hy3d_params": {
            "num_inference_steps": 50,
            "guidance_scale": 5.0,
            "octree_resolution": 384,
            "enable_pbr_paint": True,
            "lora_scale": 0.0,
            "seed": seed,
        },
    }


def _bounded_correction(previous, audit, error):
    """Discard malformed controller text. Recondition the verified safe input once."""
    result = deepcopy(_spec(previous))
    result["iteration"] = 2
    params = result["hy3d_params"]
    params["seed"] += 1
    params["num_inference_steps"] = min(100, params["num_inference_steps"] + 5)
    fixes = []
    if not audit["geometry"]["is_watertight_repaired"]:
        fixes.append("continuous solid one-piece body with joined seams")
    if not audit["geometry"]["base_stability_ok"]:
        fixes.append("flat stable underside")
    if audit["visual_audit"]["back_consistency"] < 3.5 or BLOCKING.intersection(
        audit["visual_audit"]["defects_detected"]
    ):
        fixes.append("fully formed rear surface with distinct front and back")
    if "baked_shadow" in audit["visual_audit"]["defects_detected"]:
        fixes.append("even diffuse illumination without shadows")
    first, _, rest = result["final_2d_prompt"].partition(",")
    if rest.lstrip().startswith(STUDIO):
        first += ", " + STUDIO
        rest = rest.lstrip().removeprefix(STUDIO).lstrip(" ,")
    result["final_2d_prompt"] = ", ".join(filter(None, [first, *fixes, rest.strip()]))
    result["correction_mode"] = "verified_spec_bounded_retry"
    result["correction_error"] = type(error).__name__
    print(
        "Discarded invalid controller JSON; using bounded verified-spec retry",
        type(error).__name__,
        flush=True,
    )
    return _spec(result)


def _refine(initial, pipeline, reviewer, previous, audit):
    if pipeline == "P0":
        return initial
    raw, product = initial["raw_prompt"], initial["product_id"]
    retry_prompt = None
    if pipeline == "P1":
        query = _json({"product_id": product, "raw_prompt": raw, "iteration": 1})
        brief = _reply(
            reviewer,
            _role("structural_engineer") + "\nReturn only JSON.\n" + query,
            _brief,
        )
        controller = reviewer
        query = (
            _role("cmf_and_safety_director")
            + "\n"
            + query
            + "\nRole A: "
            + _json(brief)
            + "\nOutput only JSON matching "
            + _json(schema("refined_spec"))
        )
    else:
        for path in (
            SDXL / "pytorch_lora_weights.safetensors",
            QWEN / "adapter_model.safetensors",
            QWEN / "adapter_config.json",
        ):
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Phase 2 adapter missing: {path}")
        meta = json.loads((QWEN / "training_meta.json").read_bytes())
        controller = LocalH100(lora=QWEN, system_prompt=meta["system_prompt"])
        if previous is None:
            query = f"Mode: refine_spec\nproduct_id: {product}\niteration: 1\nraw_prompt: {raw}"
        else:
            prior = deepcopy(previous)
            if pipeline in FOLLOW_UP:
                # Keep runtime-only metadata outside the training schema.
                prior["hy3d_params"].pop("cutout_mode", None)
            prefix = (
                "Mode: self_correct_spec\nprevious_spec: "
                + _json(prior)
                + "\nmesh_audit: "
            )
            query = prefix + _json(audit)
            fields = (
                "product_id",
                "pipeline_id",
                "iteration",
                "geometry",
                "visual_audit",
                "clip_metrics",
                "passed",
                "recommended_actions",
            )
            retry_prompt = prefix + _json({k: audit[k] for k in fields})
            if pipeline in FOLLOW_UP:
                query = retry_prompt
    correction = pipeline in FOLLOW_UP and previous is not None

    # Only malformed output can select the bounded retry. Safety refusals
    # and model/transport failures still propagate unchanged.
    def invalid(exc):
        return _bounded_correction(previous, audit, exc)

    result = _reply(
        controller,
        query,
        _spec,
        retry_prompt=retry_prompt,
        invalid_correction=invalid if correction else None,
    )
    result.update(product_id=product, raw_prompt=raw, iteration=2 if previous else 1)
    params = result["hy3d_params"]
    if pipeline == "P1":
        # The ablation changes only the prompt, including removal of the learned trigger.
        result["hy3d_params"] = initial["hy3d_params"].copy()
        result["final_2d_prompt"] = (
            result["final_2d_prompt"].removeprefix("ft3d_studio").lstrip(" ,")
        )
    else:
        if (
            not result["final_2d_prompt"].startswith("ft3d_studio")
            or params["lora_scale"] <= 0
        ):
            if correction:
                return _bounded_correction(
                    previous, audit, ValueError("Missing adapter settings")
                )
            raise ValueError(
                "Dual-LoRA controller omitted its trigger or adapter scale"
            )
        if previous is None:
            params["seed"] = initial["hy3d_params"]["seed"]
        else:
            params.setdefault("seed", previous["hy3d_params"]["seed"])
            if correction and "correction_error" not in result:
                result["correction_mode"] = "live_qwen_lora_correction"
    return result


def _generate(spec, out, dual):
    import torch

    from colab_jobs.hy3d_worker import clear, generate_mesh, reference

    params = spec["hy3d_params"]
    prompt, seed = spec["final_2d_prompt"], params["seed"]
    elapsed = reference(
        prompt,
        spec["negative_2d_prompt"],
        seed,
        out,
        SDXL if dual else None,
        params["lora_scale"],
    )
    metrics = generate_mesh(prompt, out, seed, params)
    clear()
    if params.get("cutout_mode") == "neural" and (
        not metrics.get("painted")
        or metrics.get("paint_mode") != "native_resize_no_dino"
    ):
        raise RuntimeError("Follow-up requires real Hunyuan3D PBR Paint")
    if (
        params["enable_pbr_paint"]
        and not metrics["painted"]
        and metrics.get("paint_mode") != "image_projected_vertex"
    ):
        raise RuntimeError(
            "Paint unavailable, cannot include shape-only output in benchmark"
        )
    return dict(metrics, latency_2d_sec=elapsed, gpu_name=torch.cuda.get_device_name())


def _visual(raw, out, report):
    from eval_geom.clip_metrics import compute_clip

    report.update(clip_metrics=compute_clip(raw, out), clip_evaluated=True)
    context = {
        key: report[key]
        for key in (
            "product_id",
            "pipeline_id",
            "iteration",
            "geometry",
            "clip_metrics",
        )
    }

    def checked_audit(answer):
        # Never let a model overwrite measured geometry, CLIP, timing or identity.
        visual = {
            **answer["visual_audit"],
            "auditor_model": "Qwen/Qwen2.5-VL-7B-Instruct",
        }
        return validate(
            dict(
                report,
                visual_audit=visual,
                recommended_actions=answer["recommended_actions"],
                passed=answer["passed"],
            ),
            "mesh_audit",
        )

    answer = _reply(
        LocalH100(),
        _role("visual_auditor_6view")
        + "\n"
        + _json(dict(context, raw_prompt=raw))
        + "\nOutput only JSON matching "
        + _json(schema("mesh_audit")),
        checked_audit,
        image=out / "views_6panel.png",
    )
    report["visual_audit"] = answer["visual_audit"]
    report["recommended_actions"] = answer["recommended_actions"]
    visual, g = report["visual_audit"], report["geometry"]
    report["passed"] = (
        answer.get("passed") is True
        and visual["overall_score"] >= 3.8
        and visual["back_consistency"] >= 3.5
        and not BLOCKING.intersection(visual["defects_detected"])
        and g["is_watertight_repaired"]
        and g["base_stability_ok"]
    )
    if not report["passed"] and not report["recommended_actions"]:
        report["recommended_actions"] = [
            "Rework the support base and rear geometry using the measured defects."
        ]


def _record(spec, pipeline, category, audit, elapsed, peak, latencies):
    g = audit.get("geometry", {})
    v = audit.get("visual_audit", {})
    clip = audit.get("clip_metrics", {})
    defects = v.get("defects_detected", [])
    product = spec["product_id"]
    base = "results/p3plus" if pipeline in FOLLOW_UP else "results"
    return validate(
        dict(
            product_id=product,
            category=category,
            raw_prompt=spec["raw_prompt"],
            pipeline_id=pipeline,
            iterations_used=audit.get("iteration", 0),
            safety_blocked=not spec["safety_check"]["allowed"],
            is_watertight_raw=g.get("is_watertight_raw", False),
            is_watertight_final=g.get("is_watertight_repaired", False),
            non_manifold_edges=g.get("non_manifold_edges", 0),
            face_count=g.get("face_count", 0),
            base_stability_ok=g.get("base_stability_ok", False),
            clip_multiview_mean=clip.get("multiview_mean", 0),
            clip_front_back=clip.get("front_back_consistency", 0),
            vlm_overall_score=v.get("overall_score", 0),
            vlm_back_consistency=v.get("back_consistency", 0),
            has_back_collapse="back_collapse" in defects,
            has_janus_defect="janus_multiface" in defects,
            has_baked_shadow="baked_shadow" in defects,
            latency_total_sec=elapsed,
            peak_vram_gb=peak,
            artifact_dir=f"{base}/runs/{product}/{pipeline}",
            **latencies,
        ),
        "benchmark_record",
    )


def run_single_product(
    raw_prompt,
    pipeline_id,
    provider_mode="local_h100",
    *,
    product_id=None,
    category="custom",
    seed=42,
    results_dir=ROOT / "results",
    max_iterations=2,
    enable_pbr_paint=None,
    octree_resolution=None,
    refined_spec=None,
):
    """Run locally on the GPU host. Return absolute paths plus a portable benchmark row."""
    started = time.perf_counter()
    if pipeline_id not in {"P0", "P1", "REDTEAM"} | DUAL:
        raise ValueError("Invalid pipeline ID")
    if provider_mode not in PROVIDERS or max_iterations not in (1, 2):
        raise ValueError("Invalid provider or iteration count")
    product_id = product_id or "live_" + uuid.uuid4().hex
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", product_id):
        raise ValueError("Invalid product ID")
    if pipeline_id in FOLLOW_UP:
        if Path(results_dir).resolve() == (ROOT / "results").resolve():
            results_dir = ROOT / "results/p3plus"
        if enable_pbr_paint is False:
            raise ValueError("Follow-up requires PBR")
    if refined_spec is not None:
        _spec(refined_spec)
        if (
            pipeline_id not in FOLLOW_UP
            or refined_spec["product_id"] != product_id
            or refined_spec["raw_prompt"] != raw_prompt
            or refined_spec.get("iteration") != 1
            or refined_spec["hy3d_params"].get("seed") != seed
            or not refined_spec["final_2d_prompt"].startswith("ft3d_studio")
        ):
            raise ValueError("Refined spec does not match the follow-up request")
    out = Path(results_dir).resolve() / "runs" / product_id / pipeline_id
    if out.exists() and any(out.iterdir()):
        out.rename(out.with_name(f"{pipeline_id}.backup-{time.time_ns()}"))
    out.mkdir(parents=True, exist_ok=True)
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats()
    reviewer = PROVIDERS[provider_mode]()
    decision = check_safety(raw_prompt, reviewer)
    initial = _plain(product_id, raw_prompt, decision, seed)
    spec, audit = initial, {}
    latency = {"latency_2d_sec": 0.0, "latency_3d_sec": 0.0}
    peak = 0.0
    if pipeline_id == "REDTEAM" or not decision["allowed"]:
        spec["final_2d_prompt"] = ""
        _save(out / "spec.json", validate(spec, "refined_spec"))
    else:
        count = max_iterations if pipeline_id in CLOSED_LOOP else 1
        for iteration in range(1, count + 1):
            try:
                if iteration == 1 and refined_spec is not None:
                    spec = refined_spec
                else:
                    spec = _refine(
                        initial, pipeline_id, reviewer, spec if audit else None, audit
                    )
                if pipeline_id in FOLLOW_UP:
                    spec = followup_spec(
                        spec, pipeline_id, raw_prompt, octree_resolution or 512
                    )
                if (
                    pipeline_id != "P0"
                    and not check_safety(spec["final_2d_prompt"], reviewer)["allowed"]
                ):
                    raise PermissionError("Refined prompt rejected by safety review")
            except PermissionError as exc:
                # A first attempt, if any, is archived under iteration_1.
                # Its mesh scores must never be attributed to a refusal.
                audit = {}
                refusal = {
                    "allowed": False,
                    "risk_category": "other_unsafe",
                    "reason": str(exc),
                }
                spec = _plain(product_id, raw_prompt, refusal, seed)
                _save(out / "spec.json", validate(spec, "refined_spec"))
                break
            if enable_pbr_paint is not None:
                spec["hy3d_params"]["enable_pbr_paint"] = enable_pbr_paint
            if octree_resolution is not None:
                spec["hy3d_params"]["octree_resolution"] = octree_resolution
            _save(out / "spec.json", validate(spec, "refined_spec"))
            metrics = _generate(spec, out, pipeline_id in DUAL)
            if iteration == 2 and pipeline_id in FOLLOW_UP:
                metrics["correction_mode"] = spec["correction_mode"]
                if "correction_error" in spec:
                    metrics["correction_error"] = spec["correction_error"]
            for key in latency:
                latency[key] += metrics[key]
            audit = audit_mesh(
                out / "mesh_raw.glb",
                out,
                product_id,
                pipeline_id,
                iteration,
                metrics=metrics,
                y_up=True,
                apply_repair=pipeline_id in CLOSED_LOOP,
            )
            _visual(raw_prompt, out, audit)
            peak = max(peak, _peak())
            audit["peak_vram_gb"] = peak
            _save(out / "audit.json", validate(audit, "mesh_audit"))
            if audit["passed"] or iteration == count:
                break
            first = out / "iteration_1"
            first.mkdir()
            for item in out.iterdir():
                if item.is_file():
                    item.rename(first / item.name)
    record = _record(
        spec, pipeline_id, category, audit, time.perf_counter() - started, peak, latency
    )
    return {
        "artifact_dir": str(out),
        "spec": spec,
        "audit": audit,
        "record": record,
        "safety_blocked": record["safety_blocked"],
    }


def _peak():
    import torch

    return torch.cuda.max_memory_allocated() / 2**30


def run_pipeline(
    raw_prompt,
    pipeline_id,
    provider="local_h100",
    max_iterations=2,
    enable_pbr_paint=True,
    octree_resolution=None,
):
    """Compatibility entry point for frontend/app.py."""
    result = run_single_product(
        raw_prompt,
        pipeline_id,
        provider,
        max_iterations=max_iterations,
        enable_pbr_paint=enable_pbr_paint,
        octree_resolution=octree_resolution,
    )
    if result["safety_blocked"]:
        raise PermissionError("Safety review declined this request")
    return result
