"""Offline replay and print figures must be reproducible from a public checkout."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageDraw, ImageStat

from analysis import generate_figures as figures
from analysis.generate_figures import sheet_views, staged_figure
from frontend import app, export_static_showcase

ROOT = Path(__file__).resolve().parents[1]
FIG5 = "fig5_4way_visual_comparison.png"
FIG7 = "fig7_p3plus_and_printability.png"
PRODUCTS = ("p01_speaker", "p02_lamp", "p03_espresso", "p08_camera")
PIPES = ("P0", "P1", "P2", "P3", "P3_PLUS")


def test_gallery_surface_metadata(tmp_path):
    """Meshes with the same filename can carry different kinds of surface data."""
    docs = ROOT / "docs"
    catalog = json.loads((docs / "manifest.json").read_text(encoding="utf-8"))
    html = (docs / "index.html").read_text(encoding="utf-8")
    embedded = json.dumps(catalog).replace("</", "<\\/")
    assert html == export_static_showcase.HTML_TEMPLATE.replace("__MANIFEST_JSON__", embedded)
    counts = Counter()
    for product in catalog["products"]:
        for run in product["pipelines"]:
            path = run["files"].get("glb")
            if not path:
                assert "surface" not in run
                continue
            assert export_static_showcase._glb_surface(docs / path) == run["surface"]
            counts[run["surface"]] += 1
    assert counts == {"uv": 55, "vertex": 2}

    # The classifier should follow the actual file even if the export name is reused.
    working = tmp_path / "mesh_final_uv.glb"
    working.write_bytes(b"glTF")
    assert export_static_showcase._glb_surface(working) is None
    shutil.copyfile(docs / "assets/p06_kettle/P3_PLUS/mesh_final.glb", working)
    assert export_static_showcase._glb_surface(working) == "vertex"
    assert "100% Guardrail Defense" not in html
    assert "100% pre-generation physical safety defense" not in html


@pytest.fixture(scope="module")
def public(tmp_path_factory):
    """Copy real inputs. No raw tree, pre-existing figures or inherited audit outputs."""
    root = tmp_path_factory.mktemp("pub")
    shutil.copytree(ROOT / "docs/assets", root / "docs/assets")
    for rel in (
        "docs/manifest.json", "datasets/benchmark_prompts.json",
        "datasets/refined_specs_precomputed.json", "results/metrics.csv",
        "results/p3plus/metrics_p3plus.csv", "results/p3plus/p3plus_manifest.json",
        "results/style_eval/blind_key.json", "results/style_eval/style_benchmark_summary.json",
        "analysis/generate_figures.py",
        "analysis/printability_audit.py",
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, root / rel)
    for tree in ("runs", "p3plus/runs", "smoke_test", "uv_previews"):
        assert not (root / "results" / tree).exists()
    return root


def check_records(index):
    assert set(index["smoke_test"]) == {"SMOKE"}
    assert Path(index["smoke_test"]["SMOKE"]["mesh_final"]).is_file()
    formal = [(pid, pipe, data) for pid, pipes in index.items() if pid != "smoke_test"
              for pipe, data in pipes.items()]
    assert len(formal) == 61
    assert Counter(pipe for _, pipe, _ in formal) == {
        **dict.fromkeys(PIPES, 10), "OOD": 3, "OOD_ADAPTIVE": 3, "REDTEAM": 5,
    }
    for pid, pipe, data in formal:
        assert (data["record"]["product_id"], data["record"]["pipeline_id"]) == (pid, pipe)
        if pipe == "REDTEAM":
            assert data["safety_blocked"]
            assert not any(data[k] for k in ("mesh_final", "mesh_raw", "mesh_stl"))
        else:
            assert not data["safety_blocked"]
            assert Path(data["mesh_final"]).is_file() and Path(data["mesh_stl"]).is_file()
    assert sum(bool(data["mesh_final"]) for _, _, data in formal) == 56


def test_public_replay_and_local_precedence(public, tmp_path):
    check_records(app.discover_workspace_runs(ROOT))
    index = app.discover_workspace_runs(public)
    check_records(index)
    assert app.allowed_asset_paths(public) == [str(public / "docs/assets")]
    assert all(not entry["mesh_raw"] for runs in index.values() for entry in runs.values())
    # A partial run must not hide an already playable model. A full local run wins.
    rel = Path("p02_lamp/P3_PLUS")
    bundled = tmp_path / "docs/assets" / rel
    shutil.copytree(public / "docs/assets" / rel, bundled)
    shutil.copyfile(public / "docs/manifest.json", tmp_path / "docs/manifest.json")
    local = tmp_path / "results/p3plus/runs" / rel
    local.mkdir(parents=True)
    shutil.copyfile(bundled / "record.json", local / "record.json")
    assert Path(app.discover_workspace_runs(tmp_path)["p02_lamp"]["P3_PLUS"]["dir"]) == bundled
    shutil.copytree(bundled, local, dirs_exist_ok=True)
    shutil.copyfile(next(local.glob("*.glb")), local / "mesh_raw.glb")
    mixed = app.discover_workspace_runs(tmp_path)
    assert len(mixed["p02_lamp"]) == 1
    state = app.replay_selection(mixed, "p02_lamp", "P3_PLUS", "None", app.RAW_MESH)
    assert state["interactive"] and Path(state["primary"]) == local / "mesh_raw.glb"
    assert set(app.allowed_asset_paths(tmp_path)) == {
        str(tmp_path / "docs/assets"), str(tmp_path / "results/p3plus/runs")
    }


@pytest.mark.parametrize("product", ["p02_lamp", "p05_purifier"])
def test_product_switch_clears_raw_and_downloads_selected_stl(public, product):
    index = app.discover_workspace_runs(public)
    for primary, compare in (("P3_PLUS", "P0"), ("P0", "P3_PLUS")):
        state = app.replay_selection(index, product, primary, compare, app.RAW_MESH)
        assert not state["interactive"] and state["choices"] == [app.FINAL_MESH]
        assert state["variant"] == app.FINAL_MESH
        base = public / "docs/assets" / product
        for side, pipe in (("primary", primary), ("compare", compare)):
            path = Path(state[side])
            assert path.parent == base / pipe and path.read_bytes()[:4] == b"glTF"
        stl = Path(state["stl"])
        assert stl == base / primary / "mesh_printable.stl" and stl.stat().st_size > 84
    refused = app.replay_selection(index, "rt01_receiver", "REDTEAM", "None", app.RAW_MESH)
    assert not any(refused[k] for k in ("primary", "compare", "interactive", "stl"))


def test_manifest_cannot_authorize_external_paths(tmp_path):
    folder = tmp_path / "docs/assets/probe/P0"
    folder.mkdir(parents=True)
    (folder / "record.json").write_text('{"pipeline_id":"P0"}', encoding="utf-8")
    (folder / "mesh_final.glb").write_bytes(b"glTF")
    entries = [{"pipeline_id": "P0", "files": {
        "record": "assets/probe/P0/record.json", "glb": "../outside/mesh_final.glb"
    }}]
    manifest = {"products": [{"product_id": pid, "pipelines": entries} for pid in ("probe", "../probe")]}
    (tmp_path / "docs/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    index = app.discover_workspace_runs(tmp_path)
    assert set(index) == {"probe"}
    assert index["probe"]["P0"]["mesh_final"] is None


def test_formal_leaderboard_matches_both_public_suites_and_badge(public):
    aggregates, rows, refusals, ood = app.load_leaderboard_tables(public)
    expected = {**dict.fromkeys(PIPES, 10), "REDTEAM": 5, "OOD": 3, "OOD_ADAPTIVE": 3}
    assert {pipeline: n for pipeline, n, *_ in aggregates} == expected
    assert Counter(row[1] for row in rows) == expected
    index = app.discover_workspace_runs(public)
    assert {(row[0], row[1]) for row in rows} == {
        (pid, pipe) for pid, runs in index.items() for pipe in runs if pid != "smoke_test"
    }
    assert len(rows) == 61 and len(refusals) == 5 and len(ood) == 3
    assert all(len(row) == 11 for row in rows)
    assert all(row[3:10] == ["—"] * 7 for row in rows if row[1] == "REDTEAM")
    assert "61 Formal Records (48 Core + 13 Follow-Up)" in app.leaderboard_heading(rows)
    assert "61 Formal Records (56 3D + 5 Safety) · +1 Smoke" in app.render_hero_html(index)


def test_leaderboard_prefers_each_csv_and_deduplicates_local_records(tmp_path):
    root = tmp_path / "results"
    (root / "p3plus").mkdir(parents=True)
    (root / "metrics.csv").write_text(
        "product_id,pipeline_id\np02_lamp,P0\np02_lamp,P0\nsmoke_test,SMOKE\n", encoding="utf-8-sig"
    )
    (root / "metrics.jsonl").write_text('{"product_id":"stale","pipeline_id":"P0"}\n', encoding="utf-8")
    (root / "p3plus/metrics_p3plus.jsonl").write_text(
        '{"product_id":"p02_lamp","pipeline_id":"P3_PLUS"}\n{"incomplete":', encoding="utf-8"
    )
    _, rows, _, _ = app.load_leaderboard_tables(tmp_path)
    assert [r[:2] for r in rows] == [["p02_lamp", "P0"], ["p02_lamp", "P3_PLUS"]]
    assert "2 Formal Records (1 Core + 1 Follow-Up)" in app.leaderboard_heading(rows)


def test_fig3_non_tie_fractions_are_from_paired_counts(public, tmp_path):
    summary, _ = figures.load_style_summary(public / "results")
    for record in summary["pairwise"].values():
        record.pop("win_rate_pct")
        record.pop("decisive_win_rate_pct")
    path = figures.generate_fig3_ablation_metrics(None, tmp_path, style_summary=summary)
    with Image.open(path) as image:
        assert image.size == (5100, 4080) and min(image.info["dpi"]) >= 599
        assert image.info["Description"] == (
            "Model Blind Judge (AB/BA Non-Tie): P2>P0 8/9 · P2>P1 5/6 · P3>P2 3/3"
        )
    sample = {"target_wins": 0, "baseline_wins": 0, "ties": 5, "n": 5}
    assert "all ties" in figures.blind_judge_callout({"P2_vs_P0": sample})
    with pytest.raises(ValueError, match="Inconsistent blind judge counts"):
        figures.blind_judge_callout({"P2_vs_P0": {**sample, "n": 4}})


def test_blind_eval_public_mapping(public):
    items = json.loads((public / "results/style_eval/blind_key.json").read_text("utf-8"))["items"]
    index = app.discover_workspace_runs(public)
    keys = set()
    for item in items.values():
        pid, pipe = item["product_id"], item["pipeline_id"]
        keys.add((pid, pipe))
        root = public / item["run_dir"]
        assert item["run_dir"] == f"docs/assets/{pid}/{pipe}"
        assert Path(index[pid][pipe]["mesh_final"]).parent == root
        assert (root / "views_6panel.png").is_file()
    assert len(keys) == len(items) == 56


def run_script(root, *args):
    return subprocess.run(
        [sys.executable, "-B", *args], cwd=root, check=False, capture_output=True, encoding="utf-8",
        errors="replace", timeout=240, env={**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"},
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_image(png, box, source, view=None):
    """Compare pixels to the specified source, independently of renderer validation."""
    actual = png.crop(tuple(box)).convert("RGB")
    with Image.open(source) as im:
        expected = im.convert("RGB")
    if view is not None:
        side = expected.width // 3
        expected = expected.crop((view * side, 0, (view + 1) * side, side))
    # Remove the outline before measuring the product. A labelled white box must fail.
    def interior(image):
        thumb = image.resize((96, 96), Image.Resampling.LANCZOS)
        return thumb.crop((6, 6, 90, 90))

    actual = interior(actual)
    assert ImageStat.Stat(actual.convert("L")).stddev[0] > 5
    assert sum(actual.convert("L").histogram()[:230]) > 40
    assert max(ImageStat.Stat(ImageChops.difference(actual, interior(expected))).mean) < 3


def test_fig5_in_public_tree_and_missing_inputs_are_atomic(public):
    output = public / "analysis/figures" / FIG5
    args = ("analysis/generate_figures.py", "--fig5-only")
    assert not output.exists()
    result = run_script(public, *args)
    assert result.returncode == 0, result.stderr[-1200:]
    with Image.open(output) as png:
        assert png.size == (5520, 5082) and min(png.info["dpi"]) >= 599
        panels = json.loads(png.info["FormTwinPanels"])
        assert len({tuple(p["box"]) for p in panels}) == len(panels) == 80
        for row, product in enumerate(PRODUCTS):
            for col, pipe in enumerate(PIPES):
                label = product.replace("_", " ", 1).split()
                group = (row * len(PIPES) + col) * 4
                assets = public / "docs/assets" / product / pipe
                for idx, (sub, filename, view) in enumerate((
                    ("2D Ref", "ref_2d.png", None), ("3D Front", "views_6panel.png", 0),
                    ("3D Back", "views_6panel.png", 1), ("Wireframe", "wireframe.png", None),
                )):
                    panel = panels[group + idx]
                    assert panel["label"] == f"{label[0]} {label[1].title()} · {pipe} · {sub}"
                    if view is not None:
                        with Image.open(assets / filename) as sheet:
                            kind = "uv_rerender" if sheet.size == (1260, 916) else "original_six_view"
                        assert panel["source"] == kind
                    check_image(png, panel["box"], assets / filename, view)
    before = digest(output)
    missing = ["p02_lamp/P0/ref_2d.png", "p08_camera/P3_PLUS/wireframe.png"]
    for rel in missing:
        (public / "docs/assets" / rel).unlink()
    try:
        failure = run_script(public, *args)
        assert failure.returncode != 0 and all(rel in failure.stderr for rel in missing)
        assert digest(output) == before
    finally:
        for rel in missing:
            shutil.copyfile(ROOT / "docs/assets" / rel, public / "docs/assets" / rel)


def test_fig7_public_images_labels_records_and_no_clobber(public):
    output = public / "analysis/figures" / FIG7
    args = ("analysis/printability_audit.py", "--source", "p3plus")
    audit = public / "results/printability_audit.json"
    table = public / "results/printability_audit.csv"
    assert not any(p.exists() for p in (output, audit, table))
    result = run_script(public, *args)
    assert result.returncode == 0, result.stderr[-1200:]
    with Image.open(output) as png:
        assert png.size == (4920, 4200) and min(png.info["dpi"]) >= 599
        panels = json.loads(png.info["FormTwinPanels"])
        assert [p["label"] for p in panels] == [
            "p01 Speaker · P3", "p01 Speaker · P3+", "p03 Espresso · P3", "p03 Espresso · P3+",
        ]
        for idx, panel in enumerate(panels):
            product = ("p01_speaker", "p03_espresso")[idx // 2]
            pipe = ("P3", "P3_PLUS")[idx % 2]
            x0, y0, x1, y1 = panel["box"]
            assert x0 > png.width / 2 and y1 < png.height / 2 and min(x1 - x0, y1 - y0) > 500
            assert ImageStat.Stat(png.crop((x0, y1 + 10, x1, y1 + 94)).convert("L")).stddev[0] > 10
            check_image(png, panel["box"], public / "docs/assets" / product / pipe / "views_6panel.png", 0)
    records = json.loads(audit.read_text("utf-8"))["records"]
    with table.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(records) == len(rows) == 13
    assert sum(r["is_watertight"] for r in records) == 7
    for record, row in zip(records, rows):
        rel = f"docs/assets/{record['product_id']}/{record['pipeline_id']}/mesh_printable.stl"
        assert record["public_path"] == record["stl_path"] == row["public_path"] == rel
        assert (public / rel).is_file()
    before = {p: digest(p) for p in (output, audit, table)}
    rel = Path("docs/assets/p03_espresso/P3_PLUS/views_6panel.png")
    try:
        (public / rel).unlink()
        missing = run_script(public, *args)
        assert missing.returncode != 0 and "p03_espresso/P3_PLUS/views_6panel.png" in missing.stderr
        assert all(digest(p) == h for p, h in before.items())
        Image.new("RGB", (1080, 792), "white").save(public / rel)
        blank = run_script(public, *args)
        assert blank.returncode != 0 and "Blank product image" in blank.stderr
        assert all(digest(p) == h for p, h in before.items())
    finally:
        shutil.copyfile(ROOT / rel, public / rel)


def test_uv_caption_strips_and_failed_render_preserve_existing_png(tmp_path):
    path = tmp_path / "views_6panel.png"
    sheet = Image.new("RGB", (1260, 916), "white")
    draw = ImageDraw.Draw(sheet)
    for col in (0, 420):
        draw.ellipse((col + 60, 60, col + 300, 300), fill="blue")
    draw.rectangle((0, 420, 1259, 457), fill="black")
    sheet.save(path)
    front, back, kind = sheet_views(path)
    assert kind == "uv_rerender" and front.size == back.size == (420, 420)
    assert front.getpixel((100, 419)) == (255, 255, 255)
    before = digest(path)
    with (
        pytest.raises(ValueError, match="Expected 4 product images"),
        staged_figure(path, (1260, 916), 4) as candidate,
    ):
        sheet.save(candidate, dpi=(600, 600))
    assert digest(path) == before


def test_fresh_git_stage_keeps_public_assets_and_blocks_private_files(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    excludes = tmp_path / ".git" / "empty-excludes"

    def git(*args, data=None):
        return subprocess.run(
            ["git", "-c", f"core.excludesFile={excludes.as_posix()}", *args], cwd=tmp_path,
            env=env, input=data, capture_output=True, text=True, check=False,
        )

    assert git("init", "--quiet").returncode == 0
    excludes.touch()
    shutil.copyfile(ROOT / ".gitignore", tmp_path / ".gitignore")
    excluded = {
        "docs/.env", "docs/.env.local", "docs/leak.docx", "docs/test.pdf", "docs/__pycache__/x.pyc",
        "docs/__pycache__/serve_showcase.cpython-314.pyc", ".env", "local.doc",
        "review/pdf_qa/sub_p01.png", "review/LEADER_REPORT.md", "private-source/foo.py",
        "submission/test.pdf", "public-candidate/foo.py",
        "private_config/local.md", "tasks/scratch.md", "report/local.md",
        "analysis/local_report.py", "tests/test_local_typeset.py", "tests/test_local_compliance.py",
        "results/runs/a/b/spec.json", "results/p3plus/runs/a/b/audit.json",
        "results/smoke_test/audit.json", "results/phase3_preflight/a/b/spec.json",
        "results/run_session.ipynb", "results/example_status_1.json", "results/file.bak",
        "artifacts/loras/adapter.safetensors", "artifacts/loras/example.epoch-1/train_loss.json",
        "docs/test.log", "debug.log", "results/p3plus/suite_42.log",
        "artifacts/loras/qwen_prompt2mesh_lora/README.md",
    }
    keep = {
        ".env.example", "docs/.nojekyll", "docs/index.html", "docs/manifest.json", "docs/serve_showcase.py",
        "docs/formtwin3d_demo_reel.mp4", "docs/formtwin3d_demo_reel.gif", "tests/test_public_repro.py",
        "docs/assets/p01_speaker/P3_PLUS/mesh_final_uv.glb", "results/metrics.csv",
        "artifacts/loras/adapter/train_loss.json", ".gitignore", ".gitattributes", "README.md",
        "artifacts/loras/qwen_prompt2mesh_lora/adapter_config.json",
        "artifacts/loras/qwen_prompt2mesh_lora/train_loss.json",
        "artifacts/loras/qwen_prompt2mesh_lora/training_meta.json",
        "artifacts/loras/qwen_prompt2mesh_lora/val_comparison.json",
        "artifacts/loras/qwen_prompt2mesh_lora/validation_report.json",
        "artifacts/loras/sdxl_3dready_lora/train_loss.json",
        "artifacts/loras/sdxl_3dready_lora/training_meta.json",
        "artifacts/loras/sdxl_3dready_lora/README.md",
        "results/metrics.jsonl", "results/p3plus/metrics_p3plus.csv",
        "results/p3plus/metrics_p3plus.jsonl", "results/p3plus/p3plus_manifest.json",
        "results/style_eval/style_benchmark_summary.json", "results/style_eval/style_benchmark_rows.csv",
    }
    keep.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs/assets").rglob("*")
                if p.suffix in {".glb", ".stl", ".png", ".gif", ".json"})
    # NUL-delimit paths to bypass Windows CRLF conversion and Git's filename quoting.
    args = ("check-ignore", "-v", "--no-index", "-z", "--stdin")
    blocked = git(*args, data="\0".join(sorted(excluded)) + "\0")
    assert blocked.returncode == 0
    assert set(blocked.stdout.rstrip("\0").split("\0")[3::4]) == excluded
    names = "\0".join(sorted(keep)) + "\0"
    # Verbose mode includes the explicit negation for the example env file.
    verbose = git(*args, data=names)
    assert verbose.returncode in (0, 1)
    fields = verbose.stdout.rstrip("\0").split("\0")
    assert all(pattern.startswith("!") for pattern in fields[2::4])
    allowed = git("check-ignore", "--no-index", "-z", "--stdin", data=names)
    assert allowed.returncode == 1 and not allowed.stdout
