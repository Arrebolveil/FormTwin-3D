import jsonschema
import numpy as np
import pytest
from PIL import Image

from backend.llm_providers import schema
from eval_geom import clip_metrics


@pytest.fixture
def panels(tmp_path):
    Image.new("RGBA", (32, 32), (0, 0, 0, 255)).save(tmp_path / "ref_2d.png")
    sheet = Image.new("RGB", (1080, 792), "white")
    for index in range(6):
        x, y = (index % 3) * 360, (index // 3) * 396
        sheet.paste((index + 1, 0, 0), (x, y, x + 360, y + 360))
    sheet.save(tmp_path / "views_6panel.png")
    return tmp_path


def test_clip_cosines_and_view_order(monkeypatch, panels):
    def encode(prompt, images):
        assert prompt == "speaker"
        assert len(images) == 7
        for i, image in enumerate(images):
            assert image.mode == "RGB"
            if i:
                assert image.size == (360, 360)
            assert image.getextrema() == ((i, i), (0, 0), (0, 0))
        # Text, reference, front, back, left, right, top, bottom.
        return [[2, 0], [3, 4], [0, 2], [0, -5], [4, 0], [7, 0], [-2, 0], [0, 3]]

    monkeypatch.setattr(clip_metrics, "_encode", encode)
    scores = clip_metrics.compute_clip("speaker", panels)
    jsonschema.validate(scores, schema("mesh_audit")["properties"]["clip_metrics"])
    assert scores == pytest.approx(
        {
            "ref_to_prompt": 0.6,
            "multiview_mean": 1 / 6,
            "front_back_consistency": -1.0,
        }
    )


@pytest.mark.parametrize("bad", [0.0, np.nan, np.inf])
def test_invalid_features_fail(monkeypatch, panels, bad):
    monkeypatch.setattr(clip_metrics, "_encode", lambda *_: [[bad, 0]] + [[1, 1]] * 7)
    with pytest.raises(ValueError, match="Invalid CLIP"):
        clip_metrics.compute_clip("speaker", panels)


def test_wrong_sheet_shape():
    with pytest.raises(ValueError, match="dimensions"):
        clip_metrics._views(Image.new("RGB", (1080, 720)))
