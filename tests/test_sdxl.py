import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from colab_jobs import train_sdxl_lora as sdxl


@pytest.mark.parametrize(
    "gb, major, precision, plan",
    [
        (15, 7, "fp16", sdxl.Plan(768, 240, 1, 4, True)),
        (22, 8, "bf16", sdxl.Plan(768, 240, 1, 4, True)),
        (24, 8, "bf16", sdxl.Plan()),
        (80, 9, "bf16", sdxl.Plan()),
    ],
)
def test_hardware_and_schedule(gb, major, precision, plan):
    # T4 can claim emulated bf16 support on recent PyTorch builds.
    cuda = SimpleNamespace(
        get_device_properties=lambda _: SimpleNamespace(total_memory=gb * 2**30),
        get_device_capability=lambda: (major, 5),
        is_bf16_supported=lambda: True,
    )
    assert sdxl.hardware_plan(cuda) == (plan, precision)
    schedule = list(sdxl.batches(24, plan))
    assert len(schedule) == plan.steps
    assert all(
        len(chunks) == plan.accum and all(len(ids) == plan.batch for ids in chunks)
        for chunks in schedule
    )
    assert sorted(i for chunks in schedule[:6] for ids in chunks for i in ids) == list(
        range(24)
    )


def test_real_images_and_captions():
    pairs = sdxl.read_pairs()
    assert len(pairs) == 24
    assert all(caption.startswith("ft3d_studio") for _, caption in pairs)


def test_cache_moves_inputs_to_cpu_before_unet(monkeypatch, tmp_path):
    class Tensor:
        def __init__(self):
            self.device = "cuda"

        def cpu(self):
            self.device = "cpu"
            return self

        def float(self):
            return self

    cuda = Mock()
    fake = SimpleNamespace(no_grad=nullcontext, device=str, cuda=cuda, cat=list)
    monkeypatch.setitem(sys.modules, "torch", fake)
    pipe = Mock()
    pipe.encode_prompt.return_value = (Tensor(), None, Tensor(), None)

    def encode(_):
        assert pipe.text_encoder is None and pipe.text_encoder_2 is None
        return SimpleNamespace(latent_dist=SimpleNamespace(mean=Tensor(), std=Tensor()))

    pipe.vae.encode.side_effect = encode
    path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(path)
    pairs = [(path, f"item {i}") for i in range(24)]
    means, stds, embeddings, pooled = sdxl.cache_inputs(pipe, pairs, 768)
    assert len(means) == len(stds) == 24
    assert all(t.device == "cpu" for t in [*means, *stds, embeddings, pooled])
    assert pipe.image_processor.preprocess.call_args.kwargs == {
        "height": 768,
        "width": 768,
    }
    assert pipe.encode_prompt.call_args.kwargs["prompt"] == [
        caption for _, caption in pairs
    ]
    pipe.unet.to.assert_not_called()


def test_bad_caption_rejected_before_training(tmp_path):
    (tmp_path / "prod_01.txt").write_text("no trigger")
    with pytest.raises(ValueError, match="trigger"):
        sdxl.read_pairs(tmp_path)


def test_each_epoch_covers_every_pair():
    schedule = list(sdxl.batches(24))
    assert len(schedule) == 480
    assert all(
        len(chunks) == 2 and all(len(ids) == 2 for ids in chunks) for chunks in schedule
    )
    indices = [i for chunks in schedule for ids in chunks for i in ids]
    for offset in range(0, len(indices), 24):
        assert sorted(indices[offset : offset + 24]) == list(range(24))


def test_border_delta_excludes_center_and_counts_corners_once(tmp_path):
    image = Image.new("RGB", (20, 20), (150, 180, 210))
    image.paste((0, 0, 0), (1, 1, 19, 19))
    corner = image.copy()
    corner.putpixel((0, 0), (0, 0, 0))
    np.testing.assert_allclose(
        sdxl.border_rgb(corner), np.array([150, 180, 210]) * 75 / 76
    )
    after = Image.new("RGB", image.size, (200, 210, 220))
    path = tmp_path / "grid.png"
    stats = sdxl.sanity_grid([image] * 4, [after] * 4, path)
    assert stats["mean_delta"] == 30
    assert stats["samples"][0]["delta_rgb"] == [50, 30, 10]
    with Image.open(path) as grid:
        grid.verify()
