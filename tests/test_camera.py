import sys

import numpy as np
import pytest
import trimesh
from PIL import Image

from eval_geom.audit_mesh import audit_mesh


@pytest.mark.parametrize("y_up", [True, False])
def test_audit_camera_front_and_back(tmp_path, monkeypatch, y_up):
    # Use the deterministic CPU renderer and put a different primary color
    # on each of the three principal viewing directions used below.
    monkeypatch.setitem(sys.modules, "pyrender", None)
    box = trimesh.creation.box()
    colors = np.zeros((len(box.faces), 4), dtype=np.uint8)
    colors[:, 3] = 255
    colors[box.face_normals[:, 0] < 0, 0] = 255  # -X
    colors[box.face_normals[:, 0] > 0, 1] = 255  # +X
    colors[box.face_normals[:, 1] < 0, 2] = 255  # -Y
    box.visual.face_colors = colors
    # Avoid GLB's vertex-color interpolation across adjacent box faces.
    monkeypatch.setattr(trimesh, "load", lambda *args, **kwargs: box.copy())
    audit_mesh("cube.glb", tmp_path, y_up=y_up, apply_repair=False)

    def center(image, column=0, row=0):
        x, y = 180 + column * 360, 180 + row * 396
        return tuple(c > 80 for c in image.convert("RGB").getpixel((x, y)))

    red, green, blue = (True, False, False), (False, True, False), (False, False, True)
    with Image.open(tmp_path / "views_6panel.png") as sheet:
        if y_up:
            assert center(sheet) == red
            assert center(sheet, 1) == green
        else:
            assert center(sheet) == blue
            assert center(sheet, 2) == red
            assert center(sheet, 0, 1) == green
    with Image.open(tmp_path / "turntable.gif") as gif:
        assert center(gif) == (red if y_up else blue)
        gif.seek(12)
        assert center(gif) == (green if y_up else (False, False, False))
