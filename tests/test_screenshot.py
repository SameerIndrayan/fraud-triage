import importlib.util
import io
import re
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("screenshot", ROOT / "scripts" / "screenshot.py")
shot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shot)  # playwright is only imported inside main so this works without the dev extras


def test_row_click_point_by_hand():
    box = {"x": 380, "y": 300, "width": 940, "height": 400}  # the queue box measured on the 1400 wide page
    assert shot.row_click_point(box, 0) == (397, 353.5)  # 380 + 17, 300 + 36 header + 17.5 half a row
    assert shot.row_click_point(box, 9) == (397, 668.5)  # 300 + 36 + 9 * 35 + 17.5, the 10th row the gif picks


def test_fee_presses_by_hand():
    assert shot.fee_presses(5.0, 7.5, 0.5) == 5  # 2.5 / 0.5
    assert shot.fee_presses(7.5, 10.0, 0.5) == 5
    assert shot.fee_presses(10.0, 5.0, 0.5) == -10  # left
    with pytest.raises(ValueError):
        shot.fee_presses(5.0, 5.2, 0.5)  # 5.2 is not on the slider


def _png(colour, size=(200, 100)):
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format="PNG")
    return buf.getvalue()


def test_save_gif_shrinks_and_keeps_order_timing_and_colours(tmp_path):
    colours = [(239, 68, 68), (30, 136, 229), (255, 255, 255)]  # waterfall red, waterfall blue, page white
    out = shot.save_gif([_png(c) for c in colours], tmp_path / "a.gif", [2000, 1500, 3500], width=100)
    gif = Image.open(out)
    assert gif.n_frames == 3
    assert gif.size == (100, 50)  # 200 x 100 halved keeps the 2 to 1 shape
    assert gif.info["loop"] == 0  # loops forever
    seen = []
    for i in range(3):
        gif.seek(i)
        seen.append((gif.info["duration"], gif.convert("RGB").getpixel((50, 25))))
    assert seen == list(zip([2000, 1500, 3500], colours))  # a later frame colour is not lost to the first frame palette


def test_save_gif_needs_one_duration_per_frame(tmp_path):
    with pytest.raises(ValueError):
        shot.save_gif([_png((0, 0, 0))], tmp_path / "a.gif", [100, 100])


def test_readme_embeds_the_committed_page_captures():
    readme = (ROOT / "README.md").read_text()
    embedded = re.findall(r"!\[[^\]]*\]\((docs/img/app_[a-z_]+\.(?:png|gif))\)", readme)
    assert embedded == ["docs/img/app_demo.gif", "docs/img/app_full.png"]
    full = Image.open(ROOT / "docs/img/app_full.png")
    assert full.width == shot.WIDTH and full.height > shot.HEIGHT  # the whole page, not one window
    gif = Image.open(ROOT / "docs/img/app_demo.gif")
    assert gif.n_frames == 6  # open, two fee steps, queue, row picked, waterfall
    assert gif.width == 900
