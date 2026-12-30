"""Board detection and alignment on a drawn blue board."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from pcb_ae.data.align import align, find_board
from pcb_ae.data.images import load_boards


def draw(angle_deg=0.0, pins_up=False, shift=(0, 0)):
    """A 940x414 board with a crystal opposite four pins, on a grey 1404x1070 photo."""
    im = Image.new("RGB", (1404, 1070), (70, 70, 72))
    d = ImageDraw.Draw(im)
    d.rectangle((232, 328, 1172, 742), fill=(20, 90, 170))
    d.rectangle((600, 335, 800, 420), fill=(200, 200, 200))
    for cx in (430, 970):
        d.ellipse((cx - 170, 350, cx + 170, 755), fill=(240, 240, 240))      # rings overhang the lower edge
    for x in (640, 690, 740, 790):
        d.rectangle((x - 6, 743, x + 6, 880), fill=(200, 190, 170))
    return im.rotate(angle_deg + (180 if pins_up else 0), Image.BICUBIC, center=(702, 535),
                     translate=shift, fillcolor=(70, 70, 72))


@pytest.mark.parametrize("angle", [-3.0, 0.0, 3.0])
@pytest.mark.parametrize("pins_up", [False, True])
def test_every_pose_maps_to_the_same_picture(angle, pins_up):
    ref = np.asarray(align(draw(), find_board(draw()), 96), float)
    im = draw(angle, pins_up, shift=(40, -20))
    pose = find_board(im)
    assert pose is not None and pose.pins_up == pins_up
    assert pose.width == pytest.approx(940, rel=0.02)
    assert np.corrcoef(ref.ravel(), np.asarray(align(im, pose, 96), float).ravel())[0, 1] > 0.95


def test_no_board():
    assert find_board(Image.new("RGB", (1404, 1070), (70, 70, 72))) is None


def test_load_boards_rejects_a_dataset_without_blue_boards(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGB", (400, 300), (70, 70, 72)).save(p)
    imgs, up = load_boards([p], 32, False)
    assert imgs.shape == (1, 32, 32, 1) and list(up) == [-1]
    with pytest.raises(RuntimeError, match="align"):
        load_boards([p], 32, True)
