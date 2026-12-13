import numpy as np

from karasu.capture.latest_frame import Latest
from karasu.capture.webcam import fit


def test_latest_slot_overwrites_old_frames():
    slot = Latest[int]()
    slot.put(1)
    slot.put(2)
    assert slot.after(0) == (2, 2)
    assert slot.after(2, timeout=0) == (2, 2)
    slot.put(None)
    assert slot.after(2) == (3, None)


def test_fit_letterboxes_and_preserves_bgr():
    source = np.full((40, 30, 3), (23, 44, 65), np.uint8)
    image = fit(source, 80, 40)
    assert image.flags.c_contiguous
    assert image.shape == (40, 80, 3)
    assert np.array_equal(image[:, 25:55], source)
    assert not image[:, :25].any()
    assert not image[:, 55:].any()
