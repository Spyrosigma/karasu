import numpy as np

from karasu.effects.swarm import blend, crow_sprite


def test_crows_flap_and_clipping_leaves_other_pixels_untouched():
    a, b = crow_sprite(48, 0, 15, 1), crow_sprite(48, 4, 15, 1)
    assert a.shape == (48, 48, 4)
    assert np.any(a[..., 3] == 0)
    assert np.any(a[..., 3] == 255)
    assert not np.array_equal(a, b)
    frame = np.full((120, 120, 3), 200, np.uint8)
    blend(frame, a, 5, 9)
    assert np.any(frame[:34, :30] != 200)
    assert np.all(frame[34:, :] == 200)
    assert np.all(frame[:, 30:] == 200)
