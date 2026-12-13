import numpy as np

from karasu.config import Effect
from karasu.effects.compositor import Compositor
from karasu.effects.dissolve import Dissolve


def test_dissolve_alpha_never_increases(scene):
    plate, _, _, sample = scene
    dissolve = Dissolve(plate, sample(), np.random.default_rng(17))
    before = dissolve.render(0)[..., 2]
    for timestamp in np.linspace(0.01, 1.2, 60):
        after = dissolve.render(timestamp)[..., 2]
        assert np.all(after <= before)
        before = after
    assert np.array_equal(dissolve.render(1.2), plate)


def test_seeded_composite_and_exact_final_frame(scene):
    plate, subject, _, sample = scene
    a, b = (Compositor(Effect(), plate, sample(), seed=5) for _ in range(2))
    first = a.render(0.61)
    assert np.array_equal(first, b.render(0.61))
    assert not np.array_equal(first, subject)
    assert not np.array_equal(first, plate)
    assert np.array_equal(a.render(2.4), plate)


def test_sign_anchors_the_burst_only_inside_the_subject(scene):
    plate, _, _, sample = scene
    origin = (105, 50)
    signed = Compositor(Effect(), plate, sample(), 7, origin)
    assert signed.dissolve.center == origin
    assert signed.render(0.2)[50, 105, 2] == 255
    missed = Compositor(Effect(), plate, sample(), 7, (-25, 10))
    manual = Compositor(Effect(), plate, sample(), 7)
    assert np.array_equal(missed.render(0.24), manual.render(0.24))


def test_animation_uses_elapsed_time_and_preserves_inputs(scene):
    plate, subject, mask, sample = scene
    original = [image.copy() for image in (plate, subject, mask)]
    for image in (plate, subject, mask):
        image.flags.writeable = False
    normal = Compositor(Effect(), plate, sample(), 8)
    fast = Compositor(Effect(duration_seconds=1.2), plate, sample(), 8)
    for t in (0, 0.2, 0.76, 1.55, 2.39, 2.4, 0.76):
        assert np.array_equal(normal.render(t), fast.render(t / 2))
    assert all(np.array_equal(a, b) for a, b in zip(original, (plate, subject, mask)))
