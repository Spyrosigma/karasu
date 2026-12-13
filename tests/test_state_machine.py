import numpy as np

from karasu.config import Effect
from karasu.effects.state_machine import EffectState, State


def test_pass_through_and_trigger_prerequisites(scene):
    plate, subject, mask, sample = scene
    effect = EffectState(Effect(), seed=1)
    assert effect.render(1, subject) is subject
    assert effect.trigger(1, sample().frame, sample(), None, 0.2)
    assert effect.trigger(2, sample().frame, sample(), plate, 0.2)
    assert effect.trigger(1, sample().frame, sample(alpha=mask * 0), plate, 0.2)
    assert effect.trigger(1, sample().frame, sample(source_size=(640, 480)), plate, 0.2)
    assert effect.state is State.LIVE


def test_hidden_is_exact_plate_until_restore(scene):
    plate, subject, _, sample = scene
    effect = EffectState(Effect(), seed=3)
    effect.arm(True)
    assert effect.state is State.ARMING
    assert effect.trigger(1, sample().frame, sample(), plate, 0.2) == ""
    assert np.array_equal(effect.render(1, subject), subject)
    assert not np.array_equal(effect.render(1.7, subject), subject)
    assert np.array_equal(effect.render(4, subject), plate)
    assert effect.state is State.HIDDEN
    assert effect.render(100, subject) is plate
    effect.restore(101)
    assert effect.state is State.RETURNING
    assert np.array_equal(effect.render(101, subject), plate)
    assert effect.render(102, subject) is subject
    assert effect.state is State.LIVE


def test_bypass_and_restore_in_flight(scene):
    plate, subject, _, sample = scene
    effect = EffectState(Effect())
    effect.trigger(1, sample().frame, sample(), plate, 0.2)
    before = effect.render(1.4, subject)
    effect.restore(1.4)
    assert np.array_equal(before, effect.render(1.4, subject))
    effect.bypass()
    assert effect.render(1.5, subject) is subject
    assert effect.state is State.LIVE


def test_return_reveals_current_video_and_can_be_interrupted(scene):
    plate, subject, _, sample = scene
    effect = EffectState(Effect(duration_seconds=1, return_seconds=0.5), seed=9)
    assert not effect.trigger(1, sample().frame, sample(), plate, 0.2)
    assert effect.progress(1.5) == 0.5
    assert effect.render(2, subject) is plate
    effect.restore(3)
    assert effect.progress(3.25) == 0.5
    current = np.full_like(subject, 210)
    before = effect.render(3.25, subject)
    after = effect.render(3.25, current)
    # At the same instant only the uncovered side responds to live motion.
    changed = np.mean(np.any(before != after, axis=2))
    assert 0.2 < changed < 0.8
    assert effect.render(3.5, current) is current
    assert effect.state is State.LIVE
    assert not effect.trigger(4, sample(stamp=4).frame, sample(stamp=4), plate, 0.2)
    effect.bypass()
    assert effect.render(4.1, current) is current
