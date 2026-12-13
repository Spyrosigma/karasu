import numpy as np

from karasu.config import Gesture
from karasu.types import Hands
from karasu.vision.gesture import Debouncer, assess


def model_hand(x=100):
    hand = np.zeros((21, 3), dtype=np.float32)
    hand[:, :2] = (x, 118)
    hand[0, :2] = (x, 132)
    hand[5:9, :2] = [(x, 108), (x, 92), (x, 84), (x, 77)]
    for i in (9, 13, 17):
        hand[i : i + 4, :2] = [(x + 8, 109), (x + 8, 99), (x + 11, 103), (x + 12, 109)]
    return hand / np.array([256, 144, 256], dtype=np.float32)


def test_pose_is_two_handed_and_scale_normalized(scene):
    frame = scene[3]().frame
    hands = (model_hand(), model_hand(105))
    pose = assess(Hands(frame, hands), Gesture())
    assert pose.valid
    assert np.allclose(pose.origin, (102.5, 92.5))
    assert not assess(Hands(frame, hands[:1]), Gesture()).valid
    assert not assess(Hands(frame, (hands[0], model_hand(145))), Gesture()).valid


def test_hold_release_and_stale_observations():
    gate = Debouncer(Gesture(), 0.2)
    for t in (0, 0.1, 0.18):
        assert not gate.observe(True, t, True)
    assert gate.progress(0.5) == 0
    assert not gate.observe(True, 0.6, True)
    for t in (0.7, 0.8, 0.9, 0.99):
        assert not gate.observe(True, t, True)
    assert gate.observe(True, 1.01, True)
    gate.latch()
    for t in (1.11, 1.25, 1.4, 1.55):
        assert not gate.observe(True, t, True)
    for t in (1.7, 1.8, 1.9, 2.02):
        assert not gate.observe(False, t, False)
    assert gate.locked
    assert not gate.observe(False, 2.1, True)
    assert not gate.locked
    for t in (2.2, 2.3, 2.4, 2.5):
        assert not gate.observe(True, t, True)
    assert gate.observe(True, 2.61, True)


def test_repeat_sign_returns_without_focus_or_segmentation(scene):
    from argparse import Namespace

    from karasu.app import Application
    from karasu.capture.latest_frame import Latest
    from karasu.config import Effect, Settings
    from karasu.effects.state_machine import State

    plate, _, _, sample = scene
    app = Application(Namespace(input=None), Settings(effect=Effect(duration_seconds=0.8)))
    app.pipeline = Namespace(
        frames=Latest(),
        hands=Latest(),
        segmentation=Latest(),
        camera_fault=Latest(),
        vision_fault=Latest(),
    )
    app.plate.image = plate

    def tick(i, signed=True):
        now = i / 10
        person = sample(index=i, stamp=now)
        hands = (model_hand(), model_hand(105)) if signed else ()
        app.pipeline.frames.put(person.frame)
        app.pipeline.hands.put(Hands(person.frame, hands))
        app.pipeline.segmentation.put(person if i < 6 else None)
        return app.update(now)[0]

    for i in range(6):
        tick(i)
    assert app.effect.state is State.DISSOLVING
    # A single continuous sign must never expose the live camera again.
    for i in range(6, 22):
        tick(i)
    assert app.effect.state is State.HIDDEN
    for i in range(22, 27):
        assert tick(i, signed=False) is plate
    for i in range(27, 33):
        tick(i)
    assert app.effect.state is State.RETURNING
    for i in range(33, 50):
        tick(i)
    assert app.effect.state is State.LIVE
