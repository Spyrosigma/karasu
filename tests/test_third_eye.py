from argparse import Namespace
from math import atan2, hypot
from unittest.mock import Mock

import numpy as np
import pytest

from karasu.app import Application
from karasu.capture.latest_frame import Latest
from karasu.config import Effect, Gesture, Settings
from karasu.effects.state_machine import EffectState, State
from karasu.effects.third_eye import ThirdEye
from karasu.types import Hands
from karasu.ui.controls import keyboard
from karasu.vision.face import FaceTracker, Forehead, forehead_from_landmarks
from karasu.vision.gesture import assess

FACE = Forehead(125, 48, 35, 0.08)


def victory():
    hand = np.zeros((21, 3), np.float32)
    hand[:, :2] = (132, 115)
    hand[0, :2] = (120, 130)
    hand[5:9, :2] = [(110, 100), (106, 86), (102, 72), (98, 58)]
    hand[9:13, :2] = [(120, 100), (124, 85), (128, 70), (132, 55)]
    return hand / np.array([256, 144, 256], np.float32)


def test_only_one_spread_v_triggers_laser(scene):
    frame = scene[3]().frame
    hand = victory()
    pose = assess(Hands(frame, (hand,)), Gesture())
    assert pose.victory and not pose.valid
    assert not assess(Hands(frame, (hand, hand)), Gesture()).victory
    closed = hand.copy()
    closed[5:9] = hand[9:13] - (0.02, 0, 0)
    assert not assess(Hands(frame, (closed,)), Gesture()).victory
    hand[13:17] = hand[9:13] + (0.04, 0, 0)
    assert not assess(Hands(frame, (hand,)), Gesture()).victory


def test_anchor_uses_pixel_distances_and_rejects_offscreen_points():
    points = [Namespace(x=0.5, y=0.3) for _ in range(478)]
    points[33] = Namespace(x=0.4, y=0.5)
    points[263] = Namespace(x=0.6, y=0.6)
    points[9].y = 0.4
    anchor = forehead_from_landmarks(points, 200, 100)
    assert anchor.x == pytest.approx(100)
    assert anchor.y == pytest.approx(33)
    assert anchor.span == pytest.approx(hypot(40, 10))
    assert anchor.roll == pytest.approx(atan2(10, 40))
    points[151].x = -1
    assert forehead_from_landmarks(points, 200, 100) is None


def test_missing_face_model_has_setup_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_models"):
        FaceTracker(tmp_path)


def test_v_sign_arms_without_plate_and_rearms_only_after_release(scene):
    _, live, _, sample = scene
    app = Application(Namespace(input=None), Settings(effect=Effect(laser_seconds=0.7)))
    app.face_tracker = Mock()
    app.face_tracker.track.return_value = FACE
    app.pipeline = Namespace(
        frames=Latest(),
        hands=Latest(),
        segmentation=Latest(),
        camera_fault=Latest(),
        vision_fault=Latest(),
    )

    def tick(i, held=True):
        frame = sample(index=i, stamp=i / 10).frame
        app.pipeline.frames.put(frame)
        app.pipeline.hands.put(Hands(frame, (victory(),) if held else ()))
        return app.update(frame.time)[0]

    for i in range(4):
        assert tick(i) is live
    assert app.effect.state is State.ARMING
    app.face_tracker.track.assert_not_called()
    tick(4)
    assert app.effect.state is State.LASER
    assert tick(5) is not live
    for i in range(6, 20):
        tick(i)
    assert app.effect.state is State.LIVE
    for i in range(20, 25):
        tick(i, held=False)
    for i in range(25, 31):
        tick(i)
    assert app.effect.state is State.LASER
    app.handle(keyboard(27), 3, sample().frame, None)
    assert tick(31) is live
    app.handle("gesture", 3.1, sample().frame, None)
    for i in range(32, 45):
        assert tick(i, held=i >= 37) is live
    assert app.effect.state is State.LIVE
    app.handle(keyboard(ord("L")), 4.4, sample().frame, None)
    assert app.effect.state is State.LASER
    app.handle("restore", 4.4, sample().frame, None)
    assert app.effect.state is State.LIVE


def test_laser_cannot_interrupt_crows_or_reveal_hidden_camera(scene):
    plate, live, _, sample = scene
    state = EffectState(Effect(), seed=42)
    person = sample()
    assert not state.trigger(1, person.frame, person, plate, 0.2)
    assert not state.start_laser(1.1, FACE, 256)
    assert state.render(4, live) is plate
    assert not state.start_laser(4.1, FACE, 256)
    assert state.render(4.2, live, FACE) is plate
    state.restore(4.3)
    assert not state.start_laser(4.4, FACE, 256)
    assert state.state is State.RETURNING


def test_tracking_loss_and_retries_keep_feed_live(scene):
    _, live, _, sample = scene
    app = Application(Namespace(input=None), Settings())
    app.face_tracker = Mock()
    app.face_tracker.track.return_value = None
    app.handle("laser", 1, sample().frame, None)
    assert app.effect.state is State.LIVE and "Face" in app.notice
    assert app.effect.start_laser(2, FACE, 256)
    assert app.effect.render(2.1, live) is live
    assert app.effect.state is State.LIVE


def test_renderer_is_repeatable_and_tracks_roll_without_writing_camera_buffers(scene):
    _, live, mask, _ = scene
    live.flags.writeable = mask.flags.writeable = False
    eye = ThirdEye(7, FACE, 256)
    assert eye.render(live, FACE, 0, mask) is live
    charge = eye.render(live, FACE, 0.3, mask)
    beam = eye.render(live, FACE, 0.63, mask)
    assert np.array_equal(beam, ThirdEye(7, FACE, 256).render(live, FACE, 0.63, mask))
    assert not np.array_equal(beam, charge)
    tilt = Forehead(FACE.x, FACE.y, FACE.span, 0.45)
    assert not np.array_equal(beam[:, -30:], eye.render(live, tilt, 0.63, mask)[:, -30:])
    edge = Forehead(254, 2, 20, -0.4)
    assert ThirdEye(7, edge, 256).render(live, edge, 0.6).shape == live.shape
    assert eye.render(live, FACE, 1) is live


def test_impact_freezes_the_picture_and_shards_clear_to_current_video(scene):
    current, live, mask, _ = scene
    live.flags.writeable = mask.flags.writeable = False
    laser = EffectState(Effect(laser_seconds=1), seed=17)
    assert laser.start_laser(0, FACE, 256)
    assert laser.needs_face
    cracked = laser.render(0.70, live, FACE, mask)
    assert not laser.needs_face
    flying = laser.render(0.80, current)
    assert not np.array_equal(cracked, flying)
    assert np.array_equal(flying, laser.render(0.80, live))
    # Even the corners expose the dark space behind the flying pieces.
    dark = laser.render(0.90, current)
    for corner in (dark[:24, :24], dark[:24, -24:], dark[-24:, :24], dark[-24:, -24:]):
        assert np.mean(corner.mean(axis=2) < 40) > 0.3
    assert not np.array_equal(laser.render(0.97, current), laser.render(0.97, live))
    assert laser.render(1, current) is current
    assert laser.state is State.LIVE and laser.effect is None


def test_shatter_is_repeatable_after_dropped_frames_and_tracks_aim(scene):
    _, live, mask, _ = scene
    eye = ThirdEye(21, FACE, 256)
    eye.render(live, FACE, 0.68, mask)
    pieces = eye.render(live, None, 0.79)
    skipped = ThirdEye(21, FACE, 256).render(live, FACE, 0.79, mask)
    assert np.array_equal(skipped, pieces)
    tilted = ThirdEye(21, FACE, 256)
    tilted.render(live, Forehead(125, 48, 35, 0.55), 0.79, mask)
    assert tilted.shatter.hit[1] > eye.shatter.hit[1]


@pytest.mark.parametrize("action", ["restore", "bypass"])
def test_cancel_during_shatter_discards_snapshot(scene, action):
    current, live, _, sample = scene
    app = Application(Namespace(input=None), Settings())
    app.effect.start_laser(0, FACE, 256)
    app.effect.render(2.9, live, FACE)
    assert app.effect.state is State.LASER and not app.effect.needs_face
    app.handle(action, 2.91, sample().frame, None)
    assert app.effect.render(2.92, current) is current
    assert app.effect.effect is None
