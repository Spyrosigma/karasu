from argparse import Namespace
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
import pytest

from karasu.app import Application
from karasu.config import ROOT, Background, Settings
from karasu.effects.state_machine import State
from karasu.types import Frame
from karasu.vision.face import FaceTracker
from scripts.demo import FPS, HEIGHT, WIDTH, loft, presenter


@pytest.mark.skipif(
    not (ROOT / "models" / "face_landmarker.task").is_file(),
    reason="Download the face model to run the integration test",
)
def test_face_tracking_caches_frames_and_expires_on_empty_scene():
    room = loft()
    live, _ = presenter(room)
    tracker = FaceTracker(ROOT / "models")
    try:
        frame = Frame(0, 1, live, (WIDTH, HEIGHT))
        face = tracker.track(frame)
        assert face is not None
        assert 570 < face.x < 710 and 230 < face.y < 317
        assert tracker.track(frame) is face
        assert tracker.track(Frame(1, 1.04, room, (WIDTH, HEIGHT))) is not None
        assert tracker.track(Frame(2, 1.3, room, (WIDTH, HEIGHT))) is None
    finally:
        tracker.close()


@pytest.mark.skipif(
    not all(
        (ROOT / "models" / name).is_file()
        for name in ("selfie_segmenter.tflite", "hand_landmarker.task")
    ),
    reason="Download the official models to run the integration test",
)
def test_threaded_video_capture_calibration_and_disappearance(tmp_path: Path):
    path = tmp_path / "offline-camera.avi"
    plate = loft()
    live, _ = presenter(plate)
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    assert video.isOpened()
    try:
        for i in range(270):
            video.write(plate if i < 100 else live)
    finally:
        video.release()
    args = Namespace(input=path, output=None, clean_window=False, models=ROOT / "models")
    settings = Settings(background=Background(calibration_frames=5, countdown=0))
    app = Application(args, settings)
    app.connect()
    try:
        prepared = triggered = False
        deadline = monotonic() + 11
        while monotonic() < deadline:
            now = monotonic()
            output, frame, sample, _, _, status = app.update(now)
            assert app.pipeline.vision_fault.get() is None
            assert app.pipeline.camera_fault.get() is None, status
            app.send(output)
            if frame is not None and not prepared:
                assert output is frame.bgr
                app.handle("calibrate", now, frame, sample)
                prepared = True
            if (
                app.plate.image is not None
                and sample is not None
                and not triggered
                and np.mean(sample.mask > 0.5) > 0.1
            ):
                app.handle("trigger", now, frame, sample)
                assert app.effect.state is State.DISSOLVING, app.notice
                triggered = True
            if app.effect.state is State.HIDDEN:
                assert triggered
                assert np.array_equal(output, app.plate.image)
                app.handle("bypass", now, frame, sample)
                output, frame, *_ = app.update(monotonic())
                assert output is frame.bgr
                break
            sleep(0.02)
        else:
            pytest.fail("Capture, calibration or dissolve failed to reach HIDDEN")
    finally:
        assert app.close()
