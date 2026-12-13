import numpy as np

from karasu.config import Background
from karasu.vision.background import CleanPlate


def test_calibration_rejects_people_and_waits_for_countdown(scene):
    plate, _, mask, sample = scene
    empty = np.zeros_like(mask)
    capture = CleanPlate(Background(calibration_frames=3, countdown=2))
    capture.begin(1)
    capture.observe(sample(1, 2, plate, empty))
    capture.observe(sample(2, 3, plate, empty))
    capture.observe(sample(3, 3.1))
    assert capture.image is None
    assert "Step out" in capture.tick(3.2)
    for i, adjustment in enumerate([0, 4, 0], start=4):
        capture.observe(sample(i, 3.5, plate + adjustment, empty))
    assert np.array_equal(capture.image, plate)
    assert not capture.check_geometry(sample(source_size=(300, 144)).frame)
    assert capture.image is None


def test_person_and_exposure_shift_keep_the_plate(scene):
    plate, subject, mask, sample = scene
    empty = np.zeros_like(mask)
    capture = CleanPlate(Background(calibration_frames=1, countdown=0))
    capture.begin(0)
    capture.observe(sample(1, 1, plate, empty))
    for i in range(8):
        capture.observe(sample(i + 2, i + 2, plate + 50, empty))
        capture.observe(sample(i + 20, i + 20, subject, mask))
    assert np.array_equal(capture.image, plate)


def test_camera_move_discards_the_plate(scene):
    plate, _, mask, sample = scene
    empty = np.zeros_like(mask)
    textured = plate.copy()
    textured[:, :128] = (30, 40, 50)
    textured[:, 128:] = (140, 150, 160)
    capture = CleanPlate(Background(calibration_frames=1, countdown=0))
    capture.begin(0)
    capture.observe(sample(1, 1, textured, empty))
    shifted = np.roll(textured, 80, axis=1)
    for i in range(7):
        assert capture.observe(sample(i + 2, i + 2, shifted, empty)) is None
        assert capture.image is not None
    assert "calibrate again" in capture.observe(sample(10, 10, shifted, empty))
    assert capture.image is None


def test_calibration_timeout_discards_a_partial_capture():
    capture = CleanPlate(Background(calibration_frames=1, countdown=0))
    capture.begin(10)
    assert "Calibration stopped" in capture.tick(30)
    assert not capture.active


def test_resolution_change_mid_capture_discards_samples(scene):
    plate, _, mask, sample = scene
    empty = np.zeros_like(mask)
    capture = CleanPlate(Background(calibration_frames=2, countdown=0))
    capture.begin(0)
    capture.observe(sample(1, 1, plate, empty))
    assert "size changed" in capture.observe(sample(2, 2, plate, empty, (300, 144)))
    assert capture.image is None
