import cv2
import numpy as np

from karasu.effects.state_machine import State
from karasu.output.preview import Preview
from karasu.vision.gesture import Pose


def test_progress_and_controls_are_local_only(scene, monkeypatch):
    views = {}
    for name in ("namedWindow", "resizeWindow", "setMouseCallback"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", views.__setitem__)
    preview = Preview(256, 144, True)
    _, subject, _, _ = scene
    original = subject.copy()
    for state in State:
        preview.show(
            subject,
            state,
            "Camera ready",
            "Camera",
            "OBS",
            30,
            True,
            True,
            0.45,
            True,
            True,
            None,
            None,
            Pose(),
            0.5,
        )
        assert np.array_equal(views[preview.output_title], original)
        assert views[preview.title].shape == (preview.height, preview.width, 3)
        assert len(preview.buttons) == 9
        assert any(button[-1] == "laser" for button in preview.buttons)
        for x0, y0, x1, y1, action in preview.buttons:
            assert x1 < preview.width and y1 < preview.height
            preview.mouse(cv2.EVENT_LBUTTONUP, (x0 + x1) // 2, (y0 + y1) // 2, 0, None)
            assert preview.click == action
