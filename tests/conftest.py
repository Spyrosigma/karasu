import numpy as np
import pytest

from karasu.types import Frame, Segmentation


@pytest.fixture
def scene():
    plate = np.full((144, 256, 3), (70, 80, 90), np.uint8)
    subject = plate.copy()
    subject[32:134, 96:163] = (20, 170, 220)
    mask = np.zeros(plate.shape[:2], np.float32)
    mask[32:134, 96:163] = 1

    def sample(index=1, stamp=1.0, image=subject, alpha=mask, source_size=(256, 144)):
        return Segmentation(Frame(index, stamp, image, source_size), alpha)

    return plate, subject, mask, sample
