from dataclasses import dataclass

import numpy as np

from karasu.config import Gesture
from karasu.types import Hands

FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
CONNECTIONS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)


def angle(a, b, c) -> float:
    x, y = a - b, c - b
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    if denominator < 1e-6:
        return 0
    return float(np.degrees(np.arccos(np.clip(np.dot(x, y) / denominator, -1, 1))))


@dataclass(frozen=True)
class Pose:
    valid: bool = False
    tips: float = 0
    palms: float = 0
    index: tuple[float, float] = (0, 0)
    curled: tuple[int, int] = (0, 0)
    origin: tuple[float, float] | None = None
    victory: bool = False


def assess(hands: Hands, config: Gesture) -> Pose:
    if len(hands.landmarks) not in (1, 2):
        return Pose()
    dimensions = np.array([hands.frame.width, hands.frame.height, hands.frame.width])
    points = [hand * dimensions for hand in hands.landmarks]
    if not all(hand.shape == (21, 3) and np.isfinite(hand).all() for hand in points):
        return Pose()
    sizes = [np.linalg.norm(hand[9] - hand[0]) for hand in points]
    if min(sizes) < 2:
        return Pose()
    if len(points) == 1:
        hand = points[0]
        straight = [
            angle(hand[mcp], hand[pip], hand[tip]) > config.index_angle
            and np.linalg.norm(hand[tip] - hand[0]) > 1.35 * sizes[0]
            for mcp, pip, tip in FINGERS[:2]
        ]
        folded = [
            angle(hand[mcp], hand[pip], hand[tip]) < config.curl_angle
            or np.linalg.norm(hand[tip] - hand[0]) < 1.18 * sizes[0]
            for mcp, pip, tip in FINGERS[2:]
        ]
        spread = np.linalg.norm(hand[8, :2] - hand[12, :2]) / sizes[0]
        return Pose(victory=bool(all(straight) and all(folded) and spread > 0.40))
    scale = float(np.mean(sizes))
    a, b = points
    # Cross-hand distances are measured in image space. Each hand's z has its own origin.
    tips = float(np.linalg.norm(a[8, :2] - b[8, :2]) / scale)
    palms = float(
        np.linalg.norm(
            a[[0, 5, 9, 13, 17], :2].mean(axis=0) - b[[0, 5, 9, 13, 17], :2].mean(axis=0)
        )
        / scale
    )
    index = [angle(hand[5], hand[6], hand[8]) for hand in points]
    curled = [
        sum(
            angle(hand[mcp], hand[pip], hand[tip]) < config.curl_angle
            or np.linalg.norm(hand[tip] - hand[mcp]) < size * 0.67
            for mcp, pip, tip in FINGERS[1:]
        )
        for hand, size in zip(points, sizes)
    ]
    valid = (
        tips < config.tip_distance
        and palms < config.palm_distance
        and min(index) > config.index_angle
        and min(curled) >= 2
    )
    # The gap between the index fingers is the focus of the effect.
    origin = None
    if valid:
        x, y = (a[5, :2] + b[5, :2] + a[8, :2] + b[8, :2]) / 4
        origin = float(x), float(y)
    return Pose(valid, tips, palms, (index[0], index[1]), (curled[0], curled[1]), origin)


class Debouncer:
    def __init__(self, config: Gesture, max_age: float):
        self.hold = config.hold_ms / 1000
        self.release = config.release_ms / 1000
        self.max_age = max_age
        self.last = None
        self.valid_since = None
        self.invalid_since = None
        self.locked = False

    def reset_hold(self) -> None:
        self.valid_since = None
        self.invalid_since = None

    def latch(self) -> None:
        self.locked = True
        self.reset_hold()

    def progress(self, now: float) -> float:
        if self.valid_since is None or self.last is None or now - self.last > self.max_age:
            return 0
        return min(1, (self.last - self.valid_since) / self.hold)

    def observe(self, valid: bool, timestamp: float, permit: bool) -> bool:
        if self.last is not None and timestamp <= self.last:
            return False
        if self.last is not None and timestamp - self.last > self.max_age:
            self.reset_hold()
        self.last = timestamp
        if not valid:
            self.valid_since = None
            if self.invalid_since is None:
                self.invalid_since = timestamp
            if permit and timestamp - self.invalid_since >= self.release:
                self.locked = False
            return False
        self.invalid_since = None
        if self.locked or not permit:
            self.valid_since = None
            return False
        if self.valid_since is None:
            self.valid_since = timestamp
        return timestamp - self.valid_since >= self.hold
