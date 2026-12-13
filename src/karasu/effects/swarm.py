"""Procedural corvid flight poses and clipped sprite compositing."""

from functools import lru_cache
from math import cos, pi, sin

import cv2
import numpy as np

POSES = 24
INK = (15, 10, 10, 255)
SLATE = (43, 32, 29, 255)
RIM = (86, 62, 52, 255)


def polygon(image, points, value):
    cv2.fillPoly(image, [np.rint(points).astype(np.int32)], value, lineType=cv2.LINE_AA)


def _wing(canvas, phase, side, yaw):
    # Project the shoulder, wrist and primaries separately. The hand trails the
    # arm on the downstroke and folds towards the tail during recovery.
    lift = cos(phase)
    tip_lift = cos(phase - 0.68)
    tuck = max(0, -sin(phase))
    across = (1 - yaw**2) ** 0.5

    def point(span, forward, up):
        return (
            128 + side * across * span + (yaw - (0.82 if side > 0 else 0.38) * lift) * forward,
            128 - 0.21 * side * yaw * span - (0.24 * across + 0.14 + 0.3 * lift) * forward - up,
        )

    elbow = 29 - 5 * lift**2
    wrist = 59 - 14 * lift**2 - 9 * tuck
    wrist_height = 46 * lift + 4
    shoulder = point(4, 12, 5)
    joint = point(elbow, 7 - 8 * tuck, 22 * lift + 7)
    hand = point(wrist, 24 - 12 * tuck, wrist_height)

    # Long, splayed fingers give a distinct silhouette even at webcam sizes.
    def trailing(u):
        return point(
            wrist * u, -21 - 12 * tuck - 7 * sin(pi * u), wrist_height * u - 10 - 5 * sin(pi * u)
        )

    back = [trailing(u) for u in (1, 0.81, 0.64, 0.45, 0.27)]
    root = point(4, -21, -3)
    polygon(canvas, [shoulder, joint, hand, *back, root], INK)
    polygon(
        canvas,
        [
            hand,
            point(wrist + 9, 18 - 12 * tuck, wrist_height + 8 * tip_lift),
            point(wrist + 9, -25 - 12 * tuck, wrist_height - 12 + 8 * tip_lift),
            back[0],
        ],
        INK,
    )

    def primary(i, length):
        span = length * (1 - 0.44 * tip_lift**2 - 0.19 * tuck) - 0.45 * i
        forward = 26 - i * 6.3 - 18 * tuck
        up = length * 0.82 * tip_lift - i * (1.6 + 1.3 * tip_lift)

        def blade(u, offset):
            return point(
                wrist - 7 + u * (span + 7),
                (21 - 4 * i - 11 * tuck) * (1 - u) + forward * u + offset,
                wrist_height + up * u + offset * 0.36 + 3 * sin(pi * u),
            )

        polygon(
            canvas,
            [
                blade(0, 6),
                blade(0.6, 3),
                blade(1, 0),
                blade(0.91, -2),
                blade(0.45, -6),
                blade(0, -10),
            ],
            INK,
        )

    for i, length in enumerate((39, 50, 55, 55, 53, 49, 43, 35, 26, 19)):
        primary(i, length)

    # Overlapping rows of coverts, with a blue sheen on the leading edge.
    coverts = [
        point(
            wrist + (14 if i % 2 == 0 else 6),
            18 - i * 4 - 14 * tuck,
            wrist_height + 9 * tip_lift - i * 1.4,
        )
        for i in range(10)
    ]
    polygon(
        canvas,
        [shoulder, joint, hand, *coverts, *[(x, y - 5) for x, y in back], root],
        (29, 20, 19, 255) if side > 0 else (35, 25, 22, 255),
    )
    for u in (0.4, 0.56, 0.72, 0.88):
        x, y = trailing(u)
        polygon(canvas, [point(wrist * u, 1, wrist_height * u), (x, y), trailing(u - 0.08)], INK)
    polygon(
        canvas,
        [shoulder, joint, hand, coverts[0], (hand[0], hand[1] + 6), (joint[0], joint[1] + 8)],
        SLATE,
    )
    polygon(canvas, [joint, hand, coverts[0], (hand[0], hand[1] + 2)], RIM)


@lru_cache(maxsize=POSES * 3)
def _crow(pose: int, view: int):
    """Cache the unbanked drawings only. Scale and roll vary continuously in flight."""
    canvas = np.zeros((256, 256, 4), np.uint8)
    phase = pose * 2 * pi / POSES
    yaw = (0.44, 0.64, 0.83)[view]
    _wing(canvas, phase, 1, yaw)

    def body(x, y):
        return (128 + x * yaw, 128 + y - x * (0.46 - yaw * 0.35))

    # Fanned tail, breast and a tucked pair of feet.
    for i in range(-2, 3):
        polygon(
            canvas,
            [
                body(-14, 0),
                body(-70 + i * i, 7 * i + 7),
                body(-70 + i * i, 7 * i + 14),
                body(-18, 11),
            ],
            INK,
        )
    polygon(
        canvas,
        [body(-17, 6), body(-41, 16), body(-34, 17), body(-38, 20), body(-23, 16), body(-7, 10)],
        INK,
    )
    polygon(
        canvas,
        [
            body(-38, 3),
            body(-21, -10),
            body(2, -14),
            body(23, -13),
            body(32, -6),
            body(26, 6),
            body(16, 15),
            body(5, 18),
            body(-10, 16),
            body(-29, 7),
        ],
        (11, 7, 8, 255),
    )
    hx, hy = body(27, -8)
    hx, hy = round(hx), round(hy)
    cv2.line(canvas, (128, 128), (hx, hy), INK, 23, cv2.LINE_AA)
    cv2.circle(canvas, (hx, hy), 12, INK, -1, cv2.LINE_AA)
    # Heavy bill and swept brow.
    bill = round(12 + 16 * yaw)
    polygon(
        canvas,
        [
            (hx + 5, hy - 6),
            (hx + bill - 6, hy - 5),
            (hx + bill, hy - 1),
            (hx + bill + 1, hy + 3),
            (hx + bill - 3, hy + 1),
            (hx + 6, hy + 5),
        ],
        INK,
    )
    polygon(
        canvas, [(hx + 9, hy - 5), (hx + bill - 6, hy - 4), (hx + bill, hy), (hx + 11, hy - 2)], RIM
    )
    polygon(
        canvas,
        [
            (hx - 19, hy + 1),
            (hx - 8, hy - 9),
            (hx, hy - 12),
            (hx + 7, hy - 9),
            (hx + 10, hy - 6),
            (hx, hy - 8),
        ],
        SLATE,
    )
    _wing(canvas, phase, -1, yaw)
    eye = (hx + 5, hy - 1)
    cv2.circle(canvas, eye, 3, (22, 18, 99, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, eye, 2, (30, 54, 248, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, eye, 1, (132, 192, 255, 255), -1, cv2.LINE_AA)
    return canvas


def crow_sprite(size: int, pose: int, bank: float, facing: int, view: int = 1):
    # Supersample small silhouettes so the wingtips don't shimmer.
    pixels = size * 2 if size < 150 else size
    transform = cv2.getRotationMatrix2D((128, 128), bank, pixels / 256)
    transform[:, 2] += pixels / 2 - 128
    if facing < 0:
        transform[:, 0] *= -1
        transform[:, 2] -= transform[:, 0] * 256
    sprite = cv2.warpAffine(_crow(pose % POSES, view), transform, (pixels, pixels))
    if pixels != size:
        return cv2.resize(sprite, (size, size), interpolation=cv2.INTER_AREA)
    if size > 300:
        # Directional shutter softness as the nearest birds sweep past.
        cv2.blur(sprite, (2 * (size // 220) + 1, 3), dst=sprite)
    return sprite


def blend(frame, sprite, x: float, y: float, opacity: float = 1):
    h, w = sprite.shape[:2]
    left, top = round(x - w / 2), round(y - h / 2)
    x0, x1 = max(left, 0), min(left + w, frame.shape[1])
    y0, y1 = max(top, 0), min(top + h, frame.shape[0])
    if x1 <= x0 or y1 <= y0 or opacity <= 0:
        return
    src = sprite[y0 - top : y1 - top, x0 - left : x1 - left]
    roi = frame[y0:y1, x0:x1]
    alpha = cv2.extractChannel(src, 3).astype(np.float32) * (min(1, float(opacity)) / 255)
    cv2.blendLinear(cv2.cvtColor(src, cv2.COLOR_BGRA2BGR), roi, alpha, 1 - alpha, dst=roi)
