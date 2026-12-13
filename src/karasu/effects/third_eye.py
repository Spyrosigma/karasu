"""A live, face-anchored third eye and a foreshortened energy beam."""

from math import cos, degrees, hypot, pi, sin

import cv2
import numpy as np

from karasu.effects.dissolve import smooth
from karasu.effects.shatter import Shatter
from karasu.effects.swarm import blend, polygon
from karasu.types import Mask, Pixels
from karasu.vision.face import Forehead

AA = cv2.LINE_AA
GOLD = (27, 167, 255)
CYAN = (255, 201, 33)
WHITE = (255, 255, 255)
DURATION = 3.6
FIRE = 1.85
IMPACT = 2.38


def _eye(frame, center, span, roll, t):
    # Draw at a fixed resolution. The lids clip the iris as they open and close.
    opening = smooth((t - 0.19) / 0.26)
    alpha = smooth(t / 0.18)
    eye = np.zeros((180, 360, 4), np.uint8)
    black = (22, 8, 19, 255)
    amber = (*GOLD, 255)
    u = np.linspace(-1, 1, 41)
    arc = 1 - u**2

    def lid(radius, height):
        x = 180 + u * radius
        upper = np.column_stack((x, 90 - arc * height))
        lower = np.column_stack((x, 90 + arc * height * 0.85))
        return np.vstack((upper, lower[::-1]))

    def stroke(sign, points):
        polygon(eye, [(180 + sign * x, 90 + y * opening) for x, y in points], amber)

    for sign in (-1, 1):
        stroke(sign, [(92, -34), (139, -21), (179, -49), (153, -11), (174, 0), (140, 5)])
        stroke(sign, [(136, 8), (150, 29), (98, 44), (128, 23)])
    polygon(eye, lid(165, 12 + opening * 66), amber)
    polygon(eye, lid(158, 9 + opening * 59), black)
    if opening:
        iris = np.zeros_like(eye)
        iris[:] = (215, 246, 255, 255)
        pupil = (180, 88)
        for radius, ink in [
            (58, black),
            (51, (163, 57, 10, 255)),
            (43, (*CYAN, 255)),
            (34, (255, 249, 110, 255)),
            (26, (250, 160, 25, 255)),
        ]:
            cv2.circle(iris, pupil, radius, ink, -1, AA)
        for a in np.arange(20) * pi / 10 + t * 2:
            p = (round(180 + 31 * cos(a)), round(88 + 31 * sin(a)))
            q = (round(180 + 47 * cos(a)), round(88 + 47 * sin(a)))
            cv2.line(iris, p, q, (255, 211, 104, 255), 2, AA)
        polygon(iris, [(180, 47), (195, 88), (180, 128), (165, 88)], black)
        cv2.circle(iris, (164, 68), 11, (*WHITE, 255), -1, AA)
        cv2.circle(iris, (201, 102), 5, (*WHITE, 255), -1, AA)
        aperture = np.zeros(eye.shape[:2], np.uint8)
        polygon(aperture, lid(127, 52 * opening), 255)
        cv2.copyTo(iris, aperture, eye)
    size = max(14, round(span * 0.78))
    matrix = cv2.getRotationMatrix2D((180, 90), -degrees(roll), size / 180)
    matrix[:, 2] += (size - 180, size - 90)
    sprite = cv2.warpAffine(eye, matrix, (size * 2, size * 2))
    sprite = cv2.resize(sprite, (size, size), interpolation=cv2.INTER_AREA)
    blend(frame, sprite, *center, alpha)


def _aura(frame, mask, matrix, t, strength):
    """Pull the tracked contour upwards into flickering tongues of golden light."""
    h, w = frame.shape[:2]
    shape = (w // 4, h // 4)
    transform = matrix / 4
    matte = cv2.warpAffine(mask, transform, shape)
    matte = cv2.GaussianBlur(matte, (5, 5), 0.9)
    y, x = np.indices(matte.shape, dtype=np.float32)
    unit = h / 720
    # Advect the contour upwards at different speeds. The lower frequencies
    # bend each plume, while smaller eddies break up the tips.
    phase = x / unit + 6 * np.sin(y * 0.067 / unit + 7 * t + np.sin(x * 0.05 / unit))
    height = (
        0.5
        + 0.19 * np.sin(phase * 0.29 + 4 * t)
        + 0.19 * np.sin(phase * 0.71 - 3 * t)
        + 0.12 * np.sin(phase * 1.47 + t)
    )
    lift = strength * unit * (9 + 49 * height**2)
    u = x + (w / 8 - x) * (0.004 / unit) * lift
    v = y + lift
    flames = cv2.remap(matte, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rim = cv2.dilate(matte, np.ones((5, 5), np.uint8)) - matte
    heat = np.clip(flames * (1 - matte) * (0.92 - 0.46 * height) + 0.62 * rim, 0, 1) * strength
    heat = cv2.GaussianBlur(heat, (3, 3), 0.59)
    haze = cv2.GaussianBlur(heat, (0, 0), max(1, 6 * unit))
    color = cv2.merge([136 * heat**5, 181 * heat**2 + 78 * haze, 233 * heat + 125 * haze])
    cv2.add(frame, cv2.resize(cv2.convertScaleAbs(color), (w, h)), dst=frame)


def _arcs(light, center, radius, t, power):
    # Each jagged stroke lives for several video frames and travels around the eye.
    for i in range(5):
        tick = t * 8 + i * 1.6
        rng = np.random.default_rng(int(tick) + 101 * i)
        a = i * (2 * pi / 5) + t * 1.5
        angles = np.linspace(a, a + rng.uniform(0.5, 1.5), 16)
        r = radius * rng.uniform(0.72, 1.35) * rng.uniform(0.83, 1.17, 16)
        points = np.column_stack([np.cos(angles) * r, np.sin(angles) * r * 0.8]) + center
        pts = np.rint(points).astype(np.int32)
        k = power * sin(pi * (tick % 1))
        cv2.polylines(light, [pts], False, (246 * k, 96 * k, 32 * k), 4, AA)
        cv2.polylines(light, [pts], False, (255 * k, 255 * k, 235 * k), 1, AA)


def _beam(light, center, angle, elapsed, width, reach):
    """Project a widening shaft with travelling coils and expanding pressure rings."""
    direction = np.array((cos(angle), sin(angle)))
    normal = np.array((-sin(angle), cos(angle)))
    length = reach * smooth(elapsed / 0.13)
    ratio = reach / hypot(*light.shape[:2])
    u = np.linspace(0, 1, 220)[:, None]
    axis = center + u * length * direction
    radius = width * (1 + u * (1.8 + 3.2 * ratio))
    wave = elapsed * 29
    for side in (-1, 1):
        outside = axis + normal * (radius * (1.95 + 0.3 * np.sin(29 * u - wave))) * side
        cv2.polylines(light, [np.rint(outside).astype(np.int32)], False, CYAN, 2, AA)
    for k, ink in [
        (1.44, (200, 42, 5)),
        (1.08, (255, 146, 0)),
        (0.71, (255, 234, 95)),
        (0.46, WHITE),
    ]:
        edge = normal * radius * (k + 0.07 * np.sin(u * 59 - wave))
        polygon(light, np.vstack([axis + edge, (axis - edge)[::-1]]), ink)

    # Draw only the near half of each turn over the beam.
    phase = u[:, 0] * max(8, 34 * ratio) - wave
    spiral = axis + normal * radius * 1.85 * np.sin(phase[:, None])
    front = np.cos(phase) > 0
    for segment in np.split(spiral, np.flatnonzero(np.diff(front)) + 1)[int(not front[0]) :: 2]:
        pts = np.rint(segment).astype(np.int32)
        cv2.polylines(light, [pts], False, (0, 98, 255), max(2, round(width * 0.43)), AA)
        cv2.polylines(light, [pts], False, (182, 246, 255), max(1, round(width * 0.13)), AA)
    for i in range(3):
        distance = (elapsed * 1.65 + i / 3) % 1
        pos = tuple(np.rint(center + direction * (length * distance**1.6)).astype(np.int32))
        r = width * (2.5 + 22 * ratio * distance**2)
        axes = (max(1, round(r * 0.31)), max(1, round(r)))
        cv2.ellipse(light, pos, axes, degrees(angle), 0, 360, (255, 219, 128), 3, AA)
        cv2.ellipse(light, pos, axes, degrees(angle), 82, 242, WHITE, 1, AA)
    # A rounded, incandescent tip comes into view as the beam turns at the lens.
    tip = tuple(np.rint(axis[-1]).astype(np.int32))
    for factor, color in [(1.08, CYAN), (0.80, (255, 246, 143)), (0.63, WHITE)]:
        cv2.circle(light, tip, round(radius[-1, 0] * factor), color, -1, AA)


class ThirdEye:
    def __init__(self, seed: int, anchor: Forehead, width: int):
        rng = np.random.default_rng(seed)
        self.dust = rng.random((130, 3))
        self.side = 1 if anchor.x < width / 2 else -1
        self.seed = seed
        self.shatter = None

    def _particles(self, light, center, t, power, blast):
        h, w = light.shape[:2]
        reach = hypot(w, h) * 0.64
        for a, offset, speed in self.dust:
            # Compress towards the eye during charge, reverse into radial speed lines at release.
            travel = abs(t - FIRE) * (0.37 + speed * 0.68) + max(0, t - FIRE) * 0.55
            d = (offset + travel) % 1
            angle = a * 2 * pi + (min(t, FIRE) - FIRE) * (speed - 0.5)
            r = (0.055 + d**1.6) * reach
            length = (0.002 + d * (0.03 * power + 0.23 * blast)) * reach
            dx, dy = cos(angle), sin(angle)
            x, y = center[0] + r * dx, center[1] + r * dy
            if not -length < x < w + length or not -length < y < h + length:
                continue
            k = power * min(1, d * 7, (1 - d) * 7) * (0.5 + 0.5 * speed)
            color = GOLD if a < 0.68 else CYAN
            cv2.line(
                light,
                (round(x), round(y)),
                (round(x + dx * length), round(y + dy * length)),
                tuple(c * k for c in color),
                1 + int(speed > 0.83),
                AA,
            )

    def render(
        self, live: Pixels, face: Forehead | None, progress: float, mask: Mask | None = None
    ) -> Pixels:
        if progress <= 0 or progress >= 1:
            return live
        elapsed = float(progress) * DURATION
        if elapsed < IMPACT or self.shatter is None:
            if face is None:
                return live
            frame, hit = self._charge(live, face, min(elapsed, IMPACT), mask)
            if elapsed < IMPACT:
                return frame
            self.shatter = Shatter(frame, hit, self.seed)
        return self.shatter.render(live, (elapsed - IMPACT) / (DURATION - IMPACT))

    def _charge(self, live, face, t, mask):
        h, w = live.shape[:2]
        power = smooth(t / 0.76)
        charge = smooth((t - 0.85) / 0.9)
        blast = smooth((t - FIRE) / 0.11)
        recoil = smooth((t - FIRE) / 0.12) * smooth((2.32 - t) / 0.35)

        # The camera pushes towards the moving face, then recoils at release.
        zoom = 1 + (0.42 * smooth(t / 1.55) - 0.26 * smooth((t - FIRE) / 0.17)) * power
        matrix = cv2.getRotationMatrix2D((face.x, face.y), 0, zoom)
        shake = recoil * sin(t * 76) * 6, recoil * cos(t * 88) * 4
        matrix[:, 2] += shake
        frame = cv2.warpAffine(live, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        center = (round(face.x + shake[0]), round(face.y + shake[1]))
        span = face.span * zoom
        values = np.arange(256)[:, None]
        shadows = np.array([0.55, 0.39, 0.35]) * values + [22, 3, 7]
        lut = np.rint(values * (1 - power) + shadows * power).astype(np.uint8)
        cv2.LUT(frame, lut[None], dst=frame)
        if mask is not None and power > 0.01:
            _aura(frame, mask, matrix, t, power)
        # Reflected light across the brow, changing from gold to ice blue.
        tint = smooth((t - 0.9) / 0.65)
        radius = max(8, round(span * 1.3))
        x0, y0 = max(0, center[0] - radius), max(0, center[1] - radius)
        roi = frame[y0 : center[1] + radius, x0 : center[0] + radius]
        dy, dx = np.ogrid[y0 : y0 + roi.shape[0], x0 : x0 + roi.shape[1]]
        r2 = ((dx - center[0]).astype(np.float32) / span) ** 2 + (
            (dy - center[1]).astype(np.float32) / span
        ) ** 2
        halo = np.exp(-r2 * (8 - 5 * tint)) * power
        cast = cv2.merge(
            [halo * (22 + tint * 109), halo * (50 + tint * 29), halo * (92 - tint * 66)]
        )
        cv2.add(roi, cast, dst=roi, dtype=cv2.CV_8U)
        _eye(frame, center, span, face.roll, t)
        light = np.zeros_like(frame)
        self._particles(light, center, t, power, blast)
        _arcs(light, center, span * (1.4 - 1.1 * charge + 1.4 * blast), t, power)

        # The iris remains legible for a beat before the light gathers.
        core = smooth((t - 1.04) / 0.68)
        radius = span * (0.24 * core * (1 - smooth((t - 1.72) / 0.13)) + 0.14 * blast)
        hit = None
        if blast:
            # The sweep ends on the plane of the screen, well inside its edges.
            aim = face.roll - self.side * (0.47 - 0.66 * smooth((t - FIRE) / (IMPACT - FIRE)))
            reach = hypot(w, h)
            approach = smooth((t - IMPACT + 0.23) / 0.23)
            dx = self.side * cos(aim)
            dy = self.side * sin(aim)
            target_x = np.clip(center[0] + dx * w * 0.19, w * 0.25, w * 0.75)
            target_y = np.clip(center[1] + dy * w * 0.19, h * 0.22, h * 0.78)
            hit = round(target_x), round(target_y)
            end_x = dx * reach * (1 - approach) + (hit[0] - center[0]) * approach
            end_y = dy * reach * (1 - approach) + (hit[1] - center[1]) * approach
            _beam(
                light,
                center,
                np.arctan2(end_y, end_x),
                t - FIRE,
                span * blast * 0.19,
                hypot(end_x, end_y),
            )
        if core:
            r = max(1, round(radius))
            cv2.circle(light, center, r, CYAN, -1, AA)
            cv2.circle(light, center, round(r * 0.79), WHITE, -1, AA)
            flare = smooth((t - 1.49) / 0.31) * smooth((2.25 - t) / 0.36)
            for length, thickness in ((2.5, 0.018), (0.035, 1.1)):
                axes = (round(span * length * flare), round(span * thickness * flare))
                cv2.ellipse(light, center, axes, degrees(face.roll), 0, 360, WHITE, -1, AA)

        # Two scales of bloom give the streaks a crisp edge and cast light onto the face.
        small = cv2.resize(light, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        close = cv2.GaussianBlur(small, (0, 0), 1.6)
        wide = cv2.GaussianBlur(cv2.resize(small, (w // 12, h // 12)), (0, 0), 4.0)
        cv2.addWeighted(close, 0.52, cv2.resize(wide, close.shape[1::-1]), 0.54, 0, dst=close)
        cv2.max(frame, light, dst=frame)
        cv2.add(frame, cv2.resize(close, (w, h)), dst=frame)
        return frame, hit
