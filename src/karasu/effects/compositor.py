from dataclasses import dataclass
from math import cos, pi, sin

import cv2
import numpy as np

from karasu.config import Effect
from karasu.effects.dissolve import Dissolve, char_edge, smooth, turbulence
from karasu.effects.particles import Embers, Smoke, draw_feather
from karasu.effects.swarm import POSES, blend, crow_sprite
from karasu.types import Pixels, Segmentation

DURATION = 2.4


@dataclass(frozen=True)
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    depth: float
    birth: float
    life: float
    phase: float
    variant: int


def fly(frame, p, age, scale, opacity):
    # Slower beats on the birds in the foreground. They gather speed and
    # grow in perspective as they pull past the lens.
    side = 1 if p.vx > 0 else -1
    beat = p.phase + age * (4.6 - 1.9 * p.depth) * 2 * pi
    arc = age * (3.8 + p.depth) + p.phase
    near = p.depth**8
    x = p.x + p.vx * age * (0.8 + age * (0.32 + near))
    x += scale * 46 * (sin(arc) - sin(p.phase))
    y = p.y + p.vy * age - scale * (91 * age**2 + 34 * (cos(arc) - cos(p.phase)))
    y += p.size * 0.036 * sin(beat)
    bank = side * (10 + 21 * sin(arc) + 6 * cos(beat))
    growth = 0.4 + 0.6 * smooth(age / 0.25) + age * (0.15 + 2.85 * near)
    size = max(8, round(p.size * growth))
    h, w = frame.shape[:2]
    if not (-size / 2 < x < w + size / 2 and -size / 2 < y < h + size / 2):
        return
    pose = round(beat * POSES / (2 * pi))
    sprite = crow_sprite(size, pose, bank, side, p.variant)
    blend(frame, sprite, x, y, opacity)


def nightfall(frame, t):
    # A short, cool exposure dip at impact, easing back to the untouched room.
    shade = smooth(t / 0.22) * smooth((1.64 - t) / 1.02)
    impact = smooth(1 - abs(t - 0.21) / 0.105)
    if shade:
        values = np.arange(256, dtype=np.float32)[:, None]
        grade = values * (1 - shade * np.array([0.29, 0.44, 0.40]) - impact * 0.25)
        grade += shade * np.array([12, 2, 5])
        cv2.LUT(frame, np.clip(grade, 0, 255).astype(np.uint8)[None], dst=frame)


def flare(frame, center, scale, t):
    # A pinprick gathers between the fingers, then stretches on the beat.
    power = smooth(t / 0.2) * smooth((0.39 - t) / 0.18)
    radius = 0.28 + 0.72 * power
    cx, cy = map(round, center)
    h, w = frame.shape[:2]
    rx, ry = round(460 * scale), round(128 * scale)
    left, right = max(0, cx - rx), min(w, cx + rx)
    top, bottom = max(0, cy - ry), min(h, cy + ry)
    x = (np.arange(left, right, dtype=np.float32) - cx) / (radius * scale)
    y = (np.arange(top, bottom, dtype=np.float32)[:, None] - cy) / (radius * scale)
    halo = np.exp(-(x**2 + y**2) / 2900)
    streak = np.exp(-abs(x) / 116 - abs(y) / 2.4) * np.clip(4 - abs(x) / 115, 0, 1)
    core = np.exp(-(x**2 + y**2) / 150)
    light = cv2.merge(
        [
            core * 310 + streak * 150,
            core * 440 + streak * 246 + halo * 40,
            core * 600 + streak * 780 + halo * 212,
        ]
    )
    roi = frame[top:bottom, left:right]
    cv2.addWeighted(roi, 1, light, power, 0, dst=roi, dtype=cv2.CV_8U)


class Compositor:
    def __init__(self, config: Effect, plate: Pixels, sample: Segmentation, seed: int, origin=None):
        self.config = config
        self.plate = plate
        rng = np.random.default_rng(seed)
        self.dissolve = Dissolve(plate, sample, rng, origin)
        height, width = sample.mask.shape
        self.scale = scale = height / 720
        stride = 4
        ys, xs = np.nonzero(sample.mask[::stride, ::stride] > 0.5)
        if not len(ys):
            stride = 1
            ys, xs = np.nonzero(sample.mask > 0.5)
        xs, ys = xs * stride, ys * stride
        cx, _ = self.dissolve.center
        times = self.dissolve.release(xs, ys)
        weights = sample.mask[ys, xs].astype(np.float64) * (1.3 - 0.68 * ys / height)
        weights /= weights.sum()
        self.smoke = Smoke(self.dissolve, rng, config.smoke_count) if config.smoke_count else None
        sparks = rng.choice(len(xs), size=config.ember_count, p=weights)
        self.embers = Embers(np.column_stack((xs[sparks], ys[sparks])), times[sparks], scale, rng)
        self.crows, self.feathers = [], []
        # Stagger up to three foreground passes. Alternate their directions so
        # their silhouettes separate even when the segmentation is very small.
        passes = min(3, config.crow_count // 8)
        first_side = int(rng.choice([-1, 1]))
        for layer, count in [
            (self.crows, config.crow_count),
            (self.feathers, config.feather_count),
        ]:
            chosen = rng.choice(len(xs), size=count, p=weights)
            for i, index in enumerate(chosen):
                x, y = int(xs[index]), int(ys[index])
                side = 1 if x + rng.normal(0, width * 0.12) > cx else -1
                depth = (i + rng.random()) / count
                if layer is self.crows:
                    vx = side * rng.uniform(220, 535)
                    vy = rng.uniform(-440, -100)
                    size = 61 + 141 * depth**2
                    birth = max(0.12, float(times[index]) + rng.uniform(-0.23, 0.09))
                    life = rng.uniform(1.42, 1.98)
                    if i >= count - passes:
                        lane = i - (count - passes)
                        side = first_side * (-1) ** lane
                        candidate = np.argmin(
                            abs(times - (0.39 + 0.17 * lane))
                            + abs(xs - (cx - side * width * 0.09)) / width
                            + abs(ys - (0.52 + lane * 0.16) * height) / height
                        )
                        x, y = int(xs[candidate]), int(ys[candidate])
                        birth = 0.24 + lane * 0.29
                        vx = side * rng.uniform(480, 576)
                        vy = rng.uniform(-252, -134)
                else:
                    vx, vy = side * rng.uniform(110, 870), rng.uniform(-930, -210)
                    size = 12 + 48 * depth**4
                    birth = max(0.1, float(times[index]) + rng.uniform(-0.20, 0.16))
                    life = rng.uniform(0.87, 2.37)
                layer.append(
                    Particle(
                        x,
                        y,
                        vx * scale,
                        vy * scale,
                        size * scale,
                        depth,
                        birth,
                        life,
                        rng.uniform(0, 2 * pi),
                        int(rng.integers(3)),
                    )
                )

    def render(self, elapsed: float) -> Pixels:
        if elapsed >= self.config.duration_seconds:
            return self.plate
        t = max(0.0, float(elapsed) / self.config.duration_seconds * DURATION)
        frame = self.dissolve.render(t, defocus=True)
        nightfall(frame, t)
        if 0.05 < t < 1.1:
            roi = frame[self.dissolve.roi]
            char_edge(roi, self.dissolve.field, t, self.dissolve.mask)
        if self.smoke:
            self.smoke.draw(frame, t)
        self.embers.draw(frame, t)
        if 0 < t < 0.39:
            flare(frame, self.dissolve.center, self.scale, t)
        for particles, draw in [(self.feathers, draw_feather), (self.crows, fly)]:
            for p in particles:
                age = t - p.birth
                if 0 < age < p.life:
                    opacity = smooth(min(age / 0.1, (p.life - age) / 0.32, (DURATION - t) / 0.29))
                    draw(frame, p, age, self.scale, opacity)
        return frame


class ReturnSweep:
    """A flock crosses the lens, revealing current video behind its leading edge."""

    def __init__(self, config: Effect, start: Pixels, seed: int):
        self.duration = config.return_seconds
        self.start = start
        h, w = start.shape[:2]
        rng = np.random.default_rng(seed)
        self.direction = int(rng.choice([-1, 1]))
        x = np.linspace(0, 1, w, dtype=np.float32)[:: self.direction]
        y = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
        scale = h / 720
        wave = 0.21 + 0.58 * x + 0.12 * y + 0.17 * turbulence(rng, w, h, scale)
        self.field = np.rint(np.clip(wave, 0.09, 0.91) * 255).astype(np.uint8)
        count = min(14, config.crow_count)
        self.birds = []
        for i in range(count):
            depth = (i + 1) / count
            size = round((82 + 490 * depth**4) * scale)
            self.birds.append((rng.random(), rng.uniform(-0.12, 0.12), rng.random(), size))
        sparks = rng.random((config.ember_count // 3, 2)) * [w, h]
        sx, sy = sparks.astype(int).T
        times = self.field[sy, sx] / 255
        self.embers = Embers(sparks, 4 * times, scale, rng)

    def render(self, elapsed: float, live: Pixels) -> Pixels:
        t = float(elapsed) / self.duration
        if t <= 0:
            return self.start
        if t >= 1:
            return live
        dt = np.arange(256, dtype=np.float32) / 255 - t
        alpha = cv2.LUT(self.field, np.clip(56 * dt + 0.5, 0, 1))
        frame = cv2.blendLinear(self.start, live, alpha, 1 - alpha)
        char_edge(frame, self.field, t, speed=3.6)
        fade = smooth(min(t, 1 - t) / 0.16)
        self.embers.draw(frame, t * 4, fade)
        h, w = live.shape[:2]
        for altitude, delay, phase, size in self.birds:
            flight = (t - 0.21 - delay - 0.12 * (altitude - 0.5)) / 0.58
            x = w * (flight if self.direction > 0 else 1 - flight)
            if not -size / 2 < x < w + size / 2:
                continue
            y = h * (altitude - 0.22 * (flight - 0.5) + 0.06 * sin(5 * flight + phase * 6))
            pose = round((phase + 2.7 * t) * POSES)
            bank = self.direction * (7 + 15 * sin(phase * 6 + t * 5))
            sprite = crow_sprite(size, pose, bank, self.direction, 2)
            blend(frame, sprite, x, y, fade)
        return frame
