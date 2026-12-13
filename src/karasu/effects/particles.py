"""Ink, drifting plumage and incandescent fragments."""

from functools import lru_cache
from math import cos, exp, sin

import cv2
import numpy as np

from karasu.effects.dissolve import smooth, turbulence
from karasu.effects.swarm import blend, polygon


@lru_cache(maxsize=1)
def _feather():
    sprite = np.zeros((96, 96, 4), np.uint8)
    polygon(
        sprite,
        [
            (17, 82),
            (22, 62),
            (30, 57),
            (24, 58),
            (27, 47),
            (34, 40),
            (29, 41),
            (37, 32),
            (48, 24),
            (73, 17),
            (85, 8),
            (81, 22),
            (70, 37),
            (59, 41),
            (68, 41),
            (59, 51),
            (45, 57),
            (54, 56),
            (38, 68),
            (30, 69),
            (34, 71),
        ],
        (16, 10, 12, 255),
    )
    polygon(
        sprite,
        [(17, 82), (24, 59), (34, 53), (28, 54), (37, 36), (60, 24), (81, 12), (63, 30), (44, 45)],
        (49, 35, 33, 255),
    )
    cv2.polylines(
        sprite,
        [np.array([(13, 89), (29, 62), (48, 42), (73, 22)])],
        False,
        (95, 75, 72, 235),
        1,
        cv2.LINE_AA,
    )
    return sprite


@lru_cache(maxsize=384)
def feather_sprite(size: int, angle: int):
    matrix = cv2.getRotationMatrix2D((48, 48), angle, 1)
    rotated = cv2.warpAffine(_feather(), matrix, (96, 96))
    return cv2.resize(rotated, (size, size), interpolation=cv2.INTER_AREA)


class Smoke:
    """Advect the disintegrating silhouette through a curling flow field."""

    def __init__(self, dissolve, rng, count):
        h, w = dissolve.plate.shape[:2]
        sw, sh = max(1, w // 3), max(1, h // 3)
        shape = sw, sh
        self.opacity = 1.3 * (1 - exp(-count / 10))
        self.ink = np.empty_like(dissolve.plate)
        cv2.rectangle(self.ink, (0, 0), (w, h), (27, 16, 20), -1)
        self.scale = sh / 240
        self.x, self.y = np.meshgrid(
            np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32)
        )
        self.cx = dissolve.center[0] * sw / w
        # Smoke starts where the actual matte is breaking. Push plumes
        # through a rising flow so their edges evolve as they rise.
        mask = np.zeros((h, w), np.float32)
        mask[dissolve.roi] = dissolve.mask
        self.density = cv2.resize(mask, shape, interpolation=cv2.INTER_AREA)
        field = np.full((h, w), 255, np.uint8)
        field[dissolve.roi] = dissolve.field
        self.timing = cv2.resize(field, shape).astype(np.float32) / 255
        cloud = turbulence(rng, *shape, 0.9 * self.scale)
        curl = turbulence(rng, *shape, 0.8 * self.scale)
        self.wind_x = (cloud + np.sin(curl * 9) * 0.13) * (108 * self.scale)
        self.wind_y = (curl - np.cos(cloud * 10) * 0.14) * (90 * self.scale)
        self.veil = turbulence(rng, *shape, self.scale * 0.38)

    def draw(self, frame, t):
        if not 0.12 < t < 1.75:
            return
        dt = t - self.timing
        emission = np.clip((dt + 0.12) * 8, 0, 1) * np.clip((1.0 - dt) * 1.4, 0, 1)
        density = cv2.GaussianBlur(self.density * emission, (0, 0), max(1, self.scale * 5))
        age = max(0, t - 0.26)
        growth = smooth(age * 1.6)
        drift = self.y + age * 21 * self.scale
        flow_x = cv2.remap(
            self.wind_x, self.x, drift, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )
        flow_y = cv2.remap(
            self.wind_y, self.x, drift, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )
        u = self.cx + (self.x - self.cx) / (1 + 0.56 * age) + flow_x * (growth + 0.14)
        v = self.y + self.scale * age * 61 + flow_y * (growth + 0.14)
        cloud = cv2.remap(density, u, v, cv2.INTER_LINEAR)
        noise = cv2.remap(self.veil, u, v, cv2.INTER_LINEAR) + self.veil * 0.5
        opacity = smooth((1.75 - t) / 0.99) * self.opacity
        alpha = np.clip(cloud * (0.73 + noise * 1.74 - growth * 0.19) * opacity, 0, 0.92)
        alpha = cv2.GaussianBlur(alpha, (3, 3), 0.6)
        alpha = cv2.resize(alpha, frame.shape[1::-1])
        cv2.blendLinear(self.ink, frame, alpha, 1 - alpha, dst=frame)


def draw_feather(frame, p, age, scale, opacity):
    # The initial gust decays. The quill then oscillates and falls under gravity.
    gust = (1 - exp(-1.65 * age)) / 1.65
    wave = p.phase + age * (5 + 3 * p.depth)
    x = p.x + p.vx * gust + scale * (sin(wave) - sin(p.phase)) * (9 + 21 * age)
    y = p.y + p.vy * gust + scale * (102 * age**2 + 12 * sin(wave * 1.7))
    size = max(5, round(p.size * (0.8 + 0.2 * cos(wave)) / 3) * 3)
    angle = round((p.phase * 60 + 85 * sin(wave) + p.vx * age * 0.33) / 15) * 15
    blend(frame, feather_sprite(size, angle % 360), x, y, opacity)


class Embers:
    def __init__(self, origins, times, scale, rng):
        self.origins = origins
        self.birth = times
        self.scale = scale
        self.life = rng.uniform(0.28, 0.93, len(times))
        self.velocity = rng.uniform([-440, -550], [440, 60], origins.shape) * scale
        self.phase = rng.uniform(0, 6.28, len(times))

    def draw(self, frame, t, opacity=1.0):
        age = t - self.birth
        active = (age > 0) & (age < self.life)
        if not active.any():
            return
        age = age[active]
        speed = np.exp(-1.95 * age)
        velocity = self.velocity[active]
        points = self.origins[active] + velocity * ((1 - speed) / 1.95)[:, None]
        points[:, 0] += 22 * self.scale * age * np.cos(12 * age + self.phase[active])
        points[:, 1] -= self.scale * 86 * age**2
        tails = points - velocity * (speed * 0.022)[:, None]
        power = (
            opacity
            * (1 - age / self.life[active])
            * (0.78 + 0.22 * np.cos(22 * age + self.phase[active]))
        )
        h, w = frame.shape[:2]
        light = np.zeros((max(1, h // 3), max(1, w // 3)), np.uint8)
        for (x, y), (u, v), k in zip(
            points.astype(int).tolist(), tails.astype(int).tolist(), power.tolist()
        ):
            if 0 <= x < w and 0 <= y < h:
                cv2.line(light, (x // 3, y // 3), (u // 3, v // 3), int(242 * k), 2, cv2.LINE_AA)
                if k > 0.18:
                    cv2.line(frame, (x, y), (u, v), (30, 42 + 155 * k, 255), 1, cv2.LINE_AA)
        glow = cv2.GaussianBlur(light, (9, 9), 1.6)
        glow = cv2.merge([glow // 12, glow // 4, glow])
        cv2.add(frame, cv2.resize(glow, (w, h)), dst=frame)
