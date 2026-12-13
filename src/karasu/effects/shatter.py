"""Break the picture at the instant of impact and throw the pieces past the lens."""

from itertools import pairwise
from math import atan2, ceil, hypot, pi

import cv2
import numpy as np

from karasu.effects.dissolve import smooth
from karasu.types import Pixels

AA = cv2.LINE_AA
BREAK = 0.16


def _fracture(w, h, hit, rng):
    """Split a pane into uneven radial slivers. Adjacent pieces share every cut."""
    corners = [(0, 0), (w, 0), (w, h), (0, h)]
    x, y = hit
    angles = [atan2(j - y, i - x) for i, j in corners]
    angles.append(angles[0] + 2 * pi)
    rays = []
    for a, b in pairwise(angles):
        # Include the corner itself, so the fan spans every pixel of the rectangle.
        n = ceil((b - a) * 3.6)
        steps = np.arange(n, dtype=float)
        steps[1:] += rng.uniform(-0.34, 0.34, n - 1)
        theta = a + steps * (b - a) / n
        rays.extend(theta)
    angles = np.array(rays)
    dx, dy = np.cos(angles), np.sin(angles)
    length = np.minimum(
        np.where(dx < 0, x, w - x) / np.maximum(abs(dx), 1e-8),
        np.where(dy < 0, y, h - y) / np.maximum(abs(dy), 1e-8),
    )
    # Small chips near the strike give way to long shards at the outside.
    rings = rng.uniform([0.04, 0.14, 0.34, 0.63], [0.10, 0.31, 0.59, 0.92], (len(rays), 4))
    rings **= np.clip(0.64 + 0.7 * length[:, None] / h, 0.8, 1.55)
    distance = np.column_stack((rings, np.ones(len(rays)))) * length[:, None]
    gap = np.diff(np.r_[angles, angles[0] + 2 * pi])
    bend = rng.uniform(-0.27, 0.27, distance.shape) * np.minimum(gap, np.roll(gap, 1))[:, None]
    bend[:, -1] = 0
    direction = angles[:, None] + bend
    mesh = hit + distance[:, :, None] * np.stack([np.cos(direction), np.sin(direction)], axis=2)
    mesh = np.clip(mesh, (0, 0), (w, h))
    vertices = np.vstack((hit, mesh.reshape(-1, 2)))
    rays = np.arange(1, len(vertices)).reshape(distance.shape)
    pieces = []
    for i, a in enumerate(rays):
        b = rays[i - 1]
        pieces.append([0, b[0], a[0]])
        for j in range(len(a) - 1):
            p, q, r, s = a[j], b[j], b[j + 1], a[j + 1]
            if rng.random() < 0.32:
                pieces.extend(([p, q, r], [p, r, s]))
            else:
                pieces.append([p, q, r, s])
    # Cut both sides of an edge together. A small sideways offset creates a
    # jagged seam without leaving any holes in the original pane.
    cuts = {}
    for piece in pieces:
        for i, j in zip(piece, piece[1:] + piece[:1]):
            cuts.setdefault((min(i, j), max(i, j)), len(cuts))
    start, end = vertices[list(cuts)].transpose(1, 0, 2)
    delta = end - start
    length = np.linalg.norm(delta, axis=1)
    normal = delta[:, ::-1] * (-1, 1) / np.maximum(1, length[:, None])
    border = ((np.isclose(start, end)) & (np.isclose(start, 0) | np.isclose(start, (w, h)))).any(
        axis=1
    )
    roughness = np.minimum(length * 0.018, h * 0.006)
    roughness[border] = 0
    scale = rng.uniform(-1, 1, (len(cuts), 7)) * roughness[:, None]
    scale[:, [0, -1]] = 0
    u = np.array([0, 0.21, 0.36, 0.41, 0.63, 0.83, 1])[:, None]
    edges = start[:, None] + u * delta[:, None] + scale[:, :, None] * normal[:, None]

    def path(i, j):
        return edges[cuts[i, j], :-1] if i < j else edges[cuts[j, i], :0:-1]

    shapes = [np.vstack([path(i, j) for i, j in zip(p, p[1:] + p[:1])]) for p in pieces]
    return shapes, edges[~border]


class Shatter:
    """A single snapshot, with trajectories evaluated from time since the hit."""

    def __init__(self, frame: Pixels, hit, seed: int):
        self.frame = frame
        self.h, self.w = frame.shape[:2]
        self.hit = np.array(hit)
        self.unit = self.h / 720
        rng = np.random.default_rng(seed)
        shapes, edges = _fracture(self.w, self.h, self.hit, rng)
        centers = np.array([p.mean(axis=0) for p in shapes])
        offset = centers - self.hit
        distance = np.linalg.norm(offset, axis=1)
        self.centers = centers
        self.local = [shape - center for shape, center in zip(shapes, centers)]
        count = len(centers)
        near = np.exp(-2.8 * distance / self.h)
        self.delay = 0.12 * distance / self.w + rng.uniform(0, 0.055, count)
        speed = rng.uniform(0.45, 1.35, count) * (1 + near)
        self.turn = rng.uniform(-1, 1, (count, 3)) * [8, 9, 5]
        self.turn *= 0.76 + near[:, None] * 0.93
        radial = offset / np.maximum(distance[:, None], 0.01)
        self.velocity = (radial + rng.uniform(-0.34, 0.34, offset.shape)) * speed[:, None]
        self.velocity[:, 1] -= rng.uniform(0.08, 0.66, count)
        self.depth = rng.uniform(0.25, 0.95, count) * (1 + near * 0.5)

        # Trace each crack with a dark groove and a fine silver lip.
        self.cracked = frame.copy()
        outlines = np.rint(edges).astype(np.int32)
        cv2.polylines(self.cracked, outlines, False, (22, 13, 9), max(2, round(3 * self.unit)), AA)
        cv2.polylines(self.cracked, outlines + np.int32([0, 1]), False, (247, 205, 146), 1, AA)
        cv2.polylines(self.cracked, outlines[::3, :4], False, (255, 254, 233), 1, AA)
        # Hairline cracks fork short of the next through-cut.
        branch = edges[:, 3:4] + (edges[:, 6:] - edges[:, 3:4]) * rng.uniform(
            0.14, 0.88, (len(edges), 1, 1)
        )
        skew = rng.uniform(-0.45, 0.45, (len(edges), 1, 1))
        branch += (branch - edges[:, 3:4])[:, :, ::-1] * (-1, 1) * skew
        forks = np.concatenate([edges[:, 3:4], 0.5 * (edges[:, 4:5] + branch), branch], axis=1)
        cv2.polylines(self.cracked, np.rint(forks).astype(np.int32), False, (189, 161, 129), 1, AA)
        yy, xx = np.ogrid[: self.h // 4, : self.w // 4]
        radius = np.hypot(xx * 4 - hit[0], yy * 4 - hit[1]) / self.h
        glow = np.exp(-radius * 5)
        self.afterglow = np.stack([glow * 122 + 22, glow * 58 + 9, glow * 14 + 6], axis=2).astype(
            np.uint8
        )
        self.flash = (
            np.stack([glow * 530, glow * 415, glow * 315], axis=2).clip(0, 255).astype(np.uint8)
        )
        self.chips = rng.random((145, 4))

    def _fly(self, output, elapsed):
        # Perspective magnification at each shard's depth. Rotate the pane about
        # all three axes before projecting its two local basis vectors.
        age = np.maximum(0, elapsed - self.delay)
        depth = self.depth * age
        scale = 1 / np.maximum(0.32, 1 - depth)
        travel = age * (0.32 + 0.76 * age)
        shift = self.velocity * travel[:, None] * self.h
        shift[:, 1] += 1.55 * self.h * age**2
        centers = self.hit + (self.centers - self.hit + shift) * scale[:, None]
        angles = self.turn * (age * (0.48 + age))[:, None]
        sx, sy, sz = np.sin(angles).T
        cx, cy, cz = np.cos(angles).T
        basis = np.empty((len(age), 2, 2))
        basis[:, 0, 0] = cz * cy
        basis[:, 0, 1] = cz * sy * sx - sz * cx
        basis[:, 1, 0] = sz * cy
        basis[:, 1, 1] = sz * sy * sx + cz * cx
        basis *= scale[:, None, None]

        # Painter's order, using only a clipped bounding box for each texture warp.
        for i in np.argsort(depth):
            if depth[i] > 0.91:
                continue
            points = np.rint(self.local[i] @ basis[i].T + centers[i]).astype(np.int32)
            x, y, w, h = cv2.boundingRect(points)
            right, bottom = min(self.w, x + w), min(self.h, y + h)
            x, y = max(x, 0), max(y, 0)
            w, h = right - x, bottom - y
            if w <= 0 or h <= 0:
                continue
            points -= (x, y)
            transform = np.empty((2, 3))
            transform[:, :2] = basis[i]
            transform[:, 2] = centers[i] - (x, y) - basis[i] @ self.centers[i]
            face = cx[i] * cy[i]
            glint = np.exp(-(((face - 0.54) * 6) ** 2))
            tile = cv2.warpAffine(self.frame, transform, (w, h), borderMode=cv2.BORDER_REPLICATE)
            if age[i] > 0:
                gain = 0.55 + 0.45 * abs(face)
                light = 96 * glint + 48 * (1 - face)
                cv2.convertScaleAbs(tile, dst=tile, alpha=gain, beta=light)
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [points], 255)
            roi = output[y:bottom, x:right]
            cv2.copyTo(tile, mask, roi)
            thickness = max(2, round(self.unit * (2 + 3 * abs(sx[i]))))
            cv2.polylines(roi, [points], True, (65, 35, 15), thickness, AA)
            shine = 0.78 + 0.22 * sy[i]
            cv2.polylines(roi, [points], True, (254 * shine, 215 * shine, 175 * shine), 1, AA)
            cv2.polylines(roi, [points[:7]], False, (255, 240, 211), 1, AA)

    def _sparks(self, output, elapsed):
        # The faster flecks follow the shock front out of the hole.
        a, v, size, phase = self.chips.T
        theta = a * 2 * pi
        rays = np.column_stack([np.cos(theta), np.sin(theta)])
        radius = (v + 0.12) * elapsed * 2.2 * self.h
        center = self.hit + rays * radius[:, None]
        center[:, 1] += self.h * elapsed**2 * 0.73
        length = (size**3 * 15 + 2) * self.unit * (1 + elapsed) * smooth(elapsed / 0.06)
        side = theta + 20 * elapsed * phase
        axis = np.column_stack([np.cos(side), np.sin(side)]) * length[:, None]
        perp = axis[:, ::-1] * [-0.30, 0.30]
        flecks = np.stack([center + axis, center - perp, center - axis * 0.72], axis=1)
        brightness = 0.5 + 0.5 * np.cos(side) ** 2
        for points, k in zip(np.rint(flecks).astype(np.int32), brightness):
            cv2.fillConvexPoly(output, points, (255 * k, 244 * k, 190 * k), AA)

    def render(self, live: Pixels, progress: float) -> Pixels:
        x, y = self.hit
        if progress < BREAK:
            # The fracture crosses the screen before the fragments separate.
            reach = round(hypot(self.w, self.h) * smooth(progress / 0.13))
            mask = np.zeros(self.frame.shape[:2], np.uint8)
            cv2.circle(mask, (x, y), reach, 255, -1)
            result = cv2.copyTo(self.cracked, mask, self.frame.copy())
        else:
            result = cv2.resize(self.afterglow, (self.w, self.h))
            self._fly(result, progress - BREAK)
        if progress > 0:
            self._sparks(result, progress)
        if progress < 0.38:
            flash = (1 - smooth(progress / 0.38)) * 0.85
            cv2.addWeighted(
                result, 1, cv2.resize(self.flash, (self.w, self.h)), flash, 0, dst=result
            )
        recovery = smooth((progress - 0.65) / 0.35)
        if recovery:
            cv2.addWeighted(result, 1 - recovery, live, recovery, 0, dst=result)
        return result
