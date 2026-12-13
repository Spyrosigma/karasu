import cv2
import numpy as np

from karasu.types import Pixels, Segmentation


def smooth(x: float) -> float:
    u = min(1.0, max(0.0, x))
    return u * u * (3 - 2 * u)


def turbulence(rng, w, h, scale):
    """Signed, multi-scale noise in image space. Keep the finest detail at webcam scale."""
    field = np.zeros((h, w), np.float32)
    for step, amplitude in ((92, 0.5), (39, 0.26), (16, 0.14), (6, 0.08), (2, 0.04)):
        stride = max(1, step * scale)
        grid = rng.random((round(h / stride) + 1, round(w / stride) + 1), dtype=np.float32)
        field += amplitude * cv2.resize(grid - 0.5, (w, h), interpolation=cv2.INTER_CUBIC)
    return field


def char_edge(image, field, t, mask=None, speed=1.0):
    """Blacken the material ahead of a narrow incandescent fracture.

    The field stores passage times in 1/255 s ticks. Lookup tables keep the
    per-pixel shading independent of the number of noise octaves.
    """
    dt = (np.arange(256, dtype=np.float32) / 255 - float(t)) * speed
    soot = np.clip(1.2 - np.abs(dt - 0.036) * 8, 0, 1)
    heat = np.exp(-np.abs(dt) * 72)
    alpha = cv2.LUT(field, soot)
    edge = cv2.LUT(field, heat)
    if mask is not None:
        alpha *= mask
        edge *= mask
    cv2.multiply(
        image,
        cv2.merge([1 - alpha * 0.86, 1 - alpha * 0.94, 1 - alpha * 0.94]),
        dst=image,
        dtype=cv2.CV_8U,
    )
    h, w = field.shape
    glow = cv2.resize(edge, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    glow = cv2.resize(cv2.GaussianBlur(glow, (13, 13), 3), field.shape[::-1])
    red = edge * 520 + glow * 295
    green = edge**2 * 184 + glow * 24
    cv2.add(image, cv2.merge([edge * 56, green, red]), dst=image, dtype=cv2.CV_8U)


class Dissolve:
    def __init__(self, plate: Pixels, sample: Segmentation, rng, origin=None):
        self.plate = plate
        self.source = sample.frame.bgr
        # Keep partially confident hair and headwear until the wave reaches them.
        mask = np.clip((sample.mask - 0.06) / 0.48, 0, 1)
        x, y, w, h = cv2.boundingRect((mask > 0).astype(np.uint8))
        subject = mask[y : y + h, x : x + w]
        # Fall back to chest height if there is no sign or it missed the matte.
        moments = cv2.moments(subject)
        cx = moments["m10"] / moments["m00"]
        cy = 0.56 * h
        if origin is not None:
            ox, oy = round(origin[0]) - x, round(origin[1]) - y
            if 0 <= ox < w and 0 <= oy < h and subject[oy, ox] > 0.35:
                cx, cy = ox, oy
        self.center = (x + cx, y + cy)
        dx = (np.arange(w, dtype=np.float32) - cx) / max(cx, w - cx, 0.58 * w)
        dy = (np.arange(h, dtype=np.float32)[:, None] - cy) / max(cy, h - cy, 0.57 * h)
        radius = np.sqrt(dx**2 + dy**2)
        noise = turbulence(rng, w, h, plate.shape[0] / 720)
        # Roll off the extremes instead of lighting the earliest and latest
        # regions all at once.
        seconds = 0.21 + 0.47 * radius + 0.63 * noise * np.minimum(1, radius * 4)
        seconds = np.where(seconds < 0.26, 0.26 + (seconds - 0.26) * 0.22, seconds)
        seconds = np.clip(np.minimum(seconds, 0.84 + (seconds - 0.84) * 0.60), 0.18, 0.96)
        # Leave room for the glow kernel beyond the silhouette. Otherwise a
        # straight edge appears where a hat or elbow touches the mask bounds.
        height, width = mask.shape
        top, left = max(0, y - 28), max(0, x - 28)
        bottom, right = min(height, y + h + 28), min(width, x + w + 28)
        self.roi = np.s_[top:bottom, left:right]
        self.mask = mask[self.roi]
        self.field = cv2.copyMakeBorder(
            np.rint(seconds * 255).astype(np.uint8),
            y - top,
            bottom - y - h,
            x - left,
            right - x - w,
            cv2.BORDER_REPLICATE,
        )

    def release(self, x, y):
        return self.field[y - self.roi[0].start, x - self.roi[1].start].astype(np.float32) / 255

    def render(self, t: float, *, defocus=False) -> Pixels:
        if t <= 0.15:
            return self.source.copy()
        if t >= 1.0:
            return self.plate.copy()
        # Change the background on the impact beat. A short defocus hides
        # exposure and framing changes without superimposing two rooms.
        blur = smooth(1 - abs(t - 0.21) / 0.06)
        background = self.source if t < 0.21 else self.plate
        if not defocus or not blur:
            out = background.copy()
        else:
            h, w = self.plate.shape[:2]
            small = cv2.resize(background, (max(1, w // 14), max(1, h // 14)))
            soft = cv2.resize(cv2.GaussianBlur(small, (5, 5), 1.1), (w, h))
            out = cv2.addWeighted(background, 1 - blur, soft, blur, 0)
        ticks = np.arange(256, dtype=np.float32) / 255
        alpha = cv2.LUT(self.field, np.clip((ticks - float(t)) * 22 + 0.5, 0, 1)) * self.mask
        target = out[self.roi]
        cv2.blendLinear(self.source[self.roi], target, alpha, 1 - alpha, dst=target)
        return out
