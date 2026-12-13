from enum import StrEnum

import numpy as np

from karasu.config import Effect
from karasu.effects.compositor import Compositor, ReturnSweep
from karasu.effects.third_eye import ThirdEye
from karasu.types import Frame, Mask, Pixels, Segmentation
from karasu.vision.face import Forehead


class State(StrEnum):
    LIVE = "LIVE"
    ARMING = "ARMING"
    DISSOLVING = "DISSOLVING"
    HIDDEN = "HIDDEN"
    RETURNING = "RETURNING"
    LASER = "THIRD EYE"


class EffectState:
    def __init__(self, config: Effect, seed: int | None = None):
        self.config = config
        self.seeds = np.random.default_rng(seed)
        self.state = State.LIVE
        self.effect = None
        self.plate = None
        self.sweep = None
        self.started = 0.0

    def arm(self, active: bool) -> None:
        if self.state in (State.LIVE, State.ARMING):
            self.state = State.ARMING if active else State.LIVE

    @property
    def needs_face(self) -> bool:
        # After impact every shard carries its own piece of the frozen frame.
        return self.state is State.LASER and self.effect.shatter is None

    def trigger(
        self,
        now: float,
        frame: Frame | None,
        sample: Segmentation | None,
        plate: Pixels | None,
        max_age: float,
        origin: tuple[float, float] | None = None,
    ) -> str:
        if self.state not in (State.LIVE, State.ARMING):
            return "Press R or Esc to return to live video"
        if plate is None:
            return "Capture the empty room with B first"
        if (
            frame is None
            or sample is None
            or now - sample.frame.time > max_age
            or frame.source_size != sample.frame.source_size
            or frame.bgr.shape != sample.frame.bgr.shape
            or sample.mask.shape != plate.shape[:2]
            or frame.bgr.shape != plate.shape
        ):
            return "Waiting for a fresh person mask"
        fraction = np.count_nonzero(sample.mask > 0.5) / sample.mask.size
        if not 0.012 <= fraction <= 0.86:
            return "Person mask is too small or fills the frame"
        self.effect = Compositor(
            self.config, plate, sample, int(self.seeds.integers(2**32)), origin
        )
        self.plate = plate
        self.started = now
        self.state = State.DISSOLVING
        return ""

    def start_laser(self, now: float, face: Forehead, width: int) -> bool:
        # Never draw a live face over the empty room or interrupt a crow transition.
        if self.state not in (State.LIVE, State.ARMING):
            return False
        self.effect = ThirdEye(int(self.seeds.integers(2**32)), face, width)
        self.started = now
        self.state = State.LASER
        return True

    def bypass(self) -> None:
        self.state = State.LIVE
        self.effect = self.plate = self.sweep = None

    def restore(self, now: float) -> None:
        if self.state is State.LASER:
            self.bypass()
            return
        if self.state is State.DISSOLVING:
            start = self.effect.render(now - self.started)
        elif self.state is State.HIDDEN:
            start = self.plate
        else:
            self.arm(False)
            return
        self.sweep = ReturnSweep(self.config, start, int(self.seeds.integers(2**32)))
        self.effect = self.plate = None
        self.started = now
        self.state = State.RETURNING

    def progress(self, now: float) -> float:
        if self.state is State.DISSOLVING:
            duration = self.config.duration_seconds
        elif self.state is State.LASER:
            duration = self.config.laser_seconds
        elif self.state is State.RETURNING:
            duration = self.sweep.duration
        else:
            return 0.0
        return min(1.0, max(0.0, (now - self.started) / duration))

    def render(
        self,
        now: float,
        live: Pixels,
        face: Forehead | None = None,
        mask: Mask | None = None,
    ) -> Pixels:
        if self.state is State.LASER:
            progress = self.progress(now)
            if progress < 1 and (face is not None or not self.needs_face):
                return self.effect.render(live, face, progress, mask)
            self.bypass()
            return live
        if self.state is State.DISSOLVING:
            elapsed = now - self.started
            if elapsed < self.config.duration_seconds:
                return self.effect.render(elapsed)
            self.state = State.HIDDEN
            self.effect = None
        if self.state is State.HIDDEN:
            return self.plate
        if self.state is State.RETURNING:
            elapsed = now - self.started
            if elapsed < self.sweep.duration:
                return self.sweep.render(elapsed, live)
            self.bypass()
        return live
