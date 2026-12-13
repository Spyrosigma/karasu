from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Pixels = NDArray[np.uint8]
Mask = NDArray[np.float32]


@dataclass(frozen=True)
class Frame:
    id: int
    time: float
    bgr: Pixels
    source_size: tuple[int, int]

    @property
    def width(self) -> int:
        return self.bgr.shape[1]

    @property
    def height(self) -> int:
        return self.bgr.shape[0]


@dataclass(frozen=True)
class Segmentation:
    frame: Frame
    mask: Mask


@dataclass(frozen=True)
class Hands:
    frame: Frame
    landmarks: tuple[NDArray[np.float32], ...]


class FrameSource(Protocol):
    def read(self) -> tuple[bool, Pixels | None]: ...
    def close(self) -> None: ...


class VisionProcessor(Protocol):
    def hands(self, frame: Frame) -> Hands: ...
    def segment(self, frame: Frame) -> Segmentation: ...
    def close(self) -> None: ...


class EffectRenderer(Protocol):
    def render(self, elapsed: float) -> Pixels: ...


class FrameSink(Protocol):
    name: str

    def send(self, frame: Pixels) -> None: ...
    def close(self) -> None: ...
