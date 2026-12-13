import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Camera:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30


@dataclass(frozen=True)
class Vision:
    hand_fps: int = 20
    segmentation_fps: int = 15
    max_result_age_ms: int = 200


@dataclass(frozen=True)
class Gesture:
    enabled: bool = True
    hold_ms: int = 400
    release_ms: int = 300
    tip_distance: float = 0.4
    palm_distance: float = 1.6
    index_angle: float = 155
    curl_angle: float = 145


@dataclass(frozen=True)
class Background:
    calibration_frames: int = 25
    countdown: float = 3
    max_person_fraction: float = 0.018
    motion_threshold: float = 13


@dataclass(frozen=True)
class Effect:
    duration_seconds: float = 2.4
    crow_count: int = 35
    feather_count: int = 120
    smoke_count: int = 15
    ember_count: int = 360
    return_seconds: float = 0.86
    laser_seconds: float = 3.6


@dataclass(frozen=True)
class Output:
    backend: str = "obs"
    mirror_preview: bool = True


@dataclass(frozen=True)
class Settings:
    camera: Camera = field(default_factory=Camera)
    vision: Vision = field(default_factory=Vision)
    gesture: Gesture = field(default_factory=Gesture)
    background: Background = field(default_factory=Background)
    effect: Effect = field(default_factory=Effect)
    output: Output = field(default_factory=Output)


def load(path: Path | None) -> Settings:
    default = ROOT / "config/default.toml"
    path = path if path is not None else (default if default.is_file() else None)
    data = tomllib.loads(path.read_text()) if path is not None else {}
    sections = {
        "camera": Camera,
        "vision": Vision,
        "gesture": Gesture,
        "background": Background,
        "effect": Effect,
        "output": Output,
    }
    settings = Settings(**{name: cls(**data.pop(name, {})) for name, cls in sections.items()})
    if data:
        raise ValueError(f"Unknown configuration sections: {', '.join(data)}")
    c, v, g, b, e = (
        settings.camera,
        settings.vision,
        settings.gesture,
        settings.background,
        settings.effect,
    )
    if (
        min(c.width, c.height) < 64
        or min(
            c.fps,
            v.hand_fps,
            v.segmentation_fps,
            g.hold_ms,
            g.release_ms,
            v.max_result_age_ms,
            b.calibration_frames,
            b.motion_threshold,
            e.duration_seconds,
            e.return_seconds,
            e.laser_seconds,
        )
        <= 0
        or b.countdown < 0
        or min(e.crow_count, e.feather_count, e.smoke_count, e.ember_count) < 0
        or not 0 < b.max_person_fraction < 1
    ):
        raise ValueError("Invalid camera, timing, calibration or effect configuration")
    return settings
