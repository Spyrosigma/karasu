import sys

from karasu.config import Camera
from karasu.types import Pixels


class NullSink:
    name = "Preview only"

    def send(self, frame: Pixels) -> None:
        pass

    def close(self) -> None:
        pass


class VirtualCamera:
    def __init__(self, config: Camera, backend: str):
        if sys.platform != "darwin":
            raise RuntimeError("OBS direct output requires macOS. Use the preview or clean window.")
        try:
            import pyvirtualcam

            self.device = pyvirtualcam.Camera(
                width=config.width,
                height=config.height,
                fps=config.fps,
                fmt=pyvirtualcam.PixelFormat.BGR,
                backend=backend,
            )
        except (RuntimeError, ImportError, ValueError) as exc:
            raise RuntimeError(
                f"OBS camera unavailable. Release it in OBS and check the camera extension. {exc}"
            ) from exc
        self.name = self.device.device

    def send(self, frame: Pixels) -> None:
        self.device.send(frame)

    def close(self) -> None:
        self.device.close()
