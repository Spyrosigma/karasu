"""Verify OBS output before enabling vision, using a pattern or the physical camera."""

import argparse
from time import monotonic, sleep

import cv2
import numpy as np

from karasu.capture.webcam import OpenCVSource, fit
from karasu.config import Camera
from karasu.output.virtual_camera import NullSink, VirtualCamera


def pattern(config, time):
    canvas = np.empty((config.height, config.width, 3), np.uint8)
    for i, color in enumerate(
        [
            (215, 187, 132),
            (95, 198, 222),
            (172, 87, 196),
            (81, 175, 111),
            (57, 67, 202),
            (184, 104, 72),
        ]
    ):
        left, right = i * config.width // 6, (i + 1) * config.width // 6
        canvas[:, left:right] = color
    cv2.rectangle(canvas, (0, 0), (config.width, 111), (23, 21, 23), -1)
    cv2.putText(
        canvas,
        f"KARASU   LEFT       {time:06.2f}s       RIGHT",
        (28, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (244, 245, 244),
        2,
        cv2.LINE_AA,
    )
    x = round(28 + (config.width - 56) * ((time / 3) % 1))
    cv2.circle(canvas, (x, config.height * 3 // 4), 21, (235, 239, 235), -1)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, help="Use the given webcam instead of the pattern")
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float, default=30)
    args = parser.parse_args()
    config = Camera(index=args.camera or 0)
    source = None
    sink = NullSink() if args.preview_only else VirtualCamera(config, "obs")
    try:
        if args.camera is not None:
            source = OpenCVSource(config, None)
        print(f"{config.width}x{config.height} BGR at {config.fps} FPS -> {sink.name}")
        start = deadline = monotonic()
        sent = 0
        while monotonic() - start < args.seconds:
            if source:
                ok, raw = source.read()
                if not ok:
                    raise RuntimeError("Physical camera did not deliver a frame")
                frame = fit(raw, config.width, config.height)
            else:
                frame = pattern(config, monotonic() - start)
            sink.send(frame)
            sent += 1
            if not args.headless:
                cv2.imshow("KARASU Camera Smoke Test", frame)
                if cv2.waitKey(1) & 255 in (27, ord("q")):
                    break
            deadline = max(deadline + 1 / config.fps, monotonic())
            sleep(max(0, deadline - monotonic()))
        print(f"Delivered {sent} frames at {sent / max(0.001, monotonic() - start):.1f} FPS")
    finally:
        if source:
            source.close()
        sink.close()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, cv2.error) as exc:
        raise SystemExit(str(exc)) from None
