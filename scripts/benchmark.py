"""Measure 720p renderer and MediaPipe timings without a physical camera."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from karasu.config import Effect
from karasu.effects.compositor import Compositor, ReturnSweep
from karasu.types import Frame, Segmentation
from karasu.vision.segmentation import MediaPipeVision
from scripts.demo import FPS, HEIGHT, WIDTH, loft, presenter


def report(label, times):
    p50, p95, p99 = np.percentile(times, [50, 95, 99]) * 1000
    print(f"{label}: p50 {p50:.2f} ms   p95 {p95:.2f} ms   p99 {p99:.2f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=30)
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    plate = loft()
    live, mask = presenter(plate)
    config = Effect()
    sample = Segmentation(Frame(1, 1, live, (WIDTH, HEIGHT)), mask)
    render, setup, returning = [], [], []
    for i in range(args.cycles):
        start = perf_counter()
        effect = Compositor(config, plate, sample, i)
        setup.append(perf_counter() - start)
        for n in range(round(FPS * config.duration_seconds)):
            start = perf_counter()
            effect.render(n / FPS)
            render.append(perf_counter() - start)
        if not np.array_equal(effect.render(config.duration_seconds), plate):
            raise RuntimeError("Final frame differs from the clean plate")
        sweep = ReturnSweep(config, plate, i)
        for n in range(round(FPS * config.return_seconds)):
            start = perf_counter()
            sweep.render(n / FPS, live)
            returning.append(perf_counter() - start)
        if sweep.render(config.return_seconds, live) is not live:
            raise RuntimeError("Return did not reach live video")
    print(
        f"{WIDTH}x{HEIGHT}, {args.cycles} effects, {len(render) + len(returning)} rendered frames"
    )
    report("Effect initialization", setup)
    report("Disappear render", render)
    report("Return render", returning)
    if args.vision:
        vision = MediaPipeVision(args.models)
        hands, segmentation = [], []
        try:
            for i in range(120):
                frame = Frame(i, i / FPS, live if i % 2 else plate, (WIDTH, HEIGHT))
                start = perf_counter()
                vision.hands(frame)
                hands.append(perf_counter() - start)
                start = perf_counter()
                vision.segment(frame)
                segmentation.append(perf_counter() - start)
        finally:
            vision.close()
        report("Hand detection", hands)
        report("Person segmentation", segmentation)


if __name__ == "__main__":
    main()
