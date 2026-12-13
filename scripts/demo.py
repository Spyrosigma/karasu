"""Render a deterministic synthetic demo with the real KARASU compositor."""

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from karasu.config import Effect
from karasu.effects.state_machine import EffectState
from karasu.effects.swarm import polygon
from karasu.types import Frame, Segmentation
from karasu.vision.face import Forehead

WIDTH, HEIGHT, FPS = 1280, 720, 30
PRESENTER_FACE = Forehead(642, 283, 92, 0.0)


def loft():
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    glow = np.exp(-(((xx - 400) / 540) ** 2) - ((yy - 245) / 510) ** 2)
    grain = np.random.default_rng(14).normal(0, 1.5, (HEIGHT, WIDTH))
    room = np.stack(
        [49 + 30 * glow + grain, 54 + 42 * glow + grain, 61 + 49 * glow + grain], axis=-1
    ).astype(np.uint8)
    polygon(room, [(0, 0), (240, 0), (240, 598), (0, 654)], (61, 67, 78))
    polygon(room, [(1041, 0), (1279, 0), (1279, 720), (1041, 592)], (50, 53, 61))
    polygon(
        room, [(0, 654), (240, 588), (1040, 588), (1280, 673), (1280, 720), (0, 720)], (48, 54, 69)
    )
    cv2.line(room, (240, 588), (1041, 588), (39, 45, 55), 7)
    for x in range(-330, 1770, 125):
        cv2.line(room, (640 + (x - 640) // 2, 594), (x, 720), (43, 47, 59), 2)
    # Window, rain-lit evening skyline and reflections.
    cv2.rectangle(room, (275, 95), (537, 469), (29, 35, 40), -1)
    for y in range(108, 454):
        ratio = (y - 108) / 346
        color = tuple(round(c + (d - c) * ratio) for c, d in zip((150, 130, 108), (195, 179, 152)))
        cv2.line(room, (290, y), (522, y), color)
    rng = np.random.default_rng(24)
    for x, width in zip(range(290, 518, 20), rng.integers(11, 26, 12)):
        y = int(rng.integers(322, 440))
        cv2.rectangle(room, (x, y), (min(523, x + int(width)), 450), (112, 109, 109), -1)
        for _ in range(4):
            dx, dy = int(rng.integers(2, 10)), int(rng.integers(y, 451))
            cv2.circle(room, (x + dx, dy), 1, (181, 171, 152), -1)
    for _ in range(45):
        x, y = int(rng.integers(295, 520)), int(rng.integers(110, 440))
        cv2.line(room, (x, y), (x - 1, y + 8), (166, 153, 136), 1, cv2.LINE_AA)
    for a, b in [((404, 99), (404, 460)), ((281, 265), (531, 265))]:
        cv2.line(room, a, b, (32, 38, 45), 8, cv2.LINE_AA)
    cv2.rectangle(room, (264, 460), (552, 477), (40, 47, 55), -1)
    # Small framed print, reading lamp, book console and plants.
    cv2.rectangle(room, (822, 142), (946, 314), (30, 35, 39), -1)
    cv2.rectangle(room, (829, 149), (939, 307), (100, 124, 151), -1)
    cv2.circle(room, (884, 209), 25, (138, 174, 206), -1, cv2.LINE_AA)
    polygon(
        room,
        [(830, 281), (865, 236), (895, 274), (920, 242), (939, 272), (939, 307), (829, 307)],
        (65, 76, 92),
    )
    cv2.line(room, (991, 354), (991, 592), (39, 44, 49), 8, cv2.LINE_AA)
    cv2.ellipse(room, (990, 595), (31, 8), 0, 0, 360, (34, 38, 44), -1, cv2.LINE_AA)
    polygon(room, [(961, 324), (1023, 324), (1037, 368), (947, 368)], (100, 152, 192))
    cv2.ellipse(room, (992, 369), (45, 6), 0, 0, 360, (133, 184, 223), -1, cv2.LINE_AA)
    cv2.rectangle(room, (307, 526), (505, 593), (53, 67, 98), -1)
    cv2.rectangle(room, (301, 519), (513, 528), (72, 89, 122), -1)
    for x in (316, 493):
        cv2.line(room, (x, 592), (x - 6, 625), (39, 46, 57), 6, cv2.LINE_AA)
    for i, tint in enumerate([(88, 109, 137), (103, 93, 115), (68, 78, 97)]):
        cv2.rectangle(room, (443 - i * 6, 510 - i * 8), (499 - i * 8, 516 - i * 8), tint, -1)
    for x, y, pot in [(350, 518, 25), (1083, 625, 38)]:
        for _ in range(12):
            dx, dy = int(rng.integers(-pot, pot)), int(rng.integers(-pot * 3, -pot))
            cv2.line(room, (x, y - 14), (x + dx, y + dy), (53, 84, 72), 2, cv2.LINE_AA)
            cv2.ellipse(
                room,
                (x + dx, y + dy),
                (pot // 3, pot // 7),
                dx * 2,
                0,
                360,
                (55, int(rng.integers(86, 117)), 79),
                -1,
                cv2.LINE_AA,
            )
        polygon(
            room,
            [
                (x - pot // 2, y - pot),
                (x + pot // 2, y - pot),
                (x + pot // 3, y),
                (x - pot // 3, y),
            ],
            (83, 101, 136),
        )
    return room


def presenter(plate, *, sign=True):
    layer = np.zeros((*plate.shape[:2], 4), np.uint8)
    polygon(
        layer,
        [
            (407, 720),
            (430, 566),
            (469, 481),
            (557, 431),
            (716, 430),
            (798, 469),
            (857, 549),
            (882, 720),
        ],
        (46, 43, 61, 255),
    )
    polygon(layer, [(407, 720), (430, 566), (480, 492), (523, 535), (513, 720)], (52, 51, 74, 255))
    polygon(
        layer,
        [(753, 476), (799, 480), (855, 550), (880, 720), (802, 720), (787, 585)],
        (38, 37, 54, 255),
    )
    cv2.ellipse(layer, (638, 449), (104, 43), 0, 0, 360, (33, 30, 44, 255), -1, cv2.LINE_AA)
    polygon(
        layer,
        [(591, 384), (681, 384), (686, 436), (663, 479), (623, 477), (588, 436)],
        (106, 125, 180, 255),
    )
    cv2.ellipse(layer, (642, 315), (89, 111), 5, 0, 360, (139, 157, 207, 255), -1, cv2.LINE_AA)
    cv2.ellipse(layer, (569, 330), (17, 26), -10, 0, 360, (131, 148, 200, 255), -1, cv2.LINE_AA)
    polygon(
        layer,
        [
            (563, 323),
            (548, 293),
            (549, 245),
            (568, 216),
            (598, 191),
            (656, 186),
            (701, 210),
            (726, 240),
            (732, 274),
            (715, 311),
            (699, 270),
            (677, 250),
            (638, 264),
            (596, 249),
            (576, 279),
        ],
        (35, 32, 37, 255),
    )
    cv2.ellipse(layer, (616, 235), (66, 24), -20, 192, 330, (67, 61, 62, 255), 3, cv2.LINE_AA)
    for x in (610, 673):
        cv2.ellipse(layer, (x, 318), (12, 4), 0, 0, 360, (233, 229, 222, 255), -1, cv2.LINE_AA)
        cv2.circle(layer, (x + 2, 318), 5, (45, 46, 62, 255), -1, cv2.LINE_AA)
        cv2.line(layer, (x - 12, 306), (x + 11, 303), (57, 48, 54, 255), 3, cv2.LINE_AA)
    cv2.line(layer, (643, 330), (637, 351), (108, 122, 176, 255), 3, cv2.LINE_AA)
    cv2.ellipse(layer, (643, 375), (17, 7), 0, 12, 165, (85, 94, 149, 255), 2, cv2.LINE_AA)
    if sign:
        draw_sign(layer)
    mask = cv2.GaussianBlur(layer[..., 3].astype(np.float32) / 255, (5, 5), 0.8)
    live = cv2.blendLinear(layer[..., :3], plate, mask, 1 - mask)
    return live, mask


def draw_sign(layer):
    for points in [
        [(501, 643), (531, 640), (606, 534), (584, 504), (563, 512), (505, 572)],
        [(789, 643), (752, 641), (682, 535), (701, 507), (730, 512), (783, 572)],
    ]:
        polygon(layer, points, (64, 60, 84, 255))
    for offset, direction in [(621, -1), (651, 1)]:
        points = [
            (offset + direction * x, y)
            for x, y in [
                (35, 519),
                (12, 546),
                (-2, 521),
                (3, 476),
                (-3, 430),
                (7, 419),
                (17, 428),
                (24, 480),
                (36, 460),
                (49, 470),
                (47, 496),
            ]
        ]
        polygon(layer, points, (125, 147, 196, 255))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--laser", action="store_true", help="Render the Third Eye animation")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("demo/third-eye.mp4" if args.laser else "demo/karasu.mp4")
    plate = loft()
    live, mask = presenter(plate, sign=not args.laser)
    sample = Segmentation(Frame(1, 1.7, live, (WIDTH, HEIGHT)), mask)
    graph = EffectState(Effect(), seed=24)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        for index in range((5 if args.laser else 8) * FPS):
            t = index / FPS
            if args.laser:
                if index == 18:
                    graph.start_laser(t, PRESENTER_FACE, WIDTH)
            elif index == 51:
                error = graph.trigger(t, sample.frame, sample, plate, 0.2)
                if error:
                    raise RuntimeError(error)
            elif index == 188:
                graph.restore(t)
            result = graph.render(t, live, PRESENTER_FACE, mask)
            writer.stdin.write(result.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Unable to encode the demo")
    print(args.output)


if __name__ == "__main__":
    main()
