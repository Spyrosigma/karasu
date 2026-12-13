from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from karasu.effects.state_machine import State
from karasu.types import Hands, Pixels, Segmentation
from karasu.ui.controls import keyboard
from karasu.vision.gesture import CONNECTIONS, Pose

# The canvas goes straight to OpenCV. All colour tuples here are BGR.
INK = (250, 246, 245)
MUTED = (181, 169, 163)
ACCENT = (91, 102, 255)
MINT = (167, 223, 119)
DARK = (21, 17, 16)
PANEL = (43, 36, 35)
LINE = (55, 48, 47)
HOVER = (63, 53, 51)


@lru_cache(maxsize=16)
def font(size, bold=False):
    try:
        return ImageFont.truetype(
            "/System/Library/Fonts/HelveticaNeue.ttc", size, index=1 if bold else 10
        )
    except OSError:
        return ImageFont.load_default(size=size)


def label(draw, xy, value, size=15, color=INK, bold=False, align="lm", width=None):
    face = font(size, bold)
    if width and face.getlength(value) > width:
        value = value[:width]
        while value and face.getlength(value + "...") > width:
            value = value[:-1]
        value += "..."
    draw.text(xy, value, font=face, fill=color, anchor=align)


def slate(width: int, height: int, initializing: bool = False) -> Pixels:
    canvas = Image.new("RGB", (width, height), DARK)
    title = "Opening camera" if initializing else "Camera unavailable"
    label(
        ImageDraw.Draw(canvas),
        (width // 2, height // 2),
        title,
        max(9, min(32, width // 34)),
        align="mm",
    )
    return np.array(canvas)


def masthead(draw, state):
    # Angular crow mark.
    draw.polygon(
        [(23, 51), (32, 29), (45, 20), (55, 21), (66, 30), (53, 29), (40, 38), (45, 32)],
        fill=ACCENT,
    )
    draw.polygon([(24, 37), (31, 23), (43, 19), (31, 29)], fill=ACCENT)
    draw.polygon([(46, 24), (53, 25), (47, 27)], fill=DARK)
    label(draw, (76, 35), "KARASU", 25, INK, True)
    draw.line((206, 24, 206, 45), LINE)
    label(draw, (224, 35), "Virtual camera", 15, MUTED)
    color = MINT if state is State.LIVE else ACCENT
    draw.ellipse((844, 30, 852, 38), fill=color)
    label(draw, (861, 35), state.title(), 15, color, True)
    draw.line((961, 24, 961, 45), LINE)
    draw.line((24, 68, 1096, 68), LINE)


class Preview:
    title = "KARASU"
    output_title = "KARASU Clean Output"
    width = 1120
    margin = 24
    top = 90
    video_width = 792

    def __init__(self, width, height, clean_window):
        self.clean = clean_window
        self.resolution = f"{height}p"
        self.video_height = round(self.video_width * height / width)
        self.height = max(self.video_height + 182, 636)
        self.panel_key = None
        self.buttons = []
        self.click = self.hover = None
        self.reported_visible = False
        cv2.namedWindow(self.title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.title, self.mouse)
        if self.clean:
            cv2.namedWindow(self.output_title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.output_title, width, height)

    def mouse(self, event, x, y, flags, data):
        self.hover = None
        for left, top, right, bottom, action in self.buttons:
            if left <= x <= right and top <= y <= bottom:
                self.hover = action
                if event == cv2.EVENT_LBUTTONUP:
                    self.click = action
                break

    def controls(self, draw, state, plate, source, output, gesture, debug):
        left, right = 840, 1096
        for i, (title, value) in enumerate(
            [
                ("Input", source),
                ("Output", output),
                ("Empty room", "Ready" if plate else "Needed for crows"),
            ]
        ):
            y = 101 + 32 * i
            label(draw, (left, y), title, 14, MUTED)
            label(
                draw,
                (right, y),
                value,
                14,
                MINT if i == 2 and plate else INK,
                align="rm",
                width=165,
            )
        draw.line((left, 191, right, 191), LINE)
        if state in (State.DISSOLVING, State.HIDDEN):
            primary = "restore"
        elif state in (State.RETURNING, State.LASER):
            primary = "bypass"
        else:
            primary = "trigger" if plate else "calibrate"

        self.buttons = []
        for i, (title, key, action) in enumerate(
            [
                ("Capture empty room", "B", "calibrate"),
                ("Disappear", "Space", "trigger"),
                ("Third Eye laser", "L", "laser"),
                ("Return to live", "R", "restore"),
                ("Emergency bypass", "Esc", "bypass"),
                ("Hand gestures", "G", "gesture"),
                ("Debug overlay", "D", "debug"),
                ("Reconnect devices", "C", "reopen"),
                ("Quit", "Q", "quit"),
            ]
        ):
            top = 204 + i * 43 + (18 if i >= 5 else 0)
            rect = (left, top, right, top + 36)
            active = action == primary
            color = DARK if active else INK
            fill = ACCENT if active else PANEL
            if action == self.hover:
                fill = (123, 135, 255) if active else HOVER
            draw.rounded_rectangle(rect, 8, fill)
            label(draw, (left + 14, top + 19), title, 15, color, active)
            key_width = max(22, round(font(12, True).getlength(key)) + 14)
            key_x = right - 11 - key_width
            draw.rounded_rectangle(
                (key_x, top + 7, right - 11, top + 29), 5, (127, 141, 255) if active else LINE
            )
            label(
                draw,
                (key_x + key_width // 2, top + 18),
                key,
                12,
                DARK if active else INK,
                True,
                "mm",
            )
            if action in ("gesture", "debug"):
                enabled = gesture if action == "gesture" else debug
                draw.rounded_rectangle(
                    (left + 165, top + 10, left + 194, top + 26), 8, MINT if enabled else MUTED
                )
                x = left + (186 if enabled else 173)
                draw.ellipse((x - 5, top + 13, x + 5, top + 23), DARK)
            self.buttons.append((*rect, action))
        draw.line((left, 424, right, 424), LINE)

    def show(
        self,
        image,
        state,
        status,
        source,
        output,
        fps,
        plate,
        gesture,
        hold,
        debug,
        mirror,
        hands: Hands | None,
        sample: Segmentation | None,
        pose: Pose,
        progress=0.0,
    ):
        if self.clean:
            cv2.imshow(self.output_title, image)
        # Only redraw the controls on state changes or pointer movement.
        key = (state, plate, source, output, gesture, debug, self.hover)
        if key != self.panel_key:
            self.panel = Image.new("RGB", (self.width, self.height), DARK)
            draw = ImageDraw.Draw(self.panel)
            masthead(draw, state)
            self.controls(draw, state, plate, source, output, gesture, debug)
            self.panel_key = key
        canvas = self.panel.copy()
        draw = ImageDraw.Draw(canvas)
        label(draw, (1096, 35), f"{self.resolution}   /   {fps:.1f} fps", 14, MUTED, align="rm")
        x, y = self.margin, self.top
        w, h = self.video_width, self.video_height
        bottom = y + h
        amount = hold if state in (State.ARMING, State.HIDDEN) else progress
        draw.rectangle((x, bottom + 8, x + w - 1, bottom + 11), PANEL)
        if amount:
            draw.rectangle((x, bottom + 8, x + round((w - 1) * amount), bottom + 11), ACCENT)
            label(draw, (x + w, bottom + 36), f"{amount:.0%}", 15, ACCENT, True, "rm")
        label(draw, (x, bottom + 36), status, 16, width=w - 65)
        if debug and state in (State.LIVE, State.ARMING):
            scores = (
                f"V sign  {'yes' if pose.victory else 'no'}       Tips  {pose.tips:.2f}       Palms  {pose.palms:.2f}       "
                f"Index  {pose.index[0]:.0f}/{pose.index[1]:.0f}       "
                f"Curled  {pose.curled[0]}/{pose.curled[1]}       Hold  {hold:.0%}"
            )
            label(draw, (x, bottom + 65), scores, 14, MUTED)
        else:
            label(
                draw,
                (x, bottom + 65),
                "V sign for Third Eye. Two-hand sign for crows. Your microphone stays active."
                if gesture
                else "Video only. Your microphone and call stay active.",
                14,
                MUTED,
            )
        view = np.array(canvas)
        video = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        if debug and state in (State.LIVE, State.ARMING):
            self.debug(video, hands, sample)
        if mirror:
            video = cv2.flip(video, 1)
        view[y : y + h, x : x + w] = video
        cv2.imshow(self.title, view)

    @staticmethod
    def debug(video, hands, sample):
        h, w = video.shape[:2]
        if sample is not None:
            mask = cv2.resize(sample.mask, (w, h))
            contours, _ = cv2.findContours(
                (mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(video, contours, -1, ACCENT, 1, cv2.LINE_AA)
        if hands is not None:
            for hand in hands.landmarks:
                points = (hand[:, :2] * (w, h)).astype(int)
                for a, b in CONNECTIONS:
                    cv2.line(video, tuple(points[a]), tuple(points[b]), MINT, 1, cv2.LINE_AA)
                for point in points:
                    cv2.circle(video, tuple(point), 2, ACCENT, -1, cv2.LINE_AA)

    def action(self):
        key = keyboard(cv2.waitKey(1))
        try:
            visible = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE)
            if visible >= 1:
                self.reported_visible = True
            elif self.reported_visible:
                return "quit"
            if self.clean and cv2.getWindowProperty(self.output_title, cv2.WND_PROP_VISIBLE) == 0:
                self.clean = False
        except cv2.error:
            if self.reported_visible:
                return "quit"
        clicked, self.click = self.click, None
        return key or clicked

    def close(self):
        cv2.destroyAllWindows()
