import argparse
import sys
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import cv2

from karasu.capture.latest_frame import Latest
from karasu.capture.webcam import capture
from karasu.config import ROOT, load
from karasu.effects.state_machine import EffectState, State
from karasu.metrics import Metrics
from karasu.output.preview import Preview, slate
from karasu.output.virtual_camera import NullSink, VirtualCamera
from karasu.vision.background import CleanPlate
from karasu.vision.face import FaceTracker
from karasu.vision.gesture import Debouncer, Pose, assess
from karasu.vision.segmentation import process


class Pipeline:
    def __init__(self, settings, source, models):
        self.frames, self.hands, self.segmentation = Latest(), Latest(), Latest()
        self.camera_fault, self.vision_fault = Latest(), Latest()
        self.stop = Event()
        self.workers = (
            Thread(
                target=capture,
                args=(self.stop, self.frames, self.camera_fault, settings.camera, source),
                name="camera",
                daemon=True,
            ),
            Thread(
                target=process,
                args=(
                    self.stop,
                    self.frames,
                    self.hands,
                    self.segmentation,
                    self.vision_fault,
                    settings.vision,
                    models,
                ),
                name="vision",
                daemon=True,
            ),
        )
        for worker in self.workers:
            worker.start()

    def close(self):
        self.stop.set()
        for worker in self.workers:
            worker.join(timeout=2)
        return not any(worker.is_alive() for worker in self.workers)


class Application:
    def __init__(self, args, settings):
        self.args = args
        self.settings = settings
        self.camera = settings.camera
        self.max_age = settings.vision.max_result_age_ms / 1000
        self.plate = CleanPlate(settings.background)
        self.effect = EffectState(settings.effect)
        self.gesture = Debouncer(settings.gesture, self.max_age)
        self.laser_gesture = Debouncer(settings.gesture, self.max_age)
        self.face_tracker = None
        self.face_error = ""
        self.gesture_on, self.debug = settings.gesture.enabled, False
        self.pose = Pose()
        self.sink, self.output_fault = NullSink(), ""
        self.notice = self.ready_message()
        self.last_hand = self.last_segment = -1
        self.unavailable = slate(self.camera.width, self.camera.height)
        self.opening = slate(self.camera.width, self.camera.height, initializing=True)
        self.source = args.input.name if args.input else f"Physical camera {self.camera.index}"
        self.pipeline = None

    def ready_message(self):
        trigger = "Hold a V sign or press L" if self.gesture_on else "Press L"
        return f"{trigger} for Third Eye. Press B to set up crows."

    def connect(self):
        if self.pipeline is not None and not self.pipeline.close():
            self.notice = "Camera or vision is busy. Quit and reopen KARASU."
            return
        self.effect.bypass()
        self.plate.invalidate()
        self.gesture = Debouncer(self.settings.gesture, self.max_age)
        self.laser_gesture = Debouncer(self.settings.gesture, self.max_age)
        if self.face_tracker is not None:
            self.face_tracker.close()
            self.face_tracker = None
        try:
            self.face_tracker = FaceTracker(self.args.models)
            self.face_error = ""
        except (OSError, RuntimeError, ImportError, ValueError, cv2.error) as exc:
            # An older two-model installation can still run the crow effect.
            self.face_error = f"Third Eye unavailable. {exc}"
            print(self.face_error, file=sys.stderr)
        self.pose = Pose()
        self.last_hand = self.last_segment = -1
        self.sink.close()
        self.sink, self.output_fault = NullSink(), ""
        if self.args.output == "obs":
            try:
                self.sink = VirtualCamera(self.camera, self.settings.output.backend)
            except RuntimeError as exc:
                self.output_fault = str(exc)
                print(self.output_fault, file=sys.stderr)
        if self.args.clean_window:
            self.sink.name = "OBS window fallback"
        self.pipeline = Pipeline(self.settings, self.args.input, self.args.models)
        self.notice = self.face_error or self.ready_message()

    def trigger(self, now, frame, sample):
        self.notice = self.effect.trigger(
            now, frame, sample, self.plate.image, self.max_age, self.pose.origin
        )
        if not self.notice:
            self.gesture.latch()

    def forehead(self, frame):
        if frame is None or self.face_tracker is None:
            return None
        try:
            return self.face_tracker.track(frame)
        except (RuntimeError, ValueError, cv2.error) as exc:
            self.face_error = "Face tracking stopped. Press C to reconnect."
            print(f"{self.face_error} {exc}", file=sys.stderr)
            self.face_tracker.close()
            self.face_tracker = None
            return None

    def laser(self, now, frame):
        if self.effect.state not in (State.LIVE, State.ARMING) or self.plate.active:
            return
        face = self.forehead(frame)
        self.laser_gesture.latch()
        if face is None:
            self.effect.arm(False)
            self.notice = self.face_error or "Face the camera and try Third Eye again."
            return
        self.effect.start_laser(now, face, frame.width)
        self.gesture.reset_hold()
        self.notice = "Live video"

    def handle(self, action, now, frame, sample):
        if action == "reopen":
            self.connect()
        elif action == "calibrate":
            if frame is None:
                self.notice = "Connect the camera before calibration"
            elif self.pipeline.vision_fault.get():
                self.notice = "Restore vision and press C before calibration"
            elif self.effect.state in (State.LIVE, State.ARMING):
                self.plate.begin(now)
                self.effect.arm(False)
                self.gesture.reset_hold()
                self.laser_gesture.reset_hold()
            else:
                self.notice = "Return to live video before recalibrating"
        elif action == "laser":
            self.laser(now, frame)
        elif action == "trigger":
            self.trigger(now, frame, sample)
        elif action in ("restore", "bypass"):
            if action == "restore":
                self.effect.restore(now)
            else:
                self.effect.bypass()
                self.plate.cancel()
            if self.pose.victory:
                self.laser_gesture.latch()
            else:
                self.laser_gesture.reset_hold()
            if self.pose.valid:
                self.gesture.latch()
            else:
                self.gesture.reset_hold()
            self.notice = "Live video restored" if frame is not None else "Camera unavailable"
        elif action == "gesture":
            self.gesture_on = not self.gesture_on
            self.gesture.latch()
            self.laser_gesture.latch()
            self.effect.arm(False)
            self.notice = "Gesture recognition enabled" if self.gesture_on else "Gesture disabled"
        elif action == "debug":
            self.debug = not self.debug

    def update(self, now):
        frame = self.pipeline.frames.get()
        hands = self.pipeline.hands.get()
        sample = self.pipeline.segmentation.get()
        camera_fault = self.pipeline.camera_fault.get()
        vision_fault = self.pipeline.vision_fault.get()
        if frame is not None and now - frame.time > 1.0:
            camera_fault = "Camera stopped delivering frames. Press C to reopen it."
            self.pipeline.camera_fault.put(camera_fault)
        if camera_fault:
            frame = None
            self.effect.bypass()
            self.plate.invalidate()
            self.gesture.reset_hold()
        if vision_fault:
            self.plate.cancel()
            self.effect.arm(False)
            self.gesture.reset_hold()
        if frame is not None and not self.plate.check_geometry(frame):
            self.notice = "Frame size changed. Press B to calibrate again."
        if (
            sample is None
            or frame is None
            or vision_fault
            or now - sample.frame.time > self.max_age
            or sample.frame.source_size != frame.source_size
        ):
            sample = None
        if (
            sample is not None
            and sample.frame.id > self.last_segment
            and self.effect.state in (State.LIVE, State.ARMING)
        ):
            self.last_segment = sample.frame.id
            message = self.plate.observe(sample)
            if message:
                self.notice = message
        if hands is None or frame is None or vision_fault or now - hands.frame.time > self.max_age:
            self.laser_gesture.reset_hold()
            hands = None
            self.pose = Pose()
        elif hands.frame.id > self.last_hand:
            self.last_hand = hands.frame.id
            self.pose = assess(hands, self.settings.gesture)
            # Count a release during either animation, but only start a new
            # hold once the transition has settled. Returning needs no mask.
            hidden = self.effect.state is State.HIDDEN
            ready = self.effect.state in (State.LIVE, State.ARMING) and self.plate.image is not None
            permit = self.gesture_on and (hidden or ready or not self.pose.valid)
            if self.gesture.observe(self.pose.valid, hands.frame.time, permit):
                if hidden:
                    self.handle("restore", now, frame, sample)
                elif sample is not None:
                    self.trigger(now, frame, sample)
            can_fire = self.effect.state in (State.LIVE, State.ARMING) and not self.plate.active
            permit = self.gesture_on and (can_fire or not self.pose.victory)
            if self.laser_gesture.observe(self.pose.victory, hands.frame.time, permit):
                self.laser(now, frame)
        laser_hold = self.laser_gesture.progress(now)
        hold = max(self.gesture.progress(now), laser_hold)
        self.effect.arm(hold > 0 and hands is not None)
        if frame is None:
            image = self.unavailable if camera_fault else self.opening
        elif self.effect.needs_face:
            face = self.forehead(frame)
            if face is None:
                self.notice = self.face_error or "Third Eye stopped. Face the camera and try again."
            image = self.effect.render(now, frame.bgr, face, sample.mask if sample else None)
        else:
            image = self.effect.render(now, frame.bgr)
        status = camera_fault or vision_fault or self.plate.tick(now)
        if not status:
            status = {
                State.ARMING: "Hold the V sign for Third Eye"
                if laser_hold
                else "Hold the sign to disappear",
                State.LASER: "Third Eye active. Tilt your head to steer. Esc to cancel."
                if self.effect.needs_face
                else "Screen shattering. Esc to return to live video.",
                State.HIDDEN: (
                    "Empty room on air. Repeat the sign or press R here to return."
                    if self.gesture_on
                    else "Empty room on air. Press R here to return."
                ),
                State.DISSOLVING: "Disappearing. Press Esc to go live instantly.",
                State.RETURNING: "Returning to live video",
            }.get(self.effect.state, self.notice or "Live video")
        return image, frame, sample, hands, hold, status

    def send(self, image):
        try:
            self.sink.send(image)
            return not self.output_fault
        except (RuntimeError, ValueError, OSError) as exc:
            self.sink.close()
            self.sink = NullSink()
            self.output_fault = f"Output stopped. Press C to reconnect. {exc}"
            print(self.output_fault, file=sys.stderr)
            return False

    def run(self):
        preview = None
        metrics = None
        try:
            self.connect()
            if not self.args.headless:
                preview = Preview(self.camera.width, self.camera.height, self.args.clean_window)
            period = 1 / self.camera.fps
            metrics = Metrics() if self.args.metrics else None
            started = deadline = monotonic()
            last = None
            fps = 0.0
            while True:
                now = monotonic()
                image, frame, sample, hands, hold, status = self.update(now)
                rendered = monotonic() if metrics is not None else now
                delivered = self.send(image)
                if metrics is not None:
                    metrics.record(
                        now,
                        rendered,
                        monotonic(),
                        frame,
                        sample,
                        self.effect.state in (State.LIVE, State.ARMING),
                        delivered,
                    )
                if last is not None and now > last:
                    rate = 1 / (now - last)
                    fps = 0.93 * fps + 0.07 * rate if fps else rate
                last = now
                if preview is not None:
                    preview.show(
                        image,
                        self.effect.state,
                        status,
                        self.source,
                        "OBS offline (C to retry)" if self.output_fault else self.sink.name,
                        fps,
                        self.plate.image is not None,
                        self.gesture_on,
                        hold,
                        self.debug,
                        self.settings.output.mirror_preview,
                        hands,
                        sample,
                        self.pose,
                        self.effect.progress(now),
                    )
                    action = preview.action()
                    if action == "quit":
                        return 0
                    self.handle(action, now, frame, sample)
                else:
                    fault = (
                        self.pipeline.camera_fault.get()
                        or self.output_fault
                        or self.pipeline.vision_fault.get()
                    )
                    if fault:
                        if self.args.input is not None and fault == "End of input video.":
                            return 0
                        print(fault, file=sys.stderr)
                        return 1
                if self.args.run_for and now - started >= self.args.run_for:
                    return 0
                deadline = max(deadline + period, monotonic())
                sleep(max(0, deadline - monotonic()))
        finally:
            if metrics is not None:
                metrics.report()
            if preview is not None:
                preview.close()
            if not self.close():
                print("A device worker did not finish closing.", file=sys.stderr)

    def close(self):
        self.sink.close()
        if self.face_tracker is not None:
            self.face_tracker.close()
            self.face_tracker = None
        return self.pipeline is None or self.pipeline.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="KARASU local virtual camera")
    parser.add_argument("--config", type=Path, help="Path to a TOML configuration")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--camera", type=int, help="Physical camera index, overriding the config")
    parser.add_argument("--input", type=Path, help="Use a local video instead of a camera")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--preview-only", action="store_true", help="Local preview")
    output.add_argument("--output", choices=["obs"], help="Direct OBS virtual camera output")
    output.add_argument("--clean-window", action="store_true", help="Clean window for OBS capture")
    parser.add_argument("--headless", action="store_true", help="Run without the local controls")
    parser.add_argument("--run-for", type=float, help="Exit after this many seconds")
    parser.add_argument("--metrics", action="store_true", help="Print timings for a timed run")
    args = parser.parse_args(argv)
    if args.metrics and args.run_for is None:
        parser.error("--metrics requires --run-for")
    if args.headless and args.clean_window:
        parser.error("--clean-window needs a display")
    if args.run_for is not None and args.run_for <= 0:
        parser.error("--run-for must be positive")
    if args.camera is not None and (args.camera < 0 or args.input is not None):
        parser.error("--camera requires a nonnegative index and cannot be combined with --input")
    if args.output is not None and sys.platform != "darwin":
        parser.error("Direct OBS output requires macOS")
    try:
        settings = load(args.config)
        if args.camera is not None:
            settings = replace(settings, camera=replace(settings.camera, index=args.camera))
        return Application(args, settings).run()
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, TypeError, cv2.error) as exc:
        print(f"KARASU: {exc}", file=sys.stderr)
        return 1
