# KARASU

A local virtual camera for Apple Silicon Macs with two gesture effects. Hold up a V sign to open a third eye and fire a beam. Bring both index fingers together to disappear in a flock of crows and leave an empty room behind.

Video is processed on your computer. The microphone and the call stay active. The empty-room photo lasts for this session only.

## Look at this !

https://github.com/user-attachments/assets/fe4c6b13-1535-46aa-b522-2facaf45978d

[Watch Third Eye](demo/third-eye.mp4) · [Watch the crow disappearance](demo/karasu.mp4)

[Setup](#setup) · [Use it](#use-it) · [Architecture](#architecture) · [Testing and profiling](#testing-and-profiling)

## Setup

macOS 13 or newer, on Apple Silicon. Run these from the KARASU folder.

```sh
brew install uv
brew install --cask obs
uv sync --locked --python 3.11
uv run python scripts/download_models.py
```

If you already use KARASU, rerun `uv run python scripts/download_models.py` to add the face model, then restart the app. Existing models with matching checksums are reused.

Turn on the virtual camera once during initial setup.

1. Open OBS Studio and click **Start Virtual Camera**.
2. On macOS 15 and later, open **System Settings → Privacy & Security → Extensions**, click **OBS**, and turn **Media Extension** on. On older macOS, allow it under **General → Login Items & Extensions → Camera Extensions**.
3. Stop the virtual camera in OBS. KARASU needs the device free.
4. If macOS asks, allow your terminal to use the camera.

In a meeting, choose **OBS Virtual Camera**. Turn off the meeting app's own virtual background and auto-framing.

## Run

```sh
uv run karasu --camera 0 --output obs
```

`0` is the built-in camera. Keyboard shortcuts work while the KARASU window has focus. Hand gestures work while Google Meet or another app is in front. Quit with **Q**.

## Use it

### Third Eye

Face the camera and show **one hand** beside your face. Spread your index and middle fingers into a **V** ✌️ and fold the ring and little fingers down. Keep your other hand out of frame. Hold for 0.4 seconds or press **L** in KARASU. You can lower your hand as soon as the eye opens.

Tilt your head to steer the beam. When it hits the lens, the entire camera picture cracks and flies apart. The shards clear to live video automatically at 3.6 seconds. **R** or **Esc** ends the effect early. Drop the sign for at least 0.3 seconds before repeating it. Press **D** to see whether the preview recognizes the V sign. **G** toggles both gestures.

Third Eye works on live video without an empty-room capture. It stays off during calibration, while you are hidden, and through both crow transitions.

### Disappear and return

1. Press **B**. Step out of frame during the countdown and keep the camera still.
2. Wait until it says the empty room is ready, then step back in.
3. Press **Space**, or hold the pose below for about half a second.
4. Lower your hands for at least 0.3 seconds. Once the empty room appears, hold the same sign again for about half a second to return. You can also press **R** in KARASU. **Esc** skips either animation and restores the live camera immediately.

#### The two-hand sign

Both hands in front of your chest, palms toward the camera, with a small gap between them so the camera sees two hands.

- Point both index fingers and bring the tips almost together.
- Fold the middle, ring, and pinky fingers on both hands. Thumbs can stay out.
- Hold still for about half a second.

After it fires, drop your hands for a moment before it will fire again. Press **D** if it does not trigger. Both index numbers need to stay above 155, and the tip number needs to stay under 0.40.

If you move the camera, press **B** and capture the room again. Turn off automatic camera framing if the room shifts as you step away.

### Tune the animation

In [config/default.toml](config/default.toml), the `[effect]` section controls Third Eye (`laser_seconds`, default 3.6), the disappearance (`duration_seconds`, default 2.4) and the return (`return_seconds`, default 0.86). Restart KARASU after changing these values.

- Adjust `crow_count`, `feather_count` and `ember_count` to change the number of birds, falling feathers and sparks. Set any of them to zero to remove that layer.
- `smoke_count` controls the density of the swirling smoke. Zero turns it off.
- Press **Space** to try the effect without the sign. The flare starts near your chest when no sign is detected.

The progress bar, controls and debug markers stay in the preview window.

## Architecture

KARASU runs as one Python process. Two worker threads capture video and run computer vision. The main thread decides what to show, renders the effect, and sends frames to the virtual camera. Google Meet reads that device like any other camera.

```mermaid
flowchart LR
    Camera[Webcam or video file] --> Capture[OpenCV capture]
    Capture --> Frame[Latest frame]
    Frame --> Vision[MediaPipe worker]
    Frame --> App[Main loop]
    Vision -->|Hand landmarks| Gesture[Gesture detector]
    Vision -->|Person mask and frame| Plate[Room calibration]
    Vision -->|Person mask and frame| App
    Gesture -->|Hold and release| App
    Plate -->|Empty room| App
    Keys[Local controls] --> App
    App -->|Third Eye only| Face[Face Landmarker]
    Face -->|Forehead, scale and roll| Render
    App --> Render[Effect state and compositor]
    Render -->|BGR frames| OBS[OBS Virtual Camera]
    OBS --> Meet[Google Meet]
    Render --> Preview[Local preview]
```

### Frame delivery and latency

The [application loop](src/karasu/app.py) coordinates the following stages. Rates below are targets from [the default configuration](config/default.toml).

| Stage | Target | What it does |
| --- | --- | --- |
| [Capture](src/karasu/capture/webcam.py) | 1280 × 720 at 30 fps | OpenCV reads the camera through AVFoundation on macOS or decodes a local file. It preserves aspect ratio, pads as needed, and attaches a frame ID, monotonic timestamp, and original dimensions. |
| [Vision](src/karasu/vision/segmentation.py) | Hands at 20 Hz, segmentation at 15 Hz | One worker schedules the two MediaPipe models independently. It converts BGR to RGB once when both models use the same frame. Each result retains its source frame. |
| [Face tracking](src/karasu/vision/face.py) | Once per new frame until impact | The main thread checks for a face at activation and tracks it on the exact frame being rendered. Repeated frame IDs reuse the last result. |
| [Output](src/karasu/output/virtual_camera.py) | 30 fps | The main loop selects or composites a BGR frame and passes it to the OBS backend through `pyvirtualcam`. The [preview](src/karasu/output/preview.py) draws mirroring, controls, and diagnostics separately. |

Each [`Latest` slot](src/karasu/capture/latest_frame.py) holds one value. A new frame replaces the previous one, so slow inference can skip frames without building up a queue. The main loop ignores vision results older than 200 ms. When the effect starts, it pairs the mask with the exact frame that produced it, keeping the dissolve aligned with moving hands.

### Capturing the empty room

The [Selfie Segmenter](models/manifest.json) estimates the probability that each pixel belongs to a person. KARASU resizes and smooths this mask. During calibration, [`CleanPlate`](src/karasu/vision/background.py) waits three seconds, then collects 25 stable frames. It restarts the sample set if the person mask covers more than 1.8% of the image or if a downsampled grayscale comparison detects too much motion.

The per-pixel median of those frames becomes the **clean plate**, a still image kept in memory. While hidden, KARASU sends this exact image on every frame. A clock, fan, or other moving object in the room will appear frozen. Moving the camera can also make the background jump, so recalibrate with **B** after changing its position.

### Gesture detection and state transitions

The [gesture detector](src/karasu/vision/gesture.py) checks 21 landmarks per hand. Distances use the wrist-to-middle-knuckle length as one unit, averaged across both hands for the crow sign.

- **One hand** activates Third Eye when the index and middle fingers extend beyond 155°, their tips are more than 0.4 units apart, and the ring and little fingers are curled.
- **Two hands** activate the crows when both index fingers extend beyond 155° and at least two other non-thumb fingers curl on each hand. The index tips must be less than 0.4 units apart and the palm centers less than 1.6 apart.

Each gesture has its own hold and release timer. The [state machine](src/karasu/effects/state_machine.py) allows only one effect at a time.

| State | Outgoing video | Transition |
| --- | --- | --- |
| `LIVE` | Current camera frame | A valid sign starts arming. **Space** and **L** trigger their respective effects directly. |
| `ARMING` | Current camera frame | Hold for 400 ms to trigger the selected effect. Breaking the sign cancels the hold. |
| `LASER` | Third eye, aura, beam and shattering picture | Resume live video after 3.6 seconds, on loss of face tracking before impact, or with **R** or **Esc**. |
| `DISSOLVING` | Animated silhouette and flock | After 2.4 seconds, switch to the clean plate. **R** can start a return early. |
| `HIDDEN` | Clean plate | Repeat the sign or press **R** to return. |
| `RETURNING` | A flock sweeps across the current camera feed | After 0.86 seconds, resume live video. |

Disappearing requires a calibrated plate and a fresh, matching mask covering 1.2% to 86% of the frame. **Esc** bypasses the effect immediately.

**Why the sign works while Meet has focus** — The physical camera and hand detector keep running locally even when Meet receives only the empty room. A trigger locks the gesture until the sign has been absent for 300 ms. Releasing during the animation counts, but the next hold can only start once the transition finishes. Returning by gesture needs fresh hand landmarks and does not require another person mask.

### Rendering Third Eye

The [face tracker](src/karasu/vision/face.py) interpolates between the forehead and brow landmarks. The distance and angle between the outer eye corners determine scale and roll. It reuses the last position for up to 100 ms of missed detections. If the face model is missing, the crow effect still works.

The [renderer](src/karasu/effects/third_eye.py) opens the eyelids around a rotating iris as the view zooms toward the forehead. A displaced, quarter-resolution person mask creates the rising aura. If the mask is stale, the animation continues without the aura. Sparks converge on the eye, then reverse as the beam fires. The beam starts on the side with more room and sweeps with head roll. Widening coils, expanding rings and two scales of glow give the beam depth.

At 2.38 seconds by default, the beam strikes the screen. The [shatter renderer](src/karasu/effects/shatter.py) freezes that frame in memory and stops face tracking. It divides the picture into shards with shared jagged edges radiating from the point of impact. Each shard carries its part of the frozen frame and spins under gravity. The last fragments fade into the latest camera frame. Changing `laser_seconds` scales the whole sequence, including the impact.

### Rendering the crows

1. **Start the fracture.** [`Dissolve`](src/karasu/effects/dissolve.py) builds a map of when each pixel should disappear. Distance from the hand sign sets the overall direction, and several scales of noise break up the edge. The fallback origin is near chest height.
2. **Reveal the room.** The [compositor](src/karasu/effects/compositor.py) briefly darkens and defocuses the background as it switches to the plate. A glowing edge follows the timing map. The same map schedules the release of birds, feathers, and embers.
3. **Animate the flock.** [Procedural crow drawings](src/karasu/effects/swarm.py) use 24 wing poses and three viewing angles. The renderer caches the drawings, then scales, banks, and layers each bird by depth. [Smoke and particles](src/karasu/effects/particles.py) use a lower-resolution flow field for smoke, decaying gusts and gravity for feathers, and short luminous trails for sparks.
4. **Bring back live video.** `ReturnSweep` reveals the latest camera frames behind a moving flock. If you change position while hidden, you reappear where you are now.

Animation timing uses elapsed time, so a missed frame advances the motion without extending the sequence. A fixed random seed makes the same scene reproducible in tests and in the [synthetic demo](scripts/demo.py).

## Testing and profiling

Run these from the project root after setup.

```sh
uv run python -m pytest -q
uv run python -m scripts.benchmark --cycles 5
uv run python -m scripts.benchmark --cycles 5 --vision
```

The [integration tests](tests/test_runtime.py) use synthetic artwork and skip when their model files are missing. The benchmark reports render times for both effects and the crow return. Add `--vision` to measure hand detection, person segmentation and face tracking separately. At 30 fps, the main loop has about 33.3 ms per frame, including output and preview work.

Run `uv run python -m scripts.demo --laser` to regenerate the Third Eye demo with FFmpeg, or omit `--laser` for the crow demo. Both use the illustrated presenter and run without a camera.

To exercise the camera and vision workers without opening the OBS device, run a timed preview.

```sh
uv run karasu --preview-only --run-for 30 --metrics
```

Trigger the effect during the run. On exit, KARASU reports delivered frames, skipped and repeated live frame IDs, render time, and the age of vision results. These measurements stop at KARASU's output and exclude Meet's encoding and network latency.

[Art and demo licenses](assets/LICENSES.md)
