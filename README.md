# KARASU

A local virtual camera for Apple Silicon Macs. Hold the hand sign and a red flare appears between your fingers. Your silhouette breaks into smoke and embers as crows fly past the lens. People on the call see the empty room you captured until you bring yourself back.

Video is processed on your computer. The microphone and the call stay active. The empty-room photo lasts for this session only.

## Look at this !

https://github.com/user-attachments/assets/fe4c6b13-1535-46aa-b522-2facaf45978d



[Setup](#setup) · [Use it](#use-it) · [Architecture](#architecture) · [Testing and profiling](#testing-and-profiling)

## Setup

macOS 13 or newer, on Apple Silicon. Run these from the KARASU folder.

```sh
brew install uv
brew install --cask obs
uv sync --locked --python 3.11
uv run python scripts/download_models.py
```

Then turn on the virtual camera once:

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

1. Press **B**. Step out of frame during the countdown and keep the camera still.
2. Wait until it says the empty room is ready, then step back in.
3. Press **Space**, or hold the pose below for about half a second.
4. Lower your hands for at least 0.3 seconds. Once the empty room appears, hold the same sign again for about half a second to return. You can also press **R** in KARASU. **Esc** skips either animation and restores the live camera immediately.

### The pose

Both hands in front of your chest, palms toward the camera, with a small gap between them so the camera sees two hands.

- Point both index fingers and bring the tips almost together.
- Fold the middle, ring, and pinky fingers on both hands. Thumbs can stay out.
- Hold still for about half a second.

After it fires, drop your hands for a moment before it will fire again. Press **D** if it does not trigger. Both index numbers need to stay above 155, and the tip number needs to stay under 0.40.

If you move the camera, press **B** and capture the room again. Turn off automatic camera framing if the room shifts as you step away.

### Tune the animation

In [config/default.toml](config/default.toml), the `[effect]` section controls the disappearance (`duration_seconds`, default 2.4) and the return (`return_seconds`, default 0.86). Restart KARASU after changing these values.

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
    App --> Render[Effect state and compositor]
    Render -->|BGR frames| OBS[OBS Virtual Camera]
    OBS --> Meet[Google Meet]
    Render --> Preview[Local preview]
```

### Frame delivery and latency

The [application loop](src/karasu/app.py) coordinates three stages. Rates below are targets from [the default configuration](config/default.toml).

| Stage | Target | What it does |
| --- | --- | --- |
| [Capture](src/karasu/capture/webcam.py) | 1280 × 720 at 30 fps | OpenCV reads the camera through AVFoundation on macOS or decodes a local file. It preserves aspect ratio, pads as needed, and attaches a frame ID, monotonic timestamp, and original dimensions. |
| [Vision](src/karasu/vision/segmentation.py) | Hands at 20 Hz, segmentation at 15 Hz | One worker schedules the two MediaPipe models independently. It converts BGR to RGB once when both models use the same frame. Each result retains its source frame. |
| [Output](src/karasu/output/virtual_camera.py) | 30 fps | The main loop selects or composites a BGR frame and passes it to the OBS backend through `pyvirtualcam`. The [preview](src/karasu/output/preview.py) draws mirroring, controls, and diagnostics separately. |

Each [`Latest` slot](src/karasu/capture/latest_frame.py) holds one value. A new frame replaces the previous one, so slow inference can skip frames without building up a queue. The main loop ignores vision results older than 200 ms. When the effect starts, it pairs the mask with the exact frame that produced it, keeping the dissolve aligned with moving hands.

### Capturing the empty room

The [Selfie Segmenter](models/manifest.json) estimates the probability that each pixel belongs to a person. KARASU resizes and smooths this mask. During calibration, [`CleanPlate`](src/karasu/vision/background.py) waits three seconds, then collects 25 stable frames. It restarts the sample set if the person mask covers more than 1.8% of the image or if a downsampled grayscale comparison detects too much motion.

The per-pixel median of those frames becomes the **clean plate**, a still image kept in memory. While hidden, KARASU sends this exact image on every frame. A clock, fan, or other moving object in the room will appear frozen. Moving the camera can also make the background jump, so recalibrate with **B** after changing its position.

### Gesture detection and state transitions

The [gesture detector](src/karasu/vision/gesture.py) checks 21 landmarks per hand. Both index fingers must be extended beyond 155°, with at least two of the three remaining non-thumb fingers curled on each hand. It measures distances relative to the average wrist-to-middle-knuckle length. The index tips must be less than 0.4 of that length apart and the palm centers less than 1.6 apart.

The [state machine](src/karasu/effects/state_machine.py) determines what the same sign does next.

| State | Outgoing video | Transition |
| --- | --- | --- |
| `LIVE` | Current camera frame | A valid sign starts arming. **Space** can trigger directly. |
| `ARMING` | Current camera frame | Hold for 400 ms to disappear. Breaking the sign cancels the hold. |
| `DISSOLVING` | Animated silhouette and flock | After 2.4 seconds, switch to the clean plate. **R** can start a return early. |
| `HIDDEN` | Clean plate | Repeat the sign or press **R** to return. |
| `RETURNING` | A flock sweeps across the current camera feed | After 0.86 seconds, resume live video. |

Disappearing requires a calibrated plate and a fresh, matching mask covering 1.2% to 86% of the frame. **Esc** bypasses the effect immediately.

**Why the sign works while Meet has focus** — The physical camera and hand detector keep running locally even when Meet receives only the empty room. A trigger locks the gesture until the sign has been absent for 300 ms. Releasing during the animation counts, but the next hold can only start once the transition finishes. Returning by gesture needs fresh hand landmarks and does not require another person mask.

### Rendering the effect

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

The [integration test](tests/test_runtime.py) uses a synthetic video file and skips when the model files are missing. The benchmark reports initialization, disappearance, and return timings separately. Add `--vision` to measure both models. At 30 fps, the main loop has about 33.3 ms per frame, including output and preview work.

To exercise the camera and vision workers without opening the OBS device, run a timed preview.

```sh
uv run karasu --preview-only --run-for 30 --metrics
```

Trigger the effect during the run. On exit, KARASU reports delivered frames, skipped and repeated live frame IDs, render time, and the age of vision results. These measurements stop at KARASU's output and exclude Meet's encoding and network latency.

[Art and demo licenses](assets/LICENSES.md)
