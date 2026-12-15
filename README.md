# Sports Computer Vision to 3D Pipeline

An agentic, deterministic computer-vision-to-3D pipeline that converts raw sports match footage (e.g., volleyball rallies) into interactive 3D animations and tactical analysis.

Instead of relying on an LLM to render video directly, a Vision-Language Model (VLM) orchestrates standard CV libraries—normalizing footage, extracting player skeletons and ball trajectories, projecting 2D pixels into metric 3D court space, and exporting a structured JSON timeline for a 3D renderer.

## Architecture Overview

1. **Ingest & Sync:** Normalize variable-framerate footage to constant framerate (CFR).
2. **Semantic Pass:** Use a VLM to identify team colors, jersey numbers, and rally boundaries.
3. **Detection & Pose:** Track players frame-by-frame with 17-keypoint skeletons and persistent IDs.
4. **Ball Tracking:** Extract high-speed ball trajectories with parabolic gap interpolation.
5. **Spatial Projection:** Map 2D pixel coordinates to 3D metric court space (e.g., `18m × 9m`) via homography.
6. **3D Rendering:** Drive rigged humanoid avatars and ball physics from a decoupled JSON contract.

See [`plan.md`](./plan.md) for the full configuration, multi-sport repository structure, JSON schema, agentic self-correction loop, and phased implementation roadmap.

## Football source demo

This is the source harness for [issue #2](https://github.com/fuleinist/sports-computer-vision-to-3D-pipeline/issues/2).
It tracks cyan markers in a **synthetic fixture only**. Real footage exercises capture,
timing and transport and returns `tracker_unavailable` with no dots. The shared pose
tracker, real-footage landmark calibration and a labeled accuracy evaluation are future work.

From the repo root, use Python 3.10–3.13 in a virtual environment:

```sh
python -m pip install -r requirements-football.txt
python -m football_source.worker
```

Manual browser test (macOS): `open http://127.0.0.1:4173/`. Use a current Chromium
browser. The worker accepts only that origin. No model download or external feed is needed.

1. Select **Fixture → Start**. Check that media time and sampled frames advance.
   **Calibrate** uses four white markers on the two goal lines. Optionally enter the
   line of scrimmage in yards from the west end line. Select **Mark snap**, wait a
   few seconds, then **End play → Replay**. Scrub or return to **Live**.
2. The 20-second scene cuts at 9 s and stalls at 14–16 s. Check that live dots clear,
   the stall says *Waiting for video*, and calibration is required again. **Stop**
   releases the source and clears the play. Start again for a new session.
3. **Live page** embeds a controlled same-origin URL, e.g. `/live` with `#game`.
   Start playback in the preview if needed. A different test page can be served
   from `football_source/web/` via `/web/`. Its selected video must allow canvas reads.
   Try `#missing` to check the error path.
4. On `/live`, choose **Record 20 s fixture** and save the WebM and separate ground
   truth JSON. Use **File** with **Recorded fixture** checked only for this WebM.
   Labels use scene elapsed milliseconds and are never read by the worker.
5. For another authorized page, choose **Share video tab**, grant just a tab,
   enter the video-only crop in preview source pixels and inspect it before confirming.
   Verify that revoking sharing stops capture. Tab time is relative to the first
   captured frame, not the player clock. No audio is requested or sent.

The browser samples at most 10 Hz, with one request in flight and two queued frames.
The worker receives only JPEG pixels and frame metadata, not the page or file URL.
No media is saved automatically. Reconnect with **Stop → Start**. A play holds at most
30 seconds, ends at a discontinuity and never interpolates across gaps. Anonymous
positions are in meters; manual marks are local and not game-feed links.
See the [schema](schemas/football_overlay.v1.json) and [example](examples/football_overlay.json).

Local tests (Node 22+ and the Python environment above):

```sh
python -m unittest discover -s tests
node --test tests/*.test.mjs
```

## Tooling & Libraries

* **Video Processing:** [FFmpeg](https://ffmpeg.org/)
* **Pose Estimation:** [RTMPose (MMPose)](https://github.com/open-mmlab/mmpose) via [rtmlib](https://github.com/Tau-J/rtmlib) (ONNX / TensorRT)
* **Multi-Object Tracking:** [Roboflow Supervision](https://github.com/roboflow/supervision) (ByteTrack / BoT-SORT)
* **Computer Vision & Homography:** [OpenCV](https://opencv.org/)
* **2D-to-3D Pose Lifting:** [MotionBERT](https://github.com/Walter0807/MotionBERT)
* **3D Rendering:** [Three.js](https://threejs.org/) (WebGL) or C# via [Unity](https://unity.com/) / [Godot](https://godotengine.org/)
