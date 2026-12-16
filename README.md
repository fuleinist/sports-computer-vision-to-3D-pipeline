# Sports Computer Vision to 3D Pipeline

An agentic, deterministic computer-vision-to-3D pipeline that converts raw sports match footage (e.g., volleyball rallies) into interactive 3D animations and tactical analysis.

Instead of relying on an LLM to render video directly, a Vision-Language Model (VLM) orchestrates standard CV libraries—normalizing footage, extracting player skeletons and ball trajectories, projecting 2D pixels into metric 3D court space, and exporting a structured JSON timeline for a 3D renderer.

## Phase 1: offline person tracking

Run **one continuous camera shot** from a local constant-frame-rate clip.
This measures person detection and pose tracking in source pixels, not football
player identification. Officials and spectators can appear; IDs can switch
during occlusion. There is no field projection, automatic cut detection or live
browser integration here. Start a new run at each cut.

Use Python 3.11 and the two OpenMMLab exports below (the balanced model pair).
Extract each `end2end.onnx` separately and rename it as indicated. The runner
only reads local files. Keep weights under `models/` and media under `data/`.

| Export | Local file | Archive SHA-256 |
| --- | --- | --- |
| [YOLOX-m HumanArt](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip) | `models/yolox.onnx` | `a000224fd8ba283202bc62d4a5fcdfe353adb9f468777dbac1ea2ada2093adde` |
| [RTMPose-m Body7](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip) | `models/pose.onnx` | `f7fbb6c5c11a1bb70f3d445e4ddec5d144ea89ad5649c081ef976f9b24a0b741` |

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.pipeline.track_video data/shot.mp4 data/run-01 \
  --detector models/yolox.onnx --pose models/pose.onnx --threads 10
```

The output directory must be new. `overlay.mp4` plays at source speed; labels
show anonymous ByteTrack IDs and **detector** confidence, not ID certainty.
`tracks.jsonl` contains the zero-based source frame, decoder time in microseconds,
inference time and `players` (person tracks with `xyxy` boxes, 17 COCO keypoints
and joint scores). Empty frames advance tracking and emit an empty list.
`PoseTracker.step` expects consecutive frames; call `reset()` between shots.

The CLI reports CPU throughput and median/p95 latency for detection, tracking
and batched pose, including the first inference, excluding model loading, video
I/O, drawing and serialization. For the 360-frame, 29.97 fps football fixture,
use `--start-frame 280` to skip the crowd and coach shots and process the last
80 frames. This is a smoke test, not an accuracy benchmark.

Offline checks (no video or model files needed):

```sh
python -m pip install ruff mypy
python -m unittest discover -s tests
ruff check src tests
mypy --ignore-missing-imports --explicit-package-bases src tests
```

## Phase 2: offline NFL field projection

Use the **same video, crop, timestamps and shot** as Phase 1. For the
[sample](https://www.youtube.com/watch?v=6G8pZ_RmFJI), use the 1280×720 field
view at frames 280–359 (`--start-frame 280`), not a scaled report video.
If starting from a 1280×936 report with a footer, recover those pixels first:
`ffmpeg -i report.mp4 -vf crop=1280:720:0:0 -an -c:v ffv1 data/shot.mkv`.
Substitute that path in both commands. Use footage you have permission to process.

```sh
python -m src.pipeline.football_overlay data/shot.mp4 data/run-01/tracks.jsonl \
  configs/football-smoke.json data/projected-01
```

The new directory contains `projection.mp4` (cyan field guides, yellow foot
estimates and an overhead view) and `football_overlay.jsonl` (one
`football_overlay.v1` record per source frame). IDs belong to one shot.
The player fields `x_m,y_m` are ground-plane estimates in meters, not 3D
poses. Confidence is the minimum detector and ankle score, not a probability
that the location is correct. The sample is unlinked to a game or play.

For a new shot, copy the JSON and replace the IDs, image size and landmarks:

- At the first tracked frame, manually mark six or more well-spaced painted
  intersections in `fit`, plus at least two **different** ones in `check`.
  Each row is `[pixel_x, pixel_y, field_x_yards, field_y_yards]`, pixels from
  top left. Do not use broadcast graphics. Use the same physical end A
  throughout; in the example A is on the left, +X toward the right end B,
  +Y from the far sideline toward the camera. Goal lines are X=10 and 110,
  so the two 20s are X=30 and 90. Set `attacking_direction` independently.
- Verify the field half visually: a consistent mirror can fit just as well.
  The runner rejects any marked point over one yard from its target and
  prints errors for the withheld checks only. It projects ankle midpoints
  within the fit polygon and field if all three scores are ≥0.5. Put officials'
  shot-local IDs in `exclude_ids`. Review exclusions if IDs switch.
- The drift check compares marked patches to a fixed reference before each
  output. It requires a spatially distributed majority (at least four) to
  match within seven pixels at correlation ≥0.70. These are sample-specific
  heuristics: occlusion can stop output and repetitive markings can fool it.
  Loss of alignment emits `valid:false`, `reason:"recalibration_required"`
  and `players:[]` until another manual entry in `revisions`. At a cut,
  start a **new** Phase 1 run and shot; don't carry IDs across it.

The sample covers only the alignment and start of a play; the final pan
triggers suppression. Landmark error measures geometry, not player accuracy.
Ankles can be elevated or occluded and the trusted region excludes some
visible players. Full-play validation needs a cleared, labeled wide shot.
Browser integration and live throughput are outside this offline step.

## Phase 2.5: offline football trail experiment

```sh
python -m src.pipeline.ball_report data/clips data/ball-report
```

Supply the local 1280×720, 29.97 fps clips and Phase 1 `tracks.jsonl`
files named in `configs/football-ball.json`. The output directory must be
new. FFmpeg with libx264 writes `ball.mp4` with full shots, slow replays
and a scorecard. `metrics.json` counts source frames only.

Each shot has a zero-based `[start, stop)` interval, a manual search box
`[x, y, width, height]` in pixels and a snap direction (−1 left, +1 right,
0 for the larger sideline ball). The detector links compact dark objects
into one moving run. Solid yellow requires two detections. Dashes mark a
single interpolated frame or up to ten frames following the designated
player's wrists after a plausible catch. These are image positions only:
no field homography, depth or airborne reconstruction.

- Detection rate is `detected / frames`. Continuity is `longest_run / frames`,
  including estimates. Neither measures correctness.
- `hits / labeled` counts detections within 10 pixels of approximate visible
  centers starting at `first_label`. Labels are used only for scoring.
  The areas, IDs and thresholds were chosen on these shots, so this is a
  spot check, not held-out accuracy. The dropout reruns part of the original
  with detection disabled at `drop`; exclude it from aggregate scores.

## Architecture Overview

1. **Ingest & Sync:** Normalize variable-framerate footage to constant framerate (CFR).
2. **Semantic Pass:** Use a VLM to identify team colors, jersey numbers, and rally boundaries.
3. **Detection & Pose:** Track players frame-by-frame with 17-keypoint skeletons and persistent IDs.
4. **Ball Tracking:** Extract high-speed ball trajectories with parabolic gap interpolation.
5. **Spatial Projection:** Map 2D pixel coordinates to 3D metric court space (e.g., `18m × 9m`) via homography.
6. **3D Rendering:** Drive rigged humanoid avatars and ball physics from a decoupled JSON contract.

See [`plan.md`](./plan.md) for the full configuration, multi-sport repository structure, JSON schema, agentic self-correction loop, and phased implementation roadmap.

## Tooling & Libraries

* **Video Processing:** [FFmpeg](https://ffmpeg.org/)
* **Pose Estimation:** [RTMPose (MMPose)](https://github.com/open-mmlab/mmpose) via [rtmlib](https://github.com/Tau-J/rtmlib) (ONNX / TensorRT)
* **Multi-Object Tracking:** [Roboflow Supervision](https://github.com/roboflow/supervision) (ByteTrack / BoT-SORT)
* **Computer Vision & Homography:** [OpenCV](https://opencv.org/)
* **2D-to-3D Pose Lifting:** [MotionBERT](https://github.com/Walter0807/MotionBERT)
* **3D Rendering:** [Three.js](https://threejs.org/) (WebGL) or C# via [Unity](https://unity.com/) / [Godot](https://godotengine.org/)
