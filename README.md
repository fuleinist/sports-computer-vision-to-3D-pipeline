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
