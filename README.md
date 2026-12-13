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

## Tooling & Libraries

* **Video Processing:** [FFmpeg](https://ffmpeg.org/)
* **Pose Estimation:** [RTMPose (MMPose)](https://github.com/open-mmlab/mmpose) via [rtmlib](https://github.com/Tau-J/rtmlib) (ONNX / TensorRT)
* **Multi-Object Tracking:** [Roboflow Supervision](https://github.com/roboflow/supervision) (ByteTrack / BoT-SORT)
* **Computer Vision & Homography:** [OpenCV](https://opencv.org/)
* **2D-to-3D Pose Lifting:** [MotionBERT](https://github.com/Walter0807/MotionBERT)
* **3D Rendering:** [Three.js](https://threejs.org/) (WebGL) or C# via [Unity](https://unity.com/) / [Godot](https://godotengine.org/)
