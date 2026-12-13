# Detailed Build Plan: Sports CV-to-3D Pipeline

## 1. Pipeline Architecture & Component Config

| Stage | Tooling | Core Responsibility | Key Config / Output |
| :--- | :--- | :--- | :--- |
| **1. Ingest & Sync** | `FFmpeg` | Normalize framerate, strip/sync audio, extract rally clips & keyframes | Constant 30 or 60 fps (`-vsync cfr`), lossless PNG/JPG frames for CV |
| **2. Semantic Pass** | Frontier VLM | Identify team colors, jersey numbers, player roles, and rally start/end | Structured JSON metadata (team rosters, jersey-to-track mapping) |
| **3. Detection & Pose** | `RTMPose` + `ByteTrack` | Frame-by-frame 17-keypoint (COCO) skeletons + persistent player IDs | `rtmlib` (ONNX Runtime) running `rtmpose-l` + `YOLOX-m` detector |
| **4. Ball Tracking** | `TrackNet` or fine-tuned `YOLO` | Track high-speed, motion-blurred ball across frames | 2D `(x, y)` ball trajectory with parabolic gap interpolation |
| **5. Spatial Projection** | `Python` + `OpenCV` | Map 2D pixel coordinates to 3D court/pitch space `(X, Y, Z)` | 4+ arena anchor homography matrix mapped to metric dimensions |
| **6. 3D Rendering** | C# (Unity/Godot) or **Three.js** | Animate rigged humanoid avatars + ball + arena from JSON data | Skeletal retargeting (or IK foot/hand placement) + camera rig |

---

## 2. Multi-Sport & League Repository Structure

To support multiple sports and leagues without duplicating pipeline code, the **sport-agnostic CV/3D engine** is separated from **declarative sport/league configs** (dimensions, homography anchors, ball models, and tactical event taxonomies).

```text
sports-computer-vision-to-3D-pipeline/
├── README.md
├── plan.md
├── pyproject.toml
├── configs/
│   ├── pipeline.yaml                  # Global defaults (FPS, device, smoothing)
│   └── sports/
│       ├── volleyball/
│       │   ├── fivb_mens.yaml         # 18m×9m, 2.43m net, 3m attack line
│       │   ├── fivb_womens.yaml       # 18m×9m, 2.24m net
│       │   └── beach.yaml             # 16m×8m, 2v2 roster rules
│       ├── basketball/
│       │   ├── nba.yaml               # 28.65m×15.24m, 3pt arc, 3.05m rim
│       │   └── fiba.yaml              # 28m×15m, FIBA key & 3pt dimensions
│       └── soccer/
│           └── fifa.yaml              # 105m×68m, penalty box & center circle anchors
├── schemas/
│   └── rally_timeline.schema.json     # Sport-agnostic JSON contract validation
├── src/
│   ├── pipeline/                      # Sport-agnostic core CV stages
│   │   ├── ingest.py                  # Stage 1: FFmpeg CFR normalization
│   │   ├── pose_track.py              # Stage 3: RTMPose + ByteTrack/BoT-SORT
│   │   ├── ball_track.py              # Stage 4: Loads sport-specific ball detector
│   │   ├── homography.py              # Stage 5: Reads anchor points from sport config
│   │   ├── lift_3d.py                 # Stage 5: 2D-to-3D pose lifting + Z-arc physics
│   │   └── vlm_bind.py                # Stage 2/3: Roster, jersey OCR & event tagging
│   ├── sports/                        # Optional sport-specific physics/logic hooks
│   │   ├── base.py                    # Abstract SportAdapter interface
│   │   ├── volleyball.py              # Contact-point Z-arc solver, net-plane rules
│   │   └── basketball.py              # Hoop/rim collision & shot-arc solver
│   └── cli.py                         # Entrypoint: --sport volleyball --league fivb_mens
├── renderers/
│   ├── threejs/                       # WebGL viewer
│   │   ├── src/
│   │   │   ├── core/                  # Avatar rigging, playback, camera rig
│   │   │   └── arenas/                # Procedural court/pitch builders driven by YAML
│   │   │       ├── volleyballCourt.ts
│   │   │       ├── basketballCourt.ts
│   │   │       └── soccerPitch.ts
│   │   └── package.json
│   └── csharp/                        # Optional Unity/Godot project
├── agent/
│   ├── SKILL.md                       # Orchestrator instructions & verification gates
│   └── tools.py                       # Shell & frame-inspection tool wrappers
├── models/                            # Gitignored local weights (ONNX/TensorRT)
│   ├── shared/                        # yolox-m.onnx, rtmpose-l.onnx
│   └── balls/                         # volleyball_yolo.onnx, basketball_tracknet.onnx
└── data/                              # Gitignored match assets
    ├── raw/<sport>/<league>/<match_id>/
    ├── processed/<sport>/<league>/<match_id>/
    └── exports/<sport>/<league>/<match_id>/
```

### Adding a New Sport or League
* **New league (same sport):** Add a single YAML file under `configs/sports/<sport>/` (e.g., `ncaa.yaml`).
* **New sport:** Add a YAML config, drop in a sport-specific ball detector under `models/balls/`, implement a `SportAdapter` in `src/sports/` for ball Z-height physics, and add a procedural arena builder in `renderers/threejs/src/arenas/`.

---

## 3. Configuration Deep Dive

### Stage 1: FFmpeg Normalization
Variable framerate (VFR) phone or broadcast footage breaks physics and tracking interpolation. Force constant framerate (CFR) first:

```bash
ffmpeg -i raw_match.mp4 -ss 00:01:12 -to 00:01:28 \
  -vf "fps=30,scale=1920:1080" -c:v libx264 -crf 18 -vsync cfr rally_01.mp4
```

### Stage 3: RTMPose & Multi-Object Tracking
Use `rtmlib` (lightweight ONNX/TensorRT wrapper for RTMPose) paired with `supervision` (for ByteTrack/BoT-SORT):
* **Detector:** `YOLOX-m` (fast, handles overlapping players at the net).
* **Pose Model:** `RTMPose-l` (256×192 or 384×288 input resolution) outputting 17 COCO keypoints per player.
* **Tracking:** `ByteTrack` with a high `track_buffer` (60–90 frames) to prevent ID loss during net/player occlusions.
* **Performance:** Runs >30 fps for 12 players on CUDA/TensorRT (RTX 3090) or Apple Silicon (CoreML/MPS).

### Stage 4 & 5: OpenCV Homography & Monocular 3D Estimation
1. **Court Calibration:** Pin at least 4 known court intersections (e.g., 4 outer corners of the `18m × 9m` court, plus 3m attack lines for higher accuracy).
2. **Homography Matrix (H):** Compute `cv2.findHomography(src_pixels, dst_court_meters)`.
3. **Ground Plane Projection:** Project each player's ankle midpoint (`(left_ankle + right_ankle) / 2`) through H to get `(X, Y)` court coordinates in meters.
4. **Jump Height (Z):** Detect liftoff via vertical velocity of ankles/hips and estimate Z relative to the player's standing pixel height at that court depth.
5. **Temporal Smoothing:** Apply a Savitzky-Golay filter or One-Euro Filter to keypoints and coordinates to remove jitter.

### Stage 6: The Data Contract (JSON Bridge)
Decouple the Python CV pipeline from the 3D renderer using a strict JSON schema:

```json
{
  "metadata": {
    "sport": "volleyball",
    "league": "fivb_mens",
    "fps": 30,
    "arena_config": "configs/sports/volleyball/fivb_mens.yaml",
    "court_dimensions": { "length": 18.0, "width": 9.0, "net_height": 2.43 },
    "teams": {
      "home": { "primary_color": "#1E3A8A", "accent_color": "#FFFFFF" },
      "away": { "primary_color": "#DC2626", "accent_color": "#000000" }
    }
  },
  "players": [
    { "track_id": 4, "team": "home", "jersey": "12", "role": "MB" }
  ],
  "frames": [
    {
      "frame": 0,
      "ball": { "x": 4.2, "y": 1.5, "z": 3.1, "confidence": 0.92 },
      "players": [
        {
          "track_id": 4,
          "root_pos": [3.1, 4.4, 0.0],
          "keypoints_3d": [[0.0, 0.0, 0.0]]
        }
      ]
    }
  ]
}
```

---

## 4. Autonomous Agent Layer

Structure orchestration as a tool-calling agent loop with visual verification checkpoints:

1. **Exposed Tools:**
   * `run_shell`: Execute FFmpeg, Python CV scripts, and renderer builds.
   * `inspect_frames`: Feed sampled frames and debug overlays back to the VLM.
2. **Self-Correction Loop:**
   * **Step A:** Extract 5–10 evenly spaced frames via FFmpeg; identify sport/league, team colors, jersey numbers, and approximate court corner pixel coordinates.
   * **Step B:** Run the OpenCV homography script and render a wireframe court overlay onto frame 0.
   * **Step C (Verification):** Inspect the wireframe overlay. If lines do not align with the painted court lines, adjust corner coordinates and re-run.
   * **Step D:** Run RTMPose + ByteTrack, extract sharp torso crops per `track_id`, and run a batched VLM pass to bind `track_id -> jersey_number + team`.
   * **Step E:** Export final JSON and trigger the 3D renderer.

---

## 5. Phased Implementation Roadmap

### Phase 1: Core CV Extraction (Python)
* Set up Python environment: `ffmpeg-python`, `opencv-python`, `rtmlib`, `supervision`, `scipy`, `pyyaml`, `typer`.
* Build `src/pipeline/ingest.py` and `src/pipeline/pose_track.py` to output raw 2D bounding boxes, track IDs, and 17-point COCO skeletons.
* Integrate ball tracking (start with pre-trained sports/volleyball YOLO; upgrade to TrackNetV3 if motion blur causes drops).

### Phase 2: Court Calibration & 3D Lifting
* Build `src/pipeline/homography.py` and `src/sports/volleyball.py` to compute homography from 4–6 court keypoints and project ground positions into `18m × 9m` metric space.
* Integrate a 2D-to-3D pose lifter (`MotionBERT` or `VideoPose3D`) for full 3D skeletal rotations.
* Apply temporal smoothing and export to the JSON contract.

### Phase 3: VLM Semantic Binding
* Build a cropper (`src/pipeline/vlm_bind.py`) that aggregates the 10–15 sharpest torso crops per `track_id` and queries a VLM for `{ track_id: { team, jersey_number } }`.
* Tag rally events (`serve`, `receive`, `set`, `spike`, `block`) with frame indices for tactical analysis.

### Phase 4: 3D Renderer
* **Option A (Web / Fast Iteration):** Three.js viewer (`renderers/threejs/`) loading the JSON, rendering a procedural regulation court + net, instantiating rigged humanoid meshes with dynamic team colors and canvas-textured jersey numbers.
* **Option B (Broadcast / Video Export):** C# renderer in Unity or Godot (`renderers/csharp/`) for high-fidelity lighting, net physics, and headless MP4 rendering.

### Phase 5: Agentic Wrapper & Tactical Layer
* Wrap Phases 1–4 as CLI tools inside an agentic framework with `agent/SKILL.md` defining verification checkpoints.
* Feed the 3D coordinate summary back to the LLM to generate tactical overlays (e.g., optimal blocker positioning vectors, open court seams).

---

## 6. Technical Gotchas

* **Monocular Ball Z-Height:** A single camera only captures a 2D ray. Reconstruct ball `Z` by fitting a gravity-constrained parabolic arc (`z(t) = z0 + vz*t - 0.5*g*t^2`) between known contact points (hand height at serve/set/spike or floor bounce).
* **Net Occlusion:** Players jumping directly opposite each other at the net frequently cause ID swaps. Pair `ByteTrack` with appearance-based ReID (`BoT-SORT` + OSNet) to minimize switches.
* **Jersey Legibility:** Wide-angle footage rarely has a sharp jersey number on a single frame. Always aggregate multiple crops per `track_id` before running VLM OCR.
