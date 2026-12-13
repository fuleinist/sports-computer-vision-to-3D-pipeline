from pathlib import Path
import cv2
import numpy as np
import supervision as sv
from rtmlib import Body


def extract_pose_tracks(
    video_path: Path,
    device: str = "cuda",
    backend: str = "onnxruntime",
    mode: str = "balanced",
    track_buffer: int = 75,
) -> list[dict]:
    """Run RTMPose + ByteTrack frame-by-frame and return 2D COCO keypoints with track IDs."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    body = Body(mode=mode, backend=backend, device=device)
    tracker = sv.ByteTrack(
        frame_rate=int(fps),
        lost_track_buffer=track_buffer,
    )

    frames_data: list[dict] = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        keypoints, scores = body(frame)
        players = []

        if len(keypoints) > 0:
            bboxes = []
            confidences = []
            for kpts, sc in zip(keypoints, scores):
                valid = kpts[sc > 0.3]
                if len(valid) == 0:
                    bboxes.append([0, 0, 1, 1])
                    confidences.append(0.1)
                else:
                    x1, y1 = valid.min(axis=0)
                    x2, y2 = valid.max(axis=0)
                    bboxes.append([x1, y1, x2, y2])
                    confidences.append(float(np.mean(sc)))

            detections = sv.Detections(
                xyxy=np.array(bboxes, dtype=np.float32),
                confidence=np.array(confidences, dtype=np.float32),
            )
            tracked = tracker.update_with_detections(detections)

            for i, track_id in enumerate(tracked.tracker_id):
                players.append(
                    {
                        "track_id": int(track_id),
                        "bbox": tracked.xyxy[i].tolist(),
                        "keypoints_2d": keypoints[i].tolist(),
                        "scores": scores[i].tolist(),
                    }
                )

        frames_data.append({"frame": frame_idx, "players": players})
        frame_idx += 1

    cap.release()
    return frames_data
