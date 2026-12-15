"""One continuous shot, in source pixels. No network or implicit model downloads."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import supervision as sv


@dataclass
class Track:
    track_id: int
    bbox: list[float]
    confidence: float
    keypoints_2d: list[list[float]]
    scores: list[float]


def cpu_session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


class HumanDetector:
    """OpenMMLab YOLOX-m HumanArt export with NMS and confidence in `dets`."""

    def __init__(self, model: Path, threads: int):
        self.session = cpu_session(model, threads)

    def __call__(self, frame: np.ndarray) -> sv.Detections:
        height, width = frame.shape[:2]
        scale = 640 / max(height, width)
        w, h = round(width * scale), round(height * scale)
        image = np.full((640, 640, 3), 114, dtype=np.float32)
        image[:h, :w] = cv2.resize(frame, (w, h))
        dets, labels = self.session.run(
            ["dets", "labels"], {"input": image.transpose(2, 0, 1)[None]}
        )
        # Keep low scores for ByteTrack's second association pass.
        people = dets[0][(labels[0] == 0) & (dets[0, :, 4] > 0.1)]
        boxes = (people[:, :4] / scale).clip(0, [width, height, width, height])
        valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        return sv.Detections(xyxy=boxes[valid], confidence=people[valid, 4])


class BodyPose:
    """RTMPose-m body7, 17 COCO joints per person, in the original frame."""

    def __init__(self, model: Path, threads: int):
        self.session = cpu_session(model, threads)

    def __call__(
        self, frame: np.ndarray, boxes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # Match the export's 1.25 padding and 192:256 crop without stretching.
        size = np.array([192, 256])
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        scales = ((boxes[:, 2:] - boxes[:, :2]) / size).max(axis=1) * 1.25
        origins = centers - scales[:, None] * size / 2
        crops = []
        for (x, y), scale in zip(origins, scales, strict=True):
            transform = np.array([[scale, 0, x], [0, scale, y]])
            crops.append(
                cv2.warpAffine(
                    frame,
                    transform,
                    (192, 256),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                )
            )
        rgb = np.asarray(crops, dtype=np.float32)[..., ::-1]
        rgb -= np.array([123.675, 116.28, 103.53], dtype=np.float32)
        rgb /= np.array([58.395, 57.12, 57.375], dtype=np.float32)
        sx, sy = self.session.run(
            ["simcc_x", "simcc_y"], {"input": rgb.transpose(0, 3, 1, 2)}
        )
        # SimCC uses two bins per crop pixel.
        xy = np.stack([sx.argmax(-1), sy.argmax(-1)], axis=-1) / 2
        points = origins[:, None, :] + xy * scales[:, None, None]
        return points, np.minimum(sx.max(-1), sy.max(-1))


class PoseTracker:
    def __init__(
        self,
        detect: Callable[[np.ndarray], sv.Detections],
        pose: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
        fps: float,
    ):
        self.detect = detect
        self.pose = pose
        self.tracker = sv.ByteTrack(frame_rate=round(fps))

    def reset(self) -> None:
        self.tracker.reset()

    def step(self, frame: np.ndarray) -> list[Track]:
        # Advance even on an empty frame. Only pose the matched boxes, in
        # tracker output order, so filtering and reordering cannot swap poses.
        tracked = self.tracker.update_with_detections(self.detect(frame))
        if not len(tracked):
            return []
        if tracked.confidence is None or tracked.tracker_id is None:
            raise ValueError("Expected a detector score and ID for every track")
        points, scores = self.pose(frame, tracked.xyxy)
        return [
            Track(int(tid), box.tolist(), float(conf), joints.tolist(), score.tolist())
            for tid, box, conf, joints, score in zip(
                tracked.tracker_id,
                tracked.xyxy,
                tracked.confidence,
                points,
                scores,
                strict=True,
            )
        ]
