"""Fixed-view fixture baseline. Real video deliberately has no detector yet."""

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIELD = json.loads((ROOT / "configs/sports/american_football/nfl.yaml").read_text())
YARD = 0.9144
# Four square fiducials at the goal lines, two yards inside each sideline.
GOALS = (FIELD["end_zone_yd"], FIELD["length_yd"] - FIELD["end_zone_yd"])
MARKS = np.array([(x, y) for x in GOALS for y in (2, FIELD["width_yd"] - 2)], dtype=np.float32)


def landmarks(image: np.ndarray) -> np.ndarray | None:
    white = cv2.inRange(image, (200, 200, 200), (255, 255, 255))
    height, width = white.shape
    points = []
    for x, y in MARKS:
        u, v = round(x * width / FIELD["length_yd"]), round(y * height / FIELD["width_yd"])
        rows, cols = np.nonzero(white[v - 10:v + 11, u - 10:u + 11])
        if len(rows) < 55:
            return None
        points.append((u + cols.mean() - 10, v + rows.mean() - 10))
    return np.array(points, dtype=np.float32)


class AmericanFootballAdapter:
    def __init__(self) -> None:
        self.epoch = -1
        self.shot = self.revision = self.next_id = 0
        self.anchors: np.ndarray | None = None
        self.transform: np.ndarray | None = None
        self.tracks: dict[int, np.ndarray] = {}
        self.last_us = 0

    def clear(self) -> None:
        self.shot += 1
        self.anchors = self.transform = None
        self.tracks.clear()

    def detect(self, image: np.ndarray, time_us: int) -> list[dict]:
        assert self.transform is not None and self.anchors is not None
        hull = cv2.convexHull(self.anchors)
        mask = cv2.inRange(image, (165, 165, 0), (255, 255, 100))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tracks = {}
        players = []
        elapsed = (time_us - self.last_us) / 1e6
        for contour in contours:
            center, radius = cv2.minEnclosingCircle(contour)
            if not 5 <= radius <= 10 or cv2.pointPolygonTest(hull, center, False) < 0:
                continue
            pixel = np.array([[center]], dtype=np.float32)
            point = cv2.perspectiveTransform(pixel, self.transform)[0, 0]
            matches = [
                i for i, last in self.tracks.items()
                if elapsed <= 0.5 and np.linalg.norm(point - last) < 0.5 + 12 * elapsed
            ]
            if len(matches) > 1 or (matches and matches[0] in tracks):
                continue
            if not matches:
                self.next_id += 1
            track = matches[0] if matches else self.next_id
            tracks[track] = point
            players.append({"track_id": track, "x_m": float(point[0]),
                            "y_m": float(point[1]), "confidence": 1.0})
        self.tracks, self.last_us = tracks, time_us
        return players

    def step(self, meta: dict, jpeg: bytes) -> dict:
        if meta["epoch"] != self.epoch:
            self.clear()
            self.epoch = meta["epoch"]
        try:
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error as error:
            raise ValueError("Invalid image") from error
        if image is None or image.shape[:2] != (meta["height"], meta["width"]):
            raise ValueError("Invalid dimensions")

        reason = None
        players = []
        if not meta["fixture"]:
            reason = "tracker_unavailable"
        elif image.shape[:2] != (320, 720):
            reason = "unsupported_fixture_size"
        else:
            points = landmarks(image)
            if self.anchors is not None and (
                points is None or np.max(np.abs(points - self.anchors)) > 2
            ):
                self.clear()
                reason = "landmarks_lost"
            elif meta["calibrate"] and points is not None:
                self.anchors = points
                self.transform = cv2.getPerspectiveTransform(points, MARKS * YARD)
                self.revision += 1
            if self.transform is None:
                reason = reason or "uncalibrated"
            else:
                players = self.detect(image, meta["source_time_us"])
        return {
            "schema": "football_overlay.v1",
            **{k: meta[k] for k in ("session_id", "epoch", "seq", "time_basis", "source_time_us")},
            "shot": self.shot, "calibration_revision": self.revision,
            "game_id": None, "play_id": None, "attacking_direction": None,
            "provenance": "fixture_pixels" if meta["fixture"] else "source_only",
            "valid": reason is None, "reason": reason, "players": players,
        }
