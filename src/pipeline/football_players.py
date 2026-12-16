"""Shot-local foot observations, jersey votes and bounded occlusion holds."""

from collections import Counter, deque

import cv2
import numpy as np

from src.pipeline.homography import Calibration
from src.sports.american_football import Field


def foot(track: dict) -> tuple[np.ndarray, float, str] | None:
    scores = np.asarray(track["scores"][15:17], float)
    ankles = np.asarray(track["keypoints_2d"][15:17], float)
    detector = track["confidence"]
    if (
        scores.shape != (2,)
        or ankles.shape != (2, 2)
        or not np.isfinite(detector)
        or detector < 0.5
    ):
        return None
    usable = np.isfinite(ankles).all(axis=1) & np.isfinite(scores) & (scores >= 0.5)
    if usable.all():
        return ankles.mean(axis=0), min(1.0, detector, float(scores.min())), "midpoint"
    if not usable.any() or "bbox" not in track:
        return None
    # A lone elevated or stray keypoint is not a ground contact. Never
    # substitute the bottom of a box, especially in a crowded line of scrimmage.
    i = int(usable.argmax())
    x, y = ankles[i]
    left, top, right, bottom = track["bbox"]
    if (
        scores[i] >= 0.6
        and left <= x <= right
        and top < bottom
        and top + 0.65 * (bottom - top) <= y <= bottom
    ):
        return ankles[i], min(1.0, detector, float(scores[i])), "single_ankle"
    return None


def jersey(frame: np.ndarray, track: dict, teams: list[dict]) -> str | None:
    if not teams or "bbox" not in track:
        return None
    height, width = frame.shape[:2]
    x, y, r, b = map(int, track["bbox"])
    # Include shoulder panels even when the player is in a three-point stance.
    dx, dy = (r - x) // 8, (b - y) // 7
    left, right = max(0, x + dx), min(width, r - dx)
    top, bottom = max(0, y + dy), min(height, (y + b) // 2)
    if right - left < 4 or bottom - top < 4:
        return None
    hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    # Test distinctive jersey colors before neutral ones (numbers and trim).
    for team in teams:
        mask = cv2.inRange(hsv, np.asarray(team["low"]), np.asarray(team["high"]))
        if cv2.countNonZero(mask) >= mask.size * team["fraction"]:
            return str(team["name"])
    return None


class PlayerProjection:
    """Discard this state on a cut, failed alignment or calibration revision."""

    def __init__(self, field: Field, excluded: set[int], teams: list[dict]):
        self.field = field
        self.excluded = excluded
        self.teams = teams
        self.votes: dict[int, deque[str | None]] = {}
        self.last: dict[int, tuple[int, int, dict]] = {}

    def step(
        self, row: dict, frame: np.ndarray, calibration: Calibration
    ) -> list[dict]:
        if not calibration.valid:
            self.last.clear()
            self.votes.clear()
            return []
        index, timestamp = row["frame"], row["source_time_us"]
        players = []
        for identity, (seen, time, _) in list(self.last.items()):
            if index - seen > 3 or timestamp - time > 120_000:
                del self.last[identity]
                del self.votes[identity]
        for track in row["players"]:
            identity = track["track_id"]
            if identity in self.excluded:
                continue
            observation = foot(track)
            if observation is None:
                continue
            point, confidence, method = observation
            xy = calibration.project(point)
            if xy is None or not self.field.contains(xy):
                # Observed leaving the surface is not an occlusion.
                self.last.pop(identity, None)
                self.votes.pop(identity, None)
                continue
            votes = self.votes.setdefault(identity, deque(maxlen=5))
            votes.append(jersey(frame, track, self.teams))
            counts = Counter(vote for vote in votes if vote is not None)
            team = max(counts, key=counts.__getitem__) if counts else None
            player = {
                "track_id": identity,
                "team": team,
                "method": method,
                "x_m": xy[0],
                "y_m": xy[1],
                "confidence": confidence,
            }
            self.last[identity] = index, timestamp, player
            players.append(player)
        for seen, _, previous in self.last.values():
            if seen < index:
                players.append(
                    {
                        **previous,
                        "method": "held",
                        "confidence": previous["confidence"] * 0.7 ** (index - seen),
                    }
                )
        return players
