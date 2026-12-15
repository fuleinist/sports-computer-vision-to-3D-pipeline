"""Project one continuous Phase 1 shot; no model weights or network required."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from src.pipeline.homography import Calibration, transform
from src.sports.american_football import YARD, Field, nfl


def calibrate(gray: np.ndarray, revision: dict, field: Field) -> Calibration:
    rows = np.asarray(revision["fit"] + revision["check"], dtype=float)
    meters = rows[:, 2:] * YARD
    if not all(field.contains(p) for p in meters):
        raise ValueError("Landmark outside NFL field")
    return Calibration(gray, rows[:, :2], meters, len(revision["fit"]), YARD)


def positions(
    tracks: list[dict], calibration: Calibration, field: Field, excluded: set[int]
) -> list[dict]:
    players = []
    for track in tracks:
        identity = track["track_id"]
        if identity in excluded:
            continue
        # Phase 1 uses COCO joint order. Never substitute a box for hidden feet.
        scores = np.asarray([track["confidence"], *track["scores"][15:17]], float)
        ankles = np.asarray(track["keypoints_2d"][15:17], float)
        if (
            scores.shape != (3,)
            or ankles.shape != (2, 2)
            or not np.isfinite(ankles).all()
            or not np.isfinite(scores).all()
            or scores.min() < 0.5
        ):
            continue
        xy = calibration.project(ankles.mean(axis=0))
        if xy is None or not field.contains(xy):
            continue
        players.append(
            {
                "track_id": identity,
                "x_m": xy[0],
                "y_m": xy[1],
                "confidence": min(1.0, float(scores.min())),
            }
        )
    return players


def render(
    frame: np.ndarray, record: dict, calibration: Calibration, field: Field
) -> np.ndarray:
    height = frame.shape[0]
    panel = np.full((height, 480, 3), (38, 57, 30), np.uint8)
    bounds = transform(calibration.hull[:, 0], calibration.matrix)
    center = (bounds[:, 0].max() + bounds[:, 0].min()) / 2
    scale = min((height - 100) / field.width, 440 / (np.ptp(bounds[:, 0]) + 4))

    def overhead(x: float, y: float) -> tuple[int, int]:
        return round(240 + (x - center) * scale), round(64 + scale * y)

    mask = np.zeros(frame.shape[:2], np.uint8)
    inverse = np.linalg.inv(calibration.matrix)
    for a, b in field.lines():
        cv2.line(panel, overhead(*a), overhead(*b), (110, 145, 110), 1)
        if a[0] == b[0]:
            yard = round((min(a[0], field.length - a[0]) - field.end_zone) / YARD)
            x, y = overhead(*a)
            cv2.putText(panel, str(yard), (x - 9, y - 8), 0, 0.45, (255, 255, 255))
        if record["valid"]:
            p, q = transform(np.array([a, b]), inverse).round().astype(int).tolist()
            cv2.line(mask, p, q, 255, 2)
    if record["valid"]:
        trusted = np.zeros_like(mask)
        cv2.fillConvexPoly(trusted, calibration.hull.astype(np.int32), 255)
        frame[(mask & trusted) != 0] = (255, 230, 0)
    for player in record["players"]:
        point = (player["x_m"], player["y_m"])
        x, y = overhead(*point)
        u, v = transform(np.array([point]), inverse)[0]
        cv2.circle(frame, (round(u), round(v)), 5, (0, 220, 255), -1)
        cv2.circle(panel, (x, y), 6, (0, 220, 255), -1)
        cv2.putText(
            panel, str(player["track_id"]), (x + 6, y), 0, 0.43, (255, 255, 255)
        )
    label = f"{len(record['players'])} estimates" if record["valid"] else "RECALIBRATE"
    cv2.putText(
        panel,
        f"Frame {record['frame']}   {label}",
        (16, 26),
        0,
        0.66,
        (255, 255, 255),
        2,
    )
    return np.hstack((frame, panel))


def run(video: Path, tracks: Path, config: Path, output: Path) -> None:
    spec = json.loads(config.read_text())
    width, height = spec["size"]
    revisions = {r["frame"]: r for r in spec["revisions"]}
    if len(revisions) != len(spec["revisions"]):
        raise ValueError("Duplicate calibration frame")
    field = nfl()
    excluded = set(spec.get("exclude_ids", []))
    with ExitStack() as stack:
        source = cv2.VideoCapture(str(video))
        stack.callback(source.release)
        fps = source.get(cv2.CAP_PROP_FPS)
        if not source.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot read local video")
        rows = stack.enter_context(tracks.open())
        output.mkdir(parents=True, exist_ok=False)
        stream = stack.enter_context((output / "football_overlay.jsonl").open("w"))
        writer = cv2.VideoWriter(
            str(output / "projection.mp4"),
            cv2.VideoWriter.fourcc(*"mp4v"),
            fps,
            (width + 480, height),
        )
        stack.callback(writer.release)
        if not writer.isOpened():
            raise RuntimeError("Cannot create preview")
        previous_time = -1
        calibration = None
        expected = None
        for line in rows:
            row = json.loads(line)
            index, timestamp = row["frame"], row["source_time_us"]
            if expected is None:
                if index not in revisions or not source.set(
                    cv2.CAP_PROP_POS_FRAMES, index
                ):
                    raise ValueError("Need calibration at the first tracked frame")
                expected = index
            if index != expected or timestamp <= previous_time:
                raise ValueError(
                    "Expected consecutive frames and increasing source time"
                )
            expected, previous_time = index + 1, timestamp
            ok, frame = source.read()
            if not ok or frame.shape[:2] != (height, width):
                raise ValueError(
                    "Video does not match calibrated resolution or duration"
                )
            if (
                abs(source.get(cv2.CAP_PROP_POS_MSEC) * 1000 - timestamp)
                > 500_000 / fps
            ):
                raise ValueError("Track timestamp does not match source video")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if index in revisions:
                revision = index
                calibration = calibrate(gray, revisions[index], field)
                errors = calibration.check_errors / YARD
                print(
                    f"frame {index}: held-out yards {errors.round(3)}, median {np.median(errors):.3f}"
                )
            if calibration is None:
                raise ValueError("Missing calibration")
            valid = calibration.check(gray)
            record = {
                "schema": "football_overlay.v1",
                "session": spec["session"],
                "epoch": 0,
                "shot": spec["shot"],
                "frame": index,
                "source_time_us": timestamp,
                "time_basis": "source_video",
                "game_id": None,
                "play_id": None,
                "attacking_direction": spec.get("attacking_direction"),
                "calibration_revision": revision,
                "provenance": "manual_calibration+estimated_ankle_midpoint",
                "valid": valid,
                "reason": None if valid else "recalibration_required",
                "players": positions(row["players"], calibration, field, excluded)
                if valid
                else [],
            }
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            writer.write(render(frame, record, calibration, field))
        if expected is None:
            raise ValueError("Empty tracks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "tracks", "config", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
