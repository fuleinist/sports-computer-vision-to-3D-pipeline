"""Offline CFR clip runner. Use one camera shot per invocation."""

import argparse
import json
import math
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .pose_track import BodyPose, HumanDetector, PoseTracker, Track


def draw_tracks(frame: np.ndarray, tracks: list[Track]) -> None:
    colors = [(255, 233, 55), (55, 234, 255), (170, 255, 75), (255, 171, 245)]
    labels: list[tuple[int, int, int, str, tuple[int, int, int]]] = []
    height, width = frame.shape[:2]
    for track in sorted(tracks, key=lambda t: t.bbox[1]):
        x1, y1, x2, y2 = map(round, track.bbox)
        color = colors[track.track_id % len(colors)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 20, 20), 3)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"#{track.track_id} {track.confidence:.0%}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        w = cv2.getTextSize(text, font, 0.43, 1)[0][0] + 8
        x = max(0, min((x1 + x2 - w) // 2, width - w))
        # Prefer above the head; use space below when the top edge is crowded.
        for offset in range(0, height, 20):
            for y, anchor in ((y1 - 20 - offset, y1), (y2 + 2 + offset, y2)):
                if not 0 <= y <= height - 20:
                    continue
                if any(
                    x < a + width_ and a < x + w and abs(y - b) < 20
                    for a, b, width_, _, _ in labels
                ):
                    continue
                labels.append((x, y, w, text, color))
                cv2.line(
                    frame, ((x1 + x2) // 2, anchor), (x + w // 2, y + 10), color, 1
                )
                break
            else:
                continue
            break
    for x, y, w, text, color in labels:
        cv2.rectangle(frame, (x, y), (x + w, min(height, y + 18)), color, -1)
        cv2.putText(
            frame, text, (x + 4, y + 13), font, 0.43, (10, 18, 22), 1, cv2.LINE_AA
        )


def run(
    video: Path,
    output: Path,
    detector: Path,
    pose: Path,
    start_frame: int,
    threads: int,
) -> dict[str, float]:
    if start_frame < 0 or threads < 1:
        raise ValueError("Use a nonnegative start frame and positive thread count")
    with ExitStack() as stack:
        capture = cv2.VideoCapture(str(video))
        stack.callback(capture.release)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot open video with valid FPS: {video}")
        if start_frame and not capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
            raise ValueError(f"Cannot seek to frame {start_frame}")
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"No frame at index {start_frame}")
        tracker = PoseTracker(
            HumanDetector(detector, threads), BodyPose(pose, threads), fps
        )
        output.mkdir(parents=True, exist_ok=False)
        writer = cv2.VideoWriter(
            str(output / "overlay.mp4"),
            cv2.VideoWriter.fourcc(*"mp4v"),
            fps,
            (frame.shape[1], frame.shape[0]),
        )
        stack.callback(writer.release)
        if not writer.isOpened():
            raise RuntimeError("Cannot create MP4 writer")
        timeline = stack.enter_context((output / "tracks.jsonl").open("w"))
        durations: list[float] = []
        observations = 0
        while ok:
            start = perf_counter()
            tracks = tracker.step(frame)
            elapsed = perf_counter() - start
            record = {
                "frame": start_frame + len(durations),
                "source_time_us": round(capture.get(cv2.CAP_PROP_POS_MSEC) * 1000),
                "inference_ms": elapsed * 1000,
                "players": [asdict(t) for t in tracks],
            }
            timeline.write(json.dumps(record, allow_nan=False) + "\n")
            durations.append(elapsed)
            observations += len(tracks)
            draw_tracks(frame, tracks)
            writer.write(frame)
            ok, frame = capture.read()

    return {
        "frames": len(durations),
        "observations": observations,
        "source_fps": fps,
        "inference_fps": len(durations) / sum(durations),
        "median_ms": float(np.median(durations) * 1000),
        "p95_ms": float(np.percentile(durations, 95) * 1000),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="New directory for MP4 and JSONL")
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
