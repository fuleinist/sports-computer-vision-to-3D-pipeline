"""Reproduce the 720p football experiment using local frames and Phase 1 poses."""

import argparse
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .football_ball import (
    Point,
    Sample,
    candidates,
    estimate_catch,
    link,
    measure,
    wrist_midpoints,
)

YELLOW = (0, 225, 255)
WHITE = (250, 246, 240)
MINT = (190, 230, 115)


@dataclass
class Shot:
    name: str
    video: str
    start: int
    stop: int
    roi: tuple[int, int, int, int]
    direction: int
    tracks: str | None = None
    receiver: int | None = None
    drop: int | None = None
    first_label: int = 0
    centers: tuple[Point, ...] = ()

    def labels(self) -> dict[int, Point]:
        return {
            i - self.start: (x, y)
            for i, (x, y) in enumerate(self.centers, self.first_label)
        }


def analyze(root: Path, shot: Shot) -> tuple[list[np.ndarray], dict[int, Sample]]:
    video = cv2.VideoCapture(str(root / shot.video))
    frames, blobs = [], []
    try:
        for i in range(shot.stop):
            ok, frame = video.read()
            if not ok or frame.shape[:2] != (720, 1280):
                raise ValueError(f"Expected 1280x720 at {shot.video}:{i}")
            if i >= shot.start:
                frames.append(frame)
                blobs.append(
                    []
                    if i == shot.drop
                    else candidates(frame, shot.roi, shot.direction == 0)
                )
    finally:
        video.release()
    wrists = {}
    if shot.tracks and shot.receiver is not None:
        rows = [
            json.loads(line) for line in (root / shot.tracks).read_text().splitlines()
        ]
        wrists = wrist_midpoints(rows, shot.receiver, shot.start)
    track = link(blobs, shot.direction, wrists)
    estimate_catch(track, {i: p for i, p in wrists.items() if i < len(frames)})
    return frames, track


def draw_trail(image: np.ndarray, track: dict[int, Sample], i: int) -> None:
    """A segment is solid only if both ends were observed."""
    phase = 0.0
    for j in range(max(1, i - 18), i + 1):
        if j not in track or j - 1 not in track:
            phase = 0.0
            continue
        a, b = track[j - 1], track[j]
        if a.kind == b.kind == "detected":
            cv2.line(image, a.xy, b.xy, YELLOW, 3, cv2.LINE_AA)
            phase = 0.0
        else:
            # Carry dash spacing across short, slow-moving wrist segments.
            length = math.dist(a.xy, b.xy)
            if not length:
                continue
            x, y = a.xy
            dx, dy = (b.xy[0] - x) / length, (b.xy[1] - y) / length
            start = -phase
            while start < length:
                lo, hi = max(0.0, start), min(length, start + 7)
                if lo < hi:
                    p = round(x + lo * dx), round(y + lo * dy)
                    q = round(x + hi * dx), round(y + hi * dy)
                    cv2.line(image, p, q, YELLOW, 2, cv2.LINE_AA)
                start += 14
            phase = (phase + length) % 14
    if i in track:
        cv2.circle(image, track[i].xy, 12, YELLOW, 2, cv2.LINE_AA)


def text(
    image: np.ndarray, value: str, x: int, y: int, color=WHITE, scale=0.75
) -> None:
    cv2.putText(
        image, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA
    )


def render(
    shot: Shot, frame: np.ndarray, track: dict[int, Sample], i: int, replay: bool
) -> np.ndarray:
    out = np.full((864, 1280, 3), (32, 24, 19), np.uint8)
    view = out[72:792]
    if replay:
        x, y, w, h = shot.roi
        # Center a 16:9 crop on the search region; transform only for display.
        width = 512 if shot.direction == 0 else 400
        height = width * 9 // 16
        left = min(max(0, x + (w - width) // 2), 1280 - width)
        top = min(max(0, y + (h - height) // 2), 720 - height)
        view[:] = cv2.resize(
            frame[top : top + height, left : left + width],
            (1280, 720),
            interpolation=cv2.INTER_CUBIC,
        )
        scale = 1280 / width
        track = {
            j: Sample(
                (round((s.xy[0] - left) * scale), round((s.xy[1] - top) * scale)),
                s.kind,
            )
            for j, s in track.items()
        }
    else:
        view[:] = frame
    draw_trail(view, track, i)
    text(out, "BALL   /   2.5", 26, 46, YELLOW)
    text(out, shot.name, 260, 46, WHITE, 0.92)
    text(
        out,
        "REPLAY   /   6x slower" if replay else "FULL FRAME   /   1x",
        780,
        46,
        MINT,
    )
    text(out, f"F {shot.start + i:03}", 1150, 46)
    cv2.line(out, (28, 828), (90, 828), YELLOW, 3)
    text(out, "Detected", 108, 836)
    for k in range(4):
        cv2.line(out, (300 + k * 18, 828), (309 + k * 18, 828), YELLOW, 3)
    text(out, "Estimated", 388, 836)
    status = {
        "wrist": "Wrist estimate",
        "interpolated": "Gap estimate",
        "detected": "Detected",
    }
    message = status[track[i].kind] if i in track else "No position"
    if shot.start + i == shot.drop:
        message = "Detector disabled   /   " + message
    text(out, message, 680, 836, MINT)
    return out


def scorecard(results: dict[str, dict[str, int]]) -> np.ndarray:
    out = np.full((864, 1280, 3), (32, 24, 19), np.uint8)
    text(out, "PHASE 2.5   /   IMAGE-SPACE BALL TRACKING", 54, 76, YELLOW, 1.05)
    for x, label in zip(
        (54, 430, 645, 840, 1040),
        ("Clip", "Detected", "Estimated", "Best run", "Hits / labels"),
    ):
        text(out, label, x, 162, MINT)
    for j, (name, m) in enumerate(results.items()):
        y = 226 + 66 * j
        text(out, name, 54, y)
        text(out, f"{m['detected']} / {m['frames']}", 430, y)
        text(out, str(m["estimated"]), 645, y)
        text(out, str(m["longest_run"]), 840, y)
        text(out, f"{m['hits']} / {m['labeled']}" if m["labeled"] else "-", 1040, y)
    text(
        out,
        "Best run: consecutive frames with a position. Hits: detections within 10 px of a label.",
        54,
        732,
        WHITE,
        0.69,
    )
    text(
        out,
        "Manual search areas and player IDs. Dropout repeats original with frame 345 withheld.",
        54,
        790,
        MINT,
        0.69,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Local directory matching configs/football-ball.json"
    )
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    config = Path(__file__).parents[2] / "configs/football-ball.json"
    shots = [Shot(**s) for s in json.loads(config.read_text())]
    args.output.mkdir()
    results = {}
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x864",
        "-r",
        "30000/1001",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output / "ball.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        for shot in shots:
            frames, track = analyze(args.root, shot)
            results[shot.name] = measure(len(frames), track, shot.labels())
            for i, frame in enumerate(frames):
                encoder.stdin.write(render(shot, frame, track, i, False).tobytes())
            if track:
                for i in range(
                    max(0, min(track) - 4), min(len(frames), max(track) + 5)
                ):
                    raw = render(shot, frames[i], track, i, True).tobytes()
                    for _ in range(6):
                        encoder.stdin.write(raw)
        card = scorecard(results).tobytes()
        for _ in range(180):
            encoder.stdin.write(card)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Could not encode ball report")
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
