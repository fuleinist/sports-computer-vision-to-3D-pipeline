"""Offline, shot-local football experiment. All coordinates are image pixels."""

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import cv2
import numpy as np

Point = tuple[int, int]


@dataclass(frozen=True)
class Sample:
    xy: Point
    kind: Literal["detected", "interpolated", "wrist"] = "detected"


def measure(
    frames: int, track: dict[int, Sample], labels: dict[int, Point]
) -> dict[str, int]:
    """Count source frames only. Score visible centers separately from coverage."""
    longest = run = 0
    for i in range(frames):
        run = run + 1 if i in track else 0
        longest = max(longest, run)
    detected = {i: s.xy for i, s in track.items() if s.kind == "detected"}
    return {
        "frames": frames,
        "detected": len(detected),
        "estimated": len(track) - len(detected),
        "wrist": sum(s.kind == "wrist" for s in track.values()),
        "longest_run": longest,
        "hits": sum(
            i in detected and math.dist(detected[i], xy) <= 10
            for i, xy in labels.items()
        ),
        "labeled": len(labels),
    }


def candidates(
    frame: np.ndarray, roi: tuple[int, int, int, int], close: bool
) -> list[Point]:
    """Look for compact dark objects, including low-contrast motion blur on turf."""
    x, y, w, h = roi
    crop = frame[y : y + h, x : x + w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask: np.ndarray
    if close:
        mask = (gray <= 82).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    else:
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        dark = cv2.morphologyEx(
            blurred, cv2.MORPH_BLACKHAT, np.ones((17, 17), np.uint8)
        )
        mask = (dark >= 13).astype(np.uint8)

    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    points = []
    for (left, top, width, height, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if left == 0 or top == 0 or left + width >= w or top + height >= h:
            continue
        if close:
            if not (450 <= area <= 2400 and 0.5 <= width / height <= 1.8):
                continue
        else:
            if not (14 <= area <= 220 and 4 <= width <= 24 and 3 <= height <= 17):
                continue
            # Reject high-contrast jersey details and broadcast graphics.
            patch = crop[
                max(0, top - 4) : top + height + 4, max(0, left - 4) : left + width + 4
            ]
            b, g, r = patch.mean(axis=(0, 1))
            if g < b + 18 or g < r - 12 or gray[round(cy), round(cx)] > 105:
                continue
        points.append((x + round(cx), y + round(cy)))
    return points


def link(
    frames: list[list[Point]], direction: int, wrists: dict[int, Point] | None = None
) -> dict[int, Sample]:
    """Select one coherent moving run per shot. Direction 0 denotes a close-up."""
    paths: dict[int, list[list[tuple[int, Point]]]] = {}
    best: list[tuple[int, Point]] = []
    best_score = (0, 0, 0, 0)
    for i, points in enumerate(frames):
        paths[i] = []
        for point in points:
            paths[i].append([(i, point)])
            # Velocity depends on the last two observations, so preserve a
            # hypothesis per incoming edge, not just one per endpoint.
            incoming: dict[tuple[int, Point], list[tuple[int, Point]]] = {}
            for gap in (1, 2):
                for path in paths.get(i - gap, []):
                    if gap > 1 and len(path) < 2:
                        continue
                    j, previous = path[-1]
                    dx = (point[0] - previous[0]) / gap
                    dy = (point[1] - previous[1]) / gap
                    if direction:
                        if not (6 <= direction * dx <= 32 and -16 <= dy <= 6):
                            continue
                    elif not 2 <= math.hypot(dx, dy) <= 34:
                        continue
                    if len(path) > 1:
                        k, prior = path[-2]
                        vx = (previous[0] - prior[0]) / (j - k)
                        vy = (previous[1] - prior[1]) / (j - k)
                        if math.hypot(dx - vx, dy - vy) > (12 if direction else 26):
                            continue
                    old = incoming.get((j, previous))
                    if old is None or (len(path), path[0][0]) > (len(old), old[0][0]):
                        incoming[j, previous] = path
            paths[i].extend(path + [(i, point)] for path in incoming.values())
        for run in paths[i]:
            point = run[-1][1]
            # Prefer arrivals near the hands over unrelated player movement.
            score = len(run)
            if wrists and i + 1 in wrists and math.dist(point, wrists[i + 1]) < 35:
                score += 3
            rank = (
                score,
                len(run),
                run[0][0] - i,
                direction * (point[0] - run[0][1][0]),
            )
            if len(run) >= 3 and rank > best_score:
                best = run
                best_score = rank
    if len(best) < 3:
        return {}
    track = {i: Sample(p) for i, p in best}
    for (i, p), (j, q) in pairwise(best):
        if j - i == 2:
            track[i + 1] = Sample(
                ((p[0] + q[0]) // 2, (p[1] + q[1]) // 2), "interpolated"
            )
    return track


def estimate_catch(track: dict[int, Sample], wrists: dict[int, Point]) -> None:
    """Follow a designated receiver only if the ball approaches their hands."""
    if len(track) < 2:
        return
    end = max(track)
    last = track[end].xy
    before = track[end - 1].xy
    for i in range(end + 1, end + 11):
        if i not in wrists:
            break
        point = wrists[i]
        if i == end + 1:
            predicted = (2 * last[0] - before[0], 2 * last[1] - before[1])
            if math.dist(predicted, point) > 27 or math.dist(last, point) >= math.dist(
                before, point
            ):
                break
        elif math.dist(track[i - 1].xy, point) > 24:
            break
        track[i] = Sample(point, "wrist")


def wrist_midpoints(rows: list[dict], receiver: int, start: int) -> dict[int, Point]:
    result = {}
    for row in rows:
        for player in row["players"]:
            if player["track_id"] != receiver:
                continue
            scores = player["scores"][9:11]
            points = player["keypoints_2d"][9:11]
            if (
                len(scores) != 2
                or len(points) != 2
                or not all(s >= 0.3 for s in scores)
            ):
                continue
            if any(p is None or p == [0, 0] for p in points):
                continue
            a, b = points
            if math.dist(a, b) <= 30:
                result[row["frame"] - start] = (
                    round((a[0] + b[0]) / 2),
                    round((a[1] + b[1]) / 2),
                )
    return result
