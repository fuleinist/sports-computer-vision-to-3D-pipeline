import unittest

import cv2
import numpy as np

from src.pipeline.football_ball import (
    Sample,
    candidates,
    estimate_catch,
    link,
    measure,
    wrist_midpoints,
)


class BallTest(unittest.TestCase):
    def test_turf_blob_uses_source_coordinates(self):
        frame = np.full((100, 200, 3), (50, 110, 100), dtype=np.uint8)
        cv2.ellipse(frame, (110, 55), (6, 4), 0, 0, 360, (30, 40, 45), -1)
        self.assertEqual(candidates(frame, (70, 20, 80, 70), False), [(110, 55)])

    def test_stationary_and_wrong_direction_rejected(self):
        self.assertEqual(link([[(10, 10)]] * 8, 0), {})
        self.assertEqual(link([[(30, 10)], [(20, 10)], [(10, 10)]], 1), {})

    def test_single_gap_is_not_a_detection(self):
        track = link([[(60, 20)], [(50, 20)], [], [(30, 18)]], -1)
        self.assertEqual(track[2], Sample((40, 19), "interpolated"))
        self.assertEqual(track[3], Sample((30, 18)))

    def test_long_gap_breaks_trajectory(self):
        self.assertEqual(link([[(10, 5)], [(20, 5)], [], [], [(50, 5)]], 1), {})

    def test_closeup_ball_at_larger_scale(self):
        frame = np.full((100, 200, 3), 160, dtype=np.uint8)
        cv2.ellipse(frame, (90, 60), (17, 12), 0, 0, 360, (30, 40, 45), -1)
        self.assertEqual(candidates(frame, (50, 10, 100, 80), True), [(90, 60)])

    def test_measure_separates_estimates_misses_and_breaks(self):
        track = {
            0: Sample((10, 5)),
            1: Sample((20, 5), "interpolated"),
            2: Sample((30, 5)),
            3: Sample((31, 5), "wrist"),
            5: Sample((40, 5)),
        }
        labels = {0: (10, 15), 1: (20, 5), 2: (30, 16), 3: (31, 5), 4: (34, 5)}
        self.assertEqual(
            measure(6, track, labels),
            {
                "frames": 6,
                "detected": 3,
                "estimated": 2,
                "wrist": 1,
                "longest_run": 4,
                "hits": 1,
                "labeled": 5,
            },
        )
        control = measure(39, {}, {})
        self.assertEqual(control["longest_run"], 0)
        self.assertEqual(control["labeled"], 0)

    def test_wrist_estimate_is_bounded_and_rejects_jumps(self):
        track = link([[(10, 5)], [(20, 5)], [(30, 5)]], 1)
        estimate_catch(track, {3: (40, 5), 4: (90, 5)})
        self.assertEqual(max(track), 3)
        track = link([[(10, 5)], [(20, 5)], [(30, 5)]], 1)
        estimate_catch(track, dict.fromkeys(range(3, 18), (40, 5)))
        self.assertEqual(max(track), 12)

    def test_missing_or_invalid_wrist_pair_is_not_possession(self):
        for points in ([], [[0, 0], [0, 0]], [[40, 5], [90, 5]]):
            player = {
                "track_id": 9,
                "scores": [0.9] * 11,
                "keypoints_2d": [[4, 8]] * 9 + points,
            }
            self.assertEqual(
                wrist_midpoints([{"frame": 0, "players": [player]}], 9, 0), {}
            )

    def test_possession_requires_nearby_hands_and_stops_on_loss(self):
        track = link([[(10, 5)], [(20, 5)], [(30, 5)]], 1)
        estimate_catch(track, {3: (95, 10)})
        self.assertNotIn(3, track)
        estimate_catch(track, {3: (41, 6), 5: (43, 8)})
        self.assertEqual(track[3], Sample((41, 6), "wrist"))
        self.assertNotIn(5, track)

    def test_wrist_scores_and_frame_offset(self):
        player = {"track_id": 9, "scores": [0.9] * 11, "keypoints_2d": [[4, 8]] * 11}
        rows = [{"frame": 280, "players": [player]}]
        self.assertEqual(wrist_midpoints(rows, 9, 280), {0: (4, 8)})
        self.assertEqual(wrist_midpoints(rows, 8, 280), {})
        player["scores"][9] = 0.01
        self.assertEqual(wrist_midpoints(rows, 9, 280), {})
