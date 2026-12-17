import json
import unittest
from pathlib import Path

import numpy as np

from src.pipeline.ball_report import Shot, draw_trail
from src.pipeline.football_ball import Sample


class ReportTest(unittest.TestCase):
    def test_marked_centers_use_local_time(self):
        path = Path(__file__).parents[1] / "configs/football-ball.json"
        shots = [Shot(**row) for row in json.loads(path.read_text())]
        self.assertEqual(shots[0].labels()[60], (844, 339))
        for shot in shots:
            self.assertTrue(all(0 <= i < shot.stop - shot.start for i in shot.labels()))

    def test_dashes_on_both_sides_of_estimate_and_no_bridge_across_loss(self):
        frame = np.zeros((40, 170, 3), np.uint8)
        track = {
            0: Sample((5, 20)),
            1: Sample((35, 20)),
            2: Sample((65, 20), "interpolated"),
            3: Sample((95, 20)),
            5: Sample((145, 20), "wrist"),
        }
        draw_trail(frame, track, 5)
        self.assertTrue(frame[20, 8:32, 1:].all())
        for start in (35, 65):
            segment = frame[20, start : start + 30, 1]
            self.assertTrue(segment.any())
            self.assertFalse(segment.all())
        self.assertFalse(frame[20, 105:130].any())
