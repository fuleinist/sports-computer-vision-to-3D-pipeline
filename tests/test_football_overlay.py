import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src.pipeline.football_overlay import calibrate, positions, run
from src.pipeline.homography import Calibration
from src.sports.american_football import YARD, nfl


def person(identity: int, x: float, score: float = 0.8) -> dict:
    return {
        "track_id": identity,
        "confidence": 0.9,
        "keypoints_2d": [[0, 0]] * 15 + [[x - 4, 120], [x + 4, 120]],
        "scores": [0.9] * 16 + [score],
    }


class FieldTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gray = np.random.default_rng(42).integers(0, 256, (240, 320), np.uint8)
        self.field = nfl()
        self.fit = [
            [40, 40, 10, 5],
            [160, 40, 25, 5],
            [280, 40, 40, 5],
            [40, 200, 10, 25],
            [160, 200, 25, 25],
            [280, 200, 40, 25],
        ]
        self.check: list[list[float]] = [[80, 120, 15, 15], [240, 120, 35, 15]]
        self.spec = {"fit": self.fit, "check": self.check}
        self.camera = calibrate(self.gray, self.spec, self.field)

    def test_metric_coordinates_ids_filters_and_order(self) -> None:
        tracks = [
            person(1, 160),
            person(2, 200),
            person(3, 20),
            person(4, 90, 0.49),
            person(5, 100),
            person(6, 130, float("nan")),
            {**person(7, 120), "confidence": 0.25},
        ]
        for order in (tracks, tracks[::-1]):
            dots = {
                p["track_id"]: p for p in positions(order, self.camera, self.field, {5})
            }
            self.assertEqual(set(dots), {1, 2})
            self.assertAlmostEqual(dots[1]["x_m"], 25 * YARD, places=5)
            self.assertAlmostEqual(dots[2]["x_m"], 30 * YARD, places=5)
            self.assertAlmostEqual(dots[2]["y_m"], 15 * YARD, places=5)
            self.assertEqual(dots[1]["confidence"], 0.8)
        self.assertFalse(self.field.contains(np.array([121 * YARD, 1])))
        self.assertFalse(self.field.contains(np.array([1, 54 * YARD])))

    def test_holdouts_do_not_influence_fit(self) -> None:
        self.check[0][2] += 0.5
        camera = calibrate(self.gray, self.spec, self.field)
        np.testing.assert_allclose(camera.matrix, self.camera.matrix)
        self.assertAlmostEqual(camera.check_errors[0] / YARD, 0.5, places=5)

    def test_reject_bad_landmarks(self) -> None:
        for checks in (
            self.check[:1],
            self.fit[:2],
            [[80, 120, 105, 15], self.check[1]],
        ):
            with self.assertRaises(ValueError):
                calibrate(self.gray, {"fit": self.fit, "check": checks}, self.field)
        self.fit[0][2] = 110
        with self.assertRaises(ValueError):
            calibrate(self.gray, self.spec, self.field)
        for i, row in enumerate(self.fit):
            row[:2] = [20 + 30 * i, 80]
        with self.assertRaises(ValueError):
            calibrate(self.gray, self.spec, self.field)

    def test_drift_is_relative_to_reference_and_latched(self) -> None:
        for dx in [2, 4, 6]:
            self.assertTrue(self.camera.check(np.roll(self.gray, dx, axis=1)))
        self.assertFalse(self.camera.check(np.roll(self.gray, 8, axis=1)))
        self.assertFalse(self.camera.check(self.gray))
        self.assertEqual(
            positions([person(1, 160)], self.camera, self.field, set()), []
        )

    def test_plane_mapping_has_no_football_dimensions_built_in(self) -> None:
        pixels = np.asarray(self.fit + self.check, float)[:, :2]
        court = (pixels - [40, 40]) * [18 / 240, 9 / 160]
        camera = Calibration(self.gray, pixels, court, 6, 0.1)
        point = camera.project(np.array([160, 120]))
        if point is None:
            self.fail("Court center should be inside the trusted area")
        np.testing.assert_allclose(point, [9, 4.5], atol=1e-5)

    def test_cut_clears_dots_even_if_original_view_returns(self) -> None:
        config = MagicMock(spec=Path)
        config.read_text.return_value = json.dumps(
            {
                "session": "fixture",
                "shot": "first",
                "size": [320, 240],
                "revisions": [{"frame": i, **self.spec} for i in (0, 3)],
            }
        )
        tracks = MagicMock(spec=Path)
        tracks.open.return_value.__enter__.return_value = [
            json.dumps(
                {"frame": i, "source_time_us": i * 40000, "players": [person(1, 160)]}
            )
            for i in range(4)
        ]
        output = MagicMock(spec=Path)
        stream = (
            output / "football_overlay.jsonl"
        ).open.return_value.__enter__.return_value
        with (
            patch("src.pipeline.football_overlay.cv2.VideoCapture") as capture,
            patch("src.pipeline.football_overlay.cv2.VideoWriter") as writer,
        ):
            capture.return_value.get.side_effect = [25, 0, 40, 80, 120]
            capture.return_value.read.side_effect = [
                (True, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
                for gray in [self.gray, np.zeros_like(self.gray), self.gray, self.gray]
            ]
            run(Path("fixture.mp4"), tracks, config, output)
        rows = [json.loads(call.args[0]) for call in stream.write.call_args_list]
        self.assertEqual([r["source_time_us"] for r in rows], [0, 40000, 80000, 120000])
        self.assertEqual([r["valid"] for r in rows], [True, False, False, True])
        self.assertEqual([len(r["players"]) for r in rows], [1, 0, 0, 1])
        self.assertEqual(rows[1]["reason"], "recalibration_required")
        self.assertEqual(rows[3]["calibration_revision"], 3)
        self.assertEqual(writer.return_value.write.call_count, 4)
