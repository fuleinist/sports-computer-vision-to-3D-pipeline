import json
import unittest
from pathlib import Path

import cv2
import jsonschema
import numpy as np

from src.sports.american_football import AmericanFootballAdapter


class FixtureTest(unittest.TestCase):
    def test_motion_occlusion_drift_and_recalibration(self):
        adapter = AmericanFootballAdapter()
        schema = json.loads(Path("schemas/football_overlay.v1.json").read_text())

        def step(seq, xs, shift=0, calibrate=False):
            frame = np.full((320, 720, 3), (54, 94, 21), np.uint8)
            for x in (60, 660):
                for y in (12, 308):
                    cv2.rectangle(frame, (x+shift-5, y-5), (x+shift+5, y+5), (255, 255, 255), -1)
            for x in xs:
                cv2.circle(frame, (x, 120), 8, (255, 255, 0), -1)
            meta = {
                "session_id": "fixture", "epoch": 0, "seq": seq, "time_basis": "media",
                "source_time_us": 100_000 * seq, "fixture": True, "calibrate": calibrate,
                "width": 720, "height": 320,
            }
            record = adapter.step(meta, cv2.imencode(".jpg", frame)[1].tobytes())
            jsonschema.validate(record, schema)
            return record

        start = step(1, [180, 300], calibrate=True)
        left, right = sorted(start["players"], key=lambda p: p["x_m"])
        self.assertNotEqual(left["track_id"], right["track_id"])
        visible, = step(2, [186, 700])["players"]
        self.assertEqual(visible["track_id"], left["track_id"])
        self.assertAlmostEqual(visible["x_m"], 31 * 0.9144, delta=0.1)
        self.assertEqual(step(3, [])["players"], [])
        self.assertEqual(step(4, [192], shift=4)["reason"], "landmarks_lost")
        self.assertFalse(step(5, [198])["valid"])
        new = step(6, [204], calibrate=True)
        self.assertGreater(new["shot"], start["shot"])
        self.assertGreater(new["calibration_revision"], start["calibration_revision"])
        self.assertNotEqual(new["players"][0]["track_id"], left["track_id"])
