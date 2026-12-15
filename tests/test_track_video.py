import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import supervision as sv

from src.pipeline.track_video import run


class ClipTest(unittest.TestCase):
    def test_seek_keeps_source_clock_and_empty_frames(self) -> None:
        frame = np.zeros((32, 64, 3), dtype=np.uint8)
        output = MagicMock(spec=Path)
        with (
            patch("src.pipeline.track_video.cv2.VideoCapture") as capture,
            patch("src.pipeline.track_video.cv2.VideoWriter") as writer,
            patch("src.pipeline.track_video.HumanDetector") as detector,
            patch("src.pipeline.track_video.BodyPose") as pose,
        ):
            source = capture.return_value
            source.get.side_effect = [25, 4000, 4040]
            source.read.side_effect = [(True, frame), (True, frame), (False, None)]
            detector.return_value.return_value = sv.Detections.empty()
            summary = run(Path("local.mp4"), output, Path("det"), Path("pose"), 100, 1)
            source.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 100)
            source.release.assert_called_once()
            writer.return_value.release.assert_called_once()
            self.assertEqual(writer.return_value.write.call_count, 2)
            self.assertEqual(summary["frames"], 2)
            self.assertEqual(summary["observations"], 0)
            pose.return_value.assert_not_called()
            timeline = (output / "tracks.jsonl").open("w").__enter__.return_value
            rows = [json.loads(call.args[0]) for call in timeline.write.call_args_list]
            self.assertEqual([r["frame"] for r in rows], [100, 101])
            self.assertEqual([r["source_time_us"] for r in rows], [4000000, 4040000])

    def test_bad_input_stops_before_loading_models(self) -> None:
        with patch("src.pipeline.track_video.cv2.VideoCapture") as capture:
            capture.return_value.isOpened.return_value = False
            with self.assertRaisesRegex(ValueError, "Cannot open video"):
                run(Path("bad"), Path("unused"), Path("det"), Path("pose"), 0, 1)
            capture.return_value.release.assert_called_once()
