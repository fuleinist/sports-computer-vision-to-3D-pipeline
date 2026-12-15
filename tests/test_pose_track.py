import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import supervision as sv

from src.pipeline.pose_track import BodyPose, HumanDetector, PoseTracker
from src.pipeline.track_video import draw_tracks


def detections() -> sv.Detections:
    return sv.Detections(
        xyxy=np.array([[10, 10, 40, 90], [60, 10, 90, 90], [110, 10, 140, 90]]),
        confidence=np.array([0.7, 0.8, 0.9]),
    )


def fake_pose(frame: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Encode the corresponding box in each pose so swapped rows are observable.
    return np.repeat(boxes[:, None, :2], 17, axis=1), np.ones((len(boxes), 17))


class TrackingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.zeros((180, 320, 3), dtype=np.uint8)

    def test_filtered_and_reordered_ids_keep_box_score_and_pose(self) -> None:
        tracker = PoseTracker(lambda _: detections(), fake_pose, fps=30)
        reordered = detections()[[2, 0]]
        if not isinstance(reordered, sv.Detections):
            self.fail("Expected a detection subset")
        reordered.tracker_id = np.array([37, 2])
        with patch.object(
            tracker.tracker, "update_with_detections", return_value=reordered
        ):
            tracks = tracker.step(self.frame)
        self.assertEqual(
            [
                (t.track_id, t.confidence, t.bbox[0], t.keypoints_2d[0][0])
                for t in tracks
            ],
            [(37, 0.9, 110, 110), (2, 0.7, 10, 10)],
        )
        draw_tracks(self.frame, tracks)
        self.assertTrue(self.frame.any())

    def test_empty_frame_ages_real_tracker_without_fabricating_poses(self) -> None:
        detect = Mock(side_effect=[detections(), sv.Detections.empty(), detections()])
        pose = Mock(side_effect=fake_pose)
        tracker = PoseTracker(detect, pose, 30)
        before = tracker.step(self.frame)
        self.assertEqual(len(before), 3)
        self.assertEqual(tracker.step(self.frame), [])
        self.assertEqual(tracker.tracker.frame_id, 2)
        self.assertEqual(pose.call_count, 1)
        after = tracker.step(self.frame)
        self.assertEqual([t.track_id for t in before], [t.track_id for t in after])
        tracker.reset()
        self.assertEqual(tracker.tracker.frame_id, 0)
        self.assertEqual(len(tracker.tracker.tracked_tracks), 0)

    @patch("src.pipeline.pose_track.cpu_session")
    def test_detector_restores_source_pixels_and_filters_padding(
        self, session: Mock
    ) -> None:
        session.return_value.run.return_value = (
            np.array(
                [
                    [
                        [20, 40, 80, 390, 0.82],
                        [10, 400, 40, 450, 0.93],
                        [20, 30, 40, 60, 0.01],
                        [40, 50, 70, 90, 0.99],
                    ]
                ]
            ),
            np.array([[0, 0, 0, 1]]),
        )
        people = HumanDetector(Path("fake"), 1)(self.frame)
        np.testing.assert_allclose(people.xyxy, [[10, 20, 40, 180]])
        if people.confidence is None:
            self.fail("Missing detection scores")
        np.testing.assert_allclose(people.confidence, [0.82])

    @patch("src.pipeline.pose_track.cpu_session")
    def test_pose_decodes_batched_simcc_in_frame_coordinates(
        self, session: Mock
    ) -> None:
        sx = np.zeros((2, 17, 384))
        sy = np.zeros((2, 17, 512))
        sx[:, :, 192] = 0.9
        sy[:, :, 256] = 0.7
        sx[1, 0, 192] = 0
        sx[1, 0, 288] = 0.8
        session.return_value.run.return_value = (sx, sy)
        pose = BodyPose(Path("fake"), 1)
        points, scores = pose(
            self.frame, np.array([[10, 10, 40, 90], [80, 20, 176, 60]])
        )
        self.assertEqual(points.shape, (2, 17, 2))
        np.testing.assert_allclose(points[:, 0], [[25, 50], [158, 40]])
        np.testing.assert_allclose(scores, 0.7)
