from src.sports.base import SportAdapter

# COCO keypoint indices for ankles
LEFT_ANKLE = 15
RIGHT_ANKLE = 16


class VolleyballAdapter(SportAdapter):
    def project_players(self, raw_frames: list[dict], homography) -> list[dict]:
        timeline_frames = []

        for frame_data in raw_frames:
            projected_players = []
            for p in frame_data["players"]:
                kpts = p["keypoints_2d"]
                ankle_x = (kpts[LEFT_ANKLE][0] + kpts[RIGHT_ANKLE][0]) / 2.0
                ankle_y = (kpts[LEFT_ANKLE][1] + kpts[RIGHT_ANKLE][1]) / 2.0

                court_x, court_y = homography.pixel_to_court(ankle_x, ankle_y)

                projected_players.append(
                    {
                        "track_id": p["track_id"],
                        "root_pos": [round(court_x, 3), round(court_y, 3), 0.0],
                        "keypoints_2d": kpts,
                    }
                )

            timeline_frames.append(
                {
                    "frame": frame_data["frame"],
                    "ball": None,
                    "players": projected_players,
                }
            )

        return timeline_frames
