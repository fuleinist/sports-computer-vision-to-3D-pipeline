from abc import ABC, abstractmethod


class SportAdapter(ABC):
    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def project_players(self, raw_frames: list[dict], homography) -> list[dict]:
        """Convert raw 2D tracked keypoints into metric 3D timeline frames."""
        pass
