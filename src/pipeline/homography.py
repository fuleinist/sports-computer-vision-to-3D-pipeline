import cv2
import numpy as np
from scipy.signal import savgol_filter


class CourtHomography:
    """Projects 2D pixel coordinates onto the metric ground plane."""

    def __init__(self, src_pixels: list[list[float]], dst_meters: list[list[float]]):
        src = np.array(src_pixels, dtype=np.float32)
        dst = np.array(dst_meters, dtype=np.float32)
        self.matrix, _ = cv2.findHomography(src, dst, cv2.RANSAC)

    def pixel_to_court(self, x: float, y: float) -> tuple[float, float]:
        pt = np.array([[[x, y]]], dtype=np.float32)
        projected = cv2.perspectiveTransform(pt, self.matrix)[0][0]
        return float(projected[0]), float(projected[1])

    def draw_debug_overlay(
        self, frame: np.ndarray, court_corners_m: list[list[float]]
    ) -> np.ndarray:
        """Project metric court corners back to image space for visual verification."""
        inv_h = np.linalg.inv(self.matrix)
        pts = np.array([court_corners_m], dtype=np.float32)
        img_pts = cv2.perspectiveTransform(pts, inv_h)[0].astype(np.int32)
        overlay = frame.copy()
        cv2.polylines(overlay, [img_pts], isClosed=True, color=(0, 255, 0), thickness=3)
        return overlay


def smooth_trajectory(
    coords: np.ndarray, window: int = 7, polyorder: int = 2
) -> np.ndarray:
    """Apply Savitzky-Golay smoothing along the time axis."""
    if len(coords) < window:
        return coords
    return savgol_filter(coords, window_length=window, polyorder=polyorder, axis=0)
