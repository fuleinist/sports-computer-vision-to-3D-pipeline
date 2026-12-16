"""Fixed-camera, manually calibrated image-to-plane mapping."""

import cv2
import numpy as np


def transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(points, np.float64)[None], matrix)[0]


class Calibration:
    def __init__(
        self,
        reference: np.ndarray,
        pixels: np.ndarray,
        meters: np.ndarray,
        fit_count: int,
        tolerance_m: float,
        surface: np.ndarray | None = None,
    ):
        self.shape = reference.shape
        height, width = self.shape
        if fit_count < 6 or len(pixels) - fit_count < 2:
            raise ValueError("Need six fit landmarks and two independent checks")
        for points in (pixels, meters):
            if (
                points.shape != (len(pixels), 2)
                or not np.isfinite(points).all()
                or len(np.unique(points, axis=0)) != len(points)
            ):
                raise ValueError("Invalid or duplicated landmarks")
        if np.any(pixels < 0) or np.any(pixels >= (width, height)):
            raise ValueError("Landmark outside image")
        anchors = pixels[:fit_count]
        self.hull = cv2.convexHull(anchors.astype(np.float32))
        self.area = cv2.contourArea(self.hull)
        if self.area < 0.03 * height * width:
            raise ValueError("Fit landmarks must span the field view")
        # Optional operator-reviewed playing surface. The drift quorum still
        # depends on the actual fit landmarks, not the larger display region.
        if surface is not None:
            if (
                surface.ndim != 2
                or surface.shape[1] != 2
                or len(surface) < 3
                or not np.isfinite(surface).all()
                or np.any(surface < 0)
                or np.any(surface >= (width, height))
                or not cv2.isContourConvex(surface.astype(np.float32))
            ):
                raise ValueError("Expected an ordered convex surface inside the image")
            self.hull = surface.astype(np.float32).reshape(-1, 1, 2)
        fit, _ = cv2.findHomography(anchors, meters[:fit_count], method=0)
        if fit is None:
            raise ValueError("Degenerate calibration")
        matrix = np.asarray(fit, dtype=np.float64)
        if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
            raise ValueError("Degenerate calibration")
        region = np.vstack((anchors, self.hull[:, 0]))
        depths = region @ matrix[2, :2] + matrix[2, 2]
        if depths.min() * depths.max() <= 0:
            raise ValueError("Projective horizon crosses trusted region")
        self.matrix = matrix
        errors = np.linalg.norm(transform(pixels, matrix) - meters, axis=1)
        self.check_errors = errors[fit_count:]
        if not np.isfinite(errors).all() or errors.max() > tolerance_m:
            raise ValueError("Check landmark placement and field half")

        # Compare to the original reference, never to the previous frame:
        # slow pan must not accumulate unnoticed. Ignore textureless patches.
        self.patches = []
        for x, y in np.rint(pixels).astype(int).tolist():
            left, top = max(0, x - 16), max(0, y - 16)
            patch = reference[top : y + 16, left : x + 16]
            if patch.std() >= 5:
                self.patches.append((x, y, left, top, patch.copy()))
        self.valid = True
        if not self.check(reference):
            raise ValueError("Insufficient distinct field patches for drift checks")

    def check(self, gray: np.ndarray) -> bool:
        """Latch invalid on drift, a cut or loss of spatially distributed evidence."""
        if not self.valid or gray.shape != self.shape:
            self.valid = False
            return False
        stable = []
        for x, y, left, top, patch in self.patches:
            x0, y0 = max(0, left - 24), max(0, top - 24)
            h, w = patch.shape
            window = gray[y0 : top + h + 24, x0 : left + w + 24]
            matches = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(matches)
            if score >= 0.70 and np.hypot(x0 + u - left, y0 + v - top) <= 7:
                stable.append((x, y))
        self.valid = (
            len(stable) >= max(4, len(self.patches) // 2 + 1)
            and cv2.contourArea(cv2.convexHull(np.asarray(stable, np.float32)))
            >= 0.35 * self.area
        )
        return self.valid

    def project(self, point: np.ndarray) -> np.ndarray | None:
        if (
            not self.valid
            or cv2.pointPolygonTest(self.hull, tuple(point.tolist()), False) < 0
        ):
            return None
        return transform(point[None], self.matrix)[0]
