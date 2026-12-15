"""NFL ground plane. Origin: end A, far sideline. +X toward B, +Y toward camera."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

YARD = 0.9144


@dataclass(frozen=True)
class Field:
    length: float
    width: float
    end_zone: float
    step: float
    hash_inset: float

    def contains(self, point: np.ndarray) -> bool:
        x, y = point
        return bool(0 <= x <= self.length and 0 <= y <= self.width)

    def lines(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        lines = [
            ((0.0, y), (self.length, y))
            for y in (0.0, self.hash_inset, self.width - self.hash_inset, self.width)
        ]
        count = round((self.length - 2 * self.end_zone) / self.step)
        for i in range(count + 1):
            x = self.end_zone + i * self.step
            lines.append(((x, 0.0), (x, self.width)))
        return lines


def nfl() -> Field:
    root = Path(__file__).resolve().parents[2]
    config = root / "configs/sports/american_football/nfl.yaml"
    values = yaml.safe_load(config.read_text())
    return Field(
        length=values["length_yd"] * YARD,
        width=values["width_yd"] * YARD,
        end_zone=values["end_zone_yd"] * YARD,
        step=values["yard_line_step_yd"] * YARD,
        hash_inset=values["hash_inset_yd"] * YARD,
    )
