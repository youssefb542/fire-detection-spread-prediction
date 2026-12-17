"""Records exchanged between Model 1 (detection) and Model 2 (spread).

A ``Detection`` is what is visible in one image at acquisition time (pixels).
An ``Observation`` adds where and when, plus how reliable the position is.
Both are observations, never model forecasts: spread outputs live elsewhere.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

GeoMethod = Literal["none", "camera_bearing", "map_pin", "orthophoto"]


@dataclass
class Detection:
    cls: str                       # "fire" or "smoke"
    confidence: float              # detector score, NOT a calibrated probability
    box_xyxy: tuple[float, float, float, float]   # pixels
    image_w: int
    image_h: int

    @property
    def x_centre_norm(self) -> float:
        return (self.box_xyxy[0] + self.box_xyxy[2]) / 2 / self.image_w

    @property
    def area_frac(self) -> float:
        x1, y1, x2, y2 = self.box_xyxy
        return max(0.0, (x2 - x1) * (y2 - y1)) / (self.image_w * self.image_h)


@dataclass
class Camera:
    camera_id: str
    lon: float
    lat: float
    heading_deg: float | None = None      # optical axis bearing (0 = north)
    hfov_deg: float = 60.0                 # horizontal field of view
    max_range_m: float = 5000.0            # farthest distance at which a fire can be seen/considered


@dataclass
class Observation:
    """One georeferenced, time-stamped detection event."""

    timestamp: str                          # ISO 8601, local time of image acquisition
    camera: Camera
    detections: list[Detection]
    model_version: str
    conf_threshold: float
    geo_method: GeoMethod = "camera_bearing"
    # Optional explicit position (map pin or orthophoto) and its uncertainty (1 sigma, metres).
    lon: float | None = None
    lat: float | None = None
    position_sigma_m: float | None = None
    # Scene context from the image (forest / vegetation segmentation), see detection/vegetation.py
    scene: dict | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def has_fire(self) -> bool:
        return any(d.cls == "fire" for d in self.detections)

    @property
    def max_confidence(self) -> float:
        return max((d.confidence for d in self.detections), default=0.0)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kind"] = "observation"
        return d
