"""Couple Model 1 (what is seen) with Model 2 (what may happen).

Principles taken from the project brief:
- observations and model outputs stay separate (different objects and files);
- if the detector is uncertain or the detection cannot be geolocated
  reliably, the spread model must NOT treat it as a precise fire-front.

How it is done here:
1. The observation is turned into a cloud of plausible fire positions
   (``position_samples``): along the camera line of sight when only the
   camera bearing is known, around a map pin / orthophoto position otherwise.
2. Model 2 is run from each plausible position and the maps are averaged:
   P(cell affected within h | a fire exists) = E_position[P_model].
3. The detector confidence is reported next to the map, never multiplied
   into it: YOLO scores are not calibrated probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .detection.schema import Observation
from .geo import Grid, destination
from .spread.landscape import Landscape
from .spread.model import SpreadModel


@dataclass
class SpreadEstimate:
    """A model output. Kept apart from the ``Observation`` it was derived from."""

    horizon_h: int
    probability: np.ndarray            # P(affected within horizon | fire exists), per cell
    n_position_samples: int
    position_sigma_m: float            # spread of the plausible positions (1 sigma, metres)
    status: str                        # "ok" | "low_confidence" | "not_localised"
    notes: list[str] = field(default_factory=list)
    kind: str = "model_output"


def line_of_sight_bearing(heading_deg: float, hfov_deg: float, x_centre_norm: float) -> float:
    """Bearing of a detection from the camera, assuming a pinhole camera and level horizon."""
    half = np.deg2rad(hfov_deg / 2)
    offset = np.rad2deg(np.arctan((2 * x_centre_norm - 1) * np.tan(half)))
    return float((heading_deg + offset) % 360)


def position_samples(obs: Observation, grid: Grid, land: Landscape | None = None, n: int = 32,
                     seed: int = 0, min_range_m: float = 300.0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Plausible fire positions (projected x, y) for an observation, and notes."""
    rng = np.random.default_rng(seed)
    notes: list[str] = []
    if obs.geo_method in ("map_pin", "orthophoto"):
        if obs.lon is None or obs.lat is None:
            raise ValueError("map_pin/orthophoto observations need lon/lat")
        sigma = obs.position_sigma_m or (25.0 if obs.geo_method == "orthophoto" else 150.0)
        x0, y0 = grid.lonlat_to_xy(obs.lon, obs.lat)
        xs, ys = x0 + rng.normal(0, sigma, n * 4), y0 + rng.normal(0, sigma, n * 4)
        notes.append(f"position from {obs.geo_method}, sigma {sigma:.0f} m")
    elif obs.geo_method == "camera_bearing":
        cam = obs.camera
        if cam.heading_deg is None:
            raise ValueError("camera_bearing needs the camera heading")
        dets = [d for d in obs.detections if d.cls == "fire"] or obs.detections
        best = max(dets, key=lambda d: d.confidence)
        bearing = line_of_sight_bearing(cam.heading_deg, cam.hfov_deg, best.x_centre_norm)
        # Angular uncertainty: half the box width in degrees, at least 2 deg; larger for smoke-only
        # (the base of a plume is not the fire front).
        box_w = (best.box_xyxy[2] - best.box_xyxy[0]) / best.image_w * cam.hfov_deg
        sig_ang = max(2.0, box_w / 2) * (1.0 if best.cls == "fire" else 2.0)
        cx, cy = grid.lonlat_to_xy(cam.lon, cam.lat)
        dist = rng.uniform(min_range_m, cam.max_range_m, n * 4)   # range is unknown from one camera
        ang = bearing + rng.normal(0, sig_ang, n * 4)
        xs, ys = destination(cx, cy, ang, dist)
        notes.append(f"line of sight {bearing:.0f} deg +/- {sig_ang:.1f} deg, range unknown "
                     f"({min_range_m:.0f}-{cam.max_range_m:.0f} m): position is NOT a precise fire front")
    else:
        return np.empty(0), np.empty(0), ["detection not geolocated: no spread estimate"]

    rows, cols = grid.xy_to_rc(xs, ys)
    ok = grid.inside(rows, cols)
    if land is not None:
        ok &= np.where(ok, land.fuel[np.clip(rows, 0, grid.n - 1), np.clip(cols, 0, grid.n - 1)] > 0.1, False)
    xs, ys = xs[ok][:n], ys[ok][:n]
    if len(xs) < n:
        notes.append(f"only {len(xs)} plausible positions fall on burnable cells of the study area")
    return xs, ys, notes


def seed_mask(grid: Grid, x: float, y: float, radius_m: float = 50.0) -> np.ndarray:
    r0, c0 = grid.xy_to_rc(x, y)
    rr, cc = np.ogrid[:grid.n, :grid.n]
    k = max(radius_m / grid.cell, 0.5)
    return (rr - r0) ** 2 + (cc - c0) ** 2 <= k ** 2


def estimate_spread(obs: Observation, land: Landscape, model: SpreadModel, weather: pd.DataFrame,
                    horizons=(1, 3, 6), n_samples: int = 24, conf_ok: float = 0.5, seed: int = 0) -> list[SpreadEstimate]:
    grid = land.grid
    xs, ys, notes = position_samples(obs, grid, land, n=n_samples, seed=seed)
    if obs.max_confidence < conf_ok:
        notes.append(f"detector confidence {obs.max_confidence:.2f} < {conf_ok}: needs human confirmation")
    if len(xs) == 0:
        return [SpreadEstimate(h, np.zeros(grid.shape), 0, float("nan"), "not_localised", notes) for h in horizons]
    sigma = float(np.sqrt((np.var(xs) + np.var(ys)) / 2))
    status = "ok" if obs.max_confidence >= conf_ok else "low_confidence"
    out = []
    for h in horizons:
        acc = np.zeros(grid.shape)
        for x, y in zip(xs, ys):
            acc += model.predict_map(land, seed_mask(grid, x, y), weather, t_min=0, horizon_h=h)
        out.append(SpreadEstimate(h, acc / len(xs), len(xs), sigma, status, list(notes)))
    return out


def simulate_from_observation(obs: Observation, land: Landscape, weather: pd.DataFrame, n_runs: int = 12,
                              hours: float = 6, seed: int = 0) -> list[np.ndarray]:
    """Arrival-time fields (minutes) of simulator runs started at plausible fire positions.

    Used for indicative fire-behaviour quantities (rate of spread, intensity,
    flame length), not for the spread probabilities, which come from Model 2.
    """
    from .config import DEFAULT_SPREAD
    from .spread.simulator import simulate

    xs, ys, _ = position_samples(obs, land.grid, land, n=n_runs, seed=seed)
    rng = np.random.default_rng(seed)
    out = []
    for x, y in zip(xs, ys):
        r, c = land.grid.xy_to_rc(x, y)
        out.append(simulate(land, weather, (int(r), int(c)), hours, DEFAULT_SPREAD, rng).arrival_min)
    return out
