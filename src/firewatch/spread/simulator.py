"""Stochastic cellular automaton used to generate fire progression histories.

We do not have open, time-stamped fire perimeters at 50 m and 1 h resolution
for French roadside fires, so the training examples come from simulated fires
on real (or synthetic) land cover, terrain and weather. The automaton follows
Alexandridis et al. (2008), "A cellular automata model for forest fire spread
prediction: the case of the wildfire that swept through Spetses Island":

    p_burn = p0 * fuel * (1 + b * canopy_height) * dryness * p_wind * p_slope

with p_wind = exp(c1 V) * exp(c2 V (cos(theta) - 1)) and
p_slope = exp(a * slope_angle) between neighbouring cells.

p0, c1 and c2 are recalibrated (see ``config.SpreadSettings``) so that the
head-fire rate of spread follows the 10 % wind speed rule of thumb of
Cruz & Alexander (2019) for dry fuels; they are not calibrated on observed
French fire perimeters.
A model trained on these histories learns to emulate this simulator, which is
the honest scope of the prototype (see README, "Limitations").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import SpreadSettings
from ..data.weather import dryness_factor
from ..geo import downwind_bearing
from .landscape import Landscape

UNBURNT, BURNING, BURNT = 0, 1, 2
# 8-neighbourhood offsets (drow, dcol) and their bearing from the burning cell to the neighbour.
OFFSETS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
OFFSET_BEARING = np.array([0, 45, 90, 135, 180, 225, 270, 315], dtype=float)
OFFSET_DIST = np.array([1, np.sqrt(2)] * 4)


@dataclass
class FireHistory:
    """Arrival time (minutes after ignition) of the fire in every cell; inf = never."""

    arrival_min: np.ndarray
    weather: pd.DataFrame
    ignition_rc: tuple[int, int]
    step_min: int

    def state_at(self, t_min: float) -> np.ndarray:
        """Boolean mask of cells reached by the fire at time t."""
        return self.arrival_min <= t_min

    def affected_between(self, t_min: float, horizon_min: float) -> np.ndarray:
        return (self.arrival_min > t_min) & (self.arrival_min <= t_min + horizon_min)


def _shift(a: np.ndarray, dr: int, dc: int, fill=0):
    """out[r, c] = a[r - dr, c - dc] (value of the neighbour located at -offset)."""
    out = np.full_like(a, fill)
    n0, n1 = a.shape
    rs = slice(max(dr, 0), n0 + min(dr, 0)); rs_src = slice(max(-dr, 0), n0 + min(-dr, 0))
    cs = slice(max(dc, 0), n1 + min(dc, 0)); cs_src = slice(max(-dc, 0), n1 + min(-dc, 0))
    out[rs, cs] = a[rs_src, cs_src]
    return out


def ignition_probability_kernel(land: Landscape, wind_speed: float, wind_from_deg: float,
                                dryness: float, s: SpreadSettings) -> np.ndarray:
    """p_burn for each of the 8 directions and each target cell: shape (8, n, n).

    Entry k is the probability that a cell is ignited by its neighbour located
    at -OFFSETS[k] (i.e. the fire moved along OFFSET_BEARING[k]).
    """
    downwind = float(downwind_bearing(wind_from_deg))
    theta = np.deg2rad(OFFSET_BEARING - downwind)
    p_wind = np.exp(s.wind_c1 * wind_speed) * np.exp(s.wind_c2 * wind_speed * (np.cos(theta) - 1))
    out = np.empty((8,) + land.fuel.shape)
    for k, (dr, dc) in enumerate(OFFSETS):
        z_src = _shift(land.elevation, dr, dc, fill=np.nan)
        rise = (land.elevation - z_src) / (land.grid.cell * OFFSET_DIST[k])
        slope_deg = np.nan_to_num(np.rad2deg(np.arctan(rise)))
        p_slope = np.exp(s.slope_a * slope_deg)
        canopy = 1.0 + s.canopy_b * np.clip(land.canopy_h, 0, 25)
        out[k] = s.p0 * land.fuel * canopy * dryness * p_wind[k] * p_slope
    return np.clip(out, 0.0, 1.0)


def simulate(land: Landscape, weather: pd.DataFrame, ignition_rc: tuple[int, int], hours: float,
             s: SpreadSettings, rng: np.random.Generator, ignition_radius: int = 1) -> FireHistory:
    """Run the automaton for ``hours`` using hourly ``weather`` (first row = ignition hour)."""
    n = land.grid.n
    state = np.zeros((n, n), dtype=np.int8)
    burn_left = np.zeros((n, n), dtype=np.int16)
    arrival = np.full((n, n), np.inf)
    r0, c0 = ignition_rc
    rr, cc = np.ogrid[:n, :n]
    seed_mask = ((rr - r0) ** 2 + (cc - c0) ** 2 <= ignition_radius ** 2) & (land.fuel > 0)
    if not seed_mask.any():
        seed_mask[r0, c0] = True
    state[seed_mask] = BURNING
    burn_left[seed_mask] = s.burn_steps
    arrival[seed_mask] = 0.0

    n_steps = int(round(hours * 60 / s.step_min))
    kernel, kernel_hour = None, None
    for step in range(1, n_steps + 1):
        t = step * s.step_min
        hour = min(int(((step - 1) * s.step_min) // 60), len(weather) - 1)
        if hour != kernel_hour:
            w = weather.iloc[hour]
            dry = float(dryness_factor(w.temperature_2m, w.relative_humidity_2m, w.precipitation))
            kernel = ignition_probability_kernel(land, float(w.wind_speed_10m), float(w.wind_direction_10m), dry, s)
            kernel_hour = hour
        burning = state == BURNING
        if not burning.any():
            break
        p_not = np.ones((n, n))
        for k, (dr, dc) in enumerate(OFFSETS):
            src = _shift(burning, dr, dc, fill=False)
            p_not *= np.where(src, 1.0 - kernel[k], 1.0)
        new = (state == UNBURNT) & (rng.random((n, n)) < 1.0 - p_not)
        burn_left[burning] -= 1
        state[burning & (burn_left <= 0)] = BURNT
        state[new] = BURNING
        burn_left[new] = s.burn_steps
        arrival[new] = t
    return FireHistory(arrival_min=arrival, weather=weather, ignition_rc=(r0, c0), step_min=s.step_min)


def random_ignition(land: Landscape, rng: np.random.Generator, margin: int = 15) -> tuple[int, int]:
    """Random flammable cell, away from the edges; biased towards roads (most ignitions are human)."""
    n = land.grid.n
    inner = np.zeros((n, n), dtype=bool)
    inner[margin:n - margin, margin:n - margin] = True
    cand = inner & (land.fuel >= 0.4)
    if not cand.any():
        cand = inner
    w = cand * (1.0 + 3.0 * np.exp(-land.road_dist / 300.0))
    idx = rng.choice(n * n, p=(w / w.sum()).ravel())
    return divmod(int(idx), n)
