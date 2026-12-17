"""Build the supervised table: one row per (fire, time t, cell, horizon).

Target: does the cell, unaffected at time t, become affected during (t, t + h]?
Rows keep a ``fire_id`` so that train/test splits are made by fire (no cell of
a test fire is ever seen in training: no spatial or temporal leakage).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import HORIZONS_H, SpreadSettings
from ..data.weather import random_weather
from .features import cell_features
from .landscape import Landscape
from .simulator import random_ignition, simulate

OBS_TIMES_MIN = (30, 60, 120, 180)   # observation times after ignition


def sample_cells(burned: np.ndarray, affected_any: np.ndarray, n: int, rng: np.random.Generator,
                 near_m: float, cell_m: float, dist: np.ndarray):
    """Sample unaffected cells: all future-affected ones (up to n/2) plus near and far negatives."""
    cand = ~burned
    pos = np.flatnonzero(cand & affected_any)
    near = np.flatnonzero(cand & ~affected_any & (dist * cell_m <= near_m))
    far = np.flatnonzero(cand & ~affected_any & (dist * cell_m > near_m))
    take = lambda a, k: rng.choice(a, size=min(len(a), k), replace=False) if len(a) else a
    idx = np.concatenate([take(pos, n // 2), take(near, n // 3), take(far, n - n // 2 - n // 3)])
    return np.unravel_index(idx.astype(int), burned.shape)


def build_table(land: Landscape, s: SpreadSettings, horizons=HORIZONS_H, weather_fn=None,
                verbose: bool = True) -> pd.DataFrame:
    from scipy.ndimage import distance_transform_edt

    rng = np.random.default_rng(s.seed)
    max_h = max(horizons)
    frames = []
    for fire_id in range(s.n_fires):
        weather = weather_fn(rng) if weather_fn else random_weather(rng, hours=max(OBS_TIMES_MIN) // 60 + max_h + 2)
        ign = random_ignition(land, rng)
        hist = simulate(land, weather, ign, hours=max(OBS_TIMES_MIN) / 60 + max_h, s=s, rng=rng)
        for t in OBS_TIMES_MIN:
            burned = hist.state_at(t)
            if burned.sum() < 2:
                continue
            dist = distance_transform_edt(~burned)
            future_any = hist.affected_between(t, max_h * 60)
            rows, cols = sample_cells(burned, future_any, s.samples_per_time, rng,
                                      near_m=2000, cell_m=land.grid.cell, dist=dist)
            for h in horizons:
                X = cell_features(land, burned, weather, t, h, rows, cols)
                X["target"] = hist.affected_between(t, h * 60)[rows, cols].astype(int)
                X["fire_id"], X["t_min"] = fire_id, t
                frames.append(X)
        if verbose and (fire_id + 1) % 10 == 0:
            print(f"  simulated {fire_id + 1}/{s.n_fires} fires")
    return pd.concat(frames, ignore_index=True)
