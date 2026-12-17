import numpy as np
import pandas as pd
import pytest

from firewatch.config import DEFAULT_SPREAD, StudyArea
from firewatch.data.canopy import fallback_canopy_height, quadkey
from firewatch.detection.vegetation import ring_share, segment_exg
from firewatch.spread.behaviour import (byram_intensity, flame_height, flame_length, fuel_load,
                                        rate_of_spread)
from firewatch.spread.landscape import synthetic_landscape
from firewatch.spread.simulator import simulate


def test_quadkey_matches_meta_tile_of_the_study_area():
    assert quadkey(6.29, 43.32, 9) == "120223022"
    assert quadkey(0.0, 0.0, 1) == "3"


def test_canopy_fallback():
    h = fallback_canopy_height(np.array([[10, 20, 50]]))
    assert h.tolist() == [[12.0, 2.0, 0.0]]


def test_rate_of_spread_from_arrival_times():
    # front moving east at 0.5 m/s on 50 m cells: arrival = col * 50 / 0.5 seconds
    cols = np.tile(np.arange(20), (10, 1))
    arrival_min = cols * 50 / 0.5 / 60
    ros = rate_of_spread(arrival_min, 50.0)
    assert np.allclose(ros[2:-2, 2:-2], 0.5)


def test_byram_flame_length():
    i = byram_intensity(0.5, 2.0)                       # shrubland at 1.8 km/h
    assert i == pytest.approx(18000.0)
    assert flame_length(1000.0) == pytest.approx(0.0775 * 1000 ** 0.46)
    assert flame_height(4.0, 0.0) == pytest.approx(4.0)  # no wind: vertical flame
    assert flame_height(4.0, 10.0) < 4.0                # wind tilts the flame
    assert fuel_load(np.array([20, 80])).tolist() == [2.0, 0.0]


def test_simulator_follows_the_10_percent_rule():
    """Head-fire spread at 8 m/s within +/- 40 % of 0.1 x U10 (Cruz & Alexander 2019)."""
    land = synthetic_landscape(StudyArea(size_m=6000, cell_m=50))
    land.fuel[:] = 1.0; land.elevation[:] = 100; land.canopy_h[:] = 0
    t = pd.date_range("2021-08-16T12:00", periods=3, freq="h")
    w = pd.DataFrame({"temperature_2m": 32.0, "relative_humidity_2m": 25.0, "wind_speed_10m": 8.0,
                      "wind_direction_10m": 270.0, "precipitation": 0.0}, index=t)
    n = land.grid.n
    h = simulate(land, w, (n // 2, 15), hours=40 / 60, s=DEFAULT_SPREAD, rng=np.random.default_rng(0))
    cols = np.nonzero(h.state_at(40))[1]
    head_ms = (cols.max() - 15) * 50 / (40 * 60)
    assert 0.6 * 0.8 <= head_ms <= 1.4 * 0.8


def test_exg_vegetation_mask_and_ring():
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    img[:, :20] = (40, 160, 40)          # green left half
    img[:, 20:] = (150, 150, 150)        # grey right half
    mask = segment_exg(img)
    assert mask[:, :20].all() and not mask[:, 20:].any()
    assert ring_share(mask, (15, 15, 25, 25)) == pytest.approx(0.5, abs=0.1)
