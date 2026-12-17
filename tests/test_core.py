import numpy as np
import pandas as pd
import pytest

from firewatch.config import SpreadSettings, StudyArea
from firewatch.coupling import estimate_spread, line_of_sight_bearing, position_samples
from firewatch.data.dfire import image_category, parse_yolo_label
from firewatch.data.landcover import fuel_proxy, worldcover_tile
from firewatch.data.terrain import slope_aspect
from firewatch.data.weather import angstrom_index, angstrom_label, synthetic_weather
from firewatch.detection.schema import Camera, Detection, Observation
from firewatch.geo import Grid, bearing_deg, downwind_bearing, wind_to_uv
from firewatch.spread.dataset import build_table
from firewatch.spread.features import FEATURES, cell_features
from firewatch.spread.landscape import synthetic_landscape
from firewatch.spread.model import train_and_evaluate
from firewatch.spread.simulator import simulate

SMALL = StudyArea(size_m=3000, cell_m=50)


@pytest.fixture(scope="module")
def land():
    return synthetic_landscape(SMALL, seed=0)


def flat_land(land, fuel=0.9):
    land.fuel[:] = fuel
    land.elevation[:] = 100.0
    land.slope[:] = 0.0
    land.upslope[:] = 0.0
    return land


# --- geometry and weather -----------------------------------------------------

def test_wind_from_north_blows_south():
    u, v = wind_to_uv(10.0, 0.0)
    assert abs(u) < 1e-9 and v == pytest.approx(-10.0)
    assert downwind_bearing(0.0) == 180.0
    assert downwind_bearing(270.0) == 90.0


def test_bearing_of_displacement():
    assert bearing_deg(1, 0) == pytest.approx(90)
    assert bearing_deg(0, -1) == pytest.approx(180)


def test_grid_roundtrip():
    g = Grid.from_area(SMALL)
    r, c = g.lonlat_to_rc(SMALL.lon, SMALL.lat)
    assert abs(int(r) - g.n // 2) <= 1 and abs(int(c) - g.n // 2) <= 1
    x, y = g.rc_to_xy(5, 7)
    assert tuple(map(int, g.xy_to_rc(x, y))) == (5, 7)


def test_angstrom():
    assert angstrom_index(27, 40) == pytest.approx(2.0)
    assert angstrom_label(1.5) == "very favourable to fire"
    assert angstrom_label(4.5) == "unlikely"


def test_slope_points_uphill_east():
    z = np.tile(np.arange(10) * 5.0, (10, 1))          # rises towards the east (columns)
    slope, up = slope_aspect(z, 50.0)
    assert np.allclose(up[2:-2, 2:-2], 90)
    assert np.allclose(slope[2:-2, 2:-2], np.rad2deg(np.arctan(0.1)))


def test_worldcover_tile_and_fuel():
    assert worldcover_tile(6.29, 43.32) == "N42E006"
    assert worldcover_tile(-1.5, 47.2) == "N45W003"
    assert fuel_proxy(np.array([[20, 80]])).tolist() == [[1.0, 0.0]]


def test_yolo_label_parsing():
    assert parse_yolo_label("0 0.5 0.5 0.2 0.4\n1 0.1 0.1 0.1 0.1\n") == [(0, 0.5, 0.5, 0.2, 0.4), (1, 0.1, 0.1, 0.1, 0.1)]
    assert image_category("") == "none"
    assert image_category("1 0.5 0.5 0.1 0.1") == "fire"
    assert image_category("0 .5 .5 .1 .1\n1 .5 .5 .1 .1") == "both"


# --- simulator ------------------------------------------------------------------

def test_fire_spreads_downwind(land):
    land = flat_land(land)
    s = SpreadSettings()
    w = synthetic_weather("2021-08-16T12:00", 6)
    w["wind_direction_10m"] = 270.0                      # from the west -> pushed east
    w["wind_speed_10m"] = 10.0
    n = land.grid.n
    hist = simulate(land, w, (n // 2, n // 2), hours=2, s=s, rng=np.random.default_rng(1))
    rows, cols = np.nonzero(hist.state_at(120))
    assert cols.mean() > n // 2 + 2                     # burned area shifted east
    assert hist.state_at(120).sum() > hist.state_at(30).sum()


def test_no_fuel_no_spread(land):
    land = flat_land(land, fuel=0.0)
    w = synthetic_weather("2021-08-16T12:00", 3)
    hist = simulate(land, w, (10, 10), hours=1, s=SpreadSettings(), rng=np.random.default_rng(0))
    assert hist.state_at(60).sum() <= 1


def test_features_have_no_future_information(land):
    land = flat_land(land)
    burned = np.zeros(land.grid.shape, dtype=bool)
    burned[30, 30] = True
    w = synthetic_weather("2021-08-16T12:00", 8)
    X = cell_features(land, burned, w, 0, 3)
    assert list(X.columns) == FEATURES
    assert len(X) == burned.size - 1
    assert X.dist_front_m.min() == pytest.approx(50.0)


# --- model and coupling ---------------------------------------------------------

@pytest.fixture(scope="module")
def trained(land):
    land = flat_land(land)
    fast = SpreadSettings(n_fires=12, samples_per_time=150, step_min=2, burn_steps=30, p0=0.02)
    table = build_table(land, fast, verbose=False)
    model, report, _ = train_and_evaluate(table)
    return land, model, report


def test_model_beats_chance(trained):
    _, _, report = trained
    assert report["all"]["model"]["roc_auc"] > 0.8
    assert report["n_fires_test"] >= 1


def test_line_of_sight():
    assert line_of_sight_bearing(90, 60, 0.5) == pytest.approx(90)
    assert line_of_sight_bearing(90, 60, 1.0) == pytest.approx(120)
    assert line_of_sight_bearing(10, 60, 0.0) == pytest.approx(340)


def _obs(geo_method="camera_bearing", conf=0.9, **kw):
    cam = Camera("c1", lon=SMALL.lon - 0.01, lat=SMALL.lat, heading_deg=90, hfov_deg=60, max_range_m=1500)
    det = Detection("fire", conf, (600, 300, 680, 360), 1280, 720)
    return Observation("2021-08-16T12:00", cam, [det], "test", 0.25, geo_method=geo_method, **kw)


def test_bearing_only_position_is_spread_along_the_ray(land):
    xs, ys, notes = position_samples(_obs(), land.grid, None, n=40)
    assert len(xs) > 10
    assert np.std(xs) > 3 * np.std(ys)                 # elongated along the east-pointing ray
    assert any("NOT a precise fire front" in n for n in notes)


def test_uncertain_positions_give_smoother_maps(trained):
    land, model, _ = trained
    w = synthetic_weather("2021-08-16T12:00", 8)
    pin = _obs("map_pin", lon=SMALL.lon, lat=SMALL.lat, position_sigma_m=10)
    ray = _obs("camera_bearing")
    e_pin = estimate_spread(pin, land, model, w, horizons=(3,), n_samples=8)[0]
    e_ray = estimate_spread(ray, land, model, w, horizons=(3,), n_samples=8)[0]
    assert e_pin.status == "ok" and e_pin.kind == "model_output"
    assert e_ray.position_sigma_m > e_pin.position_sigma_m
    assert e_ray.probability.max() <= e_pin.probability.max() + 1e-9


def test_not_localised_and_low_confidence(trained):
    land, model, _ = trained
    w = synthetic_weather("2021-08-16T12:00", 8)
    e = estimate_spread(_obs("none"), land, model, w, horizons=(1,))[0]
    assert e.status == "not_localised" and e.probability.sum() == 0
    e = estimate_spread(_obs("map_pin", conf=0.3, lon=SMALL.lon, lat=SMALL.lat), land, model, w,
                        horizons=(1,), n_samples=4)[0]
    assert e.status == "low_confidence"
