"""Command line entry point.

    python -m firewatch.cli detector-data      # download the D-Fire subset
    python -m firewatch.cli train-detector     # fine-tune YOLO11n, evaluate on test
    python -m firewatch.cli detect IMAGE       # run Model 1 on an image (fire/smoke boxes + forest mask)
    python -m firewatch.cli train-spread       # simulate fires, train and evaluate Model 2
    python -m firewatch.cli demo               # Model 1 + Model 2 on the Gonfaron case study
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .config import DATA_DIR, DEFAULT_AREA, DEFAULT_SPREAD, OUTPUT_DIR

SPREAD_MODEL_PATH = OUTPUT_DIR / "spread_model.pkl"
DETECTOR_PATH = OUTPUT_DIR / "fire_smoke_model.pt"


def cmd_detector_data(a):
    from .data.dfire import build_dataset

    print(build_dataset(n_images=a.n_images))


def cmd_train_detector(a):
    from .data.dfire import build_dataset
    from .detection.train import evaluate, train

    data_yaml = build_dataset(n_images=a.n_images)
    weights = train(data_yaml, epochs=a.epochs, imgsz=a.imgsz)
    print("weights:", weights)
    print(json.dumps(evaluate(weights, data_yaml, "test", imgsz=a.imgsz), indent=2))


def cmd_detect(a):
    from .detection.detect import detect, save_annotated

    dets = detect(Path(a.weights), a.image, conf=a.conf)
    for d in dets:
        print(d)
    print("annotated:", save_annotated(Path(a.weights), a.image, OUTPUT_DIR / "detections" / Path(a.image).name, a.conf))
    veg = _scene(a.image, dets, OUTPUT_DIR / "detections" / f"{Path(a.image).stem}_vegetation.png")
    print("vegetation:", veg)


def _scene(image, dets, overlay_path: Path | None = None) -> dict:
    """Forest / vegetation segmentation of the image (step 4: fire, smoke AND forest)."""
    from .detection.vegetation import analyse_vegetation, save_overlay

    fire_boxes = [d.box_xyxy for d in dets if d.cls == "fire"]
    res = analyse_vegetation(image, fire_boxes, keep_mask=overlay_path is not None)
    if overlay_path is not None:
        save_overlay(image, res, overlay_path, [(d.cls, d.confidence, d.box_xyxy) for d in dets])
    return res.to_dict()


def _landscape(offline: bool):
    from .spread.landscape import build_landscape

    land = build_landscape(DEFAULT_AREA, online=not offline)
    print("landscape sources:", land.sources)
    return land


def cmd_train_spread(a):
    import numpy as np

    from .spread.dataset import build_table
    from .spread.model import train_and_evaluate
    from .spread.simulator import random_ignition, simulate
    from .data.weather import random_weather
    from . import viz

    land = _landscape(a.offline)
    s = replace(DEFAULT_SPREAD, n_fires=a.n_fires)
    viz.plot_landscape(land, OUTPUT_DIR / "figures" / "landscape.png")
    viz.plot_canopy(land, OUTPUT_DIR / "figures" / "canopy_height.png")
    rng = np.random.default_rng(123)
    hist = simulate(land, random_weather(rng, hours=8), random_ignition(land, rng), 6, s, rng)
    viz.plot_history(land, hist.arrival_min, OUTPUT_DIR / "figures" / "simulated_fire_example.png",
                     "example simulated fire (6 h)")
    print(f"building the training table from {s.n_fires} simulated fires ...")
    table = build_table(land, s)
    print(f"{len(table)} rows, positive rate {table.target.mean():.3f}")
    model, report, (test, p) = train_and_evaluate(table, report_path=OUTPUT_DIR / "spread_metrics.json")
    viz.plot_reliability(test.target.to_numpy(), p, OUTPUT_DIR / "figures" / "spread_reliability.png")
    model.save(SPREAD_MODEL_PATH)
    print(json.dumps({k: v for k, v in report.items() if k != "feature_importance"}, indent=2))
    print("feature importance (AUC drop):", report["feature_importance"])


def _case_weather(offline: bool, hours: int = 8):
    import pandas as pd

    from .data.weather import era5_point, synthetic_weather

    start = pd.Timestamp(DEFAULT_AREA.event_start)
    if not offline:
        try:
            df = era5_point(DEFAULT_AREA.lat, DEFAULT_AREA.lon, start.strftime("%Y-%m-%d"),
                            (start + pd.Timedelta(hours=hours)).strftime("%Y-%m-%d"),
                            DEFAULT_AREA.timezone, cache_dir=DATA_DIR / "weather")
            return df.loc[start:].iloc[:hours], "ERA5 via Open-Meteo"
        except Exception as exc:
            print(f"[weather] ERA5 request failed ({exc.__class__.__name__}), using synthetic weather")
    return synthetic_weather(DEFAULT_AREA.event_start, hours), "synthetic (offline)"


def cmd_demo(a):
    from . import viz
    from .coupling import estimate_spread
    from .detection.schema import Camera, Detection, Observation
    from .report import text_report
    from .spread.model import SpreadModel

    if not SPREAD_MODEL_PATH.exists():
        raise SystemExit("Train Model 2 first: python -m firewatch.cli train-spread")
    model = SpreadModel.load(SPREAD_MODEL_PATH)
    land = _landscape(a.offline)
    weather, wsource = _case_weather(a.offline)

    # Hypothetical roadside camera on the A57 near Gonfaron (NOT a real camera position).
    cam = Camera("A57-demo-cam", lon=6.262, lat=43.305, heading_deg=60.0, hfov_deg=60.0, max_range_m=3000.0)
    if a.image and Path(a.weights).exists():
        from .detection.detect import detect

        dets = detect(Path(a.weights), a.image, conf=a.conf)
        version = Path(a.weights).name
    else:
        dets = [Detection("fire", 0.81, (520, 300, 600, 360), 1280, 720),
                Detection("smoke", 0.74, (470, 120, 680, 310), 1280, 720)]
        version = "EXAMPLE detection, not a real model output"
    out = OUTPUT_DIR / "demo"
    out.mkdir(parents=True, exist_ok=True)
    scene = _scene(a.image, dets, out / "scene_vegetation.png") if a.image else None
    obs = Observation(timestamp=DEFAULT_AREA.event_start, camera=cam, detections=dets, model_version=version,
                      conf_threshold=a.conf, geo_method=a.geo_method,
                      lon=a.pin_lon, lat=a.pin_lat, position_sigma_m=a.pin_sigma, scene=scene)
    estimates = estimate_spread(obs, land, model, weather, n_samples=a.samples)

    # Fire behaviour (rate of spread, Byram intensity, flame length/height) from a simulator ensemble
    # started at the same plausible positions, with the case-study weather.
    from .coupling import simulate_from_observation
    from .spread.behaviour import behaviour_summary, flame_length_map

    arrivals = simulate_from_observation(obs, land, weather, n_runs=a.behaviour_runs, hours=6)
    wind0 = float(weather.iloc[0].wind_speed_10m)
    behaviour = {h: behaviour_summary(arrivals, land.landcover, land.canopy_h, land.grid.cell, wind0, h * 60)
                 for h in (1, 3, 6)} if arrivals else None
    text = text_report(obs, weather, estimates, land.grid.cell, wsource, behaviour, land.sources)
    print(text)
    if arrivals:
        viz.plot_flame_length(land, flame_length_map(arrivals, land.landcover, land.grid.cell, 6 * 60),
                              out / "flame_length_6h.png")
        (out / "fire_behaviour.json").write_text(json.dumps({f"{h}h": b for h, b in behaviour.items()}, indent=2))
    (out / "situation_report.txt").write_text(text, encoding="utf-8")
    (out / "observation.json").write_text(json.dumps(obs.to_dict(), indent=2))
    write_geotiffs(land, estimates, out)
    from .coupling import position_samples
    xs, ys, _ = position_samples(obs, land.grid, land, n=a.samples)
    cxy = land.grid.lonlat_to_xy(cam.lon, cam.lat)
    viz.plot_estimates(land, estimates, out / "spread_maps.png", start_xy=(xs, ys), camera_xy=cxy,
                       wind_to_deg=(float(weather.iloc[0].wind_direction_10m) + 180) % 360)
    print("outputs in", out)


def write_geotiffs(land, estimates, out: Path):
    import numpy as np
    import rasterio

    for e in estimates:
        with rasterio.open(out / f"spread_probability_{e.horizon_h}h.tif", "w", driver="GTiff",
                           height=land.grid.n, width=land.grid.n, count=1, dtype="float32",
                           crs=f"EPSG:{land.grid.epsg}", transform=land.grid.rasterio_transform()) as dst:
            dst.write(e.probability.astype(np.float32), 1)
            dst.update_tags(kind="model_output", horizon_h=str(e.horizon_h), status=e.status,
                            meaning="P(cell affected within horizon | fire exists); teaching prototype")


def main(argv=None):
    p = argparse.ArgumentParser(prog="firewatch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("detector-data"); s.add_argument("--n-images", type=int, default=1200); s.set_defaults(fn=cmd_detector_data)
    s = sub.add_parser("train-detector")
    s.add_argument("--n-images", type=int, default=1200); s.add_argument("--epochs", type=int)
    s.add_argument("--imgsz", type=int, default=416); s.set_defaults(fn=cmd_train_detector)
    s = sub.add_parser("detect"); s.add_argument("image"); s.add_argument("--weights", default=str(DETECTOR_PATH))
    s.add_argument("--conf", type=float, default=0.25); s.set_defaults(fn=cmd_detect)
    s = sub.add_parser("train-spread"); s.add_argument("--n-fires", type=int, default=DEFAULT_SPREAD.n_fires)
    s.add_argument("--offline", action="store_true"); s.set_defaults(fn=cmd_train_spread)
    s = sub.add_parser("demo"); s.add_argument("--image"); s.add_argument("--weights", default=str(DETECTOR_PATH))
    s.add_argument("--conf", type=float, default=0.25); s.add_argument("--offline", action="store_true")
    s.add_argument("--geo-method", default="camera_bearing", choices=["none", "camera_bearing", "map_pin", "orthophoto"])
    s.add_argument("--pin-lon", type=float); s.add_argument("--pin-lat", type=float); s.add_argument("--pin-sigma", type=float)
    s.add_argument("--samples", type=int, default=24)
    s.add_argument("--behaviour-runs", type=int, default=12, help="simulator runs for fire-behaviour indicators")
    s.set_defaults(fn=cmd_demo)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
