# firewatch — Fire Detection and Spread Prediction

EFREI project *"Step-by-Step Project: Fire Detection and Spread Prediction —
Integrating Computer Vision, Vegetation, Weather, and Terrain Data"*.

A prototype workflow that **first detects visible fire or smoke in images**,
then **estimates which nearby areas may be affected in the next 1, 3 or 6
hours**. The two tasks are separate models, connected through time-stamped,
georeferenced observations.

![Spread estimate for the Gonfaron case study](docs/img/spread_maps.png)

*Model 2 output for an example detection by a (hypothetical) camera on the A57
near Gonfaron, Var, on 16 August 2021 at 17:00 with real ERA5 weather (mistral
8 m/s from the north-west), real land cover, terrain and roads. Cyan dots are
the plausible fire positions along the camera line of sight; they are an
observation, the coloured field is a model output.*

---

## 1. Project overview

| | Model 1 — fire and smoke detection | Model 2 — fire spread estimation |
|---|---|---|
| Question | *What is visible now?* | *What may happen next?* |
| Input | An image (+ camera metadata, time) | Current fire state + vegetation, weather, terrain, roads |
| Method | YOLO11n fine-tuned on D-Fire (transfer learning from COCO) | Gradient-boosted trees on per-cell predictors, trained on simulated fire histories |
| Output | Boxes, class (fire / smoke), score, observation time | P(cell affected within 1 / 3 / 6 h), 50 m grid, GeoTIFF |
| Code | [`src/firewatch/detection`](src/firewatch/detection) | [`src/firewatch/spread`](src/firewatch/spread) |

A detection describes what is visible at the time of image acquisition. A
spread estimate describes a possible future outcome. The code keeps them in
different objects (`Observation` vs `SpreadEstimate`, `kind="model_output"`)
and different files.

## 2. Research question

> Given the observed fire state at time *t*, estimate which cells in the study
> area will be affected during the next 1, 3, or 6 hours.

- **Study area:** 6 km × 6 km square around Gonfaron (Var), 50 m cells
  (120 × 120), WGS 84 / UTM 32N (EPSG:32632).
- **Target:** for every cell not yet affected at *t*, `1` if the fire reaches
  it during (*t*, *t* + *h*], else `0`, for *h* ∈ {1, 3, 6} h.
- **Predictors** (all known at *t*): distance to the fire, alignment with the
  downwind direction, wind speed (and its product with alignment / distance),
  alignment with the up-slope direction × slope, fuel proxy (cell and 250 m
  neighbourhood), dryness and Angström index from temperature and humidity,
  local burned fraction, fire size, distance to roads, horizon.

## 3. Prepare the data

Every source is documented — provider, licence, time coverage, acquisition
time, CRS, resolution, variables, known limitations — in
**[docs/data_sources.md](docs/data_sources.md)**. In short:

- **Images:** D-Fire (CC0), ~1 200-image subset, split 70/15/15.
- **Weather:** ERA5 hourly through the Open-Meteo archive API (no key); the
  official CDS API is supported, its key is read from `CDSAPI_KEY` and never
  written in the code.
- **Vegetation:** ESA WorldCover 2021 (10 m) → fuel proxy.
- **Terrain:** Copernicus DEM GLO-90 → slope and up-slope bearing.
- **Roads and cameras:** OpenStreetMap (Overpass), or the ROUTE 500 /
  data.gouv.fr camera files shared in class if placed in `data/`.

If a remote source fails, the code falls back to a synthetic layer **and
says so** (`landscape.sources`, printed and written in the report).

## 4. Run the computer-vision detector (Model 1)

```bash
firewatch detector-data             # download the D-Fire subset (~200 MB)
firewatch train-detector --epochs 5 # fine-tune yolo11n, evaluate on the test split
firewatch detect path/to/image.jpg  # boxes + annotated image in outputs/detections/
```

Results on the held-out D-Fire **test** split (180 images, CPU run, 5 epochs,
416 px — a classroom demonstration, not an operational detector):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| fire | 0.641 | 0.566 | 0.620 | 0.295 |
| smoke | 0.735 | 0.551 | 0.595 | 0.326 |
| **all** | **0.688** | **0.559** | **0.608** | **0.311** |

Training set: 840 images (98 negatives); validation 180; test 180. The
validation mAP50 rose from 0.16 (epoch 1) to 0.57 (epoch 4); more epochs on a
GPU at 640 px are the obvious next step. Smoke is harder to box tightly
(fuzzy edges), fire is missed more often when small or distant.

| Ground truth (test batch) | Predictions |
|---|---|
| ![labels](docs/img/detector_test_labels.jpg) | ![predictions](docs/img/detector_test_predictions.jpg) |

End-to-end check with a real D-Fire test image (`AoF04279.jpg`) fed to the
demo: the detector returns *fire 0.82* and *smoke 0.54*, which the coupling
turns into a line of sight and spread maps. (The image is not from Gonfaron:
it only exercises the pipeline.)

## 5. Build the fire-spread model (Model 2)

There is no open dataset of time-stamped fire perimeters at 50 m / hourly
resolution for French roadside fires. The training examples are therefore
built from **simulated fire histories** on the real landscape of the study
area:

1. A stochastic cellular automaton ([`simulator.py`](src/firewatch/spread/simulator.py),
   after Alexandridis et al., 2008) burns the grid every 10 minutes with
   `p = p0 · fuel · dryness · p_wind · p_slope`, with hourly weather.
2. 60 fires with random ignition points (biased towards roads) and random
   fire-season weather are simulated.
3. At observation times *t* = 0.5, 1, 2, 3 h, cells are sampled and the
   predictors and targets are computed ([`dataset.py`](src/firewatch/spread/dataset.py)).
4. The train/test split is **by fire** (45 / 15 fires): no cell of a test
   fire is seen in training.

Results on the 15 test fires (`outputs/spread_metrics.json`):

| Horizon | Positives | Model ROC-AUC | Model avg. precision | Model Brier | Baseline* avg. precision | Baseline* Brier |
|---|---|---|---|---|---|---|
| 1 h | 911 / 20 220 | 0.985 | **0.728** | 0.020 | 0.619 | 0.025 |
| 3 h | 3 410 / 20 220 | 0.974 | **0.867** | 0.050 | 0.807 | 0.063 |
| 6 h | 8 220 / 20 220 | 0.985 | **0.974** | 0.045 | 0.908 | 0.088 |

\*Baseline: logistic regression on distance to the fire and horizon only.
ROC-AUC is high for both because far cells are easy negatives; average
precision and Brier score show what wind, slope, fuel and dryness add.
Most important predictors (permutation, AUC drop): distance to the fire,
horizon, wind × alignment / distance, wind speed, dryness, fuel.

## 6. Couple detection and spread estimation

[`coupling.py`](src/firewatch/coupling.py) follows the rule of the brief:
*if the detector is uncertain or cannot be geolocated reliably, the spread
model should not treat that detection as a precise fire-front location.*

| Geolocation of the observation | What the coupling does |
|---|---|
| `camera_bearing` (camera position + heading + field of view) | The box centre gives a line of sight; the distance is unknown → fire positions sampled along the ray (300 m – camera range), angular error from box width, doubled for smoke-only detections |
| `map_pin` (human confirmation on a map) | Gaussian around the pin (default σ = 150 m) |
| `orthophoto` (georeferenced image) | Gaussian, σ = 25 m by default |
| `none` | **No spread estimate** (`status = not_localised`) |

Model 2 is run from each plausible position (Monte-Carlo, 24 samples) and the
maps are averaged: **P(affected within h | a fire exists)**. The detector score
is reported next to the map but never multiplied into it (YOLO scores are not
calibrated probabilities); below 0.5 the estimate is flagged
`low_confidence` and needs human confirmation.

```bash
firewatch train-spread              # landscape + simulations + training (~2 min)
firewatch demo                      # example detection → situation report + maps
firewatch demo --image fire.jpg     # same with a real image and the trained detector
firewatch demo --geo-method map_pin --pin-lon 6.30 --pin-lat 43.31 --pin-sigma 100
```

Outputs in `outputs/demo/`: `situation_report.txt`, `observation.json`,
`spread_probability_{1,3,6}h.tif`, `spread_maps.png`. Example report:

```text
=== OBSERVATION (Model 1, what the camera saw) ===
Time 2021-08-16T17:00 | camera A57-demo-cam at 43.3050, 6.2620
  - fire  score 0.81 box (520, 300, 600, 360)
  - smoke score 0.74 box (470, 120, 680, 310)
Geolocation method: camera_bearing
=== WEATHER CONTEXT (ERA5 via Open-Meteo) ===
Temperature 31.9 C | humidity 25% | wind 8.2 m/s from 301 deg
Smoke and fire pushed towards 121 deg (SE), ~30 km/h
Angstrom index 0.76 -> very favourable to fire
=== SPREAD ESTIMATE (Model 2, possible future, conditional on a real fire) ===
1 h: area with P>=0.5: 0 ha  | P>=0.2: 2 ha   | max P 0.23
3 h: area with P>=0.5: 0 ha  | P>=0.2: 60 ha  | max P 0.37
6 h: area with P>=0.5: 77 ha | P>=0.2: 242 ha | max P 0.70
Position uncertainty of the start point: ~559 m (1 sigma)
note: line of sight 56 deg +/- 2.0 deg, range unknown (300-3000 m): position is NOT a precise fire front
```

(The detection in this example is a fixed example, labelled as such in the
report, because the case-study camera and image are hypothetical.)

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows (source .venv/bin/activate on Linux/macOS)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt
pip install -e .
pytest                              # 15 tests
```

Python ≥ 3.10. A GPU is optional (the detector trains more epochs at 640 px
when one is found).

## Repository layout

```
src/firewatch/
├── config.py            study area, horizons, simulator parameters
├── geo.py               UTM grid, coordinate transforms, wind conventions
├── data/                D-Fire, ERA5 / Open-Meteo, WorldCover, DEM, roads & cameras
├── detection/           Model 1: YOLO training, inference, Observation schema
├── spread/              Model 2: landscape, simulator, features, dataset, model
├── coupling.py          observation → plausible positions → spread estimate
├── report.py            situation report (observation / weather / model output)
├── viz.py               figures
└── cli.py               command line (`firewatch ...`)
tests/                   unit tests (geometry, weather, simulator, features, coupling)
docs/data_sources.md     data inventory
```

## Limitations and next steps

- **Model 2 learns a simulator.** Its scores measure how well it emulates the
  cellular automaton on unseen fires, not real-world accuracy. Next step:
  train/validate on observed progressions (e.g. VIIRS/MODIS active-fire
  detections from NASA FIRMS, or Copernicus EMS perimeters for the Gonfaron
  fire) and calibrate `p0`, wind and slope coefficients.
- **D-Fire is not French roadside imagery.** A local validation set (French
  road cameras, seasons, distances, haze, dust, exhaust, sunsets) is needed
  before trusting the detector there.
- **Single-camera geolocation has unknown range.** Two cameras (triangulation),
  a calibrated camera with a DEM intersection, or a human map pin reduce the
  uncertainty; the coupling already accepts these cases.
- **ERA5 is ~25 km.** Local wind (valleys, gusts) and fuel moisture are not
  represented; the fuel weights and the dryness factor are teaching values.
- Roads are treated as low-fuel cells, not as guaranteed firebreaks.

This is a **research/teaching prototype**, not an operational alert system.

## References

- Ultralytics — model training: https://docs.ultralytics.com/modes/train/ ;
  model testing: https://docs.ultralytics.com/guides/model-testing/
- Pyro-SDIS (wildfire smoke, not flames): https://huggingface.co/datasets/pyronear/pyro-sdis
- D-Fire: https://github.com/gaia-solutions-on-demand/DFireDataset — de Venâncio,
  Lisboa & Barbosa, *Neural Computing and Applications*, 2022.
- Sylva (LiDAR vegetation): https://uq-eorc.github.io/Sylva/
- Alexandridis, Vakalis, Siettos & Bafas (2008). A cellular automata model for
  forest fire spread prediction: the case of the wildfire that swept through
  Spetses Island in 1990. *Applied Mathematics and Computation*, 204(1).
- ERA5: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels ;
  Open-Meteo: https://open-meteo.com/
- ESA WorldCover 2021 v200: https://esa-worldcover.org/
- Course notebooks (R. J. Lobosco): https://github.com/rjlobosco/Efrei

Data attribution: © OpenStreetMap contributors (ODbL); ESA WorldCover 2021
(CC BY 4.0); Copernicus DEM; ERA5 (Copernicus C3S) via Open-Meteo (CC BY 4.0).
