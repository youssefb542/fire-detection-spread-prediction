# firewatch — Fire Detection and Spread Prediction

EFREI project *"Step-by-Step Project: Fire Detection and Spread Prediction —
Integrating Computer Vision, Vegetation, Weather, and Terrain Data"*.

A prototype workflow that **first detects visible fire or smoke (and the
surrounding forest) in images**, then **estimates which nearby areas may be
affected in the next 1, 3 or 6 hours**, with indicative rate of spread,
fireline intensity and flame length/height. The two tasks are separate
models, connected through time-stamped, georeferenced observations.

![Spread estimate for the Gonfaron case study](docs/img/spread_maps.png)

*Model 2 output for an example detection by a (hypothetical) camera on the A57
near Gonfaron, Var, on 16 August 2021 at 17:00, with real ERA5 weather (mistral
8 m/s from the north-west), real land cover, vegetation height, terrain and
roads. Black dots are the plausible fire positions along the camera line of
sight (observation); the coloured field is a model output. Dark lines: roads.*

---

## Checklist against the brief

| Step of the brief | Where | Status |
|---|---|---|
| 1. Two connected models: detection, then spread | `detection/`, `spread/` | ✅ |
| 2. Research question: cells affected within 1, 3, 6 h | 50 m grid, one prediction per horizon | ✅ |
| 3. Prepare the data: provider, licence, time coverage, acquisition time, CRS, resolution, variables, limitations | [docs/data_sources.md](docs/data_sources.md) | ✅ |
| 4. Computer-vision detector: **fire, smoke and forest** | YOLO11n (fire, smoke) + SegFormer (forest, vegetation) | ✅ |
| 5. Fire-spread model on grid cells, predictors known at *t*, target per horizon | `spread/` + fire behaviour (`spread/behaviour.py`) | ✅ |
| 6. Couple detection and spread; uncertain / non-geolocated detections are not precise fire fronts | [`coupling.py`](src/firewatch/coupling.py) | ✅ |
| 7. Open badge: Python, GitHub with a README | this repository | ✅ |
| 7. Present the GitHub, explain the ideas, share the badge on LinkedIn | — | to do by the student |

## Team

Group project, EFREI Paris:

- El Mehdi Youssef Baggar
- Lamiae Raji
- Riad Boughaba

## 1. Project overview

| | Model 1 — fire, smoke and forest in images | Model 2 — fire spread estimation |
|---|---|---|
| Question | *What is visible now?* | *What may happen next?* |
| Input | An image (+ camera metadata, time) | Current fire state + vegetation, weather, terrain, roads |
| Method | YOLO11n fine-tuned on D-Fire (fire, smoke boxes) + SegFormer-B0/ADE20K (forest and vegetation pixels) | Gradient-boosted trees on per-cell predictors, trained on simulated fire histories; Byram (1959) for fire behaviour |
| Output | Boxes, class, score, observation time; forest share and vegetation around the fire | P(cell affected within 1 / 3 / 6 h) as 50 m GeoTIFF; rate of spread, intensity, flame length and height |
| Code | [`src/firewatch/detection`](src/firewatch/detection) | [`src/firewatch/spread`](src/firewatch/spread) |

A detection describes what is visible at the time of image acquisition. A
spread estimate describes a possible future outcome. The code keeps them in
different objects (`Observation` vs `SpreadEstimate`, `kind="model_output"`)
and different files.

## 2. Research question

> Given the observed fire state at time *t*, estimate which cells in the study
> area will be affected during the next 1, 3, or 6 hours.

- **Study area:** 6 km × 6 km around Gonfaron (Var), 50 m cells (120 × 120),
  WGS 84 / UTM 32N (EPSG:32632).
- **Target:** for every cell not yet affected at *t*: `1` if the fire reaches
  it during (*t*, *t* + *h*], else `0`, for *h* ∈ {1, 3, 6} h.
- **Predictors** (all known at *t*): distance to the fire, alignment with the
  downwind direction, wind speed (and wind × alignment / distance), up-slope
  alignment × slope, slope, fuel proxy (cell and 250 m neighbourhood),
  **vegetation height**, dryness and Angström index from temperature and
  humidity, local burned fraction, fire size, distance to roads, horizon.

## 3. Prepare the data

Every source is documented in **[docs/data_sources.md](docs/data_sources.md)**:

| Layer | Source | Resolution |
|---|---|---|
| Images | D-Fire (CC0), 1 200-image subset, split 70/15/15 | — |
| Weather | ERA5 hourly via Open-Meteo (optional official CDS API, key from `CDSAPI_KEY`, never in the code) | ~25 km |
| Vegetation type | ESA WorldCover 2021 → fuel proxy | 10 m → 50 m |
| Vegetation height | Meta/WRI High-Resolution Canopy Height (Tolan et al., 2024) | 1 m → 50 m |
| Terrain | Copernicus DEM GLO-90 → slope, up-slope bearing | 90 m |
| Roads, cameras | OpenStreetMap (Overpass), or IGN ROUTE 500 / data.gouv.fr files in `data/` | vector |

![Layers](docs/img/landscape.png)

![Canopy height](docs/img/canopy_height.png)

If a remote source fails, the code falls back to a synthetic layer **and says
so** (`landscape.sources`, printed and written in the report).

## 4. Run the computer-vision detector (Model 1)

```bash
firewatch detector-data             # download the D-Fire subset (~200 MB)
firewatch train-detector --epochs 5 # fine-tune yolo11n, evaluate on the test split
firewatch detect path/to/image.jpg  # fire/smoke boxes + forest mask in outputs/detections/
```

**Fire and smoke** — results on the held-out D-Fire **test** split (180 images,
CPU run, 5 epochs, 416 px — a classroom demonstration, not an operational
detector):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| fire | 0.641 | 0.566 | 0.620 | 0.295 |
| smoke | 0.735 | 0.551 | 0.595 | 0.326 |
| **all** | **0.688** | **0.559** | **0.608** | **0.311** |

Training set: 840 images (98 negatives); validation 180; test 180. The
validation mAP50 rose from 0.16 (epoch 1) to 0.57 (epoch 4); more epochs on a
GPU at 640 px are the obvious next step. Smoke is harder to box tightly
(fuzzy edges); small or distant fires are missed more often.

| Ground truth (test batch) | Predictions |
|---|---|
| ![labels](docs/img/detector_test_labels.jpg) | ![predictions](docs/img/detector_test_predictions.jpg) |

**Forest** — forest is a surface, not an object, so it is segmented pixel by
pixel with SegFormer-B0 trained on ADE20K (classes *tree*, *palm* → forest;
*grass*, *plant*, *flower*, *field* → low vegetation). The report gives the
forest share of the image and the vegetation share in a ring around each fire
box (is the visible fire touching fuel?). Without `transformers`, an
Excess-Green colour index is used instead.

![Forest segmentation](docs/img/scene_vegetation.png)

*D-Fire test image `WEB05029.jpg`: YOLO finds 3 fire and 2 smoke boxes;
SegFormer labels 64 % of the image as forest and 69 % of the ring around the
fires as vegetation. SegFormer-B0 also tags some dark foreground bushes as
trees: it is a general-purpose model, not trained on wildfire scenes.*

## 5. Build the fire-spread model (Model 2)

There is no open dataset of time-stamped fire perimeters at 50 m / hourly
resolution for French roadside fires. The training examples are therefore
built from **simulated fire histories** on the real landscape of the study
area:

1. A stochastic cellular automaton ([`simulator.py`](src/firewatch/spread/simulator.py),
   functional form of Alexandridis et al., 2008) burns the grid every 30 s with
   `p = p0 · fuel · (1 + b·canopy height) · dryness · p_wind · p_slope`, with
   hourly weather. Its coefficients are **calibrated on the "10 % wind speed
   rule" of Cruz & Alexander (2019)**: in dry fuels a wind-driven head fire
   spreads at about 10 % of the 10 m wind speed. Simulated head-fire speeds:
   0.9 / 2.5 / 5.5 km/h for 4 / 8 / 12 m/s (rule: 1.4 / 2.9 / 4.3 km/h); a
   unit test checks it.
2. 60 fires with random ignition points (biased towards roads, where most
   ignitions are human) and random fire-season weather are simulated.
3. At observation times *t* = 0.5, 1, 2, 3 h, cells are sampled and the
   predictors and targets are computed ([`dataset.py`](src/firewatch/spread/dataset.py)).
4. The train/test split is **by fire** (45 / 15 fires): no cell of a test
   fire is seen in training.

Results on the 15 test fires (`outputs/spread_metrics.json`, sampled cells):

| Horizon | Positives | ROC-AUC | Avg. precision | Brier | Baseline* AUC | Baseline* AP | Baseline* Brier |
|---|---|---|---|---|---|---|---|
| 1 h | 2 679 / 24 000 | 0.976 | **0.842** | **0.038** | 0.890 | 0.559 | 0.068 |
| 3 h | 7 056 / 24 000 | 0.955 | **0.903** | **0.079** | 0.805 | 0.663 | 0.160 |
| 6 h | 12 000 / 24 000 | 0.952 | **0.950** | **0.089** | 0.741 | 0.750 | 0.204 |

\*Baseline: logistic regression on distance to the fire and horizon only.

Check on **every cell of the grid** for 10 new fires simulated with an
unseen seed (`python scripts/evaluate_full_grid.py`), 268 378 cells per
horizon:

| Horizon | Share of cells affected | ROC-AUC | Avg. precision | Brier |
|---|---|---|---|---|
| 1 h | 7.0 % | 0.989 | 0.875 | 0.022 |
| 3 h | 17.6 % | 0.987 | 0.946 | 0.034 |
| 6 h | 28.1 % | 0.978 | 0.949 | 0.053 |

Most important predictors (permutation, AUC drop): distance to the fire,
wind × downwind alignment / distance, horizon, downwind alignment, wind speed,
fuel, dryness, slope, distance to roads.

![Reliability](docs/img/spread_reliability.png)

### Fire behaviour: rate of spread, intensity, flame length and height

[`spread/behaviour.py`](src/firewatch/spread/behaviour.py) derives, from an
ensemble of simulations started at the plausible fire positions:

- **rate of spread** R = 1 / |∇T| from the arrival-time field T;
- **Byram fireline intensity** I = H · w · R (kW/m), H = 18 000 kJ/kg,
  w = fuel consumed per land-cover class (literature values: maquis 2 kg/m²,
  forest 1.5, grass 0.4);
- **flame length** L = 0.0775 · I^0.46 (Byram, 1959);
- **flame height** = L · cos(tilt), wind tilt after Thomas (1963);
- **crown-fire share**: cells with I > 4 000 kW/m, compared with the
  vegetation height of the burned cells.

![Flame length](docs/img/flame_length_6h.png)

These are **orders of magnitude** to discuss, not measurements: the fuel
loads are typical values, not field data, and Byram's flame formula was built
for surface fires (crown-fire flames can reach 1–3 times the canopy height).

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
firewatch train-spread              # landscape + 60 simulated fires + training (~2 min)
firewatch demo                      # example detection → situation report + maps
firewatch demo --image fire.jpg     # same with a real image, the trained detector and SegFormer
firewatch demo --geo-method map_pin --pin-lon 6.30 --pin-lat 43.31 --pin-sigma 100
```

Outputs in `outputs/demo/`: `situation_report.txt`, `observation.json`,
`fire_behaviour.json`, `spread_probability_{1,3,6}h.tif`, `spread_maps.png`,
`flame_length_6h.png`, `scene_vegetation.png`. Example report
([full text](docs/example_situation_report.txt)):

```text
=== OBSERVATION (Model 1, what the camera saw) ===
Time 2021-08-16T17:00 | camera A57-demo-cam at 43.3050, 6.2620
  - fire  score 0.81 box (520, 300, 600, 360)
  - smoke score 0.74 box (470, 120, 680, 310)
=== WEATHER CONTEXT (ERA5 via Open-Meteo) ===
Temperature 31.9 C | humidity 25% | wind 8.2 m/s from 301 deg
Smoke and fire pushed towards 121 deg (SE), ~30 km/h
Angstrom index 0.76 -> very favourable to fire
=== SPREAD ESTIMATE (Model 2, possible future, conditional on a real fire) ===
1 h: area with P>=0.5: 0 ha  | P>=0.2: 61 ha   | max P 0.39
3 h: area with P>=0.5: 3 ha  | P>=0.2: 568 ha  | max P 0.53
6 h: area with P>=0.5: 19 ha | P>=0.2: 1008 ha | max P 0.55
note: line of sight 56 deg +/- 2.0 deg, range unknown (300-3000 m): position is NOT a precise fire front
=== FIRE BEHAVIOUR (indicative, simulator ensemble + Byram 1959) ===
1 h: rate of spread median 1.19 km/h (p90 3.79) | intensity median 8825 kW/m (p90 28460)
     flame length median 5.1 m (p90 8.7) | flame height median 3.3 m (p90 6.4) | crown-fire share 69% | vegetation height 8.6 m
```

Probabilities stay moderate (max ≈ 0.55) because the start point is uncertain
along 2.7 km of line of sight: the map spreads the risk instead of pretending
to know where the front is. With a map pin (σ = 100 m) the same model gives a
sharper map.

(The detection in this example is fixed and labelled as such in the report,
because the case-study camera is hypothetical. A run with a real D-Fire image
is in [docs/example_situation_report_real_image.txt](docs/example_situation_report_real_image.txt).)

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows (source .venv/bin/activate on Linux/macOS)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt
pip install -e .
pytest                              # 21 tests
```

Python ≥ 3.10. A GPU is optional (the detector trains more epochs at 640 px
when one is found).

## Repository layout

```
src/firewatch/
├── config.py            study area, horizons, simulator parameters (calibration notes)
├── geo.py               UTM grid, coordinate transforms, wind conventions
├── data/                D-Fire, ERA5 / Open-Meteo, WorldCover, canopy height, DEM, roads & cameras
├── detection/           Model 1: YOLO training and inference, forest segmentation, Observation schema
├── spread/              Model 2: landscape, simulator, features, dataset, model, fire behaviour
├── coupling.py          observation → plausible positions → spread estimate / behaviour ensemble
├── report.py            situation report (observation / weather / model outputs)
├── viz.py               figures
└── cli.py               command line (`firewatch ...`)
scripts/evaluate_full_grid.py   full-grid evaluation on unseen simulated fires
tests/                   21 unit tests (geometry, weather, simulator calibration, Byram, coupling, vegetation)
docs/                    data inventory, example reports, figures
```

## Limitations and next steps

- **Model 2 learns a simulator.** Its scores measure how well it reproduces
  the calibrated cellular automaton on unseen fires, not real-world accuracy.
  Next step: validate on observed progressions (VIIRS/MODIS active-fire
  detections from NASA FIRMS, Copernicus EMS perimeters of the Gonfaron fire)
  and recalibrate `p0`, the wind and slope coefficients.
- **Fire behaviour numbers are indicative**: fuel loads per land-cover class
  are typical values; flame length uses a surface-fire formula.
- **Vegetation height** comes from a 1 m global model (Meta/WRI, imagery
  ~2018–2020). IGN LiDAR HD point clouds processed with Sylva (as in the course
  notebook) would give tree-level heights and stems.
- **D-Fire is not French roadside imagery.** A local validation set (French
  road cameras, seasons, distances, haze, dust, exhaust, sunsets) is needed
  before trusting the detector there; SegFormer is not trained on fire scenes.
- **Single-camera geolocation has unknown range.** Two cameras (triangulation),
  a calibrated camera with a DEM intersection, or a human map pin reduce the
  uncertainty; the coupling already accepts these cases.
- **ERA5 is ~25 km.** Local wind (valleys, gusts) and fuel moisture are not
  represented; roads are low-fuel cells, not guaranteed firebreaks.

This is a **research/teaching prototype**, not an operational alert system.

## References

- Ultralytics — model training: https://docs.ultralytics.com/modes/train/ ;
  model testing: https://docs.ultralytics.com/guides/model-testing/
- D-Fire: https://github.com/gaia-solutions-on-demand/DFireDataset — de Venâncio,
  Lisboa & Barbosa, *Neural Computing and Applications*, 2022.
- Pyro-SDIS (wildfire smoke, not flames): https://huggingface.co/datasets/pyronear/pyro-sdis
- Sylva (LiDAR vegetation): https://uq-eorc.github.io/Sylva/
- Xie et al. (2021). SegFormer: simple and efficient design for semantic
  segmentation with transformers. *NeurIPS*.
- Tolan et al. (2024). Very high resolution canopy height maps from RGB imagery
  using self-supervised vision transformer and convolutional decoder trained on
  aerial lidar. *Remote Sensing of Environment*, 300.
- Alexandridis, Vakalis, Siettos & Bafas (2008). A cellular automata model for
  forest fire spread prediction: the case of the wildfire that swept through
  Spetses Island in 1990. *Applied Mathematics and Computation*, 204(1).
- Cruz & Alexander (2019). The 10 % wind speed rule of thumb for estimating a
  wildfire's forward rate of spread in forests and shrublands. *Annals of
  Forest Science*, 76, 44.
- Byram (1959). Combustion of forest fuels. In *Forest Fire: Control and Use*,
  McGraw-Hill.
- Thomas (1963). The size of flames from natural fires. *9th Symposium
  (International) on Combustion*.
- ERA5: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels ;
  Open-Meteo: https://open-meteo.com/
- ESA WorldCover 2021 v200: https://esa-worldcover.org/
- Course notebooks (R. J. Lobosco): https://github.com/rjlobosco/Efrei

Data attribution: © OpenStreetMap contributors (ODbL); ESA WorldCover 2021
(CC BY 4.0); Meta & WRI canopy height (CC BY 4.0); Copernicus DEM; ERA5
(Copernicus C3S) via Open-Meteo (CC BY 4.0).
