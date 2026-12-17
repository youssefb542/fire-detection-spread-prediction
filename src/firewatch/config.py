"""Project-wide settings: paths, study area and forecast horizons."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
RUNS_DIR = ROOT / "runs"

# Forecast horizons asked by the research question (hours).
HORIZONS_H: tuple[int, ...] = (1, 3, 6)

# D-Fire class ids (checked against the dataset labels).
DFIRE_CLASSES = {0: "smoke", 1: "fire"}


@dataclass(frozen=True)
class StudyArea:
    """A square study area centred on a point, gridded in a metric CRS.

    The default case study is the Gonfaron fire (Var, France, 16 August 2021),
    which started next to the A57 motorway. It is only used as a realistic
    setting for weather, land cover and terrain: the model is not calibrated
    against that fire's perimeter.
    """

    name: str = "Gonfaron / A57 (Var, France)"
    lat: float = 43.32
    lon: float = 6.29
    size_m: float = 6000.0       # side of the square domain
    cell_m: float = 50.0         # grid resolution
    timezone: str = "Europe/Paris"
    event_start: str = "2021-08-16T17:00"   # local time of the case-study ignition

    @property
    def n_cells(self) -> int:
        return int(round(self.size_m / self.cell_m))


@dataclass(frozen=True)
class SpreadSettings:
    """Parameters of the stochastic cellular automaton used to create examples."""

    step_min: int = 10           # simulation time step
    burn_steps: int = 6          # how many steps a cell keeps burning (1 h)
    p0: float = 0.12             # base ignition probability per burning neighbour and step
    wind_c1: float = 0.045       # wind effect, Alexandridis et al. (2008) form
    wind_c2: float = 0.131
    slope_a: float = 0.078       # slope effect coefficient (per degree)
    n_fires: int = 60            # simulated fires used to build the training table
    samples_per_time: int = 400  # unaffected cells sampled per observation time
    seed: int = 0
    extra: dict = field(default_factory=dict)


DEFAULT_AREA = StudyArea()
DEFAULT_SPREAD = SpreadSettings()
