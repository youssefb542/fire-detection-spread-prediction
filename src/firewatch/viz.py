"""Figures: study area layers, simulated fires and spread probability maps."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .spread.landscape import Landscape  # noqa: E402


def _extent_km(land: Landscape):
    s = land.grid.n * land.grid.cell / 1000
    return [0, s, 0, s]


def plot_landscape(land: Landscape, target: Path, cameras_xy=None) -> Path:
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    ext = _extent_km(land)
    im = axs[0].imshow(land.fuel, cmap="YlGn", vmin=0, vmax=1, extent=ext)
    axs[0].set_title(f"fuel proxy (land cover: {land.sources.get('landcover')})")
    fig.colorbar(im, ax=axs[0], fraction=0.046)
    im = axs[1].imshow(land.elevation, cmap="copper", extent=ext)
    axs[1].set_title(f"elevation m ({land.sources.get('elevation')})")
    fig.colorbar(im, ax=axs[1], fraction=0.046)
    axs[2].imshow(land.road_mask, cmap="Greys", extent=ext)
    axs[2].set_title(f"roads ({land.sources.get('roads')})")
    if cameras_xy is not None and len(cameras_xy[0]):
        axs[2].scatter(*cameras_xy, c="red", s=12, label="cameras"); axs[2].legend(loc="lower left")
    for ax in axs:
        ax.set_xlabel("km"); ax.set_ylabel("km")
    fig.tight_layout(); target.parent.mkdir(parents=True, exist_ok=True); fig.savefig(target, dpi=110); plt.close(fig)
    return target


def plot_history(land: Landscape, arrival_min: np.ndarray, target: Path, title: str = "simulated fire") -> Path:
    fig, ax = plt.subplots(figsize=(6, 5.4))
    ext = _extent_km(land)
    ax.imshow(land.fuel, cmap="Greys", alpha=0.35, extent=ext)
    a = np.where(np.isfinite(arrival_min), arrival_min / 60, np.nan)
    im = ax.imshow(a, cmap="inferno_r", extent=ext)
    fig.colorbar(im, ax=ax, fraction=0.046, label="arrival time (h)")
    ax.set_title(title); fig.tight_layout(); target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=110); plt.close(fig)
    return target


def plot_estimates(land: Landscape, estimates, target: Path, start_xy=None, camera_xy=None,
                   wind_to_deg: float | None = None) -> Path:
    fig, axs = plt.subplots(1, len(estimates), figsize=(5.2 * len(estimates), 5))
    axs = np.atleast_1d(axs)
    ext = _extent_km(land)
    g = land.grid
    for ax, e in zip(axs, estimates):
        ax.imshow(land.fuel, cmap="Greys", alpha=0.3, extent=ext)
        im = ax.imshow(np.ma.masked_less(e.probability, 0.02), cmap="hot_r", vmin=0, vmax=1, extent=ext)
        ax.contour(np.flipud(land.road_mask.astype(float)), levels=[0.5], colors="#3a3a3a", linewidths=0.6,
                   extent=ext)
        if start_xy is not None:
            sx, sy = start_xy
            ax.scatter((np.asarray(sx) - g.x0) / 1000, (np.asarray(sy) - (g.y0 - g.n * g.cell)) / 1000,
                       s=6, c="#1f1f1f", label="plausible start points (observation)")
        if camera_xy is not None:
            ax.scatter([(camera_xy[0] - g.x0) / 1000], [(camera_xy[1] - (g.y0 - g.n * g.cell)) / 1000],
                       marker="^", s=90, c="#6b1a26", edgecolors="white", label="camera")
        if wind_to_deg is not None:
            b = np.deg2rad(wind_to_deg)
            ax.annotate("", xy=(0.12 + 0.08 * np.sin(b), 0.88 + 0.08 * np.cos(b)), xytext=(0.12, 0.88),
                        xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="k", lw=2))
            ax.text(0.04, 0.96, "wind", transform=ax.transAxes, fontsize=8)
        ax.set_title(f"P(affected within {e.horizon_h} h) [model output]")
        ax.set_xlabel("km"); ax.set_ylabel("km")
    axs[0].legend(loc="lower left", fontsize=7)
    fig.colorbar(im, ax=axs, fraction=0.02)
    target.parent.mkdir(parents=True, exist_ok=True); fig.savefig(target, dpi=110, bbox_inches="tight"); plt.close(fig)
    return target


def plot_flame_length(land: Landscape, flame_len: np.ndarray, target: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ext = _extent_km(land)
    ax.imshow(land.fuel, cmap="Greys", alpha=0.3, extent=ext)
    im = ax.imshow(np.ma.masked_invalid(flame_len), cmap="YlOrRd", vmin=0, vmax=np.nanpercentile(flame_len, 98)
                   if np.isfinite(flame_len).any() else 1, extent=ext)
    fig.colorbar(im, ax=ax, fraction=0.046, label="flame length (m), indicative")
    ax.set_title("mean flame length within 6 h (Byram 1959) [model output]", fontsize=10)
    ax.set_xlabel("km"); ax.set_ylabel("km")
    fig.tight_layout(); target.parent.mkdir(parents=True, exist_ok=True); fig.savefig(target, dpi=110); plt.close(fig)
    return target


def plot_canopy(land: Landscape, target: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(land.canopy_h, cmap="Greens", vmin=0, vmax=25, extent=_extent_km(land))
    fig.colorbar(im, ax=ax, fraction=0.046, label="mean vegetation height (m)")
    ax.set_title(f"canopy height ({land.sources.get('canopy_height')}, Meta/WRI 1 m -> 50 m)", fontsize=10)
    ax.set_xlabel("km"); ax.set_ylabel("km")
    fig.tight_layout(); target.parent.mkdir(parents=True, exist_ok=True); fig.savefig(target, dpi=110); plt.close(fig)
    return target


def plot_reliability(y, p, target: Path, bins: int = 10) -> Path:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    mean_p = [p[idx == b].mean() if (idx == b).any() else np.nan for b in range(bins)]
    frac = [y[idx == b].mean() if (idx == b).any() else np.nan for b in range(bins)]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.plot(mean_p, frac, "o-", color="darkorange")
    ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency"); ax.set_title("reliability (test fires)")
    fig.tight_layout(); target.parent.mkdir(parents=True, exist_ok=True); fig.savefig(target, dpi=110); plt.close(fig)
    return target
