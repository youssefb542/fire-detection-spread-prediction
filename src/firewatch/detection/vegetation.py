"""Forest / vegetation detection in the camera image (step 4: "detect fire, smoke and forest").

Fire and smoke are objects with boxes (YOLO). Forest is a surface, so it is
segmented pixel by pixel with SegFormer-B0 trained on ADE20K (Xie et al.,
2021; checkpoint ``nvidia/segformer-b0-finetuned-ade-512-512``), whose 150
classes include *tree*, *palm*, *grass*, *plant*, *flower* and *field*.

Outputs per image:
- ``forest_frac``: share of pixels classed as trees (tree, palm);
- ``low_vegetation_frac``: grass, plant, flower, field;
- ``fuel_near_fire``: share of vegetation pixels in a ring around each fire
  box, i.e. whether the visible fire is next to vegetation that can carry it.

If ``transformers`` is not installed, a colour index (Excess Green,
ExG = 2G - R - B, Woebbecke et al., 1995) gives a cruder vegetation mask.
The image tells what is visible from the camera; the map layers (WorldCover,
canopy height) remain the reference for the spread model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

SEGFORMER = "nvidia/segformer-b0-finetuned-ade-512-512"
FOREST_LABELS = {"tree", "palm"}
LOW_VEG_LABELS = {"grass", "plant", "flower", "field"}


@dataclass
class VegetationResult:
    method: str
    forest_frac: float
    low_vegetation_frac: float
    fuel_near_fire: float | None     # vegetation share in a ring around fire boxes
    mask: np.ndarray | None = None   # 0 = other, 1 = low vegetation, 2 = forest

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("mask")
        return d


@lru_cache(maxsize=1)
def _segformer():
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    proc = SegformerImageProcessor.from_pretrained(SEGFORMER)
    model = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER).eval()
    labels = model.config.id2label
    forest = [int(k) for k, v in labels.items() if v in FOREST_LABELS]
    low = [int(k) for k, v in labels.items() if v in LOW_VEG_LABELS]
    return proc, model, forest, low


def segment_segformer(rgb: np.ndarray) -> np.ndarray:
    import torch

    proc, model, forest, low = _segformer()
    with torch.no_grad():
        logits = model(**proc(images=rgb, return_tensors="pt")).logits
        up = torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
        cls = up.argmax(1)[0].numpy()
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    mask[np.isin(cls, low)] = 1
    mask[np.isin(cls, forest)] = 2
    return mask


def segment_exg(rgb: np.ndarray, threshold: float = 0.05) -> np.ndarray:
    """Excess-green vegetation mask (no forest / grass distinction: everything is 1)."""
    x = rgb.astype(float) / 255.0
    s = x.sum(axis=2) + 1e-6
    r, g, b = (x[..., i] / s for i in range(3))
    return ((2 * g - r - b) > threshold).astype(np.uint8)


def ring_share(mask: np.ndarray, box_xyxy, margin_frac: float = 0.5) -> float:
    """Vegetation share in a ring of width margin_frac * box size around a box."""
    h, w = mask.shape
    x1, y1, x2, y2 = box_xyxy
    mx, my = (x2 - x1) * margin_frac, (y2 - y1) * margin_frac
    X1, Y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    X2, Y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    outer = np.zeros_like(mask, dtype=bool); outer[Y1:Y2, X1:X2] = True
    inner = np.zeros_like(mask, dtype=bool); inner[int(y1):int(y2), int(x1):int(x2)] = True
    ring = outer & ~inner
    return float((mask[ring] > 0).mean()) if ring.any() else 0.0


def analyse_vegetation(image: Path | str | np.ndarray, fire_boxes=(), keep_mask: bool = False) -> VegetationResult:
    from PIL import Image

    rgb = np.asarray(Image.open(image).convert("RGB")) if not isinstance(image, np.ndarray) else image
    try:
        mask, method = segment_segformer(rgb), "segformer-b0-ade20k"
    except ImportError:
        mask, method = segment_exg(rgb), "excess-green index (fallback)"
    near = [ring_share(mask, b) for b in fire_boxes]
    return VegetationResult(method=method, forest_frac=round(float((mask == 2).mean()), 3),
                            low_vegetation_frac=round(float((mask == 1).mean()), 3),
                            fuel_near_fire=round(float(np.mean(near)), 3) if near else None,
                            mask=mask if keep_mask else None)


def save_overlay(image: Path | str, result: VegetationResult, target: Path, boxes=()) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rgb = np.asarray(Image.open(image).convert("RGB"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    axs[0].imshow(rgb); axs[0].set_title("image + YOLO boxes")
    for cls, conf, (x1, y1, x2, y2) in boxes:
        col = "orangered" if cls == "fire" else "deepskyblue"
        axs[0].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=col, lw=2))
        axs[0].text(x1, y1 - 4, f"{cls} {conf:.2f}", color=col, fontsize=8)
    over = np.zeros(rgb.shape[:2] + (4,))
    over[result.mask == 2] = (0.0, 0.45, 0.0, 0.55)
    over[result.mask == 1] = (0.6, 0.85, 0.2, 0.45)
    axs[1].imshow(rgb); axs[1].imshow(over)
    axs[1].set_title(f"vegetation ({result.method}): forest {result.forest_frac:.0%}, "
                     f"low veg. {result.low_vegetation_frac:.0%}", fontsize=9)
    for ax in axs:
        ax.axis("off")
    fig.tight_layout(); target.parent.mkdir(parents=True, exist_ok=True); fig.savefig(target, dpi=110); plt.close(fig)
    return target
