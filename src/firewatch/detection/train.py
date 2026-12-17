"""Fine-tune a YOLO11 detector on the D-Fire subset and evaluate it on the test split.

Transfer learning: start from ``yolo11n.pt`` (COCO, 80 everyday classes, no
fire/smoke class) and fine-tune on the two D-Fire classes.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from ..config import OUTPUT_DIR, RUNS_DIR


def device() -> str | int:
    import torch

    return 0 if torch.cuda.is_available() else "cpu"


def train(data_yaml: Path, base_model: str = "yolo11n.pt", epochs: int | None = None,
          imgsz: int | None = None, batch: int = 16, seed: int = 0, name: str = "fire") -> Path:
    """Train and return the path of the best checkpoint."""
    from ultralytics import YOLO

    gpu = device() != "cpu"
    epochs = epochs or (30 if gpu else 5)
    imgsz = imgsz or (640 if gpu else 416)
    model = YOLO(base_model)
    model.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, device=device(),
                project=str(RUNS_DIR), name=name, exist_ok=True, seed=seed, deterministic=True,
                plots=True, verbose=False)
    best = RUNS_DIR / name / "weights" / "best.pt"
    target = OUTPUT_DIR / "fire_smoke_model.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, target)
    return target


def evaluate(weights: Path, data_yaml: Path, split: str = "test", imgsz: int = 416) -> dict:
    """Precision, recall, mAP50 and mAP50-95 on a held-out split (overall and per class)."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    m = model.val(data=str(data_yaml), split=split, imgsz=imgsz, device=device(),
                  project=str(RUNS_DIR), name=f"eval_{split}", exist_ok=True, plots=True, verbose=False)
    names = model.names
    per_class = {}
    for i, c in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        per_class[names[int(c)]] = dict(precision=round(float(p), 3), recall=round(float(r), 3),
                                        mAP50=round(float(ap50), 3), mAP50_95=round(float(ap), 3))
    metrics = dict(split=split, precision=round(float(m.box.mp), 3), recall=round(float(m.box.mr), 3),
                   mAP50=round(float(m.box.map50), 3), mAP50_95=round(float(m.box.map), 3),
                   per_class=per_class)
    out = OUTPUT_DIR / f"detector_metrics_{split}.json"
    out.write_text(json.dumps(metrics, indent=2))
    return metrics
