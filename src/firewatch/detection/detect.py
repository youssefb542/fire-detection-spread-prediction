"""Run the trained detector on an image and return ``Detection`` records."""

from __future__ import annotations

from pathlib import Path

from .schema import Detection


def detect(weights: Path, image: Path | str, conf: float = 0.25, imgsz: int = 416) -> list[Detection]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    res = model.predict(str(image), conf=conf, imgsz=imgsz, verbose=False)[0]
    h, w = res.orig_shape
    out = []
    for box, c, s in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
        out.append(Detection(cls=model.names[int(c)], confidence=round(float(s), 3),
                             box_xyxy=tuple(round(v, 1) for v in box), image_w=int(w), image_h=int(h)))
    return out


def save_annotated(weights: Path, image: Path | str, target: Path, conf: float = 0.25, imgsz: int = 416) -> Path:
    from PIL import Image
    from ultralytics import YOLO

    res = YOLO(str(weights)).predict(str(image), conf=conf, imgsz=imgsz, verbose=False)[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(res.plot()[:, :, ::-1]).save(target)
    return target
