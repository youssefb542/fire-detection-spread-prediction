"""D-Fire subset for training the YOLO detector.

D-Fire (de Venâncio et al., Neural Computing and Applications, 2022) holds
~21k images with YOLO boxes for 2 classes: 0 = smoke, 1 = fire, plus negative
images. Licence CC0 1.0 (the authors do not hold the rights to each photo).
We read a few Parquet row groups of the Hugging Face mirror
``badsaarow/d-fire`` instead of downloading the whole dataset.

It is NOT a French roadside dataset: results are a benchmark, not proof that
the detector works on French road cameras.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

from ..config import DATA_DIR, DFIRE_CLASSES

DFIRE_DIR = DATA_DIR / "dfire_mini"
REPO_PATH = "datasets/badsaarow/d-fire/data/train-{idx:05d}-of-00009.parquet"
# (file, row group) pairs that mix fire, smoke and negative scenes (files are sorted by name).
BLOCKS = [(2, 1), (2, 2), (3, 3), (6, 3), (7, 0), (8, 2), (4, 0)]


def parse_yolo_label(text: str) -> list[tuple[int, float, float, float, float]]:
    """YOLO label text -> list of (class, x_centre, y_centre, width, height), normalised."""
    out = []
    for line in (text or "").splitlines():
        v = line.split()
        if len(v) == 5:
            out.append((int(v[0]), *map(float, v[1:])))
    return out


def image_category(label_text: str) -> str:
    ids = {c for c, *_ in parse_yolo_label(label_text)}
    return {frozenset(): "none", frozenset({0}): "smoke", frozenset({1}): "fire"}.get(frozenset(ids), "both")


def download_blocks(blocks=BLOCKS) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    rows: list[dict] = []
    for idx, block in blocks:
        with fs.open(REPO_PATH.format(idx=idx), "rb") as f:
            table = pq.ParquetFile(f).read_row_group(block)
        rows += table.to_pylist()
        print(f"  parquet file {idx}, row group {block}: {table.num_rows} images")
    return rows


def build_dataset(n_images: int = 1200, out_dir: Path = DFIRE_DIR, seed: int = 0) -> Path:
    """Write a 70/15/15 train/val/test split in YOLO layout and return data.yaml."""
    data_yaml = out_dir / "data.yaml"
    if data_yaml.exists():
        print("D-Fire subset already present:", out_dir)
        return data_yaml
    rows = download_blocks()
    random.Random(seed).shuffle(rows)
    rows = rows[:n_images]
    n_tr, n_va = int(0.70 * len(rows)), int(0.15 * len(rows))
    splits = {"train": rows[:n_tr], "val": rows[n_tr:n_tr + n_va], "test": rows[n_tr + n_va:]}
    for name, items in splits.items():
        (out_dir / name / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / name / "labels").mkdir(parents=True, exist_ok=True)
        for r in items:
            stem = Path(r["filename"]).stem
            (out_dir / name / "images" / f"{stem}.jpg").write_bytes(r["image"]["bytes"])
            (out_dir / name / "labels" / f"{stem}.txt").write_text(r["label"] or "")
        cats = Counter(image_category(r["label"]) for r in items)
        print(f"  {name}: {len(items)} images {dict(cats)}")
    names = "\n".join(f"  {k}: {v}" for k, v in DFIRE_CLASSES.items())
    data_yaml.write_text(f"path: {out_dir.resolve().as_posix()}\ntrain: train/images\nval: val/images\n"
                         f"test: test/images\nnames:\n{names}\n")
    return data_yaml
