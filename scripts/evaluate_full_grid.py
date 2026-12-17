"""Evaluate Model 2 on every unaffected cell of the grid, for fresh simulated fires.

The training table samples cells (all positives + near/far negatives), which
inflates the positive rate. This script scores the model on the full grid,
for fires simulated with a seed never used in training.

    python scripts/evaluate_full_grid.py --fires 10
"""

import argparse
import json

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from firewatch.config import DEFAULT_AREA, DEFAULT_SPREAD, OUTPUT_DIR
from firewatch.data.weather import random_weather
from firewatch.spread.landscape import build_landscape
from firewatch.spread.model import SpreadModel
from firewatch.spread.simulator import random_ignition, simulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fires", type=int, default=10)
    ap.add_argument("--seed", type=int, default=999)
    a = ap.parse_args()
    land = build_landscape(DEFAULT_AREA, verbose=False)
    model = SpreadModel.load(OUTPUT_DIR / "spread_model.pkl")
    rng = np.random.default_rng(a.seed)
    res = {1: [], 3: [], 6: []}
    for _ in range(a.fires):
        w = random_weather(rng, hours=12)
        hist = simulate(land, w, random_ignition(land, rng), 9, DEFAULT_SPREAD, rng)
        for t in (60, 120):
            burned = hist.state_at(t)
            for h in res:
                p = model.predict_map(land, burned, w, t, h)[~burned]
                y = hist.affected_between(t, h * 60)[~burned]
                res[h].append((y, p))
    report = {}
    for h, v in res.items():
        y = np.concatenate([a_ for a_, _ in v]); p = np.concatenate([b for _, b in v])
        report[f"{h}h"] = dict(cells=int(len(y)), prevalence=round(float(y.mean()), 4),
                               roc_auc=round(roc_auc_score(y, p), 3), avg_precision=round(average_precision_score(y, p), 3),
                               brier=round(brier_score_loss(y, p), 4))
    print(json.dumps(report, indent=2))
    (OUTPUT_DIR / "spread_metrics_full_grid.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
