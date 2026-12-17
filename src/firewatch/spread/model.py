"""Train and evaluate the spread classifier; predict probability maps.

Model: gradient-boosted trees (scikit-learn ``HistGradientBoostingClassifier``)
on the features of ``features.py``, one model for the three horizons (the
horizon is a feature). Baseline: logistic regression on distance to the fire
and horizon only, to check that wind, fuel, slope and dryness add information.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, cell_features
from .landscape import Landscape

BASELINE_FEATURES = ["log_dist_front", "horizon_h"]


@dataclass
class SpreadModel:
    model: HistGradientBoostingClassifier
    features: list[str]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.features])[:, 1]

    def predict_map(self, land: Landscape, burned: np.ndarray, weather: pd.DataFrame, t_min: float,
                    horizon_h: int) -> np.ndarray:
        """P(cell affected within horizon) for every cell; burned cells get 1."""
        rows, cols = np.nonzero(~burned)
        out = np.ones(burned.shape)
        if len(rows):
            X = cell_features(land, burned, weather, t_min, horizon_h, rows, cols)
            out[rows, cols] = self.predict_proba(X)
        return out

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @staticmethod
    def load(path: Path) -> "SpreadModel":
        with open(path, "rb") as f:
            return pickle.load(f)


def split_by_fire(table: pd.DataFrame, test_size: float = 0.25, seed: int = 0):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(table, groups=table.fire_id))
    return table.iloc[tr], table.iloc[te]


def _scores(y, p) -> dict:
    if len(np.unique(y)) < 2:
        return dict(n=int(len(y)), positives=int(y.sum()))
    return dict(n=int(len(y)), positives=int(y.sum()), roc_auc=round(roc_auc_score(y, p), 3),
                avg_precision=round(average_precision_score(y, p), 3), brier=round(brier_score_loss(y, p), 4))


def train_and_evaluate(table: pd.DataFrame, seed: int = 0, report_path: Path | None = None):
    train, test = split_by_fire(table, seed=seed)
    gbt = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=seed)
    gbt.fit(train[FEATURES], train.target)
    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    base.fit(train[BASELINE_FEATURES], train.target)

    report = {"n_fires_train": int(train.fire_id.nunique()), "n_fires_test": int(test.fire_id.nunique()),
              "rows_train": int(len(train)), "rows_test": int(len(test)), "by_horizon": {}}
    p_gbt = gbt.predict_proba(test[FEATURES])[:, 1]
    p_base = base.predict_proba(test[BASELINE_FEATURES])[:, 1]
    for h in sorted(test.horizon_h.unique()):
        m = (test.horizon_h == h).to_numpy()
        report["by_horizon"][f"{int(h)}h"] = {
            "model": _scores(test.target.to_numpy()[m], p_gbt[m]),
            "baseline_distance_only": _scores(test.target.to_numpy()[m], p_base[m]),
        }
    report["all"] = {"model": _scores(test.target.to_numpy(), p_gbt),
                     "baseline_distance_only": _scores(test.target.to_numpy(), p_base)}
    report["feature_importance"] = permutation_importance(gbt, test, seed)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2))
    return SpreadModel(gbt, list(FEATURES)), report, (test, p_gbt)


def permutation_importance(model, test: pd.DataFrame, seed: int, n_max: int = 20000) -> dict:
    from sklearn.inspection import permutation_importance as pi

    sub = test.sample(min(len(test), n_max), random_state=seed)
    r = pi(model, sub[FEATURES], sub.target, scoring="roc_auc", n_repeats=3, random_state=seed)
    order = np.argsort(-r.importances_mean)
    return {FEATURES[i]: round(float(r.importances_mean[i]), 4) for i in order}
