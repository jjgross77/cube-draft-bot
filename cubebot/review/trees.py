"""Portable gradient-boosted trees: export a fitted HistGradientBoostingRegressor to plain
arrays and predict with numpy alone (no scikit-learn at run time, so it loads in Pyodide)."""

from __future__ import annotations

import numpy as np


def export(model) -> dict:
    """{baseline, trees: [{feature, threshold, missing_left, left, right, leaf, value}]} (lists)."""
    if getattr(model, "is_categorical_", None) is not None and np.any(model.is_categorical_):
        raise ValueError("categorical features are not supported")
    trees = []
    for (pred,) in model._predictors:
        n = pred.nodes
        trees.append({
            "feature": n["feature_idx"].astype(int).tolist(),
            "threshold": [float(v) for v in n["num_threshold"]],
            "missing_left": n["missing_go_to_left"].astype(int).tolist(),
            "left": n["left"].astype(int).tolist(),
            "right": n["right"].astype(int).tolist(),
            "leaf": n["is_leaf"].astype(int).tolist(),
            "value": [float(v) for v in n["value"]],
        })
    return {"baseline": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}


class Forest:
    """Predicts like the exported regressor (identity link, squared-error loss)."""

    def __init__(self, data: dict):
        self.baseline = data["baseline"]
        self.trees = [{k: np.asarray(v) for k, v in t.items()} for t in data["trees"]]

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        out = np.full(len(X), self.baseline)
        rows = np.arange(len(X))
        for t in self.trees:
            node = np.zeros(len(X), dtype=int)
            active = ~t["leaf"][node].astype(bool)
            while active.any():
                idx = rows[active]
                nd = node[idx]
                x = X[idx, t["feature"][nd]]
                miss = np.isnan(x)
                go_left = np.where(miss, t["missing_left"][nd].astype(bool), x <= t["threshold"][nd])
                node[idx] = np.where(go_left, t["left"][nd], t["right"][nd])
                active = ~t["leaf"][node].astype(bool)
            out += t["value"][node]
        return out
