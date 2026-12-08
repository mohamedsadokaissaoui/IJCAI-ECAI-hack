"""Stage 1: fuse view scores into one fraud score.

A logistic-regression stacker on out-of-fold view logits. Coefficients are saved as JSON
(no pickles), so inference is a dot product. Rank averaging is the fallback when no
stacker has been fitted.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression


class Fuser:
    def __init__(self, views: list[str], coef=None, intercept: float = 0.0, mean=None, std=None):
        self.views = list(views)
        self.coef = None if coef is None else np.asarray(coef, float)
        self.intercept = float(intercept)
        self.mean = None if mean is None else np.asarray(mean, float)
        self.std = None if std is None else np.asarray(std, float)

    def _X(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        return np.stack([np.asarray(scores[v], float) for v in self.views], 1)

    def fit(self, scores: dict[str, np.ndarray], y: np.ndarray, C: float = 1.0) -> "Fuser":
        X = self._X(scores)
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        lr = LogisticRegression(C=C, max_iter=1000).fit((X - self.mean) / self.std, y)
        self.coef, self.intercept = lr.coef_[0], float(lr.intercept_[0])
        return self

    def __call__(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        X = self._X(scores)
        if self.coef is None:  # rank average
            return np.mean([rankdata(X[:, j]) / len(X) for j in range(X.shape[1])], 0)
        return (X - self.mean) / self.std @ self.coef + self.intercept

    def save(self, path: str | Path):
        d = {"views": self.views, "coef": None if self.coef is None else self.coef.tolist(),
             "intercept": self.intercept, "mean": None if self.mean is None else self.mean.tolist(),
             "std": None if self.std is None else self.std.tolist()}
        Path(path).write_text(json.dumps(d, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Fuser":
        return cls(**json.loads(Path(path).read_text()))
