"""Regularized affine regression on measured support populations for a single intervention."""
import numpy as np


def normalized(x):
    a = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(n == 0) or not np.isfinite(n).all():
        raise ValueError("The frozen encoder returned an invalid cell-population embedding")
    return a / n


def transfer(query, support, effects, control):
    x = normalized(support)
    center = x.mean(axis=0)
    xc = x - center
    q = normalized(query) - center
    # Intercept is free. The unit penalty is fixed across models, studies and tasks.
    dual = np.linalg.solve(xc @ xc.T + np.eye(len(xc)), xc @ q)
    weights = (1.0 / len(xc)) + dual - dual.mean()
    pred = weights @ effects
    return np.clip(control + pred, 0, np.log1p(1e4)) - control
