"""R874. Exact empirical limit of a source-bit-only mixture of three fixed forecasts."""

from itertools import combinations

import numpy as np
import rtm_pair_hull as hull
import torch


def nearest(x, y):
    assert x.shape == (len(y), 3)
    unit = np.eye(3)
    candidates = list(unit)
    for i, j in combinations(range(3), 2):
        d = x[:, j] - x[:, i]
        denom = d @ d
        if denom > 0:
            t = np.clip(d @ (y - x[:, i]) / denom, 0, 1)
            candidates.append((1 - t) * unit[i] + t * unit[j])
    w = np.linalg.lstsq(x[:, 1:] - x[:, :1], y - x[:, 0], rcond=None)[0]
    if min(w) >= 0 and w.sum() <= 1:
        candidates.append(np.array([1 - w.sum(), *w]))
    weights = min(candidates, key=lambda c: np.mean((x @ c - y) ** 2))
    pred = x @ weights
    # A nonnegative directional derivative to all vertices certifies global optimality.
    assert ((pred - y) @ (x - pred[:, None])).min() >= -1e-10
    return pred, weights


def assess(pred, y, novel, x):
    _, off, on, matched = hull.trust.decode(x)
    assert matched.sum() == 512
    models = {}
    keys = hull.study.score.trial.MODELS
    bounded = {k: hull.constrain(pred[k], off, on) for k in ("linear", "bilinear", *keys)}
    mixed = {k: np.where(matched, v, pred[k]) for k, v in bounded.items()}
    loss = {k: (v - y) ** 2 for k, v in (mixed | {"base": pred["base"]}).items()}
    for m in keys:
        matrix = np.stack([pred["base"], pred[m], bounded[m]], axis=-1)
        oracle = np.empty_like(pred["base"])
        weights = {}
        for tag, mask in (("matched", matched), ("mismatched", ~matched)):
            oracle[mask], w = nearest(matrix[mask], y[mask])
            weights[tag] = w.tolist()
        best = float((loss["base"] - (oracle - y) ** 2).mean())
        gains = {k: float((loss[k] - loss[m]).mean()) for k in ("base", "linear", "bilinear")}
        bounds = hull.study.signed.pair.audit.bootstrap((loss["base"] - loss[m]).reshape(4, 4, -1).mean(-1))
        unseen = float((loss["base"] - loss[m])[novel].mean())
        assert best >= max(0, gains["base"]) - 1e-12
        models[m] = {
            "gain": gains,
            "bounds": bounds,
            "novel": unseen,
            "pass": min(gains.values()) >= 0.001 and bounds[0] > 0 and unseen >= 0,
            "oracleGain": best,
            "weights": weights,
            "closeFamily": best < 0.001,
        }
    return {"brier": {k: float(v.mean()) for k, v in loss.items()}, "models": models}


if __name__ == "__main__":
    torch.set_num_threads(1)
    hull.study.b.decoder.print_report(hull.main(874, assess))
