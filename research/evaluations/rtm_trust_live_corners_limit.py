"""R1339. Upper bounds for shared mixtures and arbitrary attenuation."""

from itertools import combinations

import numpy as np
import rtm_trust_live_corners as study
import torch

LOCK = "d90544c85e8c66c5e1a2b5544d537635e751d818ff54482560be541c5798652f"
b = study.b


def solve(x, y):
    assert x.shape == (len(y), 4) and len(y)
    best = np.inf
    for size in range(1, 5):
        for ids in combinations(range(4), size):
            z = x[:, ids]
            base = z[:, 0]
            fit = (
                np.linalg.lstsq(z[:, 1:] - base[:, None], y - base, rcond=None)[0]
                if size > 1
                else np.empty(0)
            )
            w = np.r_[1 - fit.sum(), fit]
            if w.min() < -1e-12:
                continue
            w = w.clip(0)
            w /= w.sum()
            cost = float(((z @ w - y) ** 2).mean())
            if cost < best:
                best = cost
                weights = np.zeros(4)
                weights[list(ids)] = w
    error = x @ weights - y
    gradient = 2 * x.T @ error / len(y)
    gap = float(gradient @ weights - gradient.min())
    assert -1e-12 <= gap < 1e-9 and abs(best - (error**2).mean()) < 1e-12
    return weights, best, max(gap, 0.0)


def upper(x, y, groups, ref):
    assert np.isin(y, [0, 1]).all() and x.min() >= 0 and x.max() <= 1

    def emit(loss, slack):
        bound = float(ref - loss + slack + 1e-12)
        return {
            "loss": float(loss),
            "gap": float(slack),
            "vsBestUpper": bound,
            "vsOffUpper": float(((x[:, 0] - y) ** 2).mean() - loss + slack + 1e-12),
            "below": bound < 0.0005,
        }

    data = {}
    last = 1.0
    for k in ("constant", "state", "signs", "detail"):
        g = groups[k]
        rows = {}
        loss = gap = 0.0
        for idx in np.unique(g):
            mask = g == idx
            w, f, slack = solve(x[mask], y[mask])
            loss += f * mask.mean()
            gap += slack * mask.mean()
            rows[str(idx)] = {
                "n": int(mask.sum()),
                "weights": w.tolist(),
                "gap": slack,
                "loss": f,
            }
        assert loss <= last + 1e-10
        last = loss
        data[k] = emit(loss, gap) | {"groups": rows}
    q = (x - y[:, None]) ** 2
    free = q.min(1).mean()
    assert free <= last + 1e-10
    data["free"] = emit(free, 0.0) | {
        "counts": np.bincount(q.argmin(1), minlength=4).tolist()
    }
    return data


def report():
    t = study.t
    corners = b.fresh.read(study.PATH)
    assert study.digest(corners) == LOCK and corners == study.prepare()
    direct = b.fresh.read(t.DIRECT)
    assert study.digest(direct) == study.score.DIRECT
    _, _, _, inputs, values = t.rec.load()
    panels = {}
    for k, sl in (("pairs", slice(0, 8192)), ("mixed", slice(8192, None))):
        raw, y, _ = inputs[k]
        arms = (
            raw
            | values[k]
            | {name: np.asarray(v["tool"][k]) for name, v in direct["outputs"].items()}
        )
        assert len(arms) == len(raw) + len(values[k]) + 73
        scores = {name: float(((v - y) ** 2).mean()) for name, v in arms.items()}
        best = min(scores, key=scores.get)
        data = {}
        for m, v in corners["models"].items():
            x = np.asarray(v["corners"])[sl]
            groups = {name: np.asarray(g)[sl] for name, g in v["strata"].items()}
            data[m] = upper(x, y.ravel(), groups, scores[best])
        panels[k] = {
            "models": data,
            "direct": len(scores),
            "best": best,
            "brier": scores[best],
        }
    return {
        "run": 1339,
        "predictions": LOCK,
        "eligible": False,
        "newTargets": 0,
        "heldTargets": 12288,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
