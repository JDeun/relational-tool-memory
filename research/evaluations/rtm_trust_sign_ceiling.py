"""R1656. Brier ceilings for a mixture selected by a prefix of frozen signs."""

import numpy as np
import rtm_trust_sign_shuffle as data
import torch


def solve(p, y):
    # Minimize squared error over the convex hull of three prediction vectors.
    assert p.shape == (3, len(y))
    delta = p - y
    candidates = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        d = delta[j] - delta[i]
        z = d @ d
        t = np.clip(-(delta[i] @ d) / z, 0, 1) if z else 0
        w = np.zeros(3)
        w[i], w[j] = 1 - t, t
        candidates.append(w)
    u = np.linalg.lstsq((delta[1:] - delta[0]).T, -delta[0], rcond=None)[0]
    if min(u) >= 0 and u.sum() <= 1:
        candidates.append(np.r_[1 - u.sum(), u])
    weights = np.stack(candidates)
    assert weights.min() >= 0 and np.max(abs(weights.sum(1) - 1)) < 1e-14
    loss = ((weights @ delta) ** 2).sum(1)
    k = loss.argmin()
    err = weights[k] @ delta
    # Supporting hyperplane at this feasible point, minimized over vertices.
    gap = max(0.0, float(2 * (err @ err - (delta @ err).min())))
    assert gap < 1e-10
    return float(loss[k]), gap


def bound(p, y, sign, mode):
    error = float(((p[1, :, :16] - y[:, :16]) ** 2).sum())
    gap = 0.0
    groups = []
    for j, cut in enumerate(data.trial.rule.blocks.CUTS):
        known = sign[:, : j + 1]
        keys = {
            "current": known[:, -1:],
            "prefix": known,
            "free": np.arange(len(y))[:, None],
        }[mode]
        _, g = np.unique(keys, axis=0, return_inverse=True)
        g = g.ravel()
        groups.append(int(g.max() + 1))
        for k in range(groups[-1]):
            sl = slice(cut, cut + 16)
            v, d = solve(p[:, g == k, sl].reshape(3, -1), y[g == k, sl].ravel())
            error += v
            gap += d
    return {"groups": groups, "brier": error / y.size, "gap": gap / y.size}


def report():
    panels = {}
    for name, _, readers, y, errors, key in data.panels():
        best = min(
            (k for k in errors if not k.startswith(tuple(data.seal.MODELS))),
            key=errors.get,
        )
        rows = {}
        for m, (options, sign, obs) in readers.items():
            data.gains(options, sign, obs, y)
            p = options[..., 1].sum(-1)
            row = {}
            prev = min(errors["off"], errors[m + "_sign"], errors[m + "_reverse"])
            for mode in ("current", "prefix", "free"):
                v = bound(p, y, sign, mode)
                assert v["brier"] <= prev + 1e-12
                prev = v["brier"]
                upper = errors[best] - prev + v["gap"]
                row[mode] = v | {
                    "vsOff": errors["off"] - prev,
                    "upperVsBest": upper,
                    "excluded": upper < 0.0005 - 1e-12,
                }
            rows[m] = row
        panels[name] = {
            "best": best,
            "bestBrier": errors[best],
            "off": errors["off"],
            "rows": rows,
        }
    return {
        "run": 1656,
        "newTargets": 0,
        "source": data.LOCK,
        "archive": key,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    data.b.decoder.print_report(report())
