"""R2467–2470. Hindsight bounds for a scalar read once or revised after verification."""

import json
from itertools import pairwise

import numpy as np
import rtm_carry_online_current_trust_audit as audit
import torch

trial = audit.trial
seal = trial.seal
ORDER = ("common", "group", "features", "prefix", "futurePath", "request")


def partitions(x, stop, wrong, flips):
    n, m = stop.shape
    h, p = np.indices((n, m))
    group = 2 * stop + wrong
    prefix = flips % (2 ** (stop + 1))
    src = x[h, p, stop].reshape(n * m, 16)

    def ids(*cols):
        _, g = np.unique(
            np.column_stack([c.reshape(n * m, -1) for c in cols]),
            axis=0,
            return_inverse=True,
        )
        return g.reshape(n, m)

    keys = [
        np.zeros_like(stop),
        group,
        ids(group, src),
        ids(h, stop, prefix),
        np.arange(n * m).reshape(n, m),
    ]
    for a, b in pairwise(keys):
        _, first, inv = np.unique(b.ravel(), return_index=True, return_inverse=True)
        np.testing.assert_array_equal(a.ravel()[first][inv.ravel()], a.ravel())
    return keys


def optimal(num, den):
    return np.divide(num, den, out=np.ones_like(den), where=den > 0).clip(0, 1)


def metrics(base, full, y, mask, w):
    # Each group contributes a constant, a linear term and a quadratic term.
    error = y[:, None, :] - base
    diff = full - base
    weight = mask[:, None, :] * w[None, :, None] / mask.sum()
    return np.stack([weight * error**2, weight * error * diff, weight * diff**2])


def risk(parts, a):
    c, b, d = parts
    return float((c - 2 * a * b + a * a * d).sum())


def aggregate(terms, key):
    if key is None:
        return terms.reshape(3, -1)
    return np.stack(
        [np.bincount(key.ravel(), weights=v.sum(-1).ravel()) for v in terms]
    )


def analyze(base, full, y, mask, w, keys, forecast, names):
    assert mask.any() and np.isclose(w.sum(), 1.0)
    scores = (
        np.einsum("ahpt,p,ht->a", (forecast - y[:, None]) ** 2, w, mask) / mask.sum()
    )
    best = int(scores.argmin())
    terms = metrics(base, full, y, mask, w)
    results = {}
    last = np.inf
    for name, key in zip(ORDER, [*keys, None], strict=True):
        parts = aggregate(terms, key)
        a = optimal(parts[1], parts[2])
        value = risk(parts, a)
        assert value <= last + 1e-12
        last = value
        weights = a.reshape(base.shape) if key is None else a[key][..., None]
        prediction = base + (full - base) * weights
        exact = np.average(((prediction - y[:, None]) ** 2), axis=1, weights=w)[
            mask
        ].mean()
        np.testing.assert_allclose(value, exact, atol=1e-12, rtol=0)
        results[name] = {
            "risk": value,
            "overBest": float(scores[best] - value),
            "overFull": float(scores[names.index("full")] - value),
            "positiveGroups": int((parts[2] > 0).sum()),
        }
    assert results["features"]["overBest"] >= -1e-12
    return {"best": names[best], "risk": float(scores[best]), "bounds": results}, terms


def joint(first, second, first_risk, second_risk, key):
    p = aggregate(first, key)
    q = aggregate(second, key)
    upper = []
    feasible = []
    for t in np.linspace(0.0, 1.0, 101):
        mix = t * p + (1 - t) * q
        a = optimal(mix[1], mix[2])
        x = first_risk - risk(p, a)
        y = second_risk - risk(q, a)
        upper.append(float(t * x + (1 - t) * y))
        feasible.append(float(min(x, y)))
    assert max(feasible) <= min(upper) + 1e-12
    return {
        "upper": min(upper),
        "weight": int(np.argmin(upper)) / 100,
        "witness": max(feasible),
    }


def report():
    assert (
        seal.sha(audit.RESULT)
        == "baa19f77494ef958558a51b371501f15edf7f8d051814ecb0e4af4f5995655b4"
    )
    ref = json.loads(audit.RESULT.read_text())
    assert ref["seal"] == audit.KEY
    items = seal.panel.b.fresh.read(seal.panel.PATH)["entries"]
    truth = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        assert seal.sha(path) == ref["sources"][str(v)]["sha256"]
        truth.append(trial.decode(item, seal.panel.b.fresh.read(path), audit.KEY))
    labels, phase = [np.concatenate(col) for col in zip(*truth, strict=True)]
    match = np.array([e["matched"] for e in items], bool).reshape(256)
    manifest = json.loads(seal.SEAL.read_text())
    assert seal.panel.digest(manifest) == audit.KEY
    paths = [seal.frozen.PATH, seal.read.data.PATH, seal.frozen.SOURCE]
    for path in paths:
        assert (
            seal.sha(path)
            == manifest["files"][str(path.resolve().relative_to(seal.REPO))]
        )
    out = {}
    with np.load(paths[0]) as f, np.load(paths[1]) as g, np.load(paths[2]) as r:
        x, flips = r["x"], g["flips"]
        pred, stops, wrong = f["forecast"], f["stop"], f["wrong"]
    for i, env in enumerate(("usual", "shifted")):
        s = slice(128 * i, 128 * i + 128)
        out[env] = {}
        for t, schedule in enumerate(seal.frozen.SCHEDULES):
            forecast = pred[t, :, s]
            base, full = forecast[:2]
            assert trial.NAMES[:2] == ("none", "full")
            keys = partitions(x[s], stops[t, s], wrong[t, s], flips[s])
            args = (trial.W, keys, forecast, trial.NAMES)
            overall, a = analyze(
                base, full, labels[s], np.ones_like(phase[s], bool), *args
            )
            matched, b = analyze(
                base, full, labels[s], (phase[s] == 3) & match[s, None], *args
            )
            np.testing.assert_allclose(
                overall["risk"],
                min(ref["rows"][env][schedule]["brier"].values()),
                atol=1e-12,
                rtol=0,
            )
            dual = joint(a, b, overall["risk"], matched["risk"], keys[2])
            out[env][schedule] = {
                "all": overall,
                "matchedReturn": matched,
                "jointFeatures": dual,
            }
    return {
        "run": 2470,
        "source": seal.sha(audit.RESULT),
        "hindsight": True,
        "rows": out,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
