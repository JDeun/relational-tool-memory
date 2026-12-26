"""R1754–55. Oracle ceilings for mixing fixed upstream reliability forecasts."""

import json

import numpy as np
import rtm_trust_cause_source_score as prev
import torch
from rtm_trust_cause_reply_bound import maximum

reader, early = prev.reader, prev.early
SOURCE = "c2a2593ad3ce1a7585245d925b409e019f5aa71c1a20759979a10359e640e927"
REF = "c4f22d5a6d70ffff656a2bc5e64f175bd1d2d35c9af23015429dfe084a8791ff"


def shared(p, alt, d, other, y):
    u, v = alt - p, other - d
    return (
        (d - y) ** 2
        - (p - y) ** 2
        + maximum(v * v - u * u, 2 * ((d - y) * v - (p - y) * u))
    )


def average(values, mass):
    return np.einsum("ijk,j->ik", values, mass)


def restricted(p, alt, y, mass, index):
    # A single decision across all delivery paths, even with knowledge of targets.
    err, delta = p - y, alt - p
    coeff = np.stack([average(v, mass) for v in (delta**2, 2 * delta * err, err**2)])

    def optimum(parts):
        a, b, c = parts
        x = np.divide(-b, 2 * a, out=np.zeros_like(a), where=a > 0).clip(0, 1)
        return float((c + x * (b + a * x)).sum() / index.size)

    by_segment = np.stack(
        [(coeff * (index == t)).sum(-1) for t in np.unique(index)], axis=-1
    )
    return {
        "history": optimum(coeff.sum(-1)),
        "segment": optimum(by_segment),
        "request": optimum(coeff),
        "path": float(average(np.minimum(err**2, (alt - y) ** 2), mass).mean()),
    }


def apply(mask, index, delayed, original):
    t = index[:, None, :]
    selected = (t >= 0) & (((mask[:, :, None] >> np.maximum(t, 0)) & 1) == 1)
    return np.where(selected, original[:, None, :], delayed)


def panel(sets, y, actions, idx, ref):
    index = sets[0][1][idx]
    target = y[idx, None, :]
    assert index.shape == (64, 64) and np.isin(target, [0, 1]).all()
    values = {}
    errors = {}
    for mode, data in zip(("original", "all"), sets, strict=True):
        subset = (*[v[idx] for v in data[:2]], *[v[:, idx] for v in data[2:]])
        delayed = np.sqrt(prev.study.paths(subset, np.zeros_like(y[idx]))[0])
        for k in ("internal", "direct"):
            z = apply(actions[k][idx], index, delayed, subset[3][0])
            assert z.min() >= 0 and z.max() <= 1 + 1e-12
            loss = float(average((z - target) ** 2, early.MASS).mean())
            assert abs(loss - ref[mode]["means"][k]) < 1e-12
            values[k, mode] = z
            errors[k, mode] = loss
    p, alt, d, other = [
        values[k, m] for k in ("internal", "direct") for m in ("original", "all")
    ]
    joint = float(average(shared(p, alt, d, other, target), early.MASS).mean())
    minima = restricted(p, alt, target, early.MASS, index)
    assert np.all(
        np.diff(
            [min(errors["internal", m] for m in ("original", "all")), *minima.values()]
        )
        <= 1e-12
    )
    assert all(
        joint >= errors["direct", m] - errors["internal", m] - 1e-12
        for m in ("original", "all")
    )
    return {
        "sharedPathGain": joint,
        "internalMinimum": minima,
        "gainVsFixed": {
            m: {k: errors["direct", m] - loss for k, loss in minima.items()}
            for m in ("original", "all")
        },
    }


def report():
    ref = reader.root / "rtm-autoresearch-1753-source.json"
    assert reader.sha(ref) == REF and reader.sha(prev.source.PATH) == SOURCE
    reference = json.loads(ref.read_bytes())
    assert reference["source"] == SOURCE
    data, y, valid, groups = prev.repair.load()
    with np.load(prev.source.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == ("latest", "all")
        q, z = f["weight"][1], f["joint"][1]
    sets = (data, (*data[:2], q, z[..., 1].sum(-1), z))
    results = {}
    for budget, _, choices in groups:
        results[budget] = {}
        for name, start in (("usual", 0), ("shifted", 128)):
            idx = np.flatnonzero(valid[start : start + 128]) + start
            results[budget][name] = panel(
                sets, y, choices, idx, reference["panels"][str(budget)][name]
            )
    return {
        "runs": [1754, 1755],
        "exploratory": True,
        "knownTargets": True,
        "newTargets": 0,
        "reference": REF,
        "source": SOURCE,
        "panels": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
