"""R3733-3744. Optimistic protection limits for any cause-only gate."""

import argparse
import hashlib
import json
from collections import defaultdict
from fractions import Fraction

import numpy as np
import rtm_carry_online_budget_component_score as score
import torch

ROOT = score.factor.ROOT
ENDPOINTS = ROOT / "rtm-autoresearch-3552-factor-score.json"
DISABLED = ROOT / "rtm-autoresearch-3608-component-score.json"
INPUTS = score.train.PATH
LOCKS = {
    ENDPOINTS: "adabd2335d489681ae3c2711da977ef1a859784c77039d3eab1e0baae68f00b9",
    DISABLED: "36f8dbcde8d7de8f8453850e0bb4ee4eadd22bd4760c5451dc7b3c7baa1bb821",
    INPUTS: "227e96017dece670d3831787f4d00147921c34b2aea4d99f537b25adcc987aca",
}
REGISTRATION = "ae5099f674d421078806126105d1499d864945841bc0c65589585c1169c58f8b"
EPS = 1e-12


def checked_inputs():
    for path, lock in LOCKS.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == lock
    doc = score.train.inputs()
    with np.load(INPUTS) as old:
        assert set(old.files) == set(doc)
        for key, value in doc.items():
            np.testing.assert_array_equal(value, old[key])
    assert np.unique(doc["x"], axis=0).shape == (6971, 16)
    return doc


def keys(doc, n, t, step):
    def index(tag):
        s = f"{n}_{tag}"
        use = doc[s + "_use"]
        return use, doc[s + "_index"].reshape(2, -1, 9)[t]

    first, initial = index("initial")
    refresh, late = index("refresh")
    assert first.all()
    last = initial.copy()
    last[refresh] = late
    ids = np.where(
        np.arange(64) >= step[:, None, None], last[..., None], initial[..., None]
    )
    assert ids.shape == (256, 9, 64) and ids.min() >= 0 and ids.max() < len(doc["x"])
    # Confirm both timing and flattening order against the frozen R3608 expansion.
    grid = np.arange(len(doc["x"]), dtype=float)
    sentinel = np.broadcast_to(grid, (1, 7, len(grid))).copy()
    sentinel[:, 5] = 0.8
    a, b = score.stages(doc, sentinel, n)
    np.testing.assert_array_equal(a[0, 0, t], initial)
    np.testing.assert_array_equal(b[0, 0, t], last)
    return ids


def optimum(c, b, a):
    assert a >= 0 and (a or not b)
    if b <= 0:
        return c, 0
    if b >= 2 * a:
        return c + b - a, 0
    whole, rem = divmod(b * b, 4 * a)
    return c + whole, int(rem > 0)


def exact(y, p, start, q, w, idx, mask):
    # Integer units for every individual stored double, including the allocation.
    # Keep every term before summing. Exclude only contributions identically zero.
    h, j, r = np.where(
        mask[:, None, :] & (w[..., None] > 0) & ((p != start) | (p != q))
    )
    arrays = [z[h, j, r] for z in (p, start, q)] + [w[h, j]]
    ratios = {
        float(v): float(v).as_integer_ratio() for row in arrays for v in np.unique(row)
    }
    unit = max([2**64] + [den for _, den in ratios.values()])
    as_int = {v: num * (unit // den) for v, (num, den) in ratios.items()}
    count = int(mask.sum())
    assert count > 0
    denom = count * unit**3
    coeff = defaultdict(lambda: [0, 0, 0])
    loss = defaultdict(int)
    request = recovered = exposure = 0
    for row, label, key, x, s, z, weight in zip(
        h, y[h, r], idx[h, j, r], *arrays, strict=True
    ):
        x, s, z, weight = as_int[x], as_int[s], as_int[z], as_int[weight]
        target = int(label) * unit
        delta = z - s
        c = weight * ((target - x) ** 2 - (target - s) ** 2)
        b = 2 * weight * delta * (target - s)
        a = weight * delta**2
        # Even if roundoff put an endpoint just beyond 0 or 1, project
        # onto the actual closed interval rather than silently clipping data.
        nearest = min(max(target, min(s, z)), max(s, z))
        best = weight * ((target - x) ** 2 - (target - nearest) ** 2)
        assert optimum(c, b, a) == (best, 0)
        request += best
        if best < 0:
            recovered -= best
            loss[int(row)] -= best
            exposure += weight
        block = coeff[int(key)]
        block[0] += c
        block[1] += b
        block[2] += a
    lower = slack = 0
    for c, b, a in coeff.values():
        gain, rem = optimum(c, b, a)
        lower += gain
        slack += rem
    assert lower <= request and request + recovered >= 0
    upper = min(lower + slack, request)
    assert upper - lower <= slack and lower <= upper
    # Resolve a possible exact zero separately, without rounding each optimum.
    if lower <= 0 <= upper and lower != upper:
        actual = sum(
            (
                Fraction(c)
                + (0 if b <= 0 else b - a if b >= 2 * a else Fraction(b * b, 4 * a))
            )
            for c, b, a in coeff.values()
        )
        assert lower <= actual <= upper
        upper = lower = actual
    worst = max(loss, key=loss.get) if loss else None
    return {
        "requests": count,
        "activeKeys": len(coeff),
        "request": request / denom,
        "byInputLower": float(lower / denom),
        "byInputUpper": float(upper / denom),
        "boundWidth": float((upper - lower) / denom),
        "inputNegative": bool(upper < 0),
        "requestNegative": bool(request < 0),
        "fallback": (request + recovered) / denom,
        "recovered": recovered / denom,
        "forcedMass": exposure / (unit * count),
        "worstHistory": worst,
        "largestLoss": max(loss.values(), default=0) / denom,
        "largestShare": max(loss.values(), default=0) / recovered if recovered else 0.0,
    }


def check_float(y, p, s, q, w, idx, mask, record):
    obs = y[:, None]
    mass = w[..., None] * mask[:, None] / mask.sum()
    d = q - s
    gain = (obs - p) ** 2

    # Each index shares one coefficient, regardless of its position in the history.
    def group(v):
        return np.bincount(idx.ravel(), weights=(mass * v).ravel(), minlength=6971)

    a = group(d * d)
    b = group(2 * (obs - s) * d)
    x = np.divide(b, 2 * a, out=np.zeros_like(a), where=a > 0).clip(0, 1)

    def direct(ratio):
        return float((mass * (gain - (obs - ((1 - ratio) * s + ratio * q)) ** 2)).sum())

    best = gain - (obs - np.clip(obs, np.minimum(s, q), np.maximum(s, q))) ** 2
    tests = [
        (record["request"], float((best * mass).sum())),
        (record["byInputLower"], direct(x[idx])),
        (record["fallback"], float((mass * np.maximum(best, 0)).sum())),
    ]
    err = max(abs(a - b) for a, b in tests)
    assert err < 2e-15 and record["boundWidth"] < 1e-40
    return err, [direct(1), direct(0), direct(0.8)]


def panel(data, meta, doc, i, reference, disabled):
    n, one, two, w, y, step, *_ = data
    assert n == meta[0] == score.factor.RUNS[i] and np.isin(y, [0, 1]).all()
    ab = score.study.cross_predictions(i)[0]
    rows = {}
    errors = []
    for t, sched in enumerate(score.factor.seal.SCHEDULES):
        ids = keys(doc, n, t, step)
        assert np.isfinite(w[t]).all() and w[t].min() >= 0
        for j, env in enumerate(("usual", "shifted")):
            for part, flag in meta[2].items():
                name = f"{env}/{sched}/{part}"
                mask = flag & (np.arange(256)[:, None] // 128 == j)
                args = (y, one[t], ab[t], two[t], w[t], ids, mask)
                record = exact(*args)
                err, pred = check_float(*args, record)
                ref = [*reference[name][:2], disabled[name][5]]
                errors.extend([err, *abs(np.array(pred) - ref)])
                assert record["byInputUpper"] + 2e-15 >= max(ref)
                rows[name] = record
    assert max(errors) < 2e-15 and len(rows) == 24
    return rows, float(max(errors))


def report():
    records = ROOT.parent.parent / "research-history" / "experience-trust-followup.md"
    text = records.read_text()
    section = (
        "### R3733–3744" + text.split("### R3733–3744", 1)[1].split("\n### ", 1)[0]
    )
    assert (
        hashlib.sha256((section.rstrip() + "\n").encode()).hexdigest() == REGISTRATION
    )
    doc = checked_inputs()
    prior = json.loads(ENDPOINTS.read_text())
    off = json.loads(DISABLED.read_text())
    assert (
        prior["methods"][:2] == ["full", "within"]
        and off["methods"][5] == "relationOff"
    )
    rows = {}
    errors = []
    for i, (data, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = str(data[0])
        result, error = panel(
            data, meta, doc, i, prior["trials"][n]["rows"], off["trials"][n]["rows"]
        )
        rows.update({n + "/" + k: v for k, v in result.items()})
        errors.append(error)
    protected = {k: v for k, v in rows.items() if not k.endswith("/all")}
    assert len(rows) == 72 and len(protected) == 60
    bad = [k for k, v in protected.items() if v["request"] < -EPS]
    restricted = [k for k, v in protected.items() if v["byInputUpper"] < -EPS]
    assert set(bad) <= set(restricted)
    return {
        "run": 3744,
        "registration": REGISTRATION,
        "inputs": {p.name: x for p, x in LOCKS.items()},
        "epsilon": EPS,
        "requestImpossible": bad,
        "keyImpossible": restricted,
        "rows": rows,
        "maxError": max(errors),
    }


def check():
    for a in range(1, 12):
        for b in range(-5, 30):
            value = Fraction(3) + max(0, b - a)
            if 0 < b < 2 * a:
                value = Fraction(3) + Fraction(b * b, 4 * a)
            lo, slack = optimum(3, b, a)
            assert lo <= value <= lo + slack
    y = np.array([[0, 1]])
    mask = np.ones_like(y, bool)
    s = np.array([[[0.25, 0.25]]])
    q = 1 - s
    idx = np.zeros_like(s, int)
    p = y[:, None].astype(float)
    w = np.ones((1, 1))
    record = exact(y, p, s, q, w, idx, mask)
    assert record["request"] == -1 / 16 and record["byInputLower"] == -0.25
    assert record["fallback"] == 0 and record["forcedMass"] == 1
    check_float(y, p, s, q, w, idx, mask, record)
    record = exact(y, s, s, s, w, idx, mask)
    assert record["byInputUpper"] == record["request"] == record["fallback"] == 0
    print("385 quadratic brackets, conflicting shared inputs and no change verified")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        check()
    else:
        print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
