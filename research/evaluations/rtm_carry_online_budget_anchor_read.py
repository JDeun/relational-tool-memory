"""R5002. Preserve a common no-write policy exactly at the centre of the readout."""

import argparse
import itertools
import json

import numpy as np
import rtm_carry_online_budget_fixed_head as fixed

t = fixed.transfer
REG = "ec9f3994e98c48cdb8a5451e58c2e0d6e58d4e2c"
EPS = 1e-14
PAIRS = list(itertools.combinations(range(4), 2))
ACTIONS = list(itertools.combinations(range(3), 2))


def baseline(item, held):
    w = fixed.weight(item, held)
    centre = w.reshape(4, 4, 2).mean(1, keepdims=True)
    assert not centre[::2].any()
    return np.repeat(centre, 4, axis=1).reshape(4, 8)


def moves(w):
    # Each 2x2 swap preserves the corner mean and both row sums.
    for g in (1, 3):
        p = w[g].reshape(4, 2)
        assert (p == p[0]).all()
        dist = np.r_[1 - p[0].sum(), p[0]]
        for a, b in ACTIONS:
            mass = min(dist[a], dist[b])
            if mass <= 0:
                continue
            for i, j in PAIRS:
                d = np.zeros((4, 3))
                d[i, a] = d[j, b] = mass
                d[i, b] = d[j, a] = -mass
                for sign in (1, -1):
                    v = np.zeros_like(w)
                    v[g] = sign * d[:, 1:].reshape(-1)
                    yield (g, a, b, i, j, sign), v


def gain(b, c, w):
    return np.einsum("...gki,gi->...k", b, w) - np.einsum(
        "gi,...gkij,gj->...k", w, c, w
    )


def optimum(base, linear, quad, main):
    # For every protected slice solve q*t^2-l*t <= base/2 on [0,1].
    assert min(base[~main]) >= -EPS and min(quad) >= -EPS
    q = np.maximum(0, quad)
    cap = 1.0
    for s, l, h in zip(base[~main], linear[~main], q[~main], strict=True):
        u = max(0.0, s) * 0.5
        if u + l - h >= 0:
            continue
        root = np.sqrt(l * l + 4 * h * u)
        if l < 0:
            bound = 2 * u / (root - l)
        else:
            assert h > 0
            bound = (root + l) / (2 * h)
        cap = min(cap, float(bound))
    slope = linear[main].mean()
    curvature = q[main].mean()
    if slope <= 0:
        return 0.0
    return min(cap, float(slope / (2 * curvature))) if curvature > 0 else cap


def fit(b, c, main, w):
    origin = gain(b, c, w)
    best, take, move, step = 0.0, w, None, 0.0
    tested = 0
    for tag, d in moves(w):
        tested += 1
        l = np.einsum("gki,gi->k", b, d) - 2 * np.einsum("gi,gkij,gj->k", w, c, d)
        q = np.einsum("gi,gkij,gj->k", d, c, d)
        use = optimum(origin, l, q, main)
        next_w = w + use * d
        actual = gain(b, c, next_w)
        assert abs(origin + use * l - use * use * q - actual).max() < EPS
        assert (actual[~main] >= origin[~main] * 0.5 - EPS).all()
        inc = float((actual - origin)[main].mean())
        if inc > best + EPS:
            best, take, move, step = inc, next_w, tag, use
    assert not take[::2].any() and take.min() >= -EPS
    assert take.reshape(4, 4, 2).sum(-1).max() <= 1 + EPS
    assert abs(take.reshape(4, 4, 2).mean(1) - w[:, 0:2]).max() < EPS
    return take, {
        "index": move,
        "step": step,
        "gain": best,
        "tested": tested,
        "weights": take.tolist(),
    }


def check():
    rng = np.random.default_rng(500201)
    main = np.arange(24) < 4
    maximum = 0.0
    for _ in range(100):
        b = rng.random(24) * 0.1
        l = rng.standard_normal(24)
        q = rng.random(24)
        q[::3] = 0
        x = optimum(b, l, q, main)
        grid = np.linspace(0.0, 1.0, 2049)[:, None]
        steps = grid * l - grid * grid * q
        feasible = (steps[:, ~main] >= -b[~main] * 0.5).all(1)
        actual = x * l - x * x * q
        assert (actual[~main] >= -b[~main] * 0.5 - EPS).all()
        gap = actual[main].mean() - steps[feasible][:, main].mean(1).max()
        assert -EPS <= gap <= (abs(l[main]).mean() + 2 * q[main].mean()) / 2048 + EPS
        maximum = max(float(gap), maximum)
    w = np.zeros((4, 8))
    w[1::2] = np.tile([0.25, 0.25], 4)
    assert len(list(moves(w))) == 72
    b = np.zeros((4, 24, 8))
    b[3] = 0.2
    c = np.zeros((4, 24, 8, 8))
    unchanged, _ = fit(b, c, main, w)
    np.testing.assert_array_equal(unchanged, w)
    b[3, :, 0] += 0.1
    changed, record = fit(b, c, main, w)
    assert record["gain"] > 0 and abs(changed - w).max() > 0
    assert (
        abs(gain(b, c, changed)[main].mean() - gain(b, c, w)[main].mean() - 0.025) < EPS
    )
    return maximum


def train():
    prev, _, stamp = t.freeze()
    assert stamp == fixed.STAMP
    early = t.load("4991-later-components.json")
    keys = prev["keys"]
    main = np.array([k.endswith("/all") for k in keys])
    b, c, refs = t.read_panels(t.ROOT, prev, False, keys)
    out = {}
    maxerr = 0.0
    for a, arm in enumerate(t.ARMS):
        out[arm] = {}
        for i, mode in enumerate(t.MODES):
            block = early["results"][arm][mode]["methods"]["relationOff"]["later"][
                "refit"
            ]
            off = t.METHODS.index("relationOff")
            runs = {m: [] for m in t.METHODS}
            for j in range(5):
                train_ids = [k for k in range(4) if k != j]
                w = baseline(block, j if j < 4 else None)
                ref = gain(b[:, i, :, :, a, off], c[:, i, :, :, a, off], w)
                if j < 4:
                    maxerr = max(
                        maxerr, float(abs(ref[j] - block["folds"][j]["gains"]).max())
                    )
                for m, name in enumerate(t.METHODS):
                    x = b[:, i, :, :, a, m]
                    y = c[:, i, :, :, a, m]
                    fitted, row = fit(
                        x[train_ids].mean(0), y[train_ids].mean(0), main, w
                    )
                    erased = gain(b[:, i, :, :, a, off], c[:, i, :, :, a, off], fitted)
                    maxerr = max(
                        maxerr,
                        float(abs(erased - ref).max()),
                        float(abs(gain(x, y, w) - ref).max()),
                    )
                    if name == "relationOff":
                        np.testing.assert_array_equal(fitted, w)
                    if j < 4:
                        row["held"] = gain(x[j], y[j], fitted).tolist()
                    row["train"] = train_ids
                    runs[name].append(row)
            out[arm][mode] = runs
    assert maxerr < EPS
    return {
        "run": 5002,
        "registration": REG,
        "stamp": stamp,
        "inputs": refs,
        "keys": keys,
        "maxError": maxerr,
        "results": out,
    }


def summarize(rows, main):
    methods = {}
    for name, values in rows.items():
        avg = np.mean(values, axis=0)
        methods[name] = {
            "main": avg[main].tolist(),
            "means": avg.tolist(),
            "gain": float(avg[main].mean()),
            "worst": float(avg[~main].min()),
            "losses": int((avg[~main] < 0).sum()),
        }
    r = methods["internal"]
    compare = np.array(
        [methods[k]["main"] for k in ("relationOff", "direct", "linearized")]
    )
    win = (np.array(r["main"]) > compare + EPS).all(0)
    return {
        "methods": methods,
        "extra": r["gain"] - methods["relationOff"]["gain"],
        "wins": int(win.sum()),
        "pass": bool(win.all() and r["worst"] > EPS),
    }


def report(training):
    prev = t.load("4990-later-game.json")
    b, c, held = t.read_panels(t.ROOT, prev, True, training["keys"])
    main = np.array([k.endswith("/all") for k in training["keys"]])
    dev = {}
    transfer = {}
    passed = []
    improved = []
    error = 0.0
    for a, arm in enumerate(t.ARMS):
        dev[arm] = {}
        transfer[arm] = {}
        for i, mode in enumerate(t.MODES):
            data = training["results"][arm][mode]
            scores = {}
            baseline_out = []
            for m, name in enumerate(t.METHODS):
                w = np.array(data[name][-1]["weights"])
                scores[name] = gain(b[:, i, :, :, a, m], c[:, i, :, :, a, m], w)
                off = t.METHODS.index("relationOff")
                baseline_out.append(
                    gain(b[:, i, :, :, a, off], c[:, i, :, :, a, off], w)
                )
            error = max(
                error, float(abs(np.stack(baseline_out) - scores["relationOff"]).max())
            )
            x = summarize(
                {n: [f["held"] for f in rows[:-1]] for n, rows in data.items()}, main
            )
            z = summarize(scores, main)
            dev[arm][mode] = x
            transfer[arm][mode] = z
            if min(x["extra"], z["extra"]) > EPS:
                improved.append((arm, mode))
            if x["pass"] and z["pass"]:
                passed.append((arm, mode))
    assert error < EPS
    return {
        "run": 5002,
        "registration": REG,
        "source": held,
        "keys": training["keys"],
        "maxError": error,
        "development": dev,
        "transfer": transfer,
        "improved": improved,
        "passed": passed,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--check", action="store_true")
    if not __debug__:
        p.error("Assertions required")
    a = p.parse_args()
    gap = check()
    if a.check:
        result = {"gridGap": gap}
    else:
        record = train()
        result = record if a.fit else report(record)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
