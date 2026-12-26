"""R4785. Hindsight bound on any monotone attenuation of the verified ensemble."""

import json

import numpy as np
import rtm_carry_online_budget_disagreement as rules
import torch

REGISTER = "fe8dc4a74c3b9cdf87d2460ba6d1e086f5eb9e6a"
REF = rules.old.train.ROOT / "rtm-autoresearch-4784-disagreement.json"
LOCK = "d1ae312914e2b83b1f00a920dec0701b2089a14287f39485eda72f565246349d"
prior = rules.prior
src = rules.src
blend = rules.blend
SCOPES = ("disagree", "negative", "any")
ARMS = ("internal", "direct")


def solve(signal, b, c):
    """Maximize sum(2*b*r-c*r*r) over nondecreasing r in [0,1]."""
    if not signal.size:
        return np.zeros_like(signal), 0.0
    x, back = np.unique(signal, return_inverse=True)
    u = np.bincount(back, weights=b)
    v = np.bincount(back, weights=c)
    assert v.min() > 0
    blocks = []
    for end, (left, right) in enumerate(zip(u, v, strict=True), 1):
        while blocks and blocks[-1][0] * right > left * blocks[-1][1]:
            a, h, _ = blocks.pop()
            left += a
            right += h
        blocks.append((left, right, end))
    values = np.empty(len(x))
    start = 0
    for a, h, end in blocks:
        values[start:end] = min(1.0, max(0.0, a / h))
        start = end
    assert start == len(values) and np.all(np.diff(values) >= 0)
    # Every monotone vector is a mixture of suffix indicators and zero.
    # The largest directional derivative towards any such vertex bounds regret.
    grad = 2 * (u - v * values)
    gap = max(0.0, np.cumsum(grad[::-1]).max()) - np.sum(grad * values)
    assert abs(gap) < 1e-14
    return values[back], float(abs(gap))


def check():
    rng = np.random.default_rng(478501)
    for n in range(1, 10):
        for _ in range(20):
            x = rng.integers(0, n, size=n)
            b = rng.normal(size=n) / n
            c = rng.uniform(0.01, 2, size=n) / n
            r, _ = solve(x, b, c)
            # Enumerate all contiguous partitions after coalescing ties.
            _, idx = np.unique(x, return_inverse=True)
            k = int(idx.max()) + 1
            best = 0.0
            for bits in range(1 << (k - 1)):
                group = np.cumsum([0] + [(bits >> j) & 1 for j in range(k - 1)])
                labels = group[idx]
                z = (
                    np.bincount(labels, weights=b) / np.bincount(labels, weights=c)
                ).clip(0, 1)
                if np.all(np.diff(z) >= 0):
                    z = z[labels]
                    best = max(best, float(np.sum((2 * b - c * z) * z)))
            assert abs(best - np.sum((2 * b - c * r) * r)) < 1e-13


def records(panel, i, t, table, cap, features, scores, coeff):
    n, p, q, w, y, v, *_ = panel
    a = p[t]
    with np.load(blend.train.state.path(i + 5)) as z:
        steps = z["steps"]
    u = steps[:, 5] + 2
    np.testing.assert_array_equal(v, steps[:, 6])
    ab, ba = prior.score.study.cross_predictions(i)[:, t]
    d, early, key = prior.fit.cells(a, q[t], ab, ba, u, v)
    loc = src.index(features, n, t, u, v)
    h, path, k = np.where((d != 0) & (w[t, ..., None] > 0))
    assert (k >= u[h]).all()
    late = (v[h] > u[h]) & (k >= v[h])
    age = k - np.where(late, v[h], u[h])
    move = d[h, path, k]
    m = np.minimum(
        table[2 * (age + 64 * late) + (move > 0)],
        np.where(early[h, 0, k], cap[key[h, path, k]], 1.0),
    )
    ix = loc[h, path, k]
    side = (move < 0).astype(int)
    x = coeff[ix, side]
    e = m * (1 + x[:, 0]) + (1 - m) * x[:, 1]
    s = scores[:, :2, ix, side]
    assert s.shape == (5, 2, len(k))
    return h, k, s, e * move, y[h, k] - a[h, path, k], w[t, h, path], e > m + 1e-12


def row(data, mask, baseline):
    h, k, s, d, y, w, more = data
    use = mask[h, k] & (d != 0)

    def repeat(x):
        return np.tile(x[use], 5)

    w = repeat(w) / (5 * int(mask.sum()))
    d, y, more = map(repeat, (d, y, more))
    b = w * d * y
    c = w * d * d
    base = 2 * b - c
    errors = [abs(base.sum() - baseline[1])]
    out = {}
    for j, name in enumerate(ARMS):
        sig = s[:, j][:, use].ravel()
        neg = sig < -1e-12
        for scope, allowed, ind in zip(
            SCOPES,
            (neg & more, neg, np.ones_like(neg)),
            (2 * j, 14 + j, 12),
            strict=True,
        ):
            const = base[~allowed].sum()
            errors.append(abs(const - baseline[ind]))
            B, C = b[allowed], c[allowed]
            a = float(np.clip(B.sum() / C.sum(), 0, 1)) if C.size else 0.0
            best = const + a * (2 * B.sum() - C.sum() * a)
            r, gap = solve(sig[allowed], B, C)
            optimum = const + np.sum(r * (2 * B - r * C))
            pred = d.copy()
            pred[allowed] *= r
            errors.append(abs(optimum - np.sum(w * (y**2 - (y - pred) ** 2))))
            assert optimum + 1e-15 >= best and best + 1e-15 >= max(base.sum(), const)
            out[name + "/" + scope] = [float(z) for z in (const, a, best, optimum, gap)]
    return out, max(errors)


def report():
    assert src.sha(REF) == LOCK and src.sha(rules.REF) == rules.LOCK
    ref = json.loads(REF.read_text())
    assert ref["source"] == rules.LOCK and tuple(ref["methods"]) == rules.METHODS
    _, (_, table, _, cap, features, scores), hashes, files = src.inputs(False)
    trained = json.loads(blend.REPORT.read_text())
    assert hashes == trained["inputs"] and files == trained["weights"]
    _, coeff, _ = blend.coefficients(scores[:, :7])
    rows = {}
    errors = []
    for i, (panel, meta) in enumerate(
        zip(prior.score.prior.panels(), prior.score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0]
        for t, name in enumerate(prior.score.factor.seal.SCHEDULES):
            data = records(panel, i, t, table, cap, features, scores, coeff)
            for part, mask in meta[2].items():
                for j, env in enumerate(("usual", "shifted")):
                    key = f"{n}/{env}/{name}/{part}"
                    keep = mask & (np.arange(256)[:, None] // 128 == j)
                    rows[key], err = row(data, keep, ref["rows"][key])
                    errors.append(err)
    assert len(rows) == 72 and max(errors) < 1e-14
    return {
        "run": 4785,
        "registration": REGISTER,
        "source": LOCK,
        "rows": rows,
        "maxError": float(max(errors)),
        "fields": [
            "withdraw",
            "constantRetention",
            "constantGain",
            "monotoneGain",
            "gap",
        ],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
