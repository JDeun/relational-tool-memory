"""R4577. Bound initial reliance by deleting one training history at a time."""

import json

import numpy as np
import rtm_carry_online_budget_exposure as exposure
import rtm_carry_online_budget_posterior_route as route
import torch

dual = route.dual
REGISTER = "6df04949b7ef23f7d00b6a1cc1481b5ca9daa9bf"
ROOT = route.study.ROOT
PATH = ROOT / "rtm-autoresearch-4577-initial-limits.json"
EPS = 1e-15


def cells(a, b, ab, ba, u, v):
    time = np.arange(64)
    dt = time - u[:, None, None]
    valid = (dt >= 0) & ~((v > u)[:, None, None] & (time >= v[:, None, None]))
    move = ab + 0.8 * (b - ab) - a
    age = (dt > 0).astype(int) + (dt >= 4)
    key = (
        8 * age
        + 4 * (move > 0)
        + 2 * (abs(move) >= 1 / 16)
        + route.conflict(a, b, ab, ba)
    )
    assert key.min() >= 0 and key.max() < 24
    return move, valid, key


def bounds(n, c):
    assert n.shape == c.shape and (c >= 0).all()
    # First row includes all histories. A deletion always keeps assignments fixed.
    den = c.sum(axis=0) - np.vstack([np.zeros(c.shape[1]), c])
    num = n.sum(axis=0) - np.vstack([np.zeros(n.shape[1]), n])
    slope = np.divide(num, den, out=np.zeros_like(num), where=den > EPS)
    allcaps = np.clip(2 * slope, 0, 1)
    cap = allcaps.min(0)
    strict = np.clip(slope.min(0), 0, 1)
    assert (strict <= cap).all()
    assert np.min(cap * (2 * num - cap * den)) >= -1e-12
    assert (cap <= allcaps[0]).all()
    return cap, strict, allcaps[0], allcaps.argmin(0) - 1


def check():
    n = np.array([[0.8, -1.0, 0.0, 0.01], [0.3, 2.0, 0.0, 0.0], [0.3, 1.0, 0.0, 0.0]])
    c = np.array([[1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    cap, strict, full, _ = bounds(n, c)
    np.testing.assert_allclose(cap, [0.6, 0, 0, 0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(strict, [0.3, 0, 0, 0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(full, [2.8 / 3, 1, 0, 0.02], rtol=0, atol=1e-15)
    u = np.array([3, 4, 5])
    v = np.array([6, 4, 2])
    f = np.zeros((3, 9, 64))
    _, valid, key = cells(f, f + 1 / 16, f + 1 / 16, f, u, v)
    assert valid[:, 0].sum(1).tolist() == [3, 60, 59]
    assert key[0, 0, [3, 4, 6, 7]].tolist() == [6, 14, 14, 22]


def fit():
    check()
    d, _ = dual.fit.inputs()
    (_, _, _, _), locks, _ = exposure.base.direction.prepare()
    n = np.zeros((1280, 24))
    c = np.zeros_like(n)
    parts = []
    for i in range(5):
        src = dual.base.calibration.past.output(i)
        assert dual.model.sha(src) == locks[i]
        with np.load(src) as z:
            ab, ba = z["cross"]
        u = d["arrival"][i]
        v = d["nextStep"][i]
        for t in range(2):
            a, b = d["first"][i, t], d["second"][i, t]
            w = d["weight"][i, t, 0]
            live = np.arange(64) >= u[:, None, None]
            move, valid, key = cells(
                a, b, np.where(live, ab[t], a), np.where(live, ba[t], a), u, v
            )
            h, p, k = np.where(valid & (move != 0) & (w[..., None] > 0))
            j = key[h, p, k]
            index = 256 * i + h
            x = move[h, p, k]
            r = d["targets"][i, h, k] - a[h, p, k]
            mass = w[h, p]
            np.add.at(n, (index, j), mass * x * r)
            np.add.at(c, (index, j), mass * x * x)
            parts.append((index, j, mass, r, x))
    cap, strict, full, worst = bounds(n, c)
    idx, cell, mass, r, x = [np.concatenate(a) for a in zip(*parts, strict=True)]
    errors = []
    for j, h in enumerate(worst):
        mask = (cell == j) & (idx != h)
        ref = np.sum((mass[mask] * x[mask]) * r[mask])
        den = np.sum(mass[mask] * x[mask] ** 2)
        expect = 0.0 if den <= EPS else np.clip(2 * ref / den, 0, 1)
        errors.append(abs(expect - cap[j]))
        for rate in (0.0, cap[j] / 2, cap[j], strict[j], 1.0):
            actual = np.sum(
                mass[mask] * (r[mask] ** 2 - (r[mask] - x[mask] * rate) ** 2)
            )
            errors.append(abs(actual - rate * (2 * ref - rate * den)))
            if rate <= cap[j]:
                assert actual >= -1e-12
    assert max(errors) < 1e-10
    return {
        "run": 4577,
        "registration": REGISTER,
        "training": list(locks[:5]),
        "histories": len(n),
        "slots": len(idx),
        "maxError": float(max(errors)),
        "support": (c > 0).sum(0).tolist(),
        "num": n.sum(0).tolist(),
        "den": c.sum(0).tolist(),
        "excluded": worst.tolist(),
        "cap": cap.tolist(),
        "strict": strict.tolist(),
        "full": full.tolist(),
        "affected": int((full - cap > 1e-12).sum()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(fit(), sort_keys=True, indent=2, allow_nan=False))
