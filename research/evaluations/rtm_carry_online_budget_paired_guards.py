"""R5017. Learn a read mixture without one repeat from each archive."""

import json
from fractions import Fraction as F

import numpy as np
import rtm_carry_online_budget_finite_step as finite

game = finite.game
t = game.t
REG = "30c6a5ebfe7fbd4038410d1d861425bcac8d72c7"


def propose(a):
    # The float tableau only chooses a small initial set of constraints.
    m, n = a.shape
    scale = max(float(abs(a).max()), 1e-30)
    tab = np.zeros((n + 1, m + n + 1))
    tab[:n, :m] = a.T / scale + 2
    tab[:n, m : m + n] = np.eye(n)
    tab[:n, -1] = 1
    tab[-1, :m] = -1
    basis = np.arange(m, m + n)
    for _ in range(1000):
        col = tab[-1, :-1]
        e = int(col.argmin())
        if col[e] >= -1e-10:
            break
        idx = np.flatnonzero(tab[:-1, e] > 1e-10)
        if not len(idx):
            break
        l = int(idx[np.argmin(tab[idx, -1] / tab[idx, e])])
        row = tab[l] / tab[l, e]
        tab -= tab[:, e, None] * row
        tab[l] = row
        basis[l] = e
    rows = sorted(int(j) for j in basis if j < m)
    cols = np.flatnonzero(tab[-1, m:-1] > 1e-9).tolist()
    return rows or [0], cols or [0]


def exact(a):
    rows, cols = propose(np.array(a, float))
    m, n = len(a), len(a[0])
    for _ in range(m + n + 1):
        sub = [[a[i][j] for j in cols] for i in rows]
        val, u, v, _, _ = game.prior.bound.solver.game(sub)
        left = {i: x for i, x in zip(rows, u, strict=True) if x}
        right = {j: x for j, x in zip(cols, v, strict=True) if x}
        lower = [sum(a[i][j] * x for j, x in right.items()) for i in range(m)]
        upper = [sum(a[i][j] * x for i, x in left.items()) for j in range(n)]
        lo, hi = min(lower), max(upper)
        assert lo <= val <= hi
        if lo == val == hi:
            assert min(u + v) >= 0 and sum(left.values()) == sum(right.values()) == 1
            return val, left, right, lower
        if lo < val:
            i = lower.index(lo)
            assert i not in rows
            rows = sorted([*rows, i])
        if hi > val:
            j = upper.index(hi)
            assert j not in cols
            cols = sorted([*cols, j])
    raise RuntimeError("No certified basis")


def test():
    # Includes degenerate and tied cases, plus values below the float proposal tolerance.
    rng = np.random.default_rng(501701)
    for r, n in ((1, 1), (3, 8), (5, 3), (12, 15)):
        for scale in (F(0), F(1), F(1, 10**16)):
            a = [
                [F(1) + scale * int(x) for x in row]
                for row in rng.integers(-4, 5, (r, n))
            ]
            assert exact(a)[0] == game.prior.bound.solver.game(a)[0]
    return True


def arrays(keys, b, c):
    names = [
        f"{m}/{a}/{r}/{g}/{k}/{l}"
        for r in t.MODES
        for g in game.s.GROUPS
        for a in t.ARMS
        for m in t.METHODS
        for k in ("00", "01", "10", "11")
        for l in ("usual", "fast")
    ]
    assert len(set(names)) == len(names) == 3072
    masks = np.array([not k.endswith("/all") for k in keys] * 2)
    assert masks.sum() == 40

    def flat(x):
        return (
            x.transpose(0, 3, 1, 2, 4, 5, 6)
            .reshape(2, 4, 24, -1)
            .transpose(1, 0, 2, 3)
            .reshape(4, 48, -1)
        )

    return names, masks, flat(b), flat(c)


def sets(names):
    side = [
        j
        for j, k in enumerate(names)
        if k.split("/")[0] in finite.SIDE
        and k.split("/")[1:3] == [t.ARMS[0], t.MODES[0]]
    ]
    yield "side", side
    for arm in t.ARMS:
        for mode in t.MODES:
            for method in finite.EXTRA:
                name = f"{method}/{arm}/{mode}"
                yield (
                    name,
                    side + [j for j, k in enumerate(names) if k.startswith(name + "/")],
                )


def fit(cols, slopes, squares, names, rows):
    active = [j for j in cols if j in slopes]
    assert active
    a = list(zip(*(slopes[j] for j in active), strict=True))
    value, u, v, lower = exact(a)
    choice = {active[k]: x for k, x in v.items()}
    step = F(0)
    if value > game.prior.bound.solver.LIMIT:
        cost = [
            sum(x * squares[j][i] for j, x in choice.items()) for i in range(len(rows))
        ]
        assert min(cost) > 0
        step = min(F(1), min(l / (2 * q) for l, q in zip(lower, cost, strict=True)))
        assert all(l * step > q * step * step for l, q in zip(lower, cost, strict=True))
    return {
        "active": len(active),
        "margin": str(value),
        "step": str(step),
        "guards": {rows[i]: str(x) for i, x in u.items()},
        "direction": {names[j]: str(x) for j, x in choice.items()},
    }


def evaluate(info, names, b, c, off=False):
    lower = [F(0)] * len(b)
    upper = lower.copy()
    step = F(info["step"])
    for label, weight in info["direction"].items():
        if off and label.startswith("internal/"):
            label = "relationOff/" + label.split("/", 1)[1]
        j = names.index(label)
        for k, (x, y) in enumerate(zip(b[:, j], c[:, j], strict=True)):
            part = F(weight) * step
            upper[k] += part * F(x)
            lower[k] += part * (F(x) - step * F(y))
    assert all(x <= y for x, y in zip(lower, upper, strict=True))
    return lower, upper


def stats(pairs, masks):
    lo, hi = [
        [sum(v) / len(pairs) for v in zip(*values, strict=True)]
        for values in zip(*pairs, strict=True)
    ]
    status = [
        "loss" if y < 0 else "gain" if x > 0 else "tie" if x == y == 0 else "uncertain"
        for x, y in zip(lo, hi, strict=True)
    ]
    counts = [
        {
            s: sum(status[k] == s for k in range(start, start + 24) if masks[k])
            for s in ("loss", "gain", "tie", "uncertain")
        }
        for start in (0, 24)
    ]
    return {
        "guards": counts,
        "lower": list(map(float, lo)),
        "upper": list(map(float, hi)),
        "status": status,
    }


def report():
    p = t.path("5014-sign-bound.json")
    assert t.sha(p) == finite.LOCK
    prev = json.loads(p.read_text())
    keys, b, c, files = game.load(t.ROOT)
    assert files == prev["files"]
    names, masks, B, C = arrays(keys, b, c)
    labels = [p + "/" + k for p in game.PANELS for k in keys]
    guards = [k for k, m in zip(labels, masks, strict=True) if m]
    assert t.sha(game.s.old.value.TRIAL) == game.s.old.value.LOCK
    old = json.loads(game.s.old.value.TRIAL.read_text())
    new = t.load("4920-odds-trial.json")
    fixed = [old["means"][k][t.ARMS[0]]["F"] for k in keys] + [
        new["means"][k]["means"][0][new["methods"].index("F")] for k in keys
    ]
    groups = dict(sets(names))
    plans = {k: [] for k in groups}
    used = sorted({j for cols in groups.values() for j in cols})
    for held in range(4):
        train = [j for j in range(4) if j != held]
        slopes, squares = {}, {}
        for j in used:
            if C[train, :, j][:, masks].max() == 0:
                assert not B[train, :, j][:, masks].any()
                continue
            for src, dest in ((B, slopes), (C, squares)):
                dest[j] = [sum(map(F, x)) / 3 for x in src[train, :, j][:, masks].T]
        for k, cols in groups.items():
            out = fit(cols, slopes, squares, names, guards)
            plans[k].append({"held": held, "train": train, **out})
    metrics = {}
    for key, folds in plans.items():
        for off in (False, True) if key.startswith("internal/") else (False,):
            raw = [evaluate(rec, names, B[i], C[i], off) for i, rec in enumerate(folds)]
            metrics[key if not off else "off/" + key] = stats(raw, masks)
    results = {}
    for k in plans:
        if not k.startswith("internal/"):
            continue
        controls = ["side", "off/" + k] + [
            m + "/" + k.split("/", 1)[1] for m in finite.EXTRA[1:]
        ]
        lower = np.array(metrics[k]["lower"])
        wins = {
            name: int((lower[~masks] > np.array(metrics[name]["upper"])[~masks]).sum())
            for name in controls
        }
        wins["F"] = int((lower[~masks] > np.array(fixed)[~masks]).sum())
        results[k] = {
            "wins": wins,
            "pass": bool((lower[masks] >= 0).all() and min(wins.values()) == 8),
        }
    return {
        "run": 5017,
        "registration": REG,
        "source": finite.LOCK,
        "keys": labels,
        "plans": plans,
        "scores": metrics,
        "fixed": fixed,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert test()
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
