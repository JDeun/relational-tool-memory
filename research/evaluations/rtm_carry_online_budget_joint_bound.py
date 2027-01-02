"""R5004. Check for one nontrivial policy across both archives' protected slices."""

import json
from fractions import Fraction as F

import numpy as np
import rtm_carry_online_budget_split_game as solver
import rtm_carry_online_budget_transfer_game as t

REG = "d5d619294a8e1e37b4dd1bd5b2ec8f6dadca1ecd"
LOCK = "38f99a922301220a7e16e2d3eb3e84ddcd49708e338702678e352bbcf9147149"
SOURCES = ("R4540", "R4920")
STAGES = ("later", "both")


def load():
    prev = t.load("4990-later-game.json")
    keys = prev["keys"]
    p = t.path("5000-transfer-game.json")
    assert t.sha(p) == LOCK
    other = json.loads(p.read_text())
    assert keys == other["keys"]
    datasets = [t.read_panels(t.ROOT, prev, flag, keys) for flag in (False, True)]
    assert datasets[1][2] == other["held"]
    return keys, datasets


def solve(b, c, keys, stage):
    protected = [i for i, key in enumerate(keys) if not key.endswith("/all")]
    assert len(protected) == 20
    groups = range(4) if stage == "both" else (1, 3)
    cols = []
    absent = []
    for g in groups:
        for j in range(8):
            d = c[:, :, g, :, j, j]
            assert d.min() >= 0
            if d[:, :, protected].max() > 0:
                cols.append((g, j))
            else:
                if d.any():
                    absent.append(t.setup.LABELS[8 * g + j])
                    cols.append((g, j))
                else:
                    assert not b[:, :, g, :, j].any()
    assert cols
    rows = [(u, k) for u in range(len(b)) for k in protected]
    slopes = [
        [sum(F(x) for x in b[u, :, g, k, j]) / 4 for g, j in cols] for u, k in rows
    ]
    margin, mix, move, lower, iterations = solver.game(slopes)
    assert len(lower) == len(rows)
    status = "excluded" if margin < -solver.LIMIT else "unresolved"
    step = F(0)
    if margin > solver.LIMIT:
        status = "feasible"
        curvature = []
        used = [(g, j, x) for (g, j), x in zip(cols, move, strict=True) if x]
        for u, k in rows:
            q = (
                sum(
                    x * y * sum(F(z) for z in c[u, :, g, k, j, l])
                    for g, j, x in used
                    for h, l, y in used
                    if g == h
                )
                / 4
            )
            assert q >= 0
            curvature.append(q)
        step = min(
            [F(1)] + [s / (2 * q) for s, q in zip(lower, curvature, strict=True) if q]
        )
        assert all(
            step * s - step * step * q > 0
            for s, q in zip(lower, curvature, strict=True)
        )
    w = np.zeros((4, 8))
    direction = {}
    for (g, j), v in zip(cols, move, strict=True):
        if v:
            direction[t.setup.LABELS[8 * g + j]] = str(v)
            w[g, j] = float(step * v)
    guardMix = {
        f"{u}/{keys[k]}": str(x) for (u, k), x in zip(rows, mix, strict=True) if x
    }
    assert w.min() >= 0 and w.reshape(4, 4, 2).sum(-1).max() <= 1 + 1e-14
    assert stage == "both" or not w[::2].any()
    avg = np.stack([t.apply(x, y, w).mean(0) for x, y in zip(b, c, strict=True)])
    if step:
        check = np.array(
            [
                float(step * s - step * step * q)
                for s, q in zip(lower, curvature, strict=True)
            ]
        )
        assert (
            avg[:, protected].min() > 0
            and abs(avg[:, protected].ravel() - check).max() < 1e-14
        )
    else:
        assert not avg.any()
    return {
        "active": len(cols),
        "unobservedOnGuards": absent,
        "pivots": iterations,
        "margin": float(margin),
        "exactMargin": str(margin),
        "status": status,
        "guardMix": guardMix,
        "direction": direction,
        "step": str(step),
        "gains": avg.tolist(),
    }


def report():
    keys, datasets = load()
    B, C = [np.stack([d[j] for d in datasets]) for j in (0, 1)]
    assert np.linalg.eigvalsh(C).min() > -1e-14
    results = {}
    cache = {}
    for a, arm in enumerate(t.ARMS):
        results[arm] = {}
        for r, mode in enumerate(t.MODES):
            data = {}
            for j, name in enumerate(t.METHODS):
                b, c = B[:, :, r, :, :, a, j], C[:, :, r, :, :, a, j]
                outcomes = {}
                for stage in STAGES:
                    out = {}
                    for n, idx in (("R4540", [0]), ("R4920", [1]), ("joint", [0, 1])):
                        x, y = b[idx], c[idx]
                        groups = [1, 3] if stage == "later" else list(range(4))
                        stamp = (
                            stage,
                            x[:, :, groups].tobytes(),
                            y[:, :, groups].tobytes(),
                        )
                        if stamp not in cache:
                            cache[stamp] = solve(x, y, keys, stage)
                        out[n] = cache[stamp]
                    if any(out[s]["status"] == "excluded" for s in SOURCES):
                        assert out["joint"]["status"] != "feasible"
                    outcomes[stage] = out
                data[name] = outcomes
            results[arm][mode] = data
    return {
        "run": 5004,
        "registration": REG,
        "transfer": LOCK,
        "keys": keys,
        "archives": SOURCES,
        "inputs": [d[2] for d in datasets],
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert solver.test()
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
