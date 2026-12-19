"""R5005. Can any combination of the archived readers avoid the same conflict?"""

import json
from fractions import Fraction as F

import numpy as np
import rtm_carry_online_budget_joint_bound as bound

t = bound.t
REG = "17898427d87a714ef45c87961f40935c33068260"
LOCK = "5dd7d6e954e89a474a446fcbd2b487c066b2a00a7b7c0a9f0affdafba856df73"
ROWS = ("usual/fourth/change", "usual/fourth/matchedReturn", "shifted/fourth/change")


def solve(cols, rows=ROWS):
    # Add the most violated direction until the exact dual covers every column.
    labels = list(cols)
    basis = [labels[0]]
    for _ in range(len(cols)):
        value, u, v, lower, _ = bound.solver.game(
            list(zip(*(cols[k] for k in basis), strict=True))
        )
        upper = {
            k: sum(x * y for x, y in zip(u, c, strict=True) if x and y)
            for k, c in cols.items()
        }
        worst = max(upper, key=upper.get)
        if upper[worst] == value:
            break
        assert upper[worst] > value and worst not in basis
        basis.append(worst)
    else:
        raise RuntimeError("exhausted columns")
    move = {k: x for k, x in zip(basis, v, strict=True) if x}
    assert sum(move.values()) == sum(u) == 1 and min(u) >= 0 and min(move.values()) > 0
    assert [
        sum(x * cols[k][i] for k, x in move.items()) for i in range(len(u))
    ] == lower
    limit = bound.solver.LIMIT
    return {
        "status": "excluded"
        if value < -limit
        else "positiveSlope"
        if value > limit
        else "unresolved",
        "margin": float(value),
        "exactMargin": str(value),
        "guards": dict(zip(rows[: len(u)], map(str, u), strict=True)),
        "direction": {k: str(x) for k, x in move.items()},
        "tested": len(cols),
        "distinct": len(set(cols.values())),
        "steps": len(basis),
        "upper": str(max(upper.values())),
        "lower": list(map(str, lower)),
    }


def report():
    p = t.path("5004-joint-bound.json")
    assert t.sha(p) == LOCK
    ref = json.loads(p.read_text())
    keys, data = bound.load()
    assert ref["inputs"] == [x[2] for x in data]
    results = {}
    for src, (b, c, _) in zip(bound.SOURCES, data, strict=True):
        cols = {}
        for a, arm in enumerate(t.ARMS):
            for r, mode in enumerate(t.MODES):
                for m, method in enumerate(t.METHODS):
                    active = (
                        np.diagonal(c[:, r, :, :, a, m], axis1=-2, axis2=-1)
                        .max((0, 2))
                        .ravel()
                        > 0
                    )
                    assert (
                        active.sum()
                        == ref["results"][arm][mode][method]["both"][src]["active"]
                    )
                    for j in np.flatnonzero(active):
                        g, k = divmod(int(j), 8)
                        label = f"{method}/{arm}/{mode}/{t.setup.LABELS[j]}"
                        assert label not in cols
                        cols[label] = tuple(
                            sum(map(F, b[:, r, g, keys.index(row), a, m, k])) / 4
                            for row in ROWS
                        )
        results[src] = {}
        for name in ("internal", "direct", "all"):
            pool = {
                k: v
                for k, v in cols.items()
                if name == "all" or k.startswith(name + "/")
            }
            out = {str(n): solve({k: v[:n] for k, v in pool.items()}) for n in (2, 3)}
            assert F(out["3"]["exactMargin"]) <= F(out["2"]["exactMargin"])
            results[src][name] = out
        for n in ("2", "3"):
            assert all(
                F(results[src]["all"][n]["exactMargin"])
                >= F(results[src][m][n]["exactMargin"])
                for m in ("internal", "direct")
            )
    return {"run": 5005, "registration": REG, "source": LOCK, "results": results}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert bound.solver.test()
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
