"""R5139. Verify exact witnesses for four continuously variable trust fractions."""

import hashlib
import json
from fractions import Fraction as Q
from pathlib import Path

REG = "5f65c6a5eb3d239c7d38cbc00126de17710ea2ef"
LOCK = "cd8922962655229307a151256a29f1f5e73fd66fcd0c7aa8ad64860e6b4c1831"
ROOT = Path("research/results")
TOL = Q.from_float(1e-14)


def row_at(row, x):
    return row[0] + sum(
        u * (b - u * c) for u, b, c in zip(x, row[1:5], row[5:], strict=True)
    )


def peak(row):
    x = []
    for b, c in zip(row[1:5], row[5:], strict=True):
        assert c >= 0
        u = min(Q(1), max(Q(0), b / (2 * c))) if c else Q(int(b > 0))
        assert 0 <= u <= 1
        assert (b - 2 * c * u) * (1 - u) <= 0 and (b - 2 * c * u) * (-u) <= 0
        x.append(u)
    return row_at(row, x), x


def solve(rows, names):
    # Positive weights on two constraints give an upper bound on their minimum.
    def verify(i, j, w):
        assert 0 <= w <= 1
        row = [(1 - w) * a + w * b for a, b in zip(rows[i], rows[j], strict=True)]
        upper, x = peak(row)
        if upper < 0:
            return {
                "status": "infeasible",
                "rows": [names[i], names[j]],
                "weight": str(w),
                "maximizer": list(map(str, x)),
                "upper": str(upper),
                "upperFloat": float(upper),
            }
        return None

    def witness(x):
        assert len(x) == 4 and all(0 <= v <= 1 for v in x)
        slack = min(row_at(r, x) for r in rows)
        if slack >= 0:
            return {
                "status": "feasible",
                "scale": list(map(str, x)),
                "minSlack": str(slack),
            }
        return None

    for i in range(len(rows)):
        proof = verify(i, i, Q(0))
        if proof:
            return proof
    for x in ([Q(1)] * 4, [Q(0)] * 4, peak(rows[0])[1]):
        proof = witness(x)
        if proof:
            return proof
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            lo, hi = Q(0), Q(1)
            for _ in range(36):
                w = (lo + hi) / 2
                row = [
                    (1 - w) * a + w * b for a, b in zip(rows[i], rows[j], strict=True)
                ]
                upper, x = peak(row)
                if upper < 0:
                    proof = verify(i, j, w)
                    assert proof and proof["status"] == "infeasible"
                    return proof
                a, b = row_at(rows[i], x), row_at(rows[j], x)
                if a >= 0 and b >= 0:
                    proof = witness(x)
                    if proof:
                        return proof
                    break
                if a > b:
                    lo = w
                else:
                    hi = w
    return {"status": "unresolved"}


def read(name, lock):
    b = (ROOT / f"rtm-autoresearch-{name}.json").read_bytes()
    assert hashlib.sha256(b).hexdigest() == lock
    return json.loads(b)


def report():
    d = read("5138-gate-conditionalgrid", LOCK)
    ref = read("5137-gate-damping", d["source"])
    keys = d["keys"]
    assert keys == ref["keys"]
    guard = [i for i, k in enumerate(keys) if not k.endswith("/all")]
    whole = [i for i, k in enumerate(keys) if k.endswith("/all")]
    names = [keys[i] for i in guard]
    assert len(guard) == 20 and len(whole) == 4
    results = {}
    for name, r in d["results"].items():
        initial = ref["results"][name]["coefficients"]
        raw = [
            [Q(initial[i][0]), *map(Q, x[0]), *map(Q, x[1])]
            for i, x in enumerate(r["coefficients"])
        ]
        assert len(raw) == 24
        mean = [sum(raw[i][j] for i in whole) / 4 for j in range(9)]

        def slack(row, target):
            return [row[0] - Q(target) + TOL, *row[1:]]

        safe = solve([slack(raw[i], 0) for i in guard], names)
        constraints = [
            slack(mean, ref["targetMean"]),
            *[slack(raw[i], ref["targetFloor"]) for i in guard],
        ]
        both = solve(constraints, ["average", *names])
        assert not r["both"] or both["status"] != "infeasible"
        assert not r["noLoss"] or safe["status"] != "infeasible"
        results[name] = {"both": both, "safe": safe}
    assert results["odds"]["both"]["status"] == "feasible"
    return {
        "run": 5139,
        "registration": REG,
        "source": LOCK,
        "tolerance": str(TOL),
        "order": d["order"],
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
