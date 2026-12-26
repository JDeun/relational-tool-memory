"""R1688. Sufficient sign certificate on the entire product of simplices."""

from fractions import Fraction

import numpy as np
import rtm_trust_cause_last as last
import torch


def matrix(w):
    a, b = np.vectorize(Fraction, otypes=[object])(w)
    return (a * np.array([0, 0, 1, -1, -1, 1, 0, 0])) @ b.T


def bound(m):
    # At f=0 or f=1, average the coefficients of like monomials.
    # The weights u_i u_k v_j and v_j v_k u_i are nonnegative and sum to one.
    rows = []
    for i in range(2):
        for j in range(2, 8):
            for k in range(8):
                if k < 2:
                    g = (m[i, j] - m[i, k] + m[k, j] - m[k, i]) / 2
                else:
                    g = (m[j, k] - m[j, i] + m[k, j] - m[k, i]) / 2
                rows.append((g, i, j, k))
    lo = min(rows)
    hi = max(rows)
    vertex = min(
        (m[k, j] - m[k, i], i, j, int(k == j))
        for i in range(2)
        for j in range(2, 8)
        for k in (i, j)
    )
    assert lo[0] <= vertex[0] <= hi[0]

    def point(x):
        return {"value": float(x[0]), "exact": str(x[0]), "indices": list(x[1:])}

    # Post-hoc interior check and a conservative sufficient bound on f.
    near = Fraction(9999, 10000)
    u = np.array([near, 1 - near] + [Fraction(0)] * 6)
    v = np.array([Fraction(0), Fraction(0), near] + [(1 - near) / 5] * 5)
    coeff = ((1 - near) * u + near * v) @ m @ (v - u)
    left = min(row[0] for row in rows if row[-1] < 2)
    right = min(row[0] for row in rows if row[-1] >= 2)
    return {
        "interior": {
            "f": str(near),
            "u": list(map(str, u)),
            "v": list(map(str, v)),
            "q": "1/2",
            "value": float(coeff),
            "exact": str(coeff),
        },
        "left": float(left),
        "right": float(right),
        "positiveBelow": str(left / (left - right)) if left > 0 > right else None,
        "lower": point(lo),
        "upper": point(hi),
        "vertexMin": point(vertex),
        "positive": bool(lo[0] > 0),
        "negativeVertex": bool(vertex[0] < 0),
    }


def report():
    results = {}
    for k, model, key in (
        ("R1683", last.net, last.LOCK),
        ("R1675", last.study.study.fit, last.study.transfer.archive.LOCK),
    ):
        assert last.seal.sha(model.PATH) == key
        with np.load(model.PATH, allow_pickle=False) as f:
            assert tuple(f["names"]) == model.ARMS
            w = f["matrix"][model.ARMS.index("direct")]
        m = matrix(w)
        assert all(isinstance(t, Fraction) for t in m.ravel())
        results[k] = {"source": key, **bound(m)}
    return {"run": 1688, "direct": results, "newTargets": 0}


if __name__ == "__main__":
    torch.set_num_threads(1)
    last.seal.b.decoder.print_report(report())
