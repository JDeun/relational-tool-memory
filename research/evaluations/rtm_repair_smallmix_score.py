"""R7283. Verify a common-margin exclusion by rational comparison."""

from fractions import Fraction

import numpy as np
import rtm_repair_smallmix_policy as p

io, PINS = p.io, p.PINS
LOCK = "b7b6f26d4cea0cfdf82a5360b7e1a7b341a195dc6bf72cd993f37bfd3660a032"
COMMIT = "c5924fd2a1395ac5e5ef7e51999351559a33b38b"
DEST = p.file(7283, "score")


def solve(f):
    freq = np.array([int(v) for v in f["numerator"].flat], dtype=object)
    d = f["payoff"].reshape(64, 5, 82)
    grid = f["grid"]
    counts = f["counts"].reshape(64, 5)
    if (
        not (freq >= 0).all()
        or not (freq.reshape(4, 16).sum(0) == p.DEN).all()
        or not (counts.sum(-1) == 4096).all()
        or counts.min() < 0
        or (abs(d) > 16).any()
        or not (grid >= 0).all()
        or not np.isin(grid.sum(-1), range(1, 17)).all()
    ):
        raise ValueError("Invalid exact game")
    fixed = (d * counts[..., None]).sum(1)
    floor = max(Fraction(0), Fraction(min(freq @ fixed), p.DEN * 256 * 4096))
    chosen = d[:, :, f["support"]]
    response = (chosen @ grid.T).max(1)
    numerators = freq @ response
    upper = [
        Fraction(int(t), int(u) * p.DEN * 256)
        for t, u in zip(numerators, grid.sum(1), strict=True)
    ]
    k = min(range(len(upper)), key=upper.__getitem__)
    weights = np.zeros(82, dtype=np.int64)
    weights[f["support"]] = grid[k]
    if floor > upper[k]:
        raise ValueError("Inconsistent game")
    return {
        "mix": weights,
        "lower": np.array(str(floor)),
        "upper": np.array(str(upper[k])),
        "excluded": np.array(upper[k] < Fraction(1, 100)),
        "numerators": numerators.astype(str),
        "index": np.array(k),
    }


def report():
    if PINS[7282] != LOCK:
        raise ValueError("Changed search")
    return {
        "run": 7283,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [LOCK],
        "layout": "Exact lower value of the fixed oracle policy and the smallest upper bound among the registered integer ratios. Numerators have denominator 256 times the grid row sum times the path denominator.",
    }, solve(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
