"""R7434. Reconstruct the quota and expected hits in each language stratum."""

import numpy as np
import rtm_repair_apibalance_score as s
from rtm_repair_reproduce import compare

io, PINS, p = s.io, s.PINS, s.p
DEST = p.file(7434, "verify")


def rebuild(d, z, r):
    scores = r["scores"]
    new = np.zeros((2, 2, 2))
    fixed = np.zeros_like(new)
    for model, method, batch in np.ndindex(2, 2, 16):
        ix = model, method, batch
        for group in (0, 1):
            members = [
                j for j in range(32) if int(d["event"][batch, j] % 4 >= 2) == group
            ]
            if len(members) != 16:
                raise ValueError("Wrong group size")
            ordered = sorted(
                members, key=lambda j: (d["margin"][ix][j], d["tie"][batch, j])
            )
            actual = {j for j in members if z["selected"][ix][j]}
            if actual != set(ordered[:4]):
                raise ValueError("Different selected requests")
            count = sum(bool(d["low"][ix][j]) for j in members)
            if count != z["counts"][ix][group]:
                raise ValueError("Group allocation mismatch")
            for j in members:
                hit = scores[ix][j, 0]
                new[model, method, group] += (1 if j in actual else hit) / 256
                fixed[model, method, group] += (1 - (1 - hit) * (16 - count) / 16) / 256
    base = r["language"][..., 3]
    change = new - r["language"][..., 1]
    old = r["language"][..., 1]
    mean = new.mean(2)
    gain = (new - base).mean(2)
    good = (gain >= 0.02 - 1e-12) & (mean > r["mean"][..., 2]) & (new > base).all(2)
    return {
        "mean": mean,
        "language": new,
        "difference": change,
        "matched": fixed,
        "allocation": fixed - base,
        "ranking": old - fixed,
        "repair": (change[..., 1] >= 0.02 - 1e-12)
        & (new >= base - 1e-12).all(2)
        & (change.sum(-1) >= -0.02 - 1e-12),
        "useful": good,
        "internal": good[:, 0]
        & (mean[:, 0] >= mean[:, 1] + 0.01 - 1e-12)
        & (gain[:, 0] > gain[:, 1]),
    }


def report():
    z, r = s.inputs()
    y = rebuild(io.load(p.prior.DEST, PINS[7429]), z, r)
    compare(io.load(s.DEST, PINS[7433]), y)
    np.testing.assert_allclose(
        y["ranking"] + y["allocation"],
        r["language"][..., 1] - r["language"][..., 3],
        atol=1e-12,
        rtol=0,
    )
    return {
        "run": 7434,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7429, 7430, 7432, 7433)],
        "layout": "Independent stable sorting, inclusion probabilities and exact additive decomposition.",
    }, {k: y[k] for k in ("ranking", "allocation", "repair", "internal")}


if __name__ == "__main__":
    io.save(DEST, *report())
