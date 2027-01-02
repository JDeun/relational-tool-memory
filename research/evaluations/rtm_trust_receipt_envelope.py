"""R1487. Can frozen actions ever meet the mean or family gain gates? No labels."""

from itertools import permutations

import numpy as np
import rtm_trust_receipt_extend as extra

plan, b, digest = extra.plan, extra.b, extra.digest
PERM = np.array(list(permutations(range(4))))


def envelope(p, q):
    # p, q for each history, time, and common two-bit assignment.
    assert p.shape == q.shape and p.ndim == 3 and p.shape[2] == 4 and len(p) % 4 == 0
    assert min(p.min(), q.min()) >= 0 and max(p.max(), q.max()) <= 1
    delta = np.maximum(q**2 - p**2, (1 - q) ** 2 - (1 - p) ** 2).mean(1)
    cells = delta.reshape(-1, 4, 4)
    return cells[:, np.arange(4), PERM].mean(2).max(1)


def expand(base, sides, row):
    a = np.array(row["actions"])
    paths = plan.paths(base, sides, a)
    assert digest(paths.tolist()) == row["branches"]
    bit = (np.arange(4)[None, :] >> a[:, 1, None]) & 1
    return a, np.take_along_axis(paths, bit[:, None, :], axis=2)


def analyze(p, q):
    (a, p), (c, q) = p, q
    diff = (a != c).any(-1)
    np.testing.assert_array_equal(p[~diff], q[~diff])
    best = envelope(p, q).reshape(2, 2, 4, 4)
    changed = diff.reshape(2, 2, 4, 16)
    result = {}
    for name, ceilings, swaps in zip(("usual", "shifted"), best, changed, strict=True):
        fam = ceilings.mean((0, 2))
        counts = swaps.sum((0, 2))
        assert (fam[counts == 0] == 0).all()
        result[name] = {
            "maxGain": float(fam.mean()),
            "familyMax": fam.tolist(),
            "different": int(counts.sum()),
            "changedByFamily": counts.tolist(),
            "excluded": bool(fam.mean() < 0.0005 - 1e-12 or not counts.all()),
        }
    return result


def run():
    a, c = map(b.fresh.read, (extra.main.PATH, extra.PATH))
    assert a["inputs"] == c["inputs"] and a["run"] == 1468 and c["run"] == 1485
    original = a["policies"]
    joint = original | c["policies"]
    assert len(original) == 25 and len(joint) == 34
    base, sides = map(np.array, (a["direct"], a["conditional"]))
    data = {k: expand(base, sides, v) for k, v in joint.items()}
    reports = {}
    for key, controls in ((plan.PRIMARY, original), (extra.PRIMARY, joint)):
        comparisons = {k: analyze(data[key], data[k]) for k in controls if k != key}
        reports[key] = {
            s: {k: v[s] for k, v in comparisons.items()} for s in ("usual", "shifted")
        }
    return {"run": 1487, "inputs": [digest(a), digest(c)], "reports": reports}


if __name__ == "__main__":
    b.decoder.print_report(run())
