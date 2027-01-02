"""R6176. Rewire the two middles while preserving endpoint sign counts."""

import numpy as np
import rtm_repair_triplet_score as score
import rtm_repair_triplet_symmetry as symmetry

PINS = score.PINS
data = score.data
policy = score.policy
io = score.io
DEST = data.file(6176, "triplet-rewire")
LEARNERS = ("joint", "logistic", "outside")


def counterexamples(a):
    # Swapping the context endpoints of the two middle edges with equal
    # signs and then canonicalizing exchanges the two first-edge signs.
    # All per-node sign counts are preserved. Both path votes reverse iff
    # the first signs and last signs have opposite orientations on the two paths.
    hist = score.canonical(a, "two")
    pair = a["two_pair"]
    raw = a["two_raw"]
    index = {
        (k, r, *h): i for i, (k, r, h) in enumerate(zip(pair, raw, hist, strict=True))
    }
    rows = []
    for i, h in enumerate(hist):
        if not (h[0] == 1 and h[3] == -1 and h[1] == h[4] and h[2] != h[5]):
            continue
        alt = h[[3, 1, 2, 0, 4, 5]]
        rows.append([i, index[pair[i], raw[i], *alt]])
    ids = np.array(rows)
    if ids.shape != (24, 2) or len(np.unique(ids)) != 48:
        raise ValueError("Expected 24 unordered contrasts")
    target = raw[ids] * hist[ids].reshape(-1, 2, 2, 3).prod(-1)[..., 0] > 0
    np.testing.assert_array_equal(target[:, 0], ~target[:, 1])
    return ids, target


def report():
    a = io.load(data.DEST, PINS[6170])
    p = io.load(policy.DEST, PINS[6173])
    ids, target = counterexamples(a)
    chosen = p["two_first"][..., ids]
    both = (chosen == target).all(-1)
    diagnostics = []
    for i in range(2):
        z, _ = policy.fitted(i)
        diagnostics.append(
            [
                [
                    [symmetry.audit(z[name + "Mem_weight"][j], k) for name in LEARNERS]
                    for j in range(2)
                ]
                for k in (2, 3)
            ]
        )
    out = {
        key: np.array(
            [
                [[[d[key] for d in seed] for seed in paths] for paths in model]
                for model in diagnostics
            ]
        ).transpose(1, 2, 0, 3)
        for key in ("spread", "mass", "symmetricMass", "bound")
    }
    return {
        "run": 6176,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6170, 6171, 6172, 6173)],
        "learners": LEARNERS,
        "layout": "Every contrasting pair counted once, with both directions required before inspection. Diagnostics indexed by paths, seed, backbone, learner. Projected ceiling applies only under slot symmetry.",
    }, {"ids": ids, "target": target, "both": both, "paired": both.mean(-1), **out}


if __name__ == "__main__":
    io.save(DEST, *report())
