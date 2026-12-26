"""R6663. Decompose rewards by instruction pair and vary one common threshold."""

import numpy as np
import rtm_repair_orderprobe_replay as replay

old = replay.old
data = replay.data
PINS = data.PINS
io = data.io
REG = "38b13d1e3d2b178611e7235f7eb68fa153fe2d49"
DEST = data.file(6663, "grid")
MAIN = old.MAIN
DIRECT = (1, *old.policy.DIRECT)


def report():
    u = io.load(old.policy.DEST, PINS[6647])["choice"]
    idx = io.load(old.policy.prior.replica.trust.DEST, PINS[6591])["ticket"][
        list(old.policy.prior.CONDITIONS)
    ]
    edge = io.load(old.old.old.DEST, PINS[6596])["edge"][
        list(old.policy.prior.CONDITIONS)
    ]
    key = io.load(old.prior.previous.DEST, PINS[6598])["literalGold"][:, 0]
    mapping = io.load(data.file(6661, "verify"), PINS[6661])["mapping"]
    pair = (mapping[:48] - 12) // 2
    np.testing.assert_array_equal(mapping[48:], mapping[:48] + 1)
    gate = io.load(replay.acc.gate.DEST, PINS[6658])
    if not gate["task"][:, :96].all():
        raise ValueError("Unexpected task rejection")
    margins = gate["score"][:, 0, 12:36]
    grid = np.column_stack([np.zeros(2), margins.min(1) - 1, np.sort(margins, axis=1)])
    enable = (margins[:, None, :] > grid[:, :, None]).reshape(2, 26, 12, 2)
    if not enable[:, 1].all() or enable[:, -1].any():
        raise ValueError("Missing endpoints")
    y = io.load(replay.DEST, PINS[6660])
    # Last axis gives activation gain over off, and lost correct answers.
    base = np.empty((2, 2, 4, 2))
    by = np.empty((2, 2, 4, 2, 39, 12, 2))
    for m, s, c, g in np.ndindex(base.shape):
        ids = idx[c, g].ravel()
        groups = pair[ids]
        hit = u[m, s, 0, :, c, g].reshape(39, -1)
        right = u[m, s, 1, :, c, g].reshape(39, -1) == 1 - 2 * key[ids]
        e = edge[c, g].ravel()
        base[m, s, c, g] = 0.61375 + 0.21375 * np.mean(hit[1] * e)
        for h in range(39):
            gain = 0.21375 * e * (hit[h] - hit[1])
            damage = right[1] & ~right[h]
            by[m, s, c, g, h, :, 0] = np.bincount(
                groups, weights=gain, minlength=12
            ) / len(ids)
            by[m, s, c, g, h, :, 1] = np.bincount(groups[damage], minlength=12) / len(
                ids
            )
    point = np.einsum("mscghpr,mtpr->mscghtr", by, enable)
    point[..., 0] += base[..., None, None]
    for k, metric in enumerate(("rate", "lost")):
        expected = y[metric][:, :, 0].transpose(0, 1, 3, 4, 2)
        np.testing.assert_allclose(point[..., 0, k], expected, atol=1.0e-12, rtol=0)
    return {
        "run": 6663,
        "registration": REG,
        "sources": [PINS[i] for i in (6591, 6596, 6598, 6647, 6658, 6660, 6661)],
        "layout": "Point by model, seed, scenario, population, reader, threshold, metric (reward, loss). First threshold is zero. The next accepts all. The last rejects all. Duplicated cuts are harmless. By-pair stores additive reward increments over base and absolute loss.",
    }, {"grid": grid, "enable": enable, "point": point, "base": base, "by": by}


if __name__ == "__main__":
    io.save(DEST, *report())
