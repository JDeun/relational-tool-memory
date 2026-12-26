"""R6668. Sweep matched residual strength before answering either role."""

import numpy as np
import rtm_repair_orderprobe_grid as grid

old = grid.old
io = grid.io
data = grid.data
PINS = data.PINS
REG = "38f6d7af4d58c9925a14a0ada4ee0f490e200dd1"
DEST = data.file(6668, "strength")
STRENGTH = np.arange(41) / 20


def choices(raw, full):
    v = raw + STRENGTH[:, None] * (full - raw)
    v[20] = full
    return np.sign(v)


def report():
    prev = io.load(grid.DEST, PINS[6663])
    ids = io.load(old.policy.prior.replica.trust.DEST, PINS[6591])["ticket"][
        list(old.policy.prior.CONDITIONS)
    ]
    edge = io.load(old.old.old.DEST, PINS[6596])["edge"][
        list(old.policy.prior.CONDITIONS)
    ]
    key = io.load(old.prior.previous.DEST, PINS[6598])["literalGold"][:, 0]
    mapping = io.load(data.file(6661, "verify"), PINS[6661])["mapping"]
    pair = (mapping[:48] - 12) // 2
    add = np.empty((2, 2, 4, 2, 2, 41, 12, 2))
    for m, name in enumerate(("qwen", "gemma")):
        packet = io.load(old.data.file(6645 + m, "apply-" + name), PINS[6645 + m])
        for s, c, g, h in np.ndindex(2, 4, 2, 2):
            row = ids[c, g].ravel()
            groups = pair[row]
            for r, role in enumerate(("action", "literal")):
                raw = packet[role + "_base"][row]
                full = packet[role + "_external"][s, h, c, g].ravel()
                signs = choices(raw, full)
                if r:
                    target = 1 - 2 * key[row]
                    diff = (np.sign(raw) == target) & (signs != target)
                else:
                    diff = 0.21375 * edge[c, g].ravel() * (signs - np.sign(raw))
                add[m, s, c, g, h, :, :, r] = np.stack(
                    [np.bincount(groups, weights=x, minlength=12) for x in diff]
                ) / len(row)
    np.testing.assert_array_equal(add[..., 0, :, :], 0)
    np.testing.assert_allclose(
        add[..., 20, :, :], prev["by"][..., 36:38, :, :], atol=1e-12, rtol=0
    )
    point = np.einsum("mscghkpr,mtpr->mscghktr", add, prev["enable"])
    point[..., 0] += prev["base"][..., None, None, None]
    np.testing.assert_allclose(
        point[..., 20, :, :], prev["point"][..., 36:38, :, :], atol=1.0e-12, rtol=0
    )
    return {
        "run": 6668,
        "registration": REG,
        "sources": [PINS[n] for n in (6591, 6596, 6598, 6645, 6646, 6661, 6663)],
        "layout": "Model, seed, condition, population, linear/tanh, scale, pair or cut, reward and literal damage. Contributions are relative to off. One multiplier for both roles.",
    }, {"scale": STRENGTH, "by": add, "point": point}


if __name__ == "__main__":
    io.save(DEST, *report())
