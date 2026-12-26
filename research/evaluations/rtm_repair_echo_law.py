"""R6926. Passive equivalence and one-intervention likelihood by cause."""

import numpy as np
import rtm_repair_echo_data as src

io, PINS = src.io, src.PINS
DEST = src.file(6926, "law")


def latent():
    # Denominator 2400 for each cause. Target, observed pair and leakage.
    count = np.zeros((2, 4, 4, 2), dtype=np.int64)
    for t, (a, b) in enumerate(src.SIGNS.tolist()):
        for j, (u, v) in enumerate(src.SIGNS.tolist()):
            ch = 9 if a == u else 1
            if a == b:
                count[0, t, j, 0] = 30 * ch * (3 if b == v else 1)
            count[1, t, j, 0] = 3 * ch * (11 if b == v else 1)
            count[1, t, j, 1] = 2 * ch * 12 * int(u == v)
    np.testing.assert_array_equal(count.sum((1, 2, 3)), [2400, 2400])
    passive = count.sum((1, 3))
    np.testing.assert_array_equal(passive[0], passive[1])
    accuracy = np.einsum("ctol,toj->cj", count, src.SIGNS[:, None] == src.SIGNS[None])
    np.testing.assert_array_equal(accuracy, [[2160, 1800], [2160, 1800]])
    return count


def channels(count, state):
    # Conditional on X=(+,+) or (+,-), respectively. The older two
    # episodes and current observation share only the cause.
    mass = np.zeros((2, 10, 2))
    first = np.zeros((2, 10, 2, 2))
    mu = np.zeros((2, 2))
    for cause in (0, 1):
        now = count[cause, :, 2].sum(1).astype(float)
        now /= now.sum()
        mu[cause] = now @ src.SIGNS
        p = mass[cause]
        p[0, 1] = 1
        p[1, int(state[2, 0, 1] > 0)] = 1
        for i, j in enumerate((3, 2)):
            archived = count[cause, :, j].astype(float)
            archived /= archived.sum()
            for t, leak in np.ndindex(4, 2):
                q = archived[t, leak]
                if not q:
                    continue
                response = state[i, leak, 2]
                if response == 0:
                    raise ValueError("Missing intervention")
                p[2 + i, int(response > 0)] += q
                for slot in (0, 1):
                    p[4 + 2 * i + slot] += q * np.where(
                        np.array([-1, 1]) == src.SIGNS[t, slot], 0.75, 0.25
                    )
        first[cause, :8] = p[:8, :, None] * mu[cause]
        for t, slot in np.ndindex(4, 2):
            q = now[t] * np.where(np.array([-1, 1]) == src.SIGNS[t, slot], 0.75, 0.25)
            p[8 + slot] += q
            first[cause, 8 + slot] += q[:, None] * src.SIGNS[t]
    np.testing.assert_allclose(mass.sum(-1), 1, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        first.sum(2), np.broadcast_to(mu[:, None], (2, 10, 2)), rtol=0, atol=1e-14
    )
    return mass, first, mu


def report():
    data = io.load(src.DEST, PINS[6925])
    count = latent()
    mass, first, mu = channels(count, data["state"])
    # Best possible one-signal cause identification with a fair prior.
    identification = mass.max(0).sum(-1) / 2
    return {
        "run": 6926,
        "registration": src.REG,
        "sources": [PINS[6925]],
        "actions": src.ACTIONS,
        "layout": "Integer weights by L/E, latent pair, response pair and leak. Conditional masses by cause, action, signal (-,+). First is E[Y times signal indicator] by A/B. mu conditions on current (+,-). Identification is a cause classification ceiling.",
    }, {
        "count": count,
        "passive": count.sum((1, 3)),
        "mass": mass,
        "first": first,
        "mu": mu,
        "identification": identification,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
