"""R6358. Compare one perfect common record audit to one extra current check."""

import numpy as np
import rtm_repair_dual_trust as trust

verify = trust.verify
io = trust.io
PINS = trust.PINS
DEST = trust.data.file(6358, "reuse")
SIZES = np.array([1, 4, 16, 64, 256])


def threshold(gain):
    # Strictly better even if the single extra action always repairs one failure.
    finite = gain > 1e-14
    result = np.full(np.shape(gain), -1, dtype=np.int64)
    reciprocal = 1 / gain[finite]
    nearest = np.rint(reciprocal)
    result[finite] = (
        np.floor(
            np.where(abs(reciprocal - nearest) < 1e-9, nearest, reciprocal)
        ).astype(np.int64)
        + 1
    )
    return result


def report():
    a = io.load(trust.data.DEST, PINS[6347])
    s = io.load(verify.score.DEST, PINS[6354])
    z = io.load(trust.DEST, PINS[6357])
    law = io.load(trust.policy.previous.ex.dev.DEST, PINS[6311])["law"].mean(0)
    values = []
    for prob, choices in zip(z["error"], z["choice"], strict=True):
        two = []
        for bit in range(2):
            rate = verify.success(choices[bit], s["topic"], a["cases"], law, s["rates"])
            two.append(rate.mean((-1, -2)))
        values.append((1 - prob) * two[0] + prob * two[1])
    values = np.stack(values)
    np.testing.assert_allclose(
        values[:, 3], np.broadcast_to(s["mean"], values[:, 3].shape), atol=1e-12, rtol=0
    )
    best = values[:, :3].max(1)
    gain = values[:, 3] - best
    uniform = best[..., None] + (1 - best[..., None]) / SIZES
    ceiling = np.minimum(1.0, best[..., None] + 1 / SIZES)
    first = threshold(gain)
    wins = values[:, 3, ..., None] > ceiling + 1e-14
    np.testing.assert_equal(wins, (first[..., None] > 0) & (SIZES >= first[..., None]))
    return {
        "run": 6358,
        "registration": trust.REG,
        "sources": [PINS[k] for k in (6311, 6347, 6354, 6357)],
        "layout": "Scores by last-bit error, mode, model, seed and method. Ceiling and uniform append sharing group size after dropping mode. First is the strict threshold vs the ceiling (-1 if never). Only that one checked current request can change.",
    }, {
        "values": values,
        "best": best,
        "gain": gain,
        "sizes": SIZES,
        "uniform": uniform,
        "ceiling": ceiling,
        "winner": values[:, :3].argmax(1),
        "first": first,
        "wins": wins,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
