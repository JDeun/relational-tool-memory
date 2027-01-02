"""R6573. Localize changes to conflict and agreement using observed evidence only."""

import numpy as np
import rtm_repair_tied_score as score

io = score.io
PINS = score.PINS
policy = score.policy
DEST = score.data.file(6573, "conflict")
SPLITS = ("agree", "conflict", "zero")
PAIRS = ((5, 0), (5, 3), (5, 4), (1, 0), (3, 2), (2, 0))


def report():
    y = io.load(score.DEST, PINS[6571])
    v = io.load(score.stream.mass.previous.score.channel.DEST, PINS[6412])
    t = io.load(policy.trust.DEST, PINS[6567])
    xy = v["part"][t["observed"]].sum(-1)[None] * t["weight"]
    direction = xy[..., 0] * xy[..., 1]
    pick = np.stack([direction < 0, direction > 0, direction == 0], 1)
    np.testing.assert_array_equal(pick.sum(1), np.ones_like(direction))
    u = io.load(policy.DEST, PINS[6570])["choice"][:, :, :, 0]
    rows = []
    for h, k in PAIRS:
        diff = u[:, :, h] - u[:, :, k]
        gain = 0.21375 * diff * y["edge"]
        np.testing.assert_allclose(
            gain.mean((-2, -1)),
            y["rate"][:, :, h, 0] - y["rate"][:, :, k, 0],
            atol=1e-12,
            rtol=0,
        )
        entries = [diff != 0, gain > 0, gain < 0, gain]
        rows.append(
            np.stack(
                [(b[:, :, None] * pick[:, None]).mean((-2, -1)) for b in entries], -1
            )
        )
    return {
        "run": 6573,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6412, 6567, 6570, 6571)],
        "splits": SPLITS,
        "pairs": PAIRS,
        "layout": "Share by model, split, scenario and group. Breakdown by model, seed, write pair, split, scenario, group and metric. Entries are switched, better, worse and expected success delta with the full path length as denominator. Empty splits contribute zero.",
    }, {"share": pick.mean((-2, -1)), "breakdown": np.stack(rows, 2)}


if __name__ == "__main__":
    io.save(DEST, *report())
