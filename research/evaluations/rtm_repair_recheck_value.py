"""R6508. Isolate conflict gains from checking the right or opposite topic."""

import numpy as np
import rtm_repair_recheck_detect as detect

score = detect.score
policy = detect.policy
io = policy.io
PINS = policy.PINS
DEST = policy.match.file(6508, "value")
HEADS = (0, 30)


def contribution(choices, inspect, gate, target, cond):
    # Tally contribution over all requests, including inactive ones, not
    # conditional improvement within a subset. Population axis is retained.
    edge = np.where(target[:, None, None, None] == 0, cond[..., 0], -cond[..., 1])
    n = choices.shape[0] * choices.shape[-1] * choices.shape[-2]
    z = np.zeros((3, choices.shape[1], 2))
    for j, flip in enumerate(policy.FLIPS):
        ix = np.arange(4) ^ flip
        change = choices - choices[..., ix]
        repaired = inspect[3:6, ..., ix, j]
        credit = 0.21375 * 0.2 * edge * change * gate[:, None, None, None]
        for h, mask in enumerate((target == j, target != j)):
            z[..., h] += (
                np.einsum(
                    "ktgdv,tgdv,t->kg",
                    repaired,
                    credit,
                    mask.astype(float),
                    optimize=False,
                )
                / n
            )
    return z


def report():
    k, u, sign, c = score.core.inputs()
    check = io.load(policy.DEST, PINS[6504])["inspect"]
    result = io.load(score.DEST, PINS[6505])["values"]
    read = io.load(detect.DEST, PINS[6507])["detect"]
    np.testing.assert_allclose(read[:, :, 3:5], read[:, :, [5, 5]], atol=1e-12, rtol=0)
    if policy.prior.HEADS[HEADS[1]] != "routeHalf":
        raise ValueError("Expected single fixed direct control")
    gain = []
    for m in range(2):
        gate = k["gate"][m, 0, 0]
        gain.append(
            [
                [contribution(row[h], check[m], gate, u["topic"], c) for h in HEADS]
                for row in sign[m]
            ]
        )
    z = np.stack(gain)
    y = np.take(result[:, 2, ..., 0], HEADS, axis=3)
    actual = (y[:, 3:6] - y[:, 7:8]).transpose(0, 2, 3, 1, 4)
    error = abs(z.sum(-1) - actual)
    np.testing.assert_allclose(error, 0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        (z[:, :, :, 0] + z[:, :, :, 1]) / 2, z[:, :, :, 2], atol=1e-12, rtol=0
    )
    delta = z[:, :, :, 0] - z[:, :, :, 1]
    np.testing.assert_allclose(delta[..., 0], 0, atol=1e-12, rtol=0)
    return {
        "run": 6508,
        "registration": detect.REG,
        "freeze": score.core.score.FREEZE,
        "sources": [
            PINS[n] for n in (6441, 6462, 6466, 6469, 6470, 6498, 6504, 6505, 6507)
        ],
        "heads": HEADS,
        "layout": "Contributions to total gain over no reread, by model, seed, head, conflict or agreement or half, population, checked source matches requested topic or not. Difference is conflict minus agreement.",
    }, {"gain": z, "delta": delta, "error": error}


if __name__ == "__main__":
    io.save(DEST, *report())
