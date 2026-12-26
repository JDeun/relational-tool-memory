"""R6303. A tighter ceiling for pairs with opposite targets, verified by replay."""

import numpy as np
import rtm_repair_scope_limit as limit
import rtm_repair_scope_score as score
import rtm_repair_stream_check as reference

io = limit.io
PINS = limit.PINS
DEST = limit.policy.data.file(6303, "limit-check")


def paired(zero, pairs):
    if pairs.shape != (zero.shape[-1] // 2, 2) or not np.array_equal(
        np.sort(pairs.ravel()), np.arange(zero.shape[-1])
    ):
        raise ValueError("Pairs must partition the sample")
    one, two = zero[..., pairs[:, 0]], zero[..., pairs[:, 1]]
    return abs(one - two).sum(-1) / zero.shape[-1]


def report():
    y = io.load(score.DEST, PINS[6299])
    z = io.load(limit.center.DEST, PINS[6290])
    p = io.load(limit.policy.DEST, PINS[6298])
    d = io.load(limit.DEST, PINS[6302])
    for k, v in limit.report()[1].items():
        np.testing.assert_allclose(v, d[k], atol=1e-12, rtol=0)
    gap = y["pooled"][:, :, :3] - y["pooled"][:, :, limit.DIRECT]
    zero = d["zero"]
    signed = zero * (1 - 2 * y["topic"])
    np.testing.assert_allclose(gap, signed.mean(-1), rtol=0, atol=1e-12)
    pairs = y["pairs"]
    tight = paired(zero, pairs)
    # Exhibit a label assignment attaining every claimed bound. These
    # counterfactual keys are for the proof only, never model evaluation.
    for i, j, k in np.ndindex(*gap.shape):
        z0 = zero[i, j, k]
        best = (z0 < 0).astype(int)
        split = np.empty_like(best)
        split[pairs[:, 0]] = z0[pairs[:, 0]] < z0[pairs[:, 1]]
        split[pairs[:, 1]] = 1 - split[pairs[:, 0]]
        choices = p["choice"][i, j, [k, limit.DIRECT[k]]]
        for truth, expect in (
            (best, d["ceiling"][i, j, k]),
            (split, tight[i, j, k]),
            (y["topic"], gap[i, j, k]),
        ):
            value = reference.expected(truth, z["cases"], choices, z["law"]).mean(
                (1, 2, 3)
            )
            np.testing.assert_allclose(value[0] - value[1], expect, rtol=0, atol=1e-12)
    if (np.abs(gap) > tight + 1e-12).any() or (tight > d["ceiling"] + 1e-12).any():
        raise ValueError("Violated upper bound")
    return {
        "run": 6303,
        "registration": limit.REGISTER,
        "freeze": "f5387e65700a12852e074eb6af9c31b60f73dec1",
        "sources": [PINS[i] for i in (6290, 6298, 6299, 6302)],
        "layout": "Model, seed, internal arm. Matched direct comparison. Limited to the fixed action tables and the existing mixture of worlds.",
    }, {
        "gap": gap,
        "paired": tight,
        "unrestricted": d["ceiling"],
        "under": d["ceiling"] < 0.01,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
