"""R6389. Check the transfer score using signed correlations and separate masses."""

import numpy as np
import rtm_repair_cause_check as check
import rtm_repair_transfer_score as score

io = score.io
PINS = score.PINS
DEST = score.channel.file(6389, "verify")


def direction_readers(p, topic):
    # Average over the text cross product with direction 0 as the reference.
    align = np.sign(p["score"][:, :, p["head"]]) * (1 - 2 * topic[:, None])
    return align.mean(-2)


def recompute(c, z, b, v, reader, w):
    # Collect the signed mass by action and answer independently of the stored
    # output table. 0.8275 if the high-risk action is picked, 0.4 otherwise.
    diff = w * (1 - 2 * z["target"])
    row = np.zeros((*reader.shape[:-1], 6, 3))
    for branch in range(17):
        if branch:
            act, bit = divmod(branch - 1, 2)
            keep = c["answers"][act] == bit
            policy = np.vstack([np.zeros(len(w)), b["policy"][:, :, act]])
        else:
            keep = np.ones(len(c["kind"]), bool)
            policy = np.zeros((6, len(w)))
            policy[0] = 1
        signed = np.stack(
            [diff[:, keep & (c["kind"] == k)].sum(1) for k in range(3)], axis=1
        )
        coeff = policy.T[:, :, None] * signed[:, None, :]
        for part, ix in enumerate(v["index"]):
            ids = np.flatnonzero(score.policy.PART == part)
            chosen = reader[:, :, ids][..., ix[branch]]
            row[:, :, ids] += np.einsum("msar,rhk->msahk", chosen, coeff, optimize=True)
    result = 0.61375 + 0.21375 * row * 3
    return np.concatenate([result.mean(-1, keepdims=True), result], -1)


def report():
    c, z, b, v, _, p = score.inputs()
    raw = io.load(score.DEST, PINS[6388])
    # Derive topic solely from the opposite positions in each frozen pair.
    topic = np.zeros(48, int)
    topic[raw["pairs"][:, 1]] = 1
    np.testing.assert_array_equal(topic, raw["topic"])
    reader = direction_readers(p, topic)
    rates = np.stack(
        [
            recompute(c, z, b, v, reader, check.reweight(c, z, e / 20, r / 10))
            for e, r in score.GRID
        ],
        axis=3,
    )
    error = abs(rates - raw["rate"])
    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rates[:, :, 2], 0.61375, rtol=0, atol=1e-12)
    # Independent product identity for each separable direct reader.
    old = io.load(score.shift.DEST, PINS[6381])
    direct = (np.sign(p["base"]) * (1 - 2 * topic)).mean(-1)
    orig = io.load(score.channel.balance.mixed.DEST, PINS[6378])
    nominal = np.vstack([orig["rate"][0, 0], b["nominal"]])
    direction = np.concatenate(
        [nominal[None], np.concatenate([old["rate"][:, :1], old["rate"]], axis=1)],
        axis=0,
    )
    product = 0.61375 + 0.4275 * direct[:, :, None, None, None] * (direction - 0.5)
    # R6381 does not include the skip policy.
    mask = np.ones((5, 6), bool)
    mask[1:, 0] = False
    factor_error = abs(rates[:, :, 3:7] - product[:, None])[:, :, :, mask, :]
    np.testing.assert_allclose(factor_error, 0, rtol=0, atol=1e-12)
    return {
        "run": 6389,
        "registration": score.channel.REG,
        "sources": [PINS[i] for i in (6378, 6380, 6381, 6383, 6387, 6388)],
        "layout": "Branch score absolute errors, independent factorization errors for four direct readers where direction rates are available, signed text accuracy, mean signed choices by write.",
    }, {"error": error, "factorError": factor_error, "text": direct, "reader": reader}


if __name__ == "__main__":
    io.save(DEST, *report())
