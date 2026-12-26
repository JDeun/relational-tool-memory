"""R6058. Verify matching and reconstruct late costs without stored rejection tables."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_trace_restart_score as score

feed = score.feed


def verify(v, z):
    state = z["state"]
    np.testing.assert_array_equal(state[0, :, :16], state[1, :, :16])
    np.testing.assert_array_equal(np.isin(state[0], [1, 2]), np.isin(state[1], [1, 2]))
    if np.min(np.count_nonzero(np.isin(z["high"], [1, 2]), axis=-1)) < 80:
        raise ValueError("Variable second-check price")
    c = v["choice"]
    np.testing.assert_array_equal(v["prob"] * 4.60006561 + 0.65 < 2.4, c)
    np.testing.assert_array_equal(c[:, :, 0, :, 0], c[:, :, 1, :, 0])
    x = state[:, :, 16:]
    wrong = (x == 0) | (x == 3)
    first = np.argmax(~wrong, axis=-1)
    checked = np.take_along_axis(x, first[..., None], axis=-1)
    shared = ((x != checked) & ~wrong).sum(-1)
    cost = np.where(c, shared + 0.65, wrong.sum(-1))
    np.testing.assert_allclose(cost, z["loss"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(cost.sum((-2, -1)) / 4096, z["cost"], rtol=0, atol=1e-12)
    contrast = (c[:, :, 1].sum(-1) - c[:, :, 0].sum(-1)) / 8
    avg = contrast.sum(-1) / 512
    se = np.sqrt(((contrast - avg[..., None]) ** 2).sum(-1) / (511 * 512))
    np.testing.assert_allclose(avg, z["delta"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(se, z["se"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(
        z["pass"], (avg[:, 0] >= 0.2) & (avg[:, 0] > 2 * se[:, 0])
    )
    for j, mask in enumerate([z["strong"], ~z["strong"]]):
        np.testing.assert_allclose(
            z["split"][:, :, j],
            (c[:, :, 1] * mask).sum((-1, -2)) / mask.sum(),
            rtol=0,
            atol=1e-12,
        )
    return float(np.max(abs(cost - z["loss"])))


def main():
    for n, module in ((6053, feed), (6056, score.plan), (6057, score)):
        replay.compare(module.DEST, score.PINS[n], module.report()[1])
    v = score.io.load(score.plan.DEST, score.PINS[6056])
    z = score.io.load(score.DEST, score.PINS[6057])
    print("Matched decisions", v["choice"].size, "max loss gap", verify(v, z))


if __name__ == "__main__":
    main()
