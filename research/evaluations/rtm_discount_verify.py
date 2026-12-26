"""R5914. Recompute the grid and score with the two endpoint conditional means."""

import numpy as np
import rtm_discount_score as score
import rtm_identifier_verify as replay

plan = score.plan
io = score.io


def check(v, initial):
    # The expected score is affine in the error rate, conditional on the
    # historical count, true flip and fixed decisions. Collapse the rate first.
    _, weights = plan.prior.settings()
    mass = weights.sum(-1)
    rate = (weights @ plan.prior.GRID) / mass
    answers = initial["truth"]
    forecast = v["prediction"]
    np.testing.assert_array_equal(forecast[0][~v["mask"]], forecast[1][~v["mask"]])
    total = 0
    for flip, prior in enumerate((0.75, 0.25)):
        answer = answers[:, None, None, :, flip, :]
        for report in range(2):
            weight = mass * (rate if flip != report else 1 - rate)
            item = (forecast[report] - answer) ** 2 + 0.04 * v["mask"]
            total += prior * np.einsum("sh,ph...->sp...", weight, item)
    return total.reshape(2, 4, 3, 2, 2, 2, 12, 4).mean((5, 7))


def main():
    _, v = plan.report()
    replay.compare(plan.DEST, score.pins[5912], v)
    _, rows = score.report()
    replay.compare(score.DEST, score.pins[5913], rows)
    expected = check(v, io.load(score.old.DEST, score.pins[5910]))
    np.testing.assert_allclose(expected, rows["tool"], atol=1e-12, rtol=0)
    print(
        "Verified 2,424 candidate savings and 1,152 tool costs. Max cost error",
        np.max(abs(expected - rows["tool"])),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
