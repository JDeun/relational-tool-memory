"""R6066. Validate the information available at choice time and replay all costs."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_trace_audit as audit
import rtm_trace_suspend_detail as detail
import rtm_trace_suspend_gates as gates

score = detail.score
plan = score.plan
feed = score.feed
PINS = feed.PINS
io = feed.io


def validate(v, z, m):
    c = v["choice"]
    np.testing.assert_array_equal(
        v["prob"][:, :, 3, :, :17], v["prob"][:, :, 4, :, :17]
    )
    np.testing.assert_array_equal(
        c, v["prob"] * sum(0.7 * (1 - 0.3**t) for t in range(8)) + 0.65 < 2.4
    )
    np.testing.assert_array_equal(v["revision"][:, 0], v["revision"][:, 2])
    for key, value in gates.verify(z["pair"], z["rates"], c).items():
        np.testing.assert_array_equal(value, z[key])
    gap = audit.verify(z["state"], z["high"], c, z["pair"], z["rates"])
    # Rebuild the two sensitivity reads as well, independently count switches.
    combined = np.concatenate([c, v["bothAndHide"] < plan.CUT], axis=1)
    shared, separate = audit._rejections(z["state"])
    low = np.where(combined, shared + 0.65, separate)
    high = np.isin(z["high"], [1, 2]).sum(1)
    if np.any(high < 80):
        raise ValueError("Slack inspection budget")
    prices = (low.sum(-1) + (high - 80) * 0.65 + 464 * 0.06) / 384
    gap = max(gap, audit.verify(z["state"], z["high"], combined, prices, m["rates"]))
    np.testing.assert_allclose(prices.mean(-1), m["cost"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(low.mean(-2), m["groupCost"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(combined.sum(-2) / feed.N, m["use"], rtol=0, atol=1e-12)
    for col, side in enumerate((1, -1)):
        change = combined[:, :1].astype(int) - combined
        mask = change == side
        np.testing.assert_array_equal(mask.sum((-2, -1)), m["switches"][..., col])
        amount = np.where(mask, side * (separate - shared - 0.65), 0.0).sum(-1) / 384
        np.testing.assert_allclose(
            amount, m["contribution"][..., col], rtol=0, atol=1e-12
        )
    return gap


def main():
    for n, module in (
        (6059, feed),
        (6062, plan.audit),
        (6063, plan),
        (6064, score),
        (6065, detail),
    ):
        replay.compare(module.DEST, PINS[n], module.report()[1])
    x = io.load(feed.DEST, PINS[6059])
    v = io.load(plan.DEST, PINS[6063])
    z = io.load(score.DEST, PINS[6064])
    m = io.load(detail.DEST, PINS[6065])
    keys = np.tile(z["keys"], (5, 1, 1))
    counts = z["counts"].reshape(-1, 24, 2)
    inputs = x["query"][np.argsort(feed.order())].reshape(-1, 24, feed.WIDTH)
    err = audit.check_features(keys, counts, inputs, feed.pack)
    print(
        "Feature gap",
        err,
        "cost gap",
        validate(v, z, m),
        "primary stream costs",
        z["pair"].size,
        "with sensitivity",
        m["rates"].shape[1] * 2 * 5 * feed.N,
    )


if __name__ == "__main__":
    main()
