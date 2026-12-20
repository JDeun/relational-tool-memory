"""R5928. Replay the new tools and independently integrate the conditional forecasts."""

import numpy as np
import rtm_concordance_score as score
import rtm_identifier_verify as replay

plan = score.plan
pins = plan.pins


def enumerate_cost(prob, mask, obs, truth):
    # Sum expected loss directly at each of all 4096 alerts. A paid check
    # conditions on the true mapping, never on the target request.
    tools = np.zeros((4, 12))
    states = obs["grid"]
    weights = obs["weight"]
    for t in range(12):
        q = np.where(states[:, t, None], 0.5, 0.1)
        ids = slice(4 * t, 4 * t + 4)
        forecasts = prob[:, ids]
        untested = forecasts[0] + q * (forecasts[1] - forecasts[0])
        for rule in range(4):
            paid = mask[rule, :, t, None]
            subtotal = paid * (0.04 / 4)
            for flip, p in enumerate((1 - q, q)):
                used = (
                    untested if rule >= 2 else np.where(paid, forecasts[flip], untested)
                )
                subtotal = subtotal + p * (used - truth[0, flip, ids]) ** 2
            tools[rule, t] = weights @ subtotal.mean(-1)
    return tools


def main():
    data = plan.data
    _, raw, _, x = data.report()
    replay.compare(data.DEST, plan.initial.OBS, raw)
    replay.compare(data.TEXT, pins[5922], x)
    a = plan.initial.report()[1]
    replay.compare(plan.initial.DEST, pins[5925], a)
    v = plan.report()[1]
    replay.compare(plan.DEST, pins[5926], v)
    _, r = score.report()
    replay.compare(score.DEST, pins[5927], r)
    for i in range(2):
        print(5923 + i, pins[5923 + i])
        for j in range(len(plan.ARMS)):
            expected = enumerate_cost(v["prob"][i, j], v["mask"][i, j], a, r["truth"])
            np.testing.assert_allclose(expected, r["tool"][i, j], atol=1e-12, rtol=0)
    print(
        "Verified seven archives and 672 tool costs across all observable alert patterns."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
