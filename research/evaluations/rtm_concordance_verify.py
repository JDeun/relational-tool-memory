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


def training_tokens(i, x, v):
    data = plan.data
    prev = plan.io.load(
        data.prior.file(5904 + i, "attention-" + plan.p.MODELS[i]), pins[5904 + i]
    )
    spans = np.split(prev["tokens"], np.cumsum(prev["lengths"])[:-1])
    indices = data.practice()[x["gradientMask"]]
    np.testing.assert_array_equal(v["gradLengths"], prev["lengths"][indices])
    np.testing.assert_array_equal(
        v["gradTokens"], np.concatenate([spans[j] for j in indices])
    )


def audit_selection(p, mask, grid):
    power = ((p[0] - p[1]) ** 2).reshape(12, 4).sum(-1)
    criterion = np.array([0.1 * (1 - 0.1), 0.25])[grid] * power
    for values, row in zip(criterion, mask, strict=True):
        ids = sorted(
            (j for j, value in enumerate(values) if value > 0.04),
            key=lambda j: -values[j],
        )
        if sorted(ids[:3]) != np.flatnonzero(row).tolist():
            raise ValueError("Unexpected inspection or tie order")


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
        training_tokens(i, x, plan.read(i, x)[0])
        print(5923 + i, pins[5923 + i])
        for j in range(len(plan.ARMS)):
            audit_selection(v["prob"][i, j], v["mask"][i, j, 0], a["grid"])
            expected = enumerate_cost(v["prob"][i, j], v["mask"][i, j], a, r["truth"])
            np.testing.assert_allclose(expected, r["tool"][i, j], atol=1e-12, rtol=0)
    print(
        "Verified seven archives and 672 tool costs across all observable alert patterns."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
