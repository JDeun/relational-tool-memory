"""R5953. Actual endpoint costs for precommitted robust and nominal policies."""

import numpy as np
import rtm_reliance_guard as guard

p = guard.p
prior = guard.prior
DEST = p.data.file(5953, "switch-score")
RULES = ("guard", "fixedFilter", "select", "always", "skip")


def evaluate(ctx, chosen, q, strength, labels, weights):
    base = ctx[1]
    w, _ = p.policy.posterior(ctx[2], q[:, None, None])
    predictions = p.policy.mix(ctx[3], w)
    power = strength * chosen * (q != 0.5)[:, None, None]
    forecast = base[..., None, :] + power[..., None, None] * (
        predictions - base[..., None, :]
    )
    actual = labels[:, p.policy.fit.OTHER]
    truth = labels[..., None]
    expected = 0.0
    for is_error in range(2):
        y = np.where(truth, forecast[..., is_error, :], forecast[..., 1 - is_error, :])
        cost = np.square(y - actual).mean(-1) + chosen * (p.policy.PRICE / 3)
        expected = expected + np.einsum(
            "wh,ht->wt", weights[:, :, is_error], cost.mean(-1)
        )
    return expected


def comparisons(tool):
    # Worst mean is attained at an endpoint. Evaluate the actual matched
    # difference at each method's own worst endpoint (one per aggregate).
    mean = tool.mean(-1)
    index = mean.argmax(-1)
    worst = np.take_along_axis(tool, index[..., None, None], axis=-2).squeeze(-2)
    diff = worst - worst[:, :, :, :1]
    delta, se, passes = prior.release.risk.compare(diff)
    d, s, beats = prior.release.risk.compare(worst[:, :, :, 0] - worst[:, 0:1, :, 0])
    # Guard vs nominal select and skip in both models, then joint vs controls.
    screen = passes[:, :, :, [2, 4]].all(axis=(0, 3))
    return {
        "mean": mean,
        "maxEndpoint": index,
        "worst": worst.mean(-1),
        "delta": delta,
        "se": se,
        "passes": passes,
        "controlDelta": d,
        "controlSE": s,
        "beats": beats,
        "screen": screen,
        "joint": screen[0] & beats[:, 1:].all(axis=(0, 1)),
    }


def compute(v, a, labels, old):
    mass = guard.policy.trust.worlds()["mass"]
    ends = prior.endpoints(mass[1], mass[4]).transpose(2, 0, 1)
    np.testing.assert_allclose(ends.mean(0), mass[3], rtol=0, atol=1e-14)
    if ends.min() < 0:
        raise ValueError("Negative outcome mass")
    tool = np.empty((2, 4, 2, 5, 2, 24))
    active = np.zeros((2, 4, 2, 2))
    for i, j, k in np.ndindex(2, 4, 2):
        h = guard.BANDS[k]
        weights = np.stack([ends[0], (1 - h) * ends[0] + h * ends[1]])
        ctx = guard.context(v, i, j)
        for rule in range(2):
            idx = (i, j, k, rule)
            tool[idx] = evaluate(
                ctx,
                a["mask"][idx],
                a["reportRate"][idx],
                a["strength"][idx],
                labels,
                weights,
            )
            active[idx] = weights[0].sum(-1) @ a["mask"][idx].mean((1, 2))
        bounds = old["bounds"][i, j]
        tool[i, j, k, 2:4, 0] = bounds[..., 0]
        tool[i, j, k, 2:4, 1] = (1 - h) * bounds[..., 0] + h * bounds[..., 1]
        tool[i, j, k, 4] = old["skip"][i, j]
    return {"tool": tool, "active": active, **comparisons(tool)}


def report():
    a = p.io.load(guard.DEST, p.PINS[5952])
    for key, value in guard.report()[1].items():
        np.testing.assert_array_equal(a[key], value)
    v = p.io.load(p.DEST, p.PINS[5946])
    r = p.io.load(prior.release.DEST, p.PINS[5947])
    old = p.io.load(prior.DEST, p.PINS[5951])
    out = compute(v, a, r["truth"], old)
    return {
        "run": 5953,
        "registration": prior.REG,
        "sources": [p.PINS[n] for n in (5946, 5947, 5951, 5952)],
        "arms": [guard.policy.ARMS[j] for j in prior.ARMS],
        "bands": guard.BANDS,
        "rules": RULES,
        "axes": "tool=model,arm,band,rule,endpoint,tool. worst omits endpoint and tool. active=model,arm,band,first two rules.",
    }, out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p.io.save(DEST, *report())
