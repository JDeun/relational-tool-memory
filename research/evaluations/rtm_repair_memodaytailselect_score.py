"""R9516. Isolate question selection from how often the reader is enabled."""

import numpy as np
from rtm_repair_memodaytwinnative_score import contrasts

GATES = ("original", "expanded", "open", "closed", "randomOriginal", "randomExpanded")
ROUTES = ("shift", "linear", "avgX", "avgZ")


def contexts(policy, labels, tick, truth):
    """Average paired worlds while retaining the two sites for each context."""
    opened, closed, margin = (policy[k] for k in ("opened", "closed", "margin"))
    n = len(tick)
    if (
        opened.shape != (2, 4, 9, 16, 16)
        or closed.shape != (2, 16, 16)
        or opened.dtype != np.bool_
        or closed.dtype != np.bool_
        or margin.shape != (2, 2, 16, 16)
        or not np.isfinite(margin).all()
        or labels.shape != (16, 16, 2)
        or tick.shape != (n, 2, 32)
        or truth.shape != tick.shape
        or not np.isin(tick, np.arange(9)).all()
        or not np.isin(truth, (-1, 1)).all()
    ):
        raise ValueError("Invalid paired reader inputs")
    use = margin > 0
    accuracy = (use == (labels[..., 0] != labels[..., 1])).mean((-2, -1))
    lang = np.arange(16) // 4 % 2
    rate = np.stack([use[..., lang == k].mean((-2, -1)) for k in range(2)], axis=-1)
    side = (truth < 0).astype(np.intp)
    ctx = np.arange(32) % 16
    out = np.empty((2, 4, 6, n, 16))
    for i in range(2):
        # Sampling a fixed number of items without replacement gives every
        # item within a language this inclusion probability. Keep it fixed
        # when bootstrapping the panel's expected correct counts.
        weight = np.empty((6, 16, 16))
        weight[:2] = use[i]
        weight[2:4] = np.array([1, 0])[:, None, None]
        weight[4:] = rate[i][:, None, lang]
        fallback = (closed[i, ..., None] == labels).astype(float)
        for j in range(4):
            allowed = opened[i, j, ..., None] == labels
            table = fallback.sum(-2) + np.einsum(
                "gci,tcis->gtcs", weight, allowed - fallback
            )
            hits = table[:, tick, ctx, side].reshape(6, n, 2, 2, 16)
            out[i, j] = hits.sum(-2).mean(-2)
    return out, accuracy, rate


def paired(context):
    """Use R9461 paired draws for both selection effects and the feature change."""
    lhs = context[:, :, [0, 1, 1]]
    rhs = context[:, :, [4, 5, 0]]
    gain, ci = contrasts(np.stack((lhs, rhs), axis=3))
    return gain[..., 1], ci[..., 1, :]


def gates(accuracy, gain, ci):
    passes = (gain >= 8) & (ci[..., 0] > 0)
    return passes[..., :2], passes[..., 2] & (accuracy[:, 1:] >= accuracy[:, :1])


def report():
    import rtm_repair_memodaytailgate_fit as gate
    import rtm_repair_memodaytailpair_data as pair
    import rtm_repair_memodaytailselect_fit as m

    labels = pair.focus.labels(pair.read(9482)["index"]).reshape(16, 16, 2)
    context, accuracy, rate = contexts(
        m.read(9515),
        labels,
        pair.read(9490)["tick"][0, 0, :, :, 1],
        pair.read(9483)["truth"],
    )
    baseline = gate.read(9499)["context"][:, 0, 0]
    np.testing.assert_array_equal(
        context[:, :, 0], np.take(baseline, [0, 3, 4, 5], axis=1)
    )
    gain, ci = paired(context)
    selective, improved = gates(accuracy, gain, ci)
    return {
        "run": 9516,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9482, 9483, 9490, 9499, 9515)],
        "seed": 946101,
        "routes": ROUTES,
        "gates": GATES,
        "layout": (
            "Independent stale DP. Context counts by model, route, gate, history, context. "
            "Comparisons are original and expanded vs each matched random expectation, "
            "then expanded vs original. Paired 95% intervals over histories and contexts. "
            "Accuracy and rate refer to the two relevance predictions, rate by language."
        ),
    }, {
        "context": context,
        "mean": context.sum(-1).mean(-1),
        "gain": gain,
        "ci": ci,
        "rate": rate,
        "accuracy": accuracy,
        "selective": selective,
        "improved": improved,
    }


if __name__ == "__main__":
    import rtm_repair_memodaytailselect_fit as m

    m.io.save(m.file(9516, "score"), *report())
