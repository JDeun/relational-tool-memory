"""R6292. Post-hoc bound for changing only which memory to trust."""

import numpy as np
import rtm_repair_center_score as score
import rtm_repair_stream_check as independent

policy = score.policy
io = score.io
PINS = score.PINS
DEST = score.data.file(6292, "bound")
SOURCE = "c8d43e66c96d49c602aba0242f7f4a63ac4d9dc6"


def value(p, b):
    """Four equiprobable linkages, binary source selection independent of topic."""
    return 0.6875 + 0.375 * (np.asarray(p) - 0.5) * np.asarray(b)


def ceiling(p, joint):
    p = np.asarray(p)
    q = np.asarray(joint)
    if (
        not np.all((p >= 0.5) & (p <= 1))
        or q.ndim != 3
        or q.shape[-1] != 2
        or not np.isfinite(q).all()
        or (q < 0).any()
        or not np.allclose(q.sum((1, 2)), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Expected accuracy at least chance and normalized joint law")
    # In the hidden condition, average joint mass *before* choosing the winner.
    pooled = q.mean(0).max(-1).sum()
    known = q.max(-1).sum(-1).mean()
    return value(p, pooled), value(p, known)


def report():
    x = io.load(policy.DEST, PINS[6289])
    y = io.load(score.DEST, PINS[6290])
    b = io.load(policy.train.DEST, PINS[6274])
    topic = y["topic"]
    q = independent.mass(b["test"])
    links = y["cases"]
    margin = x["semantic"][:, :, 3]
    if not (margin != 0).all() or not (b["probability"][:, 0] != 0.5).all():
        raise ValueError("Tie changes the action rule")
    pred = margin < 0
    acc = (pred == topic).mean(-1)
    hidden, known = ceiling(acc, q)
    pooled = q.mean(0)
    selected = (b["probability"][:, 0] > 0.5).astype(int)
    best = pooled.argmax(-1)
    oracle = q.argmax(-1)
    reliability = pooled[np.arange(64), selected].sum(-1)
    current = value(acc, reliability)
    np.testing.assert_allclose(current, y["pooled"][:, :, 3], rtol=0, atol=1e-12)

    # Check the bound by actually selecting the source for each observation
    # and evaluating both operations with the independent inspection formula.
    def inspect(source):
        return pred[..., None, None] ^ np.where(
            source[..., None, None, :], links[:, 0, None], links[:, 1, None]
        )

    def evaluate(source):
        return independent.expected(topic, links, inspect(source), q).mean((-3, -2))

    np.testing.assert_array_equal(inspect(selected), x["choice"][:, :, 3])
    np.testing.assert_allclose(evaluate(best).mean(-1), hidden, atol=1e-12, rtol=0)
    privileged = np.stack([evaluate(r)[..., i] for i, r in enumerate(oracle)], -1)
    np.testing.assert_allclose(privileged.mean(-1), known, atol=1e-12, rtol=0)
    step = 0.375 * reliability / len(topic)
    return {
        "run": 6292,
        "postHoc": SOURCE,
        "sources": [PINS[i] for i in (6274, 6289, 6290)],
        "models": policy.cal.policy.NAMES,
        "layout": "Fixed raw binary topic decision with uniform independent linkages. Chosen source may depend only on the six-bit history. Hidden maximizes over the joint mixture. Known grants the environment identity. Values by model and seed, source forecasts by history. Restricted to this selector family.",
    }, {
        "accuracy": acc,
        "current": current,
        "hidden": hidden,
        "known": known,
        "knownWorld": privileged,
        "reliability": reliability,
        "step": step,
        "selected": selected,
        "best": best,
        "oracle": oracle,
        "law": q,
        "hiddenGain": hidden - current,
        "knownGain": known - current,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
