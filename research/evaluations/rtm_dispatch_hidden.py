"""R5969. Paired ridge on final hidden states, with and without memory."""

import numpy as np
import rtm_dispatch_decision as d

REG = "05f01e71ed266c95bc1e59f089b86b368561fa5e"
DEST = d.file(5969, "hidden-plan")
ARMS = (
    "hidden",
    "frozen",
    "frozenCode",
    "frozenInputs",
    "joint",
    "external",
    "code",
    "always",
    "ignore",
)


def center(a):
    if len(a) != 104 or not np.isfinite(a).all():
        raise ValueError("Expected 104 finite rows")
    x = a.astype(float).reshape(104, -1)
    x -= x[:40].mean(0)
    scale = np.sqrt(np.sum(x[:40] ** 2) / 40)
    if not scale > 0:
        raise ValueError("Training block has no variation")
    return x / scale


def ridge(z, sign):
    if sign not in (1, -1):
        raise ValueError("Use positive or inverted histories")
    x = z[:40:2] - z[1:40:2]
    alpha = np.linalg.solve(x @ x.T + 0.25 * np.eye(20), np.full(20, sign * 2.0))
    return z @ (x.T @ alpha), alpha


def blocks(v, off, j):
    neutral = center(off)
    code = center(v["code"])
    inputs = center(v["features"])
    return (
        center(v["state"][j]),
        neutral,
        np.column_stack([neutral, code]) / np.sqrt(2),
        np.column_stack([neutral, inputs]) / np.sqrt(2),
    )


def load(i):
    name = d.feed.MODELS[i]
    v = d.io.load(d.file(5964 + i, "adapter-" + name), d.PINS[5964 + i])
    frozen = d.io.load(d.file(5962 + i, "dispatch-" + name), d.PINS[5962 + i])
    ids = np.argsort(d.feed.release.order()[0]).reshape(104, 2)[d.feed.shuffle()]
    return v, frozen["hidden"][ids]


def one(i):
    v, off = load(i)
    calib = np.argsort(d.feed.shuffle())[40:56]
    score = []
    weights = []
    for j, s in enumerate((1, -1, 1)):
        results = [ridge(z, s) for z in blocks(v, off, j)]
        score.append(np.stack([a[0] for a in results]))
        weights.append(np.stack([a[1] for a in results]))
    np.testing.assert_array_equal(score[0], score[2])
    prior = d.policy.margins(v, calib)

    def plan(first):
        raw = np.concatenate(
            (np.stack([score[first], score[1]], axis=1), prior["margins"][[0, 4, 6]])
        )
        y = np.outer([1.0, -1.0], np.tile([1.0, -1.0], 8))
        loss = np.logaddexp(
            0, -raw[:, :, calib][:, None] * d.policy.T[None, :, None, None] * y
        ).mean((2, 3))
        m = {"margins": raw, "scale": d.policy.T[loss.argmin(-1)], "validation": loss}
        return {**m, **d.policy.plan(m)}

    out = plan(0)
    restored = plan(2)
    for k in out:
        np.testing.assert_array_equal(out[k], restored[k])
    return {**out, "dual": np.stack(weights)}


def report():
    a, b = one(0), one(1)
    return {
        "run": 5969,
        "registration": REG,
        "models": d.feed.MODELS,
        "arms": ARMS,
        "sources": [d.PINS[n] for n in (5962, 5963, 5964, 5965)],
        "axes": "R5966 layout. dual=model,positive/negative/restored,first four readers,training pair.",
    }, {
        **{k: np.stack([a[k], b[k]]) for k in a},
        "history": d.policy.HISTORY,
        "q": d.policy.Q,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
