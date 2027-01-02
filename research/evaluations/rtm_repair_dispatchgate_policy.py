"""R6904. Fall back to the stronger probe when two display orders disagree."""

import numpy as np
import rtm_repair_dispatch_data as prev
import rtm_repair_dispatch_policy as policy

io, PINS = prev.io, prev.PINS
REG = "e3575f1ff4fd90bb5bf65ee7b538d824d47c79e5"
METHODS = prev.READERS[:5]


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-dispatchgate-{label}.json"


DEST = file(6904, "policy")


def individual(run, lexical):
    def diff(x):
        return x[..., 0].astype(float) - x[..., 1]

    def written(z):
        v = diff(z)
        return (v[:, :, 2] - v[:, :, 1]) / 2

    g = run["gradient"][48:].astype(float)
    tangent = (g[:, :, 0] - g[:, :, 1]) @ run["unit"][1].astype(float)
    orientation = np.array([1, -1])
    return np.stack(
        [
            written(run["signed"]) * orientation,
            tangent * orientation,
            diff(run["route"]) * orientation,
            written(run["literal"]) * orientation,
            np.repeat(lexical[:, None], 2, axis=1),
        ]
    )


def decide(values):
    if values.shape != (5, 48, 2) or not np.isfinite(values).all():
        raise ValueError("Missing opposite-order decision")
    same = (values.min(-1) > 1e-12) | (values.max(-1) < -1e-12)
    first = values[..., 0] > 0
    choose = np.where(first[..., None], prev.SIGNS[:, 0], prev.SIGNS[:, 1])
    choices = np.stack(
        [np.where(same[..., None], choose, prev.SIGNS[:, s]) for s in (0, 1)], axis=1
    )
    return same, choices.astype(np.int8)


def report():
    data = io.load(prev.DEST, PINS[6898])
    original = io.load(policy.DEST, PINS[6901])
    lex = policy.lexical(data["route"][48:, 0])
    v = np.stack(
        [
            individual(io.load(prev.file(n, m), PINS[n]), lex)
            for n, m in enumerate(prev.MODELS, 6899)
        ]
    )
    np.testing.assert_allclose(
        v[:, :2].mean(-1), original["score"][:, :2, :, 2], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        v[:, 3].mean(-1), original["score"][:, 3, :, 2], rtol=0, atol=1e-12
    )
    ok, choice = zip(*(decide(x) for x in v), strict=True)
    return {
        "run": 6904,
        "registration": REG,
        "sources": [PINS[n] for n in (6898, 6899, 6900, 6901)],
        "methods": METHODS,
        "layout": "Per-display preference for canonical first tool. Choice by model, method, strong side, request and canonical pair. Same statuses are returned exactly. No validation labels.",
    }, {"values": v, "agree": np.stack(ok), "choice": np.stack(choice)}


if __name__ == "__main__":
    io.save(DEST, *report())
