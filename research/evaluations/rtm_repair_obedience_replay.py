"""R6683. Separate the old repair utility from following the stated priority."""

import numpy as np
import rtm_repair_orderprobe_replay as replay

io = replay.io
PINS = replay.PINS
REG = "585c74c83a4c423a0bfc68ea394969f22c08a864"
HEADS = (1, 35, 36, 37)
TAKE = (2, 4, 5, 6)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-obedience-{label}.json"


DEST = file(6683, "replay")


def inputs():
    src = replay.old
    ticket = io.load(src.policy.prior.replica.trust.DEST, PINS[6591])["ticket"][
        list(TAKE)
    ]
    grade = io.load(src.old.old.DEST, PINS[6596])
    return ticket, 1 - 2 * grade["topic"][ticket], grade["edge"][list(TAKE)]


def partition(choices, target, edge):
    """Choices indexed by reader then condition/population/trajectory/time."""
    choices = np.asarray(choices)
    if (
        choices.shape[1:] != target.shape
        or edge.shape != target.shape
        or not np.isin(choices, [-1, 0, 1]).all()
        or not np.isin(target, [-1, 1]).all()
        or not np.isfinite(edge).all()
    ):
        raise ValueError("Inconsistent choices")
    ok = choices == target
    lost = ok[:1] & ~ok
    gained = ~ok[:1] & ok
    utility = 0.61375 + 0.21375 * choices * edge
    delta = utility - utility[:1]
    result = np.stack(
        [
            m.mean(-1)
            for m in (
                ok,
                lost,
                gained,
                utility,
                delta * lost,
                delta * gained,
                delta * ~(lost | gained),
            )
        ],
        -1,
    )
    np.testing.assert_allclose(
        result[..., 0],
        result[:1, ..., 0] + result[..., 2] - result[..., 1],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        result[..., 3] - result[:1, ..., 3], result[..., 4:].sum(-1), atol=1e-12, rtol=0
    )
    return result


def report():
    ids, pref, edge = inputs()
    x = io.load(replay.old.policy.DEST, PINS[6647])["choice"]
    active = io.load(replay.acc.gate.DEST, PINS[6658])["mask"][:, 0, :48]
    v = io.load(replay.DEST, PINS[6660])
    out = np.empty((2, 2, 4, 4, 2, 16, 7))
    for m, s in np.ndindex(2, 2):
        y = np.take(x[m, s, 0], HEADS, axis=0)
        out[m, s] = partition(np.where(active[m, ids], y, y[:1]), pref, edge)
    np.testing.assert_allclose(
        out[..., 3].mean(-1),
        np.take(v["rate"][:, :, 0], HEADS, axis=2),
        atol=1e-12,
        rtol=0,
    )
    return {
        "run": 6683,
        "registration": REG,
        "heads": HEADS,
        "conditions": TAKE,
        "sources": [PINS[n] for n in (6591, 6596, 6647, 6658, 6660)],
        "layout": "Model, seed, reader, condition, population, path. Metrics are priority match, lost and gained answers vs off, reward, and reward increments due to lost, gained and other answers. A tie is not a priority match. These are old inspection questions, without an explicit request to consult history.",
    }, {"path": out, "mean": out.mean((1, 4, 5))}


if __name__ == "__main__":
    io.save(DEST, *report())
