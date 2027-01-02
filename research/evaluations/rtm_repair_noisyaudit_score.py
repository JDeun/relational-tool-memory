"""R7124. Expected policy performance under varying inspection error rates."""

import numpy as np
import rtm_repair_noisyaudit_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7124, "score")
LOCK = "3605a48280b1b8524e848562a29487318275ade19f15400411da1f99f32bd8bc"
COMMIT = "d4d2531bd77fc1110de4620a5d327f723a5b508d"
GAPS = ("noCall", "live", "bestEarlier", "hard", "bestDirect")


def evaluate(decision, state, index, mix, noise, passed):
    if (
        decision.shape != (2, 4, 2, 2, 8, 18, 128)
        or not np.isin(decision, (-1, 0, 1)).all()
        or state.shape != (4, 2, 2, 8, 16)
        or not np.isin(state, np.arange(9)).all()
        or mix.shape != (5, 4)
        or (mix.sum(-1) != 100).any()
        or noise.shape != (5,)
        or index.shape != (128, 3)
        or passed.shape != (2,)
    ):
        raise ValueError("Invalid inspection outcomes")
    signal = np.stack((100 - noise, noise), axis=-1)
    freq = mix[:, None, :, None] * signal[None, :, None, :]
    truth = 1 - 2 * index[:, 2]
    doubled = 1 + decision * truth
    # Sum over both equiprobable variants before weighting by world and reply.
    count = doubled.sum(axis=2)
    expected = np.einsum("ijwb,mwbprt->ijmprt", freq, count, dtype=np.int64)
    sign = p.STATES[state]
    quality = np.stack([(sign == s).sum((1, 4, 5)) for s in (1, -1, 0)], axis=-1)
    record = np.einsum("ijwb,wbpq->ijpq", freq, quality, dtype=np.int64) / (
        10000 * 2 * 16 * 2
    )

    def contrast(keep):
        z = expected[..., keep].sum(axis=-1)
        internal = z[..., 0]
        controls = np.stack(
            [
                internal[..., 0],
                internal[..., 1],
                internal[..., 2:6].max(-1),
                internal[..., 6],
                z[..., 1:].max((-1, -2)),
            ],
            axis=-1,
        )
        return (internal[..., 7, None] - controls) / (40000 * keep.sum())

    delta = contrast(np.ones(128, bool))
    leave = np.stack([contrast(index[:, 0] != g) for g in range(8)])
    accepted = (delta[0, 2] >= 0.01) & (leave[:, 0, 2].min(0) > 0) & passed[:, None]
    return {
        "world": count.sum(-1) / 512,
        "mean": expected.sum(-1) / (40000 * 128),
        "delta": delta,
        "leave": leave,
        "quality": record,
        "accepted": accepted,
        "both": accepted.all(0),
    }


def report():
    if PINS[7123] != LOCK:
        raise ValueError("Unregistered predictions")
    data = io.load(p.prev.src.DEST, PINS[7117])
    fixed = io.load(p.DEST, LOCK)
    verifier = io.load(p.prev.src.file(7122, "verify"), PINS[7122])
    return {
        "run": 7124,
        "registration": p.REG,
        "sources": [PINS[7117], PINS[7122], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "methods": p.POLICIES,
        "readers": p.READERS,
        "gaps": GAPS,
        "layout": "World by model, world, reply side, policy, reader averaged over both inspected variants. Mean by mixture, error rate, model, policy and reader. Quality by mixture, error, policy and fraction of records correct, reversed or unused. Delta from selective internal to the specified controls. Leave-outs reoptimize controls. Acceptance uses mixture 0, error 20 percent and both restoration tests.",
    }, evaluate(
        fixed["decision"],
        fixed["state"],
        data["index"],
        fixed["mix"],
        fixed["noise"],
        verifier["passed"],
    )


if __name__ == "__main__":
    io.save(DEST, *report())
