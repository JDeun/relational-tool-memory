"""R7130. Expected policy performance under varying inspection error rates."""

import numpy as np
import rtm_repair_orientuse_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7130, "score")
LOCK = "60f3f74113db7c7d6eab679f015cecdc814651e48d4745129be87447c55d86bb"
COMMIT = "633347a3df976cf57b0dacc23c692328dfe25a87"
GAPS = ("bestPriorPolicy", "bestDirect")


def evaluate(decision, state, index, mix, noise, passed):
    if (
        decision.shape != (2, 4, 2, 2, 11, decision.shape[-2], 128)
        or decision.shape[-2] not in (18, 23)
        or not np.isin(decision, (-1, 0, 1)).all()
        or state.shape != (4, 2, 2, 11, 16)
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
    sign = p.old.STATES[state]
    quality = np.stack([(sign == s).sum((1, 4, 5)) for s in (1, -1, 0)], axis=-1)
    record = np.einsum("ijwb,wbpq->ijpq", freq, quality, dtype=np.int64) / (
        10000 * 2 * 16 * 2
    )

    def contrast(keep):
        z = expected[..., keep].sum(axis=-1)
        internal = z[..., 0]
        controls = np.stack(
            [internal[..., :8].max(-1), z[..., 1:].max((-1, -2))], axis=-1
        )
        return (internal[..., 10, None] - controls) / (40000 * keep.sum())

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
    if PINS[7129] != LOCK:
        raise ValueError("Unregistered predictions")
    data = io.load(p.old.prev.src.DEST, PINS[7117])
    fixed = io.load(p.DEST, LOCK)
    verifier = io.load(p.old.prev.src.file(7122, "verify"), PINS[7122])
    return {
        "run": 7130,
        "registration": p.REG,
        "sources": [PINS[7117], PINS[7122], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "methods": p.POLICIES,
        "readers": p.READERS,
        "gaps": GAPS,
        "layout": "World by model, world, reply side, policy, reader averaged over both inspected variants. Mean by mixture, error rate, model, policy and reader. Quality by mixture, error, policy and fraction of records correct, reversed or unused. Delta from learned adaptive internal to the specified controls. Leave-outs reoptimize controls. Acceptance uses mixture 0, error 20 percent and both restoration tests.",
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
