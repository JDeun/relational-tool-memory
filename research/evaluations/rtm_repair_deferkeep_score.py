"""R7148. Separate benefits at inspection time from effects on later requests."""

import numpy as np
import rtm_repair_deferkeep_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7148, "score")
LOCK = "8dee66721c72a1a3bef584ec7ea845b655baf6754c00689759a08d75d41aba8b"
COMMIT = "4d6fa85f3668d5fc080f1683f84c4f9ef63d3aa7"
GAPS = (
    "rollback",
    "learnedAdaptive",
    "bestPriorResidual",
    "bestOriginal",
    "bestLate",
    "bestExternal",
)


def evaluate(decision, state, index, mix, noise, passed):
    if (
        decision.shape != (2, 4, 2, 2, 14, 25, 128)
        or not np.isin(decision, (-1, 0, 1)).all()
        or state.shape != (4, 2, 2, 14, 16)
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
    sign = p.first.old.old.STATES[state]
    quality = np.stack([(sign == s).sum((1, 4, 5)) for s in (1, -1, 0)], axis=-1)
    record = np.einsum("ijwb,wbpq->ijpq", freq, quality, dtype=np.int64) / (
        10000 * 2 * 16 * 2
    )

    def contrast(keep):
        z = expected[..., keep].sum(axis=-1)
        internal = z[..., 23]
        controls = np.stack(
            [
                internal[..., 11],
                internal[..., 10],
                internal[..., :11].max(-1),
                z[..., 0].max(-1),
                z[..., 24].max(-1),
                z[..., 1:23].max((-1, -2)),
            ],
            axis=-1,
        )
        return (internal[..., 12, None] - controls) / (40000 * keep.sum())

    delta = contrast(np.ones(128, bool))
    leave = np.stack([contrast(index[:, 0] != g) for g in range(8)])
    no_harm = (record[0, 2, 12, 1:] <= record[0, 2, 0, 1:]).all()
    accepted = (
        no_harm & (delta[0, 2] >= 0.01) & (leave[:, 0, 2].min(0) > 0) & passed[:, None]
    )
    return {
        "world": count.sum(-1) / 512,
        "mean": expected.sum(-1) / (40000 * 128),
        "delta": delta,
        "leave": leave,
        "quality": record,
        "accepted": accepted,
        "both": accepted.all(0),
    }


def immediate(past, index, policies):
    # Subtract only the one answered ticket. A live probe did not edit its slot.
    picks = past["decision"]
    gain = (picks - picks[:, :, :, :, :1]) * (1 - 2 * index[:, 2])
    live = past["live"][None, ..., None, :]
    direct = np.where(live, gain, 0)
    reply = np.stack([100 - past["noise"], past["noise"]], axis=-1)
    mass = past["mix"][:, None, :, None] * reply[None, :, None, :]
    outcomes = []
    for x in (direct, gain - direct):
        totals = x.sum((2, -1), dtype=np.int64)
        outcomes.append(
            np.einsum("ijwb,mwbpr->ijmpr", mass, totals, dtype=np.int64) / (40000 * 128)
        )
    return np.stack(outcomes, axis=-1)[:, :, :, policies]


def report():
    if PINS[7147] != LOCK:
        raise ValueError("Follow-up decisions changed")
    fixed = io.load(p.DEST, LOCK)
    data = io.load(p.future.src.DEST, PINS[7141])
    passed = io.load(p.future.src.file(7146, "verify"), PINS[7146])["passed"]
    past = io.load(p.first.DEST, PINS[7138])
    first = io.load(p.first.current.src.DEST, PINS[7132])
    old = io.load(p.first.file(7139, "score"), PINS[7139])
    out = evaluate(
        fixed["decision"],
        fixed["state"],
        data["index"],
        fixed["mix"],
        fixed["noise"],
        passed,
    )
    methods = fixed["firstPolicy"]
    out["initial"] = old["mean"][:, :, :, methods]
    out["contribution"] = immediate(past, first["index"], methods)
    np.testing.assert_allclose(
        out["contribution"].sum(-1),
        out["initial"] - out["initial"][:, :, :, :1],
        rtol=0,
        atol=1e-14,
    )
    return {
        "run": 7148,
        "registration": p.REG,
        "sources": [PINS[i] for i in (7132, 7138, 7139, 7141, 7146, 7147)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.POLICIES,
        "readers": p.READERS,
        "gaps": GAPS,
        "layout": "Mean over later requests, indexed by mixture, error, model, policy, reader. Quality gives correct, reversed and suspended shares. Initial uses the first 23 readers only. Contribution separates direct use of the checked live reply from historical edits on the initial panel, relative to no check. All comparisons for policy 12 and reader 23 are on new requests.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
