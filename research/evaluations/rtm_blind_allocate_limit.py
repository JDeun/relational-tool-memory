"""R6031. Hindsight bound for the two fixed alternatives before the response arrives."""

import numpy as np
import rtm_blind_allocate_score as score

d = score.d
DEST = d.file(6031, "allocate-limit")


def compute(v, r, z):
    # No access to this target's actual probe result or realized state.
    # Include its hidden nominal orientation and regime solely for a ceiling.
    shape = (2, 2, 4, 12, 2)
    value = np.zeros(shape)
    usage = np.zeros(shape)
    local_error = np.zeros(shape)
    shared_error = np.zeros(shape)
    for w, ok, j in np.ndindex(4, 2, 4):
        rates, buy = score.branches(v, r, w, ok, j)
        shared, local = rates[:, 4] @ score.COST, rates[:, 6] @ score.COST
        best = np.minimum(shared, local)
        chosen = buy[:, 1, None]
        if not np.allclose(
            np.where(chosen, shared, local),
            rates[:, 1] @ score.COST,
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError("Different action mixture")
        for dst, src in (
            (value, best + 0.0725),
            (usage, shared + 1e-12 < local),
            (local_error, np.where(chosen, 0, local - best)),
            (shared_error, np.where(chosen, shared - best, 0)),
        ):
            dst[:, :, w, :, ok] += src.mean((2, 4)) / 4
    np.testing.assert_allclose(
        value + local_error + shared_error,
        z["conditional"][:, 1] @ score.COST + 0.0725,
        atol=1e-12,
        rtol=0,
    )
    frac = r["correct"].mean(-1)[:, None, None, None]

    def mean(a):
        return (a[..., 0] * (1 - frac) + a[..., 1] * frac).mean((2, 3))

    summary = np.stack(
        [mean(a) for a in (value, usage, local_error, shared_error)], axis=-1
    )
    return {
        "lower": value,
        "use": usage,
        "missed": local_error,
        "excess": shared_error,
        "summary": summary,
    }


def report():
    v = d.io.load(score.plan.DEST, d.PINS[6029])
    r = d.io.load(score.s.DEST, d.PINS[6027])
    z = d.io.load(score.DEST, d.PINS[6030])
    return {
        "run": 6031,
        "registration": score.plan.REG,
        "sources": [d.PINS[n] for n in (6027, 6029, 6030)],
        "layout": "Model, stable/swap, regime, history replicate, nominal memory correctness. Summary last axis lower cost, use rate, missed and unnecessary share cost. Two fixed alternatives only.",
    }, compute(v, r, z)


if __name__ == "__main__":
    d.io.save(DEST, *report())
