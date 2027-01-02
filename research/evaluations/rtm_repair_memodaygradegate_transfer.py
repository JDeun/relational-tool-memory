"""R9531. Does a trusted ledger read improve the graded reader's answers?"""

import numpy as np
import rtm_repair_memodayearlygate_data as e
from rtm_repair_memodayledger_data import ARMS as POLICIES
from rtm_repair_memodaytwinnative_score import contrasts


def ticks(old, prob):
    """Weights are determined without access to target labels or the true direction."""
    if (
        old.shape != (len(old), 32)
        or not np.isin(old, (-1, 1)).all()
        or prob.shape != (len(old), 2, 4, 4, 32)
        or not ((0 <= prob) & (prob <= 1)).all()
    ):
        raise ValueError("Invalid old direction or posterior")
    left = np.where(old[:, None, None, None, :] > 0, 1 - prob, prob)
    return np.rint(8 * left).astype(np.uint8)


def transfer(scores, index, bank, hooks):
    old, truth = bank["old"], bank["truth"]
    tick = ticks(old, bank["prob"])
    n = len(old)
    if (
        scores.shape != (2, 10, 9, 16, 16)
        or not np.isfinite(scores).all()
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or any(bank[k].shape != (n, 2, 4, 4, 8) for k in ("site", "reply", "ledger"))
        or hooks.shape != (2,)
        or hooks.dtype != np.bool_
    ):
        raise ValueError("Invalid ledger transcript, model checks or answer table")
    labels = e.focus.labels(index).reshape(16, 16, 2)
    ctx = np.arange(32) % 16
    side = (truth[:, :, None, None, :] < 0).astype(np.intp)
    endpoints = np.where(old > 0, 8, 0)[:, None, None, None, :]
    hits = np.empty((2, 4, 10, n, 2, 4), np.int16)
    context = np.empty((2, 4, 10, n, 16))
    for model, arm in np.ndindex(2, 10):
        answers = scores[model, arm, ..., None] > 0
        table = (answers == labels).sum(-2, dtype=np.int16)
        weight = tick if arm != 9 else np.broadcast_to(endpoints, tick.shape)
        value = table[weight, ctx, side]
        hits[model, :, arm] = value.sum(-1).transpose(3, 0, 1, 2)
        # Pair both regimes inside each history. Each context occurs at two sites.
        stale = value[:, :, 1].reshape(n, 2, 4, 2, 16)
        context[model, :, arm] = stale.sum(-2).mean(1).transpose(1, 0, 2)
    restored = all(
        np.array_equal(a[:, :, :2], a[:, :, 2:])
        for a in (bank["site"], bank["reply"], bank["ledger"], bank["prob"], tick)
    ) and np.array_equal(hits[..., :2], hits[..., 2:])
    mean = context.sum(-1).mean(-1)
    np.testing.assert_array_equal(mean, hits[..., 1].mean((-1, -2)))
    gains, intervals = contrasts(np.stack((context[:, 0], context[:, 3]), axis=2))
    gain, ci = gains[..., 1], intervals[..., 1, :]
    transferred = (gain >= 1) & (ci[..., 0] > 0) & restored & hooks[:, None]
    return {
        "tick": tick,
        "hits": hits,
        "context": context,
        "mean": mean,
        "gain": gain,
        "ci": ci,
        "restored": np.asarray(restored),
        "transferred": transferred,
    }


def report():
    import rtm_repair_memodaygradegate_measure as m

    return {
        "run": 9531,
        "registration": m.REG,
        "sources": [m.PINS[i] for i in (9518, 9525, 9528, 9529)],
        "seed": 946101,
        "arms": m.ARMS,
        "policies": POLICIES,
        "layout": (
            "Left ticks by history, twin, phase, policy, site. Hits by model, policy, "
            "reader, history, twin and phase. Stale context totals sum the two sites "
            "and average twins within history. Gain per 512 judgments is conflict-first "
            "ledger minus cache only, paired over histories and contexts with 4096 draws. "
            "The last arm uses the old endpoint only. No new model calls."
        ),
    }, transfer(
        m.read(9529)["scores"],
        e.read(9518)["index"],
        m.read(9528),
        e.read(9525)["hooks"],
    )


if __name__ == "__main__":
    import rtm_repair_memodaygradegate_measure as m

    m.io.save(m.file(9531, "transfer"), *report())
