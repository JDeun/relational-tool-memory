"""R9513. Project stale ledger posteriors through frozen paired decisions."""

import numpy as np
import rtm_repair_memodayledger_data as m
import rtm_repair_memodaytailpair_data as pair
from rtm_repair_memodayknown_transfer import verify


def ticks(old, stale):
    if (
        old.shape != (len(old), 32)
        or stale.shape != (len(old), 2, 4, 32)
        or not np.isin(old, (-1, 1)).all()
        or not ((0 <= stale) & (stale <= 1)).all()
    ):
        raise ValueError("Invalid stale flip probabilities or old directions")
    left = np.where(old[:, None, None, :] > 0, 1 - stale, stale)
    return np.rint(8 * left).astype(np.uint8)


def transfer(scores, index, old, stale, truth):
    tick = ticks(old, stale)
    if (
        scores.shape != (2, 10, 9, 16, 16)
        or not np.isfinite(scores).all()
        or truth.shape != (len(old), 2, 32)
        or not np.isin(truth, (-1, 1)).all()
    ):
        raise ValueError("Invalid scores or evaluation labels")
    side = (truth[:, :, None, :] < 0).astype(np.intp)
    context = np.arange(32) % 16
    labels = pair.focus.labels(index).reshape(16, 16, 2)
    endpoints = np.where(old > 0, 8, 0)[:, None, None, :]
    hits = np.empty((2, 4, 10, len(old), 2), np.int16)
    for i, arm in np.ndindex(2, 10):
        table = ((scores[i, arm, ..., None] > 0) == labels).sum(-2, dtype=np.int16)
        levels = tick if arm != 9 else np.broadcast_to(endpoints, tick.shape)
        result = table[levels, context, side].sum(-1)
        hits[i, :, arm] = result.transpose(2, 0, 1)
    # R9506's separate bit-level verifier expects an explicit scenario axis.
    verify(scores, index, old, stale[:, None], truth, hits[:, None])
    mean = hits.mean((-1, -2))
    return {
        "tick": tick,
        "hits": hits,
        "mean": mean,
        "gain": mean[:, :1] - mean[:, 1:],
        "verified": np.asarray(True),
    }


def report():
    if not pair.read(9491)["hooks"].all():
        raise ValueError("Failed paired capture checks")
    bank = m.read(9509)
    return {
        "run": 9513,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9482, 9489, 9491, 9509, 9510)],
        "arms": pair.ARMS,
        "policies": m.ARMS,
        "layout": "Stale phase. Ticks by history, twin, policy and site. Correct per 512 decisions by model, policy, reader, history and twin. Gains compare conflict with first, new and cache. Prior-only arm uses original endpoints. Reuses R9489 outputs.",
    }, transfer(
        pair.read(9489)["scores"],
        pair.read(9482)["index"],
        bank["old"],
        m.read(9510)["prob"][:, :, 1],
        bank["truth"],
    )


if __name__ == "__main__":
    m.io.save(m.file(9513, "transfer"), *report())
