"""R9506. Reuse the frozen R9489 decisions at each policy's confidence."""

import numpy as np
import rtm_repair_memodayknown_theory as m
import rtm_repair_memodaytailpair_data as pair


def ticks(old, stale):
    if (
        stale.shape != (len(old), 3, 2, 3, 32)
        or old.shape != (len(old), 32)
        or not np.isin(old, (-1, 1)).all()
        or not ((0 <= stale) & (stale <= 1)).all()
    ):
        raise ValueError("Invalid prior directions or stale flip estimates")
    left = np.where(old[:, None, None, None, :] > 0, 1 - stale, stale)
    return np.rint(8 * left).astype(np.uint8)


def transfer(scores, index, old, stale, truth):
    tick = ticks(old, stale)
    endpoints = np.where(old > 0, 8, 0)[:, None, None, None, :]
    if (
        scores.shape != (2, 10, 9, 16, 16)
        or not np.isfinite(scores).all()
        or truth.shape != (len(old), 2, 32)
        or not np.isin(truth, (-1, 1)).all()
    ):
        raise ValueError("Invalid scores or evaluation labels")
    # The side selects the scoring target only after all predictions are fixed.
    side = (truth[:, None, :, None, :] < 0).astype(np.intp)
    context = np.arange(32) % 16
    labels = pair.focus.labels(index).reshape(16, 16, 2)
    hits = np.empty((2, 3, 3, 10, len(old), 2), np.int16)
    for i, arm in np.ndindex(2, 10):
        signed = scores[i, arm, ..., None] > 0
        table = (signed == labels).sum(-2, dtype=np.int16)
        levels = tick if arm != 9 else np.broadcast_to(endpoints, tick.shape)
        result = table[levels, context, side].sum(-1)
        hits[i, :, :, arm] = result.transpose(1, 3, 0, 2)
    verify(scores, index, old, stale, truth, hits)
    mean = hits.mean((-1, -2))
    return {
        "tick": tick,
        "hits": hits,
        "mean": mean,
        "gain": mean[:, :, :1] - mean[:, :, 1:],
        "verified": np.asarray(True),
    }


def verify(scores, index, old, stale, truth, hits):
    # Decode the two report bits directly, then count matches via signed products.
    which = (np.arange(16) < 8).astype(int)
    bits = (index.reshape(16, 16, 2) >> which[:, None]) & 1
    target = 1 - 2 * bits.astype(np.int16)
    levels = np.rint(4 + 4 * old[:, None, None, None, :] * (1 - 2 * stale)).astype(int)
    for i, arm in np.ndindex(2, 10):
        direction = np.where(scores[i, arm] > 0, 1, -1)
        correct = (16 + np.einsum("kci,cis->kcs", direction, target)) // 2
        total = np.zeros_like(levels[..., 0])
        for site in range(32):
            pos = (
                levels[..., site]
                if arm != 9
                else 4 + 4 * old[:, None, None, None, site]
            )
            table = correct[:, site % 16]
            total += np.where(
                truth[:, None, :, None, site] == 1, table[pos, 0], table[pos, 1]
            )
        np.testing.assert_array_equal(total, hits[i, :, :, arm].transpose(2, 0, 3, 1))


def report():
    if not pair.read(9491)["hooks"].all():
        raise ValueError("Failed paired capture checks")
    bank = m.read(9502)
    return {
        "run": 9506,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9482, 9489, 9491, 9502, 9503)],
        "scenarios": m.SCENARIOS,
        "policies": m.ARMS,
        "arms": pair.ARMS,
        "layout": (
            "Stale phase. Left ticks by history, scenario, twin, policy and site. "
            "Hits per 512 answers by model, scenario, policy, arm, history and "
            "twin. Means pool histories and twins. Gains subtract best fixed "
            "and targets-only from adaptive per arm. Reuses R9489 scores "
            "without new model calls. Old uses the prior endpoint only."
        ),
    }, transfer(
        pair.read(9489)["scores"],
        pair.read(9482)["index"],
        bank["old"],
        m.read(9503)["prob"][:, :, :, 1],
        bank["truth"],
    )


if __name__ == "__main__":
    m.io.save(m.file(9506, "transfer"), *report())
