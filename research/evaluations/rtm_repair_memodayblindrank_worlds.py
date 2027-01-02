"""Paired rank shifts with equal budgets and a shared address-level fault mask."""

import numpy as np
import rtm_repair_memodaylatentgroup_data as latent


def _select(totals, tie, rng):
    """Draw all four panels from the historical ranking alone."""
    recent = totals[1]
    old = np.where(totals[0] >= recent, 1, -1).astype(np.int8)
    now = np.where(recent == 0, old, np.sign(recent))
    rank = np.lexsort((tie, -np.abs(recent), now == old))

    def stratified(per_block):
        return np.concatenate(
            [
                rng.choice(block, size=per_block, replace=False)
                for block in rank.reshape(4, 8)[: 8 // per_block]
            ]
        )

    sample = np.stack(
        (rank[:8], rng.choice(32, size=8, replace=False), stratified(4), stratified(2))
    )
    return rank, old, sample


def make(route, seed):
    """Re-use R9338 history only. All outcomes are relative to the old vote."""
    source = latent.generate(route, seed)
    history = {key: source[key] for key in ("totals", "tie", "episodes")}
    rng = np.random.default_rng([seed, 594])
    rank, old, sample = _select(history["totals"], history["tie"], rng)
    truth = np.tile(old, (7, 1))
    # The shifted intervals use the public ranking, independent of the samples.
    spans = ((8, 16), (0, 8), (0, 16), (10, 18), (16, 24))
    for index, (start, end) in enumerate(spans, 1):
        truth[index, rank[start:end]] *= -1
    truth[6, rng.random(32) < 0.5] *= -1
    fault = rng.random(32) < 1 / 8
    return history | {
        "rank": rank,
        "old": old,
        "sample": sample,
        "truth": truth,
        "fault": fault,
    }
