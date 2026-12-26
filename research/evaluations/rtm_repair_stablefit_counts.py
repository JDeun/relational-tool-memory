"""R7308. Audit binary middle writes, changed ballots and the per-ticket ceiling."""

import numpy as np
from rtm_repair_fitcase_counts import _read
from rtm_repair_queryfit_counts import _weights


def reduce_votes(index, f, mass, upper):
    """Tally half-credit votes and oriented ceilings across the actual probe paths."""
    index = np.asarray(index)
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Expected an operation, language and correct side per ticket")
    op, language, side = index.astype(np.int64).T
    slot = 2 * op + language
    if not (np.bincount(slot, minlength=16) == 8).all():
        raise ValueError("Expected eight tickets per operation and language")
    upper = np.asarray(upper)
    if (
        upper.shape != (2, 4, 128)
        or upper.dtype.kind not in "fiu"
        or not np.isin(upper, [0, 0.5, 1]).all()
    ):
        raise ValueError("Expected per-orientation half-credit ceilings")
    w = _weights(mass)
    stages = _read(f, "stages", (17, 4, 2, 2, 2, 16, 8), 0, 20, "iu")
    if not np.isin(stages[..., 3], (5, 6, 7, 8)).all():
        raise ValueError("Expected a fusion stage to identify the orientation")
    actions = _read(f, "actions", (2, 2, 544, 128, 2), 0, 1, "iu")
    old = _read(f, "old", (2, 21, 128, 245), -1, 1, "i")
    small = _read(f, "small", (2, 544, 128), -1, 1, "i")
    votes = _read(f, "votes", (2, 544, 128, 245), -1, 1, "i")

    # First average each of the 245 new methods over the probe outcomes.
    # Use a full point for a correct signed vote and a half point for a tie.
    group = np.full((8, 2, 498), 0.5)
    ticket = np.einsum("p,mptc->mtc", w, votes)
    complement = np.einsum("p,mpt->mt", w, small)
    changed = np.zeros((2, 544), np.int64)
    oracle = np.zeros(2)
    for s in range(16):
        take = slot == s
        g = s // 2
        sign = (0.5 - side[take]) / 16
        tally = np.einsum("t,mtc->mc", sign, ticket[:, take])
        group[g, :, 0] += tally[:, 0]
        group[g, :, 254:] += tally[:, 1:]
        group[g, :, 1] += complement[:, take] @ sign

        # Collapse the old policy by stage for the scores. Keep each individual
        # path for comparing votes, since gains and losses can cancel in a mean.
        steps = stages[..., s, :].reshape(544, 8).astype(np.int64)
        rate = np.stack([np.bincount(col, weights=w, minlength=21) for col in steps.T])
        prior = old[:, :, take, :]
        total = np.einsum("t,mstc->msc", sign, prior)
        group[g, :, 2:10] += total[..., 0] @ rate.T
        group[g, :, 10:254] += np.einsum("s,msc->mc", rate[0], total[..., 1:])
        previous = np.take(prior[..., 0], steps[:, 0], axis=1)
        changed += np.count_nonzero(previous != votes[..., 0][:, :, take], axis=2)
        # The fusion column encodes orientation as 5 + state even when the
        # selected action bypasses the middle write.
        oracle += (upper[:, :, take].sum(-1) @ rate[3, 5:9]) / 128

    freq = np.empty((2, 3))
    freq[:, :2] = (actions.sum(axis=(3, 4)) @ w) / 256
    freq[:, 2] = (changed @ w) / 128
    return {"group": group, "freq": freq, "oracle": oracle}
