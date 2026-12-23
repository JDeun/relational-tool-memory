"""R9364. Replay unique rechecks, corrections and address confidence cells."""

import numpy as np
from rtm_repair_memodaylatentgroup_audit import _rank
from rtm_repair_memodayprobeagain_audit import _decide
from rtm_repair_memodayuniquereply_audit import check as check_queries


def _cells(first, last, probe, decision, old, recent, last8, masks):
    """Use only observations and history, including the original first reply."""
    repeated = (last[..., None] == np.arange(32)) & (first != 0)
    status = np.where(repeated, 2 + (first != probe), (probe != 0).astype(int))
    disagreement = old != recent
    # Count minority votes explicitly in each half of both partitions.
    votes = disagreement & (probe != 0)
    prior = votes & (probe == old)
    current = votes & (probe == recent)
    fewest = np.full(probe.shape[:-1], 2, dtype=np.int64)
    for partition in masks:
        minority = sum(
            np.minimum(prior[..., group].sum(-1), current[..., group].sum(-1))
            for group in partition
        )
        fewest = np.minimum(fewest, minority)
    coordinates = (
        status,
        disagreement.astype(int),
        (decision == old).astype(int),
        fewest[..., None],
        (np.abs(last8) >= 6).astype(int),
    )
    return np.ravel_multi_index(coordinates, (4, 2, 2, 3, 2), order="C")


def check(bank, live, seed=936201):
    """Return decisions and cells for the three channels, correction and undo."""
    check_queries(bank, live, seed=seed)
    decisions = np.empty((128, 6, 5, 32), dtype=np.int8)
    cell = np.empty_like(decisions)
    institution = np.arange(32) < 16
    phases = (0, 1, 2, 1, 1)
    for i in range(128):
        old, recent, ranked = _rank(bank["totals"][i], bank["tie"][i])
        learned = live["group"][i]
        masks = np.array([[institution, ~institution], [learned, ~learned]])
        first = np.take(live["first"][i], phases, axis=1)
        last = np.take(live["last"][i, :, :, 2], phases, axis=1)
        probe = np.take(live["probe"][i, :, :, 2], phases, axis=1)
        # Replace only an observed final answer, never an omitted eighth site.
        damaged = ranked[live["damage"][i]]
        observed = probe[:, 3, damaged] != 0
        probe[observed, 3, damaged] = bank["truth"][i, observed, damaged]

        decisions[i] = _decide(probe, old, recent, masks)
        np.testing.assert_array_equal(decisions[i, :, :3], live["sign"][i, :, :, 2])
        cell[i] = _cells(
            first, last, probe, decisions[i], old, recent, bank["totals"][i, 1], masks
        )
    for values in (decisions, cell):
        np.testing.assert_array_equal(values[:, :, 4], values[:, :, 1])
    return decisions, cell
