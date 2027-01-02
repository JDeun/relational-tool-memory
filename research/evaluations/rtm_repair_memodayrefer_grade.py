"""R8631. Fixed comparisons for the ten recheck-budget policies."""

import numpy as np
import rtm_repair_memodayrank_grade as rank

SEED = 863103
METRICS = rank.METRICS


def _panel(pred):
    panel = np.asarray(pred)
    if panel.shape != (2, 3, 10, 256, 32):
        raise ValueError("Expected ten recheck policies per model and seed")
    return panel


def _select(out, policies, contrasts):
    for key in ("rate", "bySeed", "byLanguage", "byPolicy"):
        out[key] = out[key].take(policies, axis=-1)
    for key in ("delta", "interval", "passed"):
        out[key] = out[key].take(contrasts, axis=2)
    out["eligible"] = out["passed"].all(axis=(1, 2))
    return out


def grade(pred, pairs, permutation):
    """Keep all ten rates and skip the rank grader's pooled best-reader slot."""
    columns = np.zeros(22, dtype=int)
    columns[:10] = np.arange(10)
    columns[[11, 12, 13, 18, 20]] = [3, 4, 5, 6, 7]
    out = rank.grade(_panel(pred).take(columns, axis=2), pairs, permutation, seed=SEED)
    return _select(out, np.arange(10), [0, 1, 3, 4, 5, 6, 8])


def recount(pred, pairs, permutation):
    """Replay the crossed draws with controls in reverse order in fixed slots."""
    slots = [0, 19, 18, 13, 12, 11, 2, 1, 4, 3]
    columns = np.zeros(22, dtype=int)
    columns[slots] = np.arange(10)
    out = rank.recount(
        _panel(pred).take(columns, axis=2), pairs, permutation, seed=SEED
    )
    return _select(out, slots, [7, 6, 5, 4, 3, 1, 0])
