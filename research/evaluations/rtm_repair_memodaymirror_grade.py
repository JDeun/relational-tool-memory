"""R8637. Six role-reversal cache paths and five matched accuracy comparisons."""

import numpy as np
import rtm_repair_memodayrank_grade as rank

SEED = 863703
METRICS = rank.METRICS


def _expand(pred, slots):
    panel = np.asarray(pred)
    if panel.shape != (2, 3, 6, 256, 32):
        raise ValueError("Expected six delivery paths per model and seed")
    columns = np.zeros(22, dtype=int)
    columns[slots] = np.arange(6)
    return panel.take(columns, axis=2)


def _select(out, slots, comparisons):
    result = {"target": out["target"]}
    for key in ("rate", "bySeed", "byPolicy", "byLanguage"):
        result[key] = out[key].take(slots, axis=-1)
    for key in ("delta", "interval", "passed"):
        result[key] = out[key].take(comparisons, axis=2)
    # Arm 2 is the second control. Ties with the other cache paths are expected.
    result["directClose"] = (result["interval"][:, :, 1, 0] > -0.02).all(axis=1)
    result["directBetter"] = result["passed"][:, :, 1].all(axis=1)
    return result


def grade(pred, pairs, permutation):
    """Leave out the rank grader's best-of-many direct comparison."""
    slots = [0, 1, 2, 11, 12, 13]
    out = rank.grade(_expand(pred, slots), pairs, permutation, seed=SEED)
    return _select(out, slots, [0, 1, 3, 4, 5])


def recount(pred, pairs, permutation):
    """Rebuild the five contrasts from separate fixed slots and matched cells."""
    slots = [0, 20, 19, 18, 2, 1]
    out = rank.recount(_expand(pred, slots), pairs, permutation, seed=SEED)
    return _select(out, slots, [8, 7, 6, 1, 0])
