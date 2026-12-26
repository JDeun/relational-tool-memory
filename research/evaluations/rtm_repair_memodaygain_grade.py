"""R8605/06. Paired comparisons of scheduled rereads with four extra controls."""

import numpy as np
import rtm_repair_memodayrank_grade as rank

SEED = 860503
METRICS = rank.METRICS
CONTROLS = (15, 21, 22, 23)


def _panel(pred):
    panel = np.asarray(pred)
    if (
        panel.shape != (2, 3, 26, 256, 32)
        or panel.dtype != np.int64
        or (panel.min() < 0 or panel.max() > 7)
    ):
        raise ValueError("Expected 26 readers with days 0 through 7")
    return panel


def grade(pred, pairs, permutation):
    """Keep the original nine tests and add four individual matched contrasts."""
    panel = _panel(pred)
    first = rank.grade(panel[:, :, :22], pairs, permutation, seed=SEED)
    # Rank compares fixed slots 1, 2, 11, 12 to arm zero at contrast indices
    # 0, 1, 3 and 4. The best-of-nine comparison is taken only from the first
    # pass. Both passes draw the same family and order indices for each trial.
    second = panel[:, :, :22].copy()
    second[:, :, [1, 2, 11, 12, 13, 14]] = panel[:, :, [*CONTROLS, 24, 25]]
    added = rank.grade(second, pairs, permutation, seed=SEED)
    for key in ("rate", "bySeed", "byPolicy", "byLanguage"):
        first[key] = np.concatenate((first[key], added[key][..., 11:15]), axis=-1)
    for key in ("delta", "passed", "interval"):
        extra = added[key].take([0, 1, 3, 4], axis=2)
        first[key] = np.concatenate((first[key], extra), axis=2)
    first["eligible"] = first["passed"].all(axis=(1, 2))
    return first


def recount(pred, pairs, permutation):
    """Independently match policy reversals and use a different slot mapping."""
    panel = _panel(pred)
    base = rank.recount(panel[:, :, :22], pairs, permutation, seed=SEED)
    # The last four fixed contrasts in the recount compare 13, 18, 19, 20.
    # Slots 14 and 15 preserve the diagnostic rates but have no veto.
    mapping = np.arange(22)
    mapping[[13, 18, 19, 20, 14, 15]] = [15, 21, 22, 23, 24, 25]
    extra = rank.recount(panel.take(mapping, axis=2), pairs, permutation, seed=SEED)
    for key in ("rate", "bySeed", "byPolicy", "byLanguage"):
        base[key] = np.concatenate(
            (base[key], extra[key][..., [19, 20, 14, 15]]), axis=-1
        )
    for key in ("delta", "interval"):
        base[key] = np.concatenate((base[key], extra[key][:, :, 5:]), axis=2)
    base["passed"] = (base["delta"] >= 0.02) & (base["interval"][..., 0] > 0)
    base["eligible"] = base["passed"].reshape(2, 26).all(axis=1)
    return base
