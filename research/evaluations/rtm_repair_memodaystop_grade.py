"""R8619/20. Assess adaptive rereads and separate fixed-two noninferiority."""

import numpy as np
import rtm_repair_memodayrank_grade as rank
from rtm_repair_memodaygain_grade import _panel

SEED = 861903
METRICS = rank.METRICS
CONTROLS = (15, 21, 22, 23, 24, 25)


def grade(pred, pairs, permutation):
    """Apply both metrics on the same paired family and order resamples."""
    panel = _panel(pred)
    base = rank.grade(panel[:, :, :22], pairs, permutation, seed=SEED)
    # The direct maximum always comes from the original pass. The second
    # pass places all six controls in individually graded slots.
    extra = panel[:, :, :22].copy()
    extra[:, :, [1, 2, 11, 12, 13, 18]] = panel[:, :, CONTROLS]
    added = rank.grade(extra, pairs, permutation, seed=SEED)
    for key in ("rate", "bySeed", "byPolicy", "byLanguage"):
        base[key] = np.concatenate(
            (base[key], added[key][..., [11, 12, 13, 18]]), axis=-1
        )
    for key in ("delta", "passed", "interval"):
        controls = added[key].take([0, 1, 3, 4, 5, 6], axis=2)
        base[key] = np.concatenate((base[key], controls), axis=2)
    # Contrast 13 records superiority over fixed-two for reference. Its
    # separate noninferiority test uses adaptive minus fixed, on both metrics.
    base["eligible"] = np.delete(base["passed"], 13, axis=2).all(axis=(1, 2))
    base["nonInferior"] = (base["interval"][:, :, 13, 0] > -0.02).all(axis=1)
    return base


def recount(pred, pairs, permutation):
    """Rebuild the comparisons from opposite-policy lookups and shifted slots."""
    panel = _panel(pred)
    original = rank.recount(panel[:, :, :22], pairs, permutation, seed=SEED)
    mapping = np.arange(22)
    mapping[[11, 12, 13, 18, 19, 20]] = [15, 21, 22, 23, 24, 25]
    second = rank.recount(panel.take(mapping, axis=2), pairs, permutation, seed=SEED)
    for key in ("rate", "bySeed", "byPolicy", "byLanguage"):
        original[key] = np.concatenate(
            (original[key], second[key][..., [13, 18, 19, 20]]), axis=-1
        )
    for key in ("delta", "interval"):
        original[key] = np.concatenate((original[key], second[key][:, :, 3:]), axis=2)
    passed = (original["delta"] >= 0.02) & (original["interval"][..., 0] > 0)
    original["passed"] = passed
    original["eligible"] = passed[:, :, :13].all(axis=(1, 2)) & passed[:, :, 14].all(
        axis=1
    )
    original["nonInferior"] = second["interval"][:, :, 7, 0].min(axis=1) > -0.02
    return original
