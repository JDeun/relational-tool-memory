"""R7266. Independent operation scores from votes on each inspection path."""

import numpy as np


def counts(index, vote, mass):
    """Return accuracy by operation, model and method under the primary mixture."""
    index, vote, mass = map(np.asarray, (index, vote, mass))
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid operation, language or answer side")
    group, lang, side = index.astype(np.int64).T
    if (np.bincount(2 * group + lang, minlength=16) != 8).any():
        raise ValueError("Expected eight tickets for every operation and language")
    if (
        vote.shape[:-1] != (2, 17, 4, 2, 2, 2, 128)
        or not vote.shape[-1]
        or vote.dtype.kind not in "iuf"
    ):
        raise ValueError("Missing model or inspection paths")
    if (
        mass.shape != (5, 5, 17)
        or mass.dtype.kind not in "iuf"
        or not np.isfinite(mass).all()
        or (mass < 0).any()
        or (abs(mass.sum(-1, dtype=float) - 1) > 1e-12).any()
    ):
        raise ValueError("Invalid calibration probabilities")

    # Among 100 pairs of inspections, the independent case has 64 correct
    # pairs, 16 of each mixed pair and 4 pairs of errors. Each 25% increase
    # in repetition moves 4 of each mixed pair to the corresponding diagonal.
    joint = np.zeros((17, 2, 2))
    for r, row in enumerate(mass[0]):
        mixed = 16 - 4 * r
        pairs = np.array([[80 - mixed, mixed], [mixed, 20 - mixed]])
        joint += row[:, None, None] * pairs / 500

    # Integrate one calibration count at a time without casting the full bank.
    # The four initial states have odds 7:1:1:1 and the first slot is uniform.
    mean = np.zeros((2, 128, vote.shape[-1]))
    for k, error in enumerate(joint):
        chunk = vote[:, k]
        if not ((chunk == 0) | (chunk == -1) | (chunk == 1)).all():
            raise ValueError("Expected signed votes or a tie")
        mean += np.einsum("w,bt,mwvbtxj->mxj", [7, 1, 1, 1], error, chunk) / 20

    signs = (group == np.arange(8)[:, None]) * (1 - 2 * side)
    return 0.5 + np.einsum("gx,mxj->gmj", signs, mean) / 32
