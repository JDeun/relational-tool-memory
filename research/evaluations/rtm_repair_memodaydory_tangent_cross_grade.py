"""Grade the full path-by-postprocessing grid with paired comparisons."""

import numpy as np


def _validate(bits, exits, truth, allowed):
    if (
        type(bits) is not np.ndarray
        or bits.dtype != np.bool_
        or bits.ndim != 4
        or bits.shape[:2] != (5, 5)
        or bits.shape[-1] != 2
        or not bits.size
        or type(exits) is not np.ndarray
        or exits.dtype != np.int8
        or exits.shape != bits.shape
        or not np.isin(exits, (42, 46, 51)).all()
    ):
        raise ValueError("Expected boolean bits and int8 exit layers [5,5,pairs,2]")
    for array in (truth, allowed):
        if (
            type(array) is not np.ndarray
            or array.dtype != np.bool_
            or array.shape != bits.shape[2:]
        ):
            raise ValueError("Expected boolean paired targets and eligibility")
    if (allowed[:, 0] != allowed[:, 1]).any():
        raise ValueError("Eligibility must be shared by the pair")
    at42 = exits == 42
    if (at42 != at42[0, 0]).any() or (at42[0, 0] & allowed).any():
        raise ValueError("Layer 42 exits must be shared and outside eligibility")
    if ((bits != bits[0, 0]) & ~allowed).any() or (
        (exits != exits[0, 0]) & ~allowed
    ).any():
        raise ValueError("Ineligible rows changed decisions or exit layers")


def summarize(bits, exits, truth, allowed):
    """Return JSON-ready counts for every path (rows) and postprocessor (columns).

    Rows are plain, turn, reverse, residual and axis. Columns are none, vote,
    inflate, fit and fitInflate. Counts are endpoints except both (correct
    pairs) and work (row-layers after 42). Fixed, lost, earlier and later use
    plain in the same column. eligibleWrong46 counts eligible errors at 46.

    winAll and lessWorkDirect test strict primary [1,4] hit and work criteria.
    worstCaseLeadDirect gives its hit lead after removing at most one whole
    pair against each direct arm (rows plain, residual). leaveOneOutDirect
    checks that every such lead remains strictly positive.
    """
    _validate(bits, exits, truth, allowed)
    right = bits == truth
    pair_hits = right.sum(axis=-1)
    hits = pair_hits.sum(axis=-1)
    work = (exits - 42).sum(axis=(2, 3))
    direct = [0, 3]
    gap = pair_hits[1, 4] - pair_hits[direct]
    worst = gap.sum(axis=-1) - np.maximum(0, gap.max(axis=-1))
    tables = {
        "hits": hits,
        "both": (pair_hits == 2).sum(axis=-1),
        "work": work,
        "fixed": (right & ~right[0]).sum(axis=(2, 3)),
        "lost": (~right & right[0]).sum(axis=(2, 3)),
        "earlier": (exits < exits[0]).sum(axis=(2, 3)),
        "later": (exits > exits[0]).sum(axis=(2, 3)),
        "eligibleWrong46": (allowed & ~right & (exits == 46)).sum(axis=(2, 3)),
        "worstCaseLeadDirect": worst,
    }
    return {
        **{key: array.tolist() for key, array in tables.items()},
        "winAll": bool(np.count_nonzero(hits >= hits[1, 4]) == 1),
        "lessWorkDirect": bool((work[1, 4] < work[direct]).all()),
        "leaveOneOutDirect": bool((worst > 0).all()),
    }
