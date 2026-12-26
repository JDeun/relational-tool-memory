"""Pair notices by literal subject exchange and average corresponding scores."""

import re

import numpy as np

_SWAP = {
    "carrier": "warehouse",
    "warehouse": "carrier",
    "운송사": "창고",
    "창고": "운송사",
}
_TERM = re.compile(r"\b(?:carrier|warehouse)\b|운송사|창고")


def _exchange(line):
    terms = _TERM.findall(line)
    if len(terms) != 2 or _SWAP[terms[0]] != terms[1]:
        raise ValueError("Each notice must mention both subjects once in one language")
    return _TERM.sub(lambda m: _SWAP[m[0]], line)


def partners(prompts):
    """Find the exact partner of each string without labels or an ordering rule."""
    lines = np.asarray(prompts, dtype=object)
    if lines.shape not in ((128,), (256,)) or not all(
        isinstance(s, str) for s in lines
    ):
        raise ValueError("Expected a vector of 128 or 256 notice strings")
    index = {s: i for i, s in enumerate(lines)}
    if len(index) != len(lines):
        raise ValueError("Duplicate notice")
    swap = np.array([index.get(_exchange(s), -1) for s in lines], dtype=np.int64)
    if (swap < 0).any():
        raise ValueError("Missing exact partner")
    return swap


def symmetric(z, swap):
    """Average each source score with its partner at the transposed status."""
    scores, swap = np.asarray(z), np.asarray(swap)
    if (
        scores.shape[-2:] not in ((128, 4), (256, 4))
        or scores.dtype.kind not in "iuf"
        or not np.isfinite(scores).all()
    ):
        raise ValueError(
            "Expected finite scores for every notice and binary status pair"
        )
    n = scores.shape[-2]
    ids = np.arange(n)
    if (
        swap.shape != (n,)
        or swap.dtype.kind not in "iu"
        or ((swap < 0) | (swap >= n) | (swap == ids)).any()
        or not np.array_equal(swap[swap], ids)
    ):
        raise ValueError("Partner map must be a fixed-point-free involution")
    half = scores * 0.5
    # 00 and 11 stay put. 01 and 10 exchange carrier and warehouse flags.
    return half + half[..., swap[:, None], [0, 2, 1, 3]]
