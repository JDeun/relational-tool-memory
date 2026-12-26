"""R8125. Freeze per-display neural decisions and public service comparisons."""

import numpy as np
from rtm_repair_memotopic_direct import NAMES as _CHANNELS
from rtm_repair_memotopic_direct import _fit
from rtm_repair_memotopicfresh_decide import _float

NAMES = (
    "slot",
    "single",
    "off",
    "external",
    "noJoint",
    "noIndividuals",
    "flipPast",
    "restore",
    *_CHANNELS[:6],
    "scaledMean",
    "ridge",
    "pairedRidge",
    "slotPair",
    "singlePair",
    "externalPair",
    "singleDirect",
    "choicePair",
)
_LAYOUT = (2, 2, 32, 4, 2, 2)
_MATE = np.arange(1024) ^ 1


def _records(keys, train):
    keys, train = np.asarray(keys), np.asarray(train)
    if (
        keys.shape != (1536, 8)
        or keys.dtype.kind not in "biu"
        or not np.isin(keys, (0, 1)).all()
        or not keys[:, 1:3].all()
        or not np.array_equal(keys[::2], keys[1::2])
    ):
        raise ValueError("Expected aligned public bits for paired ambiguous requests")
    if (
        train.shape != (512,)
        or train.dtype.kind not in "iu"
        or not np.isin(train, (6, 7)).all()
    ):
        raise ValueError("Expected only northern quantities")
    bits = keys.astype(np.int64, copy=False)
    quantities = 6 + (bits[:, 0, None] ^ bits[:, 4::2] ^ bits[:, 5::2])
    north = np.flatnonzero(quantities[:512, 0] != quantities[:512, 1])
    if north.size != 256:
        raise ValueError("Expected 256 informative northern rows")
    return quantities, north, train


def _margins(sim, choices, weights, scale, quantities, north, train):
    diff = sim[:, 0] - sim[:, 1]
    south = diff[512:]
    scaled = south / scale
    score = np.empty((1024, 14), np.float64)
    score[:, :6] = south
    score[:, 6] = scaled.mean(1)
    # Equal-quantity examples supply no evidence for which service to bind.
    raw = diff[north]
    paired = (raw - diff[north ^ 1]) / 2
    for column, features in ((7, raw), (8, paired)):
        _, multiplier, coef = _fit(features, quantities[north], train[north])
        score[:, column] = (south * multiplier) @ coef
    score[:, 9:12] = scaled @ weights.T
    score[:, 12] = score[:, 10]
    score[:, 13] = choices[:, 0] - choices[:, 1]

    # Adjacent rows are the two requests for one display. A positive
    # difference means this request favors its first displayed record.
    margin = score - score[_MATE]
    margin[:, 8] *= 0.5
    margin[:, 12] = score[:, 12]
    return margin


def decide(logits, sim, choices, weights, scale, keys, train):
    """Return original neural choices and direct actions without order pooling."""
    logits = _float(logits, (2, 1024, 8, 8))
    sim = _float(sim, (2, 1536, 2, 6))
    choices = _float(choices, (2, 1024, 2))
    weights = _float(weights, (2, 3, 6))
    scale = _float(scale, (2, 6))
    if (scale <= 0).any() or (np.abs(sim) > 1.00001).any():
        raise ValueError("Invalid northern scales or cosine similarities")
    quantities, north, train = _records(keys, train)
    margin = np.stack(
        [
            _margins(sim[m], choices[m], weights[m], scale[m], quantities, north, train)
            for m in range(2)
        ]
    )
    # A paired tie binds requests in display order. A single-request tie
    # picks the first card for either request.
    second = (margin < 0) | ((margin == 0) & (np.arange(1024)[None, :, None] % 2 == 1))
    second[:, :, 12] = margin[:, :, 12] < 0
    direct = np.where(
        second, quantities[None, 512:, 1, None], quantities[None, 512:, 0, None]
    )
    neural = 6 + (logits[..., 6] > logits[..., 5])
    amount = np.concatenate((neural, direct), axis=-1)
    return {
        "amount": amount.reshape(*_LAYOUT, len(NAMES)),
        "directMargin": margin.reshape(*_LAYOUT, 14),
    }
