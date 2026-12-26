"""R8107. Pair service requests while allowing independent changes of each record."""

import numpy as np
from rtm_repair_memotopic_direct import _fit
from rtm_repair_memotopicfresh_decide import _float


def _public(keys, train):
    keys, train = np.asarray(keys), np.asarray(train)
    if (
        keys.shape != (768, 8)
        or keys.dtype.kind not in "biu"
        or not np.isin(keys, (0, 1)).all()
        or not keys[256:, 1:3].all()
    ):
        raise ValueError("Expected public bits and ambiguous southern requests")
    if (
        train.shape != (256, 2)
        or train.dtype.kind not in "iu"
        or not np.isin(train[:, 0], (0, 1)).all()
        or not np.isin(train[:, 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Expected only northern lane and quantity labels")
    keys = keys.astype(np.int64, copy=False)
    flipped = keys[:, 4::2] ^ keys[:, 5::2]
    if not (flipped[:256].sum(1) == 1).all():
        raise ValueError("Expected opposite changes in northern training")
    south = keys[256:].reshape(32, 4, 2, 2, 8)
    if (
        not (south[:, :, :, 0] == south[:, :, :, 1]).all()
        or not (south[..., :4] == south[:, :1, :1, :1, :4]).all()
        or not (south[:, :, 0, 0, 4:] == south[:, :, 1, 0][:, :, [6, 7, 4, 5]]).all()
        or not (south[:, :, 0, 0, 4::2] == south[:, :1, 0, 0, 4::2]).all()
    ):
        raise ValueError("Expected fixed history across queries, orders and changes")
    # The off arm reuses the row with both receipts flipped. Check its paired index.
    state = flipped[256:].reshape(32, 4, 2, 2, 2)[:, :, 0, 0]
    if not (state @ np.array([2, 1]) == np.arange(4)).all():
        raise ValueError("Invalid ordering of service changes")
    quantities = 6 + (keys[:, 0, None] ^ flipped)
    return np.flatnonzero(keys[:256, 1:3].all(1)), quantities, train


def _bind(sim, weights, scale, keys, train):
    north, quantities, train = _public(keys, train)
    if (scale <= 0).any() or (np.abs(sim) > 1.00001).any():
        raise ValueError("Invalid scale or cosine similarity")
    margins = np.empty((2, 512, 10), np.float64)
    for m in range(2):
        diff = sim[m, :, 0] - sim[m, :, 1]
        _, ridge_scale, coef = _fit(diff[north], quantities[north], train[north, 1])
        south = diff[256:]
        scaled = south / scale[m]
        margins[m, :, :6] = south
        margins[m, :, 6] = scaled.mean(1)
        margins[m, :, 7] = (south * ridge_scale) @ coef
        margins[m, :, 8:] = scaled @ weights[m].T

    # Orient the reversed display back to the first card order for each query.
    rows = margins.reshape(2, 32, 4, 2, 2, 10)
    ordered = rows[:, :, :, 0] - rows[:, :, :, 1]
    binding = ordered[:, :, :, 0] - ordered[:, :, :, 1]
    # A tie maps the first request to the first displayed card. The second
    # gets the other card even when both cards imply the same quantity.
    cards = quantities[256:].reshape(32, 4, 2, 2, 2)[:, :, 0, 0]
    forward = cards[None, :, :, :, None]
    direct = np.where(binding[:, :, :, None, :] >= 0, forward, forward[:, :, :, ::-1])
    return binding, direct


def decide(logits, sim, weights, scale, keys, train):
    """Freeze nineteen actions from public southern records and northern labels."""
    logits = _float(logits, (2, 512, 9, 8))
    binding, direct = _bind(
        _float(sim, (2, 768, 2, 6)),
        _float(weights, (2, 2, 6)),
        _float(scale, (2, 6)),
        keys,
        train,
    )
    restored = (logits[:, :, 0] == logits[:, :, 8]).all((1, 2))
    score = (logits[..., 6] - logits[..., 5]).reshape(2, 32, 4, 2, 2, 9)
    original = score[..., [0, 2, 3, 6]]
    swapped = score[..., [1, 2, 4, 7]]
    # Off has no internal record. Compare its text against the matched
    # opposite state, keeping query, services and display order unchanged.
    swapped[..., 1] = np.take(score[..., 2], np.arange(4) ^ 3, axis=2)
    channels = np.concatenate((original - swapped, score[..., [0, 2, 3, 5]]), axis=-1)
    neural = channels.sum(axis=3)
    first = neural[:, :, :, 0, 4] > neural[:, :, :, 1, 4]
    forced = np.stack((first, ~first), axis=-1)[..., None]
    amount = np.concatenate((6 + (neural > 0), 6 + forced, direct), axis=-1)
    return {
        "amount": amount,
        "neural": neural,
        "binding": binding,
        "restored": restored,
    }
