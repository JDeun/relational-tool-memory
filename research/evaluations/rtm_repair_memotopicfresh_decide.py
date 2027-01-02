"""R8101. Freeze paired quantity decisions and rechecks before seeing southern labels."""

import numpy as np
from rtm_repair_memotopic_direct import _fit


def _float(x, shape):
    x = np.asarray(x)
    if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError(f"Expected finite floating point data of shape {shape}")
    return x.astype(np.float64, copy=False)


def _direct(sim, weights, scale, keys, train):
    keys, train = np.asarray(keys), np.asarray(train)
    if (
        keys.shape != (384, 8)
        or keys.dtype.kind not in "biu"
        or not np.isin(keys, (0, 1)).all()
        or not keys[256:, 1:3].all()
    ):
        raise ValueError("Expected eight public bits and only ambiguous southern rows")
    if (
        train.shape != (256, 2)
        or train.dtype.kind not in "iu"
        or not np.isin(train[:, 0], (0, 1)).all()
        or not np.isin(train[:, 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Expected exactly 256 northern lane and amount labels")
    if (scale <= 0).any() or (np.abs(sim) > 1.00001).any():
        raise ValueError("Invalid standardization or cosine similarity")
    keys = keys.astype(np.int64, copy=False)
    reversal = keys[:, 4::2] ^ keys[:, 5::2]
    if not (reversal.sum(1) == 1).all():
        raise ValueError("Expected opposite service relationships")
    quantities = 6 + (keys[:, 0, None] ^ reversal)
    north = np.flatnonzero(keys[:256, 1:3].all(1))
    direct = np.empty((2, 128, 10), np.float64)
    for model in range(2):
        diff = sim[model, :, 0] - sim[model, :, 1]
        _, ridge_scale, coef = _fit(diff[north], quantities[north], train[north, 1])
        south = diff[256:]
        scaled = south / scale[model]
        direct[model, :, :6] = south
        direct[model, :, 6] = scaled.mean(axis=1)
        direct[model, :, 7] = (south * ridge_scale) @ coef
        direct[model, :, 8:] = scaled @ weights[model].T
    # Positive card margins favor the first record. Orient all ten as
    # quantity-seven margins before aggregating across swapped displays.
    direction = np.where(quantities[256:, 0] == 7, 1.0, -1.0)
    return direct * direction[None, :, None]


def decide(logits, sim, weights, scale, keys, train):
    """Compare independent, order-pooled and complementary quantity choices."""
    logits = _float(logits, (2, 128, 6, 8))
    direct = _direct(
        _float(sim, (2, 384, 2, 6)),
        _float(weights, (2, 2, 6)),
        _float(scale, (2, 6)),
        keys,
        train,
    )
    neural = logits[..., 6] - logits[..., 5]
    score = np.concatenate((neural, direct), axis=2).reshape(2, 32, 4, 16)
    pooled = score[:, :, :2] + score[:, :, 2:]
    contrast = pooled[:, :, 0] - pooled[:, :, 1]
    # A tie chooses six for the first request. Only the constrained
    # decoder then assigns seven to the second request.
    first = contrast > 0
    opposite = np.stack((first, ~first), axis=2)
    amount = (
        np.stack(
            (
                score > 0,
                np.tile(pooled > 0, (1, 1, 2, 1)),
                np.tile(opposite, (1, 1, 2, 1)),
            ),
            axis=-1,
        ).astype(np.int64)
        + 6
    )

    priority = np.random.default_rng(809803).permutation(32)
    ranked = np.argsort(np.abs(contrast[:, priority]), axis=1, kind="stable")
    selected = np.zeros(contrast.shape, bool)
    np.put_along_axis(selected, priority[ranked[:, :8]], True, axis=1)
    return {
        "score": score,
        "contrast": contrast,
        "amount": amount,
        "selected": selected,
    }
