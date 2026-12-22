"""R8127. Replay one backbone's frozen decisions from logits and service similarities."""

import numpy as np

_LAYOUT = (2, 32, 4, 2, 2)


def _float(x, name, shape):
    a = x[name]
    if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError(name)
    return a.astype(np.float64, copy=False)


def _candidate_amounts(keys, train):
    if (
        keys.shape != (1536, 8)
        or keys.dtype.kind not in "biu"
        or not np.isin(keys, (0, 1)).all()
        or not keys[:, 1:3].all()
        or not np.array_equal(keys[::2], keys[1::2])
    ):
        raise ValueError("Expected paired public bits")
    if (
        train.shape != (512,)
        or train.dtype.kind not in "iu"
        or not np.isin(train, (6, 7)).all()
    ):
        raise ValueError("Expected northern labels only")
    changed = keys[:, [4, 6]] != keys[:, [5, 7]]
    return 6 + (changed != keys[:, :1])


def _refit(design, label):
    # Augment the standardized design with six unit-penalty observations.
    # No intercept or information from either southern register is used.
    rms = np.linalg.norm(design, axis=0) / np.sqrt(len(design))
    scale = np.where(rms > 1e-12, rms, np.inf)
    augmented = np.vstack((design / scale, np.eye(6)))
    solution = np.linalg.lstsq(augmented, np.r_[label, np.zeros(6)], rcond=None)[0]
    return solution / scale


def _margins(x, candidates, train):
    sim = _float(x, "sim", (1536, 2, 6))
    scale = _float(x, "scale", (6,))
    if (np.abs(sim) > 1.00001).any() or (scale <= 0).any():
        raise ValueError("Invalid similarity or scale")
    choice = _float(x, "choices", (1024, 2))
    routers = np.stack(
        [_float(x, name + "_router", (6,)) for name in ("slot", "single", "external")]
    )
    difference = sim[:, 0] - sim[:, 1]
    use = candidates[:512, 0] != candidates[:512, 1]
    if use.sum() != 256:
        raise ValueError("Expected 256 informative northern rows")
    informative = difference[:512][use]
    paired = informative.reshape(-1, 2, 6)
    paired = ((paired - paired[:, ::-1]) / 2).reshape(-1, 6)
    sign = np.where(candidates[:512, 1][use] == train[use], -1.0, 1.0)
    single_coef = _refit(informative, sign)
    pair_coef = _refit(paired, sign)

    # Compute one signed comparison for each display, with both requests
    # scored in that display's own card order. Only column 12 is unpaired.
    raw = difference[512:].reshape(512, 2, 6)
    contrast = raw[:, 0] - raw[:, 1]
    scaled = contrast / scale
    first = np.empty((512, 14))
    first[:, :6] = contrast
    first[:, 6] = scaled.mean(axis=1)
    first[:, 7] = contrast @ single_coef
    first[:, 8] = (contrast / 2) @ pair_coef
    first[:, 9:12] = scaled @ routers.T
    first[:, 12] = 0
    first[:, 13] = choice.reshape(512, 4) @ np.array([1, -1, -1, 1])
    expected = np.stack((first, -first), axis=1)
    expected[..., 12] = (raw / scale) @ routers[1]
    return expected.reshape(*_LAYOUT, 14)


def actions(x, keys, train, margin):
    """Verify all direct margins before using their exact frozen signs for ties."""
    logits = _float(x, "amountLogits", (1024, 8, 8))
    if (
        margin.shape != (*_LAYOUT, 14)
        or margin.dtype != np.float64
        or not np.isfinite(margin).all()
    ):
        raise ValueError("directMargin")
    candidates = _candidate_amounts(keys, train)
    expected = _margins(x, candidates, train)
    np.testing.assert_allclose(
        margin, expected, rtol=1e-11, atol=1e-11, err_msg="directMargin"
    )
    paired = np.arange(14) != 12
    np.testing.assert_array_equal(
        margin[..., 0, :][..., paired],
        -margin[..., 1, :][..., paired],
        err_msg="paired directMargin",
    )
    # Ties are exact in the committed margins. A paired tie uses display
    # order, while independent request ties both select the first card.
    second = margin < 0
    second[..., 1, :] |= (margin[..., 1, :] == 0) & paired
    options = candidates[512:].reshape(*_LAYOUT, 2)
    direct = np.take_along_axis(options, second.astype(np.int64), axis=-1)
    neural = np.where(logits[:, :, 5] >= logits[:, :, 6], 6, 7)
    return np.concatenate((neural.reshape(*_LAYOUT, 8), direct), axis=-1).astype(
        np.int64
    )
