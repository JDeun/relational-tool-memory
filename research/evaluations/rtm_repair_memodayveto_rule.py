"""R8496. Independent replay of third-receipt preferences and accepted logits."""

import numpy as np


def _values(value, shape):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite numeric array of shape {shape}")
    return x.astype(np.float64, copy=False)


def _weights(value, prefix=()):
    w = _values(value, (*prefix, 3, 15))
    if np.any(w[..., 1, 5:]) or np.any(w[..., 2, 1:5]):
        raise AssertionError("Nonzero coefficient outside the fitted feature mask")
    return w


def features(two, three, x2, x3, signal):
    """Reconstruct the signed day contrasts and paired record coordinates."""
    n = len(two)
    before, after = (_values(x, (n, 4)) for x in (two, three))
    earlier, later = (_values(x, (n, 4, 11)) for x in (x2, x3))
    signal = _values(signal, (n,))
    if ((signal < 0) | (signal > 1)).any():
        raise ValueError("Invalid transition signal")
    candidates = np.stack([before.argmax(1), after.argmax(1)], axis=1)
    out = np.empty((n, 14))
    rows = np.arange(n)[:, None]
    for i, logits in enumerate((before, after)):
        paired = logits[rows, candidates]
        advantage = paired[:, i] - paired[:, 1 - i]
        out[:, i] = advantage / (advantage + 1)
        scaled = np.exp(logits - logits.max(axis=1, keepdims=True))
        out[:, 2 + i] = (scaled / scaled.sum(axis=1, keepdims=True)).max(axis=1)
    out[:, 4:10] = earlier[rows, candidates, :3].transpose(0, 2, 1).reshape(n, 6)
    out[:, 10:12] = later[rows, candidates, 2]
    diff = later[:, 0, 3:] - earlier[:, 0, 3:]
    out[:, 12] = np.linalg.norm(diff, axis=1) / np.sqrt(8.0)
    out[:, 13] = signal
    return out


def training(features, y, weights):
    """Verify stationarity of the three masked, slope-penalized logistic fits."""
    x = _values(features, (len(features), 14))
    labels = np.asarray(y)
    if labels.shape != (len(x),) or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Expected both binary labels")
    w = _weights(weights)
    design = np.column_stack((np.ones(len(x)), x))
    probability = 0.5 * (1 + np.tanh((design @ w.T) / 2))
    gradient = (probability - labels[:, None]).T @ design
    gradient[:, 1:] += w[:, 1:]
    # Excluded coordinates are fixed at zero, so their derivatives are free.
    gradient[1, 5:] = 0
    gradient[2, 1:5] = 0
    residual = float(np.abs(gradient).max())
    if not residual <= 1e-8:
        raise AssertionError(f"Nonstationary logistic fit, maximum error {residual}")
    return residual


def check(raw, weights, signal):
    """Replay the three readers and the reset control for one backbone."""
    n = 8192
    w = _weights(weights, (3, 3))
    three_slots, two_slots = _values(raw["slots"], (2, 128, 64, 4, 11)).reshape(
        2, n, 4, 11
    )
    logits = _values(raw["logits"], (3, n, 22, 4))
    scores = _values(raw["scores"], (3, 4, n, 3))
    decision = np.asarray(raw["decision"])
    if decision.shape != (3, 4, n, 4) or decision.dtype.kind != "b":
        raise ValueError("Invalid decision mask")
    maximum = 0.0
    for seed in range(3):
        for path, start in enumerate((0, 6, 12, 19)):
            three = logits[seed, :, start + 1]
            two = logits[seed, :, start + 2]
            x = features(two, three, two_slots, three_slots, signal)
            # The reset control uses the internal reader's unchanged weights.
            fitted = w[seed, path % 3]
            replay = np.einsum("nf,kf->nk", x, fitted[:, 1:]) + fitted[:, 0]
            err = float(np.abs(scores[seed, path] - replay).max())
            if not err <= 1e-8:
                raise AssertionError(f"Third-receipt score error {err}")
            maximum = max(maximum, err)
            agree = three.argmax(1) == two.argmax(1)
            accept = np.column_stack((replay >= 0, x[:, 3] >= x[:, 2]))
            accept[agree] = True
            np.testing.assert_array_equal(decision[seed, path], accept)
            # A small score difference still matters if it crosses the threshold.
            np.testing.assert_array_equal(
                accept[~agree, :3], scores[seed, path, ~agree] >= 0
            )
            # Only the learned decision has a separate readout in the reset path.
            columns = (
                (start,) if path == 3 else (start, start + 3, start + 4, start + 5)
            )
            for rule, column in enumerate(columns):
                expected = np.where(accept[:, rule, None], three, two)
                got = logits[seed, :, column]
                np.testing.assert_allclose(got, expected, rtol=0, atol=0.003)
                np.testing.assert_array_equal(got.argmax(1), expected.argmax(1))
    return maximum
