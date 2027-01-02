"""R5682. Beta-integrated forecasts with shared or reversed old evidence."""

import numpy as np

MODES = ("all", "recent", "mixed")
CHUNK = 65536


def _log_rising(k):
    """Column h is log((k+1)...(k+h)), including the empty product."""
    values = k[:, None] + np.arange(13)
    values[:, 0] = 1
    np.log(values, out=values)
    return np.cumsum(values, axis=1, out=values)


def _scores(n, k, index, old, recent):
    # Within a given t, B(1+k,1+n-k) and the t-step rising denominator
    # are common to both labels and both old-evidence orientations.
    a, b = _log_rising(k), _log_rising(n - k)

    def logs(t, h):
        return a[index, h] + b[index, t - h], b[index, h] + a[index, t - h]

    yes, no = logs(12, old + recent)
    last_yes, last_no = logs(4, recent)
    alt_yes, alt_no = logs(12, 8 - old + recent)
    # Mix likelihoods before normalizing. The shared factor of 1/2 cancels.
    mixed = np.logaddexp(yes, alt_yes) - np.logaddexp(no, alt_no)
    odds = np.stack(
        (yes - no, np.broadcast_to(last_yes - last_no, yes.shape), mixed), axis=-1
    )
    with np.errstate(under="ignore"):
        return np.exp(-np.logaddexp(0.0, -odds))


def predict(n, k, old_hits, recent_hits):
    """Return float64 P(Y=1) for each broadcast observation and each mode."""
    n, k, old, recent = map(np.asarray, (n, k, old_hits, recent_hits))
    if (
        n.ndim != 0
        or n.dtype.kind not in "iu"
        or not n > 0
        or k.dtype.kind not in "iuf"
        or not ((k >= 0) & (k <= n)).all()
        or old.dtype.kind not in "iu"
        or not ((old >= 0) & (old <= 8)).all()
        or recent.dtype.kind not in "iu"
        or not ((recent >= 0) & (recent <= 4)).all()
    ):
        raise ValueError(
            "Expected n positive, 0 <= k <= n and integer hits out of 8 and 4"
        )
    k, old, recent = np.broadcast_arrays(k, old, recent)
    out = np.empty((k.size, len(MODES)))
    for start in range(0, k.size, CHUNK):
        sl = slice(start, start + CHUNK)
        values, idx = np.unique(k.flat[sl], return_inverse=True)
        values = values.astype(np.float64, copy=False)
        u, v = old.flat[sl].astype(np.intp), recent.flat[sl].astype(np.intp)
        if len(values) * 45 < len(u):
            # Repeated fractional counts share the full 9 by 5 grid of hits.
            table = _scores(
                float(n),
                values,
                np.arange(len(values))[:, None, None],
                np.arange(9)[None, :, None],
                np.arange(5)[None, None, :],
            )
            out[sl] = table[idx, u, v]
        else:
            out[sl] = _scores(float(n), values, idx, u, v)
    return out.reshape(*k.shape, len(MODES))
