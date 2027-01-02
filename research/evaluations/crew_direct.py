"""Direct probabilistic coordination model from randomized training trajectories.

A world begins at station 0 or 1. Its reports can remain stable, change at one
unknown boundary, or change only for unchecked entries. Persistent changes and
temporary detours have the same likelihood for historical reports. Their future
responses are learned jointly, with no labels for the hidden world. Neither
randomized action A nor first commitment F is evidence about the partner.
"""

import numpy as np

# One stable pattern, eight actual switches and eight sensor switches.
# Add a length-two axis to each for the original station.
_KIND = np.repeat(np.arange(3), [1, 8, 8])
_SPAN = np.r_[0, 1:9, 1:9]
_FLIP = np.arange(12) >= (12 - _SPAN[:, None])
_EPOCHS = 16
_BOUNDARY_PRIOR = 64.0


def _discrete(x, shape, high):
    a = np.asarray(x)
    if (
        a.shape != shape
        or not np.issubdtype(a.dtype, np.integer)
        or np.any(a < 0)
        or np.any(a > high)
    ):
        raise ValueError("Invalid shape or discrete code")
    return a.astype(np.int64, copy=False)


def _statistics(past):
    """Count errors separately for checked and unchecked observations."""
    past = np.asarray(past)
    if not past.ndim or not len(past):
        raise ValueError("An observation history is required")
    b = len(past)
    past = _discrete(past, (b, 12, 2), 1)
    checked, observed = past.transpose(2, 0, 1)
    counts = []
    for status in (0, 1):
        mask = checked == status
        # Number of mismatches for original station 0. A sensor switch
        # does not affect a checked record.
        flipped = _FLIP & ((_KIND[:, None] == 1) | (status == 0))
        wrong = (observed * mask).sum(1, keepdims=True) + (
            (1 - 2 * observed) * mask
        ) @ flipped.T
        counts.append(np.stack((wrong, mask.sum(1, keepdims=True) - wrong), axis=2))
    return counts, np.bincount(checked.ravel(), minlength=2)


def _fit_binary(weights, group, result, bins):
    """One smoothed Bernoulli table per latent type and original station."""
    index = 2 * group + result
    counts = np.stack(
        [np.bincount(index, weights=w, minlength=2 * bins) for w in weights.T]
    ).reshape(6, bins, 2)
    return (counts[:, :, 1] + 0.5) / (counts.sum(2) + 1.0)


def _collapse(w):
    """Marginalize the boundary. Output order is type, then station."""
    return np.stack((w[:, 0], w[:, 1:9].sum(1), w[:, 9:17].sum(1)), axis=1).reshape(
        len(w), 6
    )


class Direct:
    """Fit a soft mixture of explicit histories and causal response tables."""

    def __init__(self, past, a, r, f, y, z):
        errors, totals = _statistics(past)
        b = len(errors[0])
        a = _discrete(a, (b,), 2)
        r, f, y, z = (_discrete(v, (b,), 1) for v in (r, f, y, z))
        ar = 2 * a + r
        aryf = 4 * ar + 2 * y + f
        self.noise = np.full(2, 0.1)
        self.kind = np.full(3, 1 / 3)
        self.span = np.full((2, 8), 1 / 8)
        evidence = None
        for _ in range(_EPOCHS):
            w = self._posterior(errors, evidence)
            # EM updates. The symmetric boundary prior keeps unobserved
            # durations possible even when training durations are concentrated.
            mass = w.sum(axis=(0, 2))
            changed = mass[1:].reshape(2, 8)
            self.kind = (np.r_[mass[0], changed.sum(1)] + 0.5) / (b + 1.5)
            smoothed = changed + _BOUNDARY_PRIOR
            self.span = smoothed / smoothed.sum(1, keepdims=True)
            misses = np.array([np.einsum("ijk,ijk->", w, m) for m in errors])
            self.noise = np.minimum((misses + 0.5) / (totals + 1.0), 0.49)
            collapsed = _collapse(w)
            self.reply = _fit_binary(collapsed, a, r, 3)
            self.first = _fit_binary(collapsed, ar, y, 6)
            self.second = _fit_binary(collapsed, aryf, z, 24)
            # Training-only likelihood. At prediction we condition on past
            # observations and integrate through the possible future replies.
            evidence = np.zeros((b, 6))
            for table, index, bit in (
                (self.reply, a, r),
                (self.first, ar, y),
                (self.second, aryf, z),
            ):
                p = table[:, index].T
                evidence += np.log(np.where(bit[:, None], p, 1 - p))

    def _posterior(self, errors, evidence=None):
        prior = self.kind[_KIND] * np.r_[1.0, self.span.ravel()]
        # Initial station has equal prior. Within a record the total count by
        # status is constant across hypotheses, so only log odds remain.
        odds = np.log(self.noise / (1 - self.noise))
        logp = errors[0] * odds[0] + errors[1] * odds[1]
        logp += np.log(prior)[None, :, None]
        if evidence is not None:
            logp += evidence.reshape(-1, 3, 2)[:, _KIND]
        logp -= logp.max(axis=(1, 2), keepdims=True)
        weights = np.exp(logp)
        return weights / weights.sum(axis=(1, 2), keepdims=True)

    def predict(self, past):
        """Return P(R=1|A), P(Y=1|A,R), P(Z=1|A,R,Y,F), given the past."""
        errors, _ = _statistics(past)
        w = _collapse(self._posterior(errors))

        def bern(p):
            return np.stack((1.0 - p, p), axis=-1)

        # Weight the latent worlds anew after each possible observation.
        pr = w @ self.reply
        r = bern(self.reply)
        y = self.first.reshape(6, 3, 2)
        py = ((w @ (r * y).reshape(6, 6)) / (w @ r.reshape(6, 6))).reshape(-1, 3, 2)
        ry = (r[:, :, :, None] * bern(y)).reshape(6, 12)
        numerator = w @ (np.repeat(ry, 2, axis=1) * self.second)
        pz = numerator.reshape(-1, 12, 2) / (w @ ry)[:, :, None]
        return pr, py, pz.reshape(-1, 3, 2, 2, 2)
