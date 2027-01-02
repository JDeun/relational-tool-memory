"""Filter alternating receipts under shared or independent reliability changes."""

import numpy as np

# The first two states use one common chain. The remaining four are the
# ordered pair of local states, including coincident independent regimes.
_NORMAL = np.array([[0, 0], [1, 1], [0, 0], [0, 1], [1, 0], [1, 1]])
_CHAIN = np.array([[7, 1], [1, 7]], dtype=float) / 8
_TRANSITION = np.zeros((6, 6))
_TRANSITION[:2, :2] = _CHAIN
_TRANSITION[2:, 2:] = np.kron(_CHAIN, _CHAIN)


def _decision(probability, margin):
    trust = probability > 0.5 + margin + 1e-12
    invert = probability < 0.5 - margin - 1e-12
    return trust.astype(np.int8) - invert.astype(np.int8)


def infer(audit):
    """Predict each block from earlier audits only, including one block after the last."""
    audit = np.asarray(audit)
    if (
        audit.ndim != 3
        or audit.shape[2] != 5
        or audit.dtype.kind not in "iu"
        or not np.isin(audit, (0, 1)).all()
    ):
        raise ValueError("Expected binary integer audit rows with five fields")
    n, intervals, _ = audit.shape
    if not (audit[..., 0] == np.arange(intervals) % 2).all():
        raise ValueError("Expected alternating transports starting at zero")
    posterior = np.empty((n, intervals + 1, 2))
    shared = np.empty((n, intervals + 1))
    choices = np.zeros((n, intervals + 1, 2, 6), dtype=np.int8)
    choices[..., 0] = 1
    mass = np.full((n, 6), 1 / 8)
    mass[:, :2] = 1 / 4
    for tick in range(intervals + 1):
        posterior[:, tick] = mass @ _NORMAL
        shared[:, tick] = mass[:, :2].sum(axis=1)
        if tick == intervals:
            break
        # The preferred lane has no bearing on whether the historical rule held.
        transport = tick % 2
        flag, past, receipt = audit[:, tick, 2:].T
        match = (past ^ flag) == receipt
        sign = np.where(match, 1, -1)
        choices[:, tick + 1, :, 2] = choices[:, tick, :, 2]
        choices[:, tick + 1, transport, 2] = sign
        choices[:, tick + 1, :, 3] = sign[:, None]

        # The emission denominator of eight cancels on normalization. Keep
        # both hypotheses in the same normalization so evidence changes scope.
        mass *= np.where(match[:, None] == _NORMAL[:, transport], 7, 1)
        mass /= mass.sum(axis=1, keepdims=True)
        mass = mass @ _TRANSITION
    choices[..., 4] = _decision(posterior, 0)
    choices[..., 5] = _decision(posterior, 1 / 8)
    return {"posterior": posterior, "shared": shared, "choices": choices}
