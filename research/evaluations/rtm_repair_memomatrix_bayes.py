"""Exact one-receipt predictions for the delivery-profile task."""

import numpy as np


def posterior(a, h, probe, shared: bool):
    """Return six target marginals before and after each receipt, and receipt mass.

    Branch zero is the prior. Branch 1+r conditions on receipt r and falls
    back to that prior when the receipt has zero probability.
    """
    a, h, probe = map(np.asarray, (a, h, probe))
    if a.ndim != 3 or a.shape[1:] != (4, 8):
        raise ValueError("Expected four provider profiles of eight items per task")
    n = len(a)
    if h.shape != (n, 8) or probe.shape != (n,):
        raise ValueError("Expected one history and one probe per task")
    for data, limit in ((a, 4), (h, 4), (probe, 2)):
        if data.dtype.kind not in "iu" or np.any((data < 0) | (data >= limit)):
            raise ValueError("Invalid provider code, history code or probe")
    if not isinstance(shared, (bool, np.bool_)):
        raise TypeError("Expected a boolean retention assumption")

    # For old provider b each match contributes likelihood ratio 9. The
    # transition to d has odds 3:1 for staying versus any one alternative.
    match = a == h[:, None, :]
    weight = 9.0 ** match.sum(-1)[:, :, None] * (1 + 2 * np.eye(4))
    row = np.arange(n)
    encoding = np.eye(4)
    # With no retention, the output depends only on d. With retention,
    # only a historical exception to b can override d's current profile.
    seen = encoding[a[row, :, probe]][:, None]
    held = np.where(
        match[row, :, probe][:, :, None, None],
        seen,
        encoding[h[row, probe]][:, None, None],
    )
    fresh = encoding[a[:, None, :, 2:]]
    retained = np.where(
        match[:, :, None, 2:, None], fresh, encoding[h[:, 2:]][:, None, None]
    )

    def joint(report, target):
        return np.einsum("nbdr,nbdtc->nrtc", weight[..., None] * report, target)

    # For independent retention, each target and probe use distinct coins.
    # Common factors of 1/2 or 1/4 cancel in the normalization below.
    if shared:
        mass = joint(seen, fresh) + joint(held, retained)
    else:
        mass = joint(seen + held, fresh + retained)
    prior = mass.sum(1)
    prior /= prior.sum(-1, keepdims=True)
    receipt = mass[:, :, 0].sum(-1)
    denom = receipt[..., None, None]
    prob = np.broadcast_to(prior[:, None], (n, 5, 6, 4)).copy()
    np.divide(mass, denom, out=prob[:, 1:], where=denom > 0)
    return prob, receipt / receipt.sum(1, keepdims=True)


def adaptive(a, h):
    """Choose the probe maximizing mean top-one success under the training law."""
    values = []
    for index in (0, 1):
        prob, receipt = posterior(a, h, np.full(len(a), index), shared=False)
        conditional = prob[:, 1:].max(-1).mean(-1)
        values.append((receipt * conditional).sum(-1))
    return (values[1] > values[0] + 1e-12).astype(np.int64)
