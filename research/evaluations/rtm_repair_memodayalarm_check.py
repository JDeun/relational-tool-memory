"""Independent transition posterior from public delivery evidence."""

from operator import index

import numpy as np
from rtm_repair_memodayflow_check import _likelihood


def posterior(panel, length):
    """Probability of a switch entering each order, zero at stream starts.

    The previous order has a revealed day and two probe receipts. The
    current order has receipts only. The switch prior is 1/32 and the
    two retention probabilities are 0.1 and 0.9.
    """
    if isinstance(length, (bool, np.bool_)) or index(length) <= 0:
        raise ValueError("Expected a positive integer stream length")
    length = index(length)
    n = len(panel["a"])
    streams, remainder = divmod(n, length)
    if not streams or remainder:
        raise ValueError("Expected complete streams of equal length")
    public = {}
    for key, shape, lo, hi in (
        ("a", (n, 4, 8), 0, 3),
        ("h", (n, 8), 0, 3),
        ("item", (n,), 4, 7),
        ("probes", (n, 2), 0, 3),
        ("receipts", (n, 2), 0, 3),
        ("previous", (n,), -1, 3),
    ):
        x = np.asarray(panel[key])
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < lo).any()
            or (x > hi).any()
        ):
            raise ValueError(f"Invalid {key} table")
        public[key] = x.astype(np.int64, copy=False)
    if (public["probes"][:, 0] == public["probes"][:, 1]).any():
        raise ValueError("Repeated diagnostic SKU")
    previous = public["previous"].reshape(streams, length)
    if (previous[:, 0] != -1).any() or (previous[:, 1:] < 0).any():
        raise ValueError("Only stream starts can omit the delayed target")

    # Sum 32 possible supplier/retention worlds using the independent R8451
    # reconstruction. Keep the relative likelihood of the two regimes intact.
    evidence = _likelihood(public, 0.1, 0.9).reshape(streams, length, 2, 4)
    probe_mass = evidence.sum(axis=-1)
    if (probe_mass.sum(axis=-1) <= 0).any():
        raise ValueError("Unreachable probe responses")

    result = np.zeros((streams, length), dtype=np.float64)
    prior = np.full((streams, 2), 0.5)
    rows = np.arange(streams)
    for t in range(1, length):
        # Prior is the state distribution BEFORE the preceding order. Its
        # receipts and delayed day are conditioned together exactly once.
        old = prior * evidence[rows, t - 1, :, previous[:, t]]
        normalizer = old.sum(axis=1, keepdims=True)
        if (normalizer <= 0).any():
            raise ValueError("Delayed target contradicts earlier probes")
        old /= normalizer
        current = probe_mass[:, t]
        # The common factor 1/32 cancels in the posterior odds.
        unchanged = 31 * (old * current).sum(axis=1)
        changed = (old[:, ::-1] * current).sum(axis=1)
        result[:, t] = changed / (unchanged + changed)
        prior = (31 * old + old[:, ::-1]) / 32
    return result.ravel()
