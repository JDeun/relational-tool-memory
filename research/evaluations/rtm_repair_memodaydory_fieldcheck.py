"""Independent binary64 attention replay for disjoint paired report fields."""

import numpy as np


def _softmax(logits):
    with np.errstate(under="ignore"):
        weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def reference(q, k, v, spans, last, alpha):
    """Reconstruct each causal distribution and its value read before and after editing.

    Input spans are inclusive, disjoint, ordered selected then other, and
    precede the final query. Query heads sharing a key/value head are adjacent.
    """
    batch, heads, time, width = q.shape
    group_size = heads // k.shape[1]
    before = np.zeros((batch, heads, time), dtype=np.float64)
    after = np.zeros_like(before)
    change = np.empty((batch, heads, width), dtype=np.float64)
    for b in range(batch):
        stop = last[b] + 1
        for h in range(heads):
            group = h // group_size
            query = q[b, h, last[b]]
            logits = np.array(
                [query @ key for key in k[b, group, :stop]], dtype=np.float64
            ) / np.sqrt(width)
            old = before[b, h, :stop]
            new = after[b, h, :stop]
            old[:] = _softmax(logits)
            new[:] = old
            for pair, share in zip(spans[b], alpha[b], strict=True):
                selected, other = (slice(lo, hi + 1) for lo, hi in pair)
                mass = old[selected].sum() + old[other].sum()
                # The global probabilities in a recipient can all underflow.
                # Its local distribution still depends on the original logits.
                new[selected] = mass * share * _softmax(logits[selected])
                new[other] = mass * (1 - share) * _softmax(logits[other])
            values = v[b, group, :stop]
            change[b, h] = new @ values - old @ values
    return change, before, after
