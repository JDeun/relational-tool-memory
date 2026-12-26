"""Independent replay of middle and late writes, preserving both displays."""

import numpy as np
from rtm_repair_grounded_check import read
from rtm_repair_reliant_audit import _read, _vote


def rebuild(data, raw):
    """Recover the requested signal, four physical margins and the learned read."""
    trace = read(data, raw["hidden"], raw["reader"])
    logits = _read(raw, "logits", (23, 128, 2, 2))
    margins = logits[5:21, ..., 0] - logits[5:21, ..., 1]
    base, positive, negative, late = np.split(margins, 4)
    requested = trace["mid"][9:13, ..., 0]
    learned = trace["learned"][9:13].mean(-1)
    return np.stack((requested, base, positive, negative, late, learned), axis=-1)


def reduce_rows(x, key, weights):
    """Integrate each ticket's orientation law before averaging over tickets."""
    inputs = {"x": x, "key": key, "weights": weights}
    x = _read(inputs, "x", (4, 128, 2, 6))
    key = _read(inputs, "key", (128,))
    w = _read(inputs, "weights", (4, 128))
    if not np.isin(key, (0, 1)).all():
        raise ValueError("Expected binary ticket answers")
    if (w < 0).any() or not np.allclose(w.sum(0), 1, atol=1e-12, rtol=0):
        raise ValueError("Expected an orientation distribution for each ticket")

    r, base, positive, negative, late, _ = np.moveaxis(x, -1, 0)
    change = positive - base
    final = late - base
    odd = (positive - negative) / 2
    even = (positive + negative) / 2 - base
    direction = _vote(r)
    supported = direction != 0
    display_weight = w[..., None] / (128 * 2)
    active = display_weight * supported
    rate = active.sum()
    agreement = [
        np.sum(active * (_vote(value) == direction)) / rate if rate else 0.0
        for value in (change, odd, final)
    ]
    magnitudes = [
        np.sum(display_weight * abs(value)) for value in (r, change, final, odd, even)
    ]

    # Reverse the second display before assigning a single credit per ticket.
    def credit(value):
        vote = _vote(value[..., 0] - value[..., 1])
        return 0.5 + (0.5 - key) * vote

    scores = [credit(value) for value in (r, base, positive, late)]
    diff = scores[2] - scores[1]
    scores.extend((np.maximum(diff, 0), np.maximum(-diff, 0)))
    outcomes = [(w * value).sum(0).mean() for value in scores]
    return np.array([rate, *agreement, *magnitudes, *outcomes])
