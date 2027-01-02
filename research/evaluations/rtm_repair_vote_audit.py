"""R6141–47. Check a deterministic inspection policy on every response path."""

from itertools import product

import numpy as np


def verify(sources, bits, trace, prob):
    """Reject missing paths and decisions or beliefs varying with unseen replies."""
    sources = np.asarray(sources)
    bits = np.asarray(bits)
    trace = np.asarray(trace)
    prob = np.asarray(prob)
    if (
        sources.shape != (3,)
        or sources.dtype.kind not in "iu"
        or tuple(sources) not in ((0, 1, 2), (0, 0, 1))
    ):
        raise ValueError("Unknown inspection source layout")
    expected = {
        tuple(answers[s] for s in sources)
        for answers in product((False, True), repeat=len(set(sources)))
    }
    n = len(expected)
    if (
        bits.shape != (n, 3)
        or bits.dtype.kind != "b"
        or set(map(tuple, bits)) != expected
    ):
        raise ValueError(
            "Every source-consistent response path must occur exactly once"
        )
    if trace.shape != (n, 3) or trace.dtype.kind not in "iu":
        raise ValueError("Expected three integer action slots per path")
    if (
        prob.shape != (n,)
        or prob.dtype.kind != "f"
        or not np.all((prob >= 0) & (prob <= 1))
    ):
        raise ValueError("Invalid final probabilities")

    decisions = {}
    forecasts = {}
    for responses, actions, p in zip(bits, trace, prob, strict=True):
        # Include an implicit stop when all three slots are used.
        history = ()
        purchased = set()
        for depth in range(4):
            action = int(actions[depth]) if depth < 3 else -1
            if decisions.setdefault(history, action) != action:
                raise ValueError("Next action depends on an unobserved reply")
            if action == -1:
                if np.any(actions[depth:] != -1):
                    raise ValueError("Purchased an inspection after stopping")
                if forecasts.setdefault(history, p) != p:
                    raise ValueError("Final probability depends on an unobserved reply")
                break
            if action not in (0, 1, 2) or action in purchased:
                raise ValueError("Invalid or repeated inspection index")
            purchased.add(action)
            history += ((action, bool(responses[action])),)
