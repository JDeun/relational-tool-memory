"""Independent FP64 replay of active refinements on standardized states."""

import numpy as np


def _tensor(value, shape):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected a finite, aligned floating-point tensor")
    return x.astype(np.float64, copy=False)


def refine(anchor, first, fit, arm, mode):
    """Replay one active reader. The initial write stays fixed in every proposal."""
    if (
        isinstance(arm, bool)
        or not isinstance(arm, (int, np.integer))
        or arm not in range(3)
        or mode not in ("one", "two", "three", "half", "independent", "reset")
    ):
        raise ValueError("Unknown refinement arm or mode")
    if anchor.ndim < 2 or anchor.shape[-1] < 1:
        raise ValueError("Expected at least one feature axis and one batch axis")
    anchor = _tensor(anchor, anchor.shape)
    first = _tensor(first, anchor.shape)
    width = anchor.shape[-1]
    bias = fit["encode.bias"]
    if bias.ndim != 2 or bias.shape[-1] < 1:
        raise ValueError("Missing refinement rank")
    rank = bias.shape[-1]
    encode = _tensor(fit["encode.weight"], (3, rank, 2 * width + 2))[arm]
    intercept = _tensor(bias, (3, rank))[arm]
    gate = _tensor(fit["gate.weight"], (3, width, rank))[arm]
    threshold = _tensor(fit["gate.bias"], (3, width))[arm]
    update = _tensor(fit["update.weight"], (3, width, rank))[arm]
    if mode == "one":
        return first.copy()

    budget = 2 if mode == "two" else 3
    state = first
    # Split the input projection into constant, changing and clock components.
    fixed = anchor @ encode[:, :width].T + intercept + (budget / 4) * encode[:, -1]
    branches = []
    for step in range(2, budget + 1):
        current = first if mode == "independent" else state
        delta = (first if mode == "reset" else current) - anchor
        progress = (step / budget) * encode[:, -2]
        hidden = np.tanh(fixed + delta @ encode[:, width : 2 * width].T + progress)
        if mode == "half":
            weight = 0.5
        else:
            logit = hidden @ gate.T + threshold
            weight = np.exp(-np.logaddexp(0.0, -logit))
        proposal = first + hidden @ update.T
        state = current + weight * (proposal - current)
        if mode == "independent":
            branches.append(state)
    if mode == "independent":
        state = np.mean(branches, axis=0)
    return _tensor(state, anchor.shape)
