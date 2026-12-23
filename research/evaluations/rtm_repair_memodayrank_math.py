"""Check the conditional selector, paired linear control, and recorded edits."""

import numpy as np
import rtm_repair_memodayscope_math as scope


def _training_signs(episodes):
    pair = scope._get(episodes, "train", (32, 2), integer=True)
    target = scope._get(episodes, "trainY", (128, 32), integer=True)
    if (pair < 0).any() or (pair > 7).any() or (pair[:, 0] == pair[:, 1]).any():
        raise ValueError("Invalid training candidates")
    positive = (target == pair[:, 0]).all(axis=1)
    negative = (target == pair[:, 1]).all(axis=1)
    if not (positive ^ negative).all():
        raise ValueError("Training choices must select one source across all orders")
    return np.where(positive, 1, -1)


def _unit(x):
    # Combining RMS normalization and the subsequent division by sqrt(width)
    # gives unit vectors except at the RMS floor. There is no mean subtraction.
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-6 * np.sqrt(x.shape[1]))


def audit(raw, episodes):
    """Check one capture, recording changes in binary decisions separately.

    The inherited source comparison now checks the conditional edit. Its
    direction and its negation pass through a frozen backbone not included
    in the trace, so the contrasts use the recorded token logits.
    """
    out = scope.audit(raw, episodes)
    width = raw["h"].shape[1]
    weights = scope._get(raw, "learned", (3, 2, 2, width))
    gate = scope._get(raw, "trainGate", (3, 128))
    orientation = scope._get(raw, "orientation", (3,), integer=True)
    if not np.isin(orientation, (-1, 1)).all():
        raise ValueError("Orientation must be a sign")
    extra = scope._get(raw, "extra", (3, 4, 256))
    static = scope._get(raw, "static", (3, 2, 256, 8))
    reverse = scope._get(raw, "reverse", (3, 2, 256, 8))

    h = _unit(scope._get(raw, "h", (384, width)))
    f = _unit(scope._get(raw, "final", (384, width))[128:])
    projected = np.tanh(weights[:, 0, 0] @ h.T)
    train = projected[:, :128]
    signs = _training_signs(episodes)
    direction = np.where(train @ signs >= 0, 1, -1)
    # Do not rely on the stored orientation or trained gate for held-out scores.
    proxy = direction[:, None] * projected[:, 128:]
    joint = (weights[:, 1, 0] @ h[128:].T + weights[:, 1, 1] @ f.T) / np.sqrt(2.0)
    expected = np.stack(
        (scope._contrast(static), joint, proxy, scope._contrast(reverse)), axis=1
    )
    gate_error = np.abs(train - gate).max(-1)
    extra_error = np.abs(extra - expected).max(-1)
    matches = direction == orientation
    out.update(
        gateError=gate_error,
        gateChanges=((gate >= 0) != (train >= 0)).sum(-1),
        orientation=direction,
        orientationMatches=matches,
        extraError=extra_error,
        extraChanges=((extra >= 0) != (expected >= 0)).sum(-1),
        within=np.asarray(
            out["within"]
            & matches.all()
            & (gate_error <= 0.003).all()
            & (extra_error <= 0.003).all()
        ),
    )
    return out
