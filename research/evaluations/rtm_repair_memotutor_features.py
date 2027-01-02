"""R8224. Expose the Split reader's candidate inputs without selecting a rule."""

import numpy as np
from rtm_repair_memofollow_features import basis

_SIGN = np.tile(np.array([-1.0, 1.0]), 4)


def _signed(values, shape, name):
    values = np.asarray(values)
    if (
        values.shape != shape
        or values.dtype.kind not in "if"
        or not np.isin(values, (-1, 1)).all()
    ):
        raise ValueError(f"Invalid signed {name}")
    return values.astype(np.float64, copy=True)


def _labels(train, raw, keep):
    if train.shape != (128, 8) or train.dtype.kind not in "biu":
        raise ValueError("Expected 128 training profiles with eight situations")
    # Omit the diagnostic before accessing the actions. The reply comes from
    # the caller and cannot participate in identifying a training rule.
    known = train[keep]
    if not np.isin(known, (0, 1)).all():
        raise ValueError("Expected binary non-diagnostic actions")
    features = raw[:128][keep]
    predictions = features[..., 0] == features[..., 1]
    matches = (predictions == known[:, None]).reshape(128, 7, 8).all(axis=1)
    if not (matches.sum(axis=1) == 1).all():
        raise ValueError("Each set of seven actions must identify exactly one rule")
    return matches.argmax(axis=1).astype(np.int64, copy=False)


def inputs(d, x):
    """Return all eight candidates in axis order, negative before positive."""
    bits = np.asarray(d["bits"])
    state = basis(bits)
    choice = np.asarray(x["choice"])
    if (
        choice.shape != (256,)
        or choice.dtype.kind not in "iu"
        or (choice < 0).any()
        or (choice > 7).any()
    ):
        raise ValueError("Expected one canonical probe index per sentence")
    peak = np.asarray(x["peak"])
    if (
        peak.shape != (256, 4, 2)
        or peak.dtype.kind != "f"
        or not np.isfinite(peak).all()
        or (np.abs(peak) > 1 + 1e-12).any()
    ):
        raise ValueError("Expected eight finite candidate cosine similarities")
    probe = _signed(x["probe"], (256, 4), "probe")
    reply = _signed(x["reply"], (128,), "reply")
    codes = (state[..., :3] > 0) @ np.array([4, 2, 1])
    diagnostic = codes == choice[:, None]
    if not np.array_equal(state[diagnostic], probe):
        raise ValueError("Probe signs disagree with the canonical choice")
    keep = ~diagnostic[:128]

    # Preserve state contrast and candidate sign as separate fields, just
    # as in Split.forward. The last four inputs are signed raw receipts.
    raw = np.empty((256, 8, 8, 6), np.float64)
    raw[..., 0] = np.repeat(state, 2, axis=2)
    raw[..., 1] = _SIGN
    raw[..., 2:] = 2.0 * bits[:, :, None, :4] - 1.0
    return {
        "raw": raw,
        "support": peak.reshape(256, 8).astype(np.float64, copy=True),
        "match": np.repeat(probe, 2, axis=1) * _SIGN,
        "keep": keep,
        "label": _labels(np.asarray(d["train"]), raw, keep),
        "reply": reply,
    }
