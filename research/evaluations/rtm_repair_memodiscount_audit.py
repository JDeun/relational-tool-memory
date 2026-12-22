"""R8257. Replay attention independently of the model and the stored actions."""

import numpy as np


def _array(data, key, shape, dtype=np.float32):
    a = np.asarray(data[key])
    if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
        raise ValueError(f"Invalid {key}: expected finite {dtype} with shape {shape}")
    return a


def audit(x, prior):
    """Check all candidate scores, exact restoration and reply-independent paths."""
    query = np.asarray(x["testQuery"])
    if query.ndim != 2 or not query.shape[1]:
        raise ValueError("Expected a matrix of nonempty queries")
    width = query.shape[1]
    query = _array(x, "testQuery", (1024, width)).astype(np.float64)
    unit = query / np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-12)
    public = _array(x, "x", (256, 8, 18))[128:].reshape(1024, 18)
    stale = _array(x, "stalePeak", (128, 4, 2), np.float64)
    stale = np.repeat(stale.reshape(128, 8), 8, axis=0).astype(np.float32)
    scores = _array(x, "scores", (1024, 2, 14, 8))
    logits = _array(x, "logits", (1024, 2, 14, 2))
    peak = public[:, 5:13]
    probe = public[:, 13:17]
    if not (np.abs(probe) == 1).all() or public[:, 17].any():
        raise ValueError("Expected signed diagnostic coordinates and no supplied reply")
    signed = np.stack((-probe, probe), axis=-1).reshape(1024, 8)
    eq = np.testing.assert_array_equal
    eq(scores[:, :, 0], scores[:, :, 3])
    eq(scores[:, :, 8], 0)
    for a in (scores, logits):
        eq(a[:, :, 0], a[:, :, 5])
        for arm in (7, 8, 11):
            eq(a[:, 0, arm], a[:, 1, arm])

    # Match score arithmetic in float32 for the top-two gap and for exact ties.
    # Independently accumulate the pre-intervention query projection in float64.
    for name, arms in (("slot", (0, 1, 4, 6, 7, 9, 10, 11)), ("external", (2,))):
        projection = _array(prior, name + "_query.weight", (8, width))
        text = unit @ projection.astype(np.float64).T
        sharp = np.float32(32) * _array(prior, name + "_sharp", ())
        trust = np.float32(6) * _array(prior, name + "_trust", ())
        for arm in arms:
            history = stale if arm in (9, 10, 11) else peak
            evidence = sharp * history if arm != 6 else np.zeros_like(history)
            for bit in (0, 1):
                z = evidence
                if arm not in (7, 11):
                    z = evidence + trust * (signed if bit else -signed)
                if arm == 1:
                    expected = z + text
                elif arm in (4, 10):
                    expected = z
                else:
                    top = np.sort(z, axis=1)[:, -2:]
                    factor = np.clip(1 - (top[:, 1:] - top[:, :1]), 0, 1)
                    expected = z + factor * text
                np.testing.assert_allclose(
                    scores[:, bit, arm],
                    expected,
                    atol=1e-4,
                    rtol=0,
                    err_msg=f"Attention mismatch for arm {arm}, reply {bit}",
                )

    for arm, history in ((12, peak), (13, stale)):
        for bit in (0, 1):
            eligible = signed == (2 * bit - 1)
            winner = np.where(eligible, history, -np.inf).argmax(axis=1)
            eq(scores[:, bit, arm], winner[:, None] == np.arange(8))
