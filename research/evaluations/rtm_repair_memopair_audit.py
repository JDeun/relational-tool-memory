"""R8273–74. Audit every attention path against the unedited query and frozen fit."""

import numpy as np


def _finite(source, name, shape, dtype=np.float32):
    value = np.asarray(source[name])
    if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
        raise ValueError(f"Invalid {name} array")
    return value


def _signed(probe):
    return np.stack((-probe, probe), axis=-1).reshape(128, 8).astype(np.float32)


def audit(x, prior):
    """Verify paired reports, the no-report paths and both replication memories."""
    if np.ndim(x["testQuery"]) != 2 or not x["testQuery"].shape[1]:
        raise ValueError("Expected a nonempty query matrix")
    width = x["testQuery"].shape[1]
    q = _finite(x, "testQuery", (1024, width)).astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    general = _finite(x, "generalQuery", (120, width))
    if "generalQuery" in prior:
        # The same frozen backbone saw the same general prompts before writing.
        np.testing.assert_allclose(
            general, _finite(prior, "generalQuery", (120, width)), atol=1e-5, rtol=0
        )
    scores = _finite(x, "scores", (1024, 2, 15, 8))
    logits = _finite(x, "logits", (1024, 2, 15, 2))
    partial = _finite(x, "partialpeaks", (128, 5, 8), np.float64).astype(np.float32)
    choice = np.asarray(x["partialchoice"])
    if (
        choice.shape != (128,)
        or choice.dtype.kind not in "iu"
        or not np.isin(choice, np.arange(8)).all()
    ):
        raise ValueError("Invalid partialchoice")
    qbit, main, partner = (
        2 * ((choice.astype(np.int64) >> np.array([[2], [1], [0]])) & 1) - 1
    )
    current = _signed(np.column_stack((qbit, main, partner, main * partner)))

    clean = (
        _finite(x, "peak", (256, 4, 2), np.float64)[128:]
        .reshape(128, 8)
        .astype(np.float32)
    )
    flipped = (
        _finite(x, "stalePeak", (128, 4, 2), np.float64)
        .reshape(128, 8)
        .astype(np.float32)
    )
    probe = _finite(x, "probe", (256, 4), np.float64)[128:]
    if not (np.abs(probe) == 1).all():
        raise ValueError("Expected signed replication probe")
    original = _signed(probe)
    public = _finite(x, "x", (256, 8, 18))[128:]
    eq = np.testing.assert_array_equal
    eq(public[..., 5:13], np.repeat(clean[:, None, :], 8, axis=1))
    eq(public[..., 13:17], np.repeat(probe[:, None, :], 8, axis=1))
    eq(public[..., 17], 0)
    eq(scores[:, :, 8], 0)
    for value in (scores, logits):
        eq(value[:, :, 10], value[:, :, 0])
        for arm in (7, 8, 13, 14):
            eq(value[:, 0, arm], value[:, 1, arm])

    # Compute projection in double precision. Preserve the runner's float32
    # arithmetic for exact hard ties and for the top-two evidence gap.
    for name, arms in (
        ("slot", (0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14)),
        ("external", (4,)),
    ):
        weight = _finite(prior, name + "_query.weight", (8, width))
        text = (q @ weight.astype(np.float64).T).reshape(128, 8, 8)
        sharp = np.float32(32) * _finite(prior, name + "_sharp", ())
        trust = np.float32(6) * _finite(prior, name + "_trust", ())
        for bit in (0, 1):
            history = {
                1: partial[:, 1],
                2: partial[:, 2],
                6: np.zeros_like(clean),
                9: partial[:, 3 + bit],
                11: clean,
                12: flipped,
                13: clean,
                14: flipped,
            }
            for arm in arms:
                observed = scores[:, bit, arm].reshape(128, 8, 8)
                peak = history.get(arm, partial[:, 0])
                support = (original if arm >= 11 else current) * (2 * bit - 1)
                if arm == 5:
                    winner = np.where(support > 0, peak, -np.inf).argmax(axis=1)
                    hard = winner[:, None] == np.arange(8)
                    eq(observed, np.broadcast_to(hard[:, None, :], observed.shape))
                    continue
                raw = sharp * peak
                if arm not in (7, 9, 13, 14):
                    raw = raw + trust * support
                ordered = np.sort(raw, axis=1)
                strength = np.clip(1 - (ordered[:, -1] - ordered[:, -2]), 0, 1)
                if arm == 3:
                    strength.fill(0)
                expected = raw[:, None, :] + strength[:, None, None] * text
                np.testing.assert_allclose(
                    observed,
                    expected,
                    rtol=0,
                    atol=1e-4,
                    err_msg=f"Attention mismatch for arm {arm}, report {bit}",
                )
