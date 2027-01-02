"""R8503. Independently replay the observable echo veto and its controls."""

import numpy as np
from rtm_repair_memodayveto_rule import _values, _weights, features


def check(raw, weights, signal, echo):
    """Return the largest logistic-score error across all paths and seeds."""
    n = 8192
    w = _weights(weights, (3, 3))
    third, baseline = _values(raw["slots"], (2, 128, 64, 4, 11)).reshape(2, n, 4, 11)
    logits = _values(raw["logits"], (3, n, 22, 4))
    scores = _values(raw["scores"], (3, 4, n, 3))
    echo = np.asarray(echo)
    decision = np.asarray(raw["decision"])
    restored = np.asarray(raw["restoredDecision"])
    for value, shape, name in (
        (echo, (n,), "echo"),
        (decision, (3, 4, n, 4), "decision"),
        (restored, (3, n, 4), "restoredDecision"),
    ):
        if value.shape != shape or value.dtype.kind != "b":
            raise ValueError(f"Invalid {name} mask")
    np.testing.assert_array_equal(
        restored, decision[:, 0], err_msg="Unrestored decision"
    )

    maximum = 0.0
    for seed in range(3):
        for path, start in enumerate((0, 6, 12, 19)):
            three = logits[seed, :, start + 1]
            two = logits[seed, :, start + 2]
            x = features(two, three, baseline, third, signal)
            # Reset removes the accumulated state but keeps the internal weights.
            fitted = w[seed, path % 3]
            replay = np.einsum("nf,kf->nk", x, fitted[:, 1:]) + fitted[:, 0]
            saved = scores[seed, path]
            error = float(np.abs(saved - replay).max())
            if not error <= 1e-8:
                raise AssertionError(f"Third-receipt score error {error}")
            maximum = max(maximum, error)
            agree = three.argmax(1) == two.argmax(1)
            original = (replay[:, 0] >= 0) | agree
            confidence = (replay[:, 1] >= 0) | agree
            # Echo overrides the usual agreement shortcut even for equal days.
            accept = np.column_stack((original & ~echo, original, ~echo, confidence))
            np.testing.assert_array_equal(decision[seed, path], accept)
            np.testing.assert_array_equal(
                saved[~agree, :2] >= 0, replay[~agree, :2] >= 0
            )
            columns = (
                (start,) if path == 3 else (start, start + 3, start + 4, start + 5)
            )
            for rule, column in enumerate(columns):
                expected = np.where(accept[:, rule, None], three, two)
                got = logits[seed, :, column]
                np.testing.assert_allclose(got, expected, rtol=0, atol=0.003)
                np.testing.assert_array_equal(got.argmax(1), expected.argmax(1))
    return maximum
