"""Independent checks of the permission capture and the two pre-write gates."""

import numpy as np
from rtm_repair_memowritescope_replay import _unit_vectors


def _capture(x):
    def field(key, shape, kinds):
        value = np.asarray(x[key])
        if (
            value.shape != shape
            or value.dtype.kind not in kinds
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid capture field {key}")
        return value

    for part in ("train", "test"):
        tokens = np.asarray(x[part + "Tokens"])
        if tokens.ndim != 2:
            raise ValueError("Expected one padded token sequence per input")
        width = tokens.shape[1]
        field(part + "Tokens", (256, width), "iu")
        length = field(part + "Length", (256,), "iu")
        row = field(part + "Row", (256,), "iu")
        if (
            (tokens < 0).any()
            or (length < 1).any()
            or (length >= width).any()
            or not np.isin(row, (0, 1)).all()
        ):
            # Skipping one diagnostic can move the first usable row only to 1.
            raise ValueError(
                "Invalid token, request length, or first non-diagnostic row"
            )

    field("base", (256, 2), "f")
    field("active", (256, 2, 2), "f")
    for key, shape, kinds in (
        ("kl", (256, 2), "f"),
        ("first", (256,), "iu"),
        ("after", (256, 2), "iu"),
    ):
        if (field(key, shape, kinds) < 0).any():
            raise ValueError(f"Negative {key}")


def check(x, old, labels, policy):
    """Verify one model without evaluation labels or paired-request metadata."""
    _capture(x)
    train = _unit_vectors(x["trainQuery"], 256, None)
    width = train.shape[1]
    test = _unit_vectors(x["testQuery"], 256, width)
    general = _unit_vectors(old["generalQuery"], 120, width)
    labels = np.asarray(labels)
    if (
        labels.shape != (256,)
        or labels.dtype.kind not in "iu"
        or (labels == 0).sum() != 128
        or (labels == 1).sum() != 128
    ):
        raise ValueError("Expected a balanced set of binary training permissions")

    # The singular-value shrinkage solution does not form the dual Gram matrix.
    mean = train.mean(axis=0)
    u, s, vt = np.linalg.svd(train - mean, full_matrices=False)
    signed = np.where(labels == 1, 1.0, -1.0)
    direction = vt.T @ ((s / (s * s + 0.01)) * (u.T @ signed))
    enabled = train[labels == 1]
    reference = _unit_vectors(enabled.sum(axis=0, keepdims=True), 1, width)[0]
    threshold = np.asarray(np.min(enabled @ reference))
    queries = np.concatenate((test, general))
    scores = np.stack(
        ((queries - mean) @ direction, (queries @ reference) - threshold), axis=1
    )
    expected = {
        "scores": scores,
        "threshold": threshold,
        "direction": direction,
        "allow": np.stack((scores[:, 0] > 0, scores[:, 1] >= 0), axis=1),
    }
    for key, want in expected.items():
        got = np.asarray(policy[key])
        if (
            got.shape != want.shape
            or got.dtype != want.dtype
            or not np.isfinite(got).all()
        ):
            raise ValueError(f"Invalid gate field {key}")
        if key == "allow":
            np.testing.assert_array_equal(got, want, err_msg=key)
        else:
            np.testing.assert_allclose(got, want, atol=1e-10, rtol=0, err_msg=key)
    # Even a tiny score edit within numerical tolerance must not cross a gate.
    saved = np.asarray(policy["scores"])
    np.testing.assert_array_equal(policy["allow"][:, 0], saved[:, 0] > 0)
    np.testing.assert_array_equal(policy["allow"][:, 1], saved[:, 1] >= 0)
    return expected
