"""Replay the supervised objectives and direct readers of R9620 and R9621."""

import numpy as np
from rtm_repair_memodaywriter_audit import _reader, _tensor


def _reconstruct(raw, x, z, readers):
    """Recover penalty and direct scores without materializing any full shifts."""
    width = x.shape[-1]
    a, b, c = [_tensor(raw, k, (3, 3, width, 4)).astype(float) for k in "ABC"]
    v, u = [_tensor(raw, k, (3, 3, 4, width)).astype(float) for k in "VU"]
    energy = np.zeros((3, 3))
    scores = np.empty((3, 2, 2, 96, 16))
    for lang in (0, 1):
        mask = np.arange(16) // 4 % 2 == lang
        rows = [
            pair[:, :, mask, :].reshape(2, -1, width).astype(float) for pair in (x, z)
        ]
        rx, rz = [tuple(part[lang] for part in reader) for reader in readers]
        loc, scale = rx[:2]
        left, right = rows[0]
        diff = (left - right) / (2 * scale)
        center = ((left + right) * 0.5 - loc) / scale
        odd = np.tanh(diff @ a) * (1 + np.tanh(center @ b / 2))
        even = np.tanh(center @ c)
        # Averaging over the two signs cancels their cross term. For each
        # component ||H W||_F^2 = tr((H^T H)(W W^T)).
        for h, w in ((odd, v), (even, u)):
            gram = h.swapaxes(-2, -1) @ h
            energy += (gram * (w @ w.swapaxes(-2, -1))).sum((-2, -1))

        for j, (pair, reader) in enumerate(zip(rows, (rx, rz), strict=True)):
            mu, sd, axis, bias = reader
            # Signs -1,+1 select right,left. The output standard deviation
            # multiplying the learned term cancels the reader's division.
            plain = ((pair[::-1] - mu) / sd) @ axis + bias
            signed = (odd[:, j + 1] @ (v[:, j + 1] @ axis)[..., None])[..., 0]
            common = (even[:, j + 1] @ (u[:, j + 1] @ axis)[..., None])[..., 0]
            values = plain[None] + common[:, None] + np.stack((-signed, signed), axis=1)
            scores[:, j][..., mask] = values.reshape(3, 2, 96, 8)
    return energy / (96 * 16 * width), scores


def check(raw, bank, i, head):
    """Return maximal absolute loss discrepancies, bank by learner.

    The frozen nonlinear internal reader's loss uses the recorded predictions.
    Optimization diagnostics are checked without requiring convergence.
    """
    if i not in (0, 1):
        raise ValueError("Unexpected backbone")
    width = (1024, 1536)[i]
    labels = bank["labels"]
    if labels.shape != (96, 16, 2) or labels.dtype != np.bool_:
        raise ValueError("Expected Boolean labels for both endpoints")
    for key, shape in (("ns", (3, 3, 3)), ("base", (3, 3))):
        value = raw[key]
        if value.shape != shape or value.dtype.kind not in "iu" or value.min() <= 0:
            raise ValueError("Invalid elapsed time or storage")
    grad = _tensor(raw, "grad", (3, 3, 48))
    loss = _tensor(raw, "loss", (3, 3, 49, 3)).astype(float)
    if grad.min() <= 0 or loss.min() < 0:
        raise ValueError("Invalid optimization diagnostics")
    pred = _tensor(raw, "fitPred", (3, 3, 2, 96, 16)).astype(float)
    x, z = [
        _tensor(bank, "qg"[i] + "_" + key, (2, 96, 16, width)) for key in ("x", "z")
    ]
    readers = [_reader(head, k, width) for k in ("avgX", "avgZ")]
    penalty, direct = _reconstruct(raw, x, z, readers)
    np.testing.assert_allclose(pred[:, 1:], direct, atol=1e-4, rtol=0, equal_nan=False)
    q = np.array([0.93, 0.74, 0.83])[:, None, None, None]
    y = np.moveaxis(2.0 * labels - 1.0, -1, 0)
    target = q * y[::-1] + (1 - q) * y
    mse = np.square(pred - target[:, None]).mean((2, 3, 4))
    expected = np.stack((mse + 0.01 * penalty, mse, penalty), axis=-1)
    accounting = loss[..., 0] - (loss[..., 1] + 0.01 * loss[..., 2])
    error = np.maximum(
        np.max(np.abs(accounting), -1), np.max(np.abs(loss[:, :, -1] - expected), -1)
    )
    np.testing.assert_allclose(error, 0.0, atol=1e-4, rtol=0, equal_nan=False)
    return error
