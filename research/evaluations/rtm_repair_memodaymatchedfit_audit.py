"""Independent FP64 accounting of matched objectives and direct predictors."""

import numpy as np
from rtm_repair_memodaywriter_audit import _reader, _tensor


def _reconstruct(raw, x, z, readers, mask):
    """Use Gram matrices for the adapter penalty and affine score projections."""
    width = x.shape[-1]
    a, b, c = [_tensor(raw, k, (3, 4, width, 4)).astype(float) for k in "ABC"]
    v, u = [_tensor(raw, k, (3, 4, 4, width)).astype(float) for k in "VU"]
    energy = np.zeros((3, 4))
    start = np.empty((2, 2, 96, 16))
    end = np.empty((3, 2, 2, 96, 16))
    for lang in (0, 1):
        cols = np.arange(16) // 4 % 2 == lang
        amplitude = 2.0 * mask[:, cols].reshape(-1)
        pairs = [p[:, :, cols].reshape(2, -1, width).astype(float) for p in (x, z)]
        rx, rz = [tuple(t[lang] for t in h) for h in readers]
        loc, sx = rx[:2]
        left, right = pairs[0]
        diff = (left - right) / (2 * sx)
        context = ((left + right) / 2 - loc) / sx
        gate = 1 + np.tanh(context @ b / 2)
        odd = amplitude[:, None] * np.tanh(diff @ a) * gate
        even = np.tanh(context @ c)
        # Average over both signs cancels the cross term. Only the odd
        # contribution vanishes on items without a signed source.
        for latent, matrix in ((odd, v), (even, u)):
            gram = latent.swapaxes(-1, -2) @ latent
            energy += (gram * (matrix @ matrix.swapaxes(-1, -2))).sum((-2, -1))
        for j, (pair, reader) in enumerate(zip(pairs, (rx, rz), strict=True)):
            mu, sd, w, bias = reader
            midpoint = (pair.mean(0) - mu) @ (w / sd) + bias
            offset = (pair[0] - pair[1]) @ (w / sd) * (amplitude / 2)
            plain = np.stack((midpoint - offset, midpoint + offset))
            start[j][..., cols] = plain.reshape(2, 96, 8)
            # Each direct arm uses the learned factors from X, with its own
            # readout. The extra term's standard deviation cancels.
            k = 2 + j
            signed = (odd[:, k] @ (v[:, k] @ w)[..., None])[..., 0]
            common = (even[:, k] @ (u[:, k] @ w)[..., None])[..., 0]
            fitted = plain[None] + common[:, None] + np.stack((-signed, signed), 1)
            end[:, j][..., cols] = fitted.reshape(3, 2, 96, 8)
    return energy / (96 * 16 * width), start, end


def check(raw, pack, i, head, mask):
    """Maximum initial, final and accounting loss errors by bank and route.

    For nonlinear internal paths replay the objectives on measured scores.
    For both affine controls independently recover initial and final scores.
    """
    if i not in (0, 1):
        raise ValueError("Unexpected backbone")
    width = (1024, 1536)[i]
    labels = pack["labels"]
    if labels.shape != (96, 16, 2) or labels.dtype != np.bool_:
        raise ValueError("Expected Boolean endpoint labels")
    if mask.shape != (96, 16) or mask.dtype != np.bool_:
        raise ValueError("Expected Boolean relevance mask")
    for key, shape in (("ns", (3, 4, 3)), ("base", (3, 4))):
        value = raw[key]
        if value.shape != shape or value.dtype.kind not in "iu" or value.min() <= 0:
            raise ValueError("Invalid training resources")
    grad = _tensor(raw, "grad", (3, 4, 48))
    loss = _tensor(raw, "loss", (3, 4, 49, 3)).astype(float)
    if grad.min() <= 0 or loss.min() < 0:
        raise ValueError("Invalid optimization diagnostics")
    initial, final = [
        _tensor(raw, k, (3, 4, 2, 96, 16)).astype(float)
        for k in ("initialPred", "fitPred")
    ]
    x, z = [
        _tensor(pack, "qg"[i] + "_" + key, (2, 96, 16, width)) for key in ("x", "z")
    ]
    readers = [_reader(head, k, width) for k in ("avgX", "avgZ")]
    energy, start, end = _reconstruct(raw, x, z, readers, mask)
    # Before learning, both output factors are zero. The confidence target
    # differs between banks, but has no effect on their forward pass.
    np.testing.assert_array_equal(loss[:, :, 0, 2], 0)
    for observed, expected in (
        (initial, initial[0]),
        (initial[:, 2:], start),
        (final[:, 2:], end),
    ):
        np.testing.assert_allclose(
            observed,
            np.broadcast_to(expected, observed.shape),
            atol=1e-4,
            rtol=0,
            equal_nan=False,
        )
    q = np.array([0.93, 0.74, 0.83])[:, None, None, None]
    y = np.moveaxis(2.0 * labels - 1.0, -1, 0)
    # Even a masked item has a signed supervision target. Only its
    # contribution to the source-dependent shift is suppressed.
    target = q * y[::-1] + (1 - q) * y
    accounting = loss[..., 0] - (loss[..., 1] + 0.01 * loss[..., 2])
    error = np.max(np.abs(accounting), -1)
    for index, pred, penalty in (
        (0, initial, np.zeros_like(energy)),
        (-1, final, energy),
    ):
        mse = np.square(pred - target[:, None]).mean((2, 3, 4))
        expected = np.stack((mse + 0.01 * penalty, mse, penalty), axis=-1)
        error = np.maximum(error, np.abs(loss[:, :, index] - expected).max(-1))
    np.testing.assert_allclose(error, 0.0, atol=1e-4, rtol=0, equal_nan=False)
    return error
