"""Independent float64 replay of a final residual write through RMSNorm and the A/B head."""

import numpy as np


def _field(packet, key, shape):
    if key not in packet:
        raise ValueError(f"Missing {key}")
    value = np.asarray(packet[key])
    kinds = "f" if shape else "iuf"
    if value.shape != shape or value.dtype.kind not in kinds:
        raise ValueError(f"Invalid {key}, expected real values of shape {shape}")
    value = value.astype(np.float64, copy=False)
    if not np.isfinite(value).all():
        raise ValueError(f"Nonfinite {key}")
    return value


def _read(packet, h, derivative):
    h = np.asarray(h)
    if h.ndim < 1 or not h.size or h.dtype.kind != "f":
        raise ValueError(
            "Expected nonempty floating residuals with a final feature axis"
        )
    h = h.astype(np.float64, copy=False)
    if not np.isfinite(h).all():
        raise ValueError("Nonfinite residual")
    width = h.shape[-1]
    gain = _field(packet, "gain", (width,))
    head = _field(packet, "head", (2, width))
    bias = _field(packet, "bias", (2,))
    eps = float(_field(packet, "eps", ()))
    cap = float(_field(packet, "cap", ()))
    if eps <= 0 or cap < 0:
        raise ValueError("Expected positive RMS epsilon and nonnegative logit cap")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + eps)
        normalized = h / rms
        raw = (normalized * gain) @ head.T + bias
        if not np.isfinite(rms).all() or not np.isfinite(raw).all():
            raise ValueError("Nonfinite normalization or projection")
        if cap:
            squashed = np.tanh(raw / cap)
            output = cap * squashed
        else:
            output = raw
        if derivative:
            # Pull the signed A-B head derivative back through both the gain
            # and the dependence of the denominator on the whole residual.
            slopes = 1 - squashed**2 if cap else np.ones_like(raw)
            upstream = (slopes[..., :1] * head[0] - slopes[..., 1:] * head[1]) * gain
            radial = np.mean(upstream * normalized, axis=-1, keepdims=True)
            output = (upstream - normalized * radial) / rms
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite replay")
    return output


def logits(packet, h):
    """Replay A and B for residuals of shape (..., D), using the effective gain."""
    return _read(packet, h, False)


def gradient(packet, h):
    """Differentiate the final A-B logit difference with respect to each residual."""
    return _read(packet, h, True)


def verify(packet):
    """Compare independent replay with live unmodified, autograd and signed-write rows."""
    hidden = np.asarray(packet.get("hidden"))
    if hidden.ndim != 2 or not hidden.size:
        raise ValueError("Expected hidden residuals [N, D]")
    n, width = hidden.shape
    hidden = _field(packet, "hidden", (n, width))
    base = _field(packet, "base", (n, 2))
    grad = _field(packet, "grad", (n, width))
    rows = np.asarray(packet.get("liveRow"))
    if (
        rows.ndim != 1
        or not rows.size
        or rows.dtype.kind not in "iu"
        or (rows < 0).any()
        or (rows >= n).any()
    ):
        raise ValueError("Expected nonempty in-range integer live row indices")
    write = _field(packet, "liveWrite", (rows.size, width))
    live = _field(packet, "live", (rows.size, 2, 2))

    with np.errstate(over="ignore", invalid="ignore"):
        base_error = abs(logits(packet, hidden) - base).max()
        delta = np.linalg.norm(gradient(packet, hidden) - grad, axis=1)
        norm = np.linalg.norm(grad, axis=1)
        if not np.isfinite(norm).all() or np.any((norm == 0) & (delta != 0)):
            raise ValueError("Undefined relative gradient error")
        gradient_error = (delta / np.where(norm == 0, 1.0, norm)).max()
        plus = logits(packet, hidden[rows] + write)
        minus = logits(packet, hidden[rows] - write)
        live_error = abs(np.stack((plus, minus), axis=1) - live).max()
    for label, error, limit in (
        ("base", base_error, 0.002),
        ("gradient", gradient_error, 1e-4),
        ("live", live_error, 0.002),
    ):
        if not np.isfinite(error) or error > limit:
            raise ValueError(f"{label} replay error {error} exceeds {limit}")
    return {
        "maxBaseError": base_error,
        "maxGradientError": gradient_error,
        "maxLiveError": live_error,
        "passed": np.asarray(True),
    }
