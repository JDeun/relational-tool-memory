"""Euclidean enclosures for the three frozen toy MLPs preceding layer 46."""

from functools import lru_cache

import numpy as np
from rtm_repair_memodaydory_tangent_suffix import _fixture


@lru_cache(maxsize=3)
def _fold(j):
    """Fold fixed conditioning into x + B relu(A u + b)^2, u = x / s."""
    net, condition = _fixture(False)
    if net.c["layer_types"][j] != "mlp" or net.c["hidden_act"] != "relu2":
        raise ValueError("Expected a squared ReLU block")
    key = f"model.layers.{j}."

    def matrix(name):
        if key + name + ".bias" in net.w:
            raise ValueError("Unexpected projection bias")
        return net.w[key + name + ".weight"].numpy()

    def fixed(name):
        return net.linear(key + "loop_conditioning." + name, condition).numpy()

    down = matrix("loop_conditioning.down_proj")
    up = matrix("loop_conditioning.up_proj")
    adapter = np.eye(8) + (up * fixed("adapter_gate")) @ down
    inner = matrix("mixer.up_proj") @ adapter
    a = inner * ((1 + fixed("gamma_head")) * matrix("norm") * np.sqrt(8))
    b = inner @ fixed("beta_head")
    outer = (1 + fixed("gate_head"))[:, None] * matrix("mixer.down_proj")
    for v in (a, b, outer):
        v.setflags(write=False)
    return a, b, outer, 8 * net.c["rms_norm_eps"]


def _secants(z, width):
    """Bound every divided difference from z on [z-width, z+width].

    Convexity puts the extreme slopes at the two ends. Avoid subtraction of
    close squares, including at zero width or when an interval crosses zero.
    """
    safe = np.where(width == 0, 1, width)
    positive = np.minimum(np.maximum(z, 0), width)
    left = np.where(z >= width, 2 * z - width, positive * (positive / safe))
    right = np.maximum(np.minimum(z, 0) + width, 0)
    high = np.where(z >= 0, 2 * z + width, right * (right / safe))
    return (left + high) * 0.5, (high - left) * 0.5


def _op(matrix):
    return np.linalg.norm(matrix, ord=2, axis=(-2, -1))


def _block(x, radius, layer):
    a, b, outer, offset = _fold(layer)
    s = np.hypot(np.hypot.reduce(x, axis=-1), np.sqrt(offset))
    u = x / s[:, None]
    projection = u @ a.T
    z = projection + b
    activated = np.maximum(z, 0) ** 2
    center = x + activated @ outer.T

    # Append sqrt(offset) to x. For r < s the angular radius of its normalized
    # ball is at most asin(t), t = r/s. Otherwise use the entire unit sphere.
    t = np.minimum(radius, s) / s
    cosine = np.sqrt((1 - t) * (1 + t))
    chord = np.where(t < 1, t * np.sqrt(2 / (1 + cosine)), 2)
    # Each augmented projection row [a_i,0] splits into a radial part and
    # a tangent part. Their displacements are bounded by chord^2/2 and t.
    tangent = a - projection[..., None] * u[:, None, :]
    length = np.hypot(
        np.linalg.norm(tangent, axis=-1),
        projection * (np.sqrt(offset) / s)[:, None],
    )
    row_norms = np.linalg.norm(a, axis=1)
    width = np.minimum(
        chord[:, None] * row_norms,
        t[:, None] * length + 0.5 * chord[:, None] ** 2 * abs(projection),
    )
    mid, half = _secants(z, width)
    linear = (outer * mid[:, None, :]) @ a
    gain = _op(outer)
    # For diagonal uncertainty |D_ii| <= half_i, bound ||B D A Δu||
    # once with coordinate intervals and once by splitting D across B and A.
    root = np.sqrt(half)
    uncertain = np.minimum(
        gain * np.linalg.norm(half * width, axis=1),
        _op(outer * root[:, None, :]) * _op(a * root[..., None]) * chord,
    )
    # Direct bound valid even when the ball reaches the origin. In particular
    # the activation cannot exceed relu(||a_i|| + b_i)^2.
    max_activation = np.maximum(row_norms + b, 0) ** 2
    bound = np.minimum((mid + half) * width, max_activation)
    direct = radius + gain * np.linalg.norm(bound, axis=1)

    # For normalization in augmented space, J=(I-u u^T)/s restricted to the
    # original coordinates. With unit direction (radial a, tangent b), the
    # second derivative norm is sqrt(4 a^2 b^2 + b^4)/s^2 <= 2/(sqrt(3)s^2).
    # Taylor along the segment and s(v) >= s - v*r give remainder at most
    # 2/sqrt(3) * sum_{k>=2} t^k/k <= t^2/(sqrt(3)(1-t)) for t < 1.
    jac = (np.eye(8) - u[..., None] * u[:, None, :]) / s[:, None, None]
    residual = np.eye(8) + linear @ jac
    remainder = t**2 / (np.sqrt(3) * np.where(t < 1, 1 - t, 1))
    local = _op(residual) * radius + _op(linear) * remainder + uncertain
    best = np.where(t < 1, np.minimum(local, direct), direct)
    # The bounds above are real-arithmetic inequalities. Pad the small FP64
    # matrix computations for roundoff; this is not interval-certified BLAS.
    scale = 1 + s + best + gain * np.linalg.norm(max_activation)
    return center, np.nextafter(best + 1024 * np.finfo(np.float64).eps * scale, np.inf)


def enclose(h, radius):
    """Return FP64 centers [N,3,8] and enclosing radii [N,3] after 43, 44, 45."""
    if (
        type(h) is not np.ndarray
        or h.dtype != np.float64
        or h.ndim != 2
        or not len(h)
        or h.shape[1] != 8
        or not np.isfinite(h).all()
        or type(radius) is not np.ndarray
        or radius.dtype != np.float64
        or radius.shape != (len(h),)
        or not np.isfinite(radius).all()
        or (radius < 0).any()
    ):
        raise ValueError("Expected finite FP64 [N,8] and nonnegative FP64 [N]")
    centers, radii = [], []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for layer in (43, 44, 45):
            h, radius = _block(h, radius, layer)
            centers.append(h)
            radii.append(radius)
    return np.stack(centers, axis=1), np.stack(radii, axis=1)
