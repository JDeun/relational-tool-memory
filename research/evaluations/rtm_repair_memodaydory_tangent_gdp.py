"""Single-token bounds for the synthetic eight-wide layer-46 GDP update.

The initial recurrent state is zero. Bounds are for the real-valued formulas
with FP64 fixture constants. Small guards cover ordinary evaluation roundoff,
not a machine-checked interval proof for a particular BLAS implementation.
"""

from functools import lru_cache

import numpy as np
from rtm_repair_memodaydory_tangent_suffix import _fixture

_GUARD = 128 * np.finfo(np.float64).eps
_GDP_EPS = 1e-6


@lru_cache(maxsize=1)
def _constants():
    net, cond = _fixture(False)
    c = net.c
    if c["layer_types"][46] != "linear_attention" or tuple(
        c[k]
        for k in (
            "linear_num_householder",
            "linear_num_value_heads",
            "linear_value_head_dim",
            "linear_num_key_heads",
            "linear_key_head_dim",
        )
    ) != (3, 4, 2, 2, 3):
        raise ValueError("Expected the eight-wide synthetic GDP layout")
    layer = "model.layers.46."
    loop, mixer = layer + "loop_conditioning.", layer + "mixer."

    def get(key):
        return net.w[key].detach().numpy()

    def affine(name):
        weight = get(name + ".weight")
        bias = name + ".bias"
        return weight, get(bias) if bias in net.w else np.zeros(len(weight))

    def control(tag):
        weight, bias = affine(loop + tag)
        return weight @ cond.detach().numpy() + bias

    # Fuse conditioning into a fixed affine map of the RMS-normalized input.
    down, down_bias = affine(loop + "down_proj")
    up, up_bias = affine(loop + "up_proj")
    up = up * control("adapter_gate")
    mix = np.eye(8) + up @ down
    matrix = mix * ((1 + control("gamma_head")) * get(layer + "norm.weight"))
    bias = mix @ control("beta_head") + up @ down_bias + up_bias
    projections, offsets = zip(
        *(affine(mixer + t + "_proj") for t in "vkqbz"), strict=True
    )
    stacked = np.vstack(projections)
    pre = stacked @ matrix
    offset = stacked @ bias + np.concatenate(offsets)
    # With no history only the last causal convolution tap survives.
    tap = get(mixer + "conv1d.weight")[:, 0, -1]
    pre[:48] *= tap[:, None]
    offset[:48] *= tap
    out, ob = affine(mixer + "out_proj")
    mult = 1 + control("gate_head")
    out = mult[:, None] * out * get(mixer + "norm.weight")
    return pre, offset, out, mult * ob, float(c["rms_norm_eps"])


def _inputs(h, radius, matrix, bias, eps):
    # Augment x by sqrt(8 eps). The normalized lifted ball lies in the
    # spherical cap with half angle asin(r/||center||) if r < ||center||.
    # A linear functional reaches its pole, or its cap-boundary maximum.
    scale = np.maximum(np.max(abs(h), axis=1), np.sqrt(8 * eps))
    center = h / scale[:, None]
    length = np.sqrt((center**2).sum(1) + (np.sqrt(8 * eps) / scale) ** 2)
    with np.errstate(over="ignore"):
        sine = np.minimum(1, (radius / scale) / length)[:, None]
    cosine = np.sqrt(np.maximum(0, 1 - sine**2))
    proj = (center / length[:, None]) @ matrix.T
    size = np.linalg.norm(matrix, axis=1)
    side = np.sqrt(np.maximum(0, (1 + _GUARD) * size**2 - proj**2))

    def support(p):
        pole = (sine >= 1) | (p >= cosine * size)
        return np.where(pole, size, p * cosine + side * sine)

    pad = _GUARD * (1 + abs(bias) + size)
    return (
        bias - np.sqrt(8) * support(-proj) - pad,
        bias + np.sqrt(8) * support(proj) + pad,
    )


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _silu(lo, hi):
    a, b = lo * _sigmoid(lo), hi * _sigmoid(hi)
    # The unique minimum occurs in (-1.28,-1.27) and exceeds -0.278465.
    lower = np.where((lo <= -1.27) & (hi >= -1.28), -0.278465, np.minimum(a, b))
    return lower, np.maximum(a, b)


def _square_bounds(lo, hi):
    minimum = np.maximum(0.0, np.maximum(lo, -hi))
    maximum = np.maximum(abs(lo), abs(hi))
    return minimum**2, maximum**2


def _unit(lo, hi, eps):
    # x_i/sqrt(x_i²+C) increases with x_i. For the other coordinates,
    # choose the smallest or largest C according to the endpoint's sign.
    low2, high2 = _square_bounds(lo, hi)
    small = low2.sum(-1, keepdims=True)
    large = high2.sum(-1, keepdims=True)
    other_min = eps + np.maximum(0, (1 - _GUARD) * small - low2)
    other_max = eps + ((1 + _GUARD) * large - high2)
    a = lo / np.sqrt(lo**2 + np.where(lo < 0, other_min, other_max))
    b = hi / np.sqrt(hi**2 + np.where(hi > 0, other_min, other_max))
    length = np.sqrt(large[..., 0] / (large[..., 0] + eps))
    return a, b, length


def _mul(a, b):
    products = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return np.minimum.reduce(products), np.maximum.reduce(products)


def _dot(a, b):
    low, high = _mul(a, b)
    cap = a[2] * b[2]
    return np.maximum(low.sum(-1), -cap), np.minimum(high.sum(-1), cap)


def _heads(lo, hi):
    # Three Householders, two key heads shared by four value heads.
    batch = len(lo)
    v = _silu(lo[:, :24], hi[:, :24])
    v = tuple(a.reshape(batch, 3, 4, 2) for a in v)
    k = _silu(lo[:, 24:42], hi[:, 24:42])
    k = _unit(*(a.reshape(batch, 3, 2, 3) for a in k), _GDP_EPS)
    k = tuple(np.repeat(a, 2, axis=2) for a in k)
    q = _silu(lo[:, 42:48], hi[:, 42:48])
    q = _unit(*(a.reshape(batch, 2, 3) for a in q), _GDP_EPS)
    q = tuple(np.repeat(a, 2, axis=1) for a in q)
    beta = tuple(_sigmoid(a[:, 48:60]).reshape(batch, 3, 4) for a in (lo, hi))
    z = _silu(lo[:, 60:], hi[:, 60:])
    return v, k, q, beta, z


def _gated(lo, hi):
    v, k, q, beta, z = _heads(lo, hi)
    # Start at the query and traverse the state updates backwards.
    # r_j = q - sum_{i>j} c_i k_i, c_j = beta_j <r_j,k_j>.
    # Since I-beta k k' contracts, ||r_j|| <= ||q||. The zero initial
    # state eliminates decay, leaving sum_j c_j v_j / sqrt(3).
    keys = [tuple(a[:, j] for a in k) for j in range(3)]
    terms = []
    low = high = 0.0
    for j in (2, 1, 0):
        left, right = _dot(q, keys[j])
        for coeff, key in terms:
            a, b = _mul(coeff, _dot(key, keys[j]))
            left, right = left - b, right - a
        cap = q[2] * keys[j][2]
        coeff = _mul(
            (np.maximum(left, -cap), np.minimum(right, cap)),
            tuple(a[:, j] for a in beta),
        )
        terms.append((coeff, keys[j]))
        a, b = _mul(tuple(t[..., None] for t in coeff), tuple(t[:, j] for t in v))
        low, high = low + a, high + b

    # Energy decreases by (2/beta_j - ||k_j||²) c_j² at each step.
    # The smallest singular value is 1-beta_j||k_j||². Telescoping and
    # weighted Cauchy-Schwarz bound each output even if dot intervals widen.
    strength = beta[1] * k[2] ** 2
    energy = q[2] ** 2 * (1 - np.prod(1 - strength, axis=1) ** 2 + _GUARD)
    vmax2 = np.maximum(abs(v[0]), abs(v[1])) ** 2
    dual = ((beta[1] / (2 - strength))[..., None] * vmax2).sum(1)
    limit = np.sqrt(energy[..., None] * dual)
    result = np.maximum(low, -limit), np.minimum(high, limit)
    plain = tuple(a.reshape(len(lo), 8) / np.sqrt(3) for a in result)
    return tuple(a.reshape(len(lo), 2, 4) for a in _mul(plain, z))


def _support(lo, hi, c, eps):
    # For t in the pre-RMS box split c = d + e. Put B = sup_box e·t.
    # Cauchy-Schwarz on (t,sqrt(eps)) bounds c·t / sqrt(||t||²+eps)
    # by sqrt(||d||² + max(0,B)²/eps). Every d is valid. Tighten by
    # bisecting B(lambda) = eps*lambda for d=clip(c,lambda*lo,lambda*hi).
    left = np.zeros(c.shape[:-1])
    right = np.linalg.norm(c, axis=-1) / (2 * np.sqrt(eps))
    for _ in range(22):
        lam = (left + right) * 0.5
        d = np.clip(c, lam[..., None] * lo, lam[..., None] * hi)
        e = c - d
        b = np.maximum(e * lo, e * hi).sum(-1)
        raise_left = b > eps * lam
        left = np.where(raise_left, lam, left)
        right = np.where(raise_left, right, lam)
    dual = np.sqrt((d**2).sum(-1) + np.maximum(0, b) ** 2 / eps)
    # A signed bound can also preserve negative contributions across groups.
    small, large = _square_bounds(lo, hi)
    top = np.maximum(c * lo, c * hi).sum(-1)
    box = top / np.sqrt(np.where(top < 0, large.sum(-1), small.sum(-1)) + eps)
    return np.minimum(dual, box)


def bound(h, radius, w):
    """Bound |w·(layer46(x)-x)| and ||layer46(x)-x|| for ||x-h|| <= radius.

    Accept FP64 NumPy arrays h[N,8], radius[N], w[8] or w[N,8]. Return
    two FP64 vectors of length N. This model has one token and no prefix.
    """
    if (
        any(
            type(a) is not np.ndarray
            or a.dtype != np.float64
            or not np.isfinite(a).all()
            for a in (h, radius, w)
        )
        or h.ndim != 2
        or not len(h)
        or h.shape[1] != 8
        or radius.shape != (len(h),)
        or (radius < 0).any()
        or w.shape not in ((8,), h.shape)
    ):
        raise ValueError("Expected finite FP64 rows, nonnegative radii and directions")
    pre, offset, out, bias, eps = _constants()
    lo, hi = _gated(*_inputs(h, radius, pre, offset, eps))
    # Group RMS on four coordinates is 2 t / sqrt(||t||² + 4 eps).
    lower, upper, length = _unit(lo, hi, 4 * eps)
    low, high = (2 * a.reshape(len(h), 8) for a in (lower, upper))
    center, half = (low + high) / 2, (high - low) / 2
    output_box = abs(center @ out.T + bias) + half @ abs(out.T)
    box_norm = np.linalg.norm(output_box, axis=1)
    global_norm = 2 * np.linalg.norm(length, axis=1) * np.linalg.norm(
        out, ord=2
    ) + np.linalg.norm(bias)
    norm = np.minimum(box_norm, global_norm)

    w = np.broadcast_to(w, h.shape)
    # Normalize directions before the dual solve so its squared norms do not
    # underflow for small weights or overflow for large ones.
    magnitude = np.max(abs(w), axis=1)
    w = w / np.where(magnitude > 0, magnitude, 1.0)[:, None]
    c = (w @ out).reshape(len(h), 2, 4)
    constant = w @ bias
    upper = 2 * _support(lo, hi, c, 4 * eps).sum(-1) + constant
    lower = 2 * _support(lo, hi, -c, 4 * eps).sum(-1) - constant
    size = np.linalg.norm(w, axis=1)
    proj = np.minimum(np.maximum(upper, lower), size * norm)
    return (proj + 1e-11 * size) * magnitude, norm + 1e-11
