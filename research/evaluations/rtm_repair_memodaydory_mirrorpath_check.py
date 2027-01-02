"""Independent NumPy audit of a masked endpoint reflection and its local probe."""

from numbers import Real

import numpy as np
from rtm_repair_memodaydory_mirror_check import verify as verify_reflection


def _bits(observed, expected, name):
    dtype = np.uint32 if observed.itemsize == 4 else np.uint64
    if not np.array_equal(observed.view(dtype), expected.view(dtype)):
        raise ValueError(f"Incorrect {name} bits")


def _geometry(xend, plan, reflected, sent, early, probe, unit):
    # Scale all changes by their own input row's scale, including the actual
    # post-addition change. The latter has one extra input-sized rounding term.
    x = xend.astype(np.float64)
    peak = abs(x).max(axis=1, keepdims=True)
    zero = peak[:, 0] == 0
    peak[zero] = 1
    x /= peak
    size = np.linalg.norm(x, axis=1)
    changes = []
    for name, value in (
        ("plan", plan),
        ("reflected", reflected),
        ("sent", sent),
        ("early", early),
    ):
        allowance = 0.05 * (1 + 16 * unit) + (2 * unit if name == "early" else 0)
        with np.errstate(over="ignore", under="ignore"):
            change = value.astype(np.float64) / peak
            length = np.linalg.norm(change, axis=1)
        if value[zero].any() or (length > allowance * size).any():
            raise ValueError(f"Exceeded 5% cap on {name}")
        changes.append(change)

    # Outside must be orthogonal to the whole pair's fixed subspace, even
    # when it nearly vanishes. Scale its error by the original plan norm.
    u, v = changes[:2]
    outside = (u - v) / 2
    parallel = (u + v) / 2
    length = np.linalg.norm(u, axis=1)
    bound = 32 * unit + 128 * np.finfo(float).eps * np.sqrt(x.shape[1]) + 2e-13
    for axis in (x, x[np.arange(8) ^ 1], np.broadcast_to(probe, x.shape)):
        dot = np.sum(outside * axis, axis=1)
        if (abs(dot) > bound * length * np.linalg.norm(axis, axis=1)).any():
            raise ValueError("Nonorthogonal outside projection")
    if (abs(np.sum(outside * parallel, axis=1)) > bound * length**2).any():
        raise ValueError("Parallel and outside writes overlap")
    return bound


def _probe(states, probe, local, eps, unit, bound):
    # Use independently scaled FP64 RMS normalization. The recorded probe
    # combines two factors multiplied in a different order by the model.
    x = states.astype(np.float64)
    root = np.sqrt(eps)
    scale = np.maximum(abs(x).max(axis=-1, keepdims=True), root)
    x /= scale
    x /= np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + (root / scale) ** 2)
    products = x * probe
    expected = products.sum(axis=-1)
    tolerance = 32 * unit * abs(products).sum(axis=-1)
    if not np.isfinite(local).all() or (abs(local - expected) > tolerance).any():
        raise ValueError("Incorrect normalized local probe")
    # Rounding both endpoint additions can change the probe even though the
    # unrounded reflection conserves its numerator and RMS denominator.
    norm_scale = np.sqrt(x.shape[-1]) * np.linalg.norm(probe)
    # Each 5% write leaves at least 95% of the input norm. The difference
    # of the two projections is twice the outside component.
    allowance = (
        tolerance[1]
        + tolerance[2]
        + (4 * unit + (2 * 0.05 / 0.95) * bound) * norm_scale
    )
    if (abs(local[1] - local[2]) > allowance).any():
        raise ValueError("Plan and reflection disagree on the local probe")


def verify(early, xend, plan, reflected, post, rank, probe, local, enable, mode, eps):
    """Verify the actual rounded write, paired projection, caps and local readout."""
    if (
        type(xend) is not np.ndarray
        or xend.ndim != 2
        or len(xend) != 8
        or type(enable) is not np.ndarray
        or enable.dtype != np.bool_
        or enable.shape != (4,)
        or not isinstance(mode, str)
        or mode not in ("original", "reflection", "parallel", "outside")
        or isinstance(eps, (bool, np.bool_))
        or not isinstance(eps, Real)
    ):
        raise ValueError("Invalid paired input, flags, mode or RMS epsilon")
    try:
        eps = float(eps)
    except OverflowError as exc:
        raise ValueError("Invalid RMS epsilon") from exc
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("Invalid RMS epsilon")
    verify_reflection(xend, plan, probe, reflected, rank)
    for value, shape in ((post, xend.shape), (early, xend.shape), (local, (4, 8))):
        if (
            type(value) is not np.ndarray
            or value.shape != shape
            or value.dtype != xend.dtype
            or not np.isfinite(value).all()
        ):
            raise ValueError("Invalid write or local trace")
    enabled = enable.repeat(2)
    if plan[~enabled].any() or reflected[~enabled].any():
        raise ValueError("Nonzero disabled step")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if mode == "original":
            sent = plan
        elif mode == "reflection":
            sent = reflected
        elif mode == "parallel":
            sent = (plan + reflected) / 2
        else:
            sent = (plan - reflected) / 2
        states = np.stack((xend, xend + plan, xend + reflected, post))
        if not np.isfinite(states).all() or not np.isfinite(sent).all():
            raise ValueError("Nonfinite intermediate endpoint")
        _bits(post, np.where(enabled[:, None], xend + sent, xend), "post")
        _bits(early, post - xend, "early")
    unit = float(np.finfo(xend.dtype).eps)
    scale = float(abs(probe).max())
    p = probe.astype(np.float64) / scale
    bound = _geometry(xend, plan, reflected, sent, early, p, unit)
    with np.errstate(over="ignore", under="ignore"):
        _probe(states, p, local.astype(np.float64) / scale, eps, unit, bound)
    return True
