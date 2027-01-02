"""Whole-scenario span heads and a bounded message at the final embedding."""

import numpy as np
from rtm_repair_memodaydory_field_fit import _nested
from rtm_repair_memodaydory_site_fit import _labels, _unit


def _array(x, shape, dtype=np.float64):
    if (
        not isinstance(x, np.ndarray)
        or x.shape != shape
        or x.dtype != dtype
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Expected finite {dtype} array of shape {shape}")


def _width(x, ndim):
    if not isinstance(x, np.ndarray) or x.ndim != ndim or x.shape[-1] < 1:
        raise ValueError("Expected a nonempty feature axis")
    return x.shape[-1]


def fit(record, question, h1, y):
    """Read span interactions and untouched layer 1 with nested RMS calibration."""
    d = _width(record, 3)
    _array(record, (8, 8, d))
    _array(question, (8, 8, d))
    _array(h1, (8, 8, d), np.float32)
    individual, same = _labels(y, (8, 8))
    a, b = _unit(record), _unit(question)
    x = _unit(np.concatenate((a, b, _unit(a * b), _unit(np.abs(a - b))), axis=-1))
    left, right = x[:, ::2], x[:, 1::2]
    pair = np.concatenate((np.abs(left - right), left * right), axis=-1)
    level, _, t0 = _nested(x, individual)
    relation, _, t1 = _nested(pair, same)
    late, weight, t2 = _nested(_unit(h1.astype(np.float64)), individual)
    result = {
        "level": level,
        "relation": relation,
        "late": late,
        "weight": weight,
        "scales": np.column_stack((t0, t1, t2)),
    }
    if any(not np.isfinite(x).all() for x in result.values()):
        raise ArithmeticError("Nonfinite fitted quantity")
    return result


def _shrink(value, scale):
    t = scale[:, None]
    denom = np.hypot(value, t)
    return np.divide(value, denom, where=t > 0, out=np.zeros_like(value))


def move(level, relation, weight, scales, norm):
    """Use a partner prediction, with no labels, to propose one additive write."""
    d = _width(weight, 2)
    _array(weight, (8, d))
    _array(level, (8, 8))
    _array(relation, (8, 4))
    _array(scales, (8, 3))
    _array(norm, (8, 8))
    if (norm < 0).any() or (scales < 0).any():
        raise ValueError("Expected nonnegative lengths and RMS values")
    unary = _shrink(level, scales[:, 0])
    q = _shrink(relation, scales[:, 1])
    partner = np.arange(8) ^ 1
    message = np.arctanh(np.tanh(q).repeat(2, axis=1) * np.tanh(unary[:, partner]))
    amplitude = 0.05 * np.minimum(norm, norm[:, partner]) * message
    return {
        "unary": unary,
        "message": message,
        "joint": unary + message,
        "amplitude": amplitude,
        "delta": amplitude[:, :, None] * _unit(weight)[:, None, :],
    }
