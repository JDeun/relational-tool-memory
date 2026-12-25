"""Independent scalar replay of five toy trajectories and five readout rules."""

import math

import numpy as np


def _array(x, shape, dtype):
    if (
        type(x) is not np.ndarray
        or x.shape != shape
        or x.dtype != dtype
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Expected finite {dtype} array of shape {shape}")


def _sign(x):
    return (x > 0) - (x < 0)


def _scores(y, gate, peer_gate, own, peer, projected, coefficients):
    # The projection describes the original turn, including on the reverse path.
    # Only y varies by path. Neither 46 nor 51 consumes an earlier adjusted score.
    direction = _sign(gate)
    terms = (
        1.0,
        abs(own),
        abs(peer),
        direction * own,
        _sign(peer_gate) * peer,
        y * direction,
        abs(y),
        projected * direction,
    )
    try:
        adjustment = math.fsum(
            c * (gate * term) for c, term in zip(coefficients, terms, strict=True)
        )
    except OverflowError as exc:
        raise ValueError("Nonfinite fitted adjustment") from exc
    fit = y + adjustment
    boost = 0.4 * abs(gate)
    scores = (y, y + 0.4 * gate, y + boost * _sign(y), fit, fit + boost * _sign(fit))
    if not all(map(math.isfinite, scores)):
        raise ValueError("Nonfinite late score")
    return scores


def verify(base, a, projection, coef, bits, exits):
    """Check [path, rule, pair, endpoint] outputs, with no transfer between rows."""
    if type(a) is not np.ndarray or a.ndim != 2 or not len(a):
        raise ValueError("Expected nonempty paired gates")
    n = len(a)
    _array(a, (n, 2), np.float64)
    _array(base, (5, n, 2, 3), np.float64)
    _array(projection, (n, 2, 2), np.float64)
    _array(coef, (8,), np.float64)
    _array(bits, (5, 5, n, 2), np.bool_)
    _array(exits, (5, 5, n, 2), np.int8)
    if not np.all(base[..., 0] == base[:1, ..., 0]):
        raise ValueError("Layer 42 differs across paths")
    if not np.isin(exits, (42, 46, 51)).all():
        raise ValueError("Unknown exit stage")
    coefficients = coef.tolist()
    for pair in range(n):
        gates = a[pair].tolist()
        early = base[0, pair, :, 0].tolist()
        for row in (0, 1):
            other = row ^ 1
            for path in range(5):
                pending = list(range(5))
                for index, stage in enumerate((42, 46, 51)):
                    if not pending:
                        break
                    if index == 0:
                        values = (early[row],) * 5
                    else:
                        values = _scores(
                            float(base[path, pair, row, index]),
                            gates[row],
                            gates[other],
                            early[row],
                            early[other],
                            float(projection[pair, row, index - 1]),
                            coefficients,
                        )
                    following = []
                    for rule in pending:
                        value = values[rule]
                        if stage != 51 and abs(value) < 0.25:
                            following.append(rule)
                            continue
                        key = (path, rule, pair, row)
                        if exits[key] != stage or bits[key] != (value > 0):
                            raise ValueError(f"Incorrect exit or sign at {key}")
                    pending = following
    return True
