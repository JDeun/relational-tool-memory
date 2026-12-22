"""Fixed, label-free relation similarity for a pair of historical executions."""

import ast
from collections import Counter
from itertools import pairwise
from math import isfinite

import numpy as np

_TYPES = (type(None), bool, int, float, complex, str, bytes, list, tuple, dict, set)


def _flatten(value, shape, atoms, numbers):
    """Keep container boundaries and typed leaves in traversal order."""
    kind = type(value)
    shape.append(kind.__name__)
    if kind in (list, tuple, dict, set):
        if kind is dict:
            value = value.items()
        elif kind is set:
            value = sorted(value, key=repr)
        for child in value:
            _flatten(child, shape, atoms, numbers)
        shape.append("end")
    else:
        atoms.append((kind, value))
        if kind in (float, int):
            numbers.append(float(value))
        elif kind is complex:
            numbers.extend((value.real, value.imag))


def _describe(value):
    shape, atoms, numbers = [], [], []
    _flatten(value, shape, atoms, numbers)
    if not all(map(isfinite, numbers)):
        raise ValueError("Expected finite numbers")
    if isinstance(value, bytes):
        value = value.decode("latin1")
    text = value if isinstance(value, str) else repr(value)
    return shape, atoms, text, numbers


def _relative(x, y):
    """Encode order, equality and a bounded, scale-independent signed change."""
    scale = max(abs(x), abs(y), 1.0)
    return [y < x, y == x, y > x, (1 + (y / scale - x / scale) / 2) / 2]


def _sequence(x, y):
    """Compare lengths, multiplicity, order and locations of the output endpoints."""
    n, m = len(x), len(y)
    common = sum((Counter(x) & Counter(y)).values())
    adjacent = Counter(pairwise(y))
    result = _relative(n, m) + [common / max(n, 1), common / max(m, 1)]
    for direction in (x, x[::-1]):
        pairs = Counter(pairwise(direction))
        result.extend(
            (
                direction == y,
                direction[:m] == y,
                direction[n - m :] == y,
                sum(a == b for a, b in zip(direction, y)) / max(m, 1),
                sum((pairs & adjacent).values()) / max(m - 1, 1),
            )
        )
        for endpoint in (y[:1], y[-1:]):
            present = bool(endpoint and endpoint[0] in direction)
            position = direction.index(endpoint[0]) if present else 0
            result.extend((present, position / max(n - 1, 1)))
    return result


def _style(text):
    tests = (
        str.islower,
        str.isupper,
        str.isdigit,
        str.isspace,
        str.isalnum,
        str.isascii,
    )
    return [sum(map(test, text)) / max(1, len(text)) for test in tests]


def _numeric(xs, ys):
    result = [bool(xs), bool(ys)]
    anchors = (xs[0], xs[-1], min(xs), max(xs)) if xs else (0,) * 4
    endpoints = (ys[0], ys[-1]) if ys else (0, 0)
    for z in endpoints:
        result.extend(_relative(0, z))
        result.extend([sum(a < z for a in xs) / max(1, len(xs)), z in xs])
        for a in anchors:
            result.extend(_relative(a, z))
            result.extend(_relative(abs(a), abs(z)))
    return result


def _block(values):
    # Complementary coordinates give matching absences the same weight as presences.
    v = np.asarray(values, dtype=np.float64)
    v = np.concatenate((v, 1.0 - v))
    return v / np.linalg.norm(v)


def features(x, y):
    """Encode one literal argument tuple and one literal result as a unit vector."""
    args, output = ast.literal_eval(x), ast.literal_eval(y)
    if not isinstance(args, tuple):
        raise TypeError("Expected a literal argument tuple")
    out_shape, out_atoms, out_text, out_numbers = _describe(output)
    blocks = [_block([type(output) is kind for kind in _TYPES] + _style(out_text))]
    # All arguments, then three positional views. A missing argument has no vote.
    for source in (args, *args[:3]):
        shape, atoms, text, numbers = _describe(source)
        blocks.extend(
            (
                _block(_sequence(shape, out_shape)),
                _block(_sequence(atoms, out_atoms)),
                _block(_sequence(text, out_text)),
                _block(_sequence(text.casefold(), out_text.casefold())),
                _block(_numeric(numbers, out_numbers)),
            )
        )
    relation_width = sum(block.size for block in blocks[1:6])
    vector = np.concatenate(blocks + [np.zeros(relation_width * max(0, 3 - len(args)))])
    return vector / np.linalg.norm(vector)


def compare(x0, y0, x1, y1, xq, a, b):
    """Signed cosine gaps for the two histories separately and their equal mixture."""
    difference = features(xq, a) - features(xq, b)
    first = features(x0, y0) @ difference
    second = features(x1, y1) @ difference
    return np.array((first, second, (first + second) / 2), dtype=np.float64)
