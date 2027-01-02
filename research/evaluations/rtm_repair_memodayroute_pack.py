"""Lossless per-model storage of three captures with a shared byte anchor."""

import numpy as np

_PREFIX = ("base_", "xor1_", "xor2_")


def _validate(key, x):
    if (
        not isinstance(key, str)
        or not key
        or any(c in key for c in "/\\\0")
        or not isinstance(x, np.ndarray)
        or x.dtype.kind not in "iuf"
        or (x.dtype.kind == "f" and not np.isfinite(x).all())
    ):
        raise ValueError(f"Invalid capture field {key!r}")


def _bytes(x):
    # Flatten before the byte view so scalar, strided and Fortran arrays work.
    return np.ravel(x, order="C").view(np.uint8)


def pack(captures):
    """Store an owned C-order anchor and two independent flat byte XORs."""
    if len(captures) != 3 or not captures[0]:
        raise ValueError("Expected three nonempty captures")
    first, *others = captures
    if any(set(c) != set(first) for c in others):
        raise ValueError("Capture fields differ")

    arrays = {}
    for key, base in first.items():
        _validate(key, base)
        anchor = base.copy(order="C")
        arrays[_PREFIX[0] + key] = anchor
        for prefix, capture in zip(_PREFIX[1:], others, strict=True):
            current = capture[key]
            _validate(key, current)
            if current.shape != base.shape or current.dtype != base.dtype:
                raise ValueError(f"Capture layout differs for {key}")
            arrays[prefix + key] = np.bitwise_xor(_bytes(anchor), _bytes(current))
    return arrays


def unpack(arrays, branch):
    """Reconstruct one branch without reading values of the other delta."""
    if (
        isinstance(branch, bool)
        or not isinstance(branch, (int, np.integer))
        or branch not in (0, 1, 2)
    ):
        raise ValueError("Expected branch 0, 1 or 2")
    keys = [k[len(_PREFIX[0]) :] for k in arrays if k.startswith(_PREFIX[0])]
    if not keys or set(arrays) != {p + k for k in keys for p in _PREFIX}:
        raise ValueError("Incomplete or unknown capture fields")

    result = {}
    for key in keys:
        anchor = arrays[_PREFIX[0] + key]
        _validate(key, anchor)
        value = anchor.copy(order="C")
        if branch:
            delta = arrays[_PREFIX[branch] + key]
            if (
                not isinstance(delta, np.ndarray)
                or delta.dtype != np.uint8
                or delta.shape != (anchor.nbytes,)
            ):
                raise ValueError(f"Invalid XOR layout for {key}")
            buf = _bytes(value)
            np.bitwise_xor(buf, delta, out=buf)
            _validate(key, value)
        result[key] = value
    return result
