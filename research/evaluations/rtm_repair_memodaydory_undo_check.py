"""Scalar binary32 audit of a sparse undo trace for paired endpoint writes."""

from struct import Struct

import numpy as np

_F32 = Struct("=f")


def _array(value, dtype, shape):
    if (
        type(value) is not np.ndarray
        or value.dtype != dtype
        or value.shape != shape
        or not np.isfinite(value).all()
    ):
        raise ValueError("Invalid undo trace array")


def verify(x, step, written, naive, mask, saved):
    """Recompute each rounding and consume the original values in C order."""
    if type(x) is not np.ndarray or x.ndim != 3:
        raise ValueError("Expected paired endpoint states")
    n, sides, d = x.shape
    if not n or sides != 2 or not d or d % 8:
        raise ValueError("Expected nonempty pairs with a byte-aligned width")
    for state in (x, written, naive):
        _array(state, np.float32, x.shape)
    _array(step, np.float32, (n, d))
    _array(mask, np.uint8, (n, 2, d // 8))
    if type(saved) is not np.ndarray or saved.ndim != 1 or saved.size > x.size:
        raise ValueError("Expected a flat sparse payload")
    _array(saved, np.float32, saved.shape)

    pack, unpack = _F32.pack, _F32.unpack
    payload = saved.tobytes(order="C")
    cursor = 0
    for i in range(n):
        delta = step[i].tolist()
        for side in range(2):
            original = x[i, side].tolist()
            forward = written[i, side].tobytes(order="C")
            inverse = naive[i, side].tobytes(order="C")
            flags = mask[i, side].tolist()
            for j, value in enumerate(original):
                # Round twice, including the intermediate store before undo.
                shift = delta[j] if side == 0 else -delta[j]
                try:
                    moved = pack(value + shift)
                    back = pack(unpack(moved)[0] - shift)
                except OverflowError as error:
                    raise ValueError("Nonfinite binary32 operation") from error
                pos = j * _F32.size
                end = pos + _F32.size
                if moved != forward[pos:end] or back != inverse[pos:end]:
                    raise ValueError("Wrong forward or inverse rounding")
                before = pack(value)
                marked = bool(flags[j // 8] & (1 << (j % 8)))
                if marked != (back != before):
                    raise ValueError("Mask differs from binary32 mismatches")
                if marked:
                    back = payload[cursor : cursor + _F32.size]
                    cursor += _F32.size
                if back != before:
                    raise ValueError("Sparse correction did not restore the state")
    if cursor != len(payload):
        raise ValueError("Surplus correction values")
    return True
