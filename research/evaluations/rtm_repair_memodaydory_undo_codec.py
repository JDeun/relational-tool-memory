"""Sparse bitwise FP32 rollback relative to the known subtraction result."""

import numpy as np


def _words(x):
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != 2
        or min(x.shape) < 1
        or x.dtype != np.float32
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected a nonempty finite FP32 matrix")
    return np.ascontiguousarray(x).view(np.uint32).reshape(-1)


def encode(before, subtracted):
    """Pack a C-order change bitmap, low-first tags and little-endian literals."""
    old, current = _words(before), _words(subtracted)
    if before.shape != subtracted.shape:
        raise ValueError("Expected matching rollback shapes")
    changed = old != current
    bitmap = np.packbits(changed, bitorder="little")
    original = old[changed]
    diff = original.astype(np.int64) - current[changed].astype(np.int64)
    tags = np.where(diff == -1, 0, np.where(diff == 1, 1, 2)).astype(np.uint8)
    packed = np.zeros((len(tags) + 3) // 4, dtype=np.uint8)
    for j in range(4):
        part = tags[j::4]
        packed[: len(part)] |= part << (2 * j)
    literals = original[tags == 2].astype("<u4", copy=False)
    return bitmap.tobytes() + packed.tobytes() + literals.tobytes()


def _read_bits(record, start, nbits):
    end = start + (nbits + 7) // 8
    if len(record) < end:
        raise ValueError("Truncated rollback record")
    if nbits % 8 and record[end - 1] >> (nbits % 8):
        raise ValueError("Nonzero padding")
    data = np.frombuffer(record, dtype=np.uint8, count=end - start, offset=start)
    return np.unpackbits(data, bitorder="little", count=nbits), end


def decode(subtracted, record):
    """Restore a new matrix. The caller supplies the matching subtraction result."""
    if not isinstance(record, bytes):
        raise TypeError("Expected a bytes rollback record")
    current = _words(subtracted)
    bitmap, start = _read_bits(record, 0, current.size)
    indices = np.flatnonzero(bitmap)
    bits, offset = _read_bits(record, start, 2 * len(indices))
    tags = bits[::2] + 2 * bits[1::2]
    if (tags == 3).any():
        raise ValueError("Reserved change tag")
    literal = tags == 2
    count = int(literal.sum())
    if len(record) != offset + 4 * count:
        raise ValueError("Incorrect literal length")
    values = np.frombuffer(record, dtype="<u4", offset=offset, count=count)

    # Operate on mathematical integers. A neighboring word must never wrap.
    base = current[indices].astype(np.int64)
    restored = base.copy()
    restored[tags == 0] -= 1
    restored[tags == 1] += 1
    restored[literal] = values
    if (restored < 0).any() or (restored > np.iinfo(np.uint32).max).any():
        raise ValueError("Word outside the unsigned 32-bit range")
    if (np.abs(restored[literal] - base[literal]) <= 1).any():
        raise ValueError("Redundant literal")
    result = current.copy()
    result[indices] = restored
    matrix = result.view(np.float32).reshape(subtracted.shape)
    if not np.isfinite(matrix).all():
        raise ValueError("Rollback would produce a nonfinite value")
    return matrix
